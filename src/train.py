"""Train the mobile phone price-category model.

Usage (from the project root or anywhere):
    python src/train.py

The script rebuilds the whole pipeline from the raw CSV, evaluates the model
on a held-out test set, and writes models/model.joblib.
"""

from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Paths are derived from this file, so the script works from any directory.
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "smartprix_final.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"

RANDOM_STATE = 42
LABELS = ["budget", "mid-range", "upper-mid", "flagship"]

# Hyperparameters selected by GridSearchCV in notebooks/analysis.ipynb
# (5-fold CV on the training set only). Hardcoded here so this script is a
# fast, deterministic reproduction of the final model.
#
# ccp_alpha is cost-complexity pruning. The unpruned CV-best tree had 129
# leaves, most of them pure, so it claimed 100% certainty and ignored many
# inputs. Pruning to 77 leaves keeps the test accuracy the same while making
# the probabilities much more honest. The value was chosen from the CV curve,
# not the test set.
BEST_PARAMS = {
    "criterion": "entropy",
    "max_depth": 10,
    "min_samples_leaf": 1,
    "min_samples_split": 2,
    "ccp_alpha": 0.005,
    "random_state": RANDOM_STATE,
}

# Numeric columns in the exact order used during training.
NUMERIC_FEATURES = [
    "rating",
    "has_5g",
    "has_nfc",
    "has_ir_blaster",
    "nums_core",
    "processor_speed",
    "ram_capacity",
    "internal_memory",
    "battery_capacity",
    "fast_charging_available",
    "fast_charging",
    "screen_size",
    "refresh_rate",
    "num_rear_cameras",
    "num_front_cameras",
    "primary_camera_front",
    "primary_camera_rear",
    "extended_memory_available",
    "screen_width_px",
    "screen_height_px",
    "screen_pixels_mp",
    "processor_tier",
]

CATEGORICAL_FEATURES = ["brand_name", "processor_brand", "os"]

# The rating column is deliberately excluded: it correlates strongly with
# price (Spearman 0.87) and did not improve test accuracy.
FINAL_NUMERIC_FEATURES = [c for c in NUMERIC_FEATURES if c != "rating"]


def load_and_clean(path):
    """Load the raw CSV and apply data-independent cleaning."""
    df = pd.read_csv(path)
    print(f"Raw shape: {df.shape}")

    # Drop rows where key values are genuinely unknown.
    before = len(df)
    df = df.dropna(
        subset=["rating", "processor_name", "processor_brand", "processor_speed"]
    ).copy()
    print(f"Dropped {before - len(df)} rows with missing rating/processor data")

    # Remove duplicates (none in this dataset, kept for safety).
    before = len(df)
    df = df.drop_duplicates().copy()
    print(f"Dropped {before - len(df)} duplicate rows")

    # No fast charging => 0 W. Drop the few unknown wattages.
    df.loc[df["fast_charging_available"] == 0, "fast_charging"] = 0.0
    before = len(df)
    df = df.dropna(subset=["fast_charging"]).copy()
    print(f"Dropped {before - len(df)} rows with unknown fast-charging wattage")

    # 38.8% missing and not a core price driver.
    df = df.drop(columns=["extended_upto"])

    # Booleans -> 0/1.
    for col in ["has_5g", "has_nfc", "has_ir_blaster"]:
        df[col] = df[col].astype(int)

    # "1080 x 2408" -> numeric width, height, megapixels.
    parts = df["resolution"].str.extract(r"(\d+)\s*[xX×]\s*(\d+)")
    width = pd.to_numeric(parts[0], errors="coerce")
    height = pd.to_numeric(parts[1], errors="coerce")
    if width.isna().any() or height.isna().any():
        raise ValueError("Some resolution values could not be parsed")

    df["screen_width_px"] = np.minimum(width, height).astype(int)
    df["screen_height_px"] = np.maximum(width, height).astype(int)
    df["screen_pixels_mp"] = (
        df["screen_width_px"] * df["screen_height_px"] / 1_000_000
    ).round(2)
    df = df.drop(columns=["resolution"])

    # Ensure all numeric columns really are numeric.
    # processor_tier is created later, during feature engineering.
    for col in NUMERIC_FEATURES:
        if col in ("rating", "processor_tier"):
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            raise ValueError(f"Non-numeric values found in {col}")

    print(f"Cleaned shape: {df.shape}")
    if int(df.isna().sum().sum()) != 0:
        raise ValueError("Missing values remain after cleaning")
    return df


def normalise_processor_brand(name, brand):
    """Reduce the messy brand labels to a small consistent set."""
    n = re.sub(r"\s+", " ", str(name)).lower().strip()

    if "snapdragon" in n or "qualcomm" in n:
        return "snapdragon"
    if "dimensity" in n:
        return "dimensity"
    if "helio" in n:
        return "helio"
    if "exynos" in n:
        return "exynos"
    if "tensor" in n:
        return "tensor"
    if "bionic" in n or n.startswith("apple") or re.match(r"a\d{2}\b", n):
        return "apple"
    if "unisoc" in n or "tiger" in n or "sc98" in n or "spreadtrum" in n:
        return "unisoc"

    fallback = {
        "bionic": "apple", "a13": "apple", "apple": "apple",
        "google": "tensor", "tensor": "tensor",
        "tiger": "unisoc", "spreadtrum": "unisoc", "unisoc": "unisoc",
        "qualcomm": "snapdragon", "sc9863a": "unisoc",
    }
    key = str(brand).lower().strip()
    return fallback.get(key, key)


def processor_tier(name):
    """4=flagship, 3=upper-mid, 2=mid, 1=entry, 0=unknown."""
    n = re.sub(r"\s+", " ", str(name)).lower().strip()

    if "snapdragon" in n or "qualcomm" in n:
        match = re.search(r"(?:snapdragon|qualcomm)\s*(\d)", n)
        if not match:
            return 0
        series = int(match.group(1))
        return {8: 4, 7: 3, 6: 2, 5: 2, 4: 1, 3: 1, 2: 1}.get(series, 0)

    if "dimensity" in n:
        match = re.search(r"dimensity\s*(\d+)", n)
        if not match:
            return 0
        num = int(match.group(1))
        if num >= 9000:
            return 4
        if num >= 8000:
            return 3
        if num >= 7000:
            return 2
        if num >= 6000:
            return 1
        if num >= 1000:
            return 3
        if num >= 900:
            return 2
        if num >= 800:
            return 2
        return 1

    if "exynos" in n:
        match = re.search(r"exynos\s*(\d+)", n)
        if not match:
            return 0
        num = int(match.group(1))
        if num == 8895:
            return 2
        if num >= 2000:
            return 4
        if num >= 1380:
            return 3
        if num >= 1000:
            return 2
        if num >= 900:
            return 2
        return 1

    if "bionic" in n or n.startswith("apple") or re.match(r"a\d{2}\b", n):
        match = re.search(r"a(\d{2})", n)
        if match and int(match.group(1)) <= 12:
            return 3
        return 4

    if "tensor" in n:
        return 4

    if "helio" in n:
        return 2 if (re.search(r"g9\d", n) or "p90" in n) else 1

    if "unisoc" in n or "tiger" in n or "sc98" in n or "spreadtrum" in n:
        match = re.search(r"t\s*(\d{3})", n)
        return 2 if (match and int(match.group(1)) >= 700) else 1

    return 0


def engineer_features(df):
    """Add processor features and drop identifiers / the price answer."""
    out = df.copy()
    out["processor_brand"] = [
        normalise_processor_brand(name, brand)
        for name, brand in zip(out["processor_name"], out["processor_brand"])
    ]
    out["processor_tier"] = out["processor_name"].map(processor_tier)
    out = out.drop(columns=["model", "price", "processor_name"])
    return out


def build_brand_profiles(train_frame):
    """Median specifications for each brand (training rows only).

    These power the app's brand presets. Without them, picking "Apple" while
    leaving a 5000 mAh / 64 MP / microSD set of sliders produces a phone that
    does not exist, and the model sensibly calls it upper-mid. Using each
    brand's own median profile keeps the starting point realistic.
    """
    binary = {
        "has_5g",
        "has_nfc",
        "has_ir_blaster",
        "fast_charging_available",
        "extended_memory_available",
    }
    profiles = {}
    for brand, group in train_frame.groupby("brand_name"):
        profile = {}
        for col in FINAL_NUMERIC_FEATURES:
            value = float(group[col].median())
            if col in binary:
                value = float(value >= 0.5)
            profile[col] = value

        profile["processor_brand"] = str(group["processor_brand"].mode().iloc[0])
        profile["os"] = str(group["os"].mode().iloc[0])

        title_tier = profile.get("processor_tier", 0.0)
        profile["processor_tier"] = float(min(4, max(1, round(title_tier)))) if title_tier else 1.0

        # An unavailable fast charger really is 0 W.
        if profile["fast_charging_available"] < 0.5:
            profile["fast_charging"] = 0.0

        profile["n"] = int(len(group))
        profiles[str(brand)] = profile
    return profiles


def encode_train_test(X_train_raw, X_test_raw):
    """One-hot encode using training categories only."""
    train_dummies = pd.get_dummies(
        X_train_raw[CATEGORICAL_FEATURES], dtype=int
    )
    test_dummies = pd.get_dummies(
        X_test_raw[CATEGORICAL_FEATURES], dtype=int
    ).reindex(columns=train_dummies.columns, fill_value=0)

    numeric = FINAL_NUMERIC_FEATURES
    X_train = pd.concat([X_train_raw[numeric], train_dummies], axis=1)
    X_test = pd.concat([X_test_raw[numeric], test_dummies], axis=1)
    return X_train, X_test


def main():
    print(f"Reading {DATA_PATH}")
    clean = load_and_clean(DATA_PATH)

    # Create the target from the real price quantiles.
    clean["price_category"] = pd.qcut(
        clean["price"], q=4, labels=LABELS
    )

    # Exact INR range covered by each class (for the app).
    price_ranges = {}
    for label in LABELS:
        prices = clean.loc[clean["price_category"] == label, "price"]
        price_ranges[label] = {
            "min": int(prices.min()),
            "max": int(prices.max()),
            "count": int(len(prices)),
        }

    engineered = engineer_features(clean)
    X_raw = engineered.drop(columns=["price_category"])
    y = engineered["price_category"]

    # 80/20 split, stratified and reproducible.
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_test = encode_train_test(X_train_raw, X_test_raw)

    print(f"Train: {X_train.shape} | Test: {X_test.shape}")

    model = DecisionTreeClassifier(**BEST_PARAMS)
    model.fit(X_train, y_train)

    train_accuracy = accuracy_score(y_train, model.predict(X_train))
    test_accuracy = accuracy_score(y_test, model.predict(X_test))
    print(f"Train accuracy: {train_accuracy:.4f}")
    print(f"Test accuracy : {test_accuracy:.4f}")
    print(f"Tree leaves   : {model.get_n_leaves()} (depth {model.get_depth()})")
    print("\nClassification report (test set):")
    print(classification_report(
        y_test, model.predict(X_test), labels=LABELS, digits=3, zero_division=0
    ))

    # Defaults for the app's "leave this field alone" values.
    numeric_defaults = X_train[FINAL_NUMERIC_FEATURES].median().to_dict()

    # Realistic per-brand starting points for the demo app.
    brand_profiles = build_brand_profiles(X_train_raw)

    bundle = {
        "model": model,
        "feature_columns": list(X_train.columns),
        "class_labels": list(model.classes_),
        "category_order": LABELS,
        "price_ranges": price_ranges,
        "price_quantiles": {
            str(q): float(v)
            for q, v in clean["price"].quantile([0, 0.25, 0.5, 0.75, 1]).items()
        },
        "numeric_features": FINAL_NUMERIC_FEATURES,
        "numeric_defaults": {k: float(v) for k, v in numeric_defaults.items()},
        "categorical_features": CATEGORICAL_FEATURES,
        "brand_values": sorted(clean["brand_name"].unique().tolist()),
        "brand_profiles": brand_profiles,
        "processor_brand_values": sorted(clean["processor_brand"].unique().tolist()),
        "os_values": sorted(clean["os"].unique().tolist()),
        "metrics": {
            "train_accuracy": float(train_accuracy),
            "test_accuracy": float(test_accuracy),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "n_leaves": int(model.get_n_leaves()),
            "depth": int(model.get_depth()),
            "ccp_alpha": float(BEST_PARAMS["ccp_alpha"]),
        },
        "random_state": RANDOM_STATE,
        "sklearn_version": sklearn.__version__,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    print(f"\nSaved model bundle to {MODEL_PATH}")
    print(f"Features: {len(bundle['feature_columns'])}")
    print("Price ranges:", price_ranges)


if __name__ == "__main__":
    main()
