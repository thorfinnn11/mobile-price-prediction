"""Streamlit demo for mobile phone price-band prediction.

Run from the project root:
    streamlit run app/streamlit_app.py

The key idea: choosing a brand loads that brand's *typical* phone (median of
its training rows), instead of leaving every other slider at one global default.
That prevents impossible inputs such as "Apple + 5000 mAh + 64 MP + microSD".
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Paths are based on this file, so the app works from any directory.
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.joblib"

st.set_page_config(
    page_title="Mobile Price Band Predictor",
    page_icon="📱",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Display names: the data stores lowercase keys, the UI shows proper labels.
# ---------------------------------------------------------------------------
FRIENDLY = {
    "budget": "Budget",
    "mid-range": "Mid-range",
    "upper-mid": "Upper-mid",
    "flagship": "Flagship",
}

BAND_COLOR = {
    "budget": "#2a9d8f",
    "mid-range": "#e9c46a",
    "upper-mid": "#f4a261",
    "flagship": "#e76f51",
}

BAND_NOTE = {
    "budget": "Entry-level phones at the bottom of the market.",
    "mid-range": "Affordable phones with solid everyday specs.",
    "upper-mid": "Premium features without the flagship price.",
    "flagship": "The most expensive quarter of the dataset.",
}

TIER_LABELS = {
    1: "Entry level",
    2: "Mid-range",
    3: "Upper-mid",
    4: "Flagship",
}

BRAND_LABELS = {
    "apple": "Apple",
    "asus": "Asus",
    "blackberry": "BlackBerry",
    "blackview": "Blackview",
    "doogee": "Doogee",
    "google": "Google",
    "honor": "Honor",
    "htc": "HTC",
    "ikall": "iKall",
    "infinix": "Infinix",
    "iqoo": "iQOO",
    "itel": "Itel",
    "jio": "Jio",
    "lava": "Lava",
    "lyf": "Lyf",
    "micromax": "Micromax",
    "motorola": "Motorola",
    "nokia": "Nokia",
    "nothing": "Nothing",
    "oneplus": "OnePlus",
    "oppo": "Oppo",
    "poco": "Poco",
    "realme": "Realme",
    "samsung": "Samsung",
    "tecno": "Tecno",
    "vivo": "Vivo",
    "wings": "Wings",
    "xiaomi": "Xiaomi",
}

PROCESSOR_LABELS = {
    "snapdragon": "Snapdragon",
    "dimensity": "Dimensity",
    "helio": "Helio",
    "exynos": "Exynos",
    "tensor": "Google Tensor",
    "apple": "Apple",
    "unisoc": "Unisoc",
}

OS_LABELS = {"Android": "Android", "iOS": "iOS"}

# Resolution presets: label -> (width, height) in pixels.
BASE_RESOLUTIONS = {
    "HD+  (720 × 1600)": (720, 1600),
    "Full HD+  (1080 × 2400)": (1080, 2400),
    "1.5K  (1220 × 2712)": (1220, 2712),
    "QHD+  (1440 × 3200)": (1440, 3200),
}

RAM_OPTIONS = [2, 3, 4, 6, 8, 12, 16, 18]
STORAGE_OPTIONS = [32, 64, 128, 256, 512, 1024]
REAR_OPTIONS = [8, 12, 13, 48, 50, 64, 108, 200]
FRONT_OPTIONS = [5, 7, 8, 12, 13, 16, 20, 32, 60]
REFRESH_OPTIONS = [60, 90, 120, 144, 165]

DEFAULT_BRAND = "samsung"

# Advanced widgets are rendered conditionally, so their values are mirrored in
# st.session_state["adv_values"] and their keys are cleared on brand changes.
ADV_KEYS = [
    "adv_os",
    "adv_5g",
    "adv_screen",
    "adv_resolution",
    "adv_refresh",
    "adv_nfc",
    "adv_ir",
    "adv_expandable",
    "adv_fast",
    "adv_watts",
]


def label_for(mapping, key):
    """Return a friendly label, falling back to a title-cased key."""
    return mapping.get(key, str(key).replace("_", " ").title())


def nearest(options, value, default=0):
    """Return the option closest to a numeric value."""
    if not options:
        return default
    return min(options, key=lambda option: abs(option - float(value)))


def safe_index(options, value, fallback=0):
    """Return the index of value in options, or fallback if it is absent."""
    try:
        return options.index(value)
    except ValueError:
        return fallback


def probability_bars(probabilities, order):
    """Render a small, clean HTML bar for each price band."""
    for band in order:
        percent = max(0.0, min(100.0, probabilities.get(band, 0.0) * 100))
        st.markdown(
            f"""
            <div style="margin:0 0 14px 0;">
              <div style="display:flex;justify-content:space-between;
                          font-size:0.9rem;margin-bottom:4px;">
                <span>{FRIENDLY[band]}</span>
                <span style="color:#6c757d;">{percent:.0f}%</span>
              </div>
              <div style="background:#e9ecef;border-radius:999px;height:10px;">
                <div style="width:{percent:.1f}%;background:{BAND_COLOR[band]};
                            height:10px;border-radius:999px;
                            transition:width 0.25s ease;"></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


@st.cache_resource
def load_bundle(path):
    """Load the joblib bundle once and reuse it across reruns."""
    return joblib.load(path)


if not MODEL_PATH.exists():
    st.error(
        "Model not found. Run `python src/train.py` first to create "
        f"`{MODEL_PATH}`."
    )
    st.stop()

bundle = load_bundle(MODEL_PATH)
model = bundle["model"]
columns = bundle["feature_columns"]
numeric_features = bundle["numeric_features"]
global_defaults = {k: float(v) for k, v in bundle["numeric_defaults"].items()}

# ---------------------------------------------------------------------------
# Brand profiles and input choices
# ---------------------------------------------------------------------------
profiles = bundle.get("brand_profiles") or {}

brand_options = sorted(
    [b for b in profiles if f"brand_name_{b}" in columns],
    key=lambda b: label_for(BRAND_LABELS, b),
)

# Backwards compatibility with an older bundle: build flat profiles from the
# global medians so the app still runs after a stale checkout.
if not brand_options:
    brand_options = sorted(
        b for b in bundle["brand_values"] if f"brand_name_{b}" in columns
    )
    profiles = {
        b: {
            **global_defaults,
            "processor_brand": "snapdragon",
            "os": "Android",
            "processor_tier": 2.0,
            "n": 0,
        }
        for b in brand_options
    }

processor_options = [
    p
    for p in ["snapdragon", "dimensity", "helio", "exynos", "tensor", "apple", "unisoc"]
    if f"processor_brand_{p}" in columns
] or ["snapdragon"]

os_options = [o for o in ["Android", "iOS"] if f"os_{o}" in columns] or ["Android"]

if DEFAULT_BRAND not in profiles:
    DEFAULT_BRAND = brand_options[0]


def profile_for(brand):
    """Return the saved profile for a brand, or a safe fallback."""
    return profiles.get(
        brand,
        {
            **global_defaults,
            "processor_brand": processor_options[0],
            "os": os_options[0],
            "processor_tier": 2.0,
            "n": 0,
        },
    )


def brand_resolution_label(brand):
    """A resolution option that matches the brand's real screen exactly."""
    profile = profile_for(brand)
    width = int(round(float(profile.get("screen_width_px", 1080))))
    height = int(round(float(profile.get("screen_height_px", 2400))))
    return f"Typical {label_for(BRAND_LABELS, brand)}  ({width} × {height})"


def resolution_pixels(label, brand):
    """Convert a resolution label back to (width, height)."""
    if label == brand_resolution_label(brand):
        profile = profile_for(brand)
        return (
            int(round(float(profile["screen_width_px"]))),
            int(round(float(profile["screen_height_px"]))),
        )
    return BASE_RESOLUTIONS.get(label, (1080, 2400))


def apply_brand_preset(brand):
    """Load a realistic, brand-specific starting phone into session state."""
    profile = profile_for(brand)

    st.session_state["processor_brand"] = (
        profile["processor_brand"]
        if profile["processor_brand"] in processor_options
        else processor_options[0]
    )
    st.session_state["processor_tier"] = int(
        min(4, max(1, round(float(profile.get("processor_tier", 2.0)))))
    )
    st.session_state["ram"] = nearest(RAM_OPTIONS, profile.get("ram_capacity", 8))
    st.session_state["storage"] = nearest(
        STORAGE_OPTIONS, profile.get("internal_memory", 128)
    )
    battery = int(round(float(profile.get("battery_capacity", 5000)) / 50) * 50)
    st.session_state["battery"] = max(1700, min(9000, battery))
    st.session_state["rear"] = nearest(
        REAR_OPTIONS, profile.get("primary_camera_rear", 50)
    )
    st.session_state["front"] = nearest(
        FRONT_OPTIONS, profile.get("primary_camera_front", 13)
    )

    st.session_state["adv_values"] = {
        "os_name": (
            profile["os"] if profile["os"] in os_options else os_options[0]
        ),
        "has_5g": bool(round(float(profile.get("has_5g", 1)))),
        "screen_size": round(float(profile.get("screen_size", 6.6)), 1),
        "resolution": brand_resolution_label(brand),
        "refresh_rate": nearest(REFRESH_OPTIONS, profile.get("refresh_rate", 90)),
        "has_nfc": bool(round(float(profile.get("has_nfc", 0)))),
        "has_ir": bool(round(float(profile.get("has_ir_blaster", 0)))),
        "expandable": bool(
            round(float(profile.get("extended_memory_available", 1)))
        ),
        "fast_available": bool(
            round(float(profile.get("fast_charging_available", 1)))
        ),
        "fast_watts": int(
            max(0, min(180, round(float(profile.get("fast_charging", 33)))))
        ),
    }

    # Force the advanced widgets to re-read the new preset next run.
    for key in ADV_KEYS:
        st.session_state.pop(key, None)


def on_brand_change():
    """Streamlit callback: refresh every control for the new brand."""
    apply_brand_preset(st.session_state["brand"])


# First visit: start with a realistic Samsung phone.
if "brand" not in st.session_state:
    st.session_state["brand"] = DEFAULT_BRAND
    apply_brand_preset(DEFAULT_BRAND)
elif "adv_values" not in st.session_state:
    apply_brand_preset(st.session_state["brand"])

# ---------------------------------------------------------------------------
# Sidebar inputs
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Phone specifications")
    st.caption(
        "Pick a brand to load a realistic phone of that brand, then adjust "
        "any spec."
    )

    advanced = st.toggle("Show advanced options", key="advanced")

    st.subheader("Basics")
    brand = st.selectbox(
        "Brand",
        brand_options,
        key="brand",
        format_func=lambda value: label_for(BRAND_LABELS, value),
        on_change=on_brand_change,
    )
    processor_brand = st.selectbox(
        "Processor brand",
        processor_options,
        key="processor_brand",
        format_func=lambda value: label_for(PROCESSOR_LABELS, value),
    )
    processor_tier = st.selectbox(
        "Processor tier",
        options=list(TIER_LABELS),
        key="processor_tier",
        format_func=lambda value: TIER_LABELS[int(value)],
        help="How high-end the chip is: entry level to flagship.",
    )
    ram = st.select_slider("RAM (GB)", options=RAM_OPTIONS, key="ram")
    storage = st.selectbox("Storage (GB)", STORAGE_OPTIONS, key="storage")
    battery = st.slider(
        "Battery capacity (mAh)",
        min_value=1700,
        max_value=9000,
        step=50,
        key="battery",
    )
    rear_camera = st.select_slider(
        "Rear camera (MP)", options=REAR_OPTIONS, key="rear"
    )
    front_camera = st.select_slider(
        "Front camera (MP)", options=FRONT_OPTIONS, key="front"
    )

    adv = st.session_state.setdefault("adv_values", {})

    if advanced:
        st.divider()
        st.subheader("Advanced")

        brand_res_label = brand_resolution_label(brand)
        resolution_options = [brand_res_label] + list(BASE_RESOLUTIONS)

        os_name = st.selectbox(
            "Operating system",
            os_options,
            index=safe_index(os_options, adv.get("os_name"), 0),
            format_func=lambda value: OS_LABELS.get(value, value),
            key="adv_os",
        )
        has_5g = st.toggle(
            "5G", value=bool(adv.get("has_5g", True)), key="adv_5g"
        )
        screen_size = st.slider(
            "Screen size (inches)",
            min_value=4.0,
            max_value=8.0,
            step=0.1,
            value=float(adv.get("screen_size", 6.6)),
            key="adv_screen",
        )
        resolution_label = st.selectbox(
            "Screen resolution",
            resolution_options,
            index=safe_index(resolution_options, adv.get("resolution"), 0),
            key="adv_resolution",
        )
        refresh_rate = st.selectbox(
            "Refresh rate (Hz)",
            REFRESH_OPTIONS,
            index=safe_index(
                REFRESH_OPTIONS, adv.get("refresh_rate", 90), 0
            ),
            key="adv_refresh",
        )
        has_nfc = st.toggle(
            "NFC", value=bool(adv.get("has_nfc", False)), key="adv_nfc"
        )
        has_ir = st.toggle(
            "IR blaster", value=bool(adv.get("has_ir", False)), key="adv_ir"
        )
        expandable = st.toggle(
            "microSD card slot",
            value=bool(adv.get("expandable", True)),
            key="adv_expandable",
        )
        fast_available = st.toggle(
            "Fast charging",
            value=bool(adv.get("fast_available", True)),
            key="adv_fast",
        )
        fast_watts = st.slider(
            "Charging power (W)",
            min_value=0,
            max_value=180,
            step=1,
            value=int(adv.get("fast_watts", 33)),
            disabled=not fast_available,
            key="adv_watts",
        )

        # Remember the values so they survive hiding the advanced section.
        st.session_state["adv_values"] = {
            "os_name": os_name,
            "has_5g": has_5g,
            "screen_size": screen_size,
            "resolution": resolution_label,
            "refresh_rate": refresh_rate,
            "has_nfc": has_nfc,
            "has_ir": has_ir,
            "expandable": expandable,
            "fast_available": fast_available,
            "fast_watts": fast_watts,
        }
    else:
        os_name = adv.get("os_name", os_options[0])
        has_5g = bool(adv.get("has_5g", True))
        screen_size = float(adv.get("screen_size", 6.6))
        resolution_label = adv.get("resolution", brand_resolution_label(brand))
        refresh_rate = adv.get("refresh_rate", 90)
        has_nfc = bool(adv.get("has_nfc", False))
        has_ir = bool(adv.get("has_ir", False))
        expandable = bool(adv.get("expandable", True))
        fast_available = bool(adv.get("fast_available", True))
        fast_watts = int(adv.get("fast_watts", 33))

# ---------------------------------------------------------------------------
# Build the feature row in the exact training order.
# ---------------------------------------------------------------------------
profile = profile_for(brand)
row = {column: 0.0 for column in columns}

# Start from the brand's realistic profile, not one global median phone.
for column in numeric_features:
    if column in row:
        row[column] = float(profile.get(column, global_defaults.get(column, 0.0)))

row["ram_capacity"] = float(ram)
row["internal_memory"] = float(storage)
row["battery_capacity"] = float(battery)
row["primary_camera_rear"] = float(rear_camera)
row["primary_camera_front"] = float(front_camera)
row["has_5g"] = int(has_5g)
row["has_nfc"] = int(has_nfc)
row["has_ir_blaster"] = int(has_ir)
row["extended_memory_available"] = int(expandable)
row["processor_tier"] = float(processor_tier)
row["refresh_rate"] = float(refresh_rate)
row["screen_size"] = float(screen_size)

# Fast charging: unavailable means exactly 0 W.
row["fast_charging_available"] = int(fast_available)
row["fast_charging"] = float(fast_watts) if fast_available else 0.0

# Resolution -> width, height, megapixels.
width_px, height_px = resolution_pixels(resolution_label, brand)
row["screen_width_px"] = float(width_px)
row["screen_height_px"] = float(height_px)
row["screen_pixels_mp"] = round(width_px * height_px / 1_000_000, 2)

# One-hot columns: exactly one brand, one processor brand, one OS.
row[f"brand_name_{brand}"] = 1.0
row[f"processor_brand_{processor_brand}"] = 1.0
row[f"os_{os_name}"] = 1.0

# Reindex to the exact training order. This is the critical step.
X_new = pd.DataFrame([row]).reindex(columns=columns, fill_value=0.0)

# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
raw_probabilities = dict(zip(model.classes_, model.predict_proba(X_new)[0]))
order = bundle["category_order"]
probabilities = {band: float(raw_probabilities.get(band, 0.0)) for band in order}
prediction = max(order, key=lambda band: probabilities[band])
confidence = probabilities[prediction]

price_info = bundle["price_ranges"][prediction]
low, high = price_info["min"], price_info["max"]
profile_n = int(profile.get("n", 0))

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
st.title("📱 Mobile price band predictor")
st.write(
    "Estimate which price band a phone belongs to from its specifications. "
    "The model is a Decision Tree trained on **840 phones** scraped from "
    "Smartprix (prices in INR)."
)

if profile_n:
    st.caption(
        f"Starting point: the median of **{profile_n} "
        f"{label_for(BRAND_LABELS, brand)} phones** in the training data. "
        "Change any control below."
    )
if 0 < profile_n < 5:
    st.warning(
        f"{label_for(BRAND_LABELS, brand)} has only {profile_n} phone(s) in the "
        "training data, so this preset is a rough guide."
    )

metric_cols = st.columns(3)
metric_cols[0].metric("Predicted price band", FRIENDLY[prediction])
metric_cols[1].metric("Model likelihood", f"{confidence:.0%}")
metric_cols[2].metric(
    "Typical range in this dataset", f"₹{low:,.0f} – ₹{high:,.0f}"
)

st.write(BAND_NOTE[prediction])

left, right = st.columns([1, 1], gap="large")
with left:
    st.markdown("**Class probabilities**")
    probability_bars(probabilities, order)
    st.caption(
        "These are the class shares in the tree leaf the inputs reach, "
        "not calibrated real-world probabilities."
    )
with right:
    st.markdown("**How to read this**")
    st.markdown(
        f"""
- **{FRIENDLY[prediction]}** phones usually sell for about
  **₹{low:,.0f} – ₹{high:,.0f}** in this dataset.
- Changing the brand reloads that brand's typical specs, so the page starts
  from a real phone instead of an impossible mix.
- A likelihood of {confidence:.0%} means the final tree leaf contains mostly
  **{FRIENDLY[prediction]}** phones — it is a vote, not a promise.
"""
    )

st.info(
    "**Brand selects a realistic starting phone.** Apple loads iOS, an Apple "
    "chip, a ~3,300 mAh battery, a 12 MP camera and no microSD slot. A budget "
    "brand loads a smaller screen and cheaper cameras. Without this, choosing "
    "Apple while leaving a 5,000 mAh battery and a 64 MP camera describes a "
    "phone that does not exist — and the model correctly treats it as "
    "mid-market. After picking a brand, you can still change every spec.\n\n"
    "**Open Advanced** for 5G, screen resolution and microSD. In this dataset "
    "those move the band more than battery or storage do."
)

with st.expander("What was sent to the model?"):
    st.dataframe(
        X_new.T.rename(columns={0: "value"}),
        height=420,
        width="stretch",
    )

with st.expander("About the model and its limitations"):
    metrics = bundle["metrics"]
    st.markdown(
        f"""
- **Model:** a single Decision Tree (`criterion=entropy`, depth
  {metrics.get('depth', '?')}, {metrics.get('n_leaves', '?')} leaves).
- **Training data:** 840 phones, 672 train / 168 test.
- **Test accuracy:** {metrics['test_accuracy']:.1%} — about 3 in 4 phones are
  placed in the correct band.
- **Post-pruning:** `ccp_alpha={metrics.get('ccp_alpha', '?')}` shrinks the raw
  tree so it no longer memorises tiny groups of training phones.
- **Dataset:** a snapshot from Smartprix. Prices change over time and new
  chips/models are not represented.
- **What "flagship" means here:** the most expensive 25% of *this* dataset,
  not a universal market definition.
- **Confidence:** the share of training phones in the final leaf. A pure leaf
  reports 100%, which is not a calibrated probability.
- **Not financial advice:** this is a teaching project, not a price quote.
"""
    )

st.caption(
    "Built with scikit-learn + Streamlit · Data: Smartprix snapshot · "
    "Run `python src/train.py` to rebuild the model."
)
