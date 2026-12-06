"""Streamlit demo for mobile phone price-band prediction.

Run from the project root:
    streamlit run app/streamlit_app.py

The Decision Tree predicts the band. A companion log-price model gives a
continuous price estimate that actually moves when storage, RAM, cameras or
the screen change. The sidebar only offers specs each brand really shipped.
"""

from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.joblib"

st.set_page_config(
    page_title="Mobile Price Band Predictor",
    layout="wide",
)

# Minimal typography: DM Sans for text, Space Mono for numbers.
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,600;9..40,700&family=Space+Mono:wght@400;700&display=swap');

    html, body, .stApp, .stMarkdown, .stText, .stCaption,
    .stButton, .stSelectbox, .stSelectSlider, .stSlider, .stToggle,
    .stDataFrame, .stMetric, .stAlert, .stExpander {
        font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    h1, h2, h3, h4 {
        font-family: 'DM Sans', sans-serif;
        font-weight: 600;
        letter-spacing: -0.02em;
    }

    [data-testid="stMetricValue"],
    [data-testid="stMetricDelta"],
    code, pre, .stCode {
        font-family: 'Space Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.9rem;
        letter-spacing: -0.03em;
    }

    .price-band-card {
        border: 1px solid #e5e7eb;
        border-radius: 18px;
        padding: 20px 22px 16px;
        background: linear-gradient(180deg, #ffffff 0%, #fafafa 100%);
        margin: 6px 0 18px;
        box-shadow: 0 1px 2px rgba(17, 24, 39, 0.04);
    }
    .price-band-kicker {
        font-size: 0.72rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #6b7280;
        font-weight: 600;
    }
    .price-band-value {
        font-family: 'Space Mono', ui-monospace, monospace;
        font-size: clamp(1.6rem, 3.2vw, 2.35rem);
        font-weight: 700;
        letter-spacing: -0.04em;
        color: #111827;
        margin-top: 4px;
    }
    .price-band-value .dash {
        color: #9ca3af;
        font-weight: 400;
        padding: 0 4px;
    }
    .price-band-sub {
        font-size: 0.86rem;
        color: #6b7280;
        margin-top: 2px;
    }
    .price-band-sub b {
        font-family: 'Space Mono', ui-monospace, monospace;
        color: #374151;
    }
    .price-band-track {
        position: relative;
        height: 12px;
        border-radius: 999px;
        background: #eceff3;
        margin-top: 18px;
        overflow: visible;
    }
    .price-band-segment {
        position: absolute;
        top: 0;
        bottom: 0;
        border-radius: 999px;
        opacity: 0.9;
    }
    .price-band-dot {
        position: absolute;
        top: 50%;
        width: 20px;
        height: 20px;
        border-radius: 50%;
        background: #111827;
        border: 3px solid #ffffff;
        box-shadow: 0 1px 5px rgba(17, 24, 39, 0.28);
        transform: translate(-50%, -50%);
    }
    .price-band-axis {
        display: flex;
        justify-content: space-between;
        font-size: 0.7rem;
        color: #9ca3af;
        margin-top: 7px;
        font-family: 'Space Mono', ui-monospace, monospace;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Display names and constants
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

DEFAULT_BRAND = "samsung"
ADV_KEYS = ["adv_screen", "adv_resolution", "adv_expandable"]
SMOOTHING_ALPHA = 0.5


def label_for(mapping, key):
    return mapping.get(key, str(key).replace("_", " ").title())


def nearest(options, value, default=0):
    options = list(options)
    if not options:
        return default
    return min(options, key=lambda option: abs(float(option) - float(value)))


def round_to_500(value):
    return int(round(float(value) / 500.0) * 500)


def format_number(value):
    number = float(value)
    return f"{int(round(number)):,}" if abs(number - round(number)) < 0.05 else f"{number:g}"


def resolution_label(width, height):
    return f"{int(width)} × {int(height)}"


def parse_resolution(label):
    numbers = re.findall(r"\d+", str(label))
    return int(numbers[0]), int(numbers[1])


def probability_bars(probabilities, order):
    for band in order:
        percent = max(0.0, min(100.0, probabilities.get(band, 0.0) * 100))
        st.markdown(
            f"""
            <div style="margin:0 0 12px 0;">
              <div style="display:flex;justify-content:space-between;
                          font-size:0.9rem;margin-bottom:4px;">
                <span>{FRIENDLY[band]}</span>
                <span style="color:#6c757d;">{percent:.0f}%</span>
              </div>
              <div style="background:#e9ecef;border-radius:999px;height:10px;">
                <div style="width:{percent:.1f}%;background:{BAND_COLOR[band]};
                            height:10px;border-radius:999px;"></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def price_position(value):
    """Place a price on a log scale between the cheapest and priciest phone."""
    low, high = np.log(overall_low), np.log(overall_high)
    clipped = min(max(float(value), overall_low), overall_high)
    return float((np.log(clipped) - low) / (high - low) * 100)


def price_band_card(result, brand_median):
    left = price_position(result["low"])
    right = price_position(result["high"])
    dot = price_position(result["point"])
    width = max(1.5, right - left)
    color = BAND_COLOR[result["band"]]
    delta = result["point"] - brand_median
    delta_text = (
        f"+₹{delta:,.0f}" if delta >= 0 else f"−₹{abs(delta):,.0f}"
    )

    st.markdown(
        f"""
        <div class="price-band-card">
          <div class="price-band-kicker">Estimated price band</div>
          <div class="price-band-value">
            ₹{result['low']:,.0f}<span class="dash">–</span>₹{result['high']:,.0f}
          </div>
          <div class="price-band-sub">
            Point estimate <b>₹{result['point']:,.0f}</b>
            · {delta_text} vs brand median
          </div>
          <div class="price-band-track">
            <div class="price-band-segment"
                 style="left:{left:.2f}%;width:{width:.2f}%;background:{color};"></div>
            <div class="price-band-dot" style="left:{dot:.2f}%;"></div>
          </div>
          <div class="price-band-axis">
            <span>₹{overall_low:,.0f}</span>
            <span>₹{overall_high:,.0f}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def load_bundle(path, modified_ns, size_bytes):
    """Load the bundle, but invalidate the cache whenever the file changes.

    Without the modification time in the cache key, Streamlit keeps serving
    the model it loaded before `python src/train.py` was rerun. That made the
    app show old processor options and a frozen price after retraining.
    """
    return joblib.load(path)


if not MODEL_PATH.exists():
    st.error(
        "Model not found. Run `python src/train.py` first to create "
        f"`{MODEL_PATH}`."
    )
    st.stop()

model_stat = MODEL_PATH.stat()
bundle = load_bundle(str(MODEL_PATH), model_stat.st_mtime_ns, model_stat.st_size)

REQUIRED_BUNDLE_KEYS = {
    "model",
    "price_model",
    "brand_choices",
    "brand_profiles",
    "leaf_class_counts",
    "class_price_stats",
    "leaf_price_stats",
}
missing_keys = sorted(REQUIRED_BUNDLE_KEYS - set(bundle))
if missing_keys or int(bundle.get("bundle_version", 0)) < 3:
    st.error(
        "This model bundle is out of date. It was created before the "
        "brand-restricted processor lists and the responsive price model."
    )
    st.code("python src/train.py", language="bash")
    st.caption(
        "Run that command, then reload this page. Missing keys: "
        + (", ".join(missing_keys) if missing_keys else "old bundle_version")
    )
    st.stop()
model = bundle["model"]
columns = bundle["feature_columns"]
numeric_features = bundle["numeric_features"]
global_defaults = {k: float(v) for k, v in bundle["numeric_defaults"].items()}
order = bundle["category_order"]
price_model = bundle.get("price_model")
price_metrics = bundle.get("price_metrics") or {}
class_price_stats = bundle.get("class_price_stats") or {}
leaf_price_stats = bundle.get("leaf_price_stats") or {}
leaf_class_counts = bundle.get("leaf_class_counts") or {}

profiles = bundle.get("brand_profiles") or {}
brand_choices = bundle.get("brand_choices") or {}

overall_low = min(info["min"] for info in bundle["price_ranges"].values())
overall_high = max(info["max"] for info in bundle["price_ranges"].values())

brand_options = sorted(
    [b for b in profiles if f"brand_name_{b}" in columns],
    key=lambda b: label_for(BRAND_LABELS, b),
)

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
            "median_price": 0.0,
            "n": 0,
        }
        for b in brand_options
    }

processor_values = bundle.get("processor_brand_values") or [
    "snapdragon",
    "dimensity",
    "helio",
    "exynos",
    "tensor",
    "apple",
    "unisoc",
]

FALLBACK_CHOICES = {
    "processor_brand": ["snapdragon"],
    "processor_brand_all": ["snapdragon"],
    "processor_brand_counts": {},
    "processor_tier_by_brand": {},
    "processor_examples": {},
    "model_examples": {},
    "processor_tier": [1, 2, 3, 4],
    "ram_capacity": [2, 3, 4, 6, 8, 12, 16],
    "internal_memory": [32, 64, 128, 256, 512],
    "primary_camera_rear": [8, 12, 50, 64, 108, 200],
    "primary_camera_front": [5, 8, 12, 16, 32],
    "battery_capacity": [3000, 4000, 5000],
    "screen_size": [5.5, 6.1, 6.5, 6.8],
    "has_5g": [0, 1],
    "extended_memory_available": [0, 1],
    "resolutions": [[720, 1600], [1080, 2400], [1440, 3200]],
}

if DEFAULT_BRAND not in profiles:
    DEFAULT_BRAND = brand_options[0]


def choices_for(brand):
    base = brand_choices.get(brand, {})
    profile = profiles.get(brand, {})
    default_processor = profile.get("processor_brand") or "snapdragon"

    merged = {
        key: (base.get(key) or fallback)
        for key, fallback in FALLBACK_CHOICES.items()
    }

    # Never fall back to "every processor in the dataset" for a known brand.
    # If an old bundle has no brand_choices entry, offer only the processor
    # family that brand's own profile uses.
    if not base.get("processor_brand"):
        merged["processor_brand"] = [default_processor]
    if not base.get("processor_brand_all"):
        merged["processor_brand_all"] = list(merged["processor_brand"])
    if not base.get("processor_brand_counts"):
        merged["processor_brand_counts"] = {
            processor: 1 for processor in merged["processor_brand_all"]
        }
    return merged


def profile_for(brand):
    return profiles.get(
        brand,
        {
            **global_defaults,
            "processor_brand": FALLBACK_CHOICES["processor_brand"][0],
            "os": "Android",
            "processor_tier": 2.0,
            "median_price": 0.0,
            "n": 0,
        },
    )


def resolution_options_for(brand):
    return [
        resolution_label(width, height)
        for width, height in choices_for(brand)["resolutions"]
    ]


def nearest_resolution_label(brand, width, height):
    pairs = choices_for(brand)["resolutions"]
    if not pairs:
        return resolution_label(width, height)
    best = min(
        pairs,
        key=lambda pair: abs(pair[0] - float(width)) + abs(pair[1] - float(height)),
    )
    return resolution_label(best[0], best[1])


def profile_resolution_label(brand):
    profile = profile_for(brand)
    return nearest_resolution_label(
        brand,
        profile.get("screen_width_px", 1080),
        profile.get("screen_height_px", 2400),
    )


def pick_allowed(brand, key, profile_key, fallback):
    options = choices_for(brand)[key]
    profile = profile_for(brand)
    value = profile.get(profile_key, fallback)
    return nearest(options, value, options[0])


def tier_options_for(choices, processor_brand):
    return (
        choices.get("processor_tier_by_brand", {}).get(processor_brand)
        or choices["processor_tier"]
    )


def apply_brand_preset(brand):
    """Load realistic, brand-valid values into every control."""
    profile = profile_for(brand)
    choices = choices_for(brand)

    # Start each brand with the common processor list, not the rare list.
    st.session_state["show_all_processors"] = False

    processor_options = choices["processor_brand"]
    processor = (
        profile["processor_brand"]
        if profile["processor_brand"] in processor_options
        else processor_options[0]
    )
    st.session_state["processor_brand"] = processor

    tier_options = tier_options_for(choices, processor)
    st.session_state["processor_tier"] = int(
        nearest(tier_options, profile.get("processor_tier", 2), tier_options[0])
    )
    st.session_state["ram"] = pick_allowed(
        brand, "ram_capacity", "ram_capacity", 8
    )
    st.session_state["storage"] = pick_allowed(
        brand, "internal_memory", "internal_memory", 128
    )
    st.session_state["rear"] = pick_allowed(
        brand, "primary_camera_rear", "primary_camera_rear", 12
    )
    st.session_state["front"] = pick_allowed(
        brand, "primary_camera_front", "primary_camera_front", 8
    )

    fiveg_options = choices["has_5g"]
    profile_5g = int(round(float(profile.get("has_5g", 1))))
    if profile_5g not in fiveg_options:
        profile_5g = int(fiveg_options[0])
    st.session_state["has_5g"] = bool(profile_5g)

    st.session_state["adv_values"] = {
        "screen_size": pick_allowed(brand, "screen_size", "screen_size", 6.5),
        "resolution": profile_resolution_label(brand),
        "expandable": bool(
            pick_allowed(
                brand,
                "extended_memory_available",
                "extended_memory_available",
                1,
            )
        ),
    }

    for key in ADV_KEYS:
        st.session_state.pop(key, None)


def on_brand_change():
    apply_brand_preset(st.session_state["brand"])


if "brand" not in st.session_state:
    st.session_state["brand"] = DEFAULT_BRAND
    apply_brand_preset(DEFAULT_BRAND)
elif "adv_values" not in st.session_state:
    apply_brand_preset(st.session_state["brand"])
else:
    missing = [
        key
        for key in (
            "processor_brand",
            "processor_tier",
            "ram",
            "storage",
            "rear",
            "front",
            "has_5g",
        )
        if key not in st.session_state
    ]
    if missing:
        apply_brand_preset(st.session_state["brand"])

# ---------------------------------------------------------------------------
# Sidebar: only specs the selected brand actually shipped
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Phone specifications")
    st.caption(
        "Options are limited to specs this brand actually shipped in the "
        "training data, so you cannot build an Apple phone with a Snapdragon."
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

    choices = choices_for(brand)
    profile = profile_for(brand)

    all_processors = choices.get("processor_brand_all") or choices["processor_brand"]
    common_processors = choices.get("processor_brand") or all_processors
    processor_counts = choices.get("processor_brand_counts") or {}

    show_all_processors = st.toggle(
        "Show rare processor families",
        key="show_all_processors",
        disabled=len(all_processors) == 1,
        help=(
            "Off: only the families that cover most of this brand's phones. "
            "On: every family that appears in the training data."
        ),
    )

    processor_options = (
        all_processors if show_all_processors else common_processors
    )
    default_processor = profile.get("processor_brand")
    if default_processor not in processor_options:
        default_processor = processor_options[0]
    if st.session_state.get("processor_brand") not in processor_options:
        st.session_state["processor_brand"] = default_processor

    processor_brand = st.selectbox(
        "Processor family",
        processor_options,
        key="processor_brand",
        format_func=lambda value: label_for(PROCESSOR_LABELS, value),
        disabled=len(processor_options) == 1,
    )

    if len(all_processors) > len(common_processors) and not show_all_processors:
        st.caption(
            f"{label_for(BRAND_LABELS, brand)}: showing the "
            f"{len(common_processors)} most common of {len(all_processors)} "
            "processor families in the training data."
        )
    elif len(all_processors) == 1:
        st.caption(
            f"{label_for(BRAND_LABELS, brand)}: only "
            f"{label_for(PROCESSOR_LABELS, all_processors[0])} appears in the "
            "training data."
        )

    tier_options = tier_options_for(choices, processor_brand)
    if st.session_state.get("processor_tier") not in tier_options:
        st.session_state["processor_tier"] = int(
            nearest(
                tier_options,
                profile.get("processor_tier", 2),
                tier_options[0],
            )
        )
    processor_tier = st.selectbox(
        "Processor tier",
        tier_options,
        key="processor_tier",
        format_func=lambda value: TIER_LABELS.get(int(value), str(value)),
        disabled=len(tier_options) == 1,
    )

    ram = st.select_slider(
        "RAM (GB)",
        options=choices["ram_capacity"],
        key="ram",
        format_func=format_number,
        disabled=len(choices["ram_capacity"]) == 1,
    )

    storage = st.select_slider(
        "Storage (GB)",
        options=choices["internal_memory"],
        key="storage",
        format_func=format_number,
        disabled=len(choices["internal_memory"]) == 1,
    )

    rear_camera = st.select_slider(
        "Rear camera (MP)",
        options=choices["primary_camera_rear"],
        key="rear",
        format_func=format_number,
        disabled=len(choices["primary_camera_rear"]) == 1,
    )

    front_camera = st.select_slider(
        "Front camera (MP)",
        options=choices["primary_camera_front"],
        key="front",
        format_func=format_number,
        disabled=len(choices["primary_camera_front"]) == 1,
    )

    has_5g = st.toggle(
        "5G",
        key="has_5g",
        disabled=len(choices["has_5g"]) == 1,
    )

    st.button(
        "Reset to brand profile",
        on_click=apply_brand_preset,
        args=(brand,),
        width="stretch",
    )

    adv = st.session_state.setdefault("adv_values", {})

    if advanced:
        st.divider()
        st.subheader("Advanced")

        screen_options = choices["screen_size"]
        if "adv_screen" not in st.session_state:
            st.session_state["adv_screen"] = adv.get(
                "screen_size", screen_options[0]
            )
        if len(screen_options) == 1:
            screen_size = float(screen_options[0])
            st.caption(
                f"Screen size: {screen_size:g} in "
                "(the only value this brand shipped)"
            )
        else:
            screen_size = st.select_slider(
                "Screen size (inches)",
                options=screen_options,
                key="adv_screen",
                format_func=lambda value: f"{value:g}",
            )

        resolution_options = resolution_options_for(brand)
        if "adv_resolution" not in st.session_state:
            st.session_state["adv_resolution"] = adv.get(
                "resolution", resolution_options[0]
            )
        resolution_label_value = st.selectbox(
            "Screen resolution",
            resolution_options,
            key="adv_resolution",
            disabled=len(resolution_options) == 1,
        )

        expandable_options = choices["extended_memory_available"]
        if "adv_expandable" not in st.session_state:
            st.session_state["adv_expandable"] = bool(
                adv.get("expandable", True)
            )
        expandable = st.toggle(
            "microSD card slot",
            key="adv_expandable",
            disabled=len(expandable_options) == 1,
        )

        st.session_state["adv_values"] = {
            "screen_size": float(screen_size),
            "resolution": resolution_label_value,
            "expandable": bool(expandable),
        }
    else:
        screen_size = float(adv.get("screen_size", choices["screen_size"][0]))
        resolution_label_value = adv.get(
            "resolution", resolution_options_for(brand)[0]
        )
        expandable = bool(adv.get("expandable", True))

# ---------------------------------------------------------------------------
# Feature row and prediction
# ---------------------------------------------------------------------------
def build_row(
    brand,
    processor_brand,
    processor_tier,
    ram,
    storage,
    rear_camera,
    front_camera,
    has_5g,
    screen_size,
    resolution_label_value,
    expandable,
):
    profile = profile_for(brand)
    row = {column: 0.0 for column in columns}

    for column in numeric_features:
        if column in row:
            row[column] = float(
                profile.get(column, global_defaults.get(column, 0.0))
            )

    width, height = parse_resolution(resolution_label_value)
    row["processor_tier"] = float(processor_tier)
    row["ram_capacity"] = float(ram)
    row["internal_memory"] = float(storage)
    row["primary_camera_rear"] = float(rear_camera)
    row["primary_camera_front"] = float(front_camera)
    row["has_5g"] = float(bool(has_5g))
    row["screen_size"] = float(screen_size)
    row["extended_memory_available"] = float(bool(expandable))
    row["screen_width_px"] = float(width)
    row["screen_height_px"] = float(height)
    row["screen_pixels_mp"] = round(width * height / 1_000_000, 2)

    row[f"brand_name_{brand}"] = 1.0
    row[f"processor_brand_{processor_brand}"] = 1.0

    os_name = profile.get("os", "Android")
    if f"os_{os_name}" not in columns:
        os_name = "Android"
    row[f"os_{os_name}"] = 1.0

    return pd.DataFrame([row]).reindex(columns=columns, fill_value=0.0)


def profile_row(brand):
    profile = profile_for(brand)
    choices = choices_for(brand)
    processor_options = choices["processor_brand"]
    processor = (
        profile["processor_brand"]
        if f"processor_brand_{profile['processor_brand']}" in columns
        else processor_options[0]
    )
    tier_options = tier_options_for(choices, processor)
    return build_row(
        brand,
        processor_brand=processor,
        processor_tier=int(
            nearest(
                tier_options,
                profile.get("processor_tier", 2),
                tier_options[0],
            )
        ),
        ram=nearest(
            choices["ram_capacity"],
            profile.get("ram_capacity", 8),
            choices["ram_capacity"][0],
        ),
        storage=nearest(
            choices["internal_memory"],
            profile.get("internal_memory", 128),
            choices["internal_memory"][0],
        ),
        rear_camera=nearest(
            choices["primary_camera_rear"],
            profile.get("primary_camera_rear", 12),
            choices["primary_camera_rear"][0],
        ),
        front_camera=nearest(
            choices["primary_camera_front"],
            profile.get("primary_camera_front", 8),
            choices["primary_camera_front"][0],
        ),
        has_5g=bool(round(float(profile.get("has_5g", 1)))),
        screen_size=nearest(
            choices["screen_size"],
            profile.get("screen_size", 6.5),
            choices["screen_size"][0],
        ),
        resolution_label_value=profile_resolution_label(brand),
        expandable=bool(
            round(float(profile.get("extended_memory_available", 1)))
        ),
    )


def estimate(brand, values):
    """Return band, smoothed probabilities, and a responsive price estimate."""
    X_new = build_row(
        brand,
        values["processor_brand"],
        values["processor_tier"],
        values["ram"],
        values["storage"],
        values["rear"],
        values["front"],
        values["has_5g"],
        values["screen_size"],
        values["resolution"],
        values["expandable"],
    )

    leaf = int(model.apply(X_new)[0])

    counts = leaf_class_counts.get(leaf)
    if counts:
        probabilities = {
            band: (counts["counts"].get(band, 0) + SMOOTHING_ALPHA)
            / (counts["n"] + SMOOTHING_ALPHA * len(order))
            for band in order
        }
    else:
        raw = dict(zip(model.classes_, model.predict_proba(X_new)[0]))
        probabilities = {band: float(raw.get(band, 0.0)) for band in order}

    prediction = max(order, key=lambda band: probabilities[band])
    confidence = probabilities[prediction]

    class_stats = class_price_stats.get(prediction)
    leaf_info = leaf_price_stats.get(leaf, {})
    leaf_band = (leaf_info.get("by_class") or {}).get(prediction)
    stats = leaf_band or class_stats or leaf_info

    base_price = float(stats.get("p50") or ((overall_low + overall_high) / 2))

    if price_model is not None:
        delta = float(price_model.predict(X_new)[0]) - float(
            price_model.predict(profile_row(brand))[0]
        )
        point = base_price * float(np.exp(delta))
    else:
        point = base_price

    point = min(max(point, overall_low), overall_high)

    if leaf_band and class_stats:
        low_stats = max(float(leaf_band["p25"]), float(class_stats["p25"]))
        high_stats = min(float(leaf_band["p75"]), float(class_stats["p75"]))
    elif stats:
        low_stats = float(stats.get("p25", point * 0.9))
        high_stats = float(stats.get("p75", point * 1.1))
    else:
        low_stats = point * 0.9
        high_stats = point * 1.1

    if low_stats >= high_stats:
        low_stats = float(stats.get("p25", point * 0.9))
        high_stats = float(stats.get("p75", point * 1.1))

    # Keep the band data-driven but give it a minimum width relative to the
    # estimate, so cheaper Android phones get a visible band that also moves
    # with storage, RAM and cameras instead of collapsing to a point.
    half_width = max(
        1000.0,
        (high_stats - low_stats) / 2.0,
        point * 0.15,
    )
    low = max(overall_low, point - half_width)
    high = min(overall_high, point + half_width)

    point = round_to_500(point)
    low = min(round_to_500(low), point)
    high = max(round_to_500(high), point)

    return {
        "band": prediction,
        "probabilities": probabilities,
        "confidence": confidence,
        "leaf": leaf,
        "point": point,
        "low": low,
        "high": high,
        "X": X_new,
    }


current_values = {
    "processor_brand": processor_brand,
    "processor_tier": processor_tier,
    "ram": ram,
    "storage": storage,
    "rear": rear_camera,
    "front": front_camera,
    "has_5g": has_5g,
    "screen_size": screen_size,
    "resolution": resolution_label_value,
    "expandable": expandable,
}

result = estimate(brand, current_values)
profile = profile_for(brand)
brand_median = float(profile.get("median_price") or result["point"])
profile_n = int(profile.get("n", 0))

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
st.title("Mobile Price Band Predictor")
st.write(
    "Estimate a phone's price band from its specifications. A Decision Tree "
    "trained on **840 Smartprix phones** (INR), plus a continuous price model."
)

if profile_n:
    st.caption(
        f"Starting profile: the median of **{profile_n} "
        f"{label_for(BRAND_LABELS, brand)} phones**. Every control is limited "
        "to specs this brand actually shipped."
    )

if 0 < profile_n < 5:
    st.warning(
        f"{label_for(BRAND_LABELS, brand)} has only {profile_n} phone(s) in the "
        "training data. The preset and price estimate are a rough guide."
    )

metric_cols = st.columns(2)
metric_cols[0].metric("Price band", FRIENDLY[result["band"]])
metric_cols[1].metric("Likelihood", f"{result['confidence']:.0%}")

price_band_card(result, brand_median)
st.caption(
    "The band is the middle 50% of similar training phones, centred on this "
    "phone's specs. Storage, RAM, cameras, screen and 5G move it; the point "
    "estimate inside the band comes from the companion log-price model."
)

st.markdown("**Class probabilities**")
probability_bars(result["probabilities"], order)
st.caption(
    "Likelihood is a Laplace-smoothed share of the training phones in this "
    "tree leaf, so a pure leaf cannot claim 100%."
)

with st.expander("Processor compatibility (scanned from the training data)"):
    examples = choices.get("processor_examples") or {}
    model_examples = choices.get("model_examples") or {}
    compatibility_rows = []
    for processor in all_processors:
        compatibility_rows.append(
            {
                "Processor family": label_for(PROCESSOR_LABELS, processor),
                "Training phones": int(processor_counts.get(processor, 0)),
                "Example phones": ", ".join(
                    model_examples.get(processor, [])[:2]
                ) or "—",
                "Example chips": ", ".join(examples.get(processor, [])[:2]) or "—",
                "In default list": (
                    "yes" if processor in common_processors else "rare"
                ),
            }
        )
    st.dataframe(
        pd.DataFrame(compatibility_rows),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        f"Only families that appear on {label_for(BRAND_LABELS, brand)} phones "
        "in the training data are listed. Apple therefore cannot be paired "
        "with Snapdragon. Turn on 'Show rare processor families' in the "
        "sidebar to expose the rare rows."
    )

with st.expander("What actually moves the estimate?"):
    impact_specs = [
        ("Processor family", "processor_brand", processor_options),
        ("Processor tier", "processor_tier", tier_options),
        ("RAM (GB)", "ram", choices["ram_capacity"]),
        ("Storage (GB)", "storage", choices["internal_memory"]),
        ("Rear camera (MP)", "rear", choices["primary_camera_rear"]),
        ("Front camera (MP)", "front", choices["primary_camera_front"]),
        ("5G", "has_5g", choices["has_5g"]),
        ("Screen size", "screen_size", choices["screen_size"]),
        ("microSD", "expandable", choices["extended_memory_available"]),
        ("Resolution", "resolution", resolution_options_for(brand)),
    ]

    impact_rows = []
    for label, key, options in impact_specs:
        if len(options) < 2:
            continue
        prices = []
        for option in options:
            trial = dict(current_values)
            trial[key] = option
            if key == "processor_brand":
                allowed_tiers = tier_options_for(choices, option)
                trial["processor_tier"] = nearest(
                    allowed_tiers,
                    current_values["processor_tier"],
                    allowed_tiers[0],
                )
            prices.append(estimate(brand, trial)["point"])
        impact_rows.append(
            {
                "Spec": label,
                "Low": min(prices),
                "High": max(prices),
                "Change": max(prices) - min(prices),
            }
        )

    impact_rows.sort(key=lambda row: row["Change"], reverse=True)
    if impact_rows:
        display = pd.DataFrame(impact_rows)
        display["Low"] = display["Low"].map(lambda value: f"₹{value:,.0f}")
        display["High"] = display["High"].map(lambda value: f"₹{value:,.0f}")
        display["Change"] = display["Change"].map(lambda value: f"₹{value:,.0f}")
        st.dataframe(display, hide_index=True, width="stretch")
        st.caption(
            "Each row changes one spec while holding every other spec fixed. "
            "The estimate uses both the tree leaf and the price model, so "
            "storage can move the price even when it does not move the band."
        )
    else:
        st.caption(
            "This brand has only one recorded value for every control, so "
            "there is nothing to vary."
        )

with st.expander("What was sent to the model?"):
    st.dataframe(
        result["X"].T.rename(columns={0: "value"}),
        height=420,
        width="stretch",
    )

with st.expander("About the model and its limitations"):
    metrics = bundle["metrics"]
    price_line = ""
    if price_metrics:
        price_line = (
            f"- **Price estimate error:** MAE ₹{price_metrics['mae']:,.0f}, "
            f"MAPE {price_metrics['mape']:.1f}% on the held-out phones.\n"
        )

    st.markdown(
        f"""
- **Band model:** one Decision Tree (`criterion=entropy`, depth
  {metrics.get('depth', '?')}, {metrics.get('n_leaves', '?')} leaves).
- **Training data:** 840 phones, 672 train / 168 test.
- **Test accuracy:** {metrics['test_accuracy']:.1%} — about 3 in 4 phones are
  placed in the correct band.
- **Post-pruning:** `ccp_alpha={metrics.get('ccp_alpha', '?')}` keeps the tree
  from memorising tiny groups of training phones.
{price_line}- **Estimated price:** starts from the median price of training phones in
  the same tree leaf and band, then applies a log-price regression. Storage,
  RAM, cameras, screen size, resolution and 5G move it.
- **Likelihood:** Laplace-smoothed leaf share (`alpha={SMOOTHING_ALPHA}`), so
  a pure leaf shows less than 100%.
- **Allowed specs:** the sidebar only offers values each brand actually
  shipped in the training data. Apple therefore has no Snapdragon option.
- **Battery:** not exposed as a control. In this dataset, bigger batteries are
  more common on cheaper phones and do not raise the price estimate once the
  other specs are known.
- **Caveat:** this is a teaching project, not a price quote. Some brands have
  very few training phones, and the likelihood is not a calibrated
  probability.
"""
    )

st.caption(
    "Built with scikit-learn + Streamlit · Data: Smartprix snapshot · "
    "Run `python src/train.py` to rebuild the model."
)
