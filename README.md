# Mobile Price Band Predictor

A beginner-friendly machine learning project that predicts whether a phone is
**budget**, **mid-range**, **upper-mid** or **flagship** from its specifications.
It uses a single **Decision Tree**, explains every step in a notebook, and ends
in an interactive **Streamlit** demo.

The project is deliberately honest: it shows where the model works, where it
fails, and why. It is a teaching project, not a price quote.

**Test accuracy: 76.2%** · 840 phones · 56 features · 4 balanced classes

---

## Table of contents

1. [What this project does](#1-what-this-project-does)
2. [The dataset](#2-the-dataset)
3. [How the target was created](#3-how-the-target-was-created)
4. [How the model works](#4-how-the-model-works)
5. [Results](#5-results)
6. [The Streamlit app](#6-the-streamlit-app)
7. [The "impossible phone" lesson](#7-the-impossible-phone-lesson)
8. [Limitations](#8-limitations)
9. [Project structure](#9-project-structure)
10. [How to run](#10-how-to-run)
11. [Reproducibility](#11-reproducibility)
12. [Lessons learned](#12-lessons-learned)
13. [Possible next steps](#13-possible-next-steps)

---

## 1. What this project does

- Takes a phone's specs (brand, chip, RAM, storage, battery, cameras, screen,
  connectivity) and predicts its **price band**.
- Treats the problem as **classification**, not exact price regression: four
  balanced bands are easier to learn and easier to explain.
- Trains a **Decision Tree** so every prediction can be traced through a path of
  yes/no questions.
- Serves the model in a Streamlit app that loads a realistic phone for each
  brand and updates the prediction as you change specs.

---

## 2. The dataset

**File:** `data/smartprix_final.csv`
**Source:** a snapshot scraped from [Smartprix](https://www.smartprix.com/)
(prices in Indian rupees, INR).

| Stage | Shape | Notes |
|---|---|---|
| Raw | 866 × 26 | one row per phone listing |
| Cleaned | 840 × 27 | 0 missing values after cleaning |

Columns include brand, model, price, rating, 5G / NFC / IR, processor name,
processor brand, cores, clock speed, RAM, storage, battery, fast charging,
screen size, resolution, refresh rate, camera counts, camera megapixels, OS and
microSD support.

### Cleaning decisions

| Step | Rows affected | Why |
|---|---|---|
| Drop rows with missing rating / processor fields | −21 | central columns; inventing them would be worse |
| Drop duplicate rows | 0 | kept for safety |
| `fast_charging = 0` when unavailable | — | 0 W is the true value |
| Drop rows with unknown fast-charging wattage | −5 | only 5 rows; no honest fill |
| Drop `extended_upto` | column | 38.8% missing and not a core price driver |
| Parse resolution into width, height, megapixels | — | turns text into numeric features |

The result is **840 phones across 28 brands**, with no missing values. Of those,
26 brands appear in the training split and therefore get an app profile; HTC
and Wings fall only in the test split, so they cannot be selected in the demo.

---

## 3. How the target was created

Price is continuous, so it was turned into four equal-sized groups with
`pandas.qcut(price, q=4)`:

| Band | Price range (INR) | Phones |
|---|---|---|
| Budget | ₹4,190 – ₹10,640 | 210 |
| Mid-range | ₹10,826 – ₹16,999 | 210 |
| Upper-mid | ₹17,082 – ₹27,999 | 211 |
| Flagship | ₹28,499 – ₹1,99,900 | 209 |

**Why quartiles?** They give balanced classes and avoid inventing arbitrary
cut-offs. The trade-off is that the labels are **relative to this dataset**:
"flagship" means the most expensive 25% of *these* phones, not a universal
market definition. These boundaries are saved in the model bundle and shown in
the app.

---

## 4. How the model works

1. **Split first.** An 80/20 stratified split with `random_state=42` gives
   672 training phones and 168 test phones. The test set is untouched until the
   final evaluation.
2. **Encode safely.** One-hot encoding is fitted on the training set only, then
   applied to the test set. This prevents test categories from leaking into
   training.
3. **Engineer processors.** Messy labels are normalised to seven chip brands
   (Snapdragon, Dimensity, Helio, Exynos, Tensor, Apple, Unisoc) and an ordinal
   **processor tier** (1 = entry level … 4 = flagship).
4. **Drop `rating`.** Rating correlates strongly with price (Spearman 0.87),
   is not known at launch, and did not improve test accuracy. Keeping it would
   leak the answer.
5. **Tune with cross-validation.** `GridSearchCV` tries 352 combinations with
   5-fold CV **on the training set only**. The winner is
   `criterion="entropy"`, `max_depth=10`.
6. **Prune the tree.** Cost-complexity pruning (`ccp_alpha=0.005`) removes
   splits that do not pay for themselves. Leaves drop from **129 → 77**, train
   accuracy drops from 94.4% → 88.2%, and test accuracy stays at **76.2%**.
   The pruned tree is less certain, but far more honest.

### Feature importance (top 8)

| Feature | Importance |
|---|---|
| `extended_memory_available` | 27.68% |
| `screen_pixels_mp` | 14.66% |
| `ram_capacity` | 7.84% |
| `processor_tier` | 6.58% |
| `primary_camera_front` | 6.46% |
| `screen_size` | 4.08% |
| `fast_charging` | 3.51% |
| `has_5g` | 3.28% |

Grouped: processor features ≈ 12.9%, brand dummies ≈ 4.8%.

> **Note:** importance shows what this tree *uses*, not what causes price.
> `extended_memory_available` is a proxy for market segment, not a reason a
> phone costs more.

---

## 5. Results

Evaluated once on the 168 held-out phones:

| Metric | Value |
|---|---|
| Train accuracy | 88.2% |
| **Test accuracy** | **76.2%** |
| Macro F1 | 0.761 |
| 5-fold CV (training data) | 72.3% ± 3.9% |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Budget | 0.787 | 0.881 | 0.831 | 42 |
| Mid-range | 0.638 | 0.714 | 0.674 | 42 |
| Upper-mid | 0.743 | 0.619 | 0.675 | 42 |
| Flagship | 0.897 | 0.833 | 0.864 | 42 |

**How to read this:** roughly **3 in 4** phones land in the right band.
Budget and flagship are easiest; mid-range and upper-mid are confused most
often, which makes sense because their prices touch at the boundary.

**An honest comparison.** The unlimited-depth baseline scored 77.4% on the
test set — slightly *higher* than the pruned tree. But it scored 99.9% on
training data, a 22-point overfitting gap, and its probabilities were mostly
0% or 100%. The pruned tree was chosen for **generalisation and honesty**, not
for squeezing out another 1% on one split. This is a useful lesson: always look
at the train/test gap, not only test accuracy.

### Figures

| | |
|---|---|
| ![Class balance](images/01_class_balance.png) | ![Feature histograms](images/02_feature_histograms.png) |
| Class balance | Feature distributions |
| ![Correlation heatmap](images/03_correlation_heatmap.png) | ![RAM vs category](images/04_ram_vs_category.png) |
| Correlation heatmap | RAM vs price band |
| ![5G share](images/05_5g_share.png) | ![Confusion matrix](images/06_confusion_matrix_baseline.png) |
| 5G share by band | Baseline confusion matrix |
| ![Depth curve](images/07_depth_curve.png) | ![Feature importances](images/08_feature_importances.png) |
| Depth vs accuracy | Feature importances |

![Decision tree, first three levels](images/09_tree_depth3.png)

---

## 6. The Streamlit app

Run it with:

```bash
streamlit run app/streamlit_app.py
```

Then open **http://localhost:8501**.

### What the UI does

- **Basics** (always visible): brand, processor family, processor tier, RAM,
  storage, rear camera, front camera, 5G.
- **Advanced** (toggle): screen size, resolution, microSD slot.
- The **processor family** dropdown is data-driven: only families that brand
  actually shipped appear. The two most common are shown by default; a
  **Show rare processor families** toggle reveals the rest.
- Shows the **price band**, a prominent **rupee band** with its point estimate
  and change from the brand median, the model likelihood, and a probability bar
  for every band.
- A **processor compatibility** expander lists every family for the selected
  brand, with training-phone counts and example phones and chips.
- An **impact table** changes one spec at a time and shows how many rupees it
  moves the estimate. For the default Samsung it reads: storage ₹24,000,
  processor tier ₹17,500, front camera ₹16,500, RAM ₹13,500, resolution
  ₹11,000, 5G ₹6,500.
- An expander reveals the exact 56-value feature row sent to the model.

### Why the price band moves now

The Decision Tree answers "which band?". A separate **log-price regression**
answers "roughly how much?". The estimate starts from the median price of
training phones in the same tree leaf and band, then applies the regression's
relative change. Storage, RAM, cameras, screen size, resolution and 5G all move
it.

The card is the main output: a low–high band with the point estimate inside it.
The band is the middle 50% of similar training phones, centred on the
spec-adjusted point, with a floor of 15% of the point so cheaper phones do not
collapse back to a single number.

Examples, shown as **band (point)**:

| Change | Apple | Samsung |
|---|---|---|
| Default profile | ₹58,500–₹79,500 (₹69,000) | ₹17,500–₹23,500 (₹20,500) |
| Storage 128 GB | ₹51,500–₹72,500 (₹62,000) | — |
| Storage 512 GB | ₹72,500–₹98,000 (₹85,500) | ₹24,000–₹32,500 (₹28,000) |
| Rear camera to max allowed | ₹60,000–₹81,500 (₹70,500; 48 MP) | ₹19,000–₹26,000 (₹22,500; 200 MP) |
| RAM to max allowed | ₹62,500–₹84,500 (₹73,500; 8 GB) | ₹20,000–₹27,000 (₹23,500; 12 GB) |

The regression uses **positive coefficients**, so more storage, RAM or camera
megapixels cannot lower the estimate. The band can stay in the same category
while its rupees move: a 512 GB Samsung is still upper-mid, but it costs more
than a 128 GB one. That is the intended behaviour.

### Why the band is not the full class range

Showing each band's full min–max made "flagship" read ₹28,499–₹1,99,900,
because one 1 TB iPhone stretches the top. The bundle stores the **middle 50%**
of prices for each band and for each tree leaf (`class_price_stats`,
`leaf_price_stats`). The app takes the width of their overlap and centres it on
the current estimate, so the band stays crisp and travels with the specs.

### Why the likelihood is no longer 100%

A pruned tree can still end in a pure leaf. The app smooths the leaf's class
counts with a small Laplace prior (`alpha=0.5`), so a leaf with only flagship
phones reports about **97%**, not 100%. This is a presentation choice, not a
calibrated probability, and the app says so.

### Why some fields were removed

The sidebar only shows controls that change either the band or the price
estimate for a meaningful number of brands:

- **Removed:** OS (implied by the brand), refresh rate, NFC, IR blaster, fast
  charging, and battery capacity. Battery is the surprise: in this dataset
  bigger batteries are more common on cheaper phones and do not raise the price
  estimate once the other specs are known.
- **Kept:** storage and rear camera are back because the price model responds
  to them even when the tree's band does not.

Every hidden field is filled from the brand's median profile.

### Brand presets and valid options

Selecting a brand loads that brand's **median profile** from the training data
(`brand_profiles`). It also restricts every dropdown to values the brand
actually shipped (`brand_choices`):

- **Apple:** only Apple chips and tiers 3–4 (23 training phones).
- **Samsung:** Exynos (46) and Snapdragon (32) by default. Dimensity (14),
  Helio (13) and Unisoc (2) also exist in the data; they appear only when
  **Show rare processor families** is on.
- **Google:** Tensor (6) and Snapdragon (1).
- **BlackBerry:** Snapdragon and tier 2 (its real Key2-style profile).
- The processor **tier** list follows the chosen family. Samsung Snapdragon
  offers tiers 2–4, while Exynos offers 1–4.
- Storage, RAM, cameras, screen size, resolution, 5G and microSD come from the
  same observed sets.

This is why an Apple phone with a Snapdragon is no longer possible: the option
does not exist. The processor-compatibility expander shows exactly which
families were scanned for the selected brand. Rare brands with fewer than five
training phones show a warning that their preset is only a rough guide.

Names are displayed professionally (`samsung` → Samsung, `iqoo` → iQOO,
`snapdragon` → Snapdragon, `tensor` → Google Tensor).

---

## 7. The "impossible phone" lesson

An early version of the app changed only the brand and left every other slider
at one global default. Choosing **Apple** therefore produced an Apple with a
5,000 mAh battery, a 32 MP front camera, expandable storage and a 1080p screen
— a phone that no brand actually sells. The tree read those specs and said
**upper-mid**.

The model was not broken: all 31 Apple phones in the dataset are correctly
classified as flagship. The **inputs** were impossible.

The fix was not a new model. It was making the app load a **realistic profile
per brand** before the user starts tweaking, and then **restricting every
option to specs that brand actually shipped**. Choosing Apple now gives
**Flagship**, Samsung gives **Upper-mid**, and Itel gives **Budget**.

The same data check answers the "Apple with a Snapdragon?" question: Apple has
only ever shipped Apple chips in this dataset, so the processor dropdown has
exactly one option. BlackBerry, by contrast, really did ship Snapdragon, so
that combination remains allowed. The app follows the data, not intuition.

**Lesson:** a model's behaviour in production depends as much on the inputs
your UI constructs as on the algorithm itself. If the UI can build an
impossible phone, the model will confidently price an impossible phone.

---

## 8. Limitations

- **Small dataset.** 840 phones is enough to learn broad patterns, not to be
  authoritative. A single tree is high-variance.
- **One snapshot.** Prices move; new chips and models are missing. The data is
  India-specific and in INR.
- **Relative labels.** "Flagship" is the top 25% of this dataset, not a global
  standard. A ₹28,499 phone can be "flagship" here.
- **~1 in 4 test phones are wrong.** Mid-range and upper-mid are confused most.
- **Likelihood is smoothed, not calibrated.** The displayed value is a
  Laplace-smoothed share of the training phones in the final leaf
  (`alpha=0.5`), so a pure leaf reports about 97%, not 100%. It is still not a
  real-world probability.
- **The price estimate is a companion model.** It is a positive linear
  regression on log-price, anchored to the tree leaf's median. It has a test
  MAE of about **₹4,700** and a MAPE of **16.4%**; it is not a quote.
- **Some specs affect the band, others only the price.** Storage almost never
  moves the band, but it moves the price by up to tens of thousands of rupees.
  Rear camera is similar. Battery is hidden because it does not raise the price
  after the other specs are known.
- **Options are restricted to observed combinations.** This prevents impossible
  phones, but it also means rare brands have very few choices. For a brand with
  one training phone, every control is fixed.
- **Brand presets are a UI convenience**, not a rule the model learned.
- **Correlation is not causation.** Feature importance describes the tree, not
  the economy.
- **Not financial advice.** This is a teaching project, not a valuation tool.

---

## 9. Project structure

```
mobile-price-prediction/
├── app/
│   └── streamlit_app.py      # interactive demo
├── data/
│   └── smartprix_final.csv   # raw snapshot (866 × 26)
├── images/                   # plots generated by the notebook
│   ├── 01_class_balance.png
│   ├── 02_feature_histograms.png
│   ├── 03_correlation_heatmap.png
│   ├── 04_ram_vs_category.png
│   ├── 05_5g_share.png
│   ├── 06_confusion_matrix_baseline.png
│   ├── 07_depth_curve.png
│   ├── 08_feature_importances.png
│   ├── 09_tree_depth3.png
│   └── screenshots/          # report-ready screenshots
├── models/
│   └── model.joblib          # tree + feature order + profiles + price stats + metrics
├── notebooks/
│   └── analysis.ipynb        # 15-step walkthrough
├── src/
│   └── train.py              # reproducible training pipeline
├── requirements.txt
├── REPORT.md                 # screenshot pack, tool versions, dataset facts
└── README.md
```

For a submission-ready summary — four captioned screenshots, installed
tool versions, dataset source, and the architecture diagram — see
[`REPORT.md`](REPORT.md).

---

## 10. How to run

### Prerequisites

- Python **3.12** (3.10+ should work; the project was built on 3.12)
- Linux, macOS or Windows
- No GPU needed

### Setup

```bash
cd ~/Documents/mobile-price-prediction

python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Train the model

```bash
python src/train.py
```

This rebuilds the pipeline from the raw CSV and writes `models/model.joblib`.
Expected tail of the output:

```
Train accuracy: 0.8824
Test accuracy : 0.7619
Tree leaves   : 77 (depth 10)
Price estimate: MAE Rs 4,696 | MAPE 16.4% | R2 0.904
Saved model bundle to .../models/model.joblib
Features: 56
Brand choices: 26 brands
```

If the app is already running, stop and restart it after retraining. The app
keys its bundle cache on the model file's modification time, so a retrain
invalidates it automatically; a stale bundle is rejected with an error rather
than silently falling back to every processor.

### Run the app

```bash
streamlit run app/streamlit_app.py
```

Open **http://localhost:8501**. Try switching the brand to **Apple** — it
should say **Flagship**.

### Run the notebook

```bash
jupyter notebook notebooks/analysis.ipynb
```

The notebook walks through all 15 steps with explanations, plots and expected
output. It can also be executed headlessly:

```bash
jupyter nbconvert --to notebook --execute --inplace \
  notebooks/analysis.ipynb --ExecutePreprocessor.timeout=900
```

> Run the commands from the project root. The app resolves paths relative to
> its own file, and the notebook uses `../data/...` and `../images/...`.

---

## 11. Reproducibility

- `random_state=42` is used for the split, the trees, the CV folds and the
  grid search.
- The split happens **before** any learned encoding or imputation.
- The test set is touched only for the final evaluation.
- The model bundle stores everything needed to reproduce a prediction:
  `feature_columns`, `numeric_defaults`, `brand_profiles`, `price_ranges`,
  `class_labels` and `metrics`.
- The app always **reindexes to `feature_columns`**, which prevents silent
  column-order bugs.

Built with `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`,
`joblib`, `jupyter` and `streamlit`. See `requirements.txt`.

---

## 12. Lessons learned

1. **Split before you encode.** Fitting a one-hot encoder on the full dataset
   leaks test categories into training.
2. **Drop leaky features.** `rating` looked predictive because it is almost a
   proxy for price; it also would not exist for a new phone.
3. **Accuracy alone is misleading.** The unpruned tree had 99.9% train accuracy
   and a 22-point overfitting gap. The train/test gap told the real story.
4. **Pruning buys honesty.** Fewer leaves gave the same test accuracy and much
   more believable probabilities.
5. **Tune on CV, evaluate once on test.** Never choose a model by its test
   score.
6. **A model can be right on real data and wrong on impossible inputs.**
   Validate what the UI sends.
7. **Not every slider moves the band.** A sensitivity test over all 26 brand
   profiles showed storage, rear camera, OS, refresh rate, NFC and IR flip the
   band for at most 3 profiles. Storage and rear camera still stay visible
   because the price model responds to them; the rest are filled from the brand
   profile rather than offered as dead controls.
8. **Class labels are choices.** Quartiles are balanced and convenient, but
   they are relative to the dataset, not universal.
9. **Interpretability has limits.** Feature importance is not causation.
10. **Ship the caveats.** A confidence score is not a calibrated probability.
11. **Cached models go stale.** A `@st.cache_resource` keyed only on the model
    path kept serving the old bundle after retraining. It looked like a logic
    bug — Snapdragon for Apple, a frozen price — but it was a cache miss. Key
    the cache on the file's modification time, or reject old bundles loudly.

---

## 13. Possible next steps

- Try a **Random Forest** or gradient boosting (a quick experiment reached
  ~84% test accuracy) while keeping the single tree as the explainable
  baseline.
- **Calibrate** the probabilities with `CalibratedClassifierCV`.
- Collect more flagship and Apple rows to reduce class overlap.
- Repeat the evaluation with **repeated stratified CV** for a stabler estimate.
- Add **SHAP** explanations for individual predictions.
- Package the app with Docker and deploy it.

---

### Attribution

Dataset: a snapshot scraped from **Smartprix**. Used here for educational
purposes. Prices are in Indian rupees and reflect the time of scraping.

Built as a learning project. If you reuse it, keep the limitations section —
they are part of the result.
