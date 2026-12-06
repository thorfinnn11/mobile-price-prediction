# Project Report Assets

Mobile Price Band Predictor — submission pack.
Everything below is generated from the real project files, not mocked up.

---

## 1. Four screenshots

All four are saved in `images/screenshots/`. They are rendered at 1600 px wide and
are safe to paste into a report or slide deck.

### 1.1 Dataset preview

![Dataset preview](images/screenshots/01_dataset_preview.png)

Shows the raw CSV loaded in the notebook, the engineered price-quartile target,
and the shape change from 866 × 26 raw rows to 840 × 27 cleaned rows.

### 1.2 Decision Tree training code

![Decision Tree training code](images/screenshots/02_decision_tree_code.png)

The exact `src/train.py` block: stratified 80/20 split, the GridSearchCV-selected
hyperparameters (`entropy`, depth 10, `ccp_alpha=0.005`, `random_state=42`), the
fit, and the accuracy prints.

### 1.3 Model accuracy output

![Model accuracy output](images/screenshots/03_accuracy_output.png)

Real terminal output from `python src/train.py`: 0.8824 train accuracy, 0.7619
test accuracy, 77 leaves at depth 10, the full per-class classification report,
and the price-model error (MAE ₹4,696 / MAPE 16.4% / R² 0.904).

### 1.4 Final prediction output

![Final prediction output](images/screenshots/04_prediction_output.png)

The Streamlit app predicting an Apple profile: **Flagship**, price band
**₹58,500 – ₹79,500**, point estimate ₹69,000, 97% likelihood, and the four
smoothed class probabilities.

### If you need screenshots of *your own* screen instead

These four are clean re-renders. To capture the live versions yourself:

| Screenshot | Where to take it |
|---|---|
| Dataset preview | Open `notebooks/analysis.ipynb`, run the cell that calls `.head()` in Step 2. |
| Training code | Open `src/train.py`, scroll to `model = DecisionTreeClassifier(**BEST_PARAMS)`. |
| Accuracy output | Run `python src/train.py` in a terminal and capture the output. |
| Prediction output | Run `streamlit run app/streamlit_app.py`, open `http://localhost:8501`, choose Apple, capture the page. |

To regenerate the packaged images:

```bash
python /tmp/opencode/make_report_images.py
```

The script reads the real CSV, the real `models/model.joblib`, and the real
Streamlit app through `AppTest`, so the numbers cannot drift from the project.

---

## 2. Software and tools used

### 2.1 Versions actually installed in this environment

| Item | Version / answer |
|---|---|
| Python | **3.12.13** |
| Virtual environment | `.venv` (created with `python3.12 -m venv .venv`) |
| Notebook environment | Jupyter Notebook **7.6.6** (`jupyter` 1.1.1, `nbconvert` 7.17.2, `ipykernel` 7.4.0) |
| Demo app | Streamlit **1.68.0** |
| Machine learning | scikit-learn **1.9.1** |
| Data handling | pandas **3.1.2**, NumPy **2.5.5** |
| Plots | Matplotlib **3.11.2**, Seaborn **0.13.2** |
| Model persistence | joblib **1.6.0** |
| Screenshot rendering | Pillow **13.0.0** (report images only) |

`requirements.txt` lists the minimum versions the project needs, not the exact
ones above. Installed versions are what produced the reported metrics.

### 2.2 IDE / editor

There is **no IDE-specific project file** (no `.vscode/`, no `.idea/`). The
project is deliberately editor-agnostic:

- The walkthrough is `notebooks/analysis.ipynb`, executed with **Jupyter
  Notebook**.
- The source files `src/train.py` and `app/streamlit_app.py` are plain Python
  and run from a terminal, so **VS Code, PyCharm, or JupyterLab** all work.
- If your report asks for "IDE used", the honest answer is **Jupyter Notebook
  for analysis plus a terminal/editor for the scripts**. Saying "VS Code" is
  fine only if that is what you actually used to open the files.

### 2.3 Dataset name and source

| Field | Value |
|---|---|
| File | `data/smartprix_final.csv` |
| Raw shape | 866 rows × 26 columns |
| Cleaned shape | 840 rows × 27 columns |
| Contents | Indian smartphone listings: brand, model, price (INR), rating, 5G/NFC/IR, processor name/brand/cores/speed, RAM, storage, battery, charging, screen, resolution, refresh rate, cameras, OS, microSD |
| Source | A snapshot scraped from **Smartprix** (smartprix.com), India, prices in INR |
| Target | `price_category`, created with `pd.qcut(price, q=4)` into budget / mid-range / upper-mid / flagship |

Notes for the report:

- It is **not** a Kaggle download and has no single canonical URL. Describe it
  as a "Smartprix India smartphone snapshot" and keep `data/smartprix_final.csv`
  as the source of truth.
- Labels are **relative quartiles of this snapshot**, so "flagship" means the
  top 25% here, not a global standard. A ₹28,499 phone counts as flagship.
- This is a teaching dataset: 840 rows is enough for broad patterns, not for a
  commercial price oracle. The README states this limitation explicitly.

---

## 3. Project structure and architecture

### 3.1 Folder layout

```
mobile-price-prediction/
├── app/
│   └── streamlit_app.py           # interactive demo (UI + inference)
├── data/
│   └── smartprix_final.csv        # raw snapshot (866 × 26)
├── images/
│   ├── 01_class_balance.png       # EDA plots from the notebook
│   ├── 02_feature_histograms.png
│   ├── 03_correlation_heatmap.png
│   ├── 04_ram_vs_category.png
│   ├── 05_5g_share.png
│   ├── 06_confusion_matrix_baseline.png
│   ├── 07_depth_curve.png
│   ├── 08_feature_importances.png
│   ├── 09_tree_depth3.png
│   └── screenshots/               # the four report screenshots
│       ├── 01_dataset_preview.png
│       ├── 02_decision_tree_code.png
│       ├── 03_accuracy_output.png
│       └── 04_prediction_output.png
├── models/
│   └── model.joblib               # tree + feature order + brand profiles + price model
├── notebooks/
│   └── analysis.ipynb             # 15-step teaching walkthrough
├── src/
│   └── train.py                   # reproducible training pipeline
├── requirements.txt
├── REPORT.md                      # this file
└── README.md                      # full documentation
```

### 3.2 Data flow

```
data/smartprix_final.csv
        │
        ▼
src/train.py
  ├─ clean: drop missing rating/processor, duplicates, unknown charging
  ├─ feature engineering: processor normalisation, tier, resolution, dummies
  ├─ target: price quartiles (budget / mid-range / upper-mid / flagship)
  ├─ stratified 80/20 split (random_state=42, split before encoding)
  ├─ DecisionTreeClassifier (entropy, depth 10, ccp_alpha 0.005)
  ├─ positive LinearRegression on log1p(price)  ← companion price model
  ├─ per-brand median profiles + observed spec/processor choices
  └─ save everything to models/model.joblib
        │
        ├─────────────────────────────┐
        ▼                             ▼
notebooks/analysis.ipynb        app/streamlit_app.py
  (explains every step,          (loads bundle, builds one
   writes images/01–09)           feature row, predicts band
                                  + price band, shows probabilities)
```

### 3.3 Component responsibilities

| Component | Responsibility |
|---|---|
| `data/smartprix_final.csv` | Single source of truth; no synthetic rows. |
| `src/train.py` | Cleaning, feature engineering, split, tree, price model, brand metadata, bundle export. |
| `models/model.joblib` | One versioned artifact: tree, class order, 56 feature columns, per-brand profiles, price statistics, regression, metrics. |
| `app/streamlit_app.py` | Brand-aware inputs, compatibility checks, prediction, price band, probability bars, impact table. |
| `notebooks/analysis.ipynb` | Step-by-step narrative with plots, baselines, pruning, CV, interpretation, and an `AppTest` smoke test. |
| `images/` | Plots generated by the notebook plus report screenshots. |
| `README.md` | Full write-up: method, results, limitations, run instructions, lessons. |
| `REPORT.md` | This submission pack: screenshots, tool versions, dataset facts, architecture. |

### 3.4 Key design decisions

- **Split before encoding.** A stratified 80/20 split happens before any dummy
  encoding or imputation, so test categories never leak into training.
- **Two models, two questions.** The tree answers "which band?"; the linear
  regression on `log1p(price)` answers "roughly how much?". The regression uses
  positive coefficients so better specs cannot lower the estimate.
- **Compatibility comes from data.** Processor options and tiers are restricted
  to combinations observed for that brand in training. Apple offers only Apple
  chips; Samsung defaults to Exynos and Snapdragon, with rarer families behind
  a toggle.
- **Confidence is smoothed.** A Laplace prior (`alpha=0.5`) over leaf class
  counts prevents a pure leaf from claiming 100%.
- **The bundle is versioned and cache-aware.** The app rejects an old bundle
  instead of silently falling back, and keys its cache on the model file's
  modification time.

---

## 4. Where to find the rest

| What you might still need | Where it is |
|---|---|
| Full methodology and results | `README.md` |
| Step-by-step code and explanations | `notebooks/analysis.ipynb` |
| Reproducible training script | `src/train.py` |
| App source | `app/streamlit_app.py` |
| EDA and evaluation plots | `images/01`–`09_*.png` |
| The four report screenshots | `images/screenshots/` |
| Exact installed versions | run `pip freeze` inside `.venv` |
| How to run everything | `README.md` §10, or the commands below |

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/train.py
streamlit run app/streamlit_app.py
```

If your report needs a **live screenshot of your own machine** (for example a
timestamped IDE window), take it at the locations listed in §1. The packaged
images are re-renders of the same real data and outputs, so they are valid for
content, but a proctor may still ask for a screen capture of your environment.
