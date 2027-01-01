# VaxTrack-ML

**Machine Learning Risk-Prediction Module for VaxTrack** — an AI-powered childhood vaccination scheduling and SMS reminder system for Ethiopian health facilities.

This repository designs, trains, and evaluates multiple classification models to predict **missed childhood vaccinations** and **immunization dropout risk** (`0.00` to `1.00`), helping **Health Extension Workers (HEWs)** prioritize outreach and follow-up visits.

> **Project Context:** Machine Learning Assignment integrated with the **VaxTrack** Senior Project (Department of Software Engineering, Adama Science and Technology University).  
> **Requirements Covered:** `FR-34` (HEW Follow-Up Prioritization), `FR-38` (Rule-Based Risk Score Baseline), `FR-39` (Trained ML Model Comparison), and `NFR-8` (Privacy — Public Research Data Only in Development).

---

## Table of Contents

1. [Problem Statement & Objectives](#1-problem-statement--objectives)
2. [Pipeline Architecture](#2-pipeline-architecture)
3. [Project Structure](#3-project-structure)
4. [Datasets & Target Definitions](#4-datasets--target-definitions)
5. [Data Preprocessing & Feature Engineering](#5-data-preprocessing--feature-engineering)
6. [Data Splitting & Validation Strategy](#6-data-splitting--validation-strategy)
7. [Models & Algorithms](#7-models--algorithms)
8. [Evaluation Metrics](#8-evaluation-metrics)
9. [Experimental Results & Visual Analysis](#9-experimental-results--visual-analysis)
10. [Setup, Execution & Reproducibility](#10-setup-execution--reproducibility)
11. [Adding a New Model (Contributor Guide)](#11-adding-a-new-model-contributor-guide)
12. [VaxTrack Integration, Privacy & Limitations](#12-vaxtrack-integration-privacy--limitations)
13. [Documentation & References](#13-documentation--references)

---

## 1. Problem Statement & Objectives

### Core Problem
In Ethiopian health centers, many children begin their immunization schedule but miss follow-up doses (such as **Penta-3**), or never receive their first dose (**zero-dose**). Because HEWs have limited time and resources for home visits, they need a data-driven **risk score (`0.00–1.00`)** to identify which children are most likely to miss an upcoming vaccine.

### Problem Formulation
This task is formulated as a **supervised binary classification** problem:

- **Input (`X`):** Child demographics, maternal/household characteristics, healthcare access indicators (ANC visits, place of delivery, walking time to clinic), and media/phone ownership.
- **Output (`y` and predicted probability `p`):**
  - `1` = **High Risk / Missed** (`missed_dpt1` on EDHS 2019; `incomplete_penta3` on Jimma 2022)
  - `0` = **Completed / Vaccinated**
- **Decision Support:** The predicted probability `p ∈ [0.00, 1.00]` maps directly to VaxTrack risk tiers (`LOW`, `MEDIUM`, `HIGH`) for outreach prioritization.

### Objectives
1. Clean and prepare two real-world, open-access Ethiopian immunization datasets without target leakage.
2. Implement VaxTrack's **Rule-Based Baseline (`FR-38`)** as a transparent benchmark.
3. Train and compare **five machine learning classifiers (`FR-39`)** under identical stratified splits and preprocessing pipelines.
4. Evaluate models using clinically relevant metrics (especially **Recall**, **F1-Score**, and **ROC-AUC**) and generate reproducible comparison tables and visualizations.

---

## 2. Pipeline Architecture

```mermaid
flowchart LR
    A["Raw Datasets<br/>(Figshare: EDHS 2019 & Jimma 2022)"] --> B["Data Cleaning &<br/>Target Construction<br/>(src/preprocess.py)"]
    B --> C["Cleaned CSVs<br/>(data/processed/)"]
    C --> D["Stratified Split<br/>70% Train / 15% Val / 15% Test<br/>(random_state=42)"]
    D --> E["Train-Only ColumnTransformer<br/>Numeric: Median + StandardScaler<br/>Categorical: Mode + OneHotEncoder"]
    E --> F["Model Training & 5-Fold CV<br/>(6 Models: Rule-Based + 5 ML)"]
    F --> G["Evaluation & Artifacts<br/>CSV Tables + 8 Figures<br/>(results/)"]
    G --> H["VaxTrack RiskAssessment<br/>LOW / MEDIUM / HIGH Tiers"]
```

Key design principle: **Zero data leakage.** All post-vaccination variables are dropped before modeling, and imputation/scaling/encoding are fit **exclusively** inside each training pipeline (`sklearn.pipeline.Pipeline`).

---

## 3. Project Structure

```text
VaxTrack-ML/
├── data/
│   ├── raw/
│   │   ├── EDHS_2019_README.txt           # Original EDHS 2019 codebook note & DHS citation
│   │   ├── Zero_Dose_EDHS_2019.dta        # Raw national dataset (998 × 68)
│   │   └── Radio_vaccine_Data_13Jul2022.csv # Raw Jimma Zone dataset (660 × 61)
│   └── processed/
│       ├── edhs_2019_cleaned.csv          # Cleaned national dataset (998 × 35)
│       └── jimma_2022_cleaned.csv         # Cleaned regional dataset (660 × 26)
├── documentation/
│   ├── ML_Assignment_Report.md            # Full academic report & methodology
│   ├── Execution_and_Commands_Log.md      # Step-by-step reproducible Git Bash log
│   └── images/                            # Verified terminal run screenshots
├── notebooks/
│   └── VaxTrack_ML_Experiments.ipynb      # Interactive exploration & experiment notebook
├── results/
│   ├── per_model/                         # Individual script outputs (model_1..6_*.csv)
│   ├── model_comparison_edhs.csv          # Combined EDHS 2019 validation & test table
│   ├── model_comparison_jimma.csv         # Combined Jimma 2022 validation & test table
│   └── figures/                           # 8 generated PNG evaluation plots (4 per dataset)
├── src/
│   ├── common.py                          # Shared 70/15/15 split, ColumnTransformer & evaluate_and_save()
│   ├── preprocess.py                      # Raw data cleaning, fixes & target construction
│   ├── model_1_rule_based.py              # Model 1: VaxTrack FR-38 rule-based risk score
│   ├── model_2_logistic_regression.py     # Model 2: Logistic Regression
│   ├── model_3_decision_tree.py           # Model 3: Decision Tree
│   ├── model_4_random_forest.py           # Model 4: Random Forest
│   ├── model_5_gradient_boosting.py       # Model 5: Gradient Boosting
│   ├── model_6_svm.py                     # Model 6: Support Vector Machine (RBF)
│   └── train_and_evaluate.py              # Full benchmark runner + CSV & chart generator
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 4. Datasets & Target Definitions

All experiments use two publicly available, de-identified Ethiopian childhood immunization datasets hosted on **Figshare** (in compliance with `NFR-8`).

| Property | Dataset 1: EDHS 2019 (National) | Dataset 2: Jimma Zone 2022 (Regional) |
|---|---|---|
| **Source (DOI)** | Figshare ([10.6084/m9.figshare.29432873](https://doi.org/10.6084/m9.figshare.29432873)) | Figshare ([10.6084/m9.figshare.20309730](https://doi.org/10.6084/m9.figshare.20309730)) |
| **Raw File** | `data/raw/Zero_Dose_EDHS_2019.dta` | `data/raw/Radio_vaccine_Data_13Jul2022.csv` |
| **Cleaned File** | `data/processed/edhs_2019_cleaned.csv` | `data/processed/jimma_2022_cleaned.csv` |
| **Geographic Scope** | All 11 Ethiopian regions (urban & rural) | Jimma Zone (`0`: 332, `Group1`: 328) |
| **Population** | Children aged 12–23 months | Children in radio-vaccine study |
| **Raw Shape** | 998 rows × 68 columns | 660 rows × 61 columns |
| **Cleaned Shape** | 998 rows × 35 columns (34 features + target) | 660 rows × 26 columns (25 features + target) |
| **Feature Types** | 14 numeric, 20 categorical | 5 numeric, 20 categorical |
| **Target Column** | `missed_dpt1` (Zero-Dose / missed DPT1) | `incomplete_penta3` (did not complete Penta-3) |
| **Class Balance** | `1` (Missed): **277 (27.8%)**<br/>`0` (Vaccinated): **721 (72.2%)** | `1` (Incomplete): **337 (51.1%)**<br/>`0` (Completed): **323 (48.9%)** |
| **Remaining Missing Values** | `ANC_visits_num`: 3 | `Frequencyof_ANCVisits_406`: 58, `Diarrhea_701`: 62, `Difficulty_breathing704`: 25, `Fever_702`: 23, `Cough_703`: 23, `Listen_radio221`: 22, `Listen_radion_drama302`: 22 |

> **Why two datasets?** EDHS 2019 captures **national zero-dose risk** with an imbalanced target (27.8% positive) and community-level factors across 11 regions. Jimma 2022 captures **regional Penta-3 dropout risk** with a balanced target (51.1% positive) and practical clinic-access features such as mobile phone ownership and walking minutes.

<details>
<summary><b>Click to expand: Exact Cleaned Feature Lists</b></summary>

#### EDHS 2019 (`edhs_2019_cleaned.csv` — 34 features + `missed_dpt1`)
- **Numeric (14):** `maternal_age`, `HH_size`, `num_under5`, `birth_last_3yrs`, `birth_order`, `hw1`, `community_HH_size`, `community_womeduc`, `community_medexpo`, `community_WI`, `community_ANC`, `community_Inst_Delivery`, `community_PN_Service`, `ANC_visits_num`
- **Categorical (20):** `region_mother`, `residence`, `Maternal_education`, `mother_religion`, `WI_combined`, `contraceptive_use`, `mother_marital_status`, `sex_child`, `place_delivery`, `PN_Service`, `has_radio`, `has_TV`, `media_exposure`, `community_HH_size_prop`, `community_womeduc_prop`, `community_medexpo_prop`, `community_WI_prop`, `community_ANC_prop`, `community_Inst_Delivery_prop`, `community_PN_Service_prop`
- **Target (1):** `missed_dpt1` (`1` if `dpt1 == "Unvaccinated"`, else `0`)

#### Jimma Zone 2022 (`jimma_2022_cleaned.csv` — 25 features + `incomplete_penta3`)
- **Numeric (5):** `Age_child_inDays203`, `BirthOrder206`, `Age_mother207`, `Walk_NearImmunizationsite216`, `Frequencyof_ANCVisits_406`
- **Categorical (20):** `group`, `Resident_clean`, `Sex_clean`, `Grade_Level_clean`, `Religion_clean`, `Marital_status212`, `DoYou_Own_Electricity217`, `DoYou_Own_Radio`, `DoYou_Own_TV`, `DoYou_Own_Mobile`, `DoYou_Own_Motorcycle`, `DoYou_Own_Livestock_herds218`, `DoYou_Own_FarmLand219`, `Place_delivery_407`, `Listen_radio221`, `Listen_radion_drama302`, `Diarrhea_701`, `Fever_702`, `Cough_703`, `Difficulty_breathing704`
- **Target (1):** `incomplete_penta3` (`0` if `Penta3_604` is recorded & `!= "44"` OR `how_many_penta_number608f == 3.0`, else `1`)

</details>

---

## 5. Data Preprocessing & Feature Engineering

Data preparation is divided into two distinct stages to ensure reproducibility and zero leakage:

### Stage A — Offline Dataset Cleaning (`src/preprocess.py`)

#### EDHS 2019 Cleaning Rules
| Step | Action | Columns / Details |
|---|---|---|
| Deduplication | Remove exact duplicate rows | Verified 998 unique records retained |
| Target construction | Build binary `missed_dpt1` | `1` if `dpt1 == "Unvaccinated"`, else `0` |
| Type parsing | Convert text-mixed `ANC_visits` to numeric `ANC_visits_num` | `"no antenatal visits"` → `0.0`, `"don't know"` → `NaN` |
| Remove IDs & weights | Prevent memorizing identifiers/survey strata | `C_line`, `Cluster_line`, `HH_line`, `Mom_line`, `v005`, `wgt`, `v023`, `_est_m0`–`_est_m3` |
| Remove empty/constant cols | Drop zero-information fields | `b5`, `agegroup`, `husband_employment`, `husband_employment_newcat` (998/998 missing) |
| Remove target leakage | Drop card/DPT1 source fields | `h3`, `has_card`, `has_card_newcat`, original `dpt1`, original `ANC_visits` |
| Remove redundant bins | Drop pre-binned duplicates (`*_cat` / `*_newcat`) | 15 redundant categorical bins dropped where continuous/fine features exist |

#### Jimma Zone 2022 Cleaning Rules
| Step | Action | Columns / Details |
|---|---|---|
| Deduplication | Remove exact duplicate rows | Verified 660 unique records retained |
| Target construction | Build binary `incomplete_penta3` | Completed if card (`Penta3_604` present & `!= "44"`) or recall (`how_many_penta_number608f == 3.0`) |
| Fix Excel corruption | Restore date-mangled values in `Grade_Level210` | `"4-Jan"` → `"Grade 1-4"`, `"8-May"` → `"Grade 5-8"`, `"10-Sep"` → `"Grade 9-10"`, `"7"`/`"8"` → `"Grade 5-8"`, missing → `"No formal education / Missing"` |
| Standardize labels | Fix inconsistent casing & typos | `Resident103` → Title Case; `"boy"`/`"girl"` → `"Male"`/`"Female"`; `"protestant"` → `"Protestant"`; `"Chatolic"` → `"Catholic"` |
| Clean sentinel codes | Replace unknown/typo codes with `NaN` & map radio codes | `"99"` → `NaN` in `Diarrhea_701`, `Difficulty_breathing704`; `"22"` → `NaN` in `DoYou_Own_Kerosine_Lamp`; `Listen_radio221`: `"3"` → `"Sometimes"`, `"4"` → `"Rarely/No"` |
| Remove target leakage | Select only 25 pre-visit/demographic/access features | Drops all post-vaccination columns (`Polio*`, `Penta*`, `PCV*`, `Rota*`) and sparse `Lose_toFollowup` |

*Verified terminal output from `src/preprocess.py`:* [step3_preprocessing_output.png](documentation/images/step3_preprocessing_output.png)

### Stage B — In-Pipeline Transformation (`src/common.py` & `src/train_and_evaluate.py`)
Applied inside `sklearn.pipeline.Pipeline` via `ColumnTransformer`, fit **only on the training fold**:

- **Numeric columns:** `SimpleImputer(strategy="median")` → `StandardScaler()`
- **Categorical columns:** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`

---

## 6. Data Splitting & Validation Strategy

Each dataset is partitioned once with `RANDOM_STATE = 42` using **stratified splitting** (`stratify=y`) so every subset preserves the exact positive/negative class ratio:

| Dataset | Total Rows | Train Set (70%) | Validation Set (15%) | Test Set (15%) |
|---|---:|---:|---:|---:|
| **EDHS 2019** (`missed_dpt1`) | 998 | 698 | 150 | 150 |
| **Jimma 2022** (`incomplete_penta3`) | 660 | 462 | 99 | 99 |

- **Training Set (70%):** Used for fitting the preprocessor and model, plus **5-Fold Stratified Cross-Validation** (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) scored by `roc_auc` to measure stability across folds.
- **Validation Set (15%):** Used during full comparison (`src/train_and_evaluate.py`) to report `Val_Accuracy` and `Val_F1` without touching the final test set.
- **Test Set (15%):** Held-out final evaluation set used to compute all reported test metrics, ROC curves, and confusion matrices.

---

## 7. Models & Algorithms

We evaluate **6 models** — one transparent manual baseline (`FR-38`) and five supervised ML algorithms (`FR-39`). Class imbalance is handled with `class_weight="balanced"` on models that support it natively.

### Model 1: Rule-Based Baseline (`FR-38` — `src/model_1_rule_based.py`)
A deterministic additive risk score clipped to `[0.00, 1.00]`. Predictions are flagged high risk when `score >= 0.50`.

| EDHS 2019 Risk Factor | Weight | Jimma 2022 Risk Factor | Weight |
|---|---:|---|---:|
| `ANC_visits_num == 0` (missing treated as `0`) | `+0.30` | `Frequencyof_ANCVisits_406 <= 1` (missing treated as `0`) | `+0.25` |
| `place_delivery` contains `"home"` | `+0.25` | `Place_delivery_407` contains `"Home"` | `+0.25` |
| `Maternal_education == "no education"` | `+0.20` | `DoYou_Own_Mobile == "No"` | `+0.20` |
| `WI_combined` in `{"poorest", "poorer"}` | `+0.15` | `Walk_NearImmunizationsite216 >= 30` min | `+0.15` |
| `residence == "rural"` | `+0.10` | `Grade_Level_clean` contains `"No formal"` | `+0.15` |
| **Max Possible Score** | **`1.00`** | **Max Possible Score** | **`1.00`** |

### Models 2–6: Machine Learning Classifiers

| # | Model | Script | Key Hyperparameters | Why Included / Trade-offs |
|---:|---|---|---|---|
| **2** | **Logistic Regression** | `src/model_2_logistic_regression.py` | `max_iter=1000`, `class_weight="balanced"`, `random_state=42` | Fast, interpretable linear baseline with well-calibrated probabilities; may miss nonlinear interactions. |
| **3** | **Decision Tree** | `src/model_3_decision_tree.py` | `max_depth=5`, `min_samples_leaf=10`, `class_weight="balanced"`, `random_state=42` | Produces human-readable if/else rules suitable for clinical review; higher variance than ensembles. |
| **4** | **Random Forest** | `src/model_4_random_forest.py` | `n_estimators=200`, `max_depth=8`, `min_samples_leaf=5`, `class_weight="balanced"`, `random_state=42`, `n_jobs=-1` | Bagged tree ensemble that reduces overfitting, captures interactions, and yields feature-importance rankings. |
| **5** | **Gradient Boosting** | `src/model_5_gradient_boosting.py` | `n_estimators=100`, `learning_rate=0.1`, `max_depth=3`, `random_state=42` | Sequential boosting where each tree corrects prior errors; strong ranking (ROC-AUC), sensitive to small noisy sets and no `class_weight`. |
| **6** | **SVM (RBF Kernel)** | `src/model_6_svm.py` | `kernel="rbf"`, `C=1.0`, `probability=True`, `class_weight="balanced"`, `random_state=42` | Finds a smooth nonlinear decision margin in high-dimensional one-hot space; strong accuracy/F1, less interpretable than trees or linear models. |

---

## 8. Evaluation Metrics

Because missing a genuinely at-risk child (**False Negative**) means a missed vaccine and higher disease risk, we look beyond raw Accuracy:

| Metric | Definition | VaxTrack Interpretation |
|---|---|---|
| **Accuracy** | `(TP + TN) / Total` | Overall share of children correctly classified. Can mislead on imbalanced datasets like EDHS 2019 (72.2% negative). |
| **Precision** | `TP / (TP + FP)` | Of children flagged as high risk, how many actually missed a vaccine? Controls unnecessary HEW visits. |
| **Recall** *(Sensitivity)* | `TP / (TP + FN)` | **Critical for VaxTrack:** of all children who actually missed a vaccine, how many did the model catch? |
| **F1-Score** | `2 × (P × R) / (P + R)` | Harmonic mean balancing Precision and Recall. |
| **ROC-AUC** | Area under ROC curve | Threshold-independent ranking ability (`0.50` = random guessing, `1.00` = perfect separation). Used to sort comparison tables. |
| **5-Fold CV ROC-AUC** | Mean ROC-AUC across 5 train folds | Measures generalization stability before looking at the held-out test set. |

---

## 9. Experimental Results & Visual Analysis

All metrics below are reproduced directly from [`results/model_comparison_edhs.csv`](results/model_comparison_edhs.csv) and [`results/model_comparison_jimma.csv`](results/model_comparison_jimma.csv) (generated by `src/train_and_evaluate.py`). Tables are sorted by **Test ROC-AUC**.

### 9.1 EDHS 2019 — Zero-Dose / Missed DPT1 (`n_test = 150`)

| Model | CV ROC-AUC | Val Acc | Val F1 | Test Acc | Test Prec | Test Recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gradient Boosting** | 0.8264 | **0.7733** | 0.6136 | 0.7533 | 0.5862 | 0.4048 | 0.4789 | **0.8007** |
| **Logistic Regression** | 0.8188 | 0.6933 | 0.5577 | 0.7267 | 0.5122 | 0.5000 | 0.5060 | 0.7868 |
| **SVM (RBF)** | **0.8416** | 0.7200 | **0.6182** | **0.7733** | **0.5870** | **0.6429** | **0.6136** | 0.7826 |
| **Random Forest** | 0.8414 | 0.7067 | 0.6000 | 0.7467 | 0.5435 | 0.5952 | 0.5682 | 0.7760 |
| **Decision Tree** | 0.7792 | 0.6800 | 0.5636 | 0.7000 | 0.4727 | 0.6190 | 0.5361 | 0.7409 |
| **Rule-Based Baseline (FR-38)** | — | 0.6933 | 0.5818 | 0.7000 | 0.4717 | 0.5952 | 0.5263 | 0.7079 |

**EDHS 2019 Takeaways:**
- Every ML model outperformed the Rule-Based Baseline on **Test ROC-AUC** (`0.7409–0.8007` vs. `0.7079`).
- **Gradient Boosting** achieved the highest **Test ROC-AUC (`0.8007`, +0.0928 vs. baseline)**, but its default threshold without `class_weight="balanced"` lowered **Recall (`0.4048`)** on the minority positive class.
- **SVM (RBF)** achieved the best overall classification balance: **77.3% Accuracy (+7.3 pp)**, **58.7% Precision (+11.5 pp)**, **64.3% Recall (+4.8 pp)**, and **0.6136 F1 (+0.0873)**, with the highest **5-Fold CV ROC-AUC (`0.8416`)**.

**EDHS 2019 Figures:**
- [Model Comparison](results/figures/edhs_model_comparison.png) · [ROC Curves](results/figures/edhs_roc_curves.png) · [Confusion Matrices](results/figures/edhs_confusion_matrices.png) · [Feature Importance (Random Forest)](results/figures/edhs_feature_importance.png)

---

### 9.2 Jimma Zone 2022 — Incomplete Penta-3 (`n_test = 99`)

| Model | CV ROC-AUC | Val Acc | Val F1 | Test Acc | Test Prec | Test Recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** | **0.7028** | 0.6768 | 0.6596 | 0.6970 | 0.6909 | 0.7451 | 0.7170 | **0.7402** |
| **Logistic Regression** | 0.6729 | **0.6869** | 0.6804 | **0.7172** | **0.7170** | 0.7451 | **0.7308** | 0.7337 |
| **Decision Tree** | 0.6604 | 0.6566 | **0.6909** | 0.6768 | 0.6462 | **0.8235** | 0.7241 | 0.7143 |
| **SVM (RBF)** | 0.6974 | 0.6768 | 0.6596 | 0.6970 | 0.6842 | 0.7647 | 0.7222 | 0.6895 |
| **Gradient Boosting** | 0.6677 | 0.6667 | 0.6733 | 0.6364 | 0.6415 | 0.6667 | 0.6538 | 0.6495 |
| **Rule-Based Baseline (FR-38)** | — | 0.5051 | 0.3636 | 0.5455 | 0.5938 | 0.3725 | 0.4578 | 0.6050 |

**Jimma 2022 Takeaways:**
- Every ML model outperformed the Rule-Based Baseline across **all** test metrics (`+9.1 to +17.2 pp` Accuracy, `+29.4 to +45.1 pp` Recall, `+0.0445 to +0.1352` ROC-AUC).
- **Random Forest** achieved the highest **Test ROC-AUC (`0.7402`, +0.1352 vs. baseline)** and **5-Fold CV ROC-AUC (`0.7028`)**.
- **Logistic Regression** achieved the best **Test Accuracy (`0.7172`, +17.2 pp)**, **Precision (`0.7170`, +12.3 pp)**, and **F1 (`0.7308`, +0.2730)** with **74.5% Recall (+37.3 pp)**.
- **Decision Tree** achieved the highest **Recall (`0.8235`, +45.1 pp)** — catching over 4 out of 5 incomplete Penta-3 cases.

**Jimma 2022 Figures:**
- [Model Comparison](results/figures/jimma_model_comparison.png) · [ROC Curves](results/figures/jimma_roc_curves.png) · [Confusion Matrices](results/figures/jimma_confusion_matrices.png) · [Feature Importance (Random Forest)](results/figures/jimma_feature_importance.png)

---

### 9.3 Key Cross-Dataset Findings
- **Hypothesis Validated (`FR-39`):** Trained ML models consistently outperform the static Rule-Based Baseline (`FR-38`) on both national zero-dose prediction and regional Penta-3 dropout prediction.
- **No Single Model Wins Everything:** Tree ensembles/SVMs shine on nonlinear ranking (`Gradient Boosting`, `Random Forest`, `SVM`), while `Logistic Regression` offers competitive accuracy, strong calibration, and easy interpretability on smaller facility-style datasets like Jimma 2022.
- **Class Weighting Matters:** Balanced class weights prevented the sharp recall drop seen with unweighted `Gradient Boosting` on the imbalanced EDHS 2019 target.

---

## 10. Setup, Execution & Reproducibility

### Prerequisites
- Python `3.10+`
- Git

Core dependencies ([`requirements.txt`](requirements.txt)): `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `nbformat`.

### Step 1 — Clone & Install Dependencies

**Git Bash (Windows):**
```bash
git clone https://github.com/ekram-web/VaxTrack-ML.git
cd VaxTrack-ML
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
```

**PowerShell (Windows):**
```powershell
git clone https://github.com/ekram-web/VaxTrack-ML.git
cd VaxTrack-ML
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
```

### Step 2 — (Optional) Re-download Raw Datasets
The raw files are already committed in `data/raw/`. To fetch them again from Figshare:
```bash
curl -L "https://ndownloader.figshare.com/files/55753145" -o data/raw/EDHS_2019_README.txt
curl -L "https://ndownloader.figshare.com/files/55753148" -o data/raw/Zero_Dose_EDHS_2019.dta
curl -L "https://ndownloader.figshare.com/files/36274959" -o data/raw/Radio_vaccine_Data_13Jul2022.csv
```

### Step 3 — Clean the Raw Data
Generates `data/processed/edhs_2019_cleaned.csv` and `data/processed/jimma_2022_cleaned.csv`:
```bash
.venv/Scripts/python src/preprocess.py
```
Expected summary:
```text
[EDHS 2019] 998 -> 998 rows, 35 cols | Target missed_dpt1=1: 277 (27.8%)
[Jimma 2022] 660 -> 660 rows, 26 cols | Target incomplete_penta3=1: 337 (51.1%)
```

### Step 4 — Run Individual Models
Each script loads the exact same stratified 70/15/15 split (`src/common.py`) and writes its metrics to `results/per_model/<model_slug>.csv`:
```bash
.venv/Scripts/python src/model_1_rule_based.py
.venv/Scripts/python src/model_2_logistic_regression.py
.venv/Scripts/python src/model_3_decision_tree.py
.venv/Scripts/python src/model_4_random_forest.py
.venv/Scripts/python src/model_5_gradient_boosting.py
.venv/Scripts/python src/model_6_svm.py
```

### Step 5 — Run Full Comparison & Generate All Figures
Trains all 6 models, exports `results/model_comparison_edhs.csv` and `results/model_comparison_jimma.csv`, and creates all 8 plots in `results/figures/`:
```bash
.venv/Scripts/python src/train_and_evaluate.py
```

---

## 11. Adding a New Model (Contributor Guide)

To benchmark a new classifier cleanly within the shared evaluation protocol:

1. Pull the latest branch: `git pull`
2. Create `src/model_<n>_<name>.py` using `evaluate_and_save` and `RANDOM_STATE` from `src/common.py`:
   ```python
   """Model <n>: <Display Name>."""

   from sklearn.neighbors import KNeighborsClassifier
   from common import evaluate_and_save

   if __name__ == "__main__":
       evaluate_and_save(
           "model_<n>_<name>",
           "<Display Name>",
           lambda: KNeighborsClassifier(n_neighbors=7),
       )
   ```
3. Run your script to generate `results/per_model/model_<n>_<name>.csv`.
4. Register the same model inside `get_models()` in [`src/train_and_evaluate.py`](src/train_and_evaluate.py) and re-run it to update the comparison CSVs and PNG figures.
5. Commit and push the new script, CSV, and updated figures (`git add`, `git commit`, `git push`).

---

## 12. VaxTrack Integration, Privacy & Limitations

### How VaxTrack Consumes Predictions
The selected model outputs a continuous probability `p ∈ [0.00, 1.00]` stored in VaxTrack's `RiskAssessment` table to guide HEW outreach (`FR-34`):

| Risk Score (`p`) | Tier | Suggested Operational Action |
|---|---|---|
| `< 0.35` | `LOW` | Standard automated SMS vaccination reminder |
| `0.35 – 0.65` | `MEDIUM` | Enhanced SMS follow-up / reminder check |
| `> 0.65` | `HIGH` | Priority flag for HEW outreach / home visit |

### Privacy (`NFR-8`)
- No real hospital or identifiable patient records are stored or used in this repository.
- Only open-access, de-identified public survey datasets from Figshare are included.

### Limitations & Future Work
- **Sample size:** Both datasets are modest (`n = 998` and `n = 660`), so test-set metrics (`n_test = 150` and `99`) carry sampling variance.
- **Cross-sectional surveys:** Data reflects historical survey snapshots rather than longitudinal EHR appointment logs.
- **Feature alignment:** A production VaxTrack model should be retrained on clinic-captured intake features available at registration time.
- **Next steps:** Hyperparameter tuning (e.g., `GridSearchCV`), probability calibration, decision-threshold tuning to optimize Recall at acceptable Precision, and class weighting / XGBoost / LightGBM evaluation.

---

## 13. Documentation & References

- **Full Assignment Report:** [documentation/ML_Assignment_Report.md](documentation/ML_Assignment_Report.md)
- **Step-by-Step Commands Log:** [documentation/Execution_and_Commands_Log.md](documentation/Execution_and_Commands_Log.md)
- **Interactive Notebook:** [notebooks/VaxTrack_ML_Experiments.ipynb](notebooks/VaxTrack_ML_Experiments.ipynb)
- **EDHS 2019 Original Metadata:** [data/raw/EDHS_2019_README.txt](data/raw/EDHS_2019_README.txt)
- **Per-Model CSV Results:** [results/per_model/](results/per_model/)
- **Combined Comparison Tables:** [EDHS 2019](results/model_comparison_edhs.csv) · [Jimma 2022](results/model_comparison_jimma.csv)
- **Generated Charts:** [results/figures/](results/figures/)
- **Dataset Citations:**
  - EDHS 2019 Zero-Dose Study — Figshare DOI: [10.6084/m9.figshare.29432873](https://doi.org/10.6084/m9.figshare.29432873) (originally from [The DHS Program](https://www.dhsprogram.com))
  - Jimma Zone 2022 Childhood Vaccination Study — Figshare DOI: [10.6084/m9.figshare.20309730](https://doi.org/10.6084/m9.figshare.20309730)
