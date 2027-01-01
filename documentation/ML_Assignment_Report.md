# VaxTrack-ML: Predicting Missed Childhood Vaccinations in Ethiopia

**Course:** Machine Learning Assignment (Integrated with Senior Project: **VaxTrack**)  
**Department:** Software Engineering, Adama Science and Technology University  
**VaxTrack Requirements Covered:** Chapter 3 `FR-38` (Rule-Based Risk Score), `FR-39` (Trained ML Model Comparison), and `NFR-8` (Privacy — No Real Patient Data in Development)

---

## 1. Title & Problem Definition

### Title
**Predicting Childhood Immunization Default and Missed-Appointment Risk in Ethiopia Using Machine Learning (VaxTrack-ML)**

### What Problem Are We Solving?
In Ethiopian health centers, many children start their vaccinations but miss follow-up doses (such as Penta-3). Health Extension Workers (HEWs) do not have time to visit every family, so they need a **risk score (`0.00` to `1.00`)** showing which children are most likely to miss a vaccine.

We solve this as a **Binary Classification** problem (Yes/No prediction):
- **Input:** Information about the child, mother/guardian, clinic access (antenatal visits, delivery place, walking time to clinic), and phone/media access.
- **Output (`1` = High Risk / Missed, `0` = Completed / Vaccinated):**
  - **Dataset 1 (National — EDHS 2019):** Predicts if a child aged 12–23 months missed their first Pentavalent/DPT1 vaccine (`missed_dpt1`).
  - **Dataset 2 (Regional — Jimma Zone 2022):** Predicts if a child failed to complete all 3 Pentavalent doses (`incomplete_penta3`).
- **Goal (`FR-39`):** Test multiple ML models and prove they perform better than VaxTrack's simple Rule-Based Baseline (`FR-38`).

---

## 2. Datasets: Where & How We Got Them

Because we cannot use private hospital records during development (`NFR-8`), we downloaded **two real, public Ethiopian childhood immunization datasets** from **Figshare**:

1. **2019 EDHS Zero-Dose Vaccination Dataset (National Ethiopia)**
   - **Where:** Figshare ([10.6084/m9.figshare.29432873](https://doi.org/10.6084/m9.figshare.29432873))
   - **File:** `data/raw/Zero_Dose_EDHS_2019.dta`
   - **Size:** **998 children**, **68 columns** (11 regions, urban & rural)
   - **Target:** `missed_dpt1` → **277 missed (27.8%)**, 721 vaccinated (72.2%)

2. **2022 Jimma Zone Childhood Vaccination Dataset (Regional Ethiopia)**
   - **Where:** Figshare ([10.6084/m9.figshare.20309730](https://doi.org/10.6084/m9.figshare.20309730))
   - **File:** `data/raw/Radio_vaccine_Data_13Jul2022.csv`
   - **Size:** **660 raw records** (22 lost to follow-up removed → **638 children analyzed**), **61 raw columns** (includes mobile phone ownership, walking minutes to clinic, ANC visits, and Penta 1–3 history)
   - **Target:** `incomplete_penta3` → **145 incomplete (22.7%)**, 493 received Penta-3 (77.3%) *(reproducing published trial counts: control 211/324, intervention 282/314 vaccinated)*

**How they were downloaded:** Using the Figshare API (`api.figshare.com/v2`) into `data/raw/`.

---

## 3. Data Cleanup & Preprocessing (`src/preprocess.py`)

Real survey data is messy. Here is exactly what we cleaned before training:

### Dataset 1 Cleanup (`Zero_Dose_EDHS_2019.dta` → `data/processed/edhs_2019_cleaned.csv`)
- **Removed IDs & weights:** Dropped household/cluster IDs and survey weights so the model cannot memorize IDs.
- **Removed empty & constant columns:** Dropped `husband_employment` (998/998 missing) and constant columns (`agegroup`, `b5`).
- **Removed data leakage:** Dropped `h3` and `has_card` because they directly reveal whether DPT1 was already recorded on the card.
- **Fixed mixed text/numbers:** Converted `ANC_visits` (`"no antenatal visits"` → `0`, `"don't know"` → `NaN`).
- **Result:** **998 rows × 35 clean columns**.

### Dataset 2 Cleanup (`Radio_vaccine_Data_13Jul2022.csv` → `data/processed/jimma_2022_cleaned.csv`)
- **Dropped lost to follow-up:** Removed 22 children where `Lose_toFollowup` is non-null (outcome unknown), leaving **638 rows**.
- **Corrected Penta-3 target:** `Penta3_604` holds a card date or code `"44"` (card marked, date missing); both count as received (`0`), alongside recall (`how_many_penta_number608f == 3.0`). Blank = not received (`1`).
- **Fixed Excel-corrupted grades:** Restored `Grade_Level210` where Excel turned grade ranges into dates (`"4-Jan"` → `"Grade 1-4"`, `"8-May"` → `"Grade 5-8"`, `"10-Sep"` → `"Grade 9-10"`).
- **Standardized spelling/casing:** Fixed `"urban"`/`"Rural"`, `"protestant"`, `"Chatolic"`, `"boy"`/`"girl"`.
- **Handled missing/unknown codes:** Replaced `99` (unknown) and `"22"` (typo) with `NaN`.
- **Removed data leakage:** Dropped all post-vaccination columns (`Polio*`, `Penta*`, `PCV*`, `Rota*`) after creating `incomplete_penta3`.
- **Result:** **638 rows × 26 clean columns**.

**Verified Preprocessing Run (`src/preprocess.py`):**

![Preprocessing Output](images/step3_preprocessing_output.png)

### Automatic Scaling & Encoding (Done Inside Training Pipeline)
To prevent data leakage, these steps are fit **only on the training data**:
- **Number columns:** Missing values filled with median → scaled with `StandardScaler`.
- **Text/Category columns:** Missing values filled with most common value → converted to numbers with `OneHotEncoder`.

---

## 4. Data Splitting Strategy (`src/common.py`)

We split each dataset into **3 parts** using a **Stratified Split** (keeps the same % of missed vs. completed cases in every part):

| Dataset | Total Rows | Train (70%) — *Model Learns* | Validation (15%) — *Practice Check* | Test (15%) — *Final Exam* |
|---|---:|---:|---:|---:|
| **EDHS 2019** | 998 | 698 | 150 | 150 |
| **Jimma 2022** | 638 | 446 | 96 | 96 |

We also ran **5-Fold Cross-Validation** on the Train set to double-check stability.

---

## 5. Models Tried (One File per Model)

We tested **6 models** in total—starting from VaxTrack's simple rule-based checklist and comparing 5 real ML algorithms:

1. **Rule-Based Baseline (`src/model_1_rule_based.py`):** Simple manual checklist from `FR-38` (adds risk points for 0 ANC visits, home birth, no education, rural/long walk, no phone).
   ![Model 1 Output](images/model_1_rule_based_output.png)
2. **Logistic Regression (`src/model_2_logistic_regression.py`):** Simple, fast linear model that outputs clear risk probabilities.
   ![Model 2 Output](images/model_2_logistic_regression_output.png)
3. **Decision Tree (`src/model_3_decision_tree.py`):** Flowchart-style rules that are easy for nurses to understand.
   ![Model 3 Output](images/model_3_decision_tree_output.png)
4. **Random Forest (`src/model_4_random_forest.py`):** Combines 200 decision trees to reduce errors and rank the most important risk factors.
   ![Model 4 Output](images/model_4_random_forest_output.png)
5. **Gradient Boosting (`src/model_5_gradient_boosting.py`):** Builds trees step by step, each fixing the previous tree's mistakes.
6. **Support Vector Machine — SVM (`src/model_6_svm.py`):** Finds the best boundary separating high-risk and low-risk children.

---

## 6. Evaluation Results & Graphs (`src/train_and_evaluate.py`)

**Verified Comparison Run (`src/train_and_evaluate.py` — Models 1–4 screenshot; tables below updated for Models 1–6):**

![Comparison Run Output](images/train_and_evaluate_output.png)

**What the metrics mean:**
- **Accuracy:** % of all children predicted correctly.
- **Precision:** When the model flags a child as high risk, how often is it right?
- **Recall (Most important for VaxTrack):** Out of all children who **actually** missed their vaccine, how many did the model catch?
- **F1:** Balance between Precision and Recall.
- **ROC-AUC:** Overall ability to rank high-risk children above low-risk children (`0.50` = guessing, `1.00` = perfect).

### 6.1 EDHS 2019 Results — Test Set ($n = 150$)

| Model | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Gradient Boosting** | 0.7533 | 0.5862 | 0.4048 | 0.4789 | **0.8007** |
| **Logistic Regression** | 0.7267 | 0.5122 | 0.5000 | 0.5060 | 0.7868 |
| **SVM (RBF)** | **0.7733** | **0.5870** | **0.6429** | **0.6136** | 0.7826 |
| **Random Forest** | 0.7467 | 0.5435 | 0.5952 | 0.5682 | 0.7760 |
| **Decision Tree** | 0.7000 | 0.4727 | 0.6190 | 0.5361 | 0.7409 |
| **Rule-Based Baseline (FR-38)** | 0.7000 | 0.4717 | 0.5952 | 0.5263 | 0.7079 |

- **Graphs:** [`edhs_model_comparison.png`](../results/figures/edhs_model_comparison.png) | [`edhs_roc_curves.png`](../results/figures/edhs_roc_curves.png) | [`edhs_confusion_matrices.png`](../results/figures/edhs_confusion_matrices.png) | [`edhs_feature_importance.png`](../results/figures/edhs_feature_importance.png)

### 6.2 Jimma Zone 2022 Results — Test Set ($n = 96$)

| Model | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Rule-Based Baseline (FR-38)** | **0.7917** | **0.5500** | 0.5000 | **0.5238** | **0.7479** |
| **SVM (RBF)** | 0.7188 | 0.4242 | **0.6364** | 0.5091 | 0.7432 |
| **Random Forest** | 0.7292 | 0.4167 | 0.4545 | 0.4348 | 0.7248 |
| **Logistic Regression** | 0.6562 | 0.3429 | 0.5455 | 0.4211 | 0.6800 |
| **Gradient Boosting** | 0.7292 | 0.3000 | 0.1364 | 0.1875 | 0.6517 |
| **Decision Tree** | 0.6667 | 0.3077 | 0.3636 | 0.3333 | 0.6219 |

> On this single small test split ($n = 96$, 22 positives), the Rule-Based Baseline is **not** beaten on ROC-AUC, Accuracy, Precision, or F1 (though SVM and Logistic Regression beat it on Recall). Because a single small split has high variance, we also ran **Repeated Stratified 5×5 CV (25 folds)** in `src/tune_and_evaluate.py` (see Section 6.3).

- **Graphs:** [`jimma_model_comparison.png`](../results/figures/jimma_model_comparison.png) | [`jimma_roc_curves.png`](../results/figures/jimma_roc_curves.png) | [`jimma_confusion_matrices.png`](../results/figures/jimma_confusion_matrices.png) | [`jimma_feature_importance.png`](../results/figures/jimma_feature_importance.png)

### 6.3 Repeated Stratified 5×5 CV Robustness Check (`results/robustness_repeated_cv.csv`)

| Model | EDHS 2019 Mean ROC-AUC (± Std) | Jimma 2022 Mean ROC-AUC (± Std) |
|---|---:|---:|
| **Random Forest** | **0.8342 (± 0.0307)** | **0.7366 (± 0.0401)** |
| **Gradient Boosting** | 0.8310 (± 0.0294) | 0.6964 (± 0.0316) |
| **SVM (RBF)** | 0.8309 (± 0.0304) | 0.7142 (± 0.0387) |
| **Logistic Regression** | 0.8194 (± 0.0356) | 0.7094 (± 0.0392) |
| **Decision Tree** | 0.7947 (± 0.0325) | 0.7055 (± 0.0488) |
| **Rule-Based Baseline (FR-38)** | 0.7800 (± 0.0423) | 0.5531 (± 0.0464) |

### 6.4 Final Tuned Models (`results/final_model_results.csv`) & Error Analysis

Selected strictly by **5-fold train CV ROC-AUC** (`src/tune_and_evaluate.py`), with validation-set threshold tuning targeting `recall ≥ 0.60`:

| Dataset | Final Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---:|---:|---:|---:|---:|
| **EDHS 2019** | **Gradient Boosting** | `default 0.50` | 0.7800 | 0.6800 | 0.4048 | 0.5075 | 0.7939 |
| **EDHS 2019** | **Gradient Boosting** | `val-tuned 0.49` | 0.7733 | 0.6538 | 0.4048 | 0.5000 | 0.7939 |
| **Jimma 2022** | **Logistic Regression** | `default 0.50` | 0.6979 | 0.4222 | 0.8636 | 0.5672 | 0.7227 |
| **Jimma 2022** | **Logistic Regression** | `val-tuned 0.42` | 0.6354 | 0.3774 | 0.9091 | 0.5333 | 0.7227 |

- **Additional outputs:** EDA summaries & charts in [`results/eda/`](../results/eda/) (`src/eda.py`), GridSearchCV results in [`results/tuned_models_results.csv`](../results/tuned_models_results.csv), hyperparameters in [`results/best_hyperparameters.json`](../results/best_hyperparameters.json), and subgroup failure cases in [`results/error_analysis.csv`](../results/error_analysis.csv) (`src/error_analysis.py`).

---

## 7. Conclusion & Best Model for VaxTrack

1. **ML beats the Rule-Based Baseline under robust repeated CV (`FR-39`):**
   - On **EDHS 2019**, **Gradient Boosting** achieved the best single-split ROC-AUC (**0.8007** vs. **0.7079**) and **SVM (RBF)** had the best single-split balance (**77.3% accuracy**, **58.7% precision**, **64.3% recall**, **0.6136 F1**). Across **25-fold repeated CV**, **Random Forest** led with **0.8342 (± 0.0307)** vs. baseline **0.7800 (± 0.0423)**.
   - On **Jimma 2022**, the Rule-Based Baseline was **not** beaten on the single small test split ($n = 96$: **0.7479** vs. SVM **0.7432**), but across **25-fold repeated CV** **every ML model beat it strongly** — **Random Forest** led with **0.7366 (± 0.0401)** vs. baseline **0.5531 (± 0.0464)** (+0.1835).
2. **How VaxTrack Uses It:**
   - The best model outputs a risk probability (`0.00–1.00`) into VaxTrack's `RiskAssessment` table (`LOW` < 0.35, `MEDIUM` 0.35–0.65, `HIGH` > 0.65) so HEWs can prioritize home visits (`FR-34`).
