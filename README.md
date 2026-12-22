# VaxTrack-ML

Machine learning risk-prediction module for **VaxTrack** (an AI-powered childhood vaccination scheduling and SMS reminder system for Ethiopian health facilities).

This repository investigates and compares machine learning models to predict **missed childhood vaccinations** and **immunization dropout risk** so Health Extension Workers (HEWs) can prioritize outreach and follow-up.

---

## Project Structure

```text
VaxTrack-ML/
├── data/
│   ├── raw/                           # Original datasets (EDHS 2019 & Jimma 2022)
│   └── processed/                     # Cleaned CSVs ready for modeling
├── documentation/
│   ├── ML_Assignment_Report.md        # Full methodology, data cleaning, & results report
│   ├── Execution_and_Commands_Log.md  # Step-by-step Git Bash commands log
│   └── images/                        # Verified terminal run screenshots
├── notebooks/
│   └── VaxTrack_ML_Experiments.ipynb  # Interactive experiment notebook
├── results/
│   ├── per_model/                     # Individual model test metrics (*.csv)
│   ├── model_comparison_edhs.csv      # Combined EDHS 2019 comparison table
│   ├── model_comparison_jimma.csv     # Combined Jimma 2022 comparison table
│   └── figures/                       # Generated plots (comparison, ROC, confusion matrices, feature importance)
└── src/
    ├── common.py                      # Shared 70/15/15 stratified split, preprocessing & evaluation helpers
    ├── preprocess.py                  # Data cleaning & target construction
    ├── model_1_rule_based.py          # Rule-based risk score baseline
    ├── model_2_logistic_regression.py # Logistic Regression model
    ├── model_3_decision_tree.py       # Decision Tree model
    ├── model_4_random_forest.py       # Random Forest model
    ├── model_5_gradient_boosting.py   # Gradient Boosting model
    ├── model_6_svm.py                 # Support Vector Machine (RBF) model
    └── train_and_evaluate.py          # Runs full comparison & generates all figures
```

---

## Datasets

All experiments use two open-access Ethiopian childhood immunization datasets from **Figshare**:

1. **2019 EDHS Zero-Dose Study** (`data/raw/Zero_Dose_EDHS_2019.dta`)
   - Source: Figshare ([10.6084/m9.figshare.29432873](https://doi.org/10.6084/m9.figshare.29432873))
   - Scope: **998 children** (12–23 months) across Ethiopia; target `missed_dpt1` (27.8% positive).
2. **2022 Jimma Zone Childhood Vaccination Study** (`data/raw/Radio_vaccine_Data_13Jul2022.csv`)
   - Source: Figshare ([10.6084/m9.figshare.20309730](https://doi.org/10.6084/m9.figshare.20309730))
   - Scope: **660 children** in Jimma Zone; target `incomplete_penta3` (51.1% positive).

---

## Setup & How to Run (Git Bash)

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/ekram-web/VaxTrack-ML.git
cd VaxTrack-ML
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
```

### 2. Clean the Raw Data
Generates `data/processed/edhs_2019_cleaned.csv` and `data/processed/jimma_2022_cleaned.csv`:
```bash
.venv/Scripts/python src/preprocess.py
```

### 3. Run Individual Models
Each model script uses the same stratified **70% Train / 15% Validation / 15% Test** split (`src/common.py`) and saves its metrics to `results/per_model/`:
```bash
.venv/Scripts/python src/model_1_rule_based.py
.venv/Scripts/python src/model_2_logistic_regression.py
.venv/Scripts/python src/model_3_decision_tree.py
.venv/Scripts/python src/model_4_random_forest.py
.venv/Scripts/python src/model_5_gradient_boosting.py
.venv/Scripts/python src/model_6_svm.py
```

### 4. Generate Full Comparison Tables & Figures
Runs the full comparison, saves `results/model_comparison_*.csv`, and generates all evaluation charts in `results/figures/`:
```bash
.venv/Scripts/python src/train_and_evaluate.py
```

---

## Adding a New Model (For Contributors)

1. Pull the latest changes: `git pull`
2. Create `src/model_<n>_<name>.py` using `evaluate_and_save` from `src/common.py`.
3. Run your script to generate `results/per_model/model_<n>_<name>.csv`.
4. Add your model to `get_models()` in `src/train_and_evaluate.py` and re-run it to update the comparison tables and charts.
5. Commit and push your changes (`git add`, `git commit`, `git push`).

---

## Documentation & Results

- **Full Report:** [documentation/ML_Assignment_Report.md](documentation/ML_Assignment_Report.md)
- **Commands Log:** [documentation/Execution_and_Commands_Log.md](documentation/Execution_and_Commands_Log.md)
- **Notebook:** [notebooks/VaxTrack_ML_Experiments.ipynb](notebooks/VaxTrack_ML_Experiments.ipynb)
- **Charts:** [results/figures/](results/figures/)
