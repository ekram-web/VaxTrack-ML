# VaxTrack-ML

Machine learning module and experiments for **VaxTrack** (An AI-Powered Vaccination Scheduling and SMS Reminder System — Senior Project, Adama Science and Technology University).

This module implements **FR-38** (Rule-Based Risk Score) and **FR-39** (Trained ML Risk Model Evaluation) from Chapter 3 of the VaxTrack SRS.

## Project Structure

```text
VaxTrack-ML/
├── data/
│   ├── raw/                        # Original Figshare datasets (EDHS 2019 & Jimma 2022)
│   └── processed/                  # Cleaned CSVs ready for ML modeling
├── documentation/
│   └── ML_Assignment_Report.md     # Complete ML assignment documentation
├── notebooks/
│   └── VaxTrack_ML_Experiments.ipynb  # Interactive experiment notebook
├── results/
│   ├── model_comparison_edhs.csv   # EDHS 2019 test & CV metrics
│   ├── model_comparison_jimma.csv  # Jimma 2022 test & CV metrics
│   └── figures/                    # Model comparison, ROC, confusion matrices, feature importance
└── src/
    ├── preprocess.py               # Data cleaning & target construction
    └── train_and_evaluate.py       # 70/15/15 split, 6-model comparison, plots
```

## Datasets

1. **2019 EDHS Zero-Dose Study** (`data/raw/Zero_Dose_EDHS_2019.dta`) — Figshare DOI: [`10.6084/m9.figshare.29432873`](https://doi.org/10.6084/m9.figshare.29432873) (998 children, target: `missed_dpt1`).
2. **2022 Jimma Zone Vaccination Study** (`data/raw/Radio_vaccine_Data_13Jul2022.csv`) — Figshare DOI: [`10.6084/m9.figshare.20309730`](https://doi.org/10.6084/m9.figshare.20309730) (660 children, target: `incomplete_penta3`).

## How to Run

```bash
# 1. Clean raw datasets -> data/processed/
.venv/Scripts/python src/preprocess.py

# 2. Train & evaluate all 6 models -> results/
.venv/Scripts/python src/train_and_evaluate.py
```

## Project Status

Completed: dataset acquisition, data cleaning, stratified splitting, 6-model training & comparison (Rule-Based Baseline, Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVM), evaluation figures, and full documentation in [`documentation/ML_Assignment_Report.md`](documentation/ML_Assignment_Report.md).
