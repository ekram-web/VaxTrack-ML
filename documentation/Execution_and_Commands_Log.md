# VaxTrack-ML: Step-by-Step Execution & Commands Log (Git Bash)

Every step and exact **Git Bash** command to reproduce **VaxTrack-ML** from start to finish and push each model one by one to GitHub.

---

## Step 1: Download the Two Ethiopian Datasets (PowerShell / curl)
```bash
# Dataset 1: 2019 EDHS Zero-Dose Study (Figshare DOI: 10.6084/m9.figshare.29432873)
curl -L "https://ndownloader.figshare.com/files/55753145" -o data/raw/EDHS_2019_README.txt
curl -L "https://ndownloader.figshare.com/files/55753148" -o data/raw/Zero_Dose_EDHS_2019.dta

# Dataset 2: 2022 Jimma Zone Vaccination Study (Figshare DOI: 10.6084/m9.figshare.20309730)
curl -L "https://ndownloader.figshare.com/files/36274959" -o data/raw/Radio_vaccine_Data_13Jul2022.csv
```

---

## Step 2: Create Virtual Environment & Install Libraries
```bash
python -m venv .venv
.venv/Scripts/pip install pandas numpy scikit-learn matplotlib seaborn nbformat
```

---

## Step 3: Clean the Raw Datasets (`src/preprocess.py`)
Cleans both datasets and saves them to `data/processed/edhs_2019_cleaned.csv` and `data/processed/jimma_2022_cleaned.csv`.
```bash
.venv/Scripts/python src/preprocess.py
```
**Expected Output:**
```text
[EDHS 2019] 998 -> 998 rows, 35 cols | Target missed_dpt1=1: 277 (27.8%)
[Jimma 2022] 660 -> 660 rows, 26 cols | Target incomplete_penta3=1: 337 (51.1%)
```

**Commit & Push Step 3:**
```bash
git add .gitignore README.md data/ src/preprocess.py src/common.py
git commit -m "Add datasets, preprocessing script, and shared split helpers"
git push
```

---

## Step 4: Run & Push Each Model One by One

### Model 1: Rule-Based Baseline (VaxTrack FR-38)
```bash
.venv/Scripts/python src/model_1_rule_based.py
git add src/model_1_rule_based.py results/per_model/model_1_rule_based.csv
git commit -m "Add Model 1: VaxTrack rule-based baseline (FR-38)"
git push
```

### Model 2: Logistic Regression
```bash
.venv/Scripts/python src/model_2_logistic_regression.py
git add src/model_2_logistic_regression.py results/per_model/model_2_logistic_regression.csv
git commit -m "Add Model 2: Logistic Regression"
git push
```

### Model 3: Decision Tree
```bash
.venv/Scripts/python src/model_3_decision_tree.py
git add src/model_3_decision_tree.py results/per_model/model_3_decision_tree.csv
git commit -m "Add Model 3: Decision Tree"
git push
```

### Model 4: Random Forest
```bash
.venv/Scripts/python src/model_4_random_forest.py
git add src/model_4_random_forest.py results/per_model/model_4_random_forest.csv
git commit -m "Add Model 4: Random Forest"
git push
```

### Model 5: Gradient Boosting
```bash
.venv/Scripts/python src/model_5_gradient_boosting.py
git add src/model_5_gradient_boosting.py results/per_model/model_5_gradient_boosting.csv
git commit -m "Add Model 5: Gradient Boosting"
git push
```

### Model 6: Support Vector Machine (RBF)
```bash
.venv/Scripts/python src/model_6_svm.py
git add src/model_6_svm.py results/per_model/model_6_svm.csv
git commit -m "Add Model 6: Support Vector Machine (RBF)"
git push
```

---

## Step 5: Generate Full Comparison Tables & All 8 Graphs (`src/train_and_evaluate.py`)
Trains all 6 models together, saves `results/model_comparison_edhs.csv` and `results/model_comparison_jimma.csv`, and generates all 8 `.png` charts in `results/figures/`.
```bash
.venv/Scripts/python src/train_and_evaluate.py
```

**Final Commit & Push (Comparison, Figures, Notebook & Reports):**
```bash
git add src/train_and_evaluate.py results/ notebooks/ documentation/
git commit -m "Add full model comparison, figures, notebook, and documentation"
git push
```
