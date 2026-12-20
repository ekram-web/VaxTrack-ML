"""Shared data splitting, preprocessing, and evaluation helpers for VaxTrack-ML models."""

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PER_MODEL_DIR = BASE_DIR / "results" / "per_model"
RANDOM_STATE = 42


def load_and_split(csv_name: str, target_col: str):
    """Load a cleaned CSV and return stratified 70/15/15 (train, val, test) splits."""
    df = pd.read_csv(PROCESSED_DIR / csv_name)
    X = df.drop(columns=[target_col])
    y = df[target_col].values

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create ColumnTransformer with numeric scaling and categorical one-hot encoding."""
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    return ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_cols),
    ])


def evaluate_and_save(model_slug: str, model_name: str, clf_factory) -> pd.DataFrame:
    """Train and evaluate a single sklearn classifier across both datasets and save CSV."""
    datasets = [
        ("EDHS 2019", "edhs_2019_cleaned.csv", "missed_dpt1"),
        ("Jimma 2022", "jimma_2022_cleaned.csv", "incomplete_penta3"),
    ]
    rows = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for ds_name, csv_name, target_col in datasets:
        X_train, X_val, X_test, y_train, y_val, y_test = load_and_split(csv_name, target_col)
        pipe = Pipeline([
            ("prep", build_preprocessor(X_train)),
            ("clf", clf_factory()),
        ])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        pipe.fit(X_train, y_train)

        test_pred = pipe.predict(X_test)
        test_prob = pipe.predict_proba(X_test)[:, 1]

        rows.append({
            "Dataset": ds_name,
            "Model": model_name,
            "CV_ROC_AUC": round(cv_auc, 4),
            "Test_Accuracy": round(accuracy_score(y_test, test_pred), 4),
            "Test_Precision": round(precision_score(y_test, test_pred, zero_division=0), 4),
            "Test_Recall": round(recall_score(y_test, test_pred, zero_division=0), 4),
            "Test_F1": round(f1_score(y_test, test_pred, zero_division=0), 4),
            "Test_ROC_AUC": round(roc_auc_score(y_test, test_prob), 4),
        })

    out_df = pd.DataFrame(rows)
    PER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PER_MODEL_DIR / f"{model_slug}.csv"
    out_df.to_csv(out_path, index=False)
    print(f"=== {model_name} ===")
    print(out_df.to_string(index=False))
    print(f"Saved -> {out_path}")
    return out_df
