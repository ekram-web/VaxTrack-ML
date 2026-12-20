"""Model 1: VaxTrack Rule-Based Baseline (Chapter 3 FR-38)."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from common import PER_MODEL_DIR, load_and_split


def score_edhs(X: pd.DataFrame) -> np.ndarray:
    score = np.zeros(len(X), dtype=float)
    score += np.where(X["ANC_visits_num"].fillna(0) == 0, 0.30, 0.0)
    score += np.where(X["place_delivery"].astype(str).str.contains("home", case=False), 0.25, 0.0)
    score += np.where(X["Maternal_education"].astype(str) == "no education", 0.20, 0.0)
    score += np.where(X["WI_combined"].astype(str).isin(["poorest", "poorer"]), 0.15, 0.0)
    score += np.where(X["residence"].astype(str) == "rural", 0.10, 0.0)
    return np.clip(score, 0.0, 1.0)


def score_jimma(X: pd.DataFrame) -> np.ndarray:
    score = np.zeros(len(X), dtype=float)
    score += np.where(X["Frequencyof_ANCVisits_406"].fillna(0) <= 1, 0.25, 0.0)
    score += np.where(X["Place_delivery_407"].astype(str).str.contains("Home", case=False), 0.25, 0.0)
    score += np.where(X["DoYou_Own_Mobile"].astype(str) == "No", 0.20, 0.0)
    score += np.where(X["Walk_NearImmunizationsite216"].fillna(0) >= 30, 0.15, 0.0)
    score += np.where(X["Grade_Level_clean"].astype(str).str.contains("No formal", case=False), 0.15, 0.0)
    return np.clip(score, 0.0, 1.0)


if __name__ == "__main__":
    configs = [
        ("EDHS 2019", "edhs_2019_cleaned.csv", "missed_dpt1", score_edhs),
        ("Jimma 2022", "jimma_2022_cleaned.csv", "incomplete_penta3", score_jimma),
    ]
    rows = []
    for ds_name, csv_name, target_col, fn in configs:
        _, _, X_test, _, _, y_test = load_and_split(csv_name, target_col)
        prob = fn(X_test)
        pred = (prob >= 0.50).astype(int)
        rows.append({
            "Dataset": ds_name,
            "Model": "Rule-Based Baseline (FR-38)",
            "Test_Accuracy": round(accuracy_score(y_test, pred), 4),
            "Test_Precision": round(precision_score(y_test, pred, zero_division=0), 4),
            "Test_Recall": round(recall_score(y_test, pred, zero_division=0), 4),
            "Test_F1": round(f1_score(y_test, pred, zero_division=0), 4),
            "Test_ROC_AUC": round(roc_auc_score(y_test, prob), 4),
        })

    out_df = pd.DataFrame(rows)
    PER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PER_MODEL_DIR / "model_1_rule_based.csv"
    out_df.to_csv(out_path, index=False)
    print(out_df.to_string(index=False))
    print(f"Saved -> {out_path}")
