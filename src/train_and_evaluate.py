"""Train, validate, and compare ML models against VaxTrack's rule-based baseline.

Experiments are run on both cleaned Ethiopian immunization datasets:
1. 2019 EDHS Zero-Dose Study (target: missed_dpt1)
2. 2022 Jimma Zone Vaccination Study (target: incomplete_penta3)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
RANDOM_STATE = 42


def rule_based_edhs(X: pd.DataFrame) -> np.ndarray:
    """VaxTrack FR-38 rule-based risk score (0.00-1.00) for EDHS 2019."""
    score = np.zeros(len(X), dtype=float)
    score += np.where(X["ANC_visits_num"].fillna(0) == 0, 0.30, 0.0)
    score += np.where(X["place_delivery"].astype(str).str.contains("home", case=False), 0.25, 0.0)
    score += np.where(X["Maternal_education"].astype(str) == "no education", 0.20, 0.0)
    score += np.where(X["WI_combined"].astype(str).isin(["poorest", "poorer"]), 0.15, 0.0)
    score += np.where(X["residence"].astype(str) == "rural", 0.10, 0.0)
    return np.clip(score, 0.0, 1.0)


def rule_based_jimma(X: pd.DataFrame) -> np.ndarray:
    """VaxTrack FR-38 rule-based risk score (0.00-1.00) for Jimma 2022."""
    score = np.zeros(len(X), dtype=float)
    score += np.where(X["Frequencyof_ANCVisits_406"].fillna(0) <= 1, 0.25, 0.0)
    score += np.where(X["Place_delivery_407"].astype(str).str.contains("Home", case=False), 0.25, 0.0)
    score += np.where(X["DoYou_Own_Mobile"].astype(str) == "No", 0.20, 0.0)
    score += np.where(X["Walk_NearImmunizationsite216"].fillna(0) >= 30, 0.15, 0.0)
    score += np.where(X["Grade_Level_clean"].astype(str).str.contains("No formal", case=False), 0.15, 0.0)
    return np.clip(score, 0.0, 1.0)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create ColumnTransformer with numeric scaling and categorical one-hot encoding."""
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def get_models() -> dict:
    """Return dictionary of ML classifiers (Models 2-6)."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=10, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=5,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3, random_state=RANDOM_STATE
        ),
        "SVM (RBF)": SVC(
            kernel="rbf", C=1.0, probability=True, class_weight="balanced", random_state=RANDOM_STATE
        ),
    }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    """Compute standard classification metrics aligned with VaxTrack FR-39."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, y_prob),
    }


def run_experiment(df: pd.DataFrame, target_col: str, rule_fn, prefix: str, title: str) -> pd.DataFrame:
    """Split data (70/15/15 stratified), train models, evaluate, and save plots."""
    X = df.drop(columns=[target_col])
    y = df[target_col].values

    # Stratified 70% Train / 15% Val / 15% Test split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )
    print(f"\n[{title}] Split sizes -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    results = []
    roc_data = {}
    cm_data = {}

    # 1. Rule-Based Baseline (VaxTrack FR-38)
    rb_val_prob = rule_fn(X_val)
    rb_test_prob = rule_fn(X_test)
    rb_val_pred = (rb_val_prob >= 0.50).astype(int)
    rb_test_pred = (rb_test_prob >= 0.50).astype(int)
    rb_val_m = compute_metrics(y_val, rb_val_pred, rb_val_prob)
    rb_test_m = compute_metrics(y_test, rb_test_pred, rb_test_prob)
    results.append({
        "Model": "Rule-Based Baseline (FR-38)",
        "CV_ROC_AUC": np.nan,
        "Val_Accuracy": rb_val_m["Accuracy"],
        "Val_F1": rb_val_m["F1"],
        "Test_Accuracy": rb_test_m["Accuracy"],
        "Test_Precision": rb_test_m["Precision"],
        "Test_Recall": rb_test_m["Recall"],
        "Test_F1": rb_test_m["F1"],
        "Test_ROC_AUC": rb_test_m["ROC_AUC"],
    })
    roc_data["Rule-Based Baseline"] = (y_test, rb_test_prob, rb_test_m["ROC_AUC"])
    cm_data["Rule-Based Baseline"] = confusion_matrix(y_test, rb_test_pred)

    # 2. ML Models
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    fitted_pipes = {}

    for name, clf in get_models().items():
        pipe = Pipeline([
            ("prep", build_preprocessor(X_train)),
            ("clf", clf),
        ])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        pipe.fit(X_train, y_train)
        fitted_pipes[name] = pipe

        val_prob = pipe.predict_proba(X_val)[:, 1]
        val_pred = pipe.predict(X_val)
        test_prob = pipe.predict_proba(X_test)[:, 1]
        test_pred = pipe.predict(X_test)

        val_m = compute_metrics(y_val, val_pred, val_prob)
        test_m = compute_metrics(y_test, test_pred, test_prob)

        results.append({
            "Model": name,
            "CV_ROC_AUC": cv_auc,
            "Val_Accuracy": val_m["Accuracy"],
            "Val_F1": val_m["F1"],
            "Test_Accuracy": test_m["Accuracy"],
            "Test_Precision": test_m["Precision"],
            "Test_Recall": test_m["Recall"],
            "Test_F1": test_m["F1"],
            "Test_ROC_AUC": test_m["ROC_AUC"],
        })
        roc_data[name] = (y_test, test_prob, test_m["ROC_AUC"])
        cm_data[name] = confusion_matrix(y_test, test_pred)

    res_df = pd.DataFrame(results).sort_values("Test_ROC_AUC", ascending=False)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(RESULTS_DIR / f"model_comparison_{prefix}.csv", index=False)
    print(res_df.round(4).to_string(index=False))

    # --- Plots ---
    sns.set_theme(style="whitegrid")

    # 1. Model Comparison Bar Chart
    plot_cols = ["Test_Accuracy", "Test_Precision", "Test_Recall", "Test_F1", "Test_ROC_AUC"]
    melted = res_df.melt(id_vars="Model", value_vars=plot_cols, var_name="Metric", value_name="Score")
    melted["Metric"] = melted["Metric"].str.replace("Test_", "")
    plt.figure(figsize=(11, 5.5))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric")
    plt.title(f"{title} — Test Set Model Comparison")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=20, ha="right")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{prefix}_model_comparison.png", dpi=150)
    plt.close()

    # 2. ROC Curves
    plt.figure(figsize=(8, 6))
    for name, (yt, yp, auc_val) in roc_data.items():
        fpr, tpr, _ = roc_curve(yt, yp)
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title(f"{title} — ROC Curves (Test Set)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{prefix}_roc_curves.png", dpi=150)
    plt.close()

    # 3. Confusion Matrices Grid
    n_models = len(cm_data)
    ncols = 2
    nrows = (n_models + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 4 * nrows))
    for ax, (name, cm) in zip(axes.flat, cm_data.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    for ax in axes.flat[n_models:]:
        ax.axis("off")
    plt.suptitle(f"{title} — Test Set Confusion Matrices", fontsize=14)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{prefix}_confusion_matrices.png", dpi=150)
    plt.close()

    # 4. Top-15 Feature Importances (from Random Forest)
    rf_pipe = fitted_pipes["Random Forest"]
    feat_names = rf_pipe.named_steps["prep"].get_feature_names_out()
    importances = rf_pipe.named_steps["clf"].feature_importances_
    fi_df = (
        pd.DataFrame({"Feature": feat_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(15)
    )
    fi_df["Feature"] = fi_df["Feature"].str.replace("num__", "").str.replace("cat__", "")
    plt.figure(figsize=(9, 6))
    sns.barplot(data=fi_df, x="Importance", y="Feature", color="#2b6cb0")
    plt.title("Top 15 predictive features (Random Forest)\n" + title, fontsize=11)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{prefix}_feature_importance.png", dpi=150)
    plt.close()

    return res_df


if __name__ == "__main__":
    edhs_df = pd.read_csv(PROCESSED_DIR / "edhs_2019_cleaned.csv")
    run_experiment(
        edhs_df, "missed_dpt1", rule_based_edhs, "edhs",
        "EDHS 2019 (Zero-Dose / Missed DPT1)"
    )

    jimma_df = pd.read_csv(PROCESSED_DIR / "jimma_2022_cleaned.csv")
    run_experiment(
        jimma_df, "incomplete_penta3", rule_based_jimma, "jimma",
        "Jimma 2022 (Incomplete Penta-3)"
    )
