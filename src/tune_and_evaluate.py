"""Hyperparameter tuning (train-only 5-fold CV), final-model selection and robustness check."""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from common import RANDOM_STATE, build_preprocessor, load_and_split, PROCESSED_DIR
from train_and_evaluate import rule_based_edhs, rule_based_jimma, get_models

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"; (RES / "figures").mkdir(parents=True, exist_ok=True)

GRIDS = {
    "Logistic Regression": (LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
                            {"clf__C": [0.01, 0.1, 1, 10], "clf__l1_ratio": [1.0, 0.0], "clf__solver": ["liblinear"]}),
    "Decision Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
                      {"clf__max_depth": [3, 5, 7], "clf__min_samples_leaf": [5, 10, 20]}),
    "Random Forest": (RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1),
                      {"clf__max_depth": [4, 8, None], "clf__min_samples_leaf": [3, 5, 10], "clf__max_features": ["sqrt", 0.3]}),
    "Gradient Boosting": (GradientBoostingClassifier(random_state=RANDOM_STATE),
                          {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.03, 0.1], "clf__max_depth": [2, 3], "clf__subsample": [0.7, 1.0]}),
    "SVM (RBF)": (SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=RANDOM_STATE),
                  {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01]}),
}
DATA = [("edhs", "EDHS 2019", "edhs_2019_cleaned.csv", "missed_dpt1", rule_based_edhs),
        ("jimma", "Jimma 2022", "jimma_2022_cleaned.csv", "incomplete_penta3", rule_based_jimma)]

def metrics(y, pred, prob):
    return dict(Accuracy=accuracy_score(y, pred), Precision=precision_score(y, pred, zero_division=0),
                Recall=recall_score(y, pred, zero_division=0), F1=f1_score(y, pred, zero_division=0), ROC_AUC=roc_auc_score(y, prob))

cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
tuned_rows, params_out, final_rows = [], {}, []
for key, name, csv, tgt, rule_fn in DATA:
    Xtr, Xva, Xte, ytr, yva, yte = load_and_split(csv, tgt)
    best = {}
    for mname, (clf, grid) in GRIDS.items():
        pipe = Pipeline([("prep", build_preprocessor(Xtr)), ("clf", clf)])
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=-1).fit(Xtr, ytr)
        best[mname] = gs
        mv = metrics(yva, gs.predict(Xva), gs.predict_proba(Xva)[:, 1])
        mt = metrics(yte, gs.predict(Xte), gs.predict_proba(Xte)[:, 1])
        params_out[f"{name} | {mname}"] = {k.replace("clf__", ""): (v if not isinstance(v, (np.floating, np.integer)) else v.item()) for k, v in gs.best_params_.items()}
        tuned_rows.append({"Dataset": name, "Model": mname, "Best_CV_ROC_AUC": round(gs.best_score_, 4),
                           **{f"Val_{k}": round(v, 4) for k, v in mv.items()}, **{f"Test_{k}": round(v, 4) for k, v in mt.items()}})
    # final = best CV AUC (selection uses training CV only)
    fname = max(best, key=lambda m: best[m].best_score_)
    fm = best[fname]
    prob = fm.predict_proba(Xte)[:, 1]
    # decision threshold chosen on validation set to reach recall >= 0.60 with max precision
    vp = fm.predict_proba(Xva)[:, 1]; cand = []
    for t in np.linspace(0.05, 0.95, 91):
        pr = (vp >= t).astype(int)
        if recall_score(yva, pr) >= 0.60: cand.append((precision_score(yva, pr, zero_division=0), t))
    thr = max(cand)[1] if cand else 0.5
    for label, t in [("default 0.50", 0.5), (f"val-tuned {thr:.2f}", thr)]:
        pr = (prob >= t).astype(int)
        final_rows.append({"Dataset": name, "Final_Model": fname, "Threshold": label, **{k: round(v, 4) for k, v in metrics(yte, pr, prob).items()},
                           "TN": int(confusion_matrix(yte, pr)[0, 0]), "FP": int(confusion_matrix(yte, pr)[0, 1]),
                           "FN": int(confusion_matrix(yte, pr)[1, 0]), "TP": int(confusion_matrix(yte, pr)[1, 1])})
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    for a, (label, t) in zip(axes, [("default 0.50", 0.5), (f"val-tuned {thr:.2f}", thr)]):
        sns.heatmap(confusion_matrix(yte, (prob >= t).astype(int)), annot=True, fmt="d", cmap="Blues", cbar=False, ax=a)
        a.set_title(f"{fname}, threshold {label}", fontsize=9); a.set_xlabel("Predicted"); a.set_ylabel("Actual")
    plt.suptitle(f"{name}: final tuned model (test set)"); plt.tight_layout()
    plt.savefig(RES / "figures" / f"{key}_final_confusion.png", dpi=150); plt.close()

pd.DataFrame(tuned_rows).to_csv(RES / "tuned_models_results.csv", index=False)
pd.DataFrame(final_rows).to_csv(RES / "final_model_results.csv", index=False)
json.dump(params_out, open(RES / "best_hyperparameters.json", "w"), indent=2)

# ---- Robustness: repeated stratified 5x5 CV on the FULL dataset (default-config models + baseline) ----
rows = []
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE)
for key, name, csv, tgt, rule_fn in DATA:
    df = pd.read_csv(PROCESSED_DIR / csv); X = df.drop(columns=[tgt]); y = df[tgt].values
    aucs = {m: [] for m in ["Rule-Based Baseline"] + list(get_models())}
    for tr, te in rskf.split(X, y):
        aucs["Rule-Based Baseline"].append(roc_auc_score(y[te], rule_fn(X.iloc[te])))
        for m, clf in get_models().items():
            p = Pipeline([("prep", build_preprocessor(X.iloc[tr])), ("clf", clf)]).fit(X.iloc[tr], y[tr])
            aucs[m].append(roc_auc_score(y[te], p.predict_proba(X.iloc[te])[:, 1]))
    for m, v in aucs.items():
        rows.append({"Dataset": name, "Model": m, "Mean_ROC_AUC": round(np.mean(v), 4), "Std": round(np.std(v), 4), "Folds": len(v)})
pd.DataFrame(rows).to_csv(RES / "robustness_repeated_cv.csv", index=False)
print(pd.DataFrame(tuned_rows).to_string(index=False)); print(pd.DataFrame(final_rows).to_string(index=False))
print(json.dumps(params_out, indent=1)); print(pd.DataFrame(rows).to_string(index=False))
