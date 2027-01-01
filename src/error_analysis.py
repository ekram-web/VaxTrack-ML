"""Failure-case analysis of the final tuned models on the held-out test sets."""
import warnings; warnings.filterwarnings("ignore")
import json, numpy as np, pandas as pd
from pathlib import Path
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from common import build_preprocessor, load_and_split, RANDOM_STATE

RES = Path(__file__).resolve().parents[1] / "results"
P = json.load(open(RES / "best_hyperparameters.json"))
cfg = [("EDHS 2019", "edhs_2019_cleaned.csv", "missed_dpt1",
        lambda: GradientBoostingClassifier(random_state=RANDOM_STATE, **P["EDHS 2019 | Gradient Boosting"]),
        ["place_delivery", "WI_combined", "Maternal_education", "community_ANC_prop", "residence"]),
       ("Jimma 2022", "jimma_2022_cleaned.csv", "incomplete_penta3",
        lambda: LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE, **P["Jimma 2022 | Logistic Regression"]),
        ["group", "Listen_radion_drama302", "Diarrhea_701", "Place_delivery_407", "DoYou_Own_Mobile"])]
rows = []
for name, csv, tgt, mk, cols in cfg:
    Xtr, Xva, Xte, ytr, yva, yte = load_and_split(csv, tgt)
    pipe = Pipeline([("prep", build_preprocessor(Xtr)), ("clf", mk())]).fit(Xtr, ytr)
    pred = pipe.predict(Xte); d = Xte.copy(); d["y"] = yte; d["pred"] = pred
    d["outcome"] = np.select([(d.y == 1) & (d.pred == 1), (d.y == 1) & (d.pred == 0), (d.y == 0) & (d.pred == 1)], ["TP", "FN", "FP"], "TN")
    for c in cols:
        ct = pd.crosstab(d[c].fillna("missing"), d.outcome)
        for o in ["TP", "FN", "FP", "TN"]: ct[o] = ct.get(o, 0)
        for lvl, r in ct.iterrows():
            pos = r.TP + r.FN
            rows.append({"Dataset": name, "Feature": c, "Level": lvl, "Positives": int(pos),
                         "Caught(TP)": int(r.TP), "Missed(FN)": int(r.FN), "FalseAlarm(FP)": int(r.FP),
                         "Recall": round(r.TP / pos, 3) if pos else np.nan})
out = pd.DataFrame(rows); out.to_csv(RES / "error_analysis.csv", index=False)
print(out[out.Positives >= 5].to_string(index=False))
