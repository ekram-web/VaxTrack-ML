"""Exploratory data analysis for both cleaned datasets (figures + summary CSVs)."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "results" / "eda"; OUT.mkdir(parents=True, exist_ok=True)
CFG = [("edhs", "edhs_2019_cleaned.csv", "missed_dpt1", "EDHS 2019"),
       ("jimma", "jimma_2022_cleaned.csv", "incomplete_penta3", "Jimma 2022")]
sns.set_theme(style="whitegrid")

for key, csv, tgt, title in CFG:
    df = pd.read_csv(BASE / "data" / "processed" / csv)
    num = df.select_dtypes("number").drop(columns=[tgt]).columns.tolist()
    cat = df.select_dtypes(exclude="number").columns.tolist()

    # class balance
    ax = df[tgt].value_counts().sort_index().plot.bar(color=["#2b6cb0", "#c53030"], figsize=(4, 3.5))
    for i, v in enumerate(df[tgt].value_counts().sort_index()):
        ax.text(i, v, f"{v} ({v/len(df):.1%})", ha="center", va="bottom")
    ax.set_title(f"{title}: class balance"); ax.set_xlabel(tgt); ax.set_ylabel("Count"); ax.tick_params(axis="x", rotation=0)
    plt.tight_layout(); plt.savefig(OUT / f"{key}_class_balance.png", dpi=150); plt.close()

    # missingness
    miss = df.isna().sum(); miss = miss[miss > 0].sort_values()
    miss.rename("missing").to_csv(OUT / f"{key}_missingness.csv")
    if len(miss):
        plt.figure(figsize=(6, 0.4 * len(miss) + 1.5)); (miss / len(df) * 100).plot.barh(color="#dd6b20")
        plt.xlabel("% missing"); plt.title(f"{title}: missing values"); plt.tight_layout()
        plt.savefig(OUT / f"{key}_missingness.png", dpi=150); plt.close()

    # numeric distributions by class
    n = len(num); cols = 4; rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.6 * rows))
    for a, c in zip(np.ravel(axes), num):
        for v, col in [(0, "#2b6cb0"), (1, "#c53030")]:
            a.hist(df.loc[df[tgt] == v, c].dropna(), bins=15, alpha=.55, color=col, density=True)
        a.set_title(c, fontsize=8)
    for a in np.ravel(axes)[n:]: a.axis("off")
    plt.suptitle(f"{title}: numeric features by class (blue=0, red=1)"); plt.tight_layout()
    plt.savefig(OUT / f"{key}_numeric_distributions.png", dpi=130); plt.close()

    # correlation with target (numeric) + heatmap
    corr = df[num + [tgt]].corr()
    corr[tgt].drop(tgt).sort_values().rename("corr_with_target").to_csv(OUT / f"{key}_numeric_corr_target.csv")
    plt.figure(figsize=(0.55 * len(num) + 3, 0.5 * len(num) + 2.5))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=len(num) <= 8, fmt=".2f", cbar_kws={"shrink": .7})
    plt.title(f"{title}: correlation matrix"); plt.tight_layout()
    plt.savefig(OUT / f"{key}_correlation.png", dpi=150); plt.close()

    # categorical: positive rate per level (largest spreads)
    rows_ = []
    for c in cat:
        g = df.groupby(c, dropna=False)[tgt].agg(["mean", "count"]).reset_index()
        for _, r in g.iterrows():
            rows_.append({"feature": c, "level": r[c], "n": int(r["count"]), "positive_rate": round(r["mean"], 4)})
    cr = pd.DataFrame(rows_); cr.to_csv(OUT / f"{key}_categorical_rates.csv", index=False)
    spread = cr[cr.n >= 20].groupby("feature").positive_rate.agg(lambda s: s.max() - s.min()).sort_values(ascending=False).head(6).index
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for a, c in zip(axes.ravel(), spread):
        d = cr[(cr.feature == c) & (cr.n >= 20)].sort_values("positive_rate")
        a.barh([str(x)[:28] for x in d.level.tolist()], d.positive_rate.tolist(), color="#2b6cb0"); a.set_title(c, fontsize=9); a.set_xlim(0, 1)
    plt.suptitle(f"{title}: positive-class rate by category (most discriminative features)"); plt.tight_layout()
    plt.savefig(OUT / f"{key}_categorical_rates.png", dpi=130); plt.close()

    # summary
    pd.concat([df[num].describe().T.round(2)]).to_csv(OUT / f"{key}_numeric_summary.csv")
    print(key, df.shape, "positives", int(df[tgt].sum()), "missing cells", int(df.isna().sum().sum()))
