"""
One clean image for sharing: every model's accuracy next to who it approves.

Left  : test accuracy (ROC-AUC) of each model - they all tie.
Right : of the workers who WOULD HAVE REPAID, the share each model approves
        (cutoff set in advance at the break-even default rate), no-trend world:
          - steady workers, fixed repayments
          - seasonal workers, fixed repayments
          - seasonal workers, repayments that follow their own seasonal pattern

Uses out-of-fold predictions on all workers, so nobody is scored by a model that saw them.
Needs data/ml_no_trend.csv (python src/build_ml_dataset.py).
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

from features_ml import BASE, ALL

warnings.filterwarnings("ignore", message=r".*(penalty|l1_ratio).*")

ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "data", ROOT / "outputs"
OUT.mkdir(exist_ok=True)

BREAKEVEN = 0.10 / (0.10 + 0.60)     # approve if predicted default probability <= 14.3%

df = pd.read_csv(DATA / "ml_no_trend.csv")
X = df[ALL]
X_oracle = pd.concat([X, pd.get_dummies(df["archetype"], prefix="type").astype(float)], axis=1)
arch = df["archetype"].values

lr = lambda **kw: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, **kw))
hgb = lambda: HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=6,
                                             l2_regularization=1.0, max_iter=150, random_state=0)
MODELS = {
    "Basic logistic regression\n(mean income, volatility)": (df[BASE], lr()),
    "Logistic regression": (X, lr(C=1)),
    "Logistic regression (L1)": (X, lr(penalty="l1", solver="liblinear", C=0.2)),
    "Random forest": (X, RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                                random_state=0, n_jobs=-1)),
    "Gradient boosting": (X, hgb()),
    "Oracle\n(told each worker's type)": (X_oracle, hgb()),
}

rows = []
for name, (Xm, est) in MODELS.items():
    r = {"model": name}
    for sched in ["fixed", "seasonal"]:
        y = df[f"default_{sched}"].values
        p = cross_val_predict(est, Xm, y, method="predict_proba",
                              cv=StratifiedKFold(5, shuffle=True, random_state=0))[:, 1]
        ok = p <= BREAKEVEN
        good = y == 0                                 # workers who would have repaid
        if sched == "fixed":
            r["auc"] = roc_auc_score(y, p)
            r["steady_fixed"] = ok[good & (arch == "steady")].mean()
            r["seasonal_fixed"] = ok[good & (arch == "seasonal")].mean()
        else:
            r["seasonal_adjusted"] = ok[good & (arch == "seasonal")].mean()
    rows.append(r)
    print("done:", name.replace("\n", " "), flush=True)

res = pd.DataFrame(rows).set_index("model")
print("\n", res.round(3).to_string())
res.to_csv(OUT / "linkedin_figure_data.csv")

# ---------------- figure
names = list(res.index)
y_pos = np.arange(len(names))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6.2), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1.6]})

a1.barh(y_pos, res["auc"], color="#8d99ae", height=0.6)
for y, v in zip(y_pos, res["auc"]):
    a1.text(v + 0.006, y, f"{v:.2f}", va="center", fontsize=10)
a1.set_xlim(0.5, 0.9)
a1.set_yticks(y_pos)
a1.set_yticklabels(names, fontsize=10)
a1.invert_yaxis()
a1.set_xlabel("Accuracy (ROC-AUC, higher = better)")
a1.set_title("Accuracy: the models are close", fontsize=12, loc="left")

h = 0.25
series = [("steady_fixed", "Steady workers, fixed repayments", "#2a9d8f", -h),
          ("seasonal_fixed", "Seasonal workers, fixed repayments", "#c0392b", 0),
          ("seasonal_adjusted", "Seasonal workers, repayments follow their seasonal pattern", "#0f3460", h)]
for col, label, color, off in series:
    a2.barh(y_pos + off, res[col], height=h, color=color, label=label)
    for y, v in zip(y_pos, res[col]):
        a2.text(v + 0.01, y + off, f"{v:.0%}", va="center", fontsize=8)
a2.set_xlim(0, 1.12)
a2.set_xlabel("Share of workers who WOULD HAVE REPAID that the model approves")
a2.set_title("Who gets approved: very different", fontsize=12, loc="left")
a2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), fontsize=9, frameon=False)

fig.suptitle("Same accuracy, very different outcomes for seasonal gig workers", fontsize=15, y=1.0)
fig.tight_layout()
fig.savefig(OUT / "linkedin_models_vs_inclusion.png", dpi=170, bbox_inches="tight")
print("\nSaved outputs/linkedin_models_vs_inclusion.png and linkedin_figure_data.csv")