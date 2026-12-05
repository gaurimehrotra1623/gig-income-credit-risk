"""
Task 1: does the STL decomposition win anywhere?

Earlier result: STL's gain came from detecting a trend, and a straight-line slope on raw
income matched it. But that test was kind to the straight line (the trend was exactly linear
and the window was exactly two seasonal cycles). Here the methods face harder conditions,
and the simple side gets a smarter rival: the year-on-year change in income (last 52 weeks
against the 52 before), which seasonality cannot distort.

Conditions
  window : 104 weeks (two full seasonal cycles) or 130 weeks (2.5 cycles, so seasonality
           leaks into a straight-line slope)
  trend  : linear, or bending (the slope changes inside the window and the NEW slope is
           the one that continues into the loan year)

Loan: fixed repayments, same assumptions as before (living 70%, payment 25%, buffer 3).
Features are cached in data/flex_*.csv, so a re-run is fast.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.tsa.seasonal import STL
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

from loan_sim import simulate_loan

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "data", ROOT / "outputs"
DATA.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

N_WORKERS = 2000
LOAN_WEEKS = 52
SEED = 11
CONDITIONS = [(104, "linear"), (104, "bending"), (130, "linear"), (130, "bending")]
TYPES = ["steady", "seasonal", "volatile"]


def simulate(n, obs_weeks, trend_kind, seed):
    """Weekly income for n workers: observation window + one loan year. Returns (income, type index)."""
    rng = np.random.default_rng(seed)
    T = obs_weeks + LOAN_WEEKS
    weeks = np.arange(T)
    kinds = rng.choice(3, size=n, p=[0.35, 0.35, 0.30])
    amp = np.array([400, 1800, 900])[kinds]
    noise_sd = np.array([300, 350, 400])[kinds]
    shock_p = np.array([0.015, 0.015, 0.08])[kinds]
    base = rng.normal(6000, 800, n)

    annual = np.sin(2 * np.pi * (weeks - 13) / 52)
    festival = 0.6 * np.exp(-0.5 * (((weeks % 52) - 43) / 4) ** 2)
    monsoon = -0.5 * np.exp(-0.5 * (((weeks % 52) - 26) / 5) ** 2)
    seasonal = amp[:, None] * (0.4 * annual + festival + monsoon)[None, :]

    t = weeks[None, :]
    if trend_kind == "linear":
        slope = rng.normal(0, 5, n)
        trend = slope[:, None] * t
    else:   # bending: slope s1 until a break inside the window, then slope s2 (continues into the loan year)
        s1, s2 = rng.normal(0, 5, n), rng.normal(0, 5, n)
        brk = rng.integers(int(0.3 * obs_weeks), int(0.8 * obs_weeks), n)[:, None]
        trend = s1[:, None] * np.minimum(t, brk) + s2[:, None] * np.maximum(t - brk, 0)

    noise = rng.normal(0, 1, (n, T)) * noise_sd[:, None]
    hit = (rng.random((n, T)) < shock_p[:, None]).astype(float)
    shocks = -hit * np.clip(rng.normal(2500, 1200, (n, T)), 0, None)
    income = np.clip(base[:, None] + trend + seasonal + noise + shocks, 0, None)
    return income, kinds


def flex_features(x):
    s = pd.Series(x)
    mean = s.mean()
    f = {"mean_income": mean, "raw_cv": s.std() / mean}
    # cash-flow statistics (no decomposition)
    f["p10_ratio"] = s.quantile(0.10) / mean
    f["low_week_share"] = float((s < 0.7 * mean).mean())
    f["downside_dev"] = float(np.sqrt(np.mean(np.minimum(s - mean, 0) ** 2)) / mean)
    f["worst_4wk_ratio"] = s.rolling(4).mean().min() / mean
    f["worst_12wk_ratio"] = s.rolling(12).mean().min() / mean
    f["raw_skew"] = float(stats.skew(s))
    # simple trend statistics (no decomposition)
    f["ols_slope_ratio"] = np.polyfit(np.arange(len(s)), x, 1)[0] * len(s) / mean
    f["yoy_ratio"] = x[-52:].mean() / x[-104:-52].mean()
    f["recent_ratio"] = x[-52:].mean() / mean
    # STL features
    res = STL(s, period=52, robust=True).fit()
    tr, se, re_ = res.trend, res.seasonal, res.resid
    f["trend_slope"] = np.polyfit(np.arange(len(tr)), tr, 1)[0]
    f["trend_end_ratio"] = tr.iloc[-1] / mean
    f["trend_recent_slope"] = np.polyfit(np.arange(26), tr.iloc[-26:], 1)[0] * 26 / mean
    f["seasonal_amplitude"] = se.max() - se.min()
    f["seasonal_strength"] = max(0.0, 1 - re_.var() / (re_ + se).var())
    f["residual_cv"] = re_.std() / mean
    f["max_abs_residual"] = re_.abs().max()
    mad = np.median(np.abs(re_ - np.median(re_))) * 1.4826
    f["shock_count"] = int((re_ < -2.5 * mad).sum())
    return f


def build(window, kind):
    path = DATA / f"flex_{kind}_{window}.csv"
    if path.exists():
        return pd.read_csv(path)
    income, kinds = simulate(N_WORKERS, window, kind, SEED + window)
    rows = []
    for i in range(N_WORKERS):
        f = flex_features(income[i, :window])
        f["default"] = simulate_loan(income[i, window:], f["mean_income"], 0.70, 0.25, 3, None)
        f["archetype"] = TYPES[kinds[i]]
        rows.append(f)
        if (i + 1) % 500 == 0:
            print(f"  window {window}, {kind} trend: {i + 1}/{N_WORKERS}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


BASE = ["mean_income", "raw_cv"]
CF = ["p10_ratio", "low_week_share", "downside_dev", "worst_4wk_ratio", "worst_12wk_ratio", "raw_skew"]
OLS = ["ols_slope_ratio"]
YOY = ["yoy_ratio", "recent_ratio"]
STLF = ["trend_slope", "trend_end_ratio", "trend_recent_slope", "seasonal_amplitude",
        "seasonal_strength", "residual_cv", "max_abs_residual", "shock_count"]
SETS = {
    "Baseline": BASE,
    "+ cash-flow": BASE + CF,
    "+ cash-flow\n+ straight-line slope": BASE + CF + OLS,
    "+ cash-flow\n+ year-on-year change": BASE + CF + YOY,
    "+ cash-flow\n+ STL": BASE + CF + STLF,
}
LEARNERS = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
    "Gradient boosting": HistGradientBoostingClassifier(
        learning_rate=0.05, max_leaf_nodes=6, l2_regularization=1.0, max_iter=150, random_state=0),
}
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=0)

scores = {}      # (window, kind, set, learner) -> array of fold AUCs
for window, kind in CONDITIONS:
    df = build(window, kind)
    y = df["default"].values
    print(f"\nwindow={window} trend={kind}: default rate {y.mean():.1%}", flush=True)
    for sname, cols in SETS.items():
        for lname, est in LEARNERS.items():
            scores[(window, kind, sname, lname)] = cross_val_score(est, df[cols], y, cv=cv, scoring="roc_auc")

rows = [dict(window=w, trend=k, features=s.replace("\n", " "), learner=l, auc=v.mean(), sd=v.std())
        for (w, k, s, l), v in scores.items()]
res = pd.DataFrame(rows)
res.to_csv(OUT / "stl_vs_simple.csv", index=False)

for lname in LEARNERS:
    print(f"\n=== {lname}: CV AUC ===")
    t = res[res.learner == lname].pivot_table(index="features", columns=["window", "trend"], values="auc")
    print(t.loc[[s.replace("\n", " ") for s in SETS]].round(3).to_string())

print("\n=== Paired difference in AUC, STL minus rival (mean over folds; share of folds STL is better) ===")
stl_k, yoy_k, ols_k = (list(SETS)[4], list(SETS)[3], list(SETS)[2])
for lname in LEARNERS:
    for rival_name, rival_k in [("year-on-year", yoy_k), ("straight-line slope", ols_k)]:
        for window, kind in CONDITIONS:
            d = scores[(window, kind, stl_k, lname)] - scores[(window, kind, rival_k, lname)]
            print(f"{lname:20s} STL - {rival_name:20s} window {window} {kind:8s}: "
                  f"{d.mean():+.3f}  (STL better in {np.mean(d > 0):.0%} of folds)")

# ---- figure
fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), sharey=True)
x = np.arange(len(SETS))
for ax, (window, kind) in zip(axes.ravel(), CONDITIONS):
    for k, (lname, col) in enumerate([("Logistic regression", "#2a9d8f"), ("Gradient boosting", "#0f3460")]):
        m = [scores[(window, kind, s, lname)].mean() for s in SETS]
        sd = [scores[(window, kind, s, lname)].std() for s in SETS]
        ax.bar(x + (k - 0.5) * 0.38, m, 0.38, yerr=sd, capsize=2, label=lname, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(list(SETS), fontsize=7)
    ax.set_title(f"{window}-week window, {kind} trend", fontsize=10)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Accuracy (CV ROC-AUC)")
axes[0, 0].legend(fontsize=8)
fig.suptitle("Does the STL decomposition beat simple income statistics?", y=1.0)
fig.tight_layout()
fig.savefig(OUT / "stl_vs_simple.png", dpi=150, bbox_inches="tight")
print("\nSaved outputs/stl_vs_simple.png and stl_vs_simple.csv")