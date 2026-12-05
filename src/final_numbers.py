"""
Task 3: the project's final numbers, with confidence intervals.

Every headline result is recomputed on 8 independent simulations per world (800 workers
each) and reported as mean with a 95% confidence interval across simulations. This is the
simulation-to-simulation variation that a single dataset cannot show.

Per seed and world it builds fresh workers, features (features_ml.py), loan outcomes
(loan_sim.py) under fixed and seasonally adjusted repayment, in a normal year and in a
12-week stress year, then fits out-of-fold models and records the metrics.

Results are saved after every seed (data/final_seed_results.csv), so an interrupted run
resumes where it stopped. Summary -> outputs/final_numbers.csv
"""
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

from simulate_income import simulate_population
from features_ml import rich_features, BASE, CASHFLOW, STLF, ALL
from loan_sim import simulate_loan

ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "data", ROOT / "outputs"
DATA.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

N_WORKERS = 800
SEEDS = list(range(101, 109))                       # 8 independent simulations per world
WORLDS = {"no_trend": 0.0, "with_trend": 5.0}
OBS = 104
LIVING, LOAN, BUFFER = 0.70, 0.25, 3
STRESS_CUT, STRESS_WEEKS = 0.10, (20, 32)
MARGIN, LOSS = 0.10, 0.60
BREAKEVEN = MARGIN / (MARGIN + LOSS)
TYPES = ["steady", "seasonal", "volatile"]
RESULTS = DATA / "final_seed_results.csv"


def profit(ok, y):
    return float(np.where(ok, (1 - y) * MARGIN - y * LOSS, 0.0).mean())


lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
gb = lambda: HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=6,
                                            l2_regularization=1.0, max_iter=150, random_state=0)
SETS = {"base_lr": (BASE, lr), "resid_lr": (["mean_income", "residual_cv"], lr),
        "base_gb": (BASE, gb), "cf_gb": (BASE + CASHFLOW, gb),
        "cfstl_gb": (BASE + CASHFLOW + STLF, gb), "all_gb": (ALL, gb)}


def one_run(world, trend_std, seed):
    inc = simulate_population(n_workers=N_WORKERS, seed=seed, trend_std=trend_std)
    rows = []
    for wid, g in inc.groupby("worker_id"):
        g = g.sort_values("week")
        obs = g[g.week < OBS]["income"]
        fut = g[g.week >= OBS]["income"].to_numpy()
        f, prof = rich_features(obs)
        stressed = fut.copy()
        stressed[STRESS_WEEKS[0]:STRESS_WEEKS[1]] *= 1 - STRESS_CUT
        row = {"archetype": g["archetype"].iloc[0], **f}
        for s, p in [("fixed", None), ("seasonal", prof)]:
            row[f"y_{s}"] = simulate_loan(fut, f["mean_income"], LIVING, LOAN, BUFFER, p)
            row[f"ys_{s}"] = simulate_loan(stressed, f["mean_income"], LIVING, LOAN, BUFFER, p)
        rows.append(row)
    df = pd.DataFrame(rows)
    arch = df["archetype"].values
    m = {"world": world, "seed": seed}
    for s in ["fixed", "seasonal"]:
        y, ys = df[f"y_{s}"].values, df[f"ys_{s}"].values
        for t in TYPES:
            m[f"def_{t}_{s}"] = y[arch == t].mean()
        m[f"profit_all_{s}"] = profit(np.ones(len(y), bool), y)
        preds = {}
        for name, (cols, make) in SETS.items():
            preds[name] = cross_val_predict(
                make(), df[cols], y, method="predict_proba",
                cv=StratifiedKFold(5, shuffle=True, random_state=seed))[:, 1]
            m[f"auc_{name}_{s}"] = roc_auc_score(y, preds[name])
        for name in ["base_lr", "all_gb"]:
            ok = preds[name] <= BREAKEVEN
            for t in ["steady", "seasonal"]:
                m[f"repaid_approved_{t}_{name}_{s}"] = ok[(y == 0) & (arch == t)].mean()
        ok = preds["all_gb"] <= BREAKEVEN
        m[f"approval_gb_{s}"] = ok.mean()
        m[f"profit_gb_{s}"] = profit(ok, y)
        m[f"pd_pred_gb_{s}"] = preds["all_gb"][ok].mean() if ok.any() else np.nan
        m[f"def_approved_gb_{s}"] = y[ok].mean() if ok.any() else np.nan
        m[f"def_approved_stress_gb_{s}"] = ys[ok].mean() if ok.any() else np.nan
        m[f"profit_stress_gb_{s}"] = profit(ok, ys)
    return m


done = pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame()
t0 = time.time()
for world, trend_std in WORLDS.items():
    for seed in SEEDS:
        if len(done) and ((done.world == world) & (done.seed == seed)).any():
            continue
        done = pd.concat([done, pd.DataFrame([one_run(world, trend_std, seed)])], ignore_index=True)
        done.to_csv(RESULTS, index=False)
        print(f"done {world} seed {seed}  ({(time.time() - t0) / 60:.1f} min)", flush=True)

# ---- derived per-seed quantities (paired differences)
d = done.copy()
d["cut_seasonal"] = 1 - d["def_seasonal_seasonal"] / d["def_seasonal_fixed"]
d["gain_profit_all_from_schedule"] = d["profit_all_seasonal"] - d["profit_all_fixed"]
for s in ["fixed", "seasonal"]:
    d[f"auc_gain_resid_vs_base_lr_{s}"] = d[f"auc_resid_lr_{s}"] - d[f"auc_base_lr_{s}"]
    d[f"auc_gain_cf_vs_base_gb_{s}"] = d[f"auc_cf_gb_{s}"] - d[f"auc_base_gb_{s}"]
    d[f"auc_gain_stl_on_top_of_cf_gb_{s}"] = d[f"auc_cfstl_gb_{s}"] - d[f"auc_cf_gb_{s}"]
    d[f"auc_gain_all_gb_vs_base_lr_{s}"] = d[f"auc_all_gb_{s}"] - d[f"auc_base_lr_{s}"]
    d[f"profit_gain_gb_vs_approve_all_{s}"] = d[f"profit_gb_{s}"] - d[f"profit_all_{s}"]
    d[f"stress_gap_{s}"] = d[f"def_approved_stress_gb_{s}"] - d[f"pd_pred_gb_{s}"]
    d[f"inclusion_gap_gb_{s}"] = (d[f"repaid_approved_steady_all_gb_{s}"]
                                  - d[f"repaid_approved_seasonal_all_gb_{s}"])

metric_cols = [c for c in d.columns if c not in ("world", "seed")]
rows = []
for world, g in d.groupby("world"):
    n = g["seed"].nunique()
    tcrit = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
    for c in metric_cols:
        v = g[c].dropna()
        half = tcrit * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
        rows.append(dict(world=world, metric=c, mean=v.mean(), sd=v.std(ddof=1),
                         ci_low=v.mean() - half, ci_high=v.mean() + half, n_seeds=len(v)))
summ = pd.DataFrame(rows)
summ.to_csv(OUT / "final_numbers.csv", index=False)

HEADLINE = [
    ("DEFAULTS AND THE REPAYMENT SCHEDULE", None),
    ("Default rate, seasonal workers, fixed repayments", "def_seasonal_fixed"),
    ("Default rate, seasonal workers, seasonal schedule", "def_seasonal_seasonal"),
    ("Cut in seasonal workers' default rate", "cut_seasonal"),
    ("Profit per applicant if everyone approved: gain from schedule", "gain_profit_all_from_schedule"),
    ("WHAT PREDICTS DEFAULT (AUC, fixed repayments)", None),
    ("Baseline logistic regression (mean income, raw CV)", "auc_base_lr_fixed"),
    ("All-features gradient boosting", "auc_all_gb_fixed"),
    ("Gain: residual-only minus baseline (logistic)", "auc_gain_resid_vs_base_lr_fixed"),
    ("Gain: cash-flow stats over baseline (boosting)", "auc_gain_cf_vs_base_gb_fixed"),
    ("Gain: STL features on top of cash-flow stats (boosting)", "auc_gain_stl_on_top_of_cf_gb_fixed"),
    ("WHO GETS APPROVED (share of workers who would repay, break-even cutoff)", None),
    ("Steady workers, boosting, fixed", "repaid_approved_steady_all_gb_fixed"),
    ("Seasonal workers, boosting, fixed", "repaid_approved_seasonal_all_gb_fixed"),
    ("Seasonal workers, basic logistic, fixed", "repaid_approved_seasonal_base_lr_fixed"),
    ("Seasonal workers, boosting, seasonal schedule", "repaid_approved_seasonal_all_gb_seasonal"),
    ("PROFIT PER APPLICANT", None),
    ("Boosting at break-even cutoff, fixed", "profit_gb_fixed"),
    ("Approve everyone, fixed", "profit_all_fixed"),
    ("Boosting at break-even cutoff, seasonal schedule", "profit_gb_seasonal"),
    ("Approve everyone, seasonal schedule", "profit_all_seasonal"),
    ("STRESS YEAR (12-week 10% slump), default among approved workers", None),
    ("Predicted by the model, fixed", "pd_pred_gb_fixed"),
    ("Realised in the stress year, fixed", "def_approved_stress_gb_fixed"),
    ("Predicted by the model, seasonal schedule", "pd_pred_gb_seasonal"),
    ("Realised in the stress year, seasonal schedule", "def_approved_stress_gb_seasonal"),
]
lookup = summ.set_index(["world", "metric"])


def fmt(world, key):
    if (world, key) not in lookup.index:
        return "-"
    r = lookup.loc[(world, key)]
    return f"{r['mean']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]"


print(f"\nMean [95% CI across {d['seed'].nunique()} simulations]\n")
print(f"{'':66s}{'no trend':>30s}{'with trend':>30s}")
for label, key in HEADLINE:
    if key is None:
        print(f"\n{label}")
    else:
        print(f"  {label:64s}{fmt('no_trend', key):>30s}{fmt('with_trend', key):>30s}")
print("\nSaved outputs/final_numbers.csv and data/final_seed_results.csv")