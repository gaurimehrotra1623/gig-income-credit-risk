"""
Task 2: does the seasonal-repayment finding survive?

The finding: repayments that follow a worker's own seasonal pattern cut seasonal workers'
defaults. Two things could have flattered it:
  1. In the simulation the seasonal pattern repeated EXACTLY every year. Here the amplitude
     and timing of each worker's seasonality drift from year to year, so the schedule
     (learned from the first two years) no longer fits the loan year perfectly.
  2. Living costs were completely fixed. Here a share of them flexes with income, as when
     workers cut spending in a bad week.

Fixed vs seasonally adjusted repayment, no-trend world, same loan as before
(living 70%, payment 25%, buffer 3 payments). 'flex' = share of living costs that moves
with that week's income.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

N = 2000
SEED = 21
OBS, LOAN_WEEKS = 104, 52
MARGIN, LOSS = 0.10, 0.60
DRIFTS = {"none": (0.0, 0.0), "moderate": (0.25, 2.0), "strong": (0.5, 4.0)}   # (amplitude sd, timing sd in weeks)
FLEX = [0.0, 0.3, 0.6]
TYPES = ["steady", "seasonal", "volatile"]


def simulate(n, amp_sd, phase_sd, seed):
    rng = np.random.default_rng(seed)
    T = OBS + LOAN_WEEKS
    weeks = np.arange(T)
    year = weeks // 52
    n_years = year.max() + 1
    kinds = rng.choice(3, size=n, p=[0.35, 0.35, 0.30])
    amp = np.array([400, 1800, 900])[kinds]
    noise_sd = np.array([300, 350, 400])[kinds]
    shock_p = np.array([0.015, 0.015, 0.08])[kinds]
    base = rng.normal(6000, 800, n)

    amp_mult = np.clip(1 + rng.normal(0, amp_sd, (n, n_years)), 0.2, None) if amp_sd > 0 else np.ones((n, n_years))
    shift = rng.normal(0, phase_sd, (n, n_years)) if phase_sd > 0 else np.zeros((n, n_years))
    pos = (weeks % 52)[None, :] - shift[:, year]
    shape = (0.4 * np.sin(2 * np.pi * (pos - 13) / 52)
             + 0.6 * np.exp(-0.5 * ((pos - 43) / 4) ** 2)
             - 0.5 * np.exp(-0.5 * ((pos - 26) / 5) ** 2))
    seasonal = amp[:, None] * amp_mult[:, year] * shape

    noise = rng.normal(0, 1, (n, T)) * noise_sd[:, None]
    hit = (rng.random((n, T)) < shock_p[:, None]).astype(float)
    shocks = -hit * np.clip(rng.normal(2500, 1200, (n, T)), 0, None)
    return np.clip(base[:, None] + seasonal + noise + shocks, 0, None), kinds


def seasonal_profile(obs_row):
    prof = STL(pd.Series(obs_row), period=52, robust=True).fit().seasonal.to_numpy()[-52:]
    return prof - prof.mean()


def defaults(future, mean, profile, flex, living=0.70, loan=0.25, buffer=3):
    """Vectorised loan year for all workers. Returns 1 where cash ever goes below zero."""
    cash = buffer * loan * mean
    dead = np.zeros(len(mean), bool)
    for w in range(future.shape[1]):
        pay = loan * mean if profile is None else np.maximum(loan * mean * (1 + profile[:, w] / mean), 0)
        liv = living * mean * ((1 - flex) + flex * future[:, w] / mean)
        cash = cash + future[:, w] - liv - pay
        dead |= cash < 0
    return dead.astype(int)


rows = []
for dname, (a, p) in DRIFTS.items():
    income, kinds = simulate(N, a, p, SEED)
    obs, fut = income[:, :OBS], income[:, OBS:]
    mean = obs.mean(axis=1)
    prof = np.vstack([seasonal_profile(o) for o in obs])
    print("built:", dname, flush=True)
    for flex in FLEX:
        for sched in ["fixed", "seasonal"]:
            y = defaults(fut, mean, prof if sched == "seasonal" else None, flex)
            r = dict(drift=dname, flex=flex, schedule=sched,
                     profit_approve_all=float(np.mean((1 - y) * MARGIN - y * LOSS)))
            for k, t in enumerate(TYPES):
                r[t] = y[kinds == k].mean()
            rows.append(r)

res = pd.DataFrame(rows)
res.to_csv(OUT / "schedule_robustness.csv", index=False)

w = res.pivot_table(index=["drift", "flex"], columns="schedule", values=["seasonal", "steady", "volatile", "profit_approve_all"])
summary = pd.DataFrame({
    "seasonal wkrs, fixed": w[("seasonal", "fixed")], "seasonal wkrs, adjusted": w[("seasonal", "seasonal")],
    "cut": 1 - w[("seasonal", "seasonal")] / w[("seasonal", "fixed")],
    "steady, fixed": w[("steady", "fixed")], "volatile, fixed": w[("volatile", "fixed")],
    "profit all, fixed": w[("profit_approve_all", "fixed")], "profit all, adjusted": w[("profit_approve_all", "seasonal")],
}).loc[[(d, f) for d in DRIFTS for f in FLEX]]
print("\n=== Default rate of SEASONAL workers; 'cut' = relative drop from the adjusted schedule ===")
print(summary.round(3).to_string())

# ---- figure: two plain panels
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
panels = [(axes[0], "drift", list(DRIFTS), lambda v: res[(res.drift == v) & (res.flex == 0.0)],
           "If each worker's seasonality drifts from year to year\n(none / moderate / strong)"),
          (axes[1], "flex", FLEX, lambda v: res[(res.drift == "none") & (res.flex == v)],
           "If workers cut spending when income dips\n(share of living costs that flexes with income)")]
for ax, _, levels, pick, title in panels:
    x = np.arange(len(levels))
    fx = [pick(v)[pick(v).schedule == "fixed"]["seasonal"].iloc[0] for v in levels]
    ad = [pick(v)[pick(v).schedule == "seasonal"]["seasonal"].iloc[0] for v in levels]
    ax.bar(x - 0.19, fx, 0.38, color="#c0392b", label="Fixed repayments")
    ax.bar(x + 0.19, ad, 0.38, color="#0f3460", label="Repayments follow seasonal pattern")
    for i in range(len(levels)):
        ax.text(x[i] - 0.19, fx[i] + 0.006, f"{fx[i]:.0%}", ha="center", fontsize=9)
        ax.text(x[i] + 0.19, ad[i] + 0.006, f"{ad[i]:.0%}", ha="center", fontsize=9)
        if fx[i] > 0:
            ax.text(x[i], max(fx[i], ad[i]) + 0.035, f"{1 - ad[i] / fx[i]:.0%} lower", ha="center", fontsize=9, color="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in levels])
    ax.set_title(title, fontsize=10)
axes[0].set_ylabel("Default rate of seasonal workers")
axes[0].set_ylim(0, 0.42)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.06))
fig.suptitle("Does matching repayments to seasonality still help when the simulation is made less friendly?", y=1.02)
fig.tight_layout()
fig.savefig(OUT / "schedule_robustness.png", dpi=150, bbox_inches="tight")
print("\nSaved outputs/schedule_robustness.png and schedule_robustness.csv")