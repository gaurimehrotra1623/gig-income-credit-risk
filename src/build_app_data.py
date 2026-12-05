"""
Build the data files the web app needs, so the app never has to run the slow STL steps.

Writes to app/data/:
  population_<world>.npz   weekly income (3,000 workers x 156 weeks), worker type, and each
                           worker's seasonal profile from STL (used for the seasonal schedule)
  predictions.csv          out-of-fold default probabilities (basic logistic regression and
                           all-features gradient boosting) plus loan outcomes in a normal year
                           and in a stress year, for both repayment schedules

Run once from the project root:  python src/build_app_data.py     (about 5 minutes)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from simulate_income import simulate_population
from features_ml import rich_features, BASE, ALL
from loan_sim import simulate_loan

ROOT = Path(__file__).resolve().parent.parent
APP_DATA = ROOT / "app" / "data"
APP_DATA.mkdir(parents=True, exist_ok=True)

N_WORKERS, SEED, OBS = 3000, 2024, 104
LIVING, LOAN, BUFFER = 0.70, 0.25, 3
STRESS_CUT, STRESS_WEEKS = 0.10, (20, 32)
WORLDS = {"no_trend": 0.0, "with_trend": 5.0}

pred_frames = []
for world, trend_std in WORLDS.items():
    inc = simulate_population(n_workers=N_WORKERS, seed=SEED, trend_std=trend_std)
    incomes, kinds, profiles, feats, labels = [], [], [], [], []
    for wid, g in inc.groupby("worker_id"):
        g = g.sort_values("week")
        x = g["income"].to_numpy()
        f, prof = rich_features(x[:OBS])
        stressed = x[OBS:].copy()
        stressed[STRESS_WEEKS[0]:STRESS_WEEKS[1]] *= 1 - STRESS_CUT
        lab = {}
        for s, p in [("fixed", None), ("seasonal", prof)]:
            lab[f"y_{s}"] = simulate_loan(x[OBS:], f["mean_income"], LIVING, LOAN, BUFFER, p)
            lab[f"ys_{s}"] = simulate_loan(stressed, f["mean_income"], LIVING, LOAN, BUFFER, p)
        incomes.append(x)
        kinds.append(g["archetype"].iloc[0])
        profiles.append(prof)
        feats.append(f)
        labels.append(lab)
        if len(incomes) % 500 == 0:
            print(f"  {world}: {len(incomes)}/{N_WORKERS}", flush=True)
    np.savez_compressed(APP_DATA / f"population_{world}.npz",
                        income=np.array(incomes, dtype=np.float32),
                        kinds=np.array(kinds, dtype="U8"),
                        profile=np.array(profiles, dtype=np.float32))
    F, L = pd.DataFrame(feats), pd.DataFrame(labels)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    for s in ["fixed", "seasonal"]:
        y = L[f"y_{s}"].to_numpy()
        p_base = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
                                   F[BASE], y, cv=cv, method="predict_proba")[:, 1]
        p_gb = cross_val_predict(HistGradientBoostingClassifier(
            learning_rate=0.05, max_leaf_nodes=6, l2_regularization=1.0, max_iter=150, random_state=0),
            F[ALL], y, cv=cv, method="predict_proba")[:, 1]
        pred_frames.append(pd.DataFrame({
            "world": world, "schedule": s, "worker_id": np.arange(len(y)), "archetype": kinds,
            "y": y, "ys": L[f"ys_{s}"].to_numpy(),
            "p_base": p_base.round(5), "p_gb": p_gb.round(5)}))
    print("built", world, flush=True)

pd.concat(pred_frames, ignore_index=True).to_csv(APP_DATA / "predictions.csv", index=False)
print("Saved app data to", APP_DATA)