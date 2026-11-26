"""Shared setup for the model notebooks (05-10).

Every model notebook starts with:   from model_utils import *

It gives the SAME data, the SAME 5 folds and the SAME scoring to every model,
so the comparison in notebook 10 is fair.
The test set is loaded but must only be used in notebook 10.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_validate, cross_val_predict

OUT = Path(__file__).resolve().parent / "outputs"
RESULTS = OUT / "results"

# ---- data -------------------------------------------------------------------
df = pd.read_csv(OUT / "features.csv")
split = pd.read_csv(OUT / "split.csv")
with open(OUT / "feature_shortlist.json") as fh:
    cfg = json.load(fh)

TARGET, GROUP, FLAGS, INFO = cfg["target"], cfg["group"], cfg["flags"], cfg["info"]
FEATURES = cfg["shortlist"]          # 26 features chosen in notebook 03
ALL_FEATURES = cfg["all_features"]   # all 35, for the "26 vs 35" check
SKEWED = cfg["skewed"]               # |skew| > 1 on dev

test_ids = set(split.loc[split["set"] == "test", GROUP])
dev = df[~df[GROUP].isin(test_ids)].reset_index(drop=True)
test = df[df[GROUP].isin(test_ids)].reset_index(drop=True)   # locked until notebook 10
assert not set(dev[GROUP]) & set(test[GROUP])

X, y, groups = dev[FEATURES], dev[TARGET], dev[GROUP]

# ---- cross-validation ---------------------------------------------------------
cv = GroupKFold(n_splits=5)
SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}


def evaluate(model, name, features=None, save=True):
    """5-fold GroupKFold on dev. Prints and returns RMSE (± spread across folds), MAE, R².

    features: list of columns (default: the 26 shortlisted features).
    save:     also write the result to outputs/results/<name>.json for notebook 10.
    """
    features = FEATURES if features is None else features
    s = cross_validate(model, dev[features], y, groups=groups, cv=cv, scoring=SCORING)
    row = {"model": name, "n_features": len(features),
           "RMSE": round(-s["test_rmse"].mean(), 2), "RMSE_sd": round(s["test_rmse"].std(), 2),
           "MAE": round(-s["test_mae"].mean(), 2), "R2": round(s["test_r2"].mean(), 4),
           "fit_seconds": round(s["fit_time"].mean(), 2)}
    print(f"{name:<28} RMSE {row['RMSE']:7.1f} ± {row['RMSE_sd']:5.1f} | "
          f"MAE {row['MAE']:7.1f} | R² {row['R2']:6.3f} | fit {row['fit_seconds']:.1f}s")
    if save:
        RESULTS.mkdir(parents=True, exist_ok=True)
        safe = "".join(c if c.isalnum() else "_" for c in name).strip("_")
        with open(RESULTS / f"{safe}.json", "w") as fh:
            json.dump(row, fh, indent=2)
    return row


def cv_predictions(model, features=None):
    """Out-of-fold predictions for every dev row (each row predicted by a model that never saw its battery)."""
    features = FEATURES if features is None else features
    return cross_val_predict(model, dev[features], y, groups=groups, cv=cv)


def plot_cv_predictions(pred, name):
    """Two charts from CV predictions: predicted vs true RUL, and error vs true RUL (with the mean error per stage)."""
    import matplotlib.pyplot as plt
    pred = np.asarray(pred)
    err = pred - y.to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].scatter(y, pred, s=3, alpha=0.3)
    top = max(y.max(), pred.max())
    ax[0].plot([0, top], [0, top], "r--", label="perfect")
    ax[0].set(xlabel="true RUL (cycles)", ylabel="predicted RUL (cycles)",
              title=f"{name}: predicted vs true (CV)")
    ax[0].legend()
    ax[1].scatter(y, err, s=3, alpha=0.3)
    ax[1].axhline(0, c="r", ls="--")
    edges = [0, 100, 300, 600, 3000]
    stage = pd.cut(y, edges)
    mean_err = pd.Series(err).groupby(stage.to_numpy(), observed=True).mean()
    mids = [(a + min(b, y.max())) / 2 for a, b in zip(edges[:-1], edges[1:])]
    ax[1].plot(mids[:len(mean_err)], mean_err.to_numpy(), "ko-", label="mean error per stage")
    ax[1].set(xlabel="true RUL (cycles)", ylabel="error = predicted − true", title="Errors (residuals)")
    ax[1].legend()
    plt.tight_layout()
    plt.show()


def load_results():
    """All saved CV results as one table, best (lowest RMSE) first."""
    rows = [json.load(open(p)) for p in sorted(RESULTS.glob("*.json"))]
    if not rows:
        return pd.DataFrame(columns=["model", "n_features", "RMSE", "RMSE_sd", "MAE", "R2", "fit_seconds"])
    return pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)


print(f"model_utils: dev {dev.shape[0]} rows / {dev[GROUP].nunique()} batteries | "
      f"test {test.shape[0]} rows / {test[GROUP].nunique()} batteries (locked) | "
      f"{len(FEATURES)} features | 5-fold GroupKFold")
