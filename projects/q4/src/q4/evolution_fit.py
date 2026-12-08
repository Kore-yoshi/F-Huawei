"""Family-weighted score-scale pseudo-Huber capability evolution fits."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr
from .common import OUT, REF, SIX, T0, frozen_parameters, lscale, save_json
MODEL_DEFS = {
    "scale_only": ("x",),
    "time_only": ("t",),
    "scale_time": ("x", "t"),
}



def group_weights(groups) -> np.ndarray:
    groups = np.asarray(groups)
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1 / counts[inverse].astype(float)
    return w * len(w) / w.sum()


def fit_model(frame: pd.DataFrame, model="scale_time", target="S_mean6", eps=.005,
              group_col="family", weight_mode="family", delta=4.) -> dict:
    """Fit the v1.2 score-scale family-weighted pseudo-Huber objective (delta=4)."""
    xcols = MODEL_DEFS[model]
    X = np.column_stack([np.ones(len(frame))] + [frame[c].to_numpy(float) for c in xcols])
    y = frame[target].to_numpy(float)
    if not len(y) or np.any(~np.isfinite(X)) or np.any(~np.isfinite(y)) or np.any((y < 0) | (y > 100)):
        raise ValueError("finite benchmark scores in [0, 100] and model covariates required")
    if weight_mode == "row":
        w = np.ones(len(frame))
    else:
        w = group_weights(frame[group_col].to_numpy())
    w = w / w.sum()
    if model == "scale_time":
        starts = ([-3, 2, .2], [-2, 1, 0], [-4, 4, .5])
        bounds = [(None, None), (0, None), (None, None)]
    elif model == "scale_only":
        starts = ([-3, 2], [-2, 1], [-4, 4])
        bounds = [(None, None), (0, None)]
    else:
        starts = ([-3, .2], [-2, 0], [-4, .5])
        bounds = [(None, None), (None, None)]
    delta = float(delta)
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError("pseudo-Huber delta must be positive and finite")

    def objective(p):
        score = 100 * expit(X @ p)
        error = score - y
        scaled = error / delta
        loss = delta ** 2 * np.sum(w * (np.hypot(1, scaled) - 1))
        dloss_de = w * error / np.hypot(1, scaled)
        gradient = X.T @ (dloss_de * score * (1 - score / 100))
        return float(loss), gradient

    results = []
    for start in starts:
        r = minimize(objective, start, jac=True, bounds=bounds, method="L-BFGS-B",
                     options={"maxiter": 10000, "ftol": 1e-13, "gtol": 1e-8,
                              "maxls": 50})
        results.append(r)
    best = min(results, key=lambda r: r.fun)
    gradient = objective(best.x)[1]
    projected = gradient.copy()
    if model != "time_only" and best.x[1] <= 1e-7:
        projected[1] = min(gradient[1], 0.)
    optimality = float(np.max(np.abs(projected)))
    if not best.success and optimality > 1e-5:
        raise RuntimeError(f"evolution {model} fit not converged: {best.message}; KKT={optimality}")
    bound_hit = bool(model != "time_only" and best.x[1] <= 1e-6)
    return dict(model=model, coefficients=best.x, objective=float(best.fun),
                optimality=optimality, n=len(frame), n_groups=frame[group_col].nunique(),
                bound_hit=bound_hit, loss="family_weighted_score_pseudo_huber", delta=delta,
                starts=[dict(x=r.x.tolist(), cost=float(r.fun), success=bool(r.success),
                             optimality=float(np.max(np.abs(objective(r.x)[1]))), message=str(r.message))
                        for r in results])


def predict(frame: pd.DataFrame, fit: dict) -> np.ndarray:
    X = np.column_stack([np.ones(len(frame))] + [frame[c].to_numpy(float) for c in MODEL_DEFS[fit["model"]]])
    return 100 * expit(X @ fit["coefficients"])


def _metrics(observed, predicted) -> dict:
    observed, predicted = np.asarray(observed, float), np.asarray(predicted, float)
    resid = predicted - observed
    sst = np.sum((observed - observed.mean()) ** 2)
    rho = spearmanr(observed, predicted).statistic if len(observed) > 2 else np.nan
    return dict(n=len(observed), MAE=float(np.mean(np.abs(resid))),
                RMSE=float(np.sqrt(np.mean(resid ** 2))),
                R2=float(1 - np.sum(resid ** 2) / sst) if sst > 0 else np.nan,
                R2_pred=float(1 - np.sum(resid ** 2) / sst) if sst > 0 else np.nan,
                Spearman=float(rho), bias=float(np.mean(resid)))
