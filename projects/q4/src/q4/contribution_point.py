"""Distribution Shapley decomposition of the 2023 to 2024 model population."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

from .common import OUT, save_json
from .evolution_fit import group_weights


def distribution_shapley(train: pd.DataFrame, coef) -> dict:
    cohorts = []
    for year in (2023, 2024):
        group = train[pd.to_datetime(train.release).dt.year.eq(year)].copy()
        if group.empty:
            raise RuntimeError(f"{year} decomposition cohort absent")
        weights = group_weights(group.family.to_numpy())
        weights /= weights.sum()
        cohorts.append(dict(year=year, n=len(group), n_groups=group.family.nunique(),
                            weights=weights, x=group.x.to_numpy(float),
                            t=group.t.to_numpy(float),
                            actual_group_equal_mean=float(np.average(group.S_mean6, weights=weights)),
                            mean_x=float(np.average(group.x, weights=weights)),
                            mean_t=float(np.average(group.t, weights=weights))))
    c0, c1 = cohorts
    a, b, gamma = map(float, coef)
    f = lambda x, t: 100 * expit(a + b * x + gamma * t)
    # Pair each starting model with each ending model, retaining both populations.
    pair_weight = np.outer(c0["weights"], c1["weights"])
    f00 = float(np.dot(c0["weights"], f(c0["x"], c0["t"])))
    f11 = float(np.dot(c1["weights"], f(c1["x"], c1["t"])))
    f10 = float(np.sum(pair_weight * f(c1["x"][None, :], c0["t"][:, None])))
    f01 = float(np.sum(pair_weight * f(c0["x"][:, None], c1["t"][None, :])))
    scale = .5 * ((f10 - f00) + (f11 - f01))
    time = .5 * ((f01 - f00) + (f11 - f10))
    model_change = f11 - f00
    if not np.isclose(scale + time, model_change, atol=1e-10):
        raise RuntimeError("distribution Shapley identity failed")
    actual_change = c1["actual_group_equal_mean"] - c0["actual_group_equal_mean"]
    small = abs(model_change) < .5
    return dict(cohort_2023={k: v for k, v in c0.items() if k not in ("weights", "x", "t")},
                cohort_2024={k: v for k, v in c1.items() if k not in ("weights", "x", "t")},
                f00=f00, f10=f10, f01=f01, f11=f11, scale_points=scale,
                non_scale_time_association_points=time, modeled_change_points=model_change,
                actual_change_points=actual_change, observed_change_points=actual_change,
                observed_minus_modeled_residual=actual_change - model_change,
                scale_fraction=np.nan if small else scale / model_change,
                time_fraction=np.nan if small else time / model_change,
                small_denominator=small, denominator_threshold_points=.5,
                method="full_population_pairwise_family_weighted_shapley",
                causal_technology_effect_identified=False)


def _shapley(train: pd.DataFrame, fit: dict, pars: dict) -> dict:
    result = distribution_shapley(train, fit["coefficients"])
    save_json(OUT / "models/shapley_decomposition.json", result)
    pd.DataFrame([dict(component="scale", points=result["scale_points"], fraction=result["scale_fraction"]),
                  dict(component="non_scale_time_association",
                       points=result["non_scale_time_association_points"], fraction=result["time_fraction"]),
                  dict(component="observed_minus_modeled_residual",
                       points=result["observed_minus_modeled_residual"], fraction=np.nan)]).to_csv(
                           OUT / "tables/shapley_components.csv", index=False)
    return result
