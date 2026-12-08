"""Fit and validate the v1.2 capability evolution relation."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .common import OUT, SIX, frozen_parameters, save_json
MODEL_DEFS = {
    "scale_only": ("x",),
    "time_only": ("t",),
    "scale_time": ("x", "t"),
}

from .evolution_fit import MODEL_DEFS, group_weights, fit_model, predict, _metrics
from .evolution_data import _training
from .contribution_point import _shapley

def run() -> dict:
    train = _training()
    pars = frozen_parameters()
    fits = {name: fit_model(train, name) for name in MODEL_DEFS}
    records = []
    for name, fit in fits.items():
        records.append(dict(model=name, n=fit["n"], groups=fit["n_groups"],
                            coefficients=fit["coefficients"].tolist(), objective=fit["objective"],
                            optimality=fit["optimality"], bound_hit=fit["bound_hit"]))
    pd.DataFrame(records).to_csv(OUT / "tables/evolution_model_fits.csv", index=False)
    save_json(OUT / "models/evolution_fits.json", {name:dict(model=name,
              coefficients=fit["coefficients"].tolist(), objective=fit["objective"],
              optimality=fit["optimality"], bound_hit=fit["bound_hit"], starts=fit["starts"])
              for name,fit in fits.items()})
    lofo_rows, summary = [], []
    for model in MODEL_DEFS:
        for family, test in train.groupby("family"):
            tr = train[~train.family.eq(family)]
            fit = fit_model(tr, model)
            preds = predict(test, fit)
            for row, pred in zip(test.itertuples(), preds):
                lofo_rows.append(dict(model=model, family=family, Model_lb=row.Model_lb,
                                      observed=row.S_mean6, predicted=float(pred),
                                      error=float(pred-row.S_mean6), n_train=len(tr),
                                      n_train_groups=tr.family.nunique()))
    lofo = pd.DataFrame(lofo_rows)
    lofo.to_csv(OUT / "tables/evolution_LOFO_predictions.csv", index=False)
    for model, g in lofo.groupby("model"):
        metrics = _metrics(g.observed, g.predicted)
        family_rmse = g.groupby("family").apply(lambda x: _metrics(x.observed,x.predicted)["RMSE"], include_groups=False)
        high_cutoff = float(train.S_mean6.quantile(.75))
        high = g[g.observed.ge(high_cutoff)]
        summary.append(dict(model=model, **metrics, family_mean_RMSE=float(family_rmse.mean()),
                            high_score_cutoff=high_cutoff, high_score_n=len(high),
                            high_score_MAE=float(np.mean(np.abs(high.error))) if len(high) else np.nan,
                            high_score_bias=float(high.error.mean()) if len(high) else np.nan))
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "tables/evolution_LOFO_summary.csv", index=False)
    holdouts, holdout_rows = [], []
    for cutoff in ("2023-12-31", "2024-04-30", "2024-06-30"):
        tr = train[train.release.le(cutoff)]
        te = train[train.release.gt(cutoff)]
        for model in MODEL_DEFS:
            if len(tr)<15 or tr.family.nunique()<5 or len(te)==0:
                holdouts.append(dict(cutoff=cutoff, model=model, n_train=len(tr),
                                     n_test=len(te), train_groups=tr.family.nunique(), status="insufficient"))
                continue
            fit = fit_model(tr, model)
            pred = predict(te, fit)
            holdouts.append(dict(cutoff=cutoff, model=model, n_train=len(tr),
                                 n_test=len(te), train_groups=tr.family.nunique(),
                                 **_metrics(te.S_mean6,pred), status="evaluated"))
            for row, val in zip(te.itertuples(), pred):
                holdout_rows.append(dict(cutoff=cutoff, model=model, Model_lb=row.Model_lb,
                                         family=row.family, release=str(row.release.date()),
                                         observed=row.S_mean6, predicted=float(val),
                                         error=float(val-row.S_mean6)))
    pd.DataFrame(holdouts).to_csv(OUT / "tables/evolution_release_holdouts.csv", index=False)
    pd.DataFrame(holdout_rows).to_csv(OUT / "tables/evolution_release_predictions.csv", index=False)
    task_rows = []
    for target in SIX:
        fit = fit_model(train, "scale_time", target=target)
        task_rows.append(dict(target=target, a=fit["coefficients"][0], b=fit["coefficients"][1],
                              gamma=fit["coefficients"][2], bound_hit=fit["bound_hit"],
                              optimality=fit["optimality"]))
    pd.DataFrame(task_rows).to_csv(OUT / "tables/evolution_task_diagnostics.csv", index=False)
    shapley = _shapley(train, fits["scale_time"], pars)
    main = fits["scale_time"]
    result = dict(n=len(train), groups=train.family.nunique(), a=float(main["coefficients"][0]),
                  b=float(main["coefficients"][1]), gamma=float(main["coefficients"][2]),
                  LOFO_RMSE=float(summary[summary.model.eq("scale_time")].iloc[0].RMSE),
                  scale_points=shapley["scale_points"],
                  non_scale_time_association_points=shapley["non_scale_time_association_points"],
                  observed_minus_modeled_residual=shapley["observed_minus_modeled_residual"])
    save_json(OUT / "models/evolution_main.json", result)
    # The audited N/D crosswalk contains only literal pretrained models.  A
    # post-trained slope cannot be identified from C1 scores alone, nor may it
    # be copied from the pretrained fit.  Expose the gate to downstream steps.
    post = dict(status="insufficient_independent_base_lineages", coefficients=None,
                n_verified_ND=0, n_independent_base_lineages=0,
                source="approved_nd_verified.csv: literal pretrained N/D crosswalk",
                formal_record_policy="hold_observed_record", parameter_transfer_used=False)
    save_json(OUT / "models/evolution_posttrained.json", post)
    return result
