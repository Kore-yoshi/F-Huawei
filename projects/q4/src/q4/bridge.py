"""C6 High local empirical bridge and isolated Medium source/type diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from scipy.special import expit, logit
from scipy.stats import spearmanr

from .common import OUT, RAW, HIGH_TASKS, SIX, save_json


def score_logit(score, eps=.005):
    x = np.asarray(score, float)
    if np.any(~np.isfinite(x)) or np.any((x < 0) | (x > 100)):
        raise ValueError("published score outside [0,100]")
    return logit(np.clip(x / 100, eps, 1 - eps))


def fit_local(loss, score, eps=.005):
    y = score_logit(score, eps)
    X = np.column_stack([np.ones(len(y)), 2.3 - np.asarray(loss, float)])
    result = lsq_linear(X, y, bounds=([-np.inf, 0], [np.inf, np.inf]), tol=1e-12,
                        max_iter=1000)
    if not result.success:
        raise RuntimeError(f"C6 local bridge fit failed: {result.message}")
    return result.x


def predict_high(loss, a, b, low, high):
    x = np.asarray(loss, float)
    supported = np.isfinite(x) & (x >= low) & (x <= high)
    return np.where(supported, 100 * expit(a + b * (2.3 - x)), np.nan), supported


def _rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def run() -> dict:
    bridge = pd.read_csv(RAW / "loss_benchmark_bridge_expanded.csv")
    bridge.Model = bridge.Model.astype(str).str.strip()
    c1 = pd.read_csv(OUT / "tables/C1_canonical_models.csv")
    cols = ["Model_trim", "Type", "type_class", "S_mean6"] + SIX
    bridge = bridge.merge(c1[cols], left_on="Model", right_on="Model_trim", validate="one_to_one")
    if len(bridge) != 75:
        raise RuntimeError("C6 model identity coverage differs from 75 exact C1 models")
    bridge.to_csv(OUT / "tables/C6_named_join.csv", index=False)
    high = bridge[bridge.Loss_Comparability.astype(str).str.startswith("High")].copy()
    medium = bridge[bridge.Loss_Comparability.astype(str).str.startswith("Medium")].copy()
    if len(high) != 7 or len(medium) != 68:
        raise RuntimeError("C6 High/Medium comparability counts changed")
    low, high_loss = float(high.Val_Loss.min()), float(high.Val_Loss.max())
    fits, loo_rows = [], []
    for target in HIGH_TASKS:
        loss = high.Val_Loss.to_numpy(float)
        score = high[target].to_numpy(float)
        coef = fit_local(loss, score)
        preds, const = [], []
        for i in range(len(high)):
            keep = np.arange(len(high)) != i
            local = fit_local(loss[keep], score[keep])
            pred = float(100 * expit(local[0] + local[1] * (2.3 - loss[i])))
            cpred = float(score[keep].mean())
            preds.append(pred); const.append(cpred)
            loo_rows.append(dict(target=target, Model=high.iloc[i].Model, Lobs=loss[i],
                                 observed_score=score[i], loo_prediction=pred,
                                 constant_loo_prediction=cpred,
                                 loo_error=pred - score[i], constant_error=cpred - score[i]))
        rho = spearmanr(2.3 - loss, score)
        fits.append(dict(target=target, n=len(high), a=float(coef[0]), b=float(coef[1]),
                         loss_min=low, loss_max=high_loss,
                         LOO_MAE=float(np.mean(np.abs(np.asarray(preds) - score))),
                         LOO_RMSE=_rmse(preds, score),
                         constant_LOO_MAE=float(np.mean(np.abs(np.asarray(const) - score))),
                         constant_LOO_RMSE=_rmse(const, score),
                         rho_improvement=float(rho.statistic),
                         beats_constant=_rmse(preds, score) < _rmse(const, score)))
    fits = pd.DataFrame(fits)
    fits.to_csv(OUT / "tables/C6_high_bridge_fits.csv", index=False)
    pd.DataFrame(loo_rows).to_csv(OUT / "tables/C6_high_bridge_LOO.csv", index=False)
    macro = fits[fits.target.eq("LB_Average")].iloc[0]
    support = dict(loss_min=low, loss_max=high_loss,
                   score_min=float(high.LB_Average.min()),
                   score_max=float(high.LB_Average.max()),
                   empirical_family="Pythia",
                   empirical_model_type="pretrained",
                   loss_source=sorted(high.Loss_Source.unique().tolist()),
                   tokenizer_validation_scope="same_Pythia_validation_source_only",
                   empirical_macro_predictive_support=bool(macro.beats_constant),
                   macro_LOO_RMSE=float(macro.LOO_RMSE),
                   constant_LOO_RMSE=float(macro.constant_LOO_RMSE),
                   high_n=7, medium_n=68,
                   C5_is_subset_not_external_test=True)
    save_json(OUT / "models/C6_empirical_high_bridge.json", support | dict(
        coefficients={r.target:dict(a=r.a, b=r.b) for r in fits.itertuples()}))
    medium["source_original"] = medium.Loss_Source.astype(str)
    medium["model_group"] = np.where(medium.type_class.eq("pretrained"), "pretrained",
                              np.where(medium.type_class.isin(["chat", "finetuned"]), "posttrained", "other"))
    medium["family"] = medium.Model.str.split("/").str[0]
    source_rows = []
    for (source, typ), g in medium.groupby(["source_original", "model_group"], dropna=False):
        rho = spearmanr(2.3 - g.Val_Loss, g.LB_Average).statistic if len(g) >= 3 else np.nan
        source_rows.append(dict(Loss_Source=source, model_group=typ, n=len(g),
                                loss_min=g.Val_Loss.min(), loss_max=g.Val_Loss.max(),
                                score_min=g.LB_Average.min(), score_max=g.LB_Average.max(),
                                rho_improvement=rho))
    pd.DataFrame(source_rows).to_csv(OUT / "tables/C6_medium_source_type.csv", index=False)
    diagnostic = []
    for (source, group), g in medium.groupby(["source_original", "model_group"], dropna=False):
        if len(g) < 3 or g.Val_Loss.nunique() < 2:
            diagnostic.append(dict(source=source, group=group, n_train=len(g),
                                   status="insufficient_within_source"))
            continue
        coef = fit_local(g.Val_Loss, g.LB_Average)
        diagnostic.append(dict(source=source, group=group, n_train=len(g),
                               a=float(coef[0]), b=float(coef[1]),
                               status="within_source_direction_only"))
    pd.DataFrame(diagnostic).to_csv(OUT / "tables/C6_medium_diagnostics.csv", index=False)
    # A same-base pair demonstrates why Medium cannot establish a universal Loss mapping.
    pair = medium[medium.Model.isin(["meta-llama/Meta-Llama-3-8B", "meta-llama/Meta-Llama-3-8B-Instruct"])]
    pair.to_csv(OUT / "tables/C6_medium_explicit_pair.csv", index=False)
    return support
