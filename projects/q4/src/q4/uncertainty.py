"""Five hundred paired Q2/Q3, family, organization and frontier-calibration draws."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import expit

from .bootstrap_plan import draw_joint
from .bridge import fit_local
from .common import OUT, Q2, Q3, T0, lscale, scale_coordinate, save_json
from .contribution_point import distribution_shapley
from .evolution_fit import fit_model
from .frontier import TARGETS, _record_candidate, fit_compute


def block_sample(frame, key, rng=None, selected=None):
    labels = frame[key].dropna().unique()
    draw = np.asarray(selected) if selected is not None else rng.choice(labels, len(labels), replace=True)
    parts = []
    for j, name in enumerate(draw):
        part = frame[frame[key].eq(name)].copy()
        part[key] = f"draw{j}:{name}"
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def quantiles(frame, cols, by):
    result = []
    for key, group in frame.groupby(by, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key), n_success=len(group),
                   uncertainty_kind="conditional_grouped_parameter_interval")
        for col in cols:
            values = pd.to_numeric(group[col], errors="coerce").dropna()
            row.update({f"{col}_{suffix}": float(values.quantile(q)) if len(values) else np.nan
                        for suffix, q in (("p025", .025), ("median", .5), ("p975", .975))})
        result.append(row)
    return pd.DataFrame(result)


def _calibration_draw(hind, calibration, rng):
    selected = str(calibration.get("selected_origins", ""))
    origins = [x for x in selected.split("|") if x]
    mature = hind[hind.population.eq("pretrained") & hind.months.eq(3)
                  & hind.origin.isin(origins)
                  & hind.status.eq("pseudo_hindcast_submission_proxy")]
    if len(mature) < 3:
        return 0., "frontier_calibration_insufficient", len(mature)
    sampled = mature.iloc[rng.integers(0, len(mature), len(mature))]
    candidates = (0., .25, .5, .75, 1.)
    mae = {w: float(np.mean(np.abs(sampled[f"candidate_w{int(w*100):03d}"]
                                      - sampled.actual_record))) for w in candidates}
    return min(candidates, key=lambda w: (mae[w], w)), "resampled_mature_record_windows", len(mature)


def run(n_replicates: int = 500):
    if isinstance(n_replicates, bool) or not isinstance(n_replicates, int) or n_replicates <= 0:
        raise ValueError("n_replicates must be a positive integer")
    train = pd.read_csv(OUT / "tables/evolution_training45.csv")
    train["release"] = pd.to_datetime(train.release)
    pop = pd.read_csv(OUT / "tables/C4_compute_population.csv")
    high = pd.read_csv(OUT / "tables/C6_named_join.csv")
    high = high[high.Loss_Comparability.astype(str).str.startswith("High")]
    anchors = pd.read_csv(OUT / "tables/observed_record_anchors.csv")
    anchors = anchors[anchors.open_rule.eq("open_main")].set_index("population")
    hind = pd.read_csv(OUT / "tables/frontier_pseudo_hindcast.csv")
    calibration = pd.read_csv(OUT / "tables/frontier_record_calibration.csv")
    calibration = calibration[calibration.origin.eq(str(T0.date()))].set_index("population")
    q2 = pd.read_csv(Q2 / "tables/bootstrap_replicates.csv").set_index("replicate")
    q3 = pd.read_csv(Q3 / "tables/parameter_bootstrap_optima.csv")
    q3 = q3[q3.kind.eq("paired_parameter")]
    upstream_ids = np.array(sorted(set(q2.index.astype(int)) & set(q3.replicate.astype(int))))
    if not len(upstream_ids):
        raise RuntimeError("No paired Q2/Q3 upstream bootstrap replicates")
    families = train.family.dropna().unique()
    organizations = pop.org_group.dropna().unique()
    rows, forecasts, q3rows, failures, plans = [], [], [], [], []
    t_eval = (T0-pd.Timestamp("2023-01-01")).days/365.25
    for rep in range(n_replicates):
        upstream, family_draw, org_draw, rng = draw_joint(
            rep, upstream_ids, families, organizations)
        family_ids = "|".join(f"{j}:{name}" for j, name in enumerate(family_draw))
        org_ids = "|".join(f"{j}:{name}" for j, name in enumerate(org_draw))
        plans.append(dict(replicate=rep, upstream_replicate=upstream,
                          family_sample_hash=hashlib.sha256(family_ids.encode()).hexdigest(),
                          organization_sample_hash=hashlib.sha256(org_ids.encode()).hexdigest(),
                          family_draws_json=json.dumps(family_draw.tolist(), ensure_ascii=False),
                          organization_draws_json=json.dumps(org_draw.tolist(), ensure_ascii=False)))
        try:
            pars = {key: float(q2.loc[upstream, key])
                    for key in ("E", "A", "B", "alpha", "beta")}
            tr = block_sample(train, "family", selected=family_draw)
            tr["L_scale"] = lscale(tr.N_input.to_numpy(), tr.D_cumulative.to_numpy(), pars)
            tr["x"] = scale_coordinate(tr.N_input.to_numpy(), tr.D_cumulative.to_numpy(), pars)
            fit = fit_model(tr)
            a, b, gamma = map(float, fit["coefficients"])
            contribution = distribution_shapley(tr, fit["coefficients"])
            cp = block_sample(pop, "org_group", selected=org_draw)
            comp = fit_compute(cp)
            hh = high.iloc[rng.integers(0, len(high), len(high))]
            if hh.Val_Loss.nunique() < 2:
                raise RuntimeError("High resample has fewer than two distinct losses")
            ha, hb = map(float, fit_local(hh.Val_Loss, hh.LB_Average))
            w, w_status, n_mature = _calibration_draw(
                hind, calibration.loc["pretrained"], rng)
            row = dict(replicate=rep, status="success", a=a, b=b, gamma=gamma,
                       aC=comp["aC"], gC=comp["gC"], C0=comp["C0"],
                       aH=ha, bH=hb, w_pretrained=w, w_chat_finetuned=0.,
                       w_calibration_status=w_status, w_mature_windows=n_mature,
                       upstream_replicate=upstream,
                       family_blocks=tr.family.nunique(),
                       organization_blocks=cp.org_group.nunique(),
                       high_pairs=len(hh), evolution_optimality=fit["optimality"],
                       scale_points=contribution["scale_points"],
                       non_scale_time_association_points=contribution["non_scale_time_association_points"],
                       observed_minus_modeled_residual=contribution["observed_minus_modeled_residual"])
            rep_forecasts = []
            for population in ("pretrained", "chat_finetuned"):
                S0 = float(anchors.loc[population, "S0"])
                for label, target in TARGETS:
                    h = (target-T0).days/365.25
                    if population == "pretrained":
                        calibrated = _record_candidate(T0, target, S0, comp["C0"],
                                                       comp["gC"], b, gamma, pars, w, rhoC=.5)
                        structural = _record_candidate(T0, target, S0, comp["C0"],
                                                       comp["gC"], b, gamma, pars, 1., rhoC=.5)
                    else:
                        calibrated, structural = S0, np.nan
                    rep_forecasts.append(dict(replicate=rep, population=population,
                        label=label, target_date=str(target.date()), h_years=h,
                        potential_new_model=calibrated, record_frontier=calibrated,
                        structural_record_frontier=structural, w=w if population == "pretrained" else 0.,
                        upstream_replicate=upstream,
                        uncertainty_kind="paired_parameter_and_record_calibration_draw"))
            qq = q3[q3.replicate.eq(upstream)]
            if len(qq) != 3 or set(qq.budget_FLOPs) != {1e19, 1e22, 1e24}:
                raise RuntimeError("Q3 paired anchor rows missing")
            rep_q3rows = []
            for r in qq.itertuples():
                reducible = float(r.Loss) - pars["E"]
                if reducible <= 0:
                    raise ValueError("Q3 loss does not exceed sampled Q2 floor")
                score = float(100*expit(a-b*np.log(reducible)+gamma*t_eval))
                kappa = float(q2.loc[upstream, "quality_kappa"])
                quality_ratio = ((1 + kappa*(1-float(r.Q))) /
                                 (1 + kappa*(1-float(r.Q0))))
                reference_loss = pars["E"] + reducible/quality_ratio
                reference_score = float(100*expit(a-b*np.log(reference_loss-pars["E"])
                                                  +gamma*t_eval))
                scale_loss = float(lscale(float(r.N), float(r.D), pars))
                scale_score = float(100*expit(a-b*np.log(scale_loss-pars["E"])
                                              +gamma*t_eval))
                rep_q3rows.append(dict(replicate=rep, budget_FLOPs=r.budget_FLOPs,
                                       Q3_Loss=r.Loss, score_conditional_reference=score,
                                       reference_loss_same_NDp_Q0=reference_loss,
                                       score_reference_same_NDp_Q0=reference_score,
                                       reference_loss_same_ND_scale_only=scale_loss,
                                       score_reference_scale_only=scale_score,
                                       score_increment_quality_only=score-reference_score,
                                       score_increment=score-scale_score,
                                       upstream_replicate=upstream,
                                       uncertainty_kind="paired_Q2_Q3_grouped_Q4_parameter_draw"))
            rows.append(row)
            forecasts.extend(rep_forecasts)
            q3rows.extend(rep_q3rows)
        except Exception as exc:
            failures.append(dict(replicate=rep, upstream_replicate=upstream,
                                 status="failed", error=f"{type(exc).__name__}: {exc}"))
    pd.DataFrame(plans).to_csv(OUT / "intermediate/q4_joint_bootstrap_plan.csv", index=False)
    draws = pd.DataFrame(rows)
    pd.DataFrame(failures, columns=["replicate", "upstream_replicate", "status", "error"]).to_csv(
        OUT / "logs/bootstrap_failures.csv", index=False)
    draws.to_csv(OUT / "tables/uncertainty_replicate_parameters.csv", index=False)
    forecast_frame = pd.DataFrame(forecasts)
    forecast_frame.to_csv(OUT / "tables/uncertainty_forecast_draws.csv", index=False)
    q3frame = pd.DataFrame(q3rows)
    q3frame.to_csv(OUT / "tables/uncertainty_Q3_paired_draws.csv", index=False)
    if draws.empty:
        raise RuntimeError("No successful Q4 bootstrap draw")
    quantiles(draws, ["a", "b", "gamma", "gC", "C0", "aH", "bH", "w_pretrained"],
              ["status"]).to_csv(OUT / "tables/uncertainty_parameter_intervals.csv", index=False)
    quantiles(forecast_frame, ["potential_new_model", "record_frontier",
                               "structural_record_frontier"], ["population", "label"]).to_csv(
                                   OUT / "tables/uncertainty_forecast_intervals.csv", index=False)
    quantiles(q3frame, ["Q3_Loss", "score_conditional_reference", "score_increment"],
              ["budget_FLOPs"]).to_csv(
        OUT / "tables/uncertainty_Q3_intervals.csv", index=False)
    lofo = pd.read_csv(OUT / "tables/evolution_LOFO_predictions.csv")
    residual = lofo[lofo.model.eq("scale_time")].predicted - lofo[lofo.model.eq("scale_time")].observed
    save_json(OUT / "models/held_family_prediction_error_band.json",
              dict(kind="held_family_single_model_diagnostic_not_record_interval",
                   n=len(residual), residual_p025=float(residual.quantile(.025)),
                   residual_p975=float(residual.quantile(.975)),
                   calibrated_for_12_24_month_future=False))
    summary = dict(n_requested=n_replicates, n_success=len(draws), n_failed=len(failures),
                   paired_Q2_Q3_replicates=True,
                   paired_Q2_family_C4_contribution_forecast_draws=True,
                   w_calibration_resamples_mature_3m_windows=True,
                   grouped_family_and_organization=True,
                   high_paired_resampling=True,
                   fully_joint_observational_bootstrap=False,
                   limitation="w resamples fixed origin forecasts; cross-module organization-family covariance not identified")
    save_json(OUT / "models/uncertainty_summary.json", summary)
    return summary
