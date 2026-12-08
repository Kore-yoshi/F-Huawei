"""Five hundred paired, family-block Q4 contribution draws."""
from __future__ import annotations

import hashlib
import numpy as np
import pandas as pd

from .common import OUT, Q2, Q3, lscale, scale_coordinate, save_json
from .contribution_point import distribution_shapley
from .evolution_fit import fit_model
from .bootstrap_plan import draw_joint


def shapley(frame, coef, pars):
    frame = frame.copy()
    frame["x"] = scale_coordinate(frame.N_input.to_numpy(float),
                                   frame.D_cumulative.to_numpy(float), pars)
    result = distribution_shapley(frame, coef)
    for year in (2023, 2024):
        cohort = frame[pd.to_datetime(frame.release).dt.year.eq(year)]
        prefix = f"cohort_{year}"
        result[f"{prefix}_n"] = len(cohort)
        result[f"{prefix}_family_instances"] = cohort.family.nunique()
        result[f"{prefix}_N"] = float(np.exp(np.log(cohort.N_input).mean()))
        result[f"{prefix}_D"] = float(np.exp(np.log(cohort.D_cumulative).mean()))
    return {k: v for k, v in result.items() if k not in ("cohort_2023", "cohort_2024")}


def _block_from_draw(frame, key, selected, rep, kind, plan):
    parts = []
    for j, name in enumerate(selected):
        part = frame[frame[key].eq(name)].copy()
        instance = f"draw{j}:{name}"
        part[key] = instance
        parts.append(part)
        plan.append(dict(replicate=rep, kind=kind, draw_position=j,
                         original_group=name, instance_id=instance, n_rows=len(part),
                         model_ids="|".join(part.Model_lb.astype(str)) if kind == "family"
                         else "|".join(part.erow.astype(str))))
    return pd.concat(parts, ignore_index=True)


def run():
    train = pd.read_csv(OUT / "tables/evolution_training45.csv")
    train["release"] = pd.to_datetime(train.release)
    pop = pd.read_csv(OUT / "tables/C4_compute_population.csv")
    q2 = pd.read_csv(Q2 / "tables/bootstrap_replicates.csv").set_index("replicate")
    q3 = pd.read_csv(Q3 / "tables/parameter_bootstrap_optima.csv")
    q3 = q3[q3.kind.eq("paired_parameter")]
    upstream_ids = np.array(sorted(set(q2.index.astype(int)) & set(q3.replicate.astype(int))))
    if len(upstream_ids) == 0 or not {"E", "A", "B", "alpha", "beta"}.issubset(q2.columns):
        raise RuntimeError("Q2 paired bootstrap parameter inventory missing")
    rows, plans = [], []
    family_names = train.family.dropna().unique()
    org_names = pop.org_group.dropna().unique()
    joint = pd.read_csv(OUT / "intermediate/q4_joint_bootstrap_plan.csv").set_index("replicate")
    parameter_draws = pd.read_csv(OUT / "tables/uncertainty_replicate_parameters.csv").set_index("replicate")
    for rep in range(500):
        upstream, chosen, org_chosen, _ = draw_joint(rep, upstream_ids, family_names, org_names)
        ids = "|".join(f"{j}:{name}" for j, name in enumerate(chosen))
        source_hash = hashlib.sha256(ids.encode("utf-8")).hexdigest()
        if (rep not in joint.index or int(joint.loc[rep, "upstream_replicate"]) != upstream
                or joint.loc[rep, "family_sample_hash"] != source_hash):
            raise RuntimeError(f"Q4 joint bootstrap plan mismatch at replicate {rep}")
        if rep not in parameter_draws.index:
            rows.append(dict(replicate=rep, status="joint_uncertainty_draw_failed",
                             sample_ids_hash=source_hash, upstream_replicate=upstream))
            continue
        try:
            tr = _block_from_draw(train, "family", chosen, rep, "family", plans)
            pars = {key: float(q2.loc[upstream, key])
                    for key in ("E", "A", "B", "alpha", "beta")}
            tr["L_scale"] = lscale(tr.N_input.to_numpy(), tr.D_cumulative.to_numpy(), pars)
            tr["x"] = scale_coordinate(tr.N_input.to_numpy(), tr.D_cumulative.to_numpy(), pars)
            coef = fit_model(tr)["coefficients"]
            expected = parameter_draws.loc[rep, ["a", "b", "gamma"]].to_numpy(float)
            difference = float(np.max(np.abs(coef-expected)))
            if difference > 1e-8:
                raise RuntimeError(f"joint evolution coefficient mismatch: {difference}")
            result = shapley(tr, coef, pars)
            rows.append(dict(replicate=rep, status="success", sample_ids_hash=source_hash,
                             upstream_replicate=upstream, family_draw_instances=len(chosen),
                             coefficient_replay_max_abs_difference=difference,
                             a=float(coef[0]), b=float(coef[1]), gamma=float(coef[2]), **result))
        except Exception as exc:
            rows.append(dict(replicate=rep, status=f"failed:{type(exc).__name__}:{exc}",
                             sample_ids_hash=source_hash, upstream_replicate=upstream))
    pd.DataFrame(plans).to_csv(OUT / "intermediate/shapley_replayed_block_sampling_plan.csv", index=False)
    draws = pd.DataFrame(rows)
    tmp = OUT / "tables/shapley_bootstrap_draws.csv.tmp"
    draws.to_csv(tmp, index=False)
    tmp.replace(OUT / "tables/shapley_bootstrap_draws.csv")
    good = draws[draws.status.eq("success")]
    if good.empty:
        raise RuntimeError("No successful Q4 contribution bootstrap draw")
    fields = ["scale_points", "non_scale_time_association_points", "modeled_change_points",
              "observed_change_points", "observed_minus_modeled_residual",
              "scale_fraction", "time_fraction"]
    intervals, stability = [], []
    for name in fields:
        values = good[name].dropna()
        intervals.append(dict(component=name, n=len(values),
                              p025=float(values.quantile(.025)) if len(values) else np.nan,
                              median=float(values.median()) if len(values) else np.nan,
                              p975=float(values.quantile(.975)) if len(values) else np.nan,
                              uncertainty_kind="paired_upstream_family_block_parameter_interval_not_causal"))
        stability.append(dict(component=name, n=len(values),
                              fraction_positive=float((values > 0).mean()) if len(values) else np.nan,
                              fraction_negative=float((values < 0).mean()) if len(values) else np.nan,
                              fraction_zero=float((values == 0).mean()) if len(values) else np.nan,
                              interpretation="resample_sign_stability_not_causal_probability"))
    pd.DataFrame(intervals).to_csv(OUT / "tables/shapley_conditional_intervals.csv", index=False)
    pd.DataFrame(stability).to_csv(OUT / "tables/contribution_sign_stability.csv", index=False)
    summary = dict(requested=500, successful=len(good), failed=500-len(good),
                   upstream_draws_available=len(upstream_ids),
                   sampling="Q2 replicate sampled with replacement; paired family-block Q4 fit",
                   small_denominator_count=int(good.small_denominator.sum()),
                   negative_scale_count=int((good.scale_points < 0).sum()),
                   negative_time_count=int((good.non_scale_time_association_points < 0).sum()),
                   fractions_outside_0_1=int(((good.scale_fraction < 0) | (good.scale_fraction > 1)
                                               | (good.time_fraction < 0) | (good.time_fraction > 1)).sum()))
    save_json(OUT / "models/shapley_bootstrap_summary.json", summary)
    return summary
