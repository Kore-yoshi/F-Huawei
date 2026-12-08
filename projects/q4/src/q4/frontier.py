"""C4 compute trend, Q3 conditional mapping, and calibrated record forecasts."""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import least_squares
from sklearn.linear_model import QuantileRegressor

from .common import (OUT, Q2, Q3, SEED, SIX, T0, OPEN_LICENSES, STRICT_LICENSES,
                     frozen_parameters, lscale, quantity_optimum, compute_exponent, save_json)
from .evolution_fit import fit_model, group_weights
from .bridge import score_logit


ORIGINS = list(pd.date_range("2023-06-30", "2024-12-31", freq="ME"))
TARGETS = [("archive_12m", pd.Timestamp("2026-03-13")),
           ("archive_24m", pd.Timestamp("2027-03-13")),
           ("competition_origin_12m", pd.Timestamp("2027-09-25")),
           ("competition_origin_24m", pd.Timestamp("2028-09-25"))]


def _raw_with_open() -> pd.DataFrame:
    raw = pd.read_csv(OUT / "audit/C1_raw_scored.csv")
    raw["submit"] = pd.to_datetime(raw.submit, errors="coerce")
    canon = pd.read_csv(OUT / "tables/C1_canonical_models.csv")
    c4 = canon.set_index("Model_trim").C4_open_verified.to_dict()
    raw["C4_open_verified"] = raw.Model_trim.map(c4)
    raw["license_normalized"] = raw.license_normalized.fillna("").astype(str).str.strip().str.lower()
    license_yes = raw.license_normalized.isin(OPEN_LICENSES)
    raw["open_conflict"] = license_yes & raw.C4_open_verified.eq("No")
    raw["open_main"] = (license_yes | raw.C4_open_verified.eq("Yes")) & ~raw.open_conflict
    raw["open_strict"] = raw.license_normalized.isin(STRICT_LICENSES) & ~raw.open_conflict
    raw["open_wide_unknown"] = (raw.open_main | raw.license_normalized.isin(["", "other", "unknown"])) & ~raw.open_conflict
    return raw


def asof(raw: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    x = raw[raw.submit.notna() & raw.submit.le(origin)].copy()
    x = x.sort_values(["Model_trim", "submit", "source_row_0based"], kind="stable", na_position="first")
    return x.drop_duplicates("Model_trim", keep="last")


def record_at(raw: pd.DataFrame, origin: pd.Timestamp, population: str,
              open_col="open_main") -> dict:
    can = asof(raw, origin)
    can = can[can[open_col].eq(True) & can.S_mean6.notna()]
    if population == "pretrained":
        can = can[can.type_class.eq("pretrained")]
    elif population == "chat_finetuned":
        can = can[can.type_class.isin(["chat", "finetuned"])]
    else:
        can = can[can.type_class.eq(population)]
    if not len(can):
        return dict(population=population, origin=str(origin.date()), open_rule=open_col,
                    status="no_observed_record", S0=np.nan)
    row = can.loc[can.S_mean6.idxmax()]
    return dict(population=population, origin=str(origin.date()), open_rule=open_col,
                status="observed_submission_record", S0=float(row.S_mean6),
                Model=str(row.Model_trim), source_row_0based=int(row.source_row_0based),
                Submission_Date=str(row.submit.date()), license=str(row["Hub License"]),
                type_class=str(row.type_class), n_eligible=len(can),
                six_task_mean_from_one_model=True)


def fit_compute(pop: pd.DataFrame, origin=T0, q=.9, weight="org_date") -> dict:
    p = pop[pd.to_datetime(pop.release).le(origin)].copy()
    if len(p) < 15 or p.org_group.nunique() < 5:
        raise RuntimeError(f"C4 compute fit insufficient at {origin}: n={len(p)}")
    p["tC_fit"] = (pd.to_datetime(p.release) - origin).dt.days / 365.25
    if weight == "org_date":
        key = p.org_group.astype(str) + "|" + pd.to_datetime(p.release).dt.strftime("%Y-%m-%d")
    elif weight == "org_year":
        key = p.org_group.astype(str) + "|" + pd.to_datetime(p.release).dt.year.astype(str)
    else:
        key = pd.Series(np.arange(len(p)), index=p.index)
    weights = 1 / key.groupby(key).transform("size")
    reg = QuantileRegressor(quantile=q, alpha=.001, solver="highs")
    reg.fit(p[["tC_fit"]], np.log(p.C_reported / 1e23), sample_weight=weights)
    return dict(q=q, alpha=.001, n=len(p), organizations=p.org_group.nunique(),
                origin=str(origin.date()), weight=weight, aC=float(reg.intercept_),
                gC=float(reg.coef_[0]), C0=float(1e23 * np.exp(reg.intercept_)))


def damped_time(h, tau=2.):
    h = np.asarray(h, float)
    if np.any(~np.isfinite(h)) or np.any(h < 0) or not (np.isinf(tau) or tau > 0):
        raise ValueError("nonnegative finite horizon and positive tau required")
    return h if np.isinf(tau) else -tau * np.expm1(-h / tau)


def potential(h, S0, C0, gC, b, gamma, pars, rhoC=.5, rhoT=1.,
              conversion=1., tau=2., w=1.):
    """Compute-optimal structural gain and calibrated candidate record score."""
    h = np.asarray(h, float)
    if (np.any(~np.isfinite(h)) or np.any(h < 0) or not 0 < S0 < 100
            or not np.isfinite(C0) or C0 <= 0 or conversion <= 0
            or not np.isfinite(gC) or not 0 <= w <= 1):
        raise ValueError("frontier horizon/record domain")
    Cbase = C0 * conversion
    Ch = Cbase * np.exp(rhoC * gC * h)
    base = quantity_optimum(Cbase, pars)
    future = quantity_optimum(Ch, pars)
    omega = compute_exponent(pars)
    scale_gain = b * omega * rhoC * gC * h
    time_gain = rhoT * gamma * damped_time(h, tau)
    structural_gain = scale_gain + time_gain
    structural = 100 * expit(logit(S0 / 100) + structural_gain)
    value = 100 * expit(logit(S0 / 100) + w * structural_gain)
    return dict(potential=value, Ch=Ch, N=future["N"], D=future["D"],
                Lqty=future["Loss"], base_Lqty=base["Loss"],
                scale_logit_gain=scale_gain, time_logit_gain=time_gain,
                structural_logit_gain=structural_gain,
                structural_potential=structural, omega=omega,
                delta_x=omega * rhoC * gC * h)


def _history(raw: pd.DataFrame) -> pd.DataFrame:
    dates = sorted(set(pd.date_range("2024-06-30", T0, freq="ME").tolist() + [T0]))
    rows = []
    for date in dates:
        can = asof(raw, date)
        for group in ("pretrained", "chat_finetuned", "merge", "continued", "multimodal", "other"):
            r = record_at(raw, date, group)
            recent = can[can.open_main.eq(True) & can.submit.gt(date-pd.Timedelta(days=90))]
            if group == "chat_finetuned":
                recent = recent[recent.type_class.isin(["chat", "finetuned"])]
            else:
                recent = recent[recent.type_class.eq(group)]
            rows.append(dict(date=str(date.date()), population=group,
                             record_S=r.get("S0", np.nan), record_Model=r.get("Model"),
                             n_cumulative=r.get("n_eligible", 0), n_90d=len(recent),
                             q90_90d=recent.S_mean6.quantile(.9) if len(recent) else np.nan,
                             q95_90d=recent.S_mean6.quantile(.95) if len(recent) else np.nan))
    return pd.DataFrame(rows)


def _compute_sensitivities(pop: pd.DataFrame) -> pd.DataFrame:
    cross = pd.read_csv(OUT / "tables/evolution_training45.csv")
    variants = [
        ("q0.8", pop, .8, "org_date"),
        ("q0.9_main", pop, .9, "org_date"),
        ("q0.95", pop, .95, "org_date"),
        ("matched_45_reference", pop[pop.erow.isin(cross.erow)], .9, "org_date"),
        ("exclude_MoE_notes", pop[~pop["Parameters notes"].fillna("").str.contains("active|activated|expert", case=False, regex=True)], .9, "org_date"),
        ("confident_only", pop[pop.Confidence.eq("Confident")], .9, "org_date"),
        ("from_2021", pop[pd.to_datetime(pop.release).ge("2021-01-01")], .9, "org_date"),
        ("organization_year_weight", pop, .9, "org_year"),
    ]
    out = []
    for name, subset, q, weight in variants:
        try:
            out.append(dict(sensitivity=name, status="fitted", **fit_compute(subset,T0,q,weight)))
        except Exception as exc:
            out.append(dict(sensitivity=name, status=f"failed:{type(exc).__name__}:{exc}", n=len(subset)))
    return pd.DataFrame(out)


def _q3_bridge(a, b, gamma) -> pd.DataFrame:
    q3 = pd.read_csv(Q3 / "tables/optimal_allocations.csv")
    high = json.loads((OUT / "models/C6_empirical_high_bridge.json").read_text(encoding="utf-8"))
    low, upper = high["loss_min"], high["loss_max"]
    t_eval = (T0-pd.Timestamp("2023-01-01")).days/365.25
    numeric_support = q3.Loss.between(low, upper)
    q3["high_numeric_range_support"] = numeric_support
    # Q3's theoretical loss has no verified Pythia tokenizer/validation source.
    q3["high_source_support"] = False
    q3["high_model_type_support"] = True  # conditional mapping is pretrained
    q3["high_support"] = False
    q3["score_high_supported"] = np.nan
    q3["empirical_macro_predictive_support"] = high["empirical_macro_predictive_support"]
    pars = frozen_parameters()
    reducible = q3.Loss.to_numpy(float) - pars["E"]
    if np.any(reducible <= 0):
        raise RuntimeError("Q3 loss must exceed the frozen Q2 irreducible loss")
    kappa = json.loads((Q2 / "models/q3_named_interface.json").read_text(
        encoding="utf-8"))["parameters"]["quality_kappa"]
    ratio = (1 + kappa * (1 - q3.Q.to_numpy(float) ** q3.xi.to_numpy(float))) / (
        1 + kappa * (1 - q3.Q0.to_numpy(float) ** q3.xi.to_numpy(float)))
    ref_loss = pars["E"] + reducible / ratio
    q3["reference_loss_same_NDp_Q0"] = ref_loss
    q3["reference_loss_same_ND_scale_only"] = lscale(q3.N.to_numpy(float),
                                                       q3.D.to_numpy(float), pars)
    q3["score_conditional_reference"] = 100*expit(a-b*np.log(reducible)+gamma*t_eval)
    q3["score_reference_same_NDp_Q0"] = 100*expit(a-b*np.log(ref_loss-pars["E"])+gamma*t_eval)
    q3["score_reference_scale_only"] = 100*expit(
        a-b*np.log(q3.reference_loss_same_ND_scale_only-pars["E"])+gamma*t_eval)
    q3["high_score_range_support"] = q3.score_conditional_reference.between(
        high["score_min"], high["score_max"])
    q3["score_increment_quality_only"] = (q3.score_conditional_reference
                                          - q3.score_reference_same_NDp_Q0)
    q3["score_increment"] = q3.score_conditional_reference-q3.score_reference_scale_only
    q3["delta_logit_same_NDp_Q0"] = -b*np.log(reducible/(ref_loss-pars["E"]))
    q3["delta_logit_same_ND_scale_only"] = -b*np.log(
        reducible/(q3.reference_loss_same_ND_scale_only-pars["E"]))
    q3["increment_reference_kind"] = "same_N_D_reference_quality_and_recipe"
    q3["loss_source_support"] = "C6_High_Pythia_only" if high["empirical_macro_predictive_support"] else "weak_C6_High_LOO"
    q3["model_type_support"] = "pretrained_only"
    q3["quality_recipe_transfer_assumed"] = True
    q3["conditional_t_eval"] = t_eval
    q3["conditional_date"] = str(T0.date())
    q3["model_reference_bridge_assumed"] = True
    q3["C4_training_compute_equals_Q3_total_cost"] = False
    q3["high_status"] = np.where(numeric_support,
        "numeric_range_only_Pythia_source_tokenizer_validation_unverified",
        "outside_High7_numeric_range_and_source_unverified")
    q3.to_csv(OUT / "tables/Q3_loss_to_score.csv", index=False)
    anchors = q3[q3.grid.eq("main") & q3.cost.eq("exp") & q3.Lctx.eq(2048) & q3.log10C.isin([19,22,24])]
    if len(anchors)!=3 or anchors.high_numeric_range_support.any():
        raise RuntimeError("Q3 main anchors unexpectedly within High empirical support")
    anchors.to_csv(OUT / "tables/Q3_main_anchor_bridge.csv", index=False)
    return anchors


def _origin_training(raw: pd.DataFrame, master: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Rejoin the leaderboard version visible at the origin to verified N/D identities."""
    visible = asof(raw, origin)[["Model_trim", "submit", "S_mean6", *SIX,
                                 "type_class", "open_main", "source_row_0based"]]
    stable = master.drop(columns=["Model_trim", "submit", "S_mean6", *SIX,
                                  "type_class", "open_main", "source_row_0based"], errors="ignore")
    train = stable.merge(visible, left_on="Model_lb", right_on="Model_trim",
                         how="inner", validate="one_to_one")
    train["release"] = pd.to_datetime(train.release)
    return train[train.release.le(origin) & train.submit.le(origin)
                 & train.S_mean6.notna() & train.open_main.eq(True)
                 & train.type_class.eq("pretrained")].copy()


def _old_coefficients(train: pd.DataFrame) -> np.ndarray:
    """Frozen v1.0 comparator: logit residual soft-L1 and 2.3-L coordinate."""
    x = 2.3 - train.L_scale.to_numpy(float)
    X = np.column_stack([np.ones(len(train)), x, train.t.to_numpy(float)])
    z = score_logit(train.S_mean6)
    weight = group_weights(train.family.to_numpy())
    fit = least_squares(lambda p: np.sqrt(weight) * (X @ p - z), [-3, 2, .2],
                        bounds=([-20, 0, -5], [20, 50, 5]), loss="soft_l1",
                        f_scale=.3, max_nfev=10000)
    if not fit.success:
        raise RuntimeError("legacy comparator fit did not converge")
    return fit.x


def _record_candidate(origin, target, S0, C0, gC, b, gamma, pars, w,
                      rhoC=1., tau=2.):
    dates = [origin + pd.DateOffset(months=j) for j in range(0, 61)
             if origin + pd.DateOffset(months=j) <= target]
    dates.append(target)
    horizons = np.array([(date-origin).days / 365.25 for date in sorted(set(dates))])
    p = potential(horizons, S0, C0, gC, b, gamma, pars,
                  rhoC=rhoC, tau=tau, w=w)
    return float(max(S0, np.max(p["potential"])))


def _independent_mature_windows(rows: pd.DataFrame, origin: pd.Timestamp,
                                population: str) -> pd.DataFrame:
    available = rows[rows.population.eq(population) & rows.months.eq(3)
                     & rows.status.eq("pseudo_hindcast_submission_proxy")
                     & pd.to_datetime(rows.target).le(origin)].sort_values("origin", ascending=False)
    chosen, earliest_start = [], origin
    for row in available.itertuples():
        if pd.Timestamp(row.target) <= earliest_start:
            chosen.append(row.Index)
            earliest_start = pd.Timestamp(row.origin)
    return available.loc[chosen].sort_values("origin")


def _choose_w(rows: pd.DataFrame, origin: pd.Timestamp, population: str) -> dict:
    mature = _independent_mature_windows(rows, origin, population)
    if len(mature) < 3:
        return dict(population=population, origin=str(origin.date()), w=0.,
                    n_independent_mature_3m=len(mature),
                    calibration_status="frontier_calibration_insufficient",
                    selected_origins="|".join(mature.origin.astype(str)))
    candidates = (0., .25, .5, .75, 1.)
    mae = {w: float(np.mean(np.abs(mature[f"candidate_w{int(w*100):03d}"]
                                      - mature.actual_record))) for w in candidates}
    selected = min(candidates, key=lambda w: (mae[w], w))
    return dict(population=population, origin=str(origin.date()), w=float(selected),
                n_independent_mature_3m=len(mature),
                calibration_status="calibrated_nonoverlapping_3m",
                selected_origins="|".join(mature.origin.astype(str)),
                calibration_MAE=float(mae[selected]))


def _hindcast(raw: pd.DataFrame, pop: pd.DataFrame, pars: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    master = pd.read_csv(OUT / "tables/evolution_training45.csv")
    master["release"] = pd.to_datetime(master.release)
    rows = []
    for origin in ORIGINS:
        tr = _origin_training(raw, master, origin)
        coef = comp = old_coef = None
        fit_status = "insufficient_training_rows_or_groups"
        if len(tr) >= 15 and tr.family.nunique() >= 5:
            try:
                coef = fit_model(tr)["coefficients"]
                old_coef = _old_coefficients(tr)
                comp = fit_compute(pop, origin)
                fit_status = "evaluated"
            except Exception as exc:
                fit_status = f"fit_failed:{type(exc).__name__}:{exc}"
        for months in (1, 3, 6):
            target = origin + pd.DateOffset(months=months)
            for population in ("pretrained", "chat_finetuned"):
                row = dict(origin=str(origin.date()), target=str(target.date()),
                           months=months, population=population, n_train=len(tr),
                           n_groups=tr.family.nunique(), fit_status=fit_status)
                if target > T0:
                    rows.append(row | dict(status="target_not_observed_by_archive_cutoff"))
                    continue
                initial, actual = record_at(raw, origin, population), record_at(raw, target, population)
                if initial["status"] != "observed_submission_record" or actual["status"] != "observed_submission_record":
                    rows.append(row | dict(status="missing_record"))
                    continue
                S0, realized = initial["S0"], actual["S0"]
                row.update(S0=S0, actual_record=realized, forecast_persistence=S0,
                           persistence_error=S0-realized,
                           later_metadata_revision_uncontrolled=True)
                if population == "chat_finetuned":
                    rows.append(row | dict(status="posttrained_fit_insufficient",
                                           forecast_calibrated=S0,
                                           calibrated_error=S0-realized))
                    continue
                if coef is None:
                    rows.append(row | dict(status=fit_status))
                    continue
                row.update(status="pseudo_hindcast_submission_proxy", gC=comp["gC"],
                           a=float(coef[0]), b=float(coef[1]), gamma=float(coef[2]))
                for w in (0., .25, .5, .75, 1.):
                    row[f"candidate_w{int(w*100):03d}"] = _record_candidate(
                        origin, target, S0, comp["C0"], comp["gC"], coef[1], coef[2],
                        pars, w, rhoC=1.)
                structural = row["candidate_w100"]
                # The old complete method is evaluated with its original loss and time coordinates.
                dates = [origin + pd.DateOffset(months=j) for j in range(months+1)] + [target]
                hs = np.array([(d-origin).days/365.25 for d in sorted(set(dates))])
                base = quantity_optimum(comp["C0"], pars)["Loss"]
                future = quantity_optimum(comp["C0"]*np.exp(comp["gC"]*hs), pars)["Loss"]
                old_path = 100*expit(logit(S0/100) + old_coef[1]*(base-future) + old_coef[2]*hs)
                old_record = float(max(S0, np.max(old_path)))
                row.update(forecast_structural=structural, structural_error=structural-realized,
                           forecast_full=old_record, full_error=old_record-realized,
                           forecast_scale_only=np.nan, scale_only_error=np.nan)
                rows.append(row)
    frame = pd.DataFrame(rows)
    calibrated, calibrations = [], []
    for origin in list(ORIGINS) + [T0]:
        for population in ("pretrained", "chat_finetuned"):
            cal = _choose_w(frame, origin, population)
            calibrations.append(cal)
            if origin == T0:
                continue
            matching = frame.index[frame.origin.eq(str(origin.date())) & frame.population.eq(population)]
            for idx in matching:
                if frame.loc[idx, "status"] == "pseudo_hindcast_submission_proxy":
                    prediction = frame.loc[idx, f"candidate_w{int(cal['w']*100):03d}"]
                    frame.loc[idx, "forecast_calibrated"] = prediction
                    frame.loc[idx, "calibrated_error"] = prediction-frame.loc[idx, "actual_record"]
                frame.loc[idx, "w"] = cal["w"]
                frame.loc[idx, "calibration_status"] = cal["calibration_status"]
                frame.loc[idx, "n_independent_mature_3m"] = cal["n_independent_mature_3m"]
    return frame, pd.DataFrame(calibrations)


def run() -> dict:
    raw = _raw_with_open()
    history = _history(raw)
    history.to_csv(OUT / "tables/observed_record_history.csv", index=False)
    anchors = []
    for population in ("pretrained", "chat_finetuned"):
        for rule in ("open_main", "open_strict", "open_wide_unknown"):
            anchors.append(record_at(raw,T0,population,rule))
    anchors = pd.DataFrame(anchors)
    anchors.to_csv(OUT / "tables/observed_record_anchors.csv", index=False)
    main_anchor = anchors[anchors.open_rule.eq("open_main")].set_index("population")
    if main_anchor.S0.isna().any():
        raise RuntimeError("main open-weight population has no six-task record")
    pop = pd.read_csv(OUT / "tables/C4_compute_population.csv")
    pop["release"] = pd.to_datetime(pop.release)
    main_compute = fit_compute(pop)
    save_json(OUT / "models/C4_compute_trend.json", main_compute)
    compute_sense = _compute_sensitivities(pop)
    compute_sense.to_csv(OUT / "tables/C4_compute_sensitivity.csv", index=False)
    evo = json.loads((OUT / "models/evolution_main.json").read_text(encoding="utf-8"))
    post = json.loads((OUT / "models/evolution_posttrained.json").read_text(encoding="utf-8"))
    pars = frozen_parameters()
    b, gamma = evo["b"], evo["gamma"]
    hind, calibration = _hindcast(raw, pop, pars)
    hind.to_csv(OUT / "tables/frontier_pseudo_hindcast.csv", index=False)
    calibration.to_csv(OUT / "tables/frontier_record_calibration.csv", index=False)
    main_calibration = calibration[calibration.origin.eq(str(T0.date()))].set_index("population")
    save_json(OUT / "models/frontier_record_calibration.json",
              {name: row.to_dict() for name, row in main_calibration.iterrows()})
    month_dates = [T0 + pd.DateOffset(months=int(m)) for m in range(45)]
    dates = sorted(set(month_dates + [target for _, target in TARGETS]))
    horizon = np.array([(date-T0).days/365.25 for date in dates])
    forecast_rows = []
    for population in ("pretrained", "chat_finetuned"):
        S0 = float(main_anchor.loc[population,"S0"])
        w = float(main_calibration.loc[population, "w"])
        status = str(main_calibration.loc[population, "calibration_status"])
        if population == "chat_finetuned" and post["coefficients"] is None:
            w, status = 0., "posttrained_fit_insufficient"
            bg = None
        else:
            bg = (b, gamma) if population == "pretrained" else (
                post["coefficients"]["b"], post["coefficients"]["gamma"])
        for rhoC in (0.,.5,1.):
            for tau in (1., 2., np.inf):
                p = (potential(horizon, S0, main_compute["C0"], main_compute["gC"],
                               bg[0], bg[1], pars, rhoC=rhoC, tau=tau, w=w)
                     if bg is not None else None)
                values = p["potential"] if p is not None else np.full(len(horizon), S0)
                records = np.maximum.accumulate(np.maximum(S0, values))
                structural = (np.maximum.accumulate(np.maximum(S0, p["structural_potential"]))
                              if p is not None else np.full(len(horizon), np.nan))
                for i, (date, hh) in enumerate(zip(dates, horizon)):
                    forecast_rows.append(dict(population=population, h_years=float(hh),
                        target_date=str(date.date()), rhoC=rhoC, tau=tau, rhoT=1.,
                        compute_conversion=1., w=w, calibration_status=status,
                        n_independent_mature_3m=int(main_calibration.loc[population,
                                                        "n_independent_mature_3m"]),
                        origin_date=str(T0.date()), S0=S0, C0_reported=main_compute["C0"],
                        gC=main_compute["gC"], b=bg[0] if bg else np.nan,
                        gamma=bg[1] if bg else np.nan,
                        C_training_equivalent=float(p["Ch"][i]) if p else np.nan,
                        N_dense_equivalent=float(p["N"][i]) if p else np.nan,
                        D_dense_equivalent=float(p["D"][i]) if p else np.nan,
                        L_quantity=float(p["Lqty"][i]) if p else np.nan,
                        potential_new_model=float(values[i]), record_frontier=float(records[i]),
                        structural_potential=float(p["structural_potential"][i]) if p else np.nan,
                        structural_record_frontier=float(structural[i]),
                        scale_logit_gain=float(p["scale_logit_gain"][i]) if p else np.nan,
                        time_logit_gain=float(p["time_logit_gain"][i]) if p else np.nan,
                        structural_logit_gain=float(p["structural_logit_gain"][i]) if p else np.nan,
                        omega=float(p["omega"]) if p else compute_exponent(pars),
                        delta_x=float(p["delta_x"][i]) if p else np.nan,
                        N_above_B1_max_factor=max(1.,float(p["N"][i])/(11.965825e9)) if p else np.nan,
                        D_above_B1_max_factor=max(1.,float(p["D"][i])/(299.893e9)) if p else np.nan,
                        C4_training_compute_equals_Q3_total_cost=False,
                        posttrained_trend_transfer_assumed=False,
                        uncertainty_kind="calibrated_record_point_or_structural_scenario"))
    grid = pd.DataFrame(forecast_rows)
    grid.to_csv(OUT / "tables/frontier_scenario_curves.csv", index=False)
    targets=[]
    for label,target in TARGETS:
        h=(target-T0).days/365.25
        z=grid[grid.target_date.eq(str(target.date()))].copy()
        z["label"]=label;z["target_date"]=str(target.date())
        z["competition_origin"]=str(pd.Timestamp("2026-09-25").date()) if label.startswith("competition") else None
        z["unobserved_gap_extrapolation"]=label.startswith("competition")
        z["gap_days_before_competition_origin"]=(pd.Timestamp("2026-09-25")-T0).days if label.startswith("competition") else 0
        targets.append(z)
    targets=pd.concat(targets,ignore_index=True)
    targets.to_csv(OUT / "tables/frontier_target_dates.csv", index=False)
    q3anchors = _q3_bridge(evo["a"],b,gamma)
    evaluated=hind[hind.status.eq("pseudo_hindcast_submission_proxy")]
    result=dict(C4_population=len(pop), C4_organizations=pop.org_group.nunique(),
                C4_gC=main_compute["gC"], C4_C0=main_compute["C0"],
                pretrained_record=float(main_anchor.loc["pretrained","S0"]),
                posttrained_record=float(main_anchor.loc["chat_finetuned","S0"]),
                forecast_scenarios=len(grid), target_rows=len(targets),
                Q3_main_anchors_outside_High7=int((~q3anchors.high_numeric_range_support).sum()),
                hindcast_evaluated=len(evaluated), hindcast_total=len(hind),
                calibrated_w_pretrained=float(main_calibration.loc["pretrained", "w"]),
                posttrained_fit_status=post["status"],
                n_failed=int(compute_sense.status.str.startswith("failed:").sum()))
    save_json(OUT / "models/frontier_summary.json",result)
    return result
