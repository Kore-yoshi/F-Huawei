"""Historical record backtest and strictly record-based error availability."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from scipy.special import expit,logit

from .bridge import score_logit
from .common import OUT,SEED,SIX,T0,frozen_parameters,save_json
from .evolution import fit_model
from .frontier import ORIGINS,_raw_with_open,asof,fit_compute,potential


def origin_train(raw,master,origin):
    """Join only the C1 row visible at origin to frozen reviewed N/D identities."""
    c=asof(raw,origin)[["Model_trim","submit","S_mean6",*SIX,"type_class","open_main","source_row_0based"]]
    m=master.drop(columns=["submit","S_mean6",*SIX,"type_class","open_main","source_row_0based"],errors="ignore")
    x=m.merge(c,left_on="Model_lb",right_on="Model_trim",how="inner",validate="one_to_one")
    x["release"]=pd.to_datetime(x.release)
    x=x[x.release.le(origin)&x.submit.le(origin)&x.S_mean6.notna()&x.open_main.eq(True)&x.type_class.eq("pretrained")].copy()
    x["z"]=score_logit(x.S_mean6)
    return x


def lofo_logit(frame,origin):
    records=[]
    for family,test in frame.groupby("family"):
        tr=frame[~frame.family.eq(family)]
        if len(tr)<10 or tr.family.nunique()<4:continue
        fit=fit_model(tr)
        a,b,gamma=fit["coefficients"]
        pred=a+b*test.x.to_numpy(float)+gamma*test.t.to_numpy(float)
        for row,zpred in zip(test.itertuples(),pred):
            records.append(dict(origin=str(origin.date()),Model=row.Model_lb,family=row.family,
                 heldout_fold=family,observed_z=float(row.z),predicted_z=float(zpred),
                 residual_z_observed_minus_predicted=float(row.z-zpred),
                 max_train_release=str(tr.release.max().date()),max_train_submit=str(tr.submit.max().date()),
                 label_release=str(row.release.date()),label_submit=str(row.submit.date()),
                 n_train=len(tr),n_train_groups=tr.family.nunique(),
                 source_row_0based=int(getattr(row,"source_row_0based",None) if hasattr(row,"source_row_0based") else row.C1_source_row_0based)))
    return pd.DataFrame(records)


def weighted_quantile(x,w,q):
    order=np.argsort(x);x=np.asarray(x)[order];w=np.asarray(w)[order]
    return float(np.interp(q,np.cumsum(w)/np.sum(w),x))


def _interval(latent_score,S0,rlo,rhi):
    z=float(logit(np.clip(latent_score/100,1e-12,1-1e-12)))
    prelo=float(100*expit(z+rlo));prehi=float(100*expit(z+rhi))
    postlo=float(np.clip(max(S0,prelo),0,100));posthi=float(np.clip(max(S0,prehi),0,100))
    return dict(latent_point=latent_score,band_low_before_record_projection=prelo,
                band_high_before_record_projection=prehi,band_low=postlo,band_high=posthi)


def run():
    hind = pd.read_csv(OUT / "tables/frontier_pseudo_hindcast.csv")
    hind.to_csv(OUT / "tables/frontier_pseudo_hindcast_v1_1.csv", index=False)
    hind.to_csv(OUT / "tables/frontier_pseudo_hindcast_v1_2.csv", index=False)
    evaluated = hind[hind.status.eq("pseudo_hindcast_submission_proxy")].copy()
    methods = {"persistence": ("forecast_persistence", "persistence_error"),
               "old_complete": ("forecast_full", "full_error"),
               "new_structural": ("forecast_structural", "structural_error"),
               "new_calibrated": ("forecast_calibrated", "calibrated_error")}
    comparisons = []
    for (population, months), group in evaluated.groupby(["population", "months"]):
        for method, (point_col, error_col) in methods.items():
            error = pd.to_numeric(group[error_col], errors="coerce").dropna()
            comparisons.append(dict(population=population, months=months, method=method,
                                    n=len(error), MAE=float(error.abs().mean()) if len(error) else np.nan,
                                    RMSE=float(np.sqrt(np.mean(error**2))) if len(error) else np.nan,
                                    bias=float(error.mean()) if len(error) else np.nan,
                                    windows_overlap=True))
    pd.DataFrame(comparisons).to_csv(OUT / "tables/historical_record_backtest_summary.csv", index=False)

    # True record residuals are kept separate from individual-model LOFO errors.
    calibration_rows = []
    for population in ("pretrained", "chat_finetuned"):
        for months in (1, 3, 6, 12, 24):
            available = evaluated[evaluated.population.eq(population) & evaluated.months.eq(months)]
            available = available.sort_values("origin", ascending=False)
            selected, earliest_start = [], T0
            for row in available.itertuples():
                if pd.Timestamp(row.target) <= earliest_start:
                    selected.append(row)
                    earliest_start = pd.Timestamp(row.origin)
            errors = np.array([float(row.actual_record-row.forecast_calibrated)
                               for row in selected])
            enough = len(errors) >= 3
            calibration_rows.append(dict(population=population, months=months,
                                         n_mature_record_windows=len(errors),
                                         residual_p025=float(np.quantile(errors, .025)) if enough else np.nan,
                                         residual_p975=float(np.quantile(errors, .975)) if enough else np.nan,
                                         status="calibrated_record_error" if enough
                                                else "insufficient_mature_record_windows",
                                         uncertainty_kind="record_prediction_error_only",
                                         selected_origins="|".join(row.origin for row in selected)))
    record_cal = pd.DataFrame(calibration_rows)
    record_cal.to_csv(OUT / "tables/hindcast_record_error_calibration.csv", index=False)
    target = pd.read_csv(OUT / "tables/frontier_target_dates.csv")
    target = target[target.rhoC.eq(.5) & target.tau.eq(2.)
                    & target.compute_conversion.eq(1.)].copy()
    bands = []
    for row in target.itertuples():
        months = 24 if row.label.endswith("24m") else 12
        cal = record_cal[record_cal.population.eq(row.population) & record_cal.months.eq(months)].iloc[0]
        enough = cal.status == "calibrated_record_error"
        low = max(row.S0, row.record_frontier + cal.residual_p025) if enough else np.nan
        high = max(row.S0, row.record_frontier + cal.residual_p975) if enough else np.nan
        bands.append(dict(population=row.population, label=row.label,
                          target_date=row.target_date, S0=row.S0,
                          point_record=row.record_frontier,
                          band_low=low, band_high=high,
                          n_mature_record_windows=int(cal.n_mature_record_windows),
                          status=cal.status,
                          uncertainty_kind="record_prediction_error_interval" if enough
                                           else "record_prediction_interval_unavailable"))
    pd.DataFrame(bands).to_csv(OUT / "tables/forecast_record_error_bands.csv", index=False)
    # Retain the old path as an explicitly non-record diagnostic for consumers.
    pd.DataFrame([dict(population=row["population"], label=row["label"],
                       target_date=row["target_date"], band_low=np.nan, band_high=np.nan,
                       uncertainty_kind="single_model_LOFO_not_record_interval")
                  for row in bands]).to_csv(OUT / "tables/forecast_conditional_error_bands.csv", index=False)
    provenance = dict(version="Q4-v1.2", evaluated_windows=len(evaluated),
                      all_windows=len(hind),
                      mature_3m_windows=int(record_cal[record_cal.months.eq(3)].n_mature_record_windows.sum()),
                      origin_training="visible_release_and_submission_C1_rows",
                      compute_fit="C4_release_at_or_before_origin",
                      w_calibration="earlier_mature_nonoverlapping_3m_record_windows",
                      future_record_interval_available=bool(any(x["status"] == "calibrated_record_error"
                                                                for x in bands)),
                      individual_model_LOFO_not_record_error=True)
    save_json(OUT / "audit/validation_provenance.json", provenance)
    return provenance
