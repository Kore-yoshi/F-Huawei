from __future__ import annotations
import json
import numpy as np
import pandas as pd
from . import runtime as rt
from scipy.optimize import least_squares
from .baseline_fit import LOW,HIGH,STARTS,baseline_design,baseline_array,baseline_jac,fit_baseline
from .quality_fit import fit_quality
from .baseline_model import Baseline
from .joint_model import JointModel, MAIN_SCENARIO

def _weighted_baseline(x, weights):
    n, d, y = baseline_design(x)
    sw = np.sqrt(np.asarray(weights, float))
    trials = []
    for start in STARTS:
        fit = least_squares(lambda z: (baseline_array(z, n, d) - y) * sw, np.asarray(start, float), jac=lambda z: baseline_jac(z, n, d) * sw[:, None], bounds=(LOW, HIGH), loss='soft_l1', f_scale=0.02, max_nfev=4000)
        if fit.success:
            trials.append(fit)
    if not trials:
        raise RuntimeError('weighted baseline failed')
    return Baseline(*min(trials, key=lambda r: r.cost).x)

def run_sensitivity(model: JointModel):
    b1 = pd.read_parquet(rt.OUT / 'intermediate' / 'B1_clean.parquet')
    b6 = pd.read_parquet(rt.OUT / 'intermediate' / 'B6_fit.parquet')
    rows = []
    early = b1[b1.steps.ge(1000)]
    m, _ = fit_baseline(early)
    rows.append(dict(sensitivity='B1_steps_ge_1000', E=m.E, A=m.A, B=m.B, alpha=m.alpha, beta=m.beta, quality_kappa=np.nan, delta_vs_main_E=m.E - model.base.E))
    bins = pd.qcut(np.log(b1.D_tokens_B), q=10, duplicates='drop')
    weights = 1 / bins.map(bins.value_counts()).to_numpy(float)
    weights *= len(weights) / weights.sum()
    m = _weighted_baseline(b1, weights)
    rows.append(dict(sensitivity='B1_equal_logD_bins', E=m.E, A=m.A, B=m.B, alpha=m.alpha, beta=m.beta, quality_kappa=np.nan, delta_vs_main_E=m.E - model.base.E))
    k, _ = fit_quality(b6, model.base, 'shared', squared=True)
    rows.append(dict(sensitivity='B6_ND_centered_squared_loss', E=np.nan, A=np.nan, B=np.nan, alpha=np.nan, beta=np.nan, quality_kappa=k[0], delta_vs_main_E=np.nan))
    pd.DataFrame(rows).to_csv(rt.OUT / 'tables' / 'processing_sensitivity.csv', index=False)
    ref = pd.read_csv(rt.Q1 / 'tables/quality_reference_refit_resample20.csv')
    b = model.bridge
    s = MAIN_SCENARIO
    rrows = []
    for row in ref.itertuples():
        means = {domain: float(getattr(row, 'Q_mean_' + domain)) for domain in b.quality_domains.domain}
        qv = b.quality_vector('neutral', reference_means=means)
        q0 = float(b.pref @ qv)
        qa = q0 + 0.1
        u, v = model.base.terms(1000000000.0, 100000000000.0)
        y = model.base.E + float(model.H(qa) / model.H(q0)) * (float(u) + float(v))
        rrows.append(dict(replicate=row.replicate, Q0_pref=q0, Q_A_scenario=qa, joint_loss=y, source='Q1_full_reference_refit20', interpretation='sensitivity_not_95CI'))
    pd.DataFrame(rrows).to_csv(rt.OUT / 'tables' / 'Q1_reference_refit_sensitivity.csv', index=False)
    grid = pd.read_csv(rt.OUT / 'tables' / 'bridge_scenario_grid.csv')
    envelope = grid.groupby(['recipe', 'axis']).predicted_loss.agg(['min', 'max', 'count']).reset_index()
    envelope['interval_type'] = 'unidentified_scenario_envelope_not_CI'
    envelope.to_csv(rt.OUT / 'tables' / 'scenario_envelope.csv', index=False)
