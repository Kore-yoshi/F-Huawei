from __future__ import annotations
import json
import numpy as np
import pandas as pd
from . import runtime as rt
from scipy.optimize import least_squares
from .common import metrics, write_json
from .baseline_model import Baseline

LOW = np.array([0, 1e-06, 1e-06, 0.01, 0.01], float)
HIGH = np.array([10, 100, 100, 2, 2], float)
STARTS = [[1.5, 0.4, 0.2, 0.35, 0.3], [0.5, 0.3, 0.3, 0.2, 0.2], [1.8, 0.5, 0.5, 0.6, 0.5], [1, 0.8, 0.1, 0.5, 0.15]]

def baseline_design(x):
    n = x.N_params_B.to_numpy(float)
    d = x.D_tokens_B.to_numpy(float) / 100
    y = x.val_loss.to_numpy(float)
    assert np.all(n > 0) and np.all(d > 0) and np.isfinite(y).all()
    return (n, d, y)

def baseline_array(theta, n, d):
    e, a, b, alpha, beta = theta
    return e + a * n ** (-alpha) + b * d ** (-beta)

def baseline_jac(theta, n, d):
    _, a, b, alpha, beta = theta
    na = n ** (-alpha)
    db = d ** (-beta)
    return np.column_stack([np.ones_like(n), na, db, -a * na * np.log(n), -b * db * np.log(d)])

def fit_baseline(x, starts=STARTS):
    n, d, y = baseline_design(x)
    trials = []
    for start in starts:
        result = least_squares(lambda z: baseline_array(z, n, d) - y, np.asarray(start, float), jac=lambda z: baseline_jac(z, n, d), bounds=(LOW, HIGH), loss='soft_l1', f_scale=0.02, max_nfev=4000, xtol=1e-11, ftol=1e-11, gtol=1e-11)
        trials.append(dict(start=start, theta=result.x.tolist(), cost=float(result.cost), success=bool(result.success), message=str(result.message), nfev=int(result.nfev), jacobian_singular_values=np.linalg.svd(result.jac, compute_uv=False).tolist(), boundary_hit=bool(np.any(np.isclose(result.x, LOW, atol=1e-07)) or np.any(np.isclose(result.x, HIGH, atol=1e-07)))))
    good = [t for t in trials if t['success']]
    if not good:
        raise RuntimeError('B1 baseline all starts failed')
    best = min(good, key=lambda t: t['cost'])
    return (Baseline(*best['theta']), trials)

def run_baseline():
    b1 = pd.read_parquet(rt.OUT / 'intermediate' / 'B1_clean.parquet')
    base, trials = fit_baseline(b1)
    theta = base.__dict__
    write_json(rt.OUT / 'models' / 'baseline_parameters.json', {'parameters': theta, 'fit_source': 'B1_only', 'loss': 'soft_l1', 'f_scale': 0.02, 'bounds': {'lower': LOW.tolist(), 'upper': HIGH.tolist()}, 'start_trials': trials})
    pred = base.predict_reference(b1.N_params_B.to_numpy() * 1000000000.0, b1.D_tokens_B.to_numpy() * 1000000000.0)
    rows = [metrics(b1.val_loss, pred, 'B1_full_fit', b1.design_group)]
    pframe = []
    b1p = b1[['source_file', 'source_row', 'design_group', 'N_params_B', 'D_tokens_B', 'steps', 'val_loss']].copy()
    b1p['predicted_loss'] = pred
    b1p['evaluation'] = 'B1_full_fit'
    pframe.append(b1p)
    splits = []
    for held in sorted(b1.N_params_B.unique()):
        train = b1.loc[b1.N_params_B.ne(held)]
        test = b1.loc[b1.N_params_B.eq(held)]
        m, _ = fit_baseline(train)
        yp = m.predict_reference(test.N_params_B.to_numpy() * 1000000000.0, test.D_tokens_B.to_numpy() * 1000000000.0)
        label = f'B1_leave_N_{held}B'
        rows.append(metrics(test.val_loss, yp, label, test.design_group))
        q = test[['source_file', 'source_row', 'design_group', 'N_params_B', 'D_tokens_B', 'steps', 'val_loss']].copy()
        q['predicted_loss'] = yp
        q['evaluation'] = label
        pframe.append(q)
        splits.append(dict(fold=label, train_rows=train.source_row.tolist(), test_rows=test.source_row.tolist()))
    for label, mask in [('B1_time_steps_gt_100000', b1.steps.gt(100000)), ('B1_top_two_N', b1.N_params_B.isin(sorted(b1.N_params_B.unique())[-2:]))]:
        train = b1.loc[~mask]
        test = b1.loc[mask]
        m, _ = fit_baseline(train)
        yp = m.predict_reference(test.N_params_B.to_numpy() * 1000000000.0, test.D_tokens_B.to_numpy() * 1000000000.0)
        rows.append(metrics(test.val_loss, yp, label, test.design_group))
        q = test[['source_file', 'source_row', 'design_group', 'N_params_B', 'D_tokens_B', 'steps', 'val_loss']].copy()
        q['predicted_loss'] = yp
        q['evaluation'] = label
        pframe.append(q)
        splits.append(dict(fold=label, train_rows=train.source_row.tolist(), test_rows=test.source_row.tolist()))
    pd.DataFrame(rows).to_csv(rt.OUT / 'tables' / 'baseline_internal_validation.csv', index=False)
    pd.concat(pframe, ignore_index=True).to_parquet(rt.OUT / 'intermediate' / 'baseline_internal_predictions.parquet', index=False)
    write_json(rt.OUT / 'audit' / 'baseline_validation_splits.json', splits)
    return base
