from __future__ import annotations
import json
import numpy as np
import pandas as pd
from . import runtime as rt
from scipy.optimize import least_squares
from sklearn.model_selection import KFold
from .common import metrics, write_json

def quality_xy(x, base):
    n = x.N_params_B.to_numpy(float) * 1000000000.0
    d = x.D_tokens_B.to_numpy(float) * 1000000000.0
    u, v = base.terms(n, d)
    q = x.Q_score.to_numpy(float)
    group = x[['N_params_B', 'D_tokens_B']].astype(str).agg('|'.join, axis=1)
    return (np.asarray(u), np.asarray(v), q, x.val_loss.to_numpy(float), group)

def fit_quality(x, base, mode='shared', squared=False):
    u, v, q, y, group = quality_xy(x, base)
    frame = pd.DataFrame({'group': group, 'xN': u * (1 - q), 'xD': v * (1 - q), 'y': y})
    for key in ['xN', 'xD', 'y']:
        frame[key + '_centered'] = frame[key] - frame.groupby('group')[key].transform('mean')
    xx = frame[['xN_centered', 'xD_centered']].to_numpy()
    yy = frame.y_centered.to_numpy()
    if mode == 'none':
        return (np.array([0.0]), dict(mode=mode, success=True, cost=float(np.sum(yy ** 2))))
    if mode == 'data_only':
        xx = xx[:, 1:2]
    if mode == 'shared':
        xx = xx.sum(axis=1, keepdims=True)
    res = least_squares(lambda z: xx @ z - yy, np.full(xx.shape[1], 0.2), bounds=(0, 10), loss='linear' if squared else 'huber', f_scale=0.05, max_nfev=1000)
    return (res.x, dict(mode=mode, success=bool(res.success), cost=float(res.cost), theta=res.x.tolist(), boundary_hit=bool(np.any(res.x < 1e-08) | np.any(res.x > 10 - 1e-08))))

def quality_predict(x, base, theta, mode):
    u, v, q, _, _ = quality_xy(x, base)
    if mode == 'none':
        return base.E + u + v
    if mode == 'data_only':
        return base.E + u + v * (1 + theta[0] * (1 - q))
    if mode == 'shared':
        return base.E + (u + v) * (1 + theta[0] * (1 - q))
    if mode == 'dual':
        return base.E + u * (1 + theta[0] * (1 - q)) + v * (1 + theta[1] * (1 - q))
    raise ValueError(mode)

def centered_mse(x, pred):
    group = x[['N_params_B', 'D_tokens_B']].astype(str).agg('|'.join, axis=1)
    z = pd.DataFrame({'group': group, 'y': x.val_loss.to_numpy(float), 'pred': pred})
    return float(np.mean((z.y - z.groupby('group').y.transform('mean') - (z.pred - z.groupby('group').pred.transform('mean'))) ** 2))

def run_quality(base):
    b6 = pd.read_parquet(rt.OUT / 'intermediate' / 'B6_fit.parquet')
    modes = ['none', 'data_only', 'shared', 'dual']
    fits = {mode: fit_quality(b6, base, mode) for mode in modes}
    kappa = float(fits['shared'][0][0])
    write_json(rt.OUT / 'models' / 'quality_parameters.json', {'quality_kappa': kappa, 'fit_source': 'B6_only', 'estimation': 'ND_centered_Huber_delta_0.05', 'bounds': [0, 10], 'initial': 0.2, 'controls': {m: fits[m][1] for m in modes}})
    groups = b6[['N_params_B', 'D_tokens_B']].astype(str).agg('|'.join, axis=1)
    unique = np.array(sorted(groups.unique()))
    kf = KFold(n_splits=5, shuffle=True, random_state=rt.SEED)
    rows = []
    cv = []
    split_rows = []
    for fold, (tri, tei) in enumerate(kf.split(unique), 1):
        test_groups = set(unique[tei])
        mask = groups.isin(test_groups)
        train = b6.loc[~mask]
        test = b6.loc[mask]
        split_rows.append(dict(fold=fold, train_groups=sorted(set(groups[~mask])), test_groups=sorted(test_groups)))
        for mode in modes:
            theta, _ = fit_quality(train, base, mode)
            pred = quality_predict(test, base, theta, mode)
            row = metrics(test.val_loss, pred, f'B6_groupCV_{mode}_fold{fold}', test.design_group)
            row.update(mode=mode, fold=fold, centered_mse=centered_mse(test, pred))
            rows.append(row)
            z = test[['source_file', 'source_row', 'design_group', 'N_params_B', 'D_tokens_B', 'Q_score', 'val_loss']].copy()
            z['predicted_loss'] = pred
            z['mode'] = mode
            z['fold'] = fold
            cv.append(z)
    cv = pd.concat(cv, ignore_index=True)
    cv.to_parquet(rt.OUT / 'intermediate' / 'quality_group_cv_predictions.parquet', index=False)
    write_json(rt.OUT / 'audit' / 'quality_group_cv_splits.json', split_rows)
    out = []
    for mode in modes:
        z = cv[cv['mode'].eq(mode)]
        d = metrics(z.val_loss, z.predicted_loss, f'B6_groupCV_{mode}', z.design_group)
        d.update(mode=mode, centered_mse=centered_mse(z, z.predicted_loss.to_numpy()))
        out.append(d)
    pd.DataFrame(rows + out).to_csv(rt.OUT / 'tables' / 'quality_model_comparison.csv', index=False)
    fold_table = pd.DataFrame(rows).groupby('mode').rmse.agg(['mean', 'std'])
    fold_table['se'] = fold_table['std'] / np.sqrt(5)
    best = fold_table['mean'].idxmin()
    threshold = float(fold_table.loc[best, 'mean'] + fold_table.loc[best, 'se'])
    fold_table['within_best_one_se'] = fold_table['mean'].le(threshold)
    fold_table['selected_main'] = fold_table.index == 'shared'
    fold_table.reset_index().to_csv(rt.OUT / 'tables' / 'quality_one_se_selection.csv', index=False)
    other = []
    leave_splits = []
    for col in ['N_params_B', 'D_tokens_B']:
        for held in sorted(b6[col].unique()):
            train = b6.loc[b6[col].ne(held)]
            test = b6.loc[b6[col].eq(held)]
            leave_splits.append(dict(fold=f'B6_leave_{col}_{held}', train_rows=train.source_row.tolist(), test_rows=test.source_row.tolist()))
            theta, _ = fit_quality(train, base, 'shared')
            pred = quality_predict(test, base, theta, 'shared')
            d = metrics(test.val_loss, pred, f'B6_leave_{col}_{held}', test.design_group)
            d['centered_mse'] = centered_mse(test, pred)
            other.append(d)
    pd.DataFrame(other).to_csv(rt.OUT / 'tables' / 'quality_leave_N_D.csv', index=False)
    write_json(rt.OUT / 'audit' / 'quality_leave_N_D_splits.json', leave_splits)
    return kappa
