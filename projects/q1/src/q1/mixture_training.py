"""只用 A4/A5 选择超参数并训练模型，同时拟合固定对照模型。

原数学计算从 archive/legacy/pipeline_original.py 拆出；明确修正项见 docs/代码审查与重构记录.md。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from .constants import MIX_NAMES
from .runtime import outdir
from .io_utils import dumpjson, safe_csv
from .mixture_core import build_features, equation_predict, fit_block_ridge, predict_fit, raw_equation_coefficients
from .mixture_validation import evaluate_mixture, regress_metrics

def main_cv(pairdata, seed, save_suffix=''):
    """在 A4/A5 内完成 80 组参数的五折验证，按 one-SE 规则选择后全量训练并冻结。"""
    P, Y, ix, targets, _ = pairdata['train_1m']
    folds = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(P))
    grid = []
    cache = {tau: build_features(P, tau) for tau in [0.0001, 0.0003, 0.001, 0.003, 0.01]}
    for tau, Xall in cache.items():
        for lam in [0.0001, 0.001, 0.01, 0.1]:
            for kap in [10.0, 100.0, 1000.0, float('inf')]:
                fs = []
                dfs = []
                for tr, va in folds:
                    Xtr, Xva = (Xall[tr], Xall[va])
                    ytr, yva = (Y[tr], Y[va])
                    fit = fit_block_ridge(Xtr, ytr, lam, kap)
                    pv = predict_fit(fit, Xva)
                    ys = fit['target_std']
                    valid = ys != 0
                    mse = np.mean(((pv - yva) / np.where(valid, ys, 1)) ** 2, axis=0)
                    fs.append(float(np.mean(mse)))
                    dfs.append(fit['df'])
                grid.append({
                    'tau': tau,
                    'lambda': lam,
                    'kappa': kap,
                    'fold_mse': fs,
                    'mean_mse': float(np.mean(fs)),
                    'se_mse': float(np.std(fs, ddof=1) / np.sqrt(5)),
                    'mean_df': float(np.mean(dfs)),
                })
    best = min(grid, key=lambda x: x['mean_mse'])
    cutoff = best['mean_mse'] + best['se_mse']
    elig = [x for x in grid if x['mean_mse'] <= cutoff + 1e-15]
    chosen = sorted(elig, key=lambda x: (x['mean_df'], 0 if not np.isfinite(x['kappa']) else 1, -x['lambda'], -x['tau']))[0]
    tau, lam, kap = (chosen['tau'], chosen['lambda'], chosen['kappa'])
    X = cache[tau]
    oof = np.full_like(Y, np.nan, dtype=float)
    oof_rows = []
    for fi, (tr, va) in enumerate(folds):
        fit = fit_block_ridge(X[tr], Y[tr], lam, kap)
        oof[va] = predict_fit(fit, X[va])
        for k, row in enumerate(va):
            rec = {'fold': fi, 'index': int(ix[row])}
            for j, t in enumerate(targets):
                rec['pred_' + t] = oof[row, j]
                rec['obs_' + t] = Y[row, j]
            oof_rows.append(rec)
    grid_rows = []
    for z in grid:
        for fi, score in enumerate(z['fold_mse']):
            grid_rows.append({k: v for k, v in z.items() if k != 'fold_mse'} | {'fold': fi, 'fold_mse': score, 'selected': z is chosen, 'one_se_eligible': z['mean_mse'] <= cutoff})
    safe_csv(pd.DataFrame(grid_rows), outdir() / 'tables' / f'main_cv_grid{save_suffix}.csv')
    pd.DataFrame(oof_rows).to_parquet(outdir() / 'intermediate' / f'main_cv_oof{save_suffix}.parquet', index=False)
    dumpjson({
        'best_minimum': {k: v for k, v in best.items() if k != 'fold_mse'},
        'one_se_cutoff': cutoff,
        'chosen': {k: v for k, v in chosen.items() if k != 'fold_mse'},
        'grid_size': len(grid),
        'seed': seed,
        'folds': 5,
        'n_training_recipes': len(P),
        'tuning_data': 'A4/A5 only',
        'holdout_and_estimated_rows_used_for_selection': 0,
        'selection_metric': 'mean 13-target fold MSE standardized by fold training target standard deviations',
    }, outdir() / 'models' / f'selected_hyperparameters{save_suffix}.json')
    fit = fit_block_ridge(cache[tau], Y, lam, kap)
    beta, aa, gamma = raw_equation_coefficients(fit)
    eqcheck = equation_predict(P, beta, aa, gamma, tau)
    if not np.allclose(eqcheck, fit['pred_train'], atol=1e-09, rtol=1e-09):
        raise AssertionError('No-intercept equation does not reproduce ridge train predictions.')
    frozen = {
        'tau': tau,
        'lambda': lam,
        'kappa': kap,
        'beta': beta,
        'a': aa,
        'gamma': gamma,
        'targets': targets,
        'feature_std': fit['feature_std'],
        'target_mean': fit['target_mean'],
        'target_std': fit['target_std'],
        'theta': fit['coef'],
        'df': fit['df'],
        'train_indices': ix,
        'pref': P.mean(axis=0),
        'seed': seed,
    }
    dumpjson({k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in frozen.items() if k not in ('train_indices',)}, outdir() / 'models' / f'frozen_main_model{save_suffix}.json')
    return (frozen, chosen, grid, oof)


def write_frozen_terms(frozen):
    """将既定方程的主效应、非线性项和成对交互项展开成可核查表。"""
    beta, aa, gamma = frozen['beta'], frozen['a'], frozen['gamma']
    pref, tau, targets = frozen['pref'], frozen['tau'], frozen['targets']
    main_rows, pair_rows, summary_rows = [], [], []
    for j, target in enumerate(targets):
        linear_sum = float(pref @ beta[:, j])
        nonlinear_sum = float(np.log1p(pref / tau) @ aa[:, j])
        interaction_sum = float(0.5 * np.einsum('i,ij,j->', pref, gamma[:, :, j], pref))
        predicted = float(equation_predict(pref[None, :], beta, aa, gamma, tau)[0, j])
        if not np.isclose(linear_sum + nonlinear_sum + interaction_sum,
                          predicted, rtol=0, atol=1e-10):
            raise AssertionError('Frozen response component decomposition does not sum to prediction')
        summary_rows.append({
            'target': target, 'linear_at_A4_mean_recipe': linear_sum,
            'nonlinear_at_A4_mean_recipe': nonlinear_sum,
            'interaction_at_A4_mean_recipe': interaction_sum,
            'total_at_A4_mean_recipe': predicted,
            'interpretation': 'equation decomposition at A4/A5 mean recipe; not causal',
        })
        for i, domain in enumerate(MIX_NAMES):
            main_rows.append({
                'target': target, 'domain': domain, 'A4_mean_share': float(pref[i]),
                'beta_linear': float(beta[i, j]), 'a_log1p': float(aa[i, j]),
                'linear_contribution_at_A4_mean_recipe': float(pref[i] * beta[i, j]),
                'nonlinear_contribution_at_A4_mean_recipe': float(
                    np.log1p(pref[i] / tau) * aa[i, j]),
                'linear_slope_at_A4_mean_recipe': float(beta[i, j]),
                'nonlinear_slope_at_A4_mean_recipe': float(aa[i, j] / (tau + pref[i])),
                'interpretation': 'individual equation term; compare feasible simplex replacements',
            })
            for k in range(i + 1, len(MIX_NAMES)):
                pair_rows.append({
                    'target': target, 'domain_i': domain, 'domain_j': MIX_NAMES[k],
                    'gamma_interaction': float(gamma[i, k, j]),
                    'A4_mean_share_i': float(pref[i]),
                    'A4_mean_share_j': float(pref[k]),
                    'interaction_contribution_at_A4_mean_recipe': float(
                        gamma[i, k, j] * pref[i] * pref[k]),
                    'interpretation': 'pair term at A4/A5 mean recipe; not causal',
                })
    safe_csv(pd.DataFrame(main_rows), outdir() / 'tables/mixture_main_nonlinear_terms.csv')
    safe_csv(pd.DataFrame(pair_rows), outdir() / 'tables/mixture_pair_terms.csv')
    safe_csv(pd.DataFrame(summary_rows), outdir() / 'tables/mixture_component_summary.csv')

def fit_controls(pairdata, main_chosen, seed):
    """训练线性、二阶和去交互项对照，选参只使用 A4/A5。"""
    P, Y, ix, targets, _ = pairdata['train_1m']
    rng = KFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(rng.split(P))
    outputs = []
    for name, mode in [('linear', 'linear'), ('quadratic', 'quadratic'), ('main_no_interaction', 'no_interaction')]:
        cand = []
        if mode == 'linear':
            ls = [1e-05, 0.0001, 0.001, 0.01, 0.1, 1.0]
        elif mode == 'quadratic':
            ls = [1e-05, 0.0001, 0.001, 0.01, 0.1, 1.0]
        else:
            ls = [0.0001, 0.001, 0.01, 0.1]
        taus = [main_chosen['tau']] if mode != 'no_interaction' else [0.0001, 0.0003, 0.001, 0.003, 0.01]
        for tau in taus:
            for lam in ls:
                fs = []
                dfs = []
                for tr, va in folds:
                    if mode == 'linear':
                        Xtr = P[tr]
                        Xva = P[va]
                        kap = float('inf')
                        Xtrfull = np.column_stack([Xtr, np.zeros((len(tr), 0))])
                        Xvfull = np.column_stack([Xva, np.zeros((len(va), 0))])
                    elif mode == 'quadratic':
                        ii, jj = np.triu_indices(P.shape[1], 1)
                        Xtrfull = np.column_stack([P[tr], P[tr][:, ii] * P[tr][:, jj]])
                        Xvfull = np.column_stack([P[va], P[va][:, ii] * P[va][:, jj]])
                        kap = 1.0
                    else:
                        Xtrfull = build_features(P[tr], tau, False)
                        Xvfull = build_features(P[va], tau, False)
                        kap = float('inf')
                    std = Xtrfull.std(0)
                    std[std == 0] = 1.0
                    mu = Y[tr].mean(0)
                    ys = Y[tr].std(0)
                    ys[ys == 0] = 1.0
                    mdl = Ridge(alpha=len(tr) * lam, fit_intercept=False, solver='svd')
                    mdl.fit(Xtrfull / std, (Y[tr] - mu) / ys)
                    pp = mu + ys * mdl.predict(Xvfull / std)
                    fs.append(float(np.mean(((pp - Y[va]) / ys) ** 2)))
                    ev = np.linalg.eigvalsh((Xtrfull / std).T @ (Xtrfull / std))
                    dfs.append(float(np.sum(np.clip(ev, 0, None) / (np.clip(ev, 0, None) + len(tr) * lam))))
                cand.append({
                    'tau': tau,
                    'lambda': lam,
                    'folds': fs,
                    'mean': np.mean(fs),
                    'se': np.std(fs, ddof=1) / np.sqrt(5),
                    'df': np.mean(dfs),
                })
        best = min(cand, key=lambda x: x['mean'])
        elig = [x for x in cand if x['mean'] <= best['mean'] + best['se']]
        sel = sorted(elig, key=lambda z: (z['df'], -z['lambda'], -z['tau']))[0]
        if mode == 'linear':
            X = P
        elif mode == 'quadratic':
            ii, jj = np.triu_indices(P.shape[1], 1)
            X = np.column_stack([P, P[:, ii] * P[:, jj]])
        else:
            X = build_features(P, sel['tau'], False)
        std = X.std(0)
        std[std == 0] = 1.0
        mu = Y.mean(0)
        ys = Y.std(0)
        ys[ys == 0] = 1.0
        mdl = Ridge(alpha=len(P) * sel['lambda'], fit_intercept=False, solver='svd')
        mdl.fit(X / std, (Y - mu) / ys)
        for key, (Pt, Yt, _, _, _) in pairdata.items():
            if key == 'train_1m':
                continue
            pred = mu + ys * mdl.predict((Pt if mode == 'linear' else np.column_stack([Pt, Pt[:, ii] * Pt[:, jj]]) if mode == 'quadratic' else build_features(Pt, sel['tau'], False)) / std)
            metrics = regress_metrics(Yt, pred, targets)
            metrics += regress_metrics(Yt.mean(axis=1), pred.mean(axis=1),
                                       ['equal_weight_13_target_mean'])
            outputs.extend([{**r, 'control': name, 'dataset': key,
                             'nature': 'estimated' if key.startswith('est') else 'observed'}
                            for r in metrics])
        dumpjson({
            'control': name,
            'feature_mode': mode,
            'selected': {k: v for k, v in sel.items() if k != 'folds'},
            'candidate_count': len(cand),
            'selection_data': 'A4/A5 only',
            'targets': targets,
            'feature_std': std.tolist(),
            'target_mean': mu.tolist(),
            'target_std': ys.tolist(),
            'theta': mdl.coef_.T.tolist(),
            'n_training_recipes': len(P),
            'seed': seed,
        }, outdir() / 'models' / f'control_{name}.json')
    safe_csv(pd.DataFrame(outputs), outdir() / 'tables' / 'fixed_control_metrics.csv')

def model_stage(pairdata, seed):
    """训练主模型、保存保留集预测，并完成三类固定对照模型。"""
    frozen, chosen, grid, oof = main_cv(pairdata, seed)
    write_frozen_terms(frozen)
    predictions = evaluate_mixture(pairdata, frozen)
    fit_controls(pairdata, chosen, seed)
    return (frozen, predictions)
