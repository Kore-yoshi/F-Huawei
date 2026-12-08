"""在保留集计算误差、排序和选优指标，并做模型重抽样及配比舍入敏感性检查。

原数学计算从 archive/legacy/pipeline_original.py 拆出；明确修正项见 docs/代码审查与重构记录.md。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.stats import kendalltau
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from .runtime import outdir
from .io_utils import safe_csv
from .mixture_core import build_features, equation_predict, fit_block_ridge, raw_equation_coefficients

def regress_metrics(y, pred, targets):
    """逐个目标计算 MAE、RMSE、R²、Spearman 和 Kendall。"""
    y = np.asarray(y, float)
    pred = np.asarray(pred, float)
    rows = []
    for j, t in enumerate(targets):
        if y.ndim == 1:
            yy, pp = (y, pred)
            target = t
        else:
            yy, pp = (y[:, j], pred[:, j])
            target = t
        rows.append({
            'target': target,
            'n': len(yy),
            'MAE': mean_absolute_error(yy, pp),
            'RMSE': mean_squared_error(yy, pp) ** 0.5,
            'R2': r2_score(yy, pp),
            'Spearman': spearmanr(yy, pp).statistic,
            'Kendall': kendalltau(yy, pp).statistic,
        })
    return rows

def rank_metrics(y, pred, targets, topks=(5, 10)):
    """比较预测与观测的低 Loss 配方集合，并计算选优损失差；不是因果效果。"""
    rows = []
    n = len(y)
    for j, t in enumerate(targets):
        obs = y[:, j]
        ph = pred[:, j]
        orderp = np.argsort(ph)
        ordery = np.argsort(obs)
        best = np.min(obs)
        ran = np.ptp(obs)
        row = {'target': t, 'n': n, 'observed_loss_range': ran}
        for k in topks:
            k = min(k, n)
            row[f'top{k}_overlap'] = len(set(orderp[:k]) & set(ordery[:k])) / k
            row[f'top{k}_overlap_count'] = len(set(orderp[:k]) & set(ordery[:k]))
        row['regret_top1'] = float(obs[orderp[0]] - best)
        row['regret_top1_relative'] = row['regret_top1'] / ran if ran > 0 else np.nan
        k = min(10, n)
        row['regret_top10_mean'] = float(obs[orderp[:k]].mean() - best)
        row['regret_top10_relative'] = row['regret_top10_mean'] / ran if ran > 0 else np.nan
        rows.append(row)
    return rows

def evaluate_mixture(pairdata, frozen):
    """分别评价三个观测检验尺度和两个估算压力测试尺度，不在这些数据上调参。"""
    beta, aa, gamma = (frozen['beta'], frozen['a'], frozen['gamma'])
    tau = frozen['tau']
    targets = frozen['targets']
    results = []
    predsets = {}
    for key, (P, Y, ix, tg, sums) in pairdata.items():
        if key == 'train_1m':
            continue
        if list(tg) != list(targets) or P.shape[1] != 17 or Y.shape[1] != len(targets):
            raise ValueError(f'{key}: frozen model target order or dimensions differ')
        pred = equation_predict(P, beta, aa, gamma, tau)
        predsets[key] = pred
        scale = key
        mets = regress_metrics(Y, pred, targets)
        ranks = rank_metrics(Y, pred, targets)
        for d in mets:
            d.update({'dataset': scale, 'nature': 'estimated' if key.startswith('est') else 'observed'})
            results.append(d)
        macro_y = Y.mean(1)
        macro_p = pred.mean(1)
        m = {
            'target': 'equal_weight_13_target_mean',
            'n': len(Y),
            'MAE': mean_absolute_error(macro_y, macro_p),
            'RMSE': mean_squared_error(macro_y, macro_p) ** 0.5,
            'R2': r2_score(macro_y, macro_p),
            'Spearman': spearmanr(macro_y, macro_p).statistic,
            'Kendall': kendalltau(macro_y, macro_p).statistic,
            'dataset': scale,
            'nature': 'estimated' if key.startswith('est') else 'observed',
        }
        results.append(m)
        for z in ranks:
            z.update({'dataset': scale, 'nature': 'estimated' if key.startswith('est') else 'observed'})
        mrank = rank_metrics(macro_y[:, None], macro_p[:, None], ['equal_weight_13_target_mean'])[0]
        mrank.update({'dataset': scale, 'nature': 'estimated' if key.startswith('est') else 'observed'})
        ranks.append(mrank)
        safe_csv(pd.DataFrame(ranks), outdir() / 'tables' / f'rank_regret_{key}.csv')
        rec = {'index': ix, 'dataset': scale, 'estimated': key.startswith('est')}
        for j, t in enumerate(targets):
            rec['pred_' + t] = pred[:, j]
            rec['obs_' + t] = Y[:, j]
        pd.DataFrame(rec).to_parquet(outdir() / 'intermediate' / f'predictions_{key}.parquet', index=False)
    safe_csv(pd.DataFrame(results), outdir() / 'tables' / 'frozen_model_metrics.csv')
    tr = pairdata['train_1m']
    trainP, trainY, train_index = tr[0], tr[1], pd.Index(tr[2])
    if train_index.has_duplicates:
        raise ValueError('A4/A5 recipe indices must be unique for same-recipe comparison')
    rows = []
    for key in ['est_10b', 'est_70b']:
        P_est, Y, ix_est = pairdata[key][:3]
        positions = train_index.get_indexer(ix_est)
        if np.any(positions < 0) or not np.allclose(
                P_est, trainP[positions], rtol=0, atol=1e-12):
            raise ValueError(f'{key}: estimated recipes do not match A4/A5 by index and 17 shares')
        same_recipe_A5 = trainY[positions]
        for label, a, b in [('estimated_vs_frozen_1m', Y, predsets[key]),
                            ('estimated_vs_same_recipe_A5', Y, same_recipe_A5),
                            ('frozen_1m_vs_same_recipe_A5', predsets[key], same_recipe_A5)]:
            macro_a = a.mean(1)
            macro_b = b.mean(1)
            rows.append({
                'scale': key,
                'comparison': label,
                'macro_spearman': spearmanr(macro_a, macro_b).statistic,
                'macro_kendall': kendalltau(macro_a, macro_b).statistic,
                'domain_spearman_mean': np.nanmean([spearmanr(a[:, j], b[:, j]).statistic for j in range(a.shape[1])]),
                'nature': 'estimate stress test; not observed large-scale training',
            })
    for key in ['test_1m', 'test_60m', 'test_1B']:
        Y = pairdata[key][1]
        pred = predsets[key]
        rows.append({
            'scale': key,
            'comparison': 'frozen_prediction_vs_scale_observed',
            'macro_spearman': spearmanr(Y.mean(1), pred.mean(1)).statistic,
            'macro_kendall': kendalltau(Y.mean(1), pred.mean(1)).statistic,
            'domain_spearman_mean': np.nanmean([spearmanr(Y[:, j], pred[:, j]).statistic for j in range(Y.shape[1])]),
            'nature': 'observed test scale',
        })
    safe_csv(pd.DataFrame(rows), outdir() / 'tables' / 'cross_scale_and_estimate_consistency.csv')
    return predsets

def model_bootstrap(pairdata, frozen, nboot=300, seed=20260923):
    """固定已选参数，重抽训练配方行并重新拟合；区间没有覆盖完整选模不确定性。"""
    P, Y, ix, targets, _ = pairdata['train_1m']
    tau = frozen['tau']
    lam = frozen['lambda']
    kap = frozen['kappa']
    X = build_features(P, tau)
    rng = np.random.default_rng(seed)
    stores = {k: [] for k in pairdata if k != 'train_1m'}
    metrics = []
    for b in range(nboot):
        ids = rng.integers(0, len(P), len(P))
        fit = fit_block_ridge(X[ids], Y[ids], lam, kap)
        beta, aa, gamma = raw_equation_coefficients(fit)
        for key in stores:
            Pt, obs = (pairdata[key][0], pairdata[key][1])
            pp = equation_predict(Pt, beta, aa, gamma, tau)
            stores[key].append(pp)
            metrics.append({
                'replicate': b + 1,
                'dataset': key,
                'macro_RMSE': mean_squared_error(obs.mean(1), pp.mean(1)) ** 0.5,
                'macro_Spearman': spearmanr(obs.mean(1), pp.mean(1)).statistic,
                'resampling': '512 recipe rows, all 13 targets together; conditional on chosen CV grid',
            })
    summaries = []
    for key, z0 in stores.items():
        z = np.asarray(z0)
        obs = pairdata[key][1]
        lo = np.quantile(z, 0.025, axis=0)
        med = np.quantile(z, 0.5, axis=0)
        hi = np.quantile(z, 0.975, axis=0)
        rows = []
        for i in range(z.shape[1]):
            for j, t in enumerate(targets):
                rows.append({
                    'index': pairdata[key][2][i],
                    'dataset': key,
                    'target': t,
                    'pred_median': med[i, j],
                    'pred_ci_low': lo[i, j],
                    'pred_ci_high': hi[i, j],
                    'observed_loss': obs[i, j],
                    'condition': 'fixed selected hyperparameters; conditional on model selection',
                })
        pd.DataFrame(rows).to_parquet(outdir() / 'intermediate' / f'prediction_model_bootstrap_{key}.parquet', index=False)
        macros = z.mean(2)
        obs_macro = obs.mean(1)
        rmses = np.array([mean_squared_error(obs_macro, x) ** 0.5 for x in macros])
        summaries.append({
            'dataset': key,
            'n_boot': nboot,
            'macro_prediction_interval_width_median': float(np.median(np.quantile(macros, 0.975, axis=0) - np.quantile(macros, 0.025, axis=0))),
            'macro_RMSE_boot_median': float(np.median(rmses)),
            'macro_RMSE_boot_ci_low': float(np.quantile(rmses, 0.025)),
            'macro_RMSE_boot_ci_high': float(np.quantile(rmses, 0.975)),
        })
    safe_csv(pd.DataFrame(summaries), outdir() / 'tables' / 'mixture_model_bootstrap300_summary.csv')
    safe_csv(pd.DataFrame(metrics), outdir() / 'tables' / 'mixture_model_bootstrap300_replicates.csv')

def rounding_sensitivity(pairdata, frozen, nrep=100, seed=20260923):
    """分别扰动非零小数或零份额，重新归一化后检查预测与排序变化。"""
    rng = np.random.default_rng(seed)
    rows = []
    beta, aa, gamma, tau = (frozen['beta'], frozen['a'], frozen['gamma'], frozen['tau'])
    for key, (P, Y, ix, tg, sums) in pairdata.items():
        if key == 'train_1m':
            continue
        pred0 = equation_predict(P, beta, aa, gamma, tau)
        rec = []
        for scenario in ['nonzero_uniform_pm_0.0005', 'zero_uniform_0_to_0.0005']:
            for b in range(nrep):
                X = P.copy()
                if scenario == 'nonzero_uniform_pm_0.0005':
                    nz = X > 0
                    X[nz] = np.maximum(0, X[nz] + rng.uniform(-0.0005, 0.0005, size=nz.sum()))
                else:
                    z = X == 0
                    X[z] = rng.uniform(0, 0.0005, size=z.sum())
                X = X / X.sum(1, keepdims=True)
                pp = equation_predict(X, beta, aa, gamma, tau)
                rec.append({
                    'replicate': b + 1,
                    'scenario': scenario,
                    'macro_prediction_mae_change': float(np.mean(np.abs(pp.mean(1) - pred0.mean(1)))),
                    'macro_prediction_max_abs_change': float(np.max(np.abs(pp.mean(1) - pred0.mean(1)))),
                    'macro_rank_spearman_vs_unperturbed': spearmanr(pp.mean(1), pred0.mean(1)).statistic,
                    'mean_rows_closed_error': float(np.max(np.abs(X.sum(1) - 1))),
                })
        d = pd.DataFrame(rec)
        d.insert(0, 'dataset', key)
        safe_csv(d, outdir() / 'tables' / f'rounding_sensitivity_{key}.csv')
        rows.append(d.groupby(['dataset', 'scenario']).agg(
            n_rep=('replicate', 'count'),
            macro_prediction_mae_change_mean=('macro_prediction_mae_change', 'mean'),
            macro_prediction_mae_change_p95=('macro_prediction_mae_change', lambda x: x.quantile(0.95)),
            macro_prediction_max_abs_change_p95=('macro_prediction_max_abs_change', lambda x: x.quantile(0.95)),
            rank_spearman_min=('macro_rank_spearman_vs_unperturbed', 'min'),
            closed_error_max=('mean_rows_closed_error', 'max'),
        ).reset_index())
    safe_csv(pd.concat(rows, ignore_index=True), outdir() / 'tables' / 'rounding_sensitivity_summary.csv')
