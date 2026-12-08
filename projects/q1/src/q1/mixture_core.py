"""配比回归的数学核心：170 个特征、分块岭回归、参数转换和冻结模型预测。

原数学计算从 archive/legacy/pipeline_original.py 拆出；明确修正项见 docs/代码审查与重构记录.md。
"""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import Ridge

def build_features(p, tau, include_pairs=True):
    """构造 17 个比例、17 个 log1p 比例和可选的 136 个两两乘积。"""
    p = np.asarray(p, float)
    main = np.hstack([p, np.log1p(p / tau)])
    if not include_pairs:
        return main
    ii, jj = np.triu_indices(p.shape[1], 1)
    inter = p[:, ii] * p[:, jj]
    return np.hstack([main, inter])

def fit_block_ridge(X, Y, lam, kappa, feature_std=None, target_mean=None, target_std=None):
    """只用传入的训练行计算缩放参数，拟合分块岭回归；返回可复用预测参数。"""
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    n = X.shape[0]
    if feature_std is None:
        feature_std = X.std(axis=0, ddof=0)
        feature_std[feature_std == 0] = 1.0
    if target_mean is None:
        target_mean = Y.mean(axis=0)
    if target_std is None:
        target_std = Y.std(axis=0, ddof=0)
    target_std = np.where(target_std == 0, 1.0, target_std)
    Xs = X / feature_std
    Xp = Xs.copy()
    if np.isfinite(kappa):
        Xp[:, 34:] /= np.sqrt(kappa)
    else:
        Xp = Xs[:, :34]
    yz = (Y - target_mean) / target_std
    model = Ridge(alpha=n * lam, fit_intercept=False, solver='svd')
    model.fit(Xp, yz)
    predz = model.predict(Xp)
    ev = np.linalg.eigvalsh(Xp.T @ Xp)
    df = float(np.sum(np.clip(ev, 0, None) / (np.clip(ev, 0, None) + n * lam)))
    return {
        'coef': model.coef_.T,
        'feature_std': feature_std,
        'target_mean': target_mean,
        'target_std': target_std,
        'kappa': kappa,
        'lam': lam,
        'df': df,
        'pred_train': target_mean + target_std * predz,
    }

def predict_fit(fit, X):
    """使用训练阶段保存的缩放参数预测，不在验证数据上重新拟合缩放。"""
    Xs = np.asarray(X, float) / fit['feature_std']
    Xp = Xs.copy()
    if np.isfinite(fit['kappa']):
        Xp[:, 34:] /= np.sqrt(fit['kappa'])
    else:
        Xp = Xp[:, :34]
    if not np.isfinite(fit['kappa']):
        coef = fit['coef'][:34]
    else:
        coef = fit['coef']
    return fit['target_mean'] + fit['target_std'] * (Xp @ coef)

def raw_equation_coefficients(fit, n_inputs=17):
    """利用配比之和为一，将目标均值吸收到线性配比系数中。"""
    sc = fit['feature_std']
    theta = fit['coef']
    k = fit['kappa']
    tmu = fit['target_mean']
    tsy = fit['target_std']
    adj = theta.copy()
    if np.isfinite(k):
        adj[n_inputs * 2:] /= np.sqrt(k)
    adj = adj / sc[:adj.shape[0], None] * tsy[None, :]
    beta = adj[:n_inputs] + tmu[None, :]
    aa = adj[n_inputs:2 * n_inputs]
    gamma = np.zeros((n_inputs, n_inputs, theta.shape[1]))
    ii, jj = np.triu_indices(n_inputs, 1)
    if np.isfinite(k):
        gamma[ii, jj, :] = adj[2 * n_inputs:]
        gamma[jj, ii, :] = adj[2 * n_inputs:]
    return (beta, aa, gamma)

def equation_predict(p, beta, aa, gamma, tau):
    """按冻结的配比响应公式计算 13 个 Loss；不含独立的 Q_mix 或规模变量。"""
    p = np.asarray(p, float)
    lp = np.log1p(p / tau)
    pair = np.einsum('ni,ijd,nj->nd', p, gamma, p) * 0.5
    return p @ beta + lp @ aa + pair
