"""计算领域份额替代的预测变化、样本支持范围及五个随机种子下的稳定性。

原数学计算从 archive/legacy/pipeline_original.py 拆出；明确修正项见 docs/代码审查与重构记录.md。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from .runtime import outdir
from .constants import MIX_NAMES
from .io_utils import safe_csv
from .mixture_core import equation_predict
from .mixture_training import main_cv

def replacement_mask(p: np.ndarray, source: int, delta: float) -> np.ndarray:
    """只有被减少的领域至少拥有 delta 份额，才能执行该幅度的替代。"""
    if not 0 < delta <= 1:
        raise ValueError('delta 必须在 (0, 1] 范围内')
    p = np.asarray(p, dtype=float)
    return p[:, source] >= delta

def effect_stage(pairdata, frozen, nboot=300, seed=20260923):
    """计算 0.5、1、2 个百分点的配方份额替代，并检查平均替代配方的支持范围。

修正了旧代码汇总 1 个百分点效果时误用 2 个百分点筛选条件的问题。
置信区间来自冻结模型下的基础配方重抽样，不是随机对照实验。"""
    P, Y, ix, targets, _ = pairdata['train_1m']
    beta, aa, gamma, tau = (frozen['beta'], frozen['a'], frozen['gamma'], frozen['tau'])
    n = len(P)
    d = len(targets)
    base = equation_predict(P, beta, aa, gamma, tau)
    Effects = {}
    masks = {}
    for delta in [0.01, 0.005, 0.02]:
        E = np.full((n, 17, 17, d + 1), np.nan)
        V = np.zeros((n, 17, 17), bool)
        for dest in range(17):
            for src in range(17):
                if dest == src:
                    continue
                m = replacement_mask(P, src, delta)
                if not m.any():
                    continue
                pp = P[m].copy()
                pp[:, dest] += delta
                pp[:, src] -= delta
                v = equation_predict(pp, beta, aa, gamma, tau) - base[m]
                E[m, dest, src, :d] = v
                E[m, dest, src, d] = v.mean(1)
                V[:, dest, src] = m
        Effects[delta] = E
        masks[delta] = V
    hull = []
    V = masks[0.01]
    for dest in range(17):
        for src in range(17):
            if dest == src:
                continue
            m = V[:, dest, src]
            pp = P[m].copy()
            pp[:, dest] += 0.01
            pp[:, src] -= 0.01
            target = pp.mean(0)
            Aeq = np.vstack([np.ones(n), P[:, :-1].T])
            beq = np.r_[1.0, target[:-1]]
            sol = linprog(np.zeros(n), A_eq=Aeq, b_eq=beq, bounds=(0, None), method='highs')
            hull.append({
                'destination_i': MIX_NAMES[dest],
                'source_j': MIX_NAMES[src],
                'support_n_A4_bases': int(m.sum()),
                'mean_replacement_in_training_convex_hull': bool(sol.success),
                'support_class': 'in_training_convex_hull' if sol.success else 'out_of_training_convex_hull_or_numerically_infeasible',
            })
    hull = pd.DataFrame(hull)
    rng = np.random.default_rng(seed)
    boot = {}
    for delta in [0.01, 0.005, 0.02]:
        E = Effects[delta]
        V = masks[delta]
        bb = np.full((nboot, 17, 17, d + 1), np.nan)
        for b in range(nboot):
            ids = rng.integers(0, n, n)
            for dest in range(17):
                for src in range(17):
                    if dest == src:
                        continue
                    m = V[ids, dest, src]
                    if m.any():
                        bb[b, dest, src] = E[ids[m], dest, src].mean(0)
        boot[delta] = bb
    rows = []
    decomposition_rows = []
    for dest in range(17):
        for src in range(17):
            if dest == src:
                continue
            m = masks[0.01][:, dest, src]
            vals = Effects[0.01][m, dest, src].mean(0)
            bases = P[m]
            delta = 0.01
            linear = np.broadcast_to(delta * (beta[dest] - beta[src]), (len(bases), d))
            nonlinear = (
                (np.log1p((bases[:, dest] + delta) / tau) -
                 np.log1p(bases[:, dest] / tau))[:, None] * aa[dest][None, :]
                + (np.log1p((bases[:, src] - delta) / tau) -
                   np.log1p(bases[:, src] / tau))[:, None] * aa[src][None, :]
            )
            interaction = (
                delta * (bases @ (gamma[dest] - gamma[src]))
                + 0.5 * delta ** 2 * (gamma[dest, dest] + gamma[src, src]
                                      - gamma[dest, src] - gamma[src, dest])[None, :]
            )
            if not np.allclose(linear + nonlinear + interaction,
                               Effects[0.01][m, dest, src, :d], rtol=0, atol=1e-9):
                raise AssertionError(f'1pp effect decomposition failed for {dest}<-{src}')
            components = np.column_stack([
                linear.mean(0), nonlinear.mean(0), interaction.mean(0)
            ])
            components = np.vstack([components, components.mean(0)])
            lo = np.nanquantile(boot[0.01][:, dest, src], 0.025, axis=0)
            hi = np.nanquantile(boot[0.01][:, dest, src], 0.975, axis=0)
            hs = hull[(hull.destination_i == MIX_NAMES[dest]) & (hull.source_j == MIX_NAMES[src])].iloc[0]
            m05 = masks[0.005][:, dest, src]
            m20 = masks[0.02][:, dest, src]
            for j, t in enumerate(targets + ['equal_weight_13_target_mean']):
                decomposition_rows.append({
                    'destination_i': MIX_NAMES[dest], 'source_j': MIX_NAMES[src],
                    'target': t, 'delta_share': delta,
                    'linear_loss_change': float(components[j, 0]),
                    'nonlinear_loss_change': float(components[j, 1]),
                    'interaction_loss_change': float(components[j, 2]),
                    'total_loss_change': float(components[j].sum()),
                    'support_n_A4_bases': int(m.sum()),
                    'interpretation': 'same feasible A4/A5 1pp bases as exact replacement; model contrast, not causal',
                })
                rows.append({
                    'destination_i': MIX_NAMES[dest],
                    'source_j': MIX_NAMES[src],
                    'target': t,
                    'delta_0.01_mean_loss_change': vals[j],
                    'bootstrap_ci_low': lo[j],
                    'bootstrap_ci_high': hi[j],
                    'support_n_A4_bases': int(m.sum()),
                    'mean_replacement_in_training_convex_hull': hs.mean_replacement_in_training_convex_hull,
                    'support_class': hs.support_class,
                    'delta_0.005_mean_loss_change': np.nanmean(Effects[0.005][m05, dest, src, j]),
                    'delta_0.02_mean_loss_change': np.nanmean(Effects[0.02][m20, dest, src, j]),
                    'interpretation': 'exact finite simplex replacement; model contrast, not causal',
                })
    safe_csv(pd.DataFrame(rows), outdir() / 'tables' / 'exact_replacement_effects.csv')
    safe_csv(pd.DataFrame(decomposition_rows), outdir() / 'tables/mixture_effect_decomposition.csv')
    safe_csv(hull, outdir() / 'tables' / 'replacement_convex_hull_support.csv')
    pref = P.mean(0)
    refpred = equation_predict(pref[None, :], beta, aa, gamma, tau)[0]
    safe_csv(pd.DataFrame([{'target': t, 'pref_prediction': refpred[j], 'interface': 'f_d(p)-f_d(pref)'} for j, t in enumerate(targets)]), outdir() / 'tables' / 'reference_mixture_interface.csv')
    seed_rows = []
    signs = []
    for s in [20260923, 20260924, 20260925, 20260926, 20260927]:
        if s == frozen['seed']:
            tau0, lam0, kap0 = (frozen['tau'], frozen['lambda'], frozen['kappa'])
            be, ae, ge = (beta, aa, gamma)
        else:
            f0, sel, _, _ = main_cv({'train_1m': pairdata['train_1m']}, s, save_suffix=f'_seed{s}')
            tau0, lam0, kap0 = (f0['tau'], f0['lambda'], f0['kappa'])
            be, ae, ge = (f0['beta'], f0['a'], f0['gamma'])
        p0 = equation_predict(P, be, ae, ge, tau0)
        neg = 0
        for dest in range(17):
            for src in range(17):
                if dest == src:
                    continue
                m = P[:, src] >= 0.01
                pp = P[m].copy()
                pp[:, dest] += 0.01
                pp[:, src] -= 0.01
                e = float((equation_predict(pp, be, ae, ge, tau0) - p0[m]).mean(0).mean())
                neg += e < 0
                signs.append({
                    'seed': s,
                    'destination_i': MIX_NAMES[dest],
                    'source_j': MIX_NAMES[src],
                    'macro_mean_effect': e,
                    'sign': int(np.sign(e)),
                })
        seed_rows.append({'seed': s, 'tau': tau0, 'lambda': lam0, 'kappa': kap0, 'n_negative_effects': int(neg), 'n_effects': 272})
    safe_csv(pd.DataFrame(seed_rows), outdir() / 'tables' / 'five_seed_cv_stability.csv')
    safe_csv(pd.DataFrame(signs), outdir() / 'tables' / 'five_seed_effect_signs.csv')
