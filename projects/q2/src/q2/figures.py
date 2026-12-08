from __future__ import annotations
import json
import numpy as np
import pandas as pd
from . import runtime as rt
from types import SimpleNamespace
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .baseline_model import Baseline
from .joint_model import JointModel

def _save(fig, name):
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(rt.OUT / 'figures' / (name + '.' + ext), dpi=180)
    plt.close(fig)

def figures(model=None):
    """只读已有结果绘图，不要求外部 Q1 系数；13 张图与原项目一致。"""
    if model is None:
        base = Baseline(**json.loads((rt.OUT/'models/baseline_parameters.json').read_text(encoding='utf8'))['parameters'])
        k = json.loads((rt.OUT/'models/quality_parameters.json').read_text(encoding='utf8'))['quality_kappa']
        names = pd.read_csv(rt.OUT/'tables/bridge_mapping_scenarios.csv')['domain'].tolist()
        model = JointModel(base, k, SimpleNamespace(names=names))
    chart = []
    b1 = pd.read_parquet(rt.OUT / 'intermediate' / 'B1_clean.parquet')
    b6 = pd.read_parquet(rt.OUT / 'intermediate' / 'B6_fit.parquet')
    b7 = pd.read_parquet(rt.OUT / 'intermediate' / 'B7_new_only.parquet')
    b8 = pd.read_parquet(rt.OUT / 'intermediate' / 'B8_quarantined.parquet')
    src = pd.read_parquet(rt.OUT / 'intermediate' / 'source_predictions.parquet')
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, z in src.groupby('dataset'):
        ax.scatter(np.log10(z.N_params_B), np.log10(z.D_tokens_B), s=10, alpha=0.4, label=label)
    ax.set(xlabel='log10 N (billions)', ylabel='log10 D (billions)', title='N-D source coverage; source roles remain separate')
    ax.legend(ncol=3, fontsize=8)
    _save(fig, 'source_coverage')
    chart.append(('source_coverage', 'intermediate/source_predictions.parquet', 'N,D in billions; source type in parquet'))
    fig, ax = plt.subplots(figsize=(8, 5))
    for n, g in b1.groupby('N_params_B'):
        ax.plot(g.D_tokens_B, g.val_loss, label=f'{n:.3g}B', lw=1)
        ax.plot(g.D_tokens_B, model.predict_reference(g.N_params_B.to_numpy() * 1000000000.0, g.D_tokens_B.to_numpy() * 1000000000.0), ls='--', lw=0.8)
    ax.set(xscale='log', xlabel='D (billion tokens)', ylabel='validation cross-entropy', title='B1 observed (solid) and fitted (dashed)')
    ax.legend(ncol=2, fontsize=7)
    _save(fig, 'B1_trajectories')
    chart.append(('B1_trajectories', 'intermediate/B1_clean.parquet + models/baseline_parameters.json', 'B1 reported real checkpoints'))
    cv = pd.read_parquet(rt.OUT / 'intermediate' / 'baseline_internal_predictions.parquet')
    cv = cv[cv.evaluation.ne('B1_full_fit')]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(cv.val_loss, cv.predicted_loss, c=cv.evaluation.astype('category').cat.codes, s=10, alpha=0.55)
    lo = min(cv.val_loss.min(), cv.predicted_loss.min())
    hi = max(cv.val_loss.max(), cv.predicted_loss.max())
    ax.plot([lo, hi], [lo, hi], 'k--', lw=1)
    ax.set(xlabel='observed Loss', ylabel='held-out predicted Loss', title='B1 structured holdouts')
    _save(fig, 'B1_holdout_predictions')
    chart.append(('B1_holdout_predictions', 'intermediate/baseline_internal_predictions.parquet', 'leave-N, time and top-two-N splits'))
    ext = src[src.dataset.isin(['B2', 'B4', 'B5'])].copy()
    ext['residual'] = ext.predicted_loss - ext.val_loss
    fig, ax = plt.subplots(figsize=(7, 4))
    ext.boxplot(column='residual', by='dataset', ax=ax)
    plt.suptitle('')
    ax.set(xlabel='source', ylabel='prediction minus observation', title='External source residuals; mixed evidence tiers')
    _save(fig, 'external_residuals')
    chart.append(('external_residuals', 'intermediate/source_predictions.parquet', 'B2 semi-synthetic; B4/B5 reported real'))
    nd = b6[['N_params_B', 'D_tokens_B']].drop_duplicates().iloc[len(b6[['N_params_B', 'D_tokens_B']].drop_duplicates()) // 2]
    b6s = b6[b6.N_params_B.eq(nd.N_params_B) & b6.D_tokens_B.eq(nd.D_tokens_B)]
    b7s = b7[b7.N_params_B.eq(nd.N_params_B) & b7.D_tokens_B.eq(nd.D_tokens_B)]
    qgrid = np.linspace(0, 1, 100)
    yp = model.predict_native_quality(np.full_like(qgrid, nd.N_params_B * 1000000000.0), np.full_like(qgrid, nd.D_tokens_B * 1000000000.0), qgrid)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(qgrid, yp, label='frozen shared-kappa model')
    ax.scatter(b6s.Q_score, b6s.val_loss, label='B6 fit grid')
    ax.scatter(b7s.Q_score, b7s.val_loss, marker='x', label='B7 new Q')
    ax.set(xlabel='native Q_B', ylabel='Loss', title=f'Semi-synthetic quality response, N={nd.N_params_B:g}B, D={nd.D_tokens_B:g}B')
    ax.legend()
    _save(fig, 'B6_B7_quality_response')
    chart.append(('B6_B7_quality_response', 'intermediate/B6_fit.parquet + intermediate/B7_new_only.parquet', 'semi-synthetic Q_B; example ND cell'))
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = {'calibrated': 'tab:orange', 'extrapolated': 'tab:red'}
    for typ, g in b8.groupby('data_type'):
        ax.scatter(g.Q_score, g.val_loss, s=7, alpha=0.2, label=typ, c=colors.get(typ))
    ax.set(xlabel='native Q_B', ylabel='Loss', title='B8 quarantined: opposite direction and 0.5 floor')
    ax.legend()
    _save(fig, 'B8_conflict')
    chart.append(('B8_conflict', 'intermediate/B8_quarantined.parquet + audit/B8_direction_conflict.csv', 'semi-synthetic conflict; not used in fitting'))
    params = pd.read_csv(rt.OUT / 'tables' / 'parameter_estimates.csv')
    z = params[params.parameter.isin(['E', 'A', 'B', 'alpha', 'beta', 'quality_kappa'])].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hlines(z.parameter, z.ci_low, z.ci_high)
    ax.scatter(z.point_estimate, z.parameter)
    ax.set(xlabel='estimated value; conditional cluster bootstrap 95% interval', title='Baseline and native quality parameters')
    _save(fig, 'parameter_intervals')
    chart.append(('parameter_intervals', 'tables/parameter_estimates.csv', 'conditional bootstrap, not structural scenario uncertainty'))
    em = pd.read_csv(rt.OUT / 'tables' / 'elasticities.csv')
    z = em[em.Q_A.eq(0.6) & em.N_B.eq(1)].pivot(index='D_B', columns='Q_A', values='elasticity_Q')
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(em[em.N_B.eq(1) & em.Q_A.eq(0.6)].D_B, em[em.N_B.eq(1) & em.Q_A.eq(0.6)].elasticity_Q, marker='o', label='quality')
    ax.plot(em[em.N_B.eq(1) & em.Q_A.eq(0.6)].D_B, em[em.N_B.eq(1) & em.Q_A.eq(0.6)].elasticity_N, marker='s', label='N')
    ax.set(xscale='log', xlabel='D (billion tokens)', ylabel='loss reduction elasticity', title='Conditional elasticities at N=1B, Q_A=0.6')
    ax.legend()
    _save(fig, 'elasticity_slices')
    chart.append(('elasticity_slices', 'tables/elasticities.csv', 'conditional model effect; not empirical cost comparison'))
    eq = pd.read_csv(rt.OUT / 'tables' / 'quality_size_equivalence.csv')
    z = eq[eq.delta.eq(0.1) & eq.Q_A.eq(0.6) & eq.recipe.eq('p_ref')].pivot(index='N_B', columns='D_B', values='N_eq_over_N')
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(z.to_numpy(), aspect='auto', origin='lower')
    ax.set_xticks(range(len(z.columns)), [str(x) for x in z.columns])
    ax.set_yticks(range(len(z.index)), [str(x) for x in z.index])
    ax.set(xlabel='D (billions)', ylabel='N (billions)', title='+0.1 quality equivalent N ratio; blank=unreachable')
    fig.colorbar(im, ax=ax)
    _save(fig, 'quality_size_equivalence')
    chart.append(('quality_size_equivalence', 'tables/quality_size_equivalence.csv', 'conditional xi=1 lambda=1 neutral; status separate'))
    sub = pd.read_csv(rt.OUT / 'tables' / 'domain_substitution.csv')
    z = sub[sub.delta.eq(0.01) & sub.path.eq('fixed_Q_A') & sub.support_subset.eq('in_hull')].pivot(index='destination_i', columns='source_j', values='mean_loss_change').reindex(index=model.bridge.names, columns=model.bridge.names)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(z.to_numpy(), aspect='auto', cmap='coolwarm')
    ax.set_xticks(range(17), model.bridge.names, rotation=90, fontsize=7)
    ax.set_yticks(range(17), model.bridge.names, fontsize=7)
    ax.set(title='1 pp fixed-Q substitution; in-hull mean (blank=no support)', xlabel='donor j', ylabel='recipient i')
    fig.colorbar(im, ax=ax)
    _save(fig, 'substitution_in_hull')
    chart.append(('substitution_in_hull', 'tables/domain_substitution.csv + intermediate/substitution_endpoint_hull.parquet', 'conditional model effects; endpoint hull checks'))
    comp = pd.read_csv(rt.OUT / 'tables' / 'domain_complementarity.csv')
    comp = comp[comp.delta.eq(0.01) & comp.path.eq('fixed_Q_A')]
    recv = [x for x in model.bridge.names if x != 'pile_cc']
    mat = np.full((16, 16), np.nan)
    for row in comp.itertuples():
        i = recv.index(row.recipient_i)
        j = recv.index(row.recipient_j)
        mat[i, j] = row.supported_effect
        mat[j, i] = row.supported_effect
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(mat, cmap='coolwarm')
    ax.set_xticks(range(16), recv, rotation=90, fontsize=7)
    ax.set_yticks(range(16), recv, fontsize=7)
    ax.set(title='Four-corner complementarity; donor=pile_cc, 1 pp; blank=no support')
    fig.colorbar(im, ax=ax)
    _save(fig, 'complementarity_pile_cc')
    chart.append(('complementarity_pile_cc', 'tables/domain_complementarity.csv + intermediate/complementarity_corner_hull.parquet', 'conditional four-corner model differences'))
    grid = pd.read_csv(rt.OUT / 'tables' / 'bridge_scenario_grid.csv')
    grid = grid[grid.recipe.ne('p_ref')]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.scatter(range(len(grid)), grid.predicted_loss, s=45)
    main_loss = float(grid.loc[grid.scenario.eq('mapping_neutral'), 'predicted_loss'].iloc[0])
    ax.axhline(main_loss, ls='--', color='gray', lw=1, label='neutral, xi=1, lambda=1')
    ax.set_ylim(grid.predicted_loss.min() - 0.008, grid.predicted_loss.max() + 0.008)
    ax.set_xticks(range(len(grid)), grid.scenario, rotation=90, fontsize=7)
    ax.set(ylabel='conditional Loss (zoomed axis)', title='Non-reference observed recipe: unidentified scenarios, not confidence intervals')
    ax.legend(fontsize=8)
    _save(fig, 'bridge_scenarios')
    chart.append(('bridge_scenarios', 'tables/bridge_scenario_grid.csv', 'unidentified structural scenarios'))
    large = pd.read_csv(rt.OUT / 'tables' / 'B9_B10_estimate_consistency.csv')
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(large.val_loss, large.predicted_loss, s=12, alpha=0.6)
    lo = min(large.val_loss.min(), large.predicted_loss.min())
    hi = max(large.val_loss.max(), large.predicted_loss.max())
    ax.plot([lo, hi], [lo, hi], 'k--')
    ax.set(xlabel='B10 estimated Loss', ylabel='B1 reference prediction', title='B9/B10 estimate consistency; not observed large-model accuracy')
    _save(fig, 'B9_B10_estimate_consistency')
    chart.append(('B9_B10_estimate_consistency', 'tables/B9_B10_estimate_consistency.csv', 'estimated, not observed external validation'))
    (rt.OUT / 'figures' / 'chart_map.md').write_text('# Figure source map\n\n' + '\n'.join((f'- `{name}.png/pdf`: `{source}`. {note}.' for name, source, note in chart)) + '\n', encoding='utf8')
