"""Section 6.3 figures from the saved tables, with explicit support labeling."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from . import runtime as rt


def _save(fig, stem):
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(rt.OUT / 'figures' / f'{stem}.{suffix}', dpi=180)
    plt.close(fig)


def run(model):
    names = model.bridge.names
    marginal = pd.read_csv(rt.OUT / 'tables' / 'marginal_effects.csv')
    slice_m = marginal[marginal.Q_A.eq(0.6)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharex=True, sharey=True)
    for ax, field, scale, title in zip(
            axes, ['dL_dN', 'dL_dD', 'dL_dQ'], [1e9, 1e9, 1],
            ['per +1B parameters', 'per +1B tokens', 'per +1 quality point']):
        z = slice_m.pivot(index='D_B', columns='N_B', values=field).sort_index()
        im = ax.imshow(-z.to_numpy(float) * scale, origin='lower', aspect='auto', cmap='viridis')
        ax.set_xticks(range(len(z.columns)), [f'{v:g}' for v in z.columns])
        ax.set_yticks(range(len(z.index)), [f'{v:g}' for v in z.index])
        ax.set(xlabel='N (billions)', ylabel='D (billions)', title=title)
        fig.colorbar(im, ax=ax, shrink=.8, label='local Loss decrease')
    fig.suptitle('6.3 model-conditional marginal effects at Q=0.6; xi=1, lambda=1, p_ref')
    _save(fig, '63_marginal_heatmaps')

    em = pd.read_csv(rt.OUT / 'tables' / 'elasticities.csv')
    slice_ = em[em.Q_A.eq(0.6)]
    fields = [('elasticity_N', 'N'), ('elasticity_D', 'D'), ('elasticity_Q', 'Q')]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True)
    for row, prefix in enumerate(('', 'reducible_')):
        for col, (field, label) in enumerate(fields):
            name = prefix + field
            z = slice_.pivot(index='D_B', columns='N_B', values=name).sort_index()
            ax = axes[row, col]
            im = ax.imshow(z.to_numpy(), origin='lower', aspect='auto', cmap='viridis')
            ax.set_xticks(range(len(z.columns)), [f'{v:g}' for v in z.columns])
            ax.set_yticks(range(len(z.index)), [f'{v:g}' for v in z.index])
            ax.set_title(f'{"Reducible" if row else "Total"} Loss elasticity: {label}')
            ax.set_xlabel('N (billions)')
            ax.set_ylabel('D (billions)')
            fig.colorbar(im, ax=ax, shrink=.75)
    fig.suptitle('6.3 model-conditional elasticities at Q=0.6; xi=1, lambda=1, p_ref')
    _save(fig, '63_elasticity_heatmaps')

    eq = pd.read_csv(rt.OUT / 'tables' / 'quality_size_equivalence.csv')
    eq = eq[eq.recipe.eq('p_ref') & eq.Q_A.eq(0.6)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), sharex=True, sharey=True)
    for ax, delta in zip(axes, [0.05, 0.1, 0.2]):
        e = eq[eq.delta.eq(delta)]
        z = e.pivot(index='D_B', columns='N_B', values='N_eq_over_N').sort_index()
        status = e.pivot(index='D_B', columns='N_B', values='status').reindex_like(z)
        values = np.log10(z.to_numpy(dtype=float))
        im = ax.imshow(np.ma.masked_invalid(values), origin='lower', aspect='auto', cmap='viridis')
        for (i, j), v in np.ndenumerate(status.to_numpy()):
            if v == 'infinite':
                ax.text(j, i, '∞', ha='center', va='center', color='red', weight='bold')
            elif v == 'unreachable':
                ax.text(j, i, '×', ha='center', va='center', color='red', weight='bold')
        ax.set_xticks(range(len(z.columns)), [f'{v:g}' for v in z.columns])
        ax.set_yticks(range(len(z.index)), [f'{v:g}' for v in z.index])
        ax.set(xlabel='N (billions)', ylabel='D (billions)', title=f'ΔQ={delta:g}; × unreachable, ∞ limit')
        fig.colorbar(im, ax=ax, shrink=.8, label='log10(N_eq/N)')
    fig.suptitle('6.3 finite quality–parameter equivalence; model-conditional, Q=0.6')
    _save(fig, '63_quality_size_equivalence')

    sub = pd.read_csv(rt.OUT / 'tables' / 'domain_substitution.csv')
    fig, axes = plt.subplots(1, 2, figsize=(17, 7), sharex=True, sharey=True)
    for ax, (path, title) in zip(axes, [('fixed_Q_A', 'Fixed Q'), ('natural_Q_A_equals_Q0', 'Natural Q=Q0')]):
        z = sub[sub.delta.eq(0.01) & sub.path.eq(path) & sub.support_subset.eq('in_hull')].pivot(
            index='destination_i', columns='source_j', values='mean_loss_change').reindex(index=names, columns=names)
        im = ax.imshow(np.ma.masked_invalid(z.to_numpy(float)), cmap='coolwarm', aspect='auto')
        ax.set_xticks(range(17), names, rotation=90, fontsize=7)
        ax.set_yticks(range(17), names, fontsize=7)
        ax.set(xlabel='donor', ylabel='recipient', title=f'{title}; 1 pp transfer')
        fig.colorbar(im, ax=ax, shrink=.8, label='ΔLoss')
    fig.suptitle('6.3 Q1 train-hull supported substitutions; blank = no supported endpoint')
    _save(fig, '63_substitution_in_hull')

    comp = pd.read_csv(rt.OUT / 'tables' / 'domain_complementarity.csv')
    recv = [x for x in names if x != 'pile_cc']
    fig, axes = plt.subplots(1, 2, figsize=(17, 7), sharex=True, sharey=True)
    for ax, (path, title) in zip(axes, [('fixed_Q_A', 'Fixed Q'), ('natural_Q_A_equals_Q0', 'Natural Q=Q0')]):
        z = comp[comp.delta.eq(0.01) & comp.path.eq(path)]
        mat = np.full((len(recv), len(recv)), np.nan)
        for row in z.itertuples():
            i, j = recv.index(row.recipient_i), recv.index(row.recipient_j)
            mat[i, j] = mat[j, i] = row.supported_effect
        im = ax.imshow(np.ma.masked_invalid(mat), cmap='coolwarm', aspect='auto')
        ax.set_xticks(range(len(recv)), recv, rotation=90, fontsize=7)
        ax.set_yticks(range(len(recv)), recv, fontsize=7)
        ax.set_title(f'{title}; donor=pile_cc, δ=0.01')
        fig.colorbar(im, ax=ax, shrink=.8, label='four-corner Δ²Loss')
    fig.suptitle('6.3 conditional interaction; all four Q1 train-hull corners required')
    _save(fig, '63_complementarity_pile_cc')

    chart = [
        ('63_marginal_heatmaps', 'tables/marginal_effects.csv', 'conditional analytic derivatives; N/D rescaled per 1B original units'),
        ('63_elasticity_heatmaps', 'tables/elasticities.csv', 'conditional analytic model effect'),
        ('63_quality_size_equivalence', 'tables/quality_size_equivalence.csv', 'conditional finite equality, distinct unreachable/limit statuses'),
        ('63_substitution_in_hull', 'tables/domain_substitution.csv and intermediate/substitution_endpoint_hull.parquet', 'Q1 train-hull supported finite transfers'),
        ('63_complementarity_pile_cc', 'tables/domain_complementarity.csv and intermediate/complementarity_corner_hull.parquet', 'all four Q1 train-hull corners required'),
    ]
    (rt.OUT / 'figures' / '63_chart_map.md').write_text(
        '# 6.3 figure source map\n\n' + '\n'.join(f'- `{a}.png/pdf` ← `{b}`: {c}.' for a, b, c in chart) + '\n',
        encoding='utf8')
