"""根据已保存的中间结果、表格生成原项目的 PNG/PDF 图。不负责训练模型。

原数学计算从 archive/legacy/pipeline_original.py 拆出；明确修正项见 docs/代码审查与重构记录.md。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .runtime import outdir
from .constants import DOMAINS, GROUPS, GROUP_NAMES, MIX_NAMES
from .io_utils import safe_csv
from .quality_reference import domain_weights, midcdf

def render_figures():
    """重建图表。映射覆盖率图已改为按数据集展示，避免把总体比例重复画成领域比例。"""
    figdir = outdir() / 'figures'
    figdir.mkdir(exist_ok=True)

    def save(fig, name):
        if fig.get_layout_engine() is None:
            fig.tight_layout()
        fig.savefig(figdir / (name + '.png'), dpi=180, bbox_inches='tight')
        fig.savefig(figdir / (name + '.pdf'), bbox_inches='tight')
        plt.close(fig)
    q = pd.read_parquet(outdir() / 'intermediate' / 'quality_scored_unique.parquet')
    fig, ax = plt.subplots(figsize=(10, 5))
    vals = [q.loc[q.domain.eq(d), 'Q'].dropna() for d in DOMAINS]
    ax.boxplot(
        vals,
        showfliers=False,
        patch_artist=True,
        labels=[f'{d}\n(n={len(v)})' for d, v in zip(DOMAINS, vals)],
        boxprops={'facecolor': '#DCE8F2', 'color': '#2C5670'},
        medianprops={'color': '#A46A00', 'linewidth': 1.5},
        whiskerprops={'color': '#2C5670'},
        capprops={'color': '#2C5670'},
    )
    ax.set_ylabel('Q')
    ax.set_title('Frozen A1-reference Q by quality domain — unique documents')
    save(fig, 'quality_Q_domain_distributions')
    ds = pd.read_csv(outdir() / 'tables' / 'quality_domains.csv')
    ds = ds[ds.stratum.eq('joint_unique')].set_index('domain')
    cols = ['Q_' + GROUP_NAMES[g] + '_mean' for g in GROUPS]
    mat = ds.loc[DOMAINS, cols].to_numpy(float)
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(mat, aspect='auto', vmin=0, vmax=1, cmap='viridis')
    ax.set_xticks(range(5), list(GROUP_NAMES.values()), rotation=25, ha='right')
    ax.set_yticks(range(7), DOMAINS)
    fig.colorbar(im, ax=ax, label='Subscore')
    ax.set_title('Five equal-weight semantic groups — joint unique documents')
    save(fig, 'quality_five_group_domain_heatmap')
    co = pd.read_csv(outdir() / 'tables' / 'quality_redundancy_correlations.csv')
    fig, axs = plt.subplots(1, 5, figsize=(17, 4), layout='constrained')
    for ax, (g, fs) in zip(axs, GROUPS.items()):
        m = np.eye(len(fs))
        for i, a in enumerate(fs):
            for j, b in enumerate(fs):
                z = co[(co.group == g) & (co.field_1 == a) & (co.field_2 == b)]
                if len(z):
                    m[i, j] = float(z.iloc[0].rho_domain_mean)
        im = ax.imshow(m, vmin=-1, vmax=1, cmap='coolwarm')
        ax.set_title(g)
        ax.set_xticks(
            range(len(fs)),
            [x.replace('modernbert_', '').replace('rps_doc_', '').replace('rps_lines_', '') for x in fs],
            rotation=75,
            ha='right',
            fontsize=6,
        )
        ax.set_yticks(
            range(len(fs)),
            [x.replace('modernbert_', '').replace('rps_doc_', '').replace('rps_lines_', '') for x in fs],
            fontsize=6,
        )
    fig.colorbar(im, ax=axs.ravel().tolist(), label='Domain-mean Spearman rho')
    fig.suptitle('A1 within-group redundancy; positive-rho complete linkage')
    save(fig, 'quality_redundancy_by_group')
    util = pd.read_parquet(outdir() / 'intermediate' / 'quality_utilities_imputed.parquet')
    bins = q.length_bin
    rows = []
    for d in ['dsir_books', 'dsir_wiki', 'dsir_math']:
        x = pd.to_numeric(pd.read_parquet(outdir() / 'intermediate' / 'quality_unique_documents_raw.parquet')[d], errors='coerce')
        ref = q.source_tag.eq('A1').to_numpy()
        rw = np.zeros(len(q))
        rw[ref] = domain_weights(q.loc[ref, 'domain'])
        global_u = midcdf(x.to_numpy(), x[ref].to_numpy(), rw[ref])
        for b in sorted(bins.unique()):
            s = bins.eq(b).to_numpy()
            rows.append({
                'indicator': d,
                'length_bin': b,
                'n': int(s.sum()),
                'conditional_CDF_mean': util.loc[s, 'u_' + d].mean(),
                'global_CDF_mean': np.nanmean(global_u[s]),
            })
    adj = pd.DataFrame(rows)
    safe_csv(adj, outdir() / 'tables' / 'dsir_length_adjustment_summary.csv')
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    for ax, d in zip(axs, ['dsir_books', 'dsir_wiki', 'dsir_math']):
        z = adj[adj.indicator.eq(d)]
        ax.plot(z.length_bin, z.global_CDF_mean, 'o-', color='#376996', label='global CDF')
        ax.plot(z.length_bin, z.conditional_CDF_mean, 's--', color='#B07D22', label='within-length CDF')
        ax.set_title(d)
        ax.set_xlabel('Frozen length bin')
        ax.set_ylim(0, 1)
        ax.legend(fontsize=7)
    fig.suptitle('A1-reference DSIR utility before/after length conditioning')
    save(fig, 'dsir_length_adjustment')
    # Q remains the frozen base score; the resolved file is the authoritative
    # sample-level result of the separate conflict module.
    resolved = pd.read_parquet(outdir() / 'intermediate' / 'quality_conflict_resolved.parquet')
    conflict_domains = pd.read_csv(outdir() / 'tables' / 'quality_conflict_domains.csv').set_index('domain')
    conflict_classes = pd.read_csv(outdir() / 'tables' / 'quality_conflict_classes.csv')
    class_colors = {'A': '#B24738', 'B': '#468A6B', 'C': '#417BA5', 'D': '#A87836'}
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    ratio = pd.to_numeric(resolved.J, errors='coerce') / pd.to_numeric(resolved.J_domain_p95, errors='coerce')
    ratio = ratio.replace([np.inf, -np.inf], np.nan).dropna()
    if len(ratio):
        axs[0].hist(ratio, bins=60, color='#6C91B5', edgecolor='white')
    axs[0].axvline(1, color='#B24738', linestyle='--', linewidth=1.5, label='Domain A1 P95')
    axs[0].set(xlabel='AM–GM gap J / domain A1 P95', ylabel='Documents', title='Conflict intensity and threshold')
    axs[0].legend(fontsize=8)
    domain_order = [d for d in DOMAINS if d in conflict_domains.index]
    left = np.zeros(len(domain_order))
    for cls in 'ABCD':
        rates = conflict_domains.loc[domain_order, cls + '_rate'].to_numpy(float)
        axs[1].barh(domain_order, rates, left=left, color=class_colors[cls], label=cls)
        left += rates
    axs[1].set(xlabel='Share of all documents', title='Single-label conflict classes by domain')
    axs[1].legend(title='Class', ncol=4, fontsize=8)
    fig.suptitle('High conflict: J > frozen domain A1 P95; resolve once by A > B > C > D')
    save(fig, 'quality_conflict_diagnostics')
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    domain_changes = conflict_domains.loc[domain_order, 'Q_to_Qstar_mean_change'].to_numpy(float)
    axs[0].barh(domain_order, domain_changes, color=np.where(domain_changes < 0, '#B24738', '#417BA5'))
    axs[0].axvline(0, color='#555555', linewidth=1)
    axs[0].set(xlabel='Mean Q* − Q', title='Mean score change by domain')
    class_order = [c for c in 'ABCD' if c in set(conflict_classes.conflict_class.astype(str))]
    class_changes = conflict_classes.set_index('conflict_class').loc[class_order, 'mean_change'].to_numpy(float)
    axs[1].bar(class_order, class_changes, color=[class_colors[c] for c in class_order])
    axs[1].axhline(0, color='#555555', linewidth=1)
    axs[1].set(xlabel='Conflict class', ylabel='Mean Q* − Q', title='Mean score change by class')
    fig.suptitle('Effect of prescribed conflict resolution on the base Q score')
    save(fig, 'quality_conflict_Q_to_Qstar')
    p = pd.read_parquet(outdir() / 'intermediate' / 'predictions_test_1m.parquet')
    yt = [x for x in p if x.startswith('obs_')]
    pt = [x for x in p if x.startswith('pred_')]
    actual = p[yt].mean(1)
    pred = p[pt].mean(1)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(actual, pred, s=14, alpha=0.6, color='#376996')
    lim = [min(actual.min(), pred.min()), max(actual.max(), pred.max())]
    ax.plot(lim, lim, color='#555555', linestyle='--')
    ax.set(
        xlabel='Observed equal-weight mean Loss',
        ylabel='Frozen prediction',
        title=f'A6 1M holdout (n={len(p)}): RMSE={mean_squared_error(actual, pred) ** 0.5:.4f}',
    )
    save(fig, 'mixture_A6_macro_observed_predicted')
    f = pd.read_csv(outdir() / 'tables' / 'cross_scale_and_estimate_consistency.csv')
    fig, ax = plt.subplots(figsize=(9, 4))
    order = ['test_1m', 'test_60m', 'test_1B', 'est_10b', 'est_70b']
    z = f[f.comparison.eq('frozen_prediction_vs_scale_observed') | f.comparison.eq('estimated_vs_frozen_1m')].set_index('scale')
    for i, k in enumerate(order):
        if k not in z.index:
            continue
        r = z.loc[k]
        estimated = k.startswith('est_')
        ax.scatter(
            i,
            r.macro_spearman,
            s=55,
            marker='D' if estimated else 'o',
            facecolors='none' if estimated else '#376996',
            edgecolors='#B24A3A' if estimated else '#376996',
            label='Estimated Loss' if estimated and i == 3 else 'Observed Loss' if not estimated and i == 0 else None,
        )
        ax.text(i, r.macro_spearman + 0.04, f'{r.macro_spearman:.3f}', ha='center', fontsize=8)
    ax.axhline(0, color='#555555', lw=1)
    ax.set_xticks(range(len(order)), order)
    ax.set_ylabel('Macro rank Spearman')
    ax.set_title('Frozen 1M ordering transfer; est scales are model-generated loss stress tests')
    ax.legend()
    save(fig, 'cross_scale_rank_transfer')
    ef = pd.read_csv(outdir() / 'tables' / 'exact_replacement_effects.csv')
    z = ef[ef.target.eq('equal_weight_13_target_mean')].pivot(
        index='destination_i',
        columns='source_j',
        values='delta_0.01_mean_loss_change',
    ).reindex(index=MIX_NAMES, columns=MIX_NAMES)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(
        z.to_numpy(),
        cmap='coolwarm',
        vmin=-np.nanmax(np.abs(z.to_numpy())),
        vmax=np.nanmax(np.abs(z.to_numpy())),
    )
    ax.set_xticks(range(17), MIX_NAMES, rotation=70, ha='right', fontsize=7)
    ax.set_yticks(range(17), MIX_NAMES, fontsize=7)
    ax.set_xlabel('Share removed from j')
    ax.set_ylabel('Share added to i')
    ax.set_title('Exact 1 percentage-point simplex substitution: macro Loss change')
    fig.colorbar(im, ax=ax, label='Predicted change (negative = lower Loss)')
    save(fig, 'mixture_17x17_replacement_effects')
    qmix = pd.read_parquet(outdir() / 'intermediate' / 'qmix_all_recipes.parquet')
    cov = qmix.groupby(['split', 'scale'], sort=False)[['known_mapping_mass', 'unknown_mass']].mean().reset_index()
    labels = cov['split'] + '_' + cov['scale']
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(labels, cov.known_mapping_mass, label='Mapped share (assumed)')
    ax.bar(labels, cov.unknown_mass, bottom=cov.known_mapping_mass, label='Unmapped share')
    ax.set_ylim(0, 1)
    ax.set_ylabel('Mean mixture share within each dataset')
    ax.set_title('Name-aligned quality mapping coverage by dataset')
    ax.tick_params(axis='x', rotation=30)
    ax.legend()
    save(fig, 'mapping_coverage')
    sen = pd.read_csv(outdir() / 'tables' / 'quality_sensitivity.csv').sort_values('Q_max_abs_change').tail(15)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(sen.sensitivity, sen.Q_max_abs_change, color='#376996')
    ax.set_xlabel('Maximum absolute Q change')
    ax.set_title('Prespecified one-at-a-time quality sensitivity variants')
    save(fig, 'quality_sensitivity_max_change')
    chart_map = '# Chart map\n\n| Figure | Question / form | Fields and grain | Supported reading | QA / palette |\n|---|---|---|---|---|\n| quality_Q_domain_distributions | Domain spread; box plot | Q per unique document / quality domain | Compare medians and spread of base Q | Explicit blue-root boxes; n labels |\n| quality_five_group_domain_heatmap | Domain × semantic group; heatmap | Five base-Q subscore means / 7 domains | Fixed equal-weight semantic group profile | Sequential viridis, 0–1 scale |\n| quality_redundancy_by_group | Within-group dependence; small-multiple matrices | A1 domain-mean Spearman | Correlations drive the prespecified clustering | Diverging coolwarm, −1 to 1 |\n| dsir_length_adjustment | Length adjustment; lines | Global vs conditional CDF by frozen length bin | Compare the mandated same-length transformation | Blue/gold lines and distinct markers |\n| quality_conflict_diagnostics | Conflict intensity and classes; histogram + stacked bars | Resolved J/domain P95 and A/B/C/D rates | Show high-conflict threshold and single-label classification | Red threshold, class colors |\n| quality_conflict_Q_to_Qstar | Resolution effect; signed bars | Mean Q*−Q by domain and class | Show score changes after differentiated resolution | Zero reference line, sign/color |\n| mixture_A6_macro_observed_predicted | Holdout calibration; scatter | A6 recipe macro observed/predicted Loss | Show 1M same-scale agreement | Blue points, neutral identity line |\n| cross_scale_rank_transfer | Ranking transfer; dot plot | Macro rank Spearman by scale | 1M/60M/1B observed; 10B/70B estimated | Estimated scales open red diamonds |\n| mixture_17x17_replacement_effects | Domain substitution; heatmap | Exact 1pp i←j effect on A4 bases | Negative values reduce predicted Loss | Signed diverging map centered at zero |\n| mapping_coverage | Known/unknown mass; stacked bars | Mean recipe share within each dataset (name-aligned) | 6 assumed mappings; 11 domains stay unknown | Blue known / neutral unknown |\n| quality_sensitivity_max_change | Sensitivity comparison; horizontal bars | Top 15 one-at-a-time Q maximum changes | Compare tested assumptions, not confidence | Blue root, sorted by magnitude |\n\nAll figures export as PNG and PDF.\n'
    (outdir() / 'figures' / 'chart_map.md').write_text(chart_map, encoding='utf-8')
