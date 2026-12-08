"""Frozen-source validation for section 6.4; no parameter fitting occurs here."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .baseline_model import Baseline
from .common import metrics


ROOT = Path(__file__).resolve().parents[2]
BROOT = ROOT / 'real_attachments' / 'B_scaling_laws'
PROVENANCE = {
    'B1': 'same_source_fit',
    'B2': 'semi_synthetic_out_of_source_stress',
    'B3': 'interpolated_trajectory_shape',
    'B4': 'reported_real_cross_family',
    'B5': 'reported_real_cross_source',
    'B6': 'semi_synthetic_fit_or_structural_holdout',
    'B7_new': 'new_semi_synthetic_validation',
    'B8': 'semi_synthetic_conflict_stress',
    'B10': 'estimated_large_scale_consistency',
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_raw_hash(frozen: Path, path: Path) -> None:
    manifest = json.loads((frozen / 'audit/input_manifest.json').read_text(encoding='utf8'))
    found = [x for x in manifest if Path(x['path']).name == path.name]
    if len(found) != 1 or _sha(path) != found[0]['sha256']:
        raise ValueError(f'Raw B source differs from frozen input manifest: {path}')


def _predict(base: Baseline, kappa: float, x: pd.DataFrame, native_quality: bool) -> np.ndarray:
    n = x.N_params_B.to_numpy(float) * 1e9
    d = x.D_tokens_B.to_numpy(float) * 1e9
    u, v = base.terms(n, d)
    if native_quality:
        q = x.Q_score.to_numpy(float)
        if not np.all(np.isfinite(q) & (q >= 0) & (q <= 1)):
            raise ValueError('Native quality must lie in [0,1]')
        return base.E + (u + v) * (1 + kappa * (1 - q))
    return base.E + u + v


def _metric(x: pd.DataFrame, label: str, evidence: str, api: str) -> dict:
    m = metrics(x.val_loss, x.predicted_loss, label, x.design_group)
    m['n_rows'] = m.pop('n')
    m['n_groups'] = m.pop('n_design_groups')
    m.update(source_type=x.source_type.iloc[0] if len(x) else 'unknown', evidence_level=evidence, api=api)
    return m


def _save(fig, destination: Path, stem: str) -> None:
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(destination / f'{stem}.{ext}', dpi=180)
    plt.close(fig)


def _plots(out: Path, quality: pd.DataFrame, b8: pd.DataFrame, external: pd.DataFrame,
           large: pd.DataFrame) -> None:
    figures = out / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    map_rows = []
    # Every plotted point or line is saved in its identically named table.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for source, g in quality.groupby('series', sort=False):
        if source == 'frozen_prediction':
            ax.plot(g.Q_score, g.val_loss, lw=2, color='black', label=source)
        else:
            ax.scatter(g.Q_score, g.val_loss, s=45, marker='x' if source == 'B7_new' else 'o', label=source)
    ax.set(xlabel='native semi-synthetic Q_B', ylabel='Loss',
           title='B6 fit and B7 new 90: semi-synthetic quality response')
    ax.legend()
    _save(fig, figures, 'B6_B7_quality_response')
    map_rows.append(('B6_B7_quality_response', 'tables/B6_B7_quality_response.csv',
                     'B6 fitted semi-synthetic; B7 new semi-synthetic validation',
                     'One ND cell, B7 excludes 360 rows identical to B6.'))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, (typ, g) in zip(axes, b8.groupby('data_type', sort=True)):
        ax.scatter(g.Q_score, g.val_loss, s=10, alpha=.28, label='observed')
        ax.scatter(g.Q_score, g.predicted_loss, s=10, alpha=.18, label='frozen predicted')
        ax.set(xlabel='original Q_B', title=f'{typ}: conflict stress')
        ax.legend(fontsize=8)
    axes[0].set_ylabel('Loss')
    fig.suptitle('B8 semi-synthetic conflict stress; no Q reversal or kappa tuning')
    _save(fig, figures, 'B8_conflict')
    map_rows.append(('B8_conflict', 'tables/B8_conflict_predictions.csv',
                     'semi-synthetic conflict stress, not validation success',
                     'Calibrated and extrapolated are reported separately; original Q direction retained.'))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7))
    order = ['B2', 'B3', 'B4_Pythia', 'B4_non_Pythia', 'B5']
    samples = [external.loc[external.plot_group.eq(k), 'residual'].dropna().to_numpy() for k in order]
    for label, g in external.groupby('plot_group', sort=False):
        axes[0].scatter(g.val_loss, g.predicted_loss, s=9, alpha=.45, label=label)
    lo = min(external.val_loss.min(), external.predicted_loss.min())
    hi = max(external.val_loss.max(), external.predicted_loss.max())
    axes[0].plot([lo, hi], [lo, hi], 'k--', lw=1)
    axes[0].set(xlabel='source Loss', ylabel='frozen predicted Loss',
                title='B2–B5: predictions')
    axes[0].legend(fontsize=7)
    axes[1].boxplot(samples, labels=order, showfliers=False)
    axes[1].axhline(0, color='gray', lw=1)
    axes[1].set(ylabel='frozen prediction minus source Loss', title='B2–B5: residuals')
    axes[1].tick_params(axis='x', rotation=20)
    fig.suptitle('B2 stress | B3 interpolation | B4/B5 reported real: frozen predictions')
    _save(fig, figures, 'external_residuals')
    map_rows.append(('external_residuals', 'tables/external_residuals.csv',
                     'B2 semi-synthetic stress; B3 interpolation; B4/B5 reported real',
                     'Prediction scatter and residual box plots separate evidence levels and Pythia from non-Pythia.'))

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(large.val_loss, large.predicted_loss, s=13, alpha=.6)
    lo = min(large.val_loss.min(), large.predicted_loss.min())
    hi = max(large.val_loss.max(), large.predicted_loss.max())
    ax.plot([lo, hi], [lo, hi], 'k--', lw=1)
    ax.set(xlabel='B10 estimated Loss', ylabel='frozen B1 predicted Loss',
           title='B9/B10 estimated large-scale consistency (not real validation)')
    _save(fig, figures, 'B9_B10_estimate_consistency')
    map_rows.append(('B9_B10_estimate_consistency', 'tables/B9_B10_estimate_consistency.csv',
                     'estimated large-scale consistency only',
                     'B10 is an estimate table, not independently observed large-model Loss.'))
    pd.DataFrame(map_rows, columns=['figure_stem', 'matching_table', 'evidence_level', 'caption']).to_csv(
        out / 'tables/validation_figure_map.csv', index=False)


def run(frozen: Path, output: Path) -> pd.DataFrame:
    frozen, output = frozen.resolve(), output.resolve()
    if output == frozen or output.is_relative_to(frozen) or frozen.is_relative_to(output):
        raise ValueError('Output must be separate from frozen 6.1/6.2 input')
    for dirname in ('tables', 'intermediate', 'figures', 'reports', 'audit'):
        (output / dirname).mkdir(parents=True, exist_ok=True)
    base_path = frozen / 'models/baseline_parameters.json'
    quality_path = frozen / 'models/quality_parameters.json'
    base = Baseline(**json.loads(base_path.read_text(encoding='utf8'))['parameters'])
    kappa = float(json.loads(quality_path.read_text(encoding='utf8'))['quality_kappa'])
    q1_manifest_path = frozen / 'audit/q1_import_manifest.json'
    provenance = {'frozen_dir': str(frozen), 'baseline_sha256': _sha(base_path),
                  'quality_sha256': _sha(quality_path), 'q1_import_manifest_sha256': _sha(q1_manifest_path),
                  'q1_import_manifest': json.loads(q1_manifest_path.read_text(encoding='utf8')),
                  'model_fitting_performed': False}
    (output / 'audit/validation_frozen_provenance.json').write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf8')
    frames: list[pd.DataFrame] = []
    rows: list[dict] = []

    def read(stem: str) -> pd.DataFrame:
        return pd.read_parquet(frozen / 'intermediate' / f'{stem}.parquet')

    def add(x: pd.DataFrame, dataset: str, *, native: bool = False, label: str | None = None) -> pd.DataFrame:
        z = x.copy().reset_index(drop=True)
        z['predicted_loss'] = _predict(base, kappa, z, native)
        z['dataset'] = dataset
        z['api'] = 'predict_native_quality' if native else 'predict_reference'
        z['residual'] = z.predicted_loss - z.val_loss
        frames.append(z)
        rows.append(_metric(z, label or dataset, PROVENANCE[dataset], z.api.iloc[0]))
        return z

    b1 = add(read('B1_clean'), 'B1', label='B1_full_fit')
    b2 = add(read('B2_clean'), 'B2')
    b3raw = read('B3_interpolated')
    b3raw['source_type'] = 'interpolated'
    b3raw['role'] = 'trajectory_shape'
    b3raw['design_group'] = b3raw.source_file
    b3raw['Q_score'] = np.nan
    b3raw['recipe_observed'] = False
    b3 = add(b3raw, 'B3', label='B3_interpolated')
    b4 = add(read('B4_clean'), 'B4')
    b5 = add(read('B5_clean'), 'B5')
    b6 = add(read('B6_fit'), 'B6', native=True, label='B6_full_fit')
    b7raw = read('B7_new_only')
    if len(b7raw) != 90:
        raise ValueError(f'B7 new-only frozen audit has {len(b7raw)} rows, expected 90')
    expanded_path = BROOT / 'supplementary_NQ_experiment_expanded.csv'
    _check_raw_hash(frozen, expanded_path)
    expanded = pd.read_csv(expanded_path)
    key = ['N_params_B', 'D_tokens_B', 'Q_score', 'val_loss']
    b6keys = read('B6_fit')[key].drop_duplicates()
    overlap = expanded.merge(b6keys, on=key, how='inner')
    if len(expanded) != 450 or len(overlap) != 360:
        raise ValueError(f'B7/B6 overlap changed: expanded={len(expanded)}, exact overlap={len(overlap)}')
    tagged = expanded.assign(raw_source_row=np.arange(2, len(expanded) + 2)).merge(
        b6keys, on=key, how='left', indicator=True)
    new = tagged.loc[tagged._merge.eq('left_only'), key + ['raw_source_row']]
    if len(new) != 90:
        raise ValueError('B7 raw exact-match subtraction did not produce 90 rows')
    pd.testing.assert_frame_equal(
        new[key].sort_values(key).reset_index(drop=True),
        b7raw[key].sort_values(key).reset_index(drop=True), check_dtype=False)
    b7raw = b7raw.merge(new, on=key, validate='one_to_one')
    b7raw['source_file'] = str(expanded_path.relative_to(ROOT)).replace('\\', '/')
    b7raw['source_row'] = b7raw.pop('raw_source_row')
    b7raw['source_type'] = 'semi_synthetic'
    b7raw['role'] = 'new_quality_validation'
    b7raw['design_group'] = b7raw[['N_params_B', 'D_tokens_B']].astype(str).agg('|'.join, axis=1)
    b7raw['recipe_observed'] = False
    b7 = add(b7raw, 'B7_new', native=True, label='B7_90_new_only')
    b8 = add(read('B8_quarantined'), 'B8', native=True, label='B8_conflict_stress')

    for dataset, x, col in [('B3', b3, 'source_file'), ('B4', b4, 'family'),
                            ('B5', b5, 'family'), ('B5', b5, 'source'),
                            ('B8', b8, 'data_type')]:
        for value, g in x.groupby(col, sort=True):
            label = f'{dataset}_{col}_{value}' if dataset != 'B8' else f'B8_{value}_stress'
            rows.append(_metric(g, label, PROVENANCE[dataset], g.api.iloc[0]))
    for label, mask in [('B4_Pythia', b4.family.str.contains('pythia', case=False)),
                        ('B4_non_Pythia', ~b4.family.str.contains('pythia', case=False))]:
        rows.append(_metric(b4.loc[mask], label, PROVENANCE['B4'], 'predict_reference'))
    anchor = b6.loc[b6.Q_score.eq(1)]
    rows.append(_metric(anchor, 'B6_QB_1_anchor', PROVENANCE['B6'], 'predict_native_quality'))
    agg = b2.groupby(['N_params_B', 'D_tokens_B'], as_index=False).agg(
        val_loss=('val_loss', 'mean'), design_group=('design_group', 'first'), source_type=('source_type', 'first'))
    agg['predicted_loss'] = _predict(base, kappa, agg, False)
    rows.append(_metric(agg, 'B2_ND_terminal_mean_sensitivity', PROVENANCE['B2'], 'predict_reference'))

    # The B6 holdouts were computed and frozen in 6.2, with whole ND cells kept together.
    quality_cv = pd.read_csv(frozen / 'tables/quality_model_comparison.csv')
    leave = pd.read_csv(frozen / 'tables/quality_leave_N_D.csv')
    holdouts = pd.concat([quality_cv.loc[quality_cv.label.eq('B6_groupCV_shared')], leave], ignore_index=True)
    for z in holdouts.to_dict('records'):
        rows.append({'label': z['label'], 'n_rows': z['n'], 'n_groups': z['n_design_groups'],
                     'mae': z['mae'], 'rmse': z['rmse'], 'r2': z['r2'],
                     'spearman': z['spearman'], 'kendall': z['kendall'], 'bias': z['bias'],
                     'status': z['status'], 'source_type': 'semi_synthetic',
                     'evidence_level': 'semi_synthetic_structural_holdout',
                     'api': 'refit_kappa_within_frozen_B6_holdout'})

    b9_path = BROOT / 'supplementary_large_models.csv'
    b10_path = BROOT / 'supplementary_large_baseline.csv'
    for path in (b9_path, b10_path):
        _check_raw_hash(frozen, path)
    b9, b10 = pd.read_csv(b9_path), pd.read_csv(b10_path)
    d0 = b9.loc[b9.D_tokens_B.le(0)].copy()
    d0['exclusion_reason'] = 'D_zero_invalid_for_power_law'
    d0.to_csv(output / 'tables/B9_D0_exclusions.csv', index=False)
    joined = b10.merge(b9, left_on='family', right_on='model_name', how='left', validate='one_to_one',
                       suffixes=('_B10', '_B9'), indicator=True)
    if (joined._merge.ne('both').any() or
        not np.allclose(joined.N_params_B_B10, joined.N_params_B_B9) or
        not np.allclose(joined.D_tokens_B_B10, joined.D_tokens_B_B9)):
        raise ValueError('B9/B10 names or N,D disagree; one-to-one estimate comparison invalid')
    valid = joined.loc[joined.D_tokens_B_B10.gt(0)].copy().reset_index(drop=True)
    valid['predicted_loss'] = base.predict_reference(valid.N_params_B_B10.to_numpy(float) * 1e9,
                                                     valid.D_tokens_B_B10.to_numpy(float) * 1e9)
    valid['residual'] = valid.predicted_loss - valid.val_loss
    valid['design_group'] = valid.family
    valid['source_type'] = 'estimated'
    valid['api'] = 'predict_reference'
    rows.append(_metric(valid, 'B10_estimate_consistency', PROVENANCE['B10'], 'predict_reference'))
    valid.to_csv(output / 'tables/B9_B10_estimate_consistency.csv', index=False)
    b10frame = valid.rename(columns={'N_params_B_B10': 'N_params_B', 'D_tokens_B_B10': 'D_tokens_B'}).copy()
    b10frame['dataset'] = 'B10'
    b10frame['role'] = 'estimate_consistency'
    b10frame['Q_score'] = np.nan
    b10frame['source_file'] = str(b10_path.relative_to(ROOT)).replace('\\', '/')
    frames.append(b10frame)

    prediction_columns = ['source_file', 'source_row', 'source_type', 'role', 'design_group',
                          'dataset', 'api', 'N_params_B', 'D_tokens_B', 'Q_score',
                          'val_loss', 'predicted_loss', 'residual', 'recipe_observed',
                          'family', 'source', 'data_type']
    predictions = pd.concat([z.reindex(columns=prediction_columns) for z in frames],
                            ignore_index=True, sort=False)
    predictions.to_parquet(output / 'intermediate/source_predictions.parquet', index=False)
    metric_table = pd.DataFrame(rows)
    first = ['label', 'source_type', 'evidence_level', 'api', 'n_rows', 'n_groups',
             'mae', 'rmse', 'r2', 'spearman', 'kendall', 'bias', 'status']
    metric_table = metric_table[first + [c for c in metric_table if c not in first]]
    metric_table.to_csv(output / 'tables/source_validation_metrics.csv', index=False)

    # B8 direction is checked independently within every native ND design cell.
    slopes = []
    for (typ, n, d), g in b8.groupby(['data_type', 'N_params_B', 'D_tokens_B']):
        rho = float(spearmanr(g.Q_score, g.val_loss).statistic) if g.Q_score.nunique() > 1 else np.nan
        slopes.append({'data_type': typ, 'N_params_B': n, 'D_tokens_B': d,
                       'n_rows': len(g), 'spearman_Q_vs_observed_Loss': rho,
                       'direction': 'positive' if rho > 0 else 'negative' if rho < 0 else 'flat_or_unknown'})
    pd.DataFrame(slopes).to_csv(output / 'tables/B8_quality_direction_by_ND.csv', index=False)
    b8.to_csv(output / 'tables/B8_conflict_predictions.csv', index=False)

    nd = b6[['N_params_B', 'D_tokens_B']].drop_duplicates().iloc[len(b6[['N_params_B', 'D_tokens_B']].drop_duplicates()) // 2]
    select = lambda x: x.loc[x.N_params_B.eq(nd.N_params_B) & x.D_tokens_B.eq(nd.D_tokens_B)]
    qgrid = np.linspace(0, 1, 101)
    curve = pd.DataFrame({'N_params_B': nd.N_params_B, 'D_tokens_B': nd.D_tokens_B,
                          'Q_score': qgrid, 'val_loss': base.predict_reference(nd.N_params_B * 1e9, nd.D_tokens_B * 1e9) +
                          (sum(base.terms(nd.N_params_B * 1e9, nd.D_tokens_B * 1e9))) * kappa * (1 - qgrid),
                          'series': 'frozen_prediction'})
    quality_plot = pd.concat([select(b6).assign(series='B6_fit'),
                              select(b7).assign(series='B7_new'), curve], ignore_index=True, sort=False)
    quality_plot.to_csv(output / 'tables/B6_B7_quality_response.csv', index=False)
    external = pd.concat([b2, b3, b4, b5], ignore_index=True, sort=False)
    external['plot_group'] = external.dataset
    m = external.dataset.eq('B4')
    external.loc[m, 'plot_group'] = np.where(external.loc[m, 'family'].str.contains('pythia', case=False),
                                              'B4_Pythia', 'B4_non_Pythia')
    external.to_csv(output / 'tables/external_residuals.csv', index=False)
    _plots(output, quality_plot, b8, external, valid)

    def metric(label: str) -> dict:
        return metric_table.loc[metric_table.label.eq(label)].iloc[0].to_dict()
    focus = ['B7_90_new_only', 'B6_groupCV_shared', 'B2', 'B3_interpolated',
             'B4_Pythia', 'B4_non_Pythia', 'B5', 'B8_calibrated_stress',
             'B8_extrapolated_stress', 'B10_estimate_consistency']
    lines = ['# 6.4 来源验证与适用范围（冻结预测）', '',
             '本节只读取 6.1/6.2 冻结的 B1 参数、B6 质量系数和已处理数据。所有外部表只作预测，未调参。', '',
             '| 检验 | 证据等级 | n / 组 | RMSE | 预测 R² | Spearman | bias |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for label in focus:
        z = metric(label)
        lines.append(f"| {label} | {z['evidence_level']} | {int(z['n_rows'])} / {int(z['n_groups'])} | "
                     f"{z['rmse']:.5f} | {z['r2']:.5f} | {z['spearman']:.5f} | {z['bias']:.5f} |")
    positive = sum(x['direction'] == 'positive' for x in slopes)
    lines += ['', '## 解释边界', '',
              f'- B7 的 450 行中，360 行与 B6 在 N,D,Q,Loss 上完全重复；仅新增 90 行进入验证。B7 是同一半合成生成体系的新增点。',
              '- B6 grouped CV 与 leave-N/leave-D 直接引用冻结 6.2 留出结果，按整个 N-D 单元划分。',
              '- B2 是半合成族外压力测试；B3 仅检验插值轨迹形状；B4/B5 才是报告型真实来源的条件迁移。',
              f'- B8 保持原 Q 方向：{positive}/{len(slopes)} 个 N-D 组观测 Q 与 Loss 呈正相关；B6 冻结质量模型的方向为负。按 calibrated/extrapolated 分层压力测试，不反向调 κ。',
              f'- B9 中 {len(d0)} 条 D=0 留在排除审计；B10 的 {len(valid)} 条是估算 Loss 一致性，不能称作真实大模型独立验证。',
              '- B4/B5 的绝对 Loss 偏差可能包含 tokenizer、验证集、架构与文献口径差异；不能直接归因于数据质量。',
              '', '## 图表对应', '',
              '- `B6_B7_quality_response` ↔ `tables/B6_B7_quality_response.csv`',
              '- `B8_conflict` ↔ `tables/B8_conflict_predictions.csv`',
              '- `external_residuals` ↔ `tables/external_residuals.csv`',
              '- `B9_B10_estimate_consistency` ↔ `tables/B9_B10_estimate_consistency.csv`',
              '', '逐图证据等级和说明见 `tables/validation_figure_map.csv`；全部指标见 `tables/source_validation_metrics.csv`。', '']
    (output / 'reports/6.4_来源验证说明.md').write_text('\n'.join(lines), encoding='utf8')
    return metric_table
