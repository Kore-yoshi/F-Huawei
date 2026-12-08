from __future__ import annotations
import json
import numpy as np
import pandas as pd
from . import runtime as rt
from scipy.stats import spearmanr
from .common import Q1_FILES, environment, input_paths, source_frame, snapshot_inputs, write_json
from .source_documents import read_all

FILES = {'B1': 'pythia_training_log_existing.csv', 'B2': 'cerebras_training_log.csv', 'B4': 'scaling_baseline.csv', 'B5': 'published_scaling_data.csv', 'B6': 'supplementary_NQ_experiment.csv', 'B7': 'supplementary_NQ_experiment_expanded.csv', 'B8': 'supplementary_NQ_experiment_large.csv', 'B9': 'supplementary_large_models.csv', 'B10': 'supplementary_large_baseline.csv', 'B11': 'open_model_family_metadata.csv', 'B12': 'pythia_checkpoint_index.csv'}

def run() -> dict:
    snapshot_inputs('before')
    read_all()
    environment()
    audit_rows = []
    frames = {}
    for key, filename in FILES.items():
        x = pd.read_csv(rt.BROOT / filename)
        frames[key] = x
        audit_rows.append(dict(id=key, file=filename, rows=len(x), columns=len(x.columns), column_names='|'.join(x.columns), missing_columns='|'.join(x.columns[x.isna().all()].tolist()), repeated_full_rows=int(x.duplicated().sum())))
    traj = []
    for f in sorted((rt.BROOT / 'training_trajectories').glob('*.csv')):
        x = pd.read_csv(f)
        traj.append(x.assign(source_file=str(rt.display_path(f)).replace('\\', '/'), source_row=np.arange(2, len(x) + 2)))
        audit_rows.append(dict(id='B3', file=str(f.relative_to(rt.BROOT)), rows=len(x), columns=5, column_names='|'.join(x.columns), missing_columns='', repeated_full_rows=int(x.duplicated().sum())))
    b3 = pd.concat(traj, ignore_index=True)
    pd.DataFrame(audit_rows).to_csv(rt.OUT / 'audit' / 'schema_audit.csv', index=False)
    b1, b2, b4, b5, b6, b7, b8, b9, b10, b11, b12 = (frames[k] for k in FILES)
    issues = []

    def check(condition: bool, what: str, evidence: str, impact: str):
        if not condition:
            issues.append((what, evidence, impact))
    check(len(b1) == 1176 and b1.N_params_B.nunique() == 8 and b1.groupby('N_params_B').size().eq(147).all(), 'B1 shape', f'rows={len(b1)}, N groups={b1.N_params_B.nunique()}', 'baseline paused')
    check(b1.run_id.is_unique, 'B1 run_id', 'duplicate run_id', 'inspect identity')
    check(len(b2) == 1029, 'B2 size', f'{len(b2)}', 'external validation paused')
    check(len(b3) == 4000 and b3.interpolated.eq(1).all(), 'B3 interpolation', f'rows={len(b3)}, interpolated={b3.interpolated.value_counts().to_dict()}', 'interpolation validation paused')
    check(len(b4) == 57 and b4.family.nunique() == 12, 'B4 structure', f'rows={len(b4)}, families={b4.family.nunique()}', 'cross-family validation paused')
    check(len(b5) == 44 and b5.N_params_B.max() == 540, 'B5 structure', f'rows={len(b5)}, max N={b5.N_params_B.max()}', 'published validation paused')
    check(len(b6) == 360 and b6.groupby(['N_params_B', 'D_tokens_B']).size().eq(8).all(), 'B6 grid', f'rows={len(b6)}', 'quality fit paused')
    key = ['N_params_B', 'D_tokens_B', 'Q_score', 'val_loss']
    matched = b7.merge(b6[key], on=key, how='left', indicator=True)
    old = matched[matched._merge.eq('both')].drop(columns='_merge')
    new = matched[matched._merge.eq('left_only')].drop(columns='_merge')
    check(len(b7) == 450 and len(old) == 360 and (len(new) == 90), 'B7 overlap', f'all={len(b7)}, identical={len(old)}, new={len(new)}', 'B7 only new points may validate')
    pd.DataFrame([{'B6_rows': len(b6), 'B7_rows': len(b7), 'identical_rows': len(old), 'new_rows': len(new), 'new_Q_values': '|'.join(map(str, sorted(new.Q_score.unique())))}]).to_csv(rt.OUT / 'audit' / 'B6_B7_overlap.csv', index=False)
    check(len(b8) == 1704, 'B8 size', f'{len(b8)}', 'quarantine stress paused')
    b8_cor = b8.groupby(['N_params_B', 'D_tokens_B']).apply(lambda x: spearmanr(x.Q_score, x.val_loss).statistic, include_groups=False)
    b6_cor = b6.groupby(['N_params_B', 'D_tokens_B']).apply(lambda x: spearmanr(x.Q_score, x.val_loss).statistic, include_groups=False)
    pd.DataFrame([{'source': 'B6', 'n_groups': len(b6_cor), 'positive': int((b6_cor > 0).sum()), 'negative': int((b6_cor < 0).sum()), 'loss_floor_0_5': int(b6.val_loss.eq(0.5).sum())}, {'source': 'B8', 'n_groups': len(b8_cor), 'positive': int((b8_cor > 0).sum()), 'negative': int((b8_cor < 0).sum()), 'loss_floor_0_5': int(b8.val_loss.eq(0.5).sum())}]).to_csv(rt.OUT / 'audit' / 'B8_direction_conflict.csv', index=False)
    check(len(b8_cor) == 150 and (b8_cor > 0).all() and (b6_cor < 0).all(), 'B8 direction', f'B8 pos={(b8_cor > 0).sum()}/{len(b8_cor)}; B6 neg={(b6_cor < 0).sum()}/{len(b6_cor)}', 'Known conflict; B8 quarantine remains authorized')
    b8_grid = b8.groupby(['N_params_B', 'D_tokens_B']).agg(n_Q=('Q_score', 'size'), Q_min=('Q_score', 'min'), Q_max=('Q_score', 'max'), Q1_present=('Q_score', lambda q: bool(np.isclose(q, 1).any())), data_types=('data_type', lambda z: '|'.join(sorted(set(z))))).reset_index()
    b8_grid['Q_Loss_spearman'] = b8_cor.to_numpy()
    b8_grid.to_csv(rt.OUT / 'audit' / 'B8_grid_completeness.csv', index=False)
    join = b9.merge(b10, left_on='model_name', right_on='family', how='outer', indicator=True, suffixes=('_B9', '_B10'))
    join.to_csv(rt.OUT / 'audit' / 'B9_B10_join.csv', index=False)
    check(len(join) == 132 and join._merge.eq('both').sum() == 128 and (b9.D_tokens_B.eq(0).sum() == 4), 'B9 B10 join', f"matched={join._merge.eq('both').sum()}, B9 D0={b9.D_tokens_B.eq(0).sum()}", 'large estimate check paused')
    cross6 = b6.merge(b8, on=['N_params_B', 'D_tokens_B', 'Q_score'], suffixes=('_B6', '_B8'))
    cross7 = b7.merge(b8, on=['N_params_B', 'D_tokens_B', 'Q_score'], suffixes=('_B7', '_B8'))
    pd.DataFrame([dict(pair='B6_B8', matched_coordinates=len(cross6), identical_Loss=int(np.isclose(cross6.val_loss_B6, cross6.val_loss_B8, atol=0, rtol=0).sum())), dict(pair='B7_B8', matched_coordinates=len(cross7), identical_Loss=int(np.isclose(cross7.val_loss_B7, cross7.val_loss_B8, atol=0, rtol=0).sum()))]).to_csv(rt.OUT / 'audit' / 'B8_coordinate_conflicts.csv', index=False)
    b9_app = b9.groupby('accessibility', dropna=False).agg(n_models=('model_name', 'size'), N_min_B=('N_params_B', 'min'), N_max_B=('N_params_B', 'max')).reset_index()
    b9_app.to_csv(rt.OUT / 'audit' / 'B9_accessibility.csv', index=False)
    positive = b9[b9.N_params_B.gt(0) & b9.D_tokens_B.gt(0) & b9.FLOPs.notna()]
    flops_ratio = positive.FLOPs / (6 * positive.N_params_B * positive.D_tokens_B * 1e+18)
    name_by_N = {0.070542: '70m', 0.162405: '160m', 0.409009: '410m', 1.040867: '1b', 1.416184: '1.4b', 2.782831: '2.8b', 6.86104: '6.9b', 11.965825: '12b'}
    step_rows = []
    for n, size in name_by_N.items():
        actual = set(b1.loc[b1.N_params_B.eq(n), 'steps'])
        indexed = set(b12.loc[b12.model_size.eq(size), 'step'])
        step_rows.append(dict(N_params_B=n, model_size=size, B1_steps=len(actual), B12_index_steps=len(indexed), matched_steps=len(actual & indexed), B1_missing_in_B12=len(actual - indexed), B12_not_in_B1=len(indexed - actual)))
    pd.DataFrame(step_rows).to_csv(rt.OUT / 'audit' / 'B12_checkpoint_reconciliation.csv', index=False)
    check(all((z['B1_missing_in_B12'] == 0 for z in step_rows)), 'B12 checkpoint reconciliation', str(step_rows), 'metadata identity unresolved')
    q1_interface = json.loads((rt.Q1 / Q1_FILES[0]).read_text(encoding='utf8'))
    check(len(q1_interface['input_domains']) == 17 and len(q1_interface['targets']) == 13, 'Q1 interface', '17/13 domain counts invalid', 'bridge paused')
    q1_pair = pd.read_parquet(rt.Q1 / 'intermediate/paired_train_1m.parquet')
    check(len(q1_pair) == 512, 'Q1 training recipes', f'{len(q1_pair)}', 'hull effects paused')
    qd = pd.read_csv(rt.Q1 / 'tables/quality_domains.csv')
    mapping = pd.read_csv(rt.Q1 / 'tables/mapping_assumptions.csv')
    check(len(qd.query("stratum=='joint_unique'")) == 7 and len(mapping) == 17, 'Q1 mapping', f"""quality domains={len(qd.query('stratum=="joint_unique"'))}, mappings={len(mapping)}""", 'bridge paused')
    checks = {'B1_unique_run_ids': bool(b1.run_id.is_unique), 'B1_N_groups': int(b1.N_params_B.nunique()), 'B1_checkpoint_rows_per_N': b1.groupby('N_params_B').size().unique().tolist(), 'B1_N_range_B': [float(b1.N_params_B.min()), float(b1.N_params_B.max())], 'B1_D_range_B': [float(b1.D_tokens_B.min()), float(b1.D_tokens_B.max())], 'B1_C_over_6ND_median': float(np.median(b1.C_FLOPs_1e21 / (0.006 * b1.N_params_B * b1.D_tokens_B))), 'B2_all_missing_columns': b2.columns[b2.isna().all()].tolist(), 'B2_duplicate_ND_rows': int(b2.duplicated(['N_params_B', 'D_tokens_B']).sum()), 'B3_rows': len(b3), 'B4_pythia_rows': int(b4.family.str.contains('pythia', case=False).sum()), 'B5_max_N_B': float(b5.N_params_B.max()), 'B7_new_rows': len(new), 'B8_data_type_counts': b8.data_type.value_counts().to_dict(), 'B8_loss_floor_rows': int(b8.val_loss.eq(0.5).sum()), 'B8_ND_group_size_counts': {str(k): int(v) for k, v in b8_grid.n_Q.value_counts().items()}, 'B8_ND_groups_missing_Q1': int((~b8_grid.Q1_present).sum()), 'B9_D0_names': b9.loc[b9.D_tokens_B.eq(0), 'model_name'].tolist(), 'B9_accessibility_counts': b9.accessibility.fillna('NA').value_counts().to_dict(), 'B9_FLOPs_over_6ND_median_where_positive': float(flops_ratio.median()), 'B6_B8_same_coordinate_different_Loss': int(len(cross6)), 'B7_B8_same_coordinate_different_Loss': int(len(cross7)), 'B12_B1_all_steps_found': all((z['B1_missing_in_B12'] == 0 for z in step_rows)), 'B11_error_all_missing': bool(b11.error.isna().all()), 'B12_loss_column': bool('val_loss' in b12)}
    write_json(rt.OUT / 'audit' / 'unit_checks.json', checks)
    pd.DataFrame([{'source': k, 'rows': len(x), 'role': role, 'source_type': typ, 'independently_verified': False} for k, x, role, typ in [('B1', b1, 'main_baseline_fit', 'reported_real'), ('B2', b2, 'external_pressure', 'semi_synthetic'), ('B3', b3, 'trajectory_shape', 'interpolated'), ('B4', b4, 'cross_family_validation', 'reported_real'), ('B5', b5, 'published_validation', 'reported_real'), ('B6', b6, 'quality_fit', 'semi_synthetic'), ('B7', b7, 'new_quality_validation', 'semi_synthetic'), ('B8', b8, 'quarantined_stress', 'semi_synthetic'), ('B9', b9, 'scale_metadata', 'reported_real'), ('B10', b10, 'estimate_consistency', 'estimated'), ('B11', b11, 'metadata_only', 'reported_real'), ('B12', b12, 'metadata_only', 'reported_real')]]).to_csv(rt.OUT / 'audit' / 'source_roles.csv', index=False)
    for k, x, typ, role, g in [('B1', b1, 'reported_real', 'main_baseline_fit', ['N_params_B']), ('B2', b2, 'semi_synthetic', 'external_pressure', ['N_params_B']), ('B4', b4, 'reported_real', 'cross_family_validation', ['family']), ('B5', b5, 'reported_real', 'published_validation', ['family']), ('B6', b6, 'semi_synthetic', 'quality_fit', ['N_params_B', 'D_tokens_B']), ('B8', b8, 'semi_synthetic', 'quarantined_stress', ['N_params_B', 'D_tokens_B'])]:
        stem = {'B1': 'B1_clean', 'B2': 'B2_clean', 'B4': 'B4_clean', 'B5': 'B5_clean', 'B6': 'B6_fit', 'B8': 'B8_quarantined'}[k]
        source_frame(FILES[k], typ, role, g).to_parquet(rt.OUT / 'intermediate' / (stem + '.parquet'), index=False)
    new.to_parquet(rt.OUT / 'intermediate' / 'B7_new_only.parquet', index=False)
    b3.to_parquet(rt.OUT / 'intermediate' / 'B3_interpolated.parquet', index=False)
    discrepancy = '\n'.join((f'- **{w}**: {e}. Impact: {im}.' for w, e, im in issues))
    (rt.OUT / 'audit' / 'data_discrepancies.md').write_text('# Q2 data discrepancies\n\n' + (discrepancy or 'No unexpected core discrepancies. B8 direction conflict is known and quarantined.\n'), encoding='utf8')
    write_json(rt.OUT / 'audit' / 'audit_summary.json', checks | {'unexpected_issues': issues})
    if any(('paused' in x[2] for x in issues)):
        raise RuntimeError(f'Unexpected data discrepancy: {issues}')
    return checks
