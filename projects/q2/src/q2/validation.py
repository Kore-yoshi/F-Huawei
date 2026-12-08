from __future__ import annotations
import json
import numpy as np
import pandas as pd
from . import runtime as rt
from .common import metrics
from .joint_model import JointModel

def run(model: JointModel):
    tables = []
    summary = []
    b1 = pd.read_parquet(rt.OUT / 'intermediate' / 'B1_clean.parquet')
    b1pred = model.predict_reference(b1.N_params_B.to_numpy() * 1000000000.0, b1.D_tokens_B.to_numpy() * 1000000000.0)
    b1z = b1[['source_file', 'source_row', 'source_type', 'role', 'design_group', 'N_params_B', 'D_tokens_B', 'Q_score', 'val_loss']].copy()
    b1z['predicted_loss'] = b1pred
    b1z['dataset'] = 'B1'
    b1z['api'] = 'predict_reference'
    tables.append(b1z)
    summary.append(metrics(b1.val_loss, b1pred, 'B1_full_fit', b1.design_group) | {'source_type': 'reported_real', 'api': 'predict_reference'})
    for source, stem, typ in [('B2', 'B2_clean', 'semi_synthetic'), ('B4', 'B4_clean', 'reported_real'), ('B5', 'B5_clean', 'reported_real'), ('B6', 'B6_fit', 'semi_synthetic'), ('B8', 'B8_quarantined', 'semi_synthetic')]:
        x = pd.read_parquet(rt.OUT / 'intermediate' / (stem + '.parquet'))
        if source in ['B6', 'B8']:
            yp = model.predict_native_quality(x.N_params_B.to_numpy() * 1000000000.0, x.D_tokens_B.to_numpy() * 1000000000.0, x.Q_score)
            api = 'predict_native_quality'
        else:
            yp = model.predict_reference(x.N_params_B.to_numpy() * 1000000000.0, x.D_tokens_B.to_numpy() * 1000000000.0)
            api = 'predict_reference'
        z = x[['source_file', 'source_row', 'source_type', 'role', 'design_group', 'N_params_B', 'D_tokens_B', 'Q_score', 'val_loss']].copy()
        z['predicted_loss'] = yp
        z['dataset'] = source
        z['api'] = api
        tables.append(z)
        summary.append(metrics(x.val_loss, yp, source, x.design_group) | {'source_type': typ, 'api': api})
        if source == 'B4':
            for label, mask in [('B4_Pythia', x.family.str.contains('pythia', case=False)), ('B4_non_Pythia', ~x.family.str.contains('pythia', case=False))]:
                summary.append(metrics(x.loc[mask, 'val_loss'], yp[mask], label, x.loc[mask, 'design_group']) | {'source_type': typ, 'api': api})
            for family, g in x.groupby('family'):
                ix = g.index.to_numpy()
                summary.append(metrics(g.val_loss, yp[ix], f'B4_family_{family}', g.design_group) | {'source_type': typ, 'api': api})
        if source == 'B5':
            for col in ['family', 'source']:
                for label, g in x.groupby(col):
                    ix = g.index.to_numpy()
                    summary.append(metrics(g.val_loss, yp[ix], f'B5_{col}_{label}', g.design_group) | {'source_type': typ, 'api': api})
        if source == 'B8':
            for label, g in x.groupby('data_type'):
                ix = g.index.to_numpy()
                summary.append(metrics(g.val_loss, yp[ix], f'B8_{label}_stress', g.design_group) | {'source_type': typ, 'api': api})
        if source == 'B6':
            anchor = x.Q_score.eq(1)
            summary.append(metrics(x.loc[anchor, 'val_loss'], yp[anchor], 'B6_QB_1_anchor', x.loc[anchor, 'design_group']) | {'source_type': typ, 'api': api})
    b3 = pd.read_parquet(rt.OUT / 'intermediate' / 'B3_interpolated.parquet')
    yp = model.predict_reference(b3.N_params_B.to_numpy() * 1000000000.0, b3.D_tokens_B.to_numpy() * 1000000000.0)
    summary.append(metrics(b3.val_loss, yp, 'B3_interpolated', b3.source_file) | {'source_type': 'interpolated', 'api': 'predict_reference'})
    z = b3[['source_file', 'source_row', 'N_params_B', 'D_tokens_B', 'val_loss']].copy()
    z['Q_score'] = np.nan
    z['recipe_observed'] = False
    z['predicted_loss'] = yp
    z['dataset'] = 'B3'
    z['api'] = 'predict_reference'
    z['source_type'] = 'interpolated'
    z['role'] = 'trajectory_shape'
    z['design_group'] = z.source_file
    tables.append(z)
    for name, g in b3.groupby('source_file'):
        ix = g.index.to_numpy()
        summary.append(metrics(g.val_loss, yp[ix], f'B3_{name}', g.source_file) | {'source_type': 'interpolated', 'api': 'predict_reference'})
    b7 = pd.read_parquet(rt.OUT / 'intermediate' / 'B7_new_only.parquet')
    yp = model.predict_native_quality(b7.N_params_B.to_numpy() * 1000000000.0, b7.D_tokens_B.to_numpy() * 1000000000.0, b7.Q_score)
    groups = b7[['N_params_B', 'D_tokens_B']].astype(str).agg('|'.join, axis=1)
    summary.append(metrics(b7.val_loss, yp, 'B7_90_new_only', groups) | {'source_type': 'semi_synthetic', 'api': 'predict_native_quality'})
    z = b7[['N_params_B', 'D_tokens_B', 'Q_score', 'val_loss']].copy()
    z['source_file'] = 'real_attachments/B_scaling_laws/supplementary_NQ_experiment_expanded.csv'
    z['source_row'] = b7.index.to_numpy() + 2
    z['source_type'] = 'semi_synthetic'
    z['role'] = 'new_quality_validation'
    z['design_group'] = groups
    z['recipe_observed'] = False
    z['predicted_loss'] = yp
    z['dataset'] = 'B7_new'
    z['api'] = 'predict_native_quality'
    tables.append(z)
    b2 = pd.read_parquet(rt.OUT / 'intermediate' / 'B2_clean.parquet')
    agg = b2.groupby(['N_params_B', 'D_tokens_B'], as_index=False).val_loss.mean()
    yp = model.predict_reference(agg.N_params_B.to_numpy() * 1000000000.0, agg.D_tokens_B.to_numpy() * 1000000000.0)
    agg_group = agg[['N_params_B', 'D_tokens_B']].astype(str).agg('|'.join, axis=1)
    summary.append(metrics(agg.val_loss, yp, 'B2_ND_terminal_mean_sensitivity', agg_group) | {'source_type': 'semi_synthetic', 'api': 'predict_reference'})
    b9 = pd.read_csv(rt.BROOT / 'supplementary_large_models.csv')
    b10 = pd.read_csv(rt.BROOT / 'supplementary_large_baseline.csv')
    join = b10.merge(b9, left_on='family', right_on='model_name', how='left', validate='one_to_one', suffixes=('_B10', '_B9'))
    assert len(join) == 128 and join.N_params_B_B9.notna().all() and np.allclose(join.N_params_B_B10, join.N_params_B_B9)
    assert np.allclose(join.D_tokens_B_B10, join.D_tokens_B_B9) and join.D_tokens_B_B10.gt(0).all()
    yp = model.predict_reference(join.N_params_B_B10.to_numpy() * 1000000000.0, join.D_tokens_B_B10.to_numpy() * 1000000000.0)
    summary.append(metrics(join.val_loss, yp, 'B10_estimate_consistency', join.family) | {'source_type': 'estimated', 'api': 'predict_reference'})
    large = join[['family', 'model_name', 'N_params_B_B10', 'D_tokens_B_B10', 'val_loss', 'accessibility', 'organization', 'FLOPs']].copy()
    large['predicted_loss'] = yp
    large['residual'] = yp - large.val_loss
    large.to_csv(rt.OUT / 'tables' / 'B9_B10_estimate_consistency.csv', index=False)
    z = join[['family', 'N_params_B_B10', 'D_tokens_B_B10', 'val_loss']].copy()
    z.columns = ['design_group', 'N_params_B', 'D_tokens_B', 'val_loss']
    z['source_file'] = 'real_attachments/B_scaling_laws/supplementary_large_baseline.csv'
    z['source_row'] = np.arange(2, len(z) + 2)
    z['source_type'] = 'estimated'
    z['role'] = 'estimate_consistency'
    z['Q_score'] = np.nan
    z['recipe_observed'] = False
    z['predicted_loss'] = yp
    z['dataset'] = 'B10'
    z['api'] = 'predict_reference'
    tables.append(z)
    pd.concat(tables, ignore_index=True).to_parquet(rt.OUT / 'intermediate' / 'source_predictions.parquet', index=False)
    pd.DataFrame(summary).to_csv(rt.OUT / 'tables' / 'source_validation_metrics.csv', index=False)
    return pd.DataFrame(summary)
