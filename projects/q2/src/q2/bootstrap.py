from __future__ import annotations
import json
import numpy as np
import pandas as pd
from . import runtime as rt
from .common import write_json
from .baseline_fit import fit_baseline
from .quality_fit import fit_quality
from .joint_model import JointModel

def run_bootstrap(model: JointModel, n_reps=300):
    b1 = pd.read_parquet(rt.OUT / 'intermediate' / 'B1_clean.parquet')
    b6 = pd.read_parquet(rt.OUT / 'intermediate' / 'B6_fit.parquet')
    bridge = model.bridge
    q1 = np.load(rt.Q1 / 'models/fixed_hyperparameter_model_bootstrap300.npz')
    assert q1['beta'].shape[0] >= n_reps
    rng = np.random.default_rng(rt.SEED)
    ns = np.array(sorted(b1.N_params_B.unique()))
    nd = b6[['N_params_B', 'D_tokens_B']].drop_duplicates().to_numpy()
    p_other = bridge.train_p[int(np.argmin([bridge.F(p) for p in bridge.train_p]))]
    q_other = bridge.q0(p_other) + 0.1
    q_pref = bridge.q0(bridge.pref) + 0.1
    reps = []
    errors = []
    for rep in range(n_reps):
        sampled_N = rng.choice(ns, size=len(ns), replace=True)
        sampled_nd = rng.integers(0, len(nd), size=len(nd))
        if len(np.unique(sampled_N)) < 3:
            errors.append(dict(replicate=rep, status='fewer_than_3_distinct_N', distinct_N=len(np.unique(sampled_N))))
            continue
        data = pd.concat([b1[b1.N_params_B.eq(x)] for x in sampled_N], ignore_index=True)
        quality_data = pd.concat([b6[b6.N_params_B.eq(nd[i, 0]) & b6.D_tokens_B.eq(nd[i, 1])] for i in sampled_nd], ignore_index=True)
        try:
            base, trials = fit_baseline(data)
            if min((t['jacobian_singular_values'][-1] for t in trials if t['success'])) < 1e-08:
                errors.append(dict(replicate=rep, status='near_singular_jacobian', distinct_N=len(np.unique(sampled_N))))
                continue
            kap, meta = fit_quality(quality_data, base, 'shared')
            kap = float(kap[0])
            if not meta['success']:
                raise RuntimeError('quality refit failed')
            beta = q1['beta'][rep]
            a = q1['a'][rep]
            gamma = q1['gamma'][rep]
            fref = bridge.F(bridge.pref, beta, a, gamma)
            fother = bridge.F(p_other, beta, a, gamma)
            m_other = np.exp(np.log(fother / fref))
            u, v = base.terms(1000000000.0, 100000000000.0)
            u = float(u)
            v = float(v)
            h = lambda z: 1 + kap * (1 - z)
            ypref = base.E + h(q_pref) / h(bridge.q0(bridge.pref)) * (u + v)
            yother = base.E + h(q_other) / h(bridge.q0(p_other)) * (u + v * m_other)
            reps.append(dict(replicate=rep, E=base.E, A=base.A, B=base.B, alpha=base.alpha, beta=base.beta, quality_kappa=kap, F_ref=fref, F_other=fother, M_other=m_other, joint_loss_pref=ypref, joint_loss_other=yother, distinct_N=len(np.unique(sampled_N)), distinct_ND=len(np.unique(sampled_nd)), source='B1_N_cluster+B6_ND_cluster+Q1_fixed_hyperparameter_draw'))
        except Exception as exc:
            errors.append(dict(replicate=rep, status=type(exc).__name__ + ':' + str(exc), distinct_N=len(np.unique(sampled_N))))
    z = pd.DataFrame(reps)
    pd.DataFrame(errors, columns=['replicate', 'status', 'distinct_N']).to_csv(rt.OUT / 'tables' / 'bootstrap_failures.csv', index=False)
    if z.empty:
        raise RuntimeError('all 300 bootstrap draws failed')
    z.to_csv(rt.OUT / 'tables' / 'bootstrap_replicates.csv', index=False)
    np.savez_compressed(rt.OUT / 'models' / 'bootstrap_parameters.npz', replicate=z.replicate.to_numpy(int), baseline_parameters=z[['E', 'A', 'B', 'alpha', 'beta']].to_numpy(), quality_kappa=z.quality_kappa.to_numpy(), F_ref=z.F_ref.to_numpy(), F_other=z.F_other.to_numpy(), M_other=z.M_other.to_numpy(), joint_loss_pref=z.joint_loss_pref.to_numpy(), joint_loss_other=z.joint_loss_other.to_numpy())
    summary = []
    for col in ['E', 'A', 'B', 'alpha', 'beta', 'quality_kappa', 'F_ref', 'M_other', 'joint_loss_pref', 'joint_loss_other']:
        values = z[col].to_numpy(float)
        summary.append(dict(parameter=col, point_estimate=getattr(model.base, col) if hasattr(model.base, col) else model.quality_kappa if col == 'quality_kappa' else np.nan, bootstrap_mean=float(values.mean()), ci_low=float(np.quantile(values, 0.025)), ci_high=float(np.quantile(values, 0.975)), valid_replicates=len(values), requested_replicates=n_reps, interval_type='conditional_cluster_parameter_bootstrap'))
    pd.DataFrame(summary).to_csv(rt.OUT / 'tables' / 'parameter_estimates.csv', index=False)
    z[['E', 'A', 'B', 'alpha', 'beta', 'quality_kappa']].corr().to_csv(rt.OUT / 'tables' / 'parameter_bootstrap_correlation.csv')
    base_pred = model.predict_reference(b1.N_params_B.to_numpy() * 1000000000.0, b1.D_tokens_B.to_numpy() * 1000000000.0)
    resid = b1.val_loss.to_numpy() - base_pred
    ref_point = float(model.predict_reference(1000000000.0, 100000000000.0))
    obs = ref_point + rng.choice(resid, size=10000, replace=True)
    pd.DataFrame([dict(source='B1_same_source_empirical_residual', N_B=1, D_B=100, point_prediction=ref_point, prediction_interval_low=np.quantile(obs, 0.025), prediction_interval_high=np.quantile(obs, 0.975), interval_type='in_source_observation_prediction_not_cross_family')]).to_csv(rt.OUT / 'tables' / 'observation_prediction_interval.csv', index=False)
    write_json(rt.OUT / 'models' / 'bootstrap_status.json', {'requested': n_reps, 'valid': len(z), 'failed': len(errors), 'failure_breakdown': pd.Series([x['status'] for x in errors]).value_counts().to_dict()})
    return z
