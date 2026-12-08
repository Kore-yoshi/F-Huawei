"""6.4 uncertainty runs against the frozen 6.1/6.2 model.

The archived Q1 coefficient draws are admitted only after the independent
per-replicate equivalence audit has verified them against current Q1 outputs.
Structural bridge scenarios are never labelled as statistical intervals.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from . import runtime as rt
from .baseline_fit import HIGH, LOW, STARTS, baseline_array, baseline_design, baseline_jac, fit_baseline
from .baseline_model import Baseline
from .bridge_model import Q1Bridge
from .joint_model import JointModel, MAIN_SCENARIO
from .quality_fit import fit_quality

PARAMETERS = ['E', 'A', 'B', 'alpha', 'beta', 'quality_kappa']
METRICS = ['F_ref', 'M_other', 'joint_loss_pref', 'joint_loss_other']


def _hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def _dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def _check_inputs(root: Path, frozen: Path, output: Path):
    contract = _json(output.parent / 'audit/frozen_input_contract.json')
    audit = _json(output.parent / 'audit/q1_bootstrap_equivalence.json')
    if contract['q1_conflict_source_coverage'] != 0.8:
        raise RuntimeError('Current Q1 conflict threshold is not the formal 80% setting')
    if audit.get('status') != 'verified_current_equivalent' or audit.get('matching_replicates_at_absolute_tolerance_1e_minus_10') != 300:
        raise RuntimeError('Q1 coefficient draw equivalence audit is incomplete')
    required = [frozen / 'models/baseline_parameters.json', frozen / 'models/quality_parameters.json',
                frozen / 'intermediate/B1_clean.parquet', frozen / 'intermediate/B6_fit.parquet',
                frozen / 'tables/bridge_scenario_grid.csv', frozen / 'audit/q1_import_manifest.json']
    listed = {Path(x['path']).resolve(): x['sha256'] for x in contract['frozen_files']}
    for path in required:
        if not path.is_file() or listed.get(path.resolve()) != _hash(path):
            raise RuntimeError(f'Frozen input missing or SHA-256 changed: {path}')
    q1 = root / 'imports/Q1-current'
    for item in _json(frozen / 'audit/q1_import_manifest.json'):
        path = root / item['path']
        if not path.is_file() or _hash(path) != item['sha256']:
            raise RuntimeError(f'Q1 frozen bridge input missing or SHA-256 changed: {path}')
        required.append(path)
    interface = q1 / 'models/q2_named_interface.json'
    draw = root / 'imports/Q1-v2.1/models/fixed_hyperparameter_model_bootstrap300.npz'
    if _hash(interface) != contract['q1_interface_sha256']:
        raise RuntimeError('Q1 current interface changed')
    relative_draw = draw.relative_to(root).as_posix()
    expected_draw_hash = audit.get('inputs_sha256_relative', {}).get(relative_draw)
    if expected_draw_hash is None:
        # Allow older audit reports while preferring checkout-independent keys.
        expected_draw_hash = next((value for key, value in audit.get('inputs_sha256', {}).items()
                                   if key.replace('\\', '/').endswith('/' + relative_draw)), None)
    if expected_draw_hash is None or _hash(draw) != expected_draw_hash:
        raise RuntimeError('Audited Q1 coefficient draw file changed')
    rt.Q1 = q1
    rt.ALLOW_Q1_VERSION_CHANGE = True  # Separate current-Q1 hash check above is authoritative here.
    return contract, audit, q1, draw, required


def _frozen_model(frozen: Path) -> JointModel:
    base = Baseline(**_json(frozen / 'models/baseline_parameters.json')['parameters'])
    kappa = float(_json(frozen / 'models/quality_parameters.json')['quality_kappa'])
    return JointModel(base, kappa, Q1Bridge())


def _weighted_baseline(frame: pd.DataFrame, weights: np.ndarray) -> Baseline:
    n, d, y = baseline_design(frame)
    sw = np.sqrt(np.asarray(weights, float))
    fits = []
    for start in STARTS:
        result = least_squares(
            lambda z: (baseline_array(z, n, d) - y) * sw,
            np.asarray(start, float),
            jac=lambda z: baseline_jac(z, n, d) * sw[:, None],
            bounds=(LOW, HIGH), loss='soft_l1', f_scale=0.02,
            max_nfev=4000, xtol=1e-11, ftol=1e-11, gtol=1e-11,
        )
        if result.success:
            fits.append(result)
    if not fits:
        raise RuntimeError('B1 log-D weighted sensitivity fit failed')
    return Baseline(*min(fits, key=lambda result: result.cost).x)


def _bootstrap(model: JointModel, b1: pd.DataFrame, b6: pd.DataFrame,
               draw_path: Path, output: Path, n_reps: int, seed: int):
    draws = np.load(draw_path)
    if n_reps > 300 or any(draws[name].shape[0] < n_reps for name in ('beta', 'a', 'gamma')):
        raise ValueError('Only the 300 Q1-equivalent coefficient draws are available')
    b1_clusters = {float(key): group for key, group in b1.groupby('N_params_B', sort=True)}
    nd_clusters = {tuple(map(float, key)): group for key, group in b6.groupby(['N_params_B', 'D_tokens_B'], sort=True)}
    n_keys = list(b1_clusters)
    nd_keys = list(nd_clusters)
    bridge = model.bridge
    alt_idx = int(np.argmin([bridge.F(p) for p in bridge.train_p]))
    p_other = bridge.train_p[alt_idx]
    qpref = bridge.q0(bridge.pref) + 0.1
    qother = bridge.q0(p_other) + 0.1
    if max(qpref, qother) > 1:
        raise ValueError('Reference quality +0.1 is outside [0,1]')
    rng = np.random.default_rng(seed)
    rows, failures = [], []
    for rep in range(n_reps):
        selected_n = rng.integers(len(n_keys), size=len(n_keys))
        selected_nd = rng.integers(len(nd_keys), size=len(nd_keys))
        n_distinct = len(set(selected_n.tolist()))
        nd_distinct = len(set(selected_nd.tolist()))
        if n_distinct < 3:
            failures.append(dict(replicate=rep, reason='fewer_than_3_distinct_B1_N_clusters', distinct_N=n_distinct, distinct_ND=nd_distinct))
            continue
        sample_b1 = pd.concat([b1_clusters[n_keys[i]] for i in selected_n], ignore_index=True)
        sample_b6 = pd.concat([nd_clusters[nd_keys[i]] for i in selected_nd], ignore_index=True)
        try:
            base, trials = fit_baseline(sample_b1)
            successful = [t for t in trials if t['success']]
            best = min(successful, key=lambda t: t['cost'])
            if min(best['jacobian_singular_values']) < 1e-8:
                raise RuntimeError('near_singular_B1_jacobian')
            kval, meta = fit_quality(sample_b6, base, 'shared')
            if not meta['success'] or meta['boundary_hit']:
                raise RuntimeError('B6_quality_refit_failed_or_boundary')
            kappa = float(kval[0])
            fref = bridge.F(bridge.pref, draws['beta'][rep], draws['a'][rep], draws['gamma'][rep])
            fother = bridge.F(p_other, draws['beta'][rep], draws['a'][rep], draws['gamma'][rep])
            mother = fother / fref
            u, v = map(float, base.terms(1e9, 1e11))
            h = lambda x: 1 + kappa * (1 - x)
            ypref = base.E + h(qpref) / h(bridge.q0(bridge.pref)) * (u + v)
            yother = base.E + h(qother) / h(bridge.q0(p_other)) * (u + v * mother)
            rows.append(dict(replicate=rep, E=base.E, A=base.A, B=base.B,
                             alpha=base.alpha, beta=base.beta, quality_kappa=kappa,
                             F_ref=fref, F_other=fother, M_other=mother,
                             joint_loss_pref=ypref, joint_loss_other=yother,
                             distinct_N=n_distinct, distinct_ND=nd_distinct,
                             source='B1_N_cluster+B6_ND_cluster+Q1_archived_draw_verified_current_equivalent'))
        except Exception as exc:
            failures.append(dict(replicate=rep, reason=f'{type(exc).__name__}:{exc}', distinct_N=n_distinct, distinct_ND=nd_distinct))
    z = pd.DataFrame(rows)
    pd.DataFrame(failures, columns=['replicate', 'reason', 'distinct_N', 'distinct_ND']).to_csv(output / 'bootstrap_failures.csv', index=False)
    if z.empty:
        raise RuntimeError('All bootstrap replicates failed')
    z.to_csv(output / 'bootstrap_replicates.csv', index=False)
    np.savez_compressed(output / 'bootstrap_parameters.npz',
                        replicate=z.replicate.to_numpy(int),
                        baseline_parameters=z[['E', 'A', 'B', 'alpha', 'beta']].to_numpy(),
                        quality_kappa=z.quality_kappa.to_numpy(),
                        F_ref=z.F_ref.to_numpy(), M_other=z.M_other.to_numpy(),
                        joint_loss_pref=z.joint_loss_pref.to_numpy(),
                        joint_loss_other=z.joint_loss_other.to_numpy())
    point = dict(model.base.__dict__, quality_kappa=model.quality_kappa,
                 F_ref=bridge.fref, M_other=bridge.F(p_other) / bridge.fref,
                 joint_loss_pref=float(model.predict_joint(1e9, 1e11, qpref, bridge.pref, MAIN_SCENARIO)),
                 joint_loss_other=float(model.predict_joint(1e9, 1e11, qother, p_other, MAIN_SCENARIO)))
    intervals = []
    for col in PARAMETERS + METRICS:
        vals = z[col].to_numpy(float)
        intervals.append(dict(quantity=col, point_estimate=point[col], bootstrap_mean=float(vals.mean()),
                              ci_low=float(np.quantile(vals, .025)), ci_high=float(np.quantile(vals, .975)),
                              valid_replicates=len(z), requested_replicates=n_reps,
                              interval_type='conditional_cluster_parameter_bootstrap_interval'))
    pd.DataFrame(intervals).to_csv(output / 'parameter_bootstrap_intervals.csv', index=False)
    z[PARAMETERS].corr().to_csv(output / 'parameter_bootstrap_correlation.csv')
    ref_pred = model.predict_reference(b1.N_params_B.to_numpy(float) * 1e9,
                                       b1.D_tokens_B.to_numpy(float) * 1e9)
    residual = b1.val_loss.to_numpy(float) - ref_pred
    ref_point = float(model.predict_reference(1e9, 1e11))
    observation = ref_point + rng.choice(residual, size=10000, replace=True)
    pd.DataFrame([dict(source='B1_same_source_empirical_residual', N_B=1, D_B=100,
                       point_prediction=ref_point, prediction_interval_low=float(np.quantile(observation, .025)),
                       prediction_interval_high=float(np.quantile(observation, .975)),
                       interval_type='same_source_observation_prediction_not_cross_family')]).to_csv(
                           output / 'observation_prediction_interval.csv', index=False)
    _dump(output / 'bootstrap_status.json', dict(requested=n_reps, valid=len(z), failed=len(failures),
          failure_breakdown=pd.Series([f['reason'] for f in failures], dtype=str).value_counts().to_dict(),
          q1_draw_provenance='archived Q1-v2.1 coefficient file; independently verified equivalent to current Q1 bootstrap metrics'))
    return z


def _processing(model: JointModel, b1: pd.DataFrame, b6: pd.DataFrame, output: Path, current_q1_output: Path):
    early, _ = fit_baseline(b1.loc[b1.steps.ge(1000)])
    bins = pd.qcut(np.log(b1.D_tokens_B), q=10, duplicates='drop')
    weights = 1 / bins.map(bins.value_counts()).to_numpy(float)
    weights *= len(weights) / weights.sum()
    weighted = _weighted_baseline(b1, weights)
    kval, meta = fit_quality(b6, model.base, 'shared', squared=True)
    if not meta['success']:
        raise RuntimeError('B6 squared-loss sensitivity fit failed')
    rows = []
    for label, base, kappa in [('frozen_main', model.base, model.quality_kappa),
                               ('B1_steps_ge_1000', early, np.nan),
                               ('B1_equal_logD_bins', weighted, np.nan),
                               ('B6_ND_centered_squared_loss', None, float(kval[0]))]:
        row = dict(sensitivity=label, evidence_level='processing_sensitivity_not_statistical_CI')
        for p in PARAMETERS:
            value = kappa if p == 'quality_kappa' else getattr(base, p) if base is not None else np.nan
            main = model.quality_kappa if p == 'quality_kappa' else getattr(model.base, p)
            row[p] = value
            row['delta_' + p] = value - main if np.isfinite(value) else np.nan
        rows.append(row)
    pd.DataFrame(rows).to_csv(output / 'processing_sensitivity.csv', index=False)
    ref_file = current_q1_output / 'tables/quality_reference_refit_resample20.csv'
    status = dict(status='unavailable_current_Q1_export',
                  reason='Current Q1 reference-refit CSV has no per-domain Q_mean_* columns; cannot propagate Q0(p_ref) or unified loss',
                  source_path=str(ref_file), source_sha256=_hash(ref_file) if ref_file.is_file() else None,
                  old_Q1_per_domain_values_used=False)
    if ref_file.is_file():
        columns = pd.read_csv(ref_file, nrows=0).columns.tolist()
        status['current_Q1_reference_refit_replicates'] = len(pd.read_csv(ref_file))
        expected = {'Q_mean_' + str(domain) for domain in model.bridge.quality_domains.domain}
        status['per_domain_Q_mean_columns'] = sorted(set(columns) & expected)
        if status['per_domain_Q_mean_columns']:
            raise RuntimeError('Current Q1 now contains per-domain reference refits; implement verified propagation before reporting unavailable')
    _dump(output / 'q1_reference_refit_status.json', status)


def _bridge(model: JointModel, frozen: Path, output: Path):
    grid = pd.read_csv(frozen / 'tables/bridge_scenario_grid.csv')
    required = {'recipe', 'recipe_index', 'scenario', 'axis', 'xi', 'transport_lambda', 'mapping', 'Q_A', 'predicted_loss'}
    if not required <= set(grid.columns):
        raise RuntimeError('Frozen bridge scenario grid schema differs from specification')
    bridge = model.bridge
    predicted = []
    for row in grid.itertuples(index=False):
        if row.recipe == 'p_ref':
            p = bridge.pref
        else:
            match = bridge.train.loc[bridge.train['index'].eq(int(row.recipe_index))]
            if len(match) != 1:
                raise RuntimeError(f'Cannot identify frozen recipe {row.recipe}')
            p = match[[f'p_{name}' for name in bridge.names]].iloc[0].to_numpy(float)
        scenario = dict(xi=float(row.xi), transport_lambda=float(row.transport_lambda), mapping=row.mapping)
        predicted.append(float(model.predict_joint(float(row.N_params), float(row.D_tokens), float(row.Q_A), p, scenario)))
    err = float(np.max(np.abs(grid.predicted_loss.to_numpy(float) - np.asarray(predicted))))
    if err > 1e-9:
        raise RuntimeError(f'Frozen scenario predictions disagree with frozen parameters/interface: {err}')
    grid['evidence_level'] = 'unidentified_structural_bridge_scenario_not_statistical_CI'
    grid.to_csv(output / 'bridge_scenario_grid.csv', index=False)
    envelope = grid.groupby(['recipe', 'axis']).predicted_loss.agg(['min', 'max', 'count']).reset_index()
    overall = grid.groupby('recipe').predicted_loss.agg(['min', 'max', 'count']).reset_index()
    overall['axis'] = 'all_structural_scenarios'
    envelope = pd.concat([envelope, overall[envelope.columns]], ignore_index=True)
    envelope = envelope.rename(columns={'min': 'loss_min', 'max': 'loss_max', 'count': 'scenario_count'})
    envelope['interval_type'] = 'unidentified_scenario_envelope_not_CI'
    envelope.to_csv(output / 'scenario_envelope.csv', index=False)
    _dump(output / 'bridge_status.json', dict(frozen_scenario_grid_max_recalculation_error=err,
          quality_bridge_identified=False, transport_lambda_identified=False,
          joint_observational_validation=False,
          interval_type='unidentified_scenario_envelope_not_CI'))


def _figures(output: Path):
    plt.rcParams['font.family'] = 'DejaVu Sans'
    intervals = pd.read_csv(output / 'parameter_bootstrap_intervals.csv')
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), constrained_layout=True)
    for ax, (_, row) in zip(axes.flat, intervals.loc[intervals.quantity.isin(PARAMETERS)].iterrows()):
        ax.plot([row.ci_low, row.ci_high], [0, 0], lw=5, color='#4179a2')
        ax.plot(row.point_estimate, 0, 'o', color='#b33d30')
        ax.set_yticks([])
        ax.set_title(row.quantity)
        width = max(row.ci_high-row.ci_low, abs(row.point_estimate)*.02, 1e-8)
        ax.set_xlim(min(row.ci_low, row.point_estimate)-.18*width, max(row.ci_high, row.point_estimate)+.18*width)
    fig.suptitle('Conditional cluster bootstrap parameter intervals (statistical, model fixed)')
    for ext in ('png', 'pdf'):
        fig.savefig(output / f'parameter_bootstrap_intervals.{ext}', dpi=180)
    plt.close(fig)
    grid = pd.read_csv(output / 'bridge_scenario_grid.csv')
    recipes = list(grid.recipe.unique())
    fig, axes = plt.subplots(len(recipes), 1, figsize=(11, 6.2*len(recipes)), sharex=True, constrained_layout=True)
    if len(recipes) == 1:
        axes = [axes]
    palette = {'quality_scale': '#487a9d', 'transport': '#64a56b',
               'unknown_quality': '#c38535', 'mapping_bias': '#9467a0',
               'reversal_stress': '#b33d30'}
    for ax, recipe in zip(axes, recipes):
        sub = grid.loc[grid.recipe.eq(recipe)].reset_index(drop=True)
        main = float(sub.loc[sub.scenario.eq('xi_1'), 'predicted_loss'].iloc[0])
        delta = sub.predicted_loss.to_numpy(float) - main
        for axis, color in palette.items():
            which = sub.axis.eq(axis).to_numpy()
            ax.scatter(delta[which], np.arange(len(sub))[which], s=55, color=color, label=axis)
        ax.axvline(0, color='black', lw=1)
        ax.set_yticks(np.arange(len(sub)), sub.scenario, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(f'{recipe}: main scenario Loss = {main:.6f}')
        ax.set_xlabel('Change in predicted Loss versus main scenario')
        ax.grid(axis='x', alpha=.25)
    axes[0].legend(loc='upper right', ncol=2, fontsize=8)
    fig.suptitle('Bridge scenario sensitivity: structural changes, not statistical CI')
    for ext in ('png', 'pdf'):
        fig.savefig(output / f'bridge_scenario_sensitivity.{ext}', dpi=180)
    plt.close(fig)
    processing = pd.read_csv(output / 'processing_sensitivity.csv')
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    first = processing.loc[processing.sensitivity.isin(['B1_steps_ge_1000', 'B1_equal_logD_bins'])]
    axes[0].bar(first.sensitivity, first.delta_E, color='#487a9d')
    axes[0].set_title('B1 processing: change in E')
    axes[0].tick_params(axis='x', labelrotation=20)
    axes[1].bar(['B6 squared loss'], processing.loc[processing.sensitivity.eq('B6_ND_centered_squared_loss'), 'delta_quality_kappa'], color='#b77843')
    axes[1].set_title('B6 processing: change in kappa')
    fig.suptitle('Processing sensitivity: refit alternatives, not confidence intervals')
    for ext in ('png', 'pdf'):
        fig.savefig(output / f'processing_sensitivity.{ext}', dpi=180)
    plt.close(fig)


def _report(output: Path):
    status = _json(output / 'bootstrap_status.json')
    provenance = _json(output / 'uncertainty_provenance.json')
    refit = _json(output / 'q1_reference_refit_status.json')
    ci = pd.read_csv(output / 'parameter_bootstrap_intervals.csv')
    processing = pd.read_csv(output / 'processing_sensitivity.csv')
    envelope = pd.read_csv(output / 'scenario_envelope.csv')
    observation = pd.read_csv(output / 'observation_prediction_interval.csv').iloc[0]
    rows = ['# 6.4 联合传播与敏感性分析结果', '',
            f"冻结 Q1 命名接口 SHA-256：`{provenance['q1_current_interface_sha256']}`。",
            f"归档系数抽样 SHA-256：`{provenance['q1_archived_coefficient_draw_sha256']}`；经当前 Q1 指标逐次核验 {provenance['q1_draw_equivalence_matching_replicates']}/300 等价。",
            f"B1 以 N 轨迹聚类、B6 以 (N,D) 单元聚类，与 Q1 系数第 i 次抽样联合传播。请求 {status['requested']} 次，成功 {status['valid']} 次，失败 {status['failed']} 次。失败原因见 `bootstrap_failures.csv`。",
            '', '## 条件参数 bootstrap 区间', '',
            '以下为当前模型、固定桥接规则下的 2.5%–97.5% 条件统计区间。', '',
            '| 参数或输出 | 冻结点估计 | 下界 | 上界 |', '|---|---:|---:|---:|']
    for row in ci.itertuples(index=False):
        rows.append(f'| {row.quantity} | {row.point_estimate:.6f} | {row.ci_low:.6f} | {row.ci_high:.6f} |')
    rows += ['', '对应表：`parameter_bootstrap_intervals.csv`、`bootstrap_replicates.csv`、`parameter_bootstrap_correlation.csv`；对应图：`parameter_bootstrap_intervals.png` / `.pdf`。',
             '', '## 同源残差观测预测区间', '',
             f"B1/Pythia 参考条件 N=1B、D=100B 的预测为 {observation.point_prediction:.6f}，经验残差观测区间 [{observation.prediction_interval_low:.6f}, {observation.prediction_interval_high:.6f}]。此区间只对应 B1 同源残差，不是跨模型族预测区间。表：`observation_prediction_interval.csv`。",
             '', '## 处理规则敏感性', '',
             '| 处理变化 | 主要变化 |', '|---|---:|']
    for row in processing.itertuples(index=False):
        if row.sensitivity == 'frozen_main':
            continue
        value = (f'Δκ={row.delta_quality_kappa:+.6f}' if row.sensitivity.startswith('B6')
                 else f'ΔE={row.delta_E:+.6f}; ΔB={row.delta_B:+.6f}')
        rows.append(f'| {row.sensitivity} | {value} |')
    rows += ['', '对应表：`processing_sensitivity.csv`；对应图：`processing_sensitivity.png` / `.pdf`。这些是处理选择的重新拟合敏感性，不改写冻结主参数。',
             f"当前 Q1 的 20 次参考重抽表有 {len(refit['per_domain_Q_mean_columns'])} 个逐域质量均值列，无法传播逐域 Q0 与统一 Loss；见 `q1_reference_refit_status.json`。未使用旧版逐域结果。",
             '', '## 桥接结构情景', '',
             '以下范围由 ξ、迁移 λ、未映射质量及映射偏差假设产生，不是统计置信区间。`λ=-1` 是反向迁移压力测试，包含在全情景范围内。', '',
             '| 配方 | 情景轴 | Loss 最小 | Loss 最大 | 情景数 |', '|---|---|---:|---:|---:|']
    for row in envelope.itertuples(index=False):
        rows.append(f'| {row.recipe} | {row.axis} | {row.loss_min:.6f} | {row.loss_max:.6f} | {int(row.scenario_count)} |')
    rows += ['', '对应表：`bridge_scenario_grid.csv`、`scenario_envelope.csv`；对应图：`bridge_scenario_sensitivity.png` / `.pdf`。图中横轴为相对各配方主情景的 ΔLoss，便于识别小幅变化。',
             '质量标尺 ξ、领域响应迁移 λ、未映射领域质量和映射偏差没有联合观测识别。B8 的机制冲突也不在上述统计区间内。', '']
    (output / 'uncertainty_64_结果说明.md').write_text('\n'.join(rows), encoding='utf-8')


def run(root: Path, frozen: Path, output: Path, n_reps: int = 300, seed: int = 20260923):
    root, frozen, output = root.resolve(), frozen.resolve(), output.resolve()
    if frozen == output or output.is_relative_to(frozen) or output.is_relative_to(root / 'imports'):
        raise ValueError('Uncertainty output must be separate from frozen inputs and Q1 imports')
    contract, audit, q1_dir, draw, inputs = _check_inputs(root, frozen, output)
    output.mkdir(parents=True, exist_ok=True)
    before = {str(p): _hash(p) for p in inputs + [q1_dir / 'models/q2_named_interface.json', draw]}
    model = _frozen_model(frozen)
    b1 = pd.read_parquet(frozen / 'intermediate/B1_clean.parquet')
    b6 = pd.read_parquet(frozen / 'intermediate/B6_fit.parquet')
    _bootstrap(model, b1, b6, draw, output, n_reps, seed)
    _processing(model, b1, b6, output, Path(contract['q1_output_path']))
    _bridge(model, frozen, output)
    _figures(output)
    after = {str(p): _hash(p) for p in inputs + [q1_dir / 'models/q2_named_interface.json', draw]}
    if before != after:
        raise RuntimeError('A frozen input changed during uncertainty run')
    _dump(output / 'uncertainty_provenance.json', dict(
        specification_sha256=contract['specification']['sha256'],
        q1_current_interface_sha256=contract['q1_interface_sha256'],
        q1_current_source_model_sha256=contract['q1_frozen_model_sha256'],
        q1_archived_coefficient_draw_sha256=_hash(draw),
        q1_draw_equivalence=audit['status'],
        q1_draw_equivalence_matching_replicates=audit['matching_replicates_at_absolute_tolerance_1e_minus_10'],
        q1_reference_refit_per_domain_available=False,
        frozen_input_sha256=after, requested_bootstrap_replicates=n_reps, seed=seed,
        statistical_interval='conditional_cluster_parameter_bootstrap_interval',
        structural_range='unidentified_scenario_envelope_not_CI'))
    _report(output)
    return output
