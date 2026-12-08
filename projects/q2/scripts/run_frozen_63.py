"""Run Q2 §6.3 from the frozen §6.1/6.2 artifacts, without refitting."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import pandas as pd
from q2 import runtime as rt
from q2.baseline_model import Baseline
from q2.bridge_model import Q1Bridge
from q2.common import ensure_dirs, sha256, write_json
from q2.effects import (run_complementarity, run_derivative_checks,
                        run_donor_sensitivity, run_marginals_equivalence,
                        run_substitution)
from q2.figures_63 import run as make_figures
from q2.joint_model import JointModel, MAIN_SCENARIO


def args():
    parser = argparse.ArgumentParser(description='Read frozen 6.1/6.2; write only independent 6.3 output')
    parser.add_argument('--frozen-run', default='runs/q1_current_61_62')
    parser.add_argument('--q1-dir', default='imports/Q1-current')
    parser.add_argument('--output-dir', default='runs/q1_current_63_64')
    return parser.parse_args()


def _rooted(value):
    path = Path(value)
    return (rt.ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def _read_model(frozen, q1):
    baseline_file = frozen / 'models' / 'baseline_parameters.json'
    quality_file = frozen / 'models' / 'quality_parameters.json'
    manifest_file = frozen / 'audit' / 'q1_import_manifest.json'
    status_file = frozen / 'audit' / 'refactor_stage_status.json'
    for file in [baseline_file, quality_file, manifest_file, status_file]:
        if not file.is_file():
            raise FileNotFoundError(file)
    status = json.loads(status_file.read_text(encoding='utf8'))
    if not {'baseline', 'quality', 'bridge'} <= set(status.get('completed', {})):
        raise RuntimeError('6.1/6.2 frozen run lacks completed baseline, quality, or bridge stage')
    expected = json.loads(manifest_file.read_text(encoding='utf8'))
    actual = []
    for entry in expected:
        candidate = q1 / Path(entry['path']).relative_to('imports/Q1-current')
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        digest = sha256(candidate)
        if digest != entry['sha256']:
            raise RuntimeError(f'Q1 frozen interface hash mismatch: {candidate}')
        actual.append(dict(path=str(candidate), sha256=digest, bytes=candidate.stat().st_size))
    params = json.loads(baseline_file.read_text(encoding='utf8'))['parameters']
    quality = json.loads(quality_file.read_text(encoding='utf8'))['quality_kappa']
    rt.Q1 = q1
    rt.ALLOW_Q1_VERSION_CHANGE = True  # Current frozen Q1 differs intentionally from historical Q1-v2.1.
    model = JointModel(Baseline(**params), quality, Q1Bridge())
    if model.bridge.interface['version'] != 'Q1-current':
        raise RuntimeError('expected frozen Q1-current named interface')
    hashes = {
        'frozen_run': str(frozen), 'q1_dir': str(q1),
        'baseline_parameters_sha256': sha256(baseline_file),
        'quality_parameters_sha256': sha256(quality_file),
        'q1_import_manifest_sha256': sha256(manifest_file),
        'q1_named_interface_version': model.bridge.interface['version'],
        'q1_inputs': actual,
        'conflict_resolution_coverage_threshold': 0.8,
        'threshold_note': 'Formal Q1 scheme stipulated by implementation specification; the four-file Q2 import does not independently encode this threshold.',
        'estimated_parameters': params | {'quality_kappa': quality},
        'structural_scenario': MAIN_SCENARIO,
    }
    return model, hashes


def _summary(model, hashes):
    root = rt.OUT
    marginal = pd.read_csv(root / 'tables/marginal_effects.csv')
    eq = pd.read_csv(root / 'tables/quality_size_equivalence.csv')
    sub = pd.read_csv(root / 'tables/domain_substitution.csv')
    comp = pd.read_csv(root / 'tables/domain_complementarity.csv')
    donor = pd.read_csv(root / 'tables/donor_sensitivity_sign_stability.csv')
    endpoint_support = pd.read_csv(root / 'tables/endpoint_support_by_delta.csv')
    sign_stability = pd.read_csv(root / 'tables/substitution_sign_stability.csv')
    substitution_effects = pd.read_parquet(root / 'intermediate/substitution_endpoint_effects.parquet')
    checks = pd.read_csv(root / 'audit/effect_derivative_checks.csv')
    ref = marginal[marginal.N_B.eq(1) & marginal.D_B.eq(100) & marginal.Q_A.eq(0.6)].iloc[0]
    ex = eq[eq.N_B.eq(1) & eq.D_B.eq(100) & eq.Q_A.eq(0.6) & eq.delta.eq(0.1) & eq.recipe.eq('p_ref')].iloc[0]
    supported = sub[sub.support_subset.eq('in_hull') & sub.delta.eq(0.01) & sub.path.eq('fixed_Q_A')]
    comp_main = comp[comp.delta.eq(0.01) & comp.path.eq('fixed_Q_A')]
    shared = donor[donor.delta.eq(0.01) & donor.path.eq('fixed_Q_A') & donor.both_supported]
    support_01 = endpoint_support[endpoint_support.delta.eq(0.01)]
    effect_paths = substitution_effects[substitution_effects.delta.eq(0.01) & substitution_effects.in_hull.eq(True)].pivot(
        index=['base', 'destination_i', 'source_j'], columns='path', values='effect').dropna()
    path_agree = int((np.sign(effect_paths['fixed_Q_A']) == np.sign(effect_paths['natural_Q_A_equals_Q0'])).sum())
    stable_fixed = sign_stability[sign_stability.path.eq('fixed_Q_A')]
    supported_comp = comp_main[comp_main.all_corners_in_hull]
    text = [
        '# 6.3 资源效应与等效关系结果摘要', '',
        f"- 冻结 B1 参数 SHA-256：`{hashes['baseline_parameters_sha256']}`；冻结 B6 参数 SHA-256：`{hashes['quality_parameters_sha256']}`。",
        f"- Q1 接口：`{hashes['q1_named_interface_version']}`；接口 SHA-256：`{model.bridge.sha256}`。主情景 `xi=1, lambda=1, mapping=neutral`。",
        '- 下列均为冻结统一模型的条件效应；Q1→B 质量标尺与配比迁移系数没有联合样本识别。', '',
        '## N=1B、D=100B、Q=0.6、p_ref 的局部效应', '',
        f"- Loss={ref.loss:.6f}；原始单位边际：dL/dN={ref.dL_dN:.6g}、dL/dD={ref.dL_dD:.6g}、dL/dQ={ref.dL_dQ:.6g}。",
        f"- 总 Loss 弹性：N={ref.elasticity_N:.6f}，D={ref.elasticity_D:.6f}，Q={ref.elasticity_Q:.6f}。",
        f"- 可约 Loss 弹性：N={ref.reducible_elasticity_N:.6f}，D={ref.reducible_elasticity_D:.6f}，Q={ref.reducible_elasticity_Q:.6f}。",
        f"- 12 项中心差分核验最大相对误差={checks.relative_error.max():.3g}，全部通过。", '',
        '## 替代、互补与质量等效', '',
        f"- δ=0.01、fixed-Q：{int((supported.support_n > 0).sum())} 个方向至少有 1 个 Q1 train-hull 端点支持；{int(support_01.n_in_hull.sum())}/{int(support_01.n_candidates.sum())} 个候选端点获支持，{int(support_01.n_donor_insufficient.sum())} 个供体不足。无支持方向不得进入主结论。",
        f"- fixed-Q 与 natural-Q 在 δ=0.01 的获支持端点中，同号 {path_agree}/{len(effect_paths)}；fixed-Q 有 {int(stable_fixed.stable_all_three.sum())} 个基点—方向组合在三个 δ 都获支持且同号。",
        f"- pile_cc 公共供体：δ=0.01、fixed-Q 四角全部 in-hull 为 {len(supported_comp)}/{len(comp_main)} 对；其中额外联合减损 {int((supported_comp.supported_effect < 0).sum())} 对，收益递减 {int((supported_comp.supported_effect > 0).sum())} 对。",
        f"- 其他高占比供体敏感性：δ=0.01、fixed-Q 与 pile_cc 均获支持的配对 {len(shared)} 条；其中同号 {int(shared.same_sign.sum()) if len(shared) else 0} 条。符号结论受供体条件约束。",
        f"- Q:0.6→0.7 等效状态 `{ex.status}`；N_eq/N={ex.N_eq_over_N:.6f}。",
        f"- 主网格等效状态：{eq[eq.recipe.eq('p_ref')].status.value_counts().to_dict()}。`unreachable` 表示只增 N 无法达到质量收益，非求解失败。", '',
        '## 结果文件', '',
        '- 边际与弹性：`tables/marginal_effects.csv`、`tables/elasticities.csv`、`audit/effect_derivative_checks.csv`。',
        '- 替代：`intermediate/substitution_endpoint_hull.parquet`、`intermediate/substitution_endpoint_effects.parquet`、`tables/domain_substitution.csv`、`tables/support_summary.csv`、`tables/endpoint_support_by_delta.csv`、`tables/substitution_sign_stability.csv`。',
        '- 互补：`intermediate/complementarity_corner_hull.parquet`、`tables/domain_complementarity.csv`、`tables/complementarity_support_summary.csv`；其他供体见 `tables/domain_complementarity_donor_sensitivity.csv`。',
        '- 有限等效：`tables/quality_size_equivalence.csv`。图与表映射见 `figures/63_chart_map.md`。',
        '',
    ]
    (root / 'reports').mkdir(exist_ok=True)
    (root / 'reports' / '6.3_资源效应摘要.md').write_text('\n'.join(text), encoding='utf8')


def main():
    a = args()
    frozen, q1, output = map(_rooted, [a.frozen_run, a.q1_dir, a.output_dir])
    if output == frozen or output.is_relative_to(frozen) or frozen.is_relative_to(output):
        raise ValueError('output directory must be independent of the frozen run')
    if output == q1 or output.is_relative_to(q1) or q1.is_relative_to(output):
        raise ValueError('output directory overlaps frozen Q1 input')
    rt.OUT = output
    ensure_dirs()
    model, hashes = _read_model(frozen, q1)
    write_json(output / 'audit' / 'frozen_63_input_manifest.json', hashes)
    run_derivative_checks(model)
    run_marginals_equivalence(model)
    run_substitution(model)
    run_complementarity(model)
    run_donor_sensitivity(model)
    make_figures(model)
    _summary(model, hashes)
    model_after, hashes_after = _read_model(frozen, q1)
    if hashes_after != hashes:
        raise RuntimeError('frozen inputs changed during 6.3 computation')
    write_json(output / 'audit' / 'frozen_63_input_manifest_after.json', hashes_after)
    print(f'6.3 complete: {output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
