"""Figures and Chinese narrative for the completed 6.1–6.2 calculation chain.

This module reads saved stage results. It never fits a model, imports historical
numbers, or modifies the source data and Q1 interface.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .baseline_model import Baseline


ROOT = Path(__file__).resolve().parents[2]
REQUIRED = (
    'audit/audit_summary.json',
    'audit/input_manifest.json',
    'audit/q1_import_manifest.json',
    'models/baseline_parameters.json',
    'models/quality_parameters.json',
    'tables/baseline_internal_validation.csv',
    'tables/quality_model_comparison.csv',
    'tables/quality_one_se_selection.csv',
    'tables/quality_leave_N_D.csv',
    'tables/bridge_mapping_scenarios.csv',
    'tables/bridge_scenario_grid.csv',
    'intermediate/B1_clean.parquet',
    'intermediate/B6_fit.parquet',
    'intermediate/baseline_internal_predictions.parquet',
    'intermediate/quality_group_cv_predictions.parquet',
)
FIGURES = (
    '61_b1_trajectories', '61_b1_structured_holdouts',
    '62_b6_quality_response', '62_quality_model_comparison',
    '62_q1_quality_mapping', '62_bridge_scenarios',
)


def _path(value: str) -> Path:
    p = Path(value).expanduser()
    return (ROOT / p).resolve() if not p.is_absolute() else p.resolve()


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _read_json(root: Path, rel: str):
    return json.loads((root / rel).read_text(encoding='utf8'))


def _check_source(source: Path, historical_preview: bool) -> None:
    absent = [rel for rel in REQUIRED if not (source / rel).is_file()]
    if absent:
        raise FileNotFoundError('01–04 结果缺少文件：\n' + '\n'.join(absent))
    if historical_preview:
        if source != ROOT / 'outputs_q2_v1':
            raise ValueError('--historical-preview 只能读取 outputs_q2_v1 历史结果。')
        return
    status_path = source / 'audit/refactor_stage_status.json'
    if not status_path.is_file():
        raise FileNotFoundError(f'缺少本轮阶段状态：{status_path}')
    status = json.loads(status_path.read_text(encoding='utf8'))
    keys = ('audit', 'baseline', 'quality', 'bridge')
    missing = [key for key in keys if key not in status.get('completed', {})]
    stale = [key for key in keys if key in status.get('stale', {})]
    if missing or stale:
        raise RuntimeError(f'01–04 未形成完整有效计算链；未完成={missing}，已失效={stale}')


def _md_table(headers, rows) -> str:
    clean = lambda x: str(x).replace('|', '\\|').replace('\n', ' ')
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    lines += ['| ' + ' | '.join(clean(x) for x in row) + ' |' for row in rows]
    return '\n'.join(lines)


def _f(value, digits=6) -> str:
    return '未定义' if pd.isna(value) else f'{float(value):.{digits}f}'


def _link(from_dir: Path, target: Path, label: str) -> str:
    rel = os.path.relpath(target, from_dir).replace(os.sep, '/')
    return f'[{label}]({rel})'


def _figure(from_dir: Path, figure_dir: Path, stem: str, caption: str) -> str:
    rel = os.path.relpath(figure_dir / f'{stem}.png', from_dir).replace(os.sep, '/')
    return f'![{caption}]({rel})\n\n*图：{caption}。*'


def _save(fig, directory: Path, stem: str) -> None:
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(directory / f'{stem}.{ext}', dpi=180)
    plt.close(fig)


def _draw(data: dict, figure_dir: Path) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    b1, b6 = data['b1'], data['b6']
    base = data['base']
    kappa = data['kappa']

    fig, ax = plt.subplots(figsize=(8.8, 5.1))
    for n, group in b1.groupby('N_params_B'):
        group = group.sort_values('D_tokens_B')
        pred = base.predict_reference(group.N_params_B.to_numpy() * 1e9, group.D_tokens_B.to_numpy() * 1e9)
        line, = ax.plot(group.D_tokens_B, pred, ls='--', lw=1.5, label=f'{n:g}B')
        ax.scatter(group.D_tokens_B.iloc[::8], group.val_loss.iloc[::8], s=10,
                   color=line.get_color(), alpha=.8)
    ax.set(xscale='log', xlabel='D (billion tokens)', ylabel='Validation loss',
           title='B1 trajectories: observed points, fitted dashed curves')
    ax.legend(ncol=2, fontsize=7)
    _save(fig, figure_dir, FIGURES[0])

    cv = data['b1_predictions']
    holdouts = [
        ('Leave one N', cv.evaluation.str.startswith('B1_leave_N_')),
        ('Late checkpoints', cv.evaluation.eq('B1_time_steps_gt_100000')),
        ('Largest two N', cv.evaluation.eq('B1_top_two_N')),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), sharex=True, sharey=True)
    rows = cv[cv.evaluation.ne('B1_full_fit')]
    lo = min(rows.val_loss.min(), rows.predicted_loss.min())
    hi = max(rows.val_loss.max(), rows.predicted_loss.max())
    for ax, (title, mask) in zip(axes, holdouts):
        subset = cv.loc[mask]
        ax.scatter(subset.val_loss, subset.predicted_loss, s=10, alpha=.55)
        ax.plot([lo, hi], [lo, hi], 'k--', lw=1)
        ax.set(title=f'{title} (n={len(subset)})', xlabel='Observed loss')
    axes[0].set_ylabel('Held-out prediction')
    fig.suptitle('B1 structured holdouts: each fold refits on its training split')
    _save(fig, figure_dir, FIGURES[1])

    cells = b6[['N_params_B', 'D_tokens_B']].drop_duplicates().sort_values(['N_params_B', 'D_tokens_B']).reset_index(drop=True)
    cell = cells.iloc[len(cells) // 2]
    sample = b6.loc[b6.N_params_B.eq(cell.N_params_B) & b6.D_tokens_B.eq(cell.D_tokens_B)].sort_values('Q_score')
    qs = np.linspace(float(sample.Q_score.min()), float(sample.Q_score.max()), 160)
    u, v = base.terms(float(cell.N_params_B) * 1e9, float(cell.D_tokens_B) * 1e9)
    pred = base.E + (float(u) + float(v)) * (1 + kappa * (1 - qs))
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.scatter(sample.Q_score, sample.val_loss, s=54, label='B6 observations')
    ax.plot(qs, pred, lw=2, label='Frozen shared-quality model')
    ax.set(xlabel='B6 native quality Q_B', ylabel='Validation loss',
           title=f'Illustrative B6 cell: N={cell.N_params_B:g}B, D={cell.D_tokens_B:g}B')
    ax.legend()
    _save(fig, figure_dir, FIGURES[2])

    selection = data['selection'].set_index('mode').reindex(['none', 'data_only', 'shared', 'dual'])
    fig, ax = plt.subplots(figsize=(7, 4.1))
    x = np.arange(len(selection))
    colors = ['#8c8c8c', '#76a1c2', '#2b7a78', '#aa84af']
    ax.bar(x, selection['mean'], yerr=selection['se'], capsize=4, color=colors)
    best = selection['mean'].idxmin()
    one_se = float(selection.loc[best, 'mean'] + selection.loc[best, 'se'])
    ax.axhline(one_se, ls='--', color='#a64032', label='Best mean + 1 SE')
    ax.set(xticks=x, xticklabels=selection.index, ylabel='Five-fold mean RMSE',
           title='B6 group CV: complete N/D cells held out')
    ax.legend(fontsize=8)
    _save(fig, figure_dir, FIGURES[3])

    mapping = data['mapping']
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(mapping))
    known = mapping.Q_point_assumed.notna().to_numpy()
    ax.bar(x[known], mapping.loc[known, 'Q_point_assumed'], color='#2b7a78', label='Mapped Q_A mean')
    ax.bar(x[~known], mapping.loc[~known, 'neutral_scenario_value'], color='#b4b4b4',
           hatch='//', label='Unknown: neutral scenario only')
    ax.set(xticks=x, xticklabels=mapping.domain, ylim=(0, 1), ylabel='Q_A',
           title='Q1 domain quality mapping: observed/borrowed means and unresolved domains')
    ax.tick_params(axis='x', rotation=90, labelsize=7)
    ax.legend(fontsize=8)
    _save(fig, figure_dir, FIGURES[4])

    grid = data['grid']
    alt = grid.loc[grid.recipe.ne('p_ref')].copy()
    main = alt.loc[alt.scenario.eq('mapping_neutral')]
    if len(main) != 1:
        raise ValueError('桥接情景缺少唯一的 mapping_neutral 基准。')
    alt = alt.sort_values(['axis', 'scenario'])
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.scatter(np.arange(len(alt)), alt.predicted_loss, s=42)
    ax.axhline(float(main.predicted_loss.iloc[0]), ls='--', color='#a64032', label='Main scenario')
    ax.set(xticks=np.arange(len(alt)), xticklabels=alt.scenario, ylabel='Conditional predicted loss',
           title='Non-reference Q1 recipe: one-factor bridge scenarios')
    ax.tick_params(axis='x', rotation=75, labelsize=7)
    ax.legend(fontsize=8)
    _save(fig, figure_dir, FIGURES[5])


def _load(source: Path) -> dict:
    params = _read_json(source, 'models/baseline_parameters.json')
    quality = _read_json(source, 'models/quality_parameters.json')
    data = {
        'base': Baseline(**params['parameters']), 'baseline_meta': params,
        'kappa': float(quality['quality_kappa']), 'quality_meta': quality,
        'audit': _read_json(source, 'audit/audit_summary.json'),
        'q1_manifest': _read_json(source, 'audit/q1_import_manifest.json'),
        'b1': pd.read_parquet(source / 'intermediate/B1_clean.parquet'),
        'b6': pd.read_parquet(source / 'intermediate/B6_fit.parquet'),
        'b1_predictions': pd.read_parquet(source / 'intermediate/baseline_internal_predictions.parquet'),
        'quality_predictions': pd.read_parquet(source / 'intermediate/quality_group_cv_predictions.parquet'),
        'baseline_validation': pd.read_csv(source / 'tables/baseline_internal_validation.csv'),
        'quality_comparison': pd.read_csv(source / 'tables/quality_model_comparison.csv'),
        'selection': pd.read_csv(source / 'tables/quality_one_se_selection.csv'),
        'quality_leave': pd.read_csv(source / 'tables/quality_leave_N_D.csv'),
        'mapping': pd.read_csv(source / 'tables/bridge_mapping_scenarios.csv'),
        'grid': pd.read_csv(source / 'tables/bridge_scenario_grid.csv'),
    }
    return data


def _texts(data: dict, source: Path, report_dir: Path, figure_dir: Path, historical_preview: bool) -> tuple[str, str]:
    base = data['base']
    kappa = data['kappa']
    b1, b6 = data['b1'], data['b6']
    bval = data['baseline_validation']
    full = bval.loc[bval.label.eq('B1_full_fit')].iloc[0]
    holds = bval.loc[bval.label.ne('B1_full_fit')]
    qcomp = data['quality_comparison']
    selection = data['selection'].set_index('mode')
    qleave = data['quality_leave']
    mapping, grid = data['mapping'], data['grid']
    known = int(mapping.Q_point_assumed.notna().sum())
    unknown = int(mapping.Q_point_assumed.isna().sum())
    neutral = float(mapping.loc[mapping.main_value_is_unknown.astype(str).str.lower().eq('true'), 'neutral_scenario_value'].mean())
    q1_entry = next((x for x in data['q1_manifest'] if str(x.get('path', '')).endswith('models/q2_named_interface.json')), None)
    q1_hash = q1_entry['sha256'] if q1_entry else '未在清单中找到'
    p_ref = grid.loc[grid.recipe.eq('p_ref')].iloc[0]
    alt = grid.loc[grid.recipe.ne('p_ref')]
    alt_main = alt.loc[alt.scenario.eq('mapping_neutral')].iloc[0]
    if len(grid) != 36 or len(mapping) != 17:
        raise ValueError('桥接输出行数不满足既定 2×18 情景和 17 域映射。')
    provenance = ('**历史预览，仅用于脚本结构检查。以下数字来自旧 outputs_q2_v1，不代表新版 Q1 对齐结果。**'
                  if historical_preview else
                  '**本轮 01–04 阶段已完成。数字直接读取本轮结果，不借用历史报告；Q1 接口按本轮审计清单固定。**')
    metadata_path = source / 'audit/refactor_run_metadata.json'
    metadata = json.loads(metadata_path.read_text(encoding='utf8')) if metadata_path.is_file() else {}
    def shown(path):
        p = Path(path)
        return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)
    run_arg = shown(source)
    data_arg = shown(metadata.get('data_dir', ROOT / 'real_attachments/B_scaling_laws'))
    q1_arg = shown(metadata.get('q1_dir', '<新版Q1兼容导出目录>'))
    version_flag = ' --allow-q1-version-change' if metadata.get('allow_q1_version_change', True) else ''
    stage_commands = '\n'.join(
        f'py -3.12 scripts/{number}_{name}.py --data-dir "{data_arg}" --q1-dir "{q1_arg}" --output-dir "{run_arg}"{version_flag}'
        for number, name in [('01', 'audit_data'), ('02', 'fit_baseline'), ('03', 'fit_quality'), ('04', 'build_bridge')]
    )
    link = lambda rel, label: _link(report_dir, source / rel, label)
    fig = lambda stem, caption: _figure(report_dir, figure_dir, stem, caption)
    params_table = _md_table(['参数', '本轮估计'], [(name, _f(getattr(base, name), 9)) for name in ('E', 'A', 'B', 'alpha', 'beta')])
    hold_table = _md_table(['留出规则', '测试行数', 'RMSE', '预测 R²'],
                           [(row.label, int(row.n), _f(row.rmse, 7), _f(row.r2, 7)) for row in holds.itertuples()])
    quality_rows = []
    for mode in ('none', 'data_only', 'shared', 'dual'):
        z = qcomp.loc[qcomp.label.eq(f'B6_groupCV_{mode}')].iloc[0]
        s = selection.loc[mode]
        quality_rows.append((mode, _f(z.rmse, 5), _f(s['mean'], 5), _f(s['se'], 5),
                             '是' if bool(s['within_best_one_se']) else '否'))
    quality_table = _md_table(['结构', '合并预测 RMSE', '五折 RMSE 均值', '均值标准误', '最佳模型一标准误内'], quality_rows)
    mapping_table = _md_table(['映射类型', '领域数', '解释'], [
        ('direct', int(mapping.mapping_type.eq('direct').sum()), '同名领域的基础质量均值'),
        ('near_direct', int(mapping.mapping_type.eq('near_direct').sum()), '语义近似对应，仍属映射假设'),
        ('inferred/未知', unknown, '原值 NA；仅在情景中填入'),
    ])
    axis_rows = []
    for axis, z in alt.groupby('axis', sort=True):
        axis_rows.append((axis, len(z), _f(z.predicted_loss.min(), 6), _f(z.predicted_loss.max(), 6)))
    axis_table = _md_table(['单因素情景轴', '个数', '条件 Loss 最小', '条件 Loss 最大'], axis_rows)
    report = f'''# 第六章 6.1–6.2 结果报告：经典标度律与质量、领域配比联合模型

> {provenance}

本轮 B 类输入哈希见 {link('audit/input_manifest.json', 'B 数据清单')}；Q1 输入哈希见 {link('audit/q1_import_manifest.json', 'Q1 接口清单')}。命名模型接口 SHA-256 为 `{q1_hash}`。相应过程与复跑命令见 [过程说明]({os.path.basename('第六章_6.1-6.2_过程说明.md')})。

## 6.1 经典标度律的建立与检验

### 6.1.1 参数规模与数据规模的基准模型

只用 B1 的 {len(b1)} 个训练检查点、{b1.N_params_B.nunique()} 个参数规模拟合基准式。B1 的参数规模范围为 {_f(b1.N_params_B.min(), 6)}–{_f(b1.N_params_B.max(), 6)} B，数据规模范围为 {_f(b1.D_tokens_B.min(), 3)}–{_f(b1.D_tokens_B.max(), 3)} B tokens。令 $n=N/10^9$、$d=D/10^{{11}}$，其中公开预测接口的 $N,D$ 是实际参数和 token 个数；表格的 `N_params_B,D_tokens_B` 才以十亿为单位。拟合模型为

$$L_0(N,D)=E+A n^{{-\\alpha}}+B d^{{-\\beta}}.$$

{params_table}

B1 全样本拟合 RMSE 为 {_f(full.rmse, 8)}，预测 $R^2$ 为 {_f(full.r2, 8)}。拟合采用四个固定初值、带边界的 `soft_l1` 稳健最小二乘及解析 Jacobian；保存的最优代价为 {_f(min(t['cost'] for t in data['baseline_meta']['start_trials']), 9)}。$E$ 是模型中的渐近损失项，不应在观测区间外直接解释为已验证的物理下限。参数与初值记录见 {link('models/baseline_parameters.json', '基线参数 JSON')}。

{fig(FIGURES[0], 'B1 各参数规模的观测点（绘图每八个检查点取一）与完整拟合曲线')}

### 6.1.2 参数估计与结构留出检验

每个留出折都在剩余 B1 记录上重新拟合五参数，再预测被留出的记录：八个留一参数规模、`steps > 100000` 的时间留出、以及最大两种参数规模的联合留出。完整指标与划分见 {link('tables/baseline_internal_validation.csv', 'B1 留出指标')}、{link('audit/baseline_validation_splits.json', '留出划分')}。

{hold_table}

十项留出 RMSE 的范围为 {_f(holds.rmse.min(), 8)}–{_f(holds.rmse.max(), 8)}。留出任务之间可重复出现同一原始行，图中点数不能当作独立训练次数。这些检验仍属于 B1 同一来源，不能替代后续跨来源或跨模型族检验。

{fig(FIGURES[1], 'B1 三类结构留出的观测与重新拟合预测')}

## 6.2 质量与领域配比的联合建模

### 6.2.1 数据质量效应的刻画

B6 有 {len(b6)} 行、{len(b6[['N_params_B', 'D_tokens_B']].drop_duplicates())} 个固定 $N/D$ 单元，每组 {int(b6.groupby(['N_params_B', 'D_tokens_B']).size().mode().iloc[0])} 个质量点。固定 6.1 的五个 B1 参数，记 $U=A n^{{-\\alpha}}$、$V=B d^{{-\\beta}}$，原生 B 类质量响应写为

$$L_B(N,D,Q_B)=E+(U+V)H(Q_B),\\qquad H(q)=1+\\kappa(1-q).$$

在各 $N/D$ 单元内中心化后，以 Huber 损失估计共享系数 $\\kappa={_f(kappa, 9)}$。四种预先定义的结构是无质量项 `none`、只作用于数据项的 `data_only`、共享系数 `shared`、分开的双系数 `dual`。五折交叉验证按完整 $N/D$ 单元划分，比较如下；其中“合并预测 RMSE”和“五折 RMSE 均值”是两种不同汇总口径。

{quality_table}

本项目预先指定 `shared` 为主结构；其处于本轮最佳模型的一标准误范围内：{'是' if bool(selection.loc['shared', 'within_best_one_se']) else '否'}。本轮留一 $N$ 或 $D$ 的 RMSE 范围为 {_f(qleave.rmse.min(), 5)}–{_f(qleave.rmse.max(), 5)}，详见 {link('tables/quality_leave_N_D.csv', '质量结构留出')}。$Q_B=1$ 回到基线是公式的参考条件，不意味着测得 B1 的真实训练数据质量为 1。B6 的来源标签为半合成，其质量系数不能直接写成真实语料质量提升的普适因果效应。

{fig(FIGURES[2], 'B6 某一固定参数与数据规模单元的质量响应示例')}

{fig(FIGURES[3], 'B6 按完整参数与数据单元分组的质量结构比较')}

### 6.2.2 领域配比响应的引入

新版 Q1 提供 17 个输入领域、13 个目标领域的配比响应。Q2 沿用其 13 个目标平均响应 $F_A(\\mathbf p)$，使用线性项、$\\log(1+p_i/\\tau)$ 项及 $i<j$ 交互项。对参考配比 $\\mathbf p_{{ref}}$，本轮 $F_A(\\mathbf p_{{ref}})={_f(p_ref.F_ref, 9)}$。领域配比进入 B 类模型时使用无量纲相对量

$$M(\\mathbf p)=\\left[\\frac{{F_A(\\mathbf p)}}{{F_A(\\mathbf p_{{ref}})}}\\right]^{{\\lambda_t}}.$$

Q1 基础质量均值 $Q_A$ 按领域名称接入；这里保持旧 Q2 的质量定义，**并未将新版 Q1 的冲突消解综合分 $Q^*$ 替换进来**。映射表中已给定质量值 {known} 个，未知 {unknown} 个；未知原值保留 NA，仅在明确情景下填入。新版 Q1 的 neutral 情景填充值为 {_f(neutral, 6)}，参考配比对应的 $Q_0(\\mathbf p_{{ref}})={_f(p_ref.Q0_recipe, 9)}$。这两个值均由本轮导入的新版质量表计算。

{mapping_table}

{fig(FIGURES[4], '新版 Q1 的 17 域质量映射与未知域 neutral 情景')}

### 6.2.3 跨数据体系的模型衔接

Q1 的 $Q_A$ 与 B6 的 $Q_B$ 不是同一套观测量，先以 $Q_B=Q_A^\\xi$ 设定质量标尺情景；Q1 配比响应能否迁移到 B 类实验，则以 $\\lambda_t$ 表示。令 $Q_0(\\mathbf p)$ 为按配比加权的情景参照质量，联合表达式为

$$L^*(N,D,Q_A,\\mathbf p)=E+\\frac{{H(Q_A^\\xi)}}{{H(Q_0(\\mathbf p)^\\xi)}}\\left[U+V M(\\mathbf p)\\right].$$

主情景设 $\\xi=1$、$\\lambda_t=1$、neutral 映射；这两个 1 均是情景值，**不是 B1、B6 或 Q1–B 联合数据估计出的参数**。模型还分别改变质量标尺、迁移强度和未知域映射，并在一个非参考 Q1 配方上展示结果。本轮情景表有 {len(grid)} 行（{grid.recipe.nunique()} 个配方 × {grid.scenario.nunique()} 个单因素情景）；非参考配方主情景的条件 Loss 为 {_f(alt_main.predicted_loss, 6)}。各轴范围如下，这些范围是设定情景的预测范围，不是置信区间。

{axis_table}

{fig(FIGURES[5], '非参考配方在单因素桥接情景下的条件预测')}

桥接保留了两个体系的来源差异：Q1 的绝对 Loss 没有直接加到 B1 上；参考配比和其参照质量使联合式退回 B1；Q1 的配比训练规模、B1/B6 的来源和质量尺度仍不同。本轮没有同时观测 $N,D,Q_A,\\mathbf p,L$ 的联合实验，因此 $\\xi$、$\\lambda_t$ 与未知领域质量尚未被识别。B7 新增点、B8 冲突和跨来源/大规模检验属于后续 6.4，不在本报告提前判定其结论。

主要复核入口：{link('tables/bridge_scenario_grid.csv', '桥接情景表')}、{link('tables/bridge_mapping_scenarios.csv', '映射表')}、{link('tables/quality_model_comparison.csv', '质量模型比较')}。本节建立的是可计算的条件模型，适用范围与外部检验将在 6.4 继续界定。
'''

    process = f'''# 第六章 6.1–6.2 过程说明：从 B1/B6 到新版 Q1 接口

> {provenance}

## 1. 输入与可追溯性

本轮数值链仅使用 01–04 阶段：原始 B 类 19 个 CSV 经 01 审计为 Parquet；Q1 使用本轮导出的命名接口与质量、配方产物。B 数据清单：{link('audit/input_manifest.json', '输入哈希')}；Q1 导入清单：{link('audit/q1_import_manifest.json', '接口哈希')}。命名接口 SHA-256：`{q1_hash}`。后续论证应以这组哈希而非旧 `outputs_q2_v1` 为准。

## 2. 实际计算顺序

1. `01_audit_data.py` 校验 B1/B6 等来源的行数、字段、重叠与冲突，生成 `B1_clean.parquet` 和 `B6_fit.parquet`。B1 主拟合、B6 质量拟合；B7/B8 在此阶段保留其单独身份。
2. `02_fit_baseline.py` 只在 B1 拟合 $L_0=E+A(N/10^9)^{{-\\alpha}}+B(D/10^{{11}})^{{-\\beta}}$；四起点 `soft_l1`，然后逐折重新拟合做八个留一 $N$、时间和最大两规模留出。
3. `03_fit_quality.py` 固定 B1 五参数，在 B6 的每个 $N/D$ 单元内中心化，以 Huber 损失估计共享 $\\kappa$；比较 `none`、`data_only`、`shared`、`dual` 四种预设结构，按完整单元五折交叉验证，再留一 $N/D$。
4. `04_build_bridge.py` 按 Q1 的 17 个域名重排映射。13 个目标平均响应只用作相对配比倍率 $M(\\mathbf p)$；基础质量均值 $Q_A$ 用于 $Q_0$，不是 $Q^*$。对未知域保留 NA 并建立 neutral 等情景，输出 2×18 行条件预测。
5. `12_report_61_62.py` 仅读取前述已保存的参数、表格和逐行预测，生成六张 PNG/PDF 图及本结果报告；它不重新拟合，也不调用 05–11 阶段。

## 3. 命令与结果位置

在项目根目录执行。先从当前 `projQ1/code/runs/reproduction` 导出四项核心接口，再运行预检和 01–04。下列阶段命令根据本轮元数据写出数据目录、Q1 兼容导出目录与结果目录；历史预览因没有本轮运行元数据而保留占位符。01–04 只需四项核心接口；后续 6.4 的重抽样阶段仍需新版 Q1 提供完整系数样本与逐域参考重抽表。新版 Q1 哈希不同于历史清单时，显式加版本变更开关并保留审计清单。

```powershell
$env:PYTHONNOUSERSITE='1'
py -3.12 scripts/align_q1_current.py
py -3.12 scripts/00_check_inputs.py --mode core --q1-dir "{q1_arg}" --allow-q1-version-change
{stage_commands}
py -3.12 scripts/12_report_61_62.py --source-dir "{run_arg}" --output-dir "{run_arg}" --publish-docs
```

本轮图和运行报告位于 `runs/.../figures/phase61_62/` 与 `runs/.../reports/`；`--publish-docs` 另生成 `docs/phase61_62/` 下的两份 Markdown，并复制 PNG/PDF 到同目录的 `figures/`，使正式文档可独立查看图表。数值证据仍链接本轮运行目录。正式报告实际数字与图表见 [结果报告]({os.path.basename('第六章_6.1-6.2_结果报告.md')})。

## 4. 逐项复核

| 论文小节 | 模型/处理 | 直接证据 |
| --- | --- | --- |
| 6.1.1 | B1 参数、单位和损失曲线 | {link('models/baseline_parameters.json', '参数')}，{link('intermediate/B1_clean.parquet', 'B1 清洗表')} |
| 6.1.2 | 逐折重新拟合与留出预测 | {link('tables/baseline_internal_validation.csv', '指标')}，{link('audit/baseline_validation_splits.json', '划分')} |
| 6.2.1 | B6 单元内中心化、结构比较、组级 CV | {link('models/quality_parameters.json', '质量参数')}，{link('tables/quality_model_comparison.csv', '比较表')}，{link('tables/quality_one_se_selection.csv', '一标准误表')} |
| 6.2.2 | Q1 基础质量均值与 17 域配比映射 | {link('tables/bridge_mapping_scenarios.csv', '映射情景')}，{link('audit/q1_import_manifest.json', 'Q1 哈希')} |
| 6.2.3 | $\\xi$、$\\lambda_t$ 与未知域情景 | {link('tables/bridge_scenario_grid.csv', '条件预测')} |

## 5. 解释边界

B1 留出是同来源检查；B6 质量拟合来自半合成设计。Q1 的基础质量 $Q_A$ 与 B6 的 $Q_B$ 无配对标尺数据，配比关系也没有在 B1/B6 中与训练 Loss 同时观测。`shared` 是预先设定的主结构并核查是否在一标准误内；$\\xi=1$、$\\lambda_t=1$、neutral 均为主情景假设。情景区间不是抽样置信区间。6.4 将另行检验 B7、跨来源/跨模型族及大规模外推，并讨论 B8 冲突；本轮不提前引用旧 6.4 结论。
'''
    return report, process


def generate(source: Path, output: Path, *, publish_docs: bool = False, historical_preview: bool = False) -> list[Path]:
    source, output = source.resolve(), output.resolve()
    _check_source(source, historical_preview)
    runs = (ROOT / 'runs').resolve()
    if output != runs and not output.is_relative_to(runs):
        raise ValueError(f'输出目录必须位于 {runs}；不能改写历史产物或输入。')
    if historical_preview and publish_docs:
        raise ValueError('历史预览不能发布为正式 docs 报告。')
    data = _load(source)
    figure_dir = output / 'figures/phase61_62'
    _draw(data, figure_dir)
    dirs = [(output / 'reports', figure_dir)]
    if publish_docs:
        docs_figure_dir = ROOT / 'docs/phase61_62/figures'
        docs_figure_dir.mkdir(parents=True, exist_ok=True)
        for stem in FIGURES:
            for ext in ('png', 'pdf'):
                shutil.copy2(figure_dir / f'{stem}.{ext}', docs_figure_dir / f'{stem}.{ext}')
        dirs.append((ROOT / 'docs/phase61_62', docs_figure_dir))
    written = []
    for directory, linked_figure_dir in dirs:
        directory.mkdir(parents=True, exist_ok=True)
        report, process = _texts(data, source, directory, linked_figure_dir, historical_preview)
        for name, body in [('第六章_6.1-6.2_结果报告.md', report), ('第六章_6.1-6.2_过程说明.md', process)]:
            target = directory / name
            target.write_text(body, encoding='utf8')
            written.append(target)
    return written + [figure_dir / f'{stem}.png' for stem in FIGURES]


def main() -> int:
    p = argparse.ArgumentParser(description='从 Q2 已完成的 01–04 阶段结果生成 6.1/6.2 专属图表、结果报告和过程说明。')
    p.add_argument('--source-dir', default='runs/reproduction', help='已完成 01–04 的结果目录；相对路径以项目根目录为准。')
    p.add_argument('--output-dir', default=None, help='交付运行目录，默认与 source-dir 相同；必须位于 runs/。')
    p.add_argument('--publish-docs', action='store_true', help='同时写入 docs/phase61_62/，方便版本管理。')
    p.add_argument('--historical-preview', action='store_true', help='仅用于旧 outputs_q2_v1 的开发结构检查，禁止发布 docs。')
    args = p.parse_args()
    source = _path(args.source_dir)
    output = _path(args.output_dir) if args.output_dir else source
    paths = generate(source, output, publish_docs=args.publish_docs, historical_preview=args.historical_preview)
    for path in paths:
        print(path)
    return 0
