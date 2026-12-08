"""Generate Q4 reports from the current run's evidence and modelling assumptions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import OUT, SEED, T0, save_json


POP = {"pretrained": "预训练", "chat_finetuned": "对话及微调"}
FILES = {
    "training": "tables/evolution_training45.csv",
    "lofo": "tables/evolution_LOFO_summary.csv",
    "shapley": "models/shapley_decomposition.json",
    "shapley_intervals": "tables/shapley_conditional_intervals.csv",
    "bridge": "models/C6_empirical_high_bridge.json",
    "compute": "models/C4_compute_trend.json",
    "frontier": "tables/frontier_target_dates.csv",
    "hindcast": "tables/frontier_pseudo_hindcast_v1_1.csv",
    "q3": "tables/Q3_main_anchor_bridge.csv",
    "c8": "tables/C8_BBH24_cohort_contrast.csv",
    "c3": "audit/C3_historical_quarantine.csv",
    "final_report": "final_report.md",
    "analysis_report": "现有结果分析报告.md",
    "integrated_report": "F_integrated_results.md",
}
OPTIONAL = {
    "c3_compatibility": "audit/C3_historical_compatibility.csv",
    "c3_task_comparison": "audit/C3_C1_historical_task_comparison.csv",
    "c3_leaderboard_overlap": "audit/C3_C1_leaderboard_overlap.csv",
    "posttrained_model": "models/evolution_posttrained.json",
    "parameter_intervals": "tables/forecast_parameter_intervals_v1_2.csv",
    "record_error_bands": "tables/forecast_record_error_bands.csv",
    "structural_envelopes": "tables/structural_same_metric_envelopes_v1_2.csv",
    "bootstrap_draws": "tables/shapley_bootstrap_draws.csv",
    "q3_details": "tables/Q3_loss_to_score.csv",
    "c8_standardized": "tables/C8_BBH24_standardized_year.csv",
}


def _read(relative: str):
    path = OUT / relative
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return pd.read_csv(path)


def _exists(relative: str) -> bool:
    return (OUT / relative).is_file()


def _number(value, digits=3):
    try:
        value = float(value)
        return f"{value:.{digits}f}" if np.isfinite(value) else "未估计"
    except (TypeError, ValueError):
        return "未估计"


def _table(headers, rows):
    def cell(value):
        return str(value).replace("|", " / ").replace("\n", " ")
    return "\n".join(
        ["| " + " | ".join(map(cell, headers)) + " |",
         "| " + " | ".join(["---"] * len(headers)) + " |"]
        + ["| " + " | ".join(map(cell, row)) + " |" for row in rows]
    )


def _field(row, *names, default=None):
    for name in names:
        if isinstance(row, dict) and name in row:
            return row[name]
        if hasattr(row, name):
            return getattr(row, name)
    return default


def _interval(data, population, label, low, high):
    if data is None or not {"population", "label", low, high}.issubset(data.columns):
        return "未估计"
    frame = data[(data.population == population) & (data.label == label)]
    if frame.empty:
        return "未估计"
    row = frame.iloc[0]
    if pd.isna(row[low]) or pd.isna(row[high]):
        status = str(row.get("status", "未估计"))
        return {"insufficient_mature_record_windows": "成熟纪录窗口不足"}.get(
            status, status)
    return f"[{_number(row[low], 2)}, {_number(row[high], 2)}]"


def _main_points(frame):
    main = frame.copy()
    if "rhoC" in main:
        main = main[np.isclose(main.rhoC.astype(float), 0.5)]
    if "tau" in main:
        main = main[np.isclose(main.tau.astype(float), 2)]
    elif "tau_years" in main:
        main = main[np.isclose(main.tau_years.astype(float), 2)]
    elif "rhoT" in main:
        # Cache-only v1.1 runs retain their old label, never call them v1.2.
        main = main[np.isclose(main.rhoT.astype(float), 1)]
    if "compute_conversion" in main:
        main = main[np.isclose(main.compute_conversion.astype(float), 1)]
    if "calibrated" in main:
        main = main[main.calibrated.astype(str).str.lower().isin(["true", "1"])]
    if main.empty:
        raise ValueError("frontier_target_dates.csv 缺少 rhoC=0.5、tau=2 主情景。")
    keys = [name for name in ["population", "label"] if name in main]
    if len(keys) != 2 or main.duplicated(keys).any():
        raise ValueError("未来主情景每个人群与目标日应恰有一行。")
    return main.sort_values(["target_date", "population"])


def _scope(state, verification):
    mode = state.get("mode", "unknown")
    if mode == "raw":
        description = "本报告读取本轮 raw 运行产物。"
    elif mode == "cache":
        description = "本报告读取历史缓存产物；数值未从原始附件重新计算。"
    else:
        description = "本报告读取当前结果目录；运行来源未记录。"
    if verification is None:
        return description + " 第 13 步结果检查尚未完成。"
    return (description + f" 第 13 步一致性检查通过 "
            f"{verification.get('checks_passed', 0)}/{verification.get('checks_total', 0)} 项。")


def _load(verification):
    data = {key: _read(path) for key, path in FILES.items()
            if key not in {"final_report", "analysis_report", "integrated_report"}}
    data.update({key: _read(path) if _exists(path) else None
                 for key, path in OPTIONAL.items()})
    data["main"] = _read("models/evolution_main.json")
    data["audit"] = (_read("audit/audit_summary.json")
                     if _exists("audit/audit_summary.json") else {})
    data["state"] = (_read("audit/refactor_stage_status.json")
                     if _exists("audit/refactor_stage_status.json") else {})
    data["verification"] = verification
    if verification is None and _exists("audit/current_validation.json"):
        data["verification"] = _read("audit/current_validation.json")
    data["points"] = _main_points(data["frontier"])
    return data


def _forecast_table(data):
    rows = []
    envelope = data["structural_envelopes"]
    structural_low, structural_high = (
        ("structural_potential_low", "structural_potential_high")
        if envelope is not None and
        {"structural_potential_low", "structural_potential_high"}.issubset(envelope)
        else ("low", "high"))
    for row in data["points"].itertuples(index=False):
        population, label = row.population, row.label
        rows.append([
            POP.get(population, population), label, row.target_date,
            _number(_field(row, "S0"), 2),
            _number(_field(row, "record_frontier", "forecast_calibrated"), 2),
            _number(_field(row, "structural_record_frontier", "structural_potential",
                           "potential_new_model"), 2),
            _number(_field(row, "w", "record_calibration_w"), 2),
            _interval(data["parameter_intervals"], population, label, "p025", "p975"),
            _interval(data["record_error_bands"], population, label, "band_low", "band_high"),
            _interval(envelope, population, label, structural_low, structural_high),
        ])
    return _table(
        ["类型", "目标", "日期", "现有纪录", "校准点预测", "未收缩潜力",
         "纪录系数 w", "条件参数区间", "纪录误差区间", "未收缩结构情景范围"], rows)


def _contribution_table(data):
    point = data["shapley"]
    intervals = data["shapley_intervals"].set_index("component")
    components = [
        ("scale_points", "规模关联贡献"),
        ("non_scale_time_association_points", "非规模时间关联贡献"),
        ("modeled_change_points", "模型解释变化"),
        ("observed_minus_modeled_residual", "未解释剩余"),
    ]
    rows = []
    for key, label in components:
        band = "未估计"
        if key in intervals.index:
            r = intervals.loc[key]
            band = f"[{_number(r.p025)}, {_number(r.p975)}]"
        rows.append([label, _number(point.get(key)), band])
    return _table(["分量", "点估计（分）", "家族块 Bootstrap 条件区间"], rows)


def _lofo_table(frame):
    rows = []
    for row in frame.itertuples(index=False):
        rows.append([row.model, _number(_field(row, "MAE")),
                     _number(_field(row, "RMSE")), _number(_field(row, "R2", "R2_pred")),
                     _number(_field(row, "Spearman")), _number(_field(row, "bias"))])
    return _table(["模型", "MAE", "RMSE", "预测 R²", "Spearman", "bias"], rows)


def _historical_summary(frame):
    if "actual_record" in frame:
        frame = frame[pd.to_numeric(frame.actual_record, errors="coerce").notna()]
    if frame.empty:
        return "成熟历史窗口不足，尚不能估计纪录预测误差。"
    columns = {
        "纪录持平": "persistence_error",
        "旧版完整方法": "full_error",
        "新结构曲线": "structural_error",
        "新版校准纪录": "calibrated_error",
    }
    available = [name for name in columns.values() if name in frame]
    common = frame.dropna(subset=available) if available else frame.iloc[0:0]
    rows = []
    for label, name in columns.items():
        if name in common:
            values = pd.to_numeric(common[name], errors="coerce").dropna()
            if len(values):
                rows.append([label, len(values), _number(values.abs().mean())])
    if not rows:
        return "历史回测表尚无可评价误差列。"
    return ("四种方法在相同的成熟窗口上比较：\n\n"
            + _table(["方法", "共同成熟窗口数", "纪录 MAE（分）"], rows))


def _q3_table(frame):
    rows = []
    for row in frame.itertuples(index=False):
        numeric = str(_field(row, "high_numeric_range_support", "high_support",
                             default=False)).lower() in {"true", "1"}
        source = str(_field(row, "high_source_support", default=False)).lower() in {"true", "1"}
        rows.append([
            _field(row, "run_id", "grid"),
            _number(_field(row, "Loss"), 4),
            _number(_field(row, "score_conditional_reference"), 2),
            _number(_field(row, "score_increment", "delta_score", "conditional_gain"), 2),
            "是" if numeric else "否",
            "是" if source else "否",
            str(_field(row, "model_type_support", default="未标记")),
        ])
    return _table(["Q3 配置", "广义标度律 Loss", "条件参考分",
                   "相对同 N,D 纯规模参考增分",
                   "High 数值范围", "同源经验支持", "模型类型支持"], rows)


def _bootstrap_count(data):
    draws = data["bootstrap_draws"]
    if draws is None:
        return "未保存"
    if "status" in draws:
        return f"{int(draws.status.eq('success').sum())}/{len(draws)}"
    return str(len(draws))


def _c8_summary(frame):
    if frame is None or frame.empty:
        return "C8 标准化年度差异表尚未保存。"
    good = frame[frame.status.eq("descriptive_common_support_standardized")]
    first = frame.iloc[0]
    earliest = (str(int(first.earliest_C2_release_year))
                if pd.notna(first.earliest_C2_release_year) else "未记录")
    latest = (str(int(first.latest_C2_release_year))
              if pd.notna(first.latest_C2_release_year) else "未记录")
    scope = (
        f"C8 共 {len(frame)} 个 BBH 叶任务，其中 {len(good)} 个可在 2023/2024 "
        f"共同 type×size 层上比较。C2 发布时间有记录的开放模型 "
        f"{_field(first, 'n_open_C1_with_C2_release', default='未记录')}/"
        f"{_field(first, 'n_C8_BBH_models', default='未记录')}，"
        f"可见发布时间跨度 {earliest}–{latest} 年；共同层 "
        f"{_field(first, 'n_common_strata', default='未记录')} 个。"
    )
    if good.empty:
        return scope + " 共同支持不足，不计算标准化年度增量。"
    ordered = good.sort_values("standardized_difference_2024_minus_2023")
    examples = ordered.iloc[[0, -1]].drop_duplicates("task")
    rows = [[r.task, _number(r.standardized_difference_2024_minus_2023, 4)]
            for r in examples.itertuples()]
    return (scope + f" 覆盖 2023 年 {_number(100 * first.coverage_2023, 1)}%、"
            f"2024 年 {_number(100 * first.coverage_2024, 1)}% 的年度候选模型；"
            "固定权重取共同层两年模型数合并后的占比。示例：\n\n"
            + _table(["BBH 叶任务", "标准化 2024−2023 原始分差"], rows))


def _c3_summary(data):
    info = data["audit"].get("C3_measurement_compatibility", {})
    if not info:
        return "C3 与 C1 的逐项测度兼容性尚未完成。"
    records = info.get("C3_historical_record_status_counts", {})
    tasks = info.get("C3_historical_task_status_counts", {})
    years = info.get("years_lost_from_historical_extension", [])
    return (
        f"C3 的 {info.get('C3_leaderboard_rows', '未记录')} 条榜单记录与 C1 逐行核对；"
        f"{info.get('C3_historical_rows', '未记录')} 条 Historical 记录逐项比较。"
        f"历史整行状态：compatible {records.get('compatible', 0)}、"
        f"incompatible {records.get('incompatible', 0)}、"
        f"unknown {records.get('unknown', 0)}；"
        f"六任务单元状态：compatible {tasks.get('compatible', 0)}、"
        f"incompatible {tasks.get('incompatible', 0)}、"
        f"unknown {tasks.get('unknown', 0)}。"
        f"无法拼接的较早年份：{', '.join(map(str, years)) if years else '无'}。"
        "无协议证据的数值相近记录仍标 unknown；只有已证明同尺度的记录才可进入长期序列。"
    )


def _write_final(data):
    main, bridge, shapley, compute = (data[k] for k in
                                       ("main", "bridge", "shapley", "compute"))
    points = data["points"]
    modern = "tau" in points or "tau_years" in points
    method = "v1.2" if modern else "历史缓存方法"
    if not modern:
        text = f"""# 问题四历史缓存结果

此目录的前沿表没有 τ 阻尼情景字段，属于整理前的方法，不能作为《Q4_最终建模思路说明.md》的 v1.2 结果。旧结果仅供查阅；正式结果需从原始输入重跑。

{_scope(data['state'], data['verification'])}

历史缓存主模型：a={_number(main.get('a'), 6)}，b={_number(main.get('b'), 6)}，γ={_number(main.get('gamma'), 6)}。C6 High 桥接留一 RMSE {_number(bridge.get('macro_LOO_RMSE'))}，常数基线 {_number(bridge.get('constant_LOO_RMSE'))}。

旧口径预测表和贡献表应按同目录原始 JSON/CSV 查看，不能解释为新版对数可约 Loss、完整分布 Shapley、阻尼前沿或 500 次 Bootstrap 的产物。
"""
        (OUT / "final_report.md").write_text(text, encoding="utf-8")
        return text
    negative = (bridge.get("macro_LOO_RMSE", np.nan)
                >= bridge.get("constant_LOO_RMSE", np.nan))
    score = "未优于" if negative else "优于"
    post = data["posttrained_model"]
    if post is None:
        post_text = "后训练分组模型尚未保存。"
    elif post.get("coefficients") is None:
        post_text = ("后训练分组拟合支持不足（"
                     + str(post.get("status", "未标记"))
                     + "）；正式纪录预测不复制预训练系数。")
    else:
        post_text = ("后训练分组独立估计，支持状态："
                     + str(post.get("status", "已保存")) + "。")
    text = f"""# 问题四：能力演进与开源前沿

## 结果口径

本报告采用 {method} 结果。C1 六项 Benchmark 完整记录等权平均为 0–100 分综合能力；pretrained 与 chat/finetuned 分开处理。历史模型的规模参考只使用可核验的参数量 N 和训练 Token D。发布时间进入能力关系，提交时间约束历史回测可见性。开放权重资格由许可证及 C4 身份审计决定。

{_scope(data['state'], data['verification'])}

## 能力演进

从 Q2 冻结规模参数计算可约 Loss，再以 x = −log[(L₀(N,D) − E)/1] 构造规模坐标。主方程为 Ŝ = 100σ(a + bx + γt)，其中 b ≥ 0，γ 自由。时间项描述控制规模后的历史关联，不能解释为已识别的技术因果效应。拟合采用 0–100 分尺度 pseudo-Huber 损失（δ=4）和家族等权。

当前预训练主拟合系数：a={_number(main.get('a'), 6)}，b={_number(main.get('b'), 6)}，γ={_number(main.get('gamma'), 6)}/年。样本数 {_field(main, 'n', default='未记录')}，家族数 {_field(main, 'groups', default='未记录')}。{post_text}

{_lofo_table(data['lofo'])}

表中指标来自留一家族验证；高分区误差应结合 `tables/evolution_LOFO_predictions.csv` 单独检查。

## 2023–2024 历史贡献

在两期完整模型分布上做家族等权 Shapley。两项之和为模型解释的变化，观测与模型的差额保留为未解释剩余。模型解释变化绝对值小于 0.5 分时不报告不稳定份额。

{_contribution_table(data)}

观测变化 {_number(_field(shapley, 'actual_change_points', 'observed_change_points'))} 分，模型解释变化 {_number(shapley.get('modeled_change_points'))} 分。家族块 Bootstrap 成功次数：{_bootstrap_count(data)}。

## Loss–Benchmark 与 Q3 配置

C6 High 同源桥接共 {bridge.get('high_n', '未记录')} 对，六任务综合分留一 RMSE 为 {_number(bridge.get('macro_LOO_RMSE'))}，同折常数基线为 {_number(bridge.get('constant_LOO_RMSE'))}；桥接{score}常数基线。Medium 来源分层诊断，不跨 tokenizer 或验证集直接合并。Q3 条件映射使用其基于完整 N、D、Q、领域配比的冻结 Loss；主增分与相同 N、D、固定评估时间的纯规模参考配置相比。把质量/配比导致的同等 Loss 改善转成同等能力改善属于迁移假设。

{_q3_table(data['q3'])}

条件参考分和同条件增分均为情景计算，不是同总预算的实测 Benchmark 改进。High 经验支持范围之外不输出经验桥接绝对分。

## 未来 12/24 个月开源纪录

C4 对数训练算力的 0.9 分位趋势为 gC={_number(compute.get('gC'), 6)}/年。主情景将历史对数算力增速减半（ρC=0.5），非规模项用两年阻尼 D₂(h)=2(1−exp(−h/2))。结构增量 G=bωρCgC h+γD₂(h) 经历史成熟窗口校准的 w∈[0,1] 转为纪录路径；独立成熟窗口不足 3 个时正式 w=0。纪录路径保留已有最高分。

`archive_12m/24m` 从数据截止日 {T0.date()} 起算；`competition_origin_12m/24m` 是比赛起点后的目标日，但仍从该归档锚点外推，跨越的未观测空档不被当作新增真实成绩。

{_forecast_table(data)}

条件参数区间、历史纪录误差区间和未收缩结构潜力的情景范围含义不同，不应合并为一个置信区间。若历史纪录预测没有稳定胜过持平基线，正式结果以校准点预测及未收缩潜力共同呈现。

## 历史纪录回测

{_historical_summary(data['hindcast'])}

{_c3_summary(data)}

{_c8_summary(data['c8_standardized'])}

C8 任务级结果不改变六项综合分定义。完整审计见 `audit/` 与 `tables/C8_BBH24_*.csv`。
"""
    (OUT / "final_report.md").write_text(text, encoding="utf-8")
    return text


def _write_analysis(data):
    if "tau" not in data["points"] and "tau_years" not in data["points"]:
        text = ("# 历史缓存方法说明\n\n当前目录没有 v1.2 阻尼前沿字段。"
                "旧表用于追溯，不满足最终建模思路的正式结果口径。\n")
        (OUT / "现有结果分析报告.md").write_text(text, encoding="utf-8")
        return text
    bootstrap = data["bootstrap_draws"]
    n_bad = 0
    if bootstrap is not None and "modeled_change_points" in bootstrap:
        n_bad = int((bootstrap.modeled_change_points.abs() < 0.5).sum())
    q3 = data["q3"]
    numeric_key = ("high_numeric_range_support" if "high_numeric_range_support" in q3
                   else "high_support")
    outside = (int((~q3[numeric_key].astype(str).str.lower().isin(["true", "1"])).sum())
               if numeric_key in q3 else "未记录")
    source_unsupported = (int((~q3.high_source_support.astype(str).str.lower()
                               .isin(["true", "1"])).sum())
                          if "high_source_support" in q3 else "未记录")
    c8 = data["c8"]
    high_error = "未保存"
    high = data["lofo"][data["lofo"].model.eq("scale_time")]
    if len(high) and {"high_score_MAE", "high_score_n"}.issubset(high.columns):
        high_error = (f"{float(high.iloc[0].high_score_MAE):.3f} 分"
                      f"（n={int(high.iloc[0].high_score_n)}，"
                      f"阈值 {_number(high.iloc[0].high_score_cutoff)} 分）")
    text = f"""# 问题四结果分析与证据边界

## 数据与测度

六任务综合分只使用六项俱全的 C1 记录。{_c3_summary(data)} 逐行证据见 `audit/C3_historical_compatibility.csv` 与 `audit/C3_C1_historical_task_comparison.csv`。C8 BBH 24 任务对照表 `{FILES['c8']}` 共 {len(c8)} 行；任务级结果仅解释群体差异。

{_c8_summary(data['c8_standardized'])}

C2 发布时间用作年度轴，C1 提交时间只控制资料可见性；缺发布时间、参数量或 MoE 有效参数语义不清的模型不补值。标准化差异属于描述性比较，不是技术因果效应。

## 主演进拟合

家族外模型误差见 `{FILES['lofo']}`。高分区平均绝对误差为 {high_error}。训练规模坐标只由 N、D 构造；时间项承接未观测的架构、数据工程、质量及对齐变化，因而不能进一步归到某一种技术。

## 历史贡献

点估计与区间见 `{FILES['shapley']}`、`{FILES['shapley_intervals']}`。Bootstrap 中模型解释变化低于 0.5 分的次数为 {n_bad}；这些抽样的份额不应解释。负贡献或超出 0–1 的份额只要满足 Shapley 守恒，就应如实保留。

## 桥接支持

C6 High 局部桥接的 Loss、模型家族、tokenizer/验证集、模型类型和 Benchmark 范围决定经验支持。Q3 主配置有 {outside} 个不在 High 数值范围内，{source_unsupported} 个没有同源 Pythia Loss 证据。主增分是相同 N、D、固定评估时间下，完整 Q、配比相对纯规模参考的条件差；表中另有 quality-only 增分。它们来自 Q2/Q3 模型迁移假设，不能声称已由 C6 实证验证，也不是同总预算真实训练后的改进。Q1 凸包、Q2/Q3 外推、质量与配比支持应以 `{FILES['q3']}` 的逐行标记为准。

## 纪录预测与不确定性

历史起点每次重新构建可见样本、重拟合能力模型及 C4 趋势，并仅用已成熟旧窗口选 w；回测结果见 `{FILES['hindcast']}`。历史许可证与开放权重身份来自当前归档元数据，无法完整回溯到每个预测起点。主表把 ρC=0.5、τ=2 的校准纪录与 w=1 的结构性潜力同时列出。参数区间传播冻结 Q2 与家族/组织抽样；纪录误差只能由真实历史纪录残差估计；ρC∈{{0,0.5,1}}、τ∈{{1,2,∞}} 属于结构情景。三类量不可互换。

{_scope(data['state'], data['verification'])}
"""
    (OUT / "现有结果分析报告.md").write_text(text, encoding="utf-8")
    return text


def _write_integrated(data):
    if "tau" not in data["points"] and "tau_years" not in data["points"]:
        (OUT / "F_integrated_results.md").write_text(
            "# 历史缓存接口\n\n当前目录仅有旧方法缓存结果，不能用作 v1.2 最终模型的四问衔接结论。\n",
            encoding="utf-8")
        return
    text = """# 前三问与问题四的接口

Q1 提供冻结质量与领域坐标；Q2 提供纯规模参考 Loss 参数和完整的 N、D、Q、领域配比广义标度律；Q3 提供预算下的资源配置。问题四只用 N、D 对历史演进作规模归因，在 Q3 条件资源映射时使用完整变量。Q3 总成本不等同于 C4 训练 FLOPs。

问题四输出分别为：六任务综合分与家族外验证、两期完整分布 Shapley 贡献、C6 同源桥接与 Q3 同条件增分、C4 算力趋势与分组最高纪录预测。C3 测度兼容性和 C8 BBH24 逐任务分析分别作为验证与解释。

所有分数应按对应表中的支持和外推标记解释。输入来源、阶段状态和最终核验保存在同一运行目录的 audit/ 中。
"""
    (OUT / "F_integrated_results.md").write_text(text, encoding="utf-8")


def _write_interface(data):
    files = {**FILES, **{key: path for key, path in OPTIONAL.items() if _exists(path)}}
    files = {key: path for key, path in files.items() if _exists(path)}
    modern = "tau" in data["points"] or "tau_years" in data["points"]
    interface = {
        "version": "Q4-v1.2" if modern else "Q4-historical-cache",
        "seed": SEED,
        "data_cutoff": str(T0.date()),
        "result_origin": data["state"].get("mode", "unknown"),
        "files": files,
        "main_evolution": data["main"],
        "main_compute": data["compute"],
        "prediction_meanings": {
            "empirical_high_bridge": "C6 High 同源范围内的局部检验",
            "q3_conditional": "固定类型、时间和参考配置下的模型情景增分",
            "frontier_calibrated": "历史成熟窗口校准的纪录点预测",
            "frontier_structural": "w=1 的条件潜力，不是正式点预测",
        },
        "known_limits": {
            "causal_technology_effect_identified": False,
            "quality_mix_loss_to_benchmark_transfer_empirically_identified": False,
            "future_record_accuracy_guaranteed": False,
        },
    }
    save_json(OUT / "q4_named_interface.json", interface)
    save_json(OUT / "models/q4_named_interface.json", interface)


def run(verification=None):
    data = _load(verification)
    final = _write_final(data)
    analysis = _write_analysis(data)
    _write_integrated(data)
    _write_interface(data)
    return {
        "final_report": "final_report.md",
        "analysis_report": "现有结果分析报告.md",
        "mode": data["state"].get("mode", "unknown"),
        "final_characters": len(final),
        "analysis_characters": len(analysis),
        "data_cutoff": str(T0.date()),
        "external_data_added": False,
    }
