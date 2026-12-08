"""从现有 CSV/JSON 生成易读实施报告与结果分析；不读取缺失的原始数据，不训练。"""
from __future__ import annotations
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from . import runtime as rt

MACRO='equal_weight_13_target_mean'
DATASETS=['test_1m','test_60m','test_1B','est_10b','est_70b']
LABELS={'test_1m':'1M 真实检验','test_60m':'60M 真实检验','test_1B':'1B 真实检验',
        'est_10b':'10B 估算压力测试','est_70b':'70B 估算压力测试'}


def table(headers, rows):
    def cell(x):return str(x).replace('|','／').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(cell,headers))+' |',
                      '| '+' | '.join('---' for _ in headers)+' |']+
                     ['| '+' | '.join(map(cell,row))+' |' for row in rows])


def _csv(name):return pd.read_csv(rt.OUTPUT/'tables'/name)

def _json(rel):return json.loads((rt.OUTPUT/rel).read_text(encoding='utf-8'))

def _link(path):return Path(os.path.relpath(rt.ROOT/path,rt.OUTPUT)).as_posix()


def _conflict_summary():
    """Read the completed conflict module; never infer Q* from old Q diagnostics."""
    docs=pd.read_parquet(rt.OUTPUT/'intermediate'/'quality_conflict_resolved.parquet')
    domains=_csv('quality_conflict_domains.csv')
    classes=_csv('quality_conflict_classes.csv')
    classes=classes[classes.conflict_class.astype(str).isin(list('ABCD'))].set_index('conflict_class')
    thresholds=docs.groupby('domain',sort=False).J_domain_p95.first()
    domain_table=table(
        ['质量领域','文档数','A1 J-P95 阈值','高冲突率','A / B / C / D 占比','平均 Q','平均 Q*','平均变化'],
        [(r.domain,f'{int(r.n_documents):,}',f'{thresholds.loc[r.domain]:.4f}',
          f'{r.conflict_rate:.2%}',
          ' / '.join(f'{getattr(r,c+"_rate"):.2%}' for c in 'ABCD'),
          f'{r.Q_mean:.4f}',f'{r.Q_star_mean:.4f}',f'{r.Q_to_Qstar_mean_change:+.5f}')
         for r in domains.itertuples()])
    labels={'A':'真实负面冲突：非补偿门控','B':'结构性冲突：保持 Q',
            'C':'评价器分歧：异常 scorer 降权','D':'其他冲突：主要来源统一降权'}
    class_table=table(
        ['类别及消解','文档数','占全部文档','占高冲突文档','平均 Q','平均 Q*','平均变化'],
        [(f'{c} — {labels[c]}',f'{int(classes.loc[c,"n"]):,}',
          f'{classes.loc[c,"share_all"]:.2%}',f'{classes.loc[c,"share_high_conflict"]:.2%}',
          f'{classes.loc[c,"Q_mean"]:.4f}',f'{classes.loc[c,"Q_star_mean"]:.4f}',
          f'{classes.loc[c,"mean_change"]:+.5f}')
         for c in 'ABCD' if c in classes.index])
    n_high=int(docs.high_conflict.sum())
    n_all=len(docs)
    cd=docs[docs.conflict_class.astype(str).isin(['C','D'])]
    n_cd_up=int((cd.Q_star.to_numpy(float)>cd.Q.to_numpy(float)+1e-12).sum())
    return {'domain_table':domain_table,'class_table':class_table,
            'n_all':n_all,'n_high':n_high,'high_rate':n_high/n_all,
            'n_cd_up':n_cd_up}


def write_reports() -> None:
    """所有数值从当前目录读取；旧结果的问题用独立说明保留，不伪装成已经全部重算。"""
    identity=_json('audit/identity_report.json')
    hp=_json('models/selected_hyperparameters.json')
    q=_csv('quality_domains.csv');q=q[q.stratum.eq('joint_unique')]
    conflict=_conflict_summary()
    metrics=_csv('frozen_model_metrics.csv');macro=metrics[metrics.target.eq(MACRO)].set_index('dataset')
    ext=_csv('extension_stability_old_new.csv')
    sens=_csv('quality_sensitivity.csv')
    mapping=_csv('mapping_assumptions.csv')
    status_path=rt.OUTPUT/'audit/refactor_stage_status.json'
    status=_json('audit/refactor_stage_status.json') if status_path.exists() else {}
    map_fixed=status.get('mapping_aligned_by_domain_name',False)
    effect_fixed=status.get('effect_delta_mask_fixed',False)
    snapshot_note=('本目录已记录重构后各阶段的运行状态；是否完成全部原始数据复跑，应以 `audit/refactor_stage_status.json` 为准。'
                   if 'audit' in status.get('completed',{}) else
                   '本报告读取的是已有输出或缓存产物，不代表这次重新读取原始 A1–A18 并完成全流程训练。')
    qtable=table(['质量领域','文档数','平均 Q','中位数 Q','中间 90% 文档的 Q 范围'],
        [(r.domain,f'{int(r.n):,}',f'{r.Q_mean:.4f}',f'{r.Q_p50:.4f}',f'{r.Q_p05:.4f}–{r.Q_p95:.4f}') for r in q.itertuples()])
    mtable=table(['数据集','样本数','平均绝对误差 MAE','均方根误差 RMSE','R²','排序相关 Spearman'],
        [(LABELS[k],int(macro.loc[k,'n']),f"{macro.loc[k,'MAE']:.6f}",f"{macro.loc[k,'RMSE']:.6f}",
          f"{macro.loc[k,'R2']:.6f}",f"{macro.loc[k,'Spearman']:.6f}") for k in DATASETS])
    extable=table(['领域','A1 平均 Q','扩展新增平均 Q','去重合并平均 Q','新增减原样本'],
        [(r.domain,f'{r.Q_old:.6f}',f'{r.Q_new:.6f}',f'{r.Q_full_direct:.6f}',f'{r.Q_mean_difference_new_minus_old:+.6f}') for r in ext.itertuples()])
    actual_model=_json('models/frozen_main_model.json')
    primary=macro.loc['test_1m'];chosen=hp['chosen']
    issues=[]
    if not map_fixed:issues.append('旧版质量映射没有按领域名称重排，部分配比份额与质量值错位。旧 `qmix_*.parquet`、覆盖率表及对应图不能直接作为可靠结论。重构代码已修正，但这里保留的历史数据不会自动变成修正后的数据。')
    else:issues.append('本目录已经完成按领域名称对齐的映射复算；仍须把未映射领域保留为未知，不能把映射假设当成实测质量。')
    if not effect_fixed:issues.append('旧版“1 个百分点替代效应”汇总时误用了“至少有 2 个百分点可转出”的样本筛选条件，导致点估计、样本数与部分区间/支持检查口径不一致。正式使用替代效应表前，应运行重构后的 `06_check_mixture.py`。')
    else:issues.append('本目录已经完成替代效应筛选条件修正后的重算；这些结果仍然只是冻结模型给出的对照变化，不是因果实验。')
    bugblock='\n\n'.join(issues)
    review_path=rt.OUTPUT/'review/blind_review_template.csv'
    nreview=len(pd.read_csv(review_path)) if review_path.exists() else 0
    final=fr'''# 问题一实施报告：数据质量怎样评价，训练数据怎样搭配

> 范围：F 题问题一。依据为原项目的评分与回归实现、已保存模型和结果表。{snapshot_note}

## 一、这项工作做了什么

问题一包含两条任务线。第一条线查看每篇训练文本的 22 个质量指标，为文本和所属领域给出可比较的基础质量分 Q，并在冲突消解后得到 Q*。第二条线利用已经完成的配方实验，学习“17 类数据各占多少比例”与“13 个验证领域的 Loss”之间的关系。Loss 越低，表示模型在相应验证文本上的预测误差越小。

本项目没有重新训练大语言模型，也没有在这里完成问题二的广义标度律、问题三的预算优化或问题四的能力预测。它交付的是质量分、冲突分析、配比预测模型，以及支持这些结果的数据核查和稳定性检查。

**先确保没有重复计算同一份文本。** 历史审计中，A1、A2、A3 分别包含 {identity['sources']['A1']:,}、{identity['sources']['A2']:,}、{identity['sources']['A3']:,} 条来源记录，共 {identity['source_rows']:,} 条。按“领域 + 文档编号”合并后，有 {identity['unique_documents']:,} 份不同文档。A1 与扩展集之间有 {identity['overlap_documents']:,} 份重叠文档，记录的质量字段差异数为 {identity['overlap_field_mismatches']}。因此，既保留每条来源记录供追溯，也避免把重复文档当成新的独立样本。

配比表与 Loss 表通过 `index` 一一连接，并按领域名称对齐。原始比例因小数舍入不一定刚好加起来等于 1；程序将每个比例除以该行总和，让总和恢复到 1，同时保留原来为 0 的比例。配比侧有 17 个输入领域，Loss 侧只有 13 个输出领域，不能按表格位置强行一一对应。

数据核查依据：`audit/identity_report.json`、`audit/A1_A18_inventory.csv`、`audit/recipe_identity_relations.json` 和各 `mixture_audit_*.csv`。这些历史文件不等于本次重新验证了未提供的原始文件。

## 二、如何得到质量分，结果怎样理解

### 1. 先统一评分规则，再评价新数据

代码先处理 8 个列表型指标和 14 个数字型指标。FineWeb-Edu 取首值除以 5 并截断；广告和流畅度取第二类 softmax 概率；四个 ModernBERT 指标取 softmax 后的等级期望再除以 5。QuRating 四维分别用 A1 midcdf 转换，再对专业度用 a=3 饱和，最后以 λ=0.2 惩罚四维内部冲突。最终所有指标都按“值越高，当前规则下越有利”参与评分。

评分参考只用 A1 建立，而且让七个质量领域各占七分之一权重。这样做的目的，是不让样本特别多的领域决定整把评分尺子。参考建立后保持不变，再用同一规则评价扩展数据；新增数据不会反过来改变原先的尺子。

组内冗余分析采用现有实现的逐领域 Spearman 相关性、有效领域等权汇总及 0.85 相似度阈值的完全链接聚类。逐领域相关性、汇总相关性、簇和各指标权重分别保存在 `tables/quality_redundancy_correlations_by_domain.csv`、`tables/quality_redundancy_correlations.csv`、`models/quality_reference_fit.json` 和 `tables/quality_indicator_weights.csv`。阈值与链接方式是保留的现有实现设定；建模规范未给出它们的具体数值。

22 个指标分成五组：**知识与教育价值、可读性、清洁度、文本结构、目标语料适配**。五组各占 20%。在每一组内，程序检查哪些指标高度相似，减少同类信息被重复计权的风险。字数和句数按 A1 P5/P90 做 log1p 截断归一化；重复指标取反向 A1 midcdf；格式指标看同领域 A1 分位位置是否异常。

最后采用几何方式综合：当一部分指标很好、另一部分明显偏弱时，优势不能完全抵消短板。这与简单加权平均不同。这里的 Q 是**这套固定评价规则给出的文本训练可用性指数**，不是“有多少概率合格”，也不是“训练后一定能提高多少能力”。

### 2. 七个领域的评分结果

{qtable}

来源：`tables/quality_domains.csv` 中 `stratum=joint_unique`。这里的“中间 90% 范围”是文档分数的第 5 至第 95 百分位，**不是领域均值的置信区间**。

在当前规则下，arxiv 的平均 Q 较高，github 较低。但不能据此说“代码没有训练价值”或“任何模型都应该多用论文、少用代码”。这些分数反映的是当前指标、领域分组和综合方式的共同作用，是否有助于具体训练任务还需要配比实验或其他检验。book 只有 171 份文档，对其总体结论尤其要谨慎。

少量缺失记录没有直接删除。原结果中有 19 份文档各缺失一个质量指标；程序在统一后的指标层面，用 A1 中同领域的中位数暂时填补，并另外保留缺失位置、Q 的下界和上界。单份文档的分数与定位见 `intermediate/quality_scored_unique.parquet`。

### 3. 指标发生分歧时，项目怎样处理

冲突强度与冲突原因需要分开判断：J 度量同一篇文本的指标长短板；异常评价器分歧只在后续 C 类判定中使用。A、B、C、D 是互斥的冲突类别，不是基础 Q 阶段的旧诊断量。

本阶段在不改变基础 Q 的前提下，按《质量冲突消解.md》计算 AM–GM gap \(J\)，用各领域 A1 的 J 第 95 百分位识别高冲突，再用冲突贡献 \(r\)、方向 \(s\) 和领域分位 \(q\) 定位来源。{conflict['n_all']:,} 篇去重文档中有 {conflict['n_high']:,} 篇被标为高冲突（{conflict['high_rate']:.2%}）。每篇高冲突文档按照 A>B>C>D 只归一类、只消解一次；其余文档保持 \(Q^*=Q\)。

{conflict['class_table']}

A 类对真正触发的广告、洁净度和重复缺陷实施非补偿门控；B 类保留基础 Q；C 类定位异常 scorer 后定向降权；D 类对主要冲突来源统一降权。重新归一化局部权重后，C/D 类可以出现 \(Q^*>Q\)；当前文档尚未决定是否限制这一现象，所以实现没有额外截断。本次 C/D 类中有 {conflict['n_cd_up']:,} 篇 \(Q^*>Q\)。样本级结果、领域级结果和类别汇总分别保存在 `intermediate/quality_conflict_resolved.parquet`、`tables/quality_conflict_domains.csv`、`tables/quality_conflict_classes.csv`。

{conflict['domain_table']}

目前保存了 {nreview} 条人工复核模板，但审阅者评分尚未完成，所以没有据此报告人工准确率、一致性或相关性。A1 原始文件含 `content`；A2/A3 新增记录不含原文，只有定位信息，不能靠当前模板恢复这些文本。评分高低与现实文本质量之间的对应，仍需要补做人工验证。

### 4. 扩展集是否改变了主要判断

{extable}

来源：`tables/extension_stability_old_new.csv`。arxiv 和 github 的扩展新增数据与 A1 的均值差别较小，支持“在固定评分规则下，原样本与扩展样本的平均结果接近”。但 A1 与扩展集存在已确认的重叠，所以比较时将旧文档和新增文档分开处理，没有把重复记录当作额外独立证据。

代码还保存了 500 次文档重抽样、来源连续行分块重抽样、{len(sens)} 组评分规则变化和 20 次参考重抽样的结果。**数据增多后均值接近，不等于换一套评分规则后结论仍不变。** 后者需要单独看 `tables/quality_sensitivity.csv`。

## 三、如何从配比预测 Loss，模型表现怎样

### 1. 模型使用哪些信息

模型把一个配方表示成 17 个比例，输出 13 个验证领域的 Loss。为了表达“少量加入某领域”和“两个领域同时出现”的影响，代码使用三类特征：17 个原始比例、17 个对零值也可计算的对数变换、136 个两两乘积，共 170 个特征。随后通过带约束强度的回归方法，避免把训练样本中的偶然波动全部记住。

参数只用 A4/A5 的 512 个训练配方选择。程序把训练数据分成五份，轮流用四份学习、一份比较，共比较 80 组参数。每次所需的缩放参数也只从当次训练部分计算。选择时不是机械追求最低误差，而是在误差足够接近最低值的候选中，优先选较简单的模型；这就是原报告的 one-SE 规则。

本次重跑的主模型选择为 `tau={chosen['tau']}`、`lambda={chosen['lambda']}`、`kappa={chosen['kappa']}`。最小交叉验证误差为 {hp['best_minimum']['mean_mse']:.6f}，选中模型为 {chosen['mean_mse']:.6f}。这两个数是标准化后的 13 目标平均验证误差，不是下面表格的原始 Loss RMSE。选中模型的各折平均有效自由度为 {chosen['mean_df']:.2f}；全训练集重拟合后的相应值为 {actual_model['df']:.2f}，两者口径不同。

确定参数后，程序用全部训练配方重新拟合并冻结模型。A6–A11 的观测检验数据及 A12–A15 的估算数据没有参与这次选参。来源：`models/selected_hyperparameters.json`、`models/frozen_main_model.json` 和 `tables/main_cv_grid.csv`。

### 2. 先看能否预测数值，再看能否排对优先顺序

{mtable}

来源：`tables/frozen_model_metrics.csv` 中 `target=equal_weight_13_target_mean`。先对每个配方的 13 个 Loss 求等权平均，再计算这些指标；**不是把 13 个领域各自的 R² 再取平均**。

**同尺度结果较好。** 在 1M 检验集上，综合 Loss 的 MAE 为 {primary.MAE:.4f}，RMSE 为 {primary.RMSE:.4f}，R² 为 {primary.R2:.4f}，排序相关为 {primary.Spearman:.4f}。这支持它在当前数据范围内识别较优配方，并近似预测对应的综合 Loss。

**跨尺度只能有限迁移。** 将同一套 1M 公式直接用于 60M 或 1B 时，绝对误差很大，R² 变成明显负值。这表示它不能直接当成这些更大规模模型的 Loss 预测公式。不过排序相关仍为正，说明对“哪些配方相对更好”还保留了一部分信息。数值预测准不准与排序是否有用，是两个不同问题。

**估算压力测试出现反向排序。** 在 10B、70B 估算表上，综合排序相关为负，说明当前小模型规律与这两份估算表不一致。估算表不是实际大模型训练观测，因此既不能把这里的失败隐藏掉，也不能据此断言真实大模型一定会出现同样的反转。

### 3. 质量信息如何连接到配比，领域影响如何分析

七个质量领域与十七个配方领域不是一一对应。现有映射将 6 个领域视为直接或近似对应，另外 11 个保持未知。映射出来的质量值是有条件的假设，不是对十七个领域重新做了独立质量测量。代码给未知部分保留区间，另列中性、范围和偏差情景，没有把未知值偷偷当作 0。

主回归没有额外加入一个自由的 `Q_mix` 变量，因此没有证明“Q_mix 在配比之外还能带来独立预测收益”。对于某一领域占比增加的影响，程序明确从另一个领域减去同样份额，比较替代前后的预测 Loss，维持所有比例之和为 1。这是**模型内的配方对照，不是因果实验，也没有求出全局最优配方**。

## 四、哪些地方已经有证据，哪些还不能直接使用

比较可靠的部分，是数据去重与配对的留痕、固定评分下的领域汇总，以及同尺度保留集上的配比预测。主要边界是：人工文本评分尚未完成；Q 对部分规则选择敏感；跨尺度绝对 Loss 未校准；大尺度估算表不等于实测；映射存在未知部分。

本次代码核对还发现以下后处理问题，不能只改报告措辞而忽略：

{bugblock}

另外，原版有一组最后追加的敏感性情景遗漏了排名字段；重构只补齐该字段，不改变其 Q 数值。“温度敏感性”分支还同时改变了分位数转换，因而不能把全部变化都归因于温度。更完整的影响范围见 [代码审查与重构记录]({_link('docs/代码审查与重构记录.md')})。

原始项目的测试日志记载 12 项测试通过，这是历史记录。本次重构进行了哪些新检查、哪些没有运行，单独写在 [验证记录]({_link('checks/验证记录.md')})，不与旧测试记录混写。

## 五、怎样继续复现和使用

从原始数据开始，应先补齐 A1–A18，再依次运行数据审计、质量评分、配比训练、质量稳定性检查、领域映射、配比稳定性检查、制图和报告生成。完整命令见 [复现顺序清单]({_link('docs/复现顺序清单.md')})。

暂时没有原始数据时，可以读取已有 CSV、JSON 和中间结果，检查已保存模型与预测是否一致；但不能将这种缓存复算写成原始数据完整复现。默认新结果写入 `runs/reproduction/`，包内 `outputs/` 留作原结果对照。若只想重新生成本报告，可指定已有输出目录运行 `python scripts/08_write_reports.py --output-dir outputs`。

**概括而言：当前项目完成了质量评分与配比预测的主要计算链条，同尺度预测有较好证据；质量真实性、跨尺度使用和部分后处理结果仍有明确限制。**
'''
    (rt.OUTPUT/'final_report.md').write_text(final,encoding='utf-8')
    _write_analysis(q,macro,metrics,ext,sens,mapping,mtable,qtable,extable,bugblock,snapshot_note,conflict)


def _write_analysis(q,macro,metrics,ext,sens,mapping,mtable,qtable,extable,bugblock,snapshot_note,conflict):
    dsir_change=float(sens.loc[sens.sensitivity.eq('DSIR_global_CDF_no_length_adjustment'),
                                'Q_max_abs_change'].iloc[0])
    refit=_csv('quality_reference_refit_resample20.csv')
    refit_min=float(refit.Q_max_abs_change.min())
    refit_max=float(refit.Q_max_abs_change.max())
    sen_names=['DSIR_global_CDF_no_length_adjustment','equal_group_arithmetic','A1_unweighted_sample_reference_vs_domain_balanced',
               'group_A_weight_x0.5','remove_fluency_applicability_pressure_test']
    st=sens.set_index('sensitivity')
    sentable=table(['规则变化','单份文档 Q 的最大绝对变化','全部文档 Q 的平均变化'],
        [(n,f"{st.loc[n,'Q_max_abs_change']:.4f}",f"{st.loc[n,'Q_mean_change']:+.4f}") for n in sen_names if n in st.index])
    controls=_csv('fixed_control_metrics.csv')
    control_rows=[]
    for key,label in [('linear','线性对照'),('quadratic','二阶对照'),('main_no_interaction','去交互项对照')]:
        d=controls[(controls.control==key)&(controls.dataset=='test_1m')&(~controls.target.eq(MACRO))]
        control_rows.append((label,f'{d.MAE.mean():.6f}',f'{d.RMSE.mean():.6f}',f'{d.R2.mean():.6f}',f'{d.Spearman.mean():.6f}'))
    main=metrics[(metrics.dataset=='test_1m')&(~metrics.target.eq(MACRO))]
    control_rows.append(('主模型',f'{main.MAE.mean():.6f}',f'{main.RMSE.mean():.6f}',f'{main.R2.mean():.6f}',f'{main.Spearman.mean():.6f}'))
    controltable=table(['模型','13 个领域 MAE 的平均','13 个领域 RMSE 的平均','13 个领域 R² 的平均','13 个领域排序相关的平均'],control_rows)
    rank=_csv('rank_regret_test_1m.csv').set_index('target')
    rounding=_csv('rounding_sensitivity_summary.csv');rounding=rounding[rounding.dataset.eq('test_1m')]
    roundtable=table(['扰动情景','平均预测变化','最小排序相关'],
        [(r.scenario,f'{r.macro_prediction_mae_change_mean:.6f}',f'{r.rank_spearman_min:.6f}') for r in rounding.itertuples()])
    boot=_csv('mixture_model_bootstrap300_summary.csv').set_index('dataset').loc['test_1m']
    nointer=controls[(controls.control=='main_no_interaction')&(controls.dataset=='test_1m')&(~controls.target.eq(MACRO))].RMSE.mean()
    relative_gain=1-main.RMSE.mean()/nointer
    fixednote='现有映射覆盖率文件记录的是错位计算后的值，不能原样引用。'
    status=rt.OUTPUT/'audit/refactor_stage_status.json'
    stage_status=json.loads(status.read_text(encoding='utf-8')) if status.exists() else {}
    mapping_done=bool(stage_status.get('mapping_aligned_by_domain_name') and 'mapping' in stage_status.get('completed',{}))
    effects_done=bool(stage_status.get('effect_delta_mask_fixed') and 'model-checks' in stage_status.get('completed',{}))
    if mapping_done:
        fixednote='此目录的映射已按领域名称重算；其覆盖率仍只表示可映射的配方份额，不表示质量分的准确率。'
        mapping_detail=('当前 `tables/mapping_coverage.csv` 与 `intermediate/qmix_*.parquet` 已按领域名称重新生成。'
                        '六个已映射领域在 1,214 条已保存配方中的平均份额为 56.7342%；旧版错位计算约为 43.0481%。'
                        '11 个未映射领域仍保持未知；这也不是对原始 A16 的重新审计。')
        mapping_followup=('本目录的 Q_mix 区间、映射偏差情景和覆盖率图已重新生成。'
                          '它们仍取决于六个领域的映射假设，不能直接当作问题二的已验证输入。')
    else:
        mapping_detail=('基于现有配方中间表的只读核对显示，旧代码的已知覆盖率约为 43.0481%；'
                        '按正确六个领域名称定位后约为 56.7342%。后一个值只是修正预览，'
                        '不是重新审计原始 A16，也没有覆盖未知映射的真实质量。'
                        '证据位于项目的 `checks/mapping_order_check.csv`。')
        mapping_followup=('Q_mix 区间、映射偏差情景和覆盖率图需要重新生成；'
                          '不能沿用旧数值再写成问题二的可靠输入。')
    if effects_done:
        effect_detail=('原版 1 个百分点替代效应误用了 2 个百分点的样本筛选条件。'
                       '本目录已运行 `06_check_mixture.py`，按 1 个百分点条件重新生成'
                       ' `tables/exact_replacement_effects.csv`、`tables/replacement_convex_hull_support.csv`'
                       ' 和对应的 Bootstrap 区间；272 组有向替代的支持样本数现已一致。'
                       '历史修正预览见项目 `checks/replacement_effect_mask_check.csv`，不应与本目录的新结果混用。')
    else:
        effect_detail=('原版 `exact_replacement_effects.csv` 与 `replacement_convex_hull_support.csv`'
                       ' 的 272 组有向领域替代支持样本数不一致：1 个百分点效果误用了'
                       ' 2 个百分点的筛选条件。重构已修正代码，但这里仍只是历史修正预览；'
                       '正式使用前须重跑 `06_check_mixture.py`。'
                       '证据见项目 `checks/replacement_effect_mask_check.csv`。')
    postprocessing_intro=('这两处后处理问题已在本目录按修正逻辑重算；历史包结果应与本目录的新产物区分。'
                          if mapping_done and effects_done else
                          '这两处不参与主模型训练和保留集预测；涉及映射和替代效应的历史结论需要重算。')
    postprocessing_conclusion=('旧版质量映射和替代效应后处理问题已重算；映射仍含未知域，替代效应仍是模型内对照。'
                               if mapping_done and effects_done else
                               '质量映射和替代效应的历史后处理问题仍需重算后才能用于后续建模或论文结论。')
    analysis=fr'''# 现有结果分析报告：哪些结论成立，哪些需要补证据

> 分析依据：本项目已有表格、模型参数、审计记录和源代码。{snapshot_note} 本文将“产物中记录的数值”“从这些数值得到的解释”“代码问题导致的限制”分开说明；没有补造原始数据或人工标签。

## 一、先给结论

**当前最有支持的结论，是配比模型在 1M 同尺度独立检验集上有效；它尚不能直接预测更大模型的绝对 Loss。** 质量评分部分已覆盖去重后的 261,086 份文档，扩展数据与原样本的平均结果接近，但分数是否代表真实训练价值，还没有人工评分或独立训练实验的充分验证。

另外，本次核查确认了两个会影响后处理结果的旧版代码问题：质量映射按错顺序使用，以及 1 个百分点替代效应的筛选条件混用。这两处不参与主模型训练和保留集预测，不能因此否定 1M 预测指标。{postprocessing_intro}

## 二、数据与质量评价：覆盖完整，但分数有明确的适用前提

### 1. 数据处理做到了什么

历史审计记录了 272,505 条来源行、261,086 份唯一文档和 11,419 份重叠文档。重叠文档的质量字段逐项比较没有记录到差异。保留来源行和去重文档两个层次，是为了同时满足“全量读取”与“不能重复计数”。对应证据在 `audit/quality_identity_audit.json` 和 `audit/identity_report.json`。

A1 不是与扩展集完全独立的一套外部实验：arxiv、github 的抽样编号还与扩展文件前缀对应。因此，旧样本和完整扩展集不能简单当成两个独立总体来增加证据强度。本项目把旧文档与新增文档分开重抽样，这个处理方向与已保存的数据关系一致。

`audit/A17_vs_A18_full_scan.csv` 还保留了 A17 的摘要与 A18 全量扫描之间的逐领域比较。由于原始文件没有在本次上传中提供，这只能作为历史核查记录，而不是本次重新逐行审计 A18 的证明。

### 2. 领域分数怎样看

{qtable}

来源：`tables/quality_domains.csv`，仅取 `joint_unique` 层。平均 Q 从高到低的顺序不应直接改写为“最值得训练的数据领域排序”。Q 包含固定的指标选择、五组等权和几何综合；它衡量的是这些约定下的可用性，而不是训练收益。

arxiv 在当前知识/教育与可读性指标上较高，但适配分并不是同时最高；github 的可读性和目标语料适配分较低，会通过几何综合拉低总分。这是对分项结果的解释，不能进一步推断所有代码文本都低质量。book 的样本只有 171 条，明显少于其他主要领域；其均值与其他领域接近，不代表精度相同。

### 3. 冲突识别、分类与差异化消解

冲突模块从已确定的基础 Q 出发，计算 22 项效用的 AM–GM gap \(J\)。超过所属领域 A1 第 95 百分位的 {conflict['n_high']:,} 篇文档进入来源定位，占 {conflict['n_all']:,} 篇去重文档的 {conflict['high_rate']:.2%}。根据 \(r_{{ij}}\)、\(s_{{ij}}\)、\(q_{{ij}}\) 组成主要冲突来源集合，再按 A>B>C>D 的优先级单标签分类、只执行一次消解。低于或等于阈值的文档保持 \(Q^*=Q\)。

{conflict['domain_table']}

{conflict['class_table']}

来源：`intermediate/quality_conflict_resolved.parquet`、`tables/quality_conflict_domains.csv` 和 `tables/quality_conflict_classes.csv`。A 类使用真正触发的硬缺陷做非补偿门控；B 类认定为白名单领域的结构性冲突并保持 Q；C 类对疑似异常 scorer 定向降权；D 类按贡献对主要冲突指标统一降权。C 和 D 重新归一化权重后可能提高评分，本次共有 {conflict['n_cd_up']:,} 篇 C/D 文档满足 \(Q^*>Q\)。规范对此尚未最终定稿，当前没有强行截断为 \(Q^*\le Q\)。这些阈值、白名单和参数是建模规则，不是数据天然自带标签。

### 4. 扩展结果稳定，不代表评分规则不敏感

{extable}

来源：`tables/extension_stability_old_new.csv`。这支持的是固定规则下的领域均值接近，不是每一份新增文档都接近，也不是保证质量分等于真实训练价值。`quality_document_bootstrap500.csv` 中的均值区间同样以评分函数固定为条件。

{sentable}

来源：`tables/quality_sensitivity.csv`。其中，取消 DSIR 长度条件转换后，一些文档的 Q 最大变化为 {dsir_change:.3f}；改用算术综合时，分数整体升高。它说明**结果对评分定义有实质依赖**，不能只因为扩展均值差很小就概括为“整个质量模型非常稳健”。

需要补充区分：表中的平均变化按全部文档计算，而不是七个领域等权计算；因此文档最多的 github 对该平均值影响较大。20 次参考重抽样里，单份文档的最大变化介于 {refit_min:.3f}–{refit_max:.3f}，说明“平均稳定”和“个体稳定”不是同一回事。

代码中“softmax_0.5 / softmax_2.0 / softmax_argmax”不仅改了温度或解码方式，还把解码分数再次做了经验分位转换，而主评分部分对这些分数未做相同转换。所以这几组结果是组合变化，不能只解释为温度效应。重构暂时保留这些实验定义，并在文档中说明，而不是静默换一套算法。

### 5. 人工验证仍然缺失

`review/blind_review_template.csv` 是待填写的模板。没有两位审阅者的完成评分，便不能报告人工准确率、评分一致性或“高 Q 一定高质量”。A2/A3 新增记录不含原文，这也是当前无法直接完成全部文本核验的实际限制。查看器的定位功能不能解决原文不存在的问题。

## 三、配比模型：同尺度的数值与排序都有证据，但不能过度推广

### 1. 主模型与对照模型比较

{controltable}

来源：`tables/frozen_model_metrics.csv` 中 1M 的 13 个逐目标行，以及 `tables/fixed_control_metrics.csv`。这里为了与对照表保持相同口径，先对每个领域计算指标，再对 13 个领域求平均。它与下一节“先平均 Loss 再算指标”的综合口径不同。

主模型的逐领域平均 RMSE 约为 0.1637，线性和二阶对照约为 0.4549、0.4415，去交互项对照约为 0.1879。相对于去交互项对照，主模型该指标降低约 {relative_gain:.1%}。这提供了“所采用的非线性表达和组合项在当前 1M 数据上有帮助”的证据，但不是某种模型对所有规模都更好的证明。

模型训练与参数选择只用 A4/A5；80 个候选、五折划分和 one-SE 选择均有保存。交叉验证误差是标准化目标后的平均平方误差，不应与保留集原始 Loss 的 RMSE 直接比较。

### 2. 综合指标与实际选配方能力

{mtable}

来源：`tables/frozen_model_metrics.csv` 的 `equal_weight_13_target_mean` 行。1M 的综合 RMSE 为 {macro.loc['test_1m','RMSE']:.6f}，R² 为 {macro.loc['test_1m','R2']:.6f}，排序相关为 {macro.loc['test_1m','Spearman']:.6f}。综合误差小于逐领域平均误差并不矛盾：先对领域求平均，部分方向不同的误差可能抵消，因此必须同时保留逐领域检查。

在 1M 的综合目标上，预测前 10 名与观测前 10 名重合 {int(rank.loc[MACRO,'top10_overlap_count'])} 个，预测最优配方对应的观测损失差为 {rank.loc[MACRO,'regret_top1']:.6f}。这说明它在**这份 256 个候选配方组成的检验集合内**具有选优价值，不能扩大为“找到了整个连续配比空间的全局最优”。来源：`tables/rank_regret_test_1m.csv`。

同时，`dm_mathematics` 的前 5 名和前 10 名重合率均为 0，而预测最优的损失差约为 {rank.loc['dm_mathematics','regret_top1']:.4f}。这说明综合结果好并不代表每个领域的最佳几个配方都能精确识别。排名集合不重合与损失差大小也要同时看，不能只挑一个指标。

### 3. 已有不确定性检查能说明什么

训练配方重抽样 300 次后，1M 综合 RMSE 的中位数为 {boot.macro_RMSE_boot_median:.6f}，相应百分位范围为 {boot.macro_RMSE_boot_ci_low:.6f}–{boot.macro_RMSE_boot_ci_high:.6f}。来源：`tables/mixture_model_bootstrap300_summary.csv`。这些重抽样固定了选中的超参数，主要反映训练配方样本变化，不覆盖重新选模型、跨规模变化、未知数据源误差等全部风险。

{roundtable}

来源：`tables/rounding_sensitivity_summary.csv`，1M 行。非零比例的小幅舍入扰动对综合预测影响较小；把原来的 0 改为微小正数时，平均变化约 0.0696，接近原综合 MAE 的量级，而排序仍较稳定。因此，**真实未使用某领域的 0，和因记录精度被舍入为 0，不能随意混为一谈**。这也是当前选择对零兼容表达但仍需保留零值含义的原因。

## 四、跨规模与质量映射：目前最明确的边界

### 1. 不同规模的 Loss 基线尚未处理

模型输入只有配比，没有把模型参数量作为自由变量。把 1M 训练出的绝对 Loss 公式直接套到 60M 和 1B 上，出现很大的整体误差，是现有实现必须如实承认的结果。负 R² 表示这些测试数据上，现有预测甚至不如使用该测试集均值作为常量的比较基线；它不等于“模型没有任何排序信息”。

排序方面，60M 仍有约 0.938 的相关，1B 降到约 0.784。可据此说“小规模配方偏好的部分信息能迁移”，但不能说“跨规模验证全面通过”。相关性会随规模下降，且 A6/A8 的配方相同、A10 是不同配方集合；这些比较背景应保留。

10B、70B 估算表的综合排序相关为负。`cross_scale_and_estimate_consistency.csv` 还显示，这两份估算表与同配方 A5 观测结果本身也出现负的综合排序相关，分别约 −0.739、−0.814。问题不宜简单归结为“回归没学好 1M 数据”；估算规律与已观测小模型规律的关系也需要说明。由于估算值不是大模型实测，不能据此断言真实大模型的领域偏好一定反转。

### 2. 质量映射有未知部分，而且旧版发生了列错位

`mapping_assumptions.csv` 保存了 6 个直接/近似映射和 11 个未知领域，保留未知是合理的边界表达。问题在于旧实现把映射表当前行序直接当作配比矩阵的列序：例如映射表第二行是 github，但配比矩阵第二列是 freelaw。两者不能按位置相乘。

{fixednote} {mapping_detail}

主回归没有使用 Q_mix，因此旧版映射错位不会改变主模型参数或 1M 预测。{mapping_followup}

## 五、代码核对发现的问题及使用建议

{bugblock}

{effect_detail}

此外，凸包检查只判断**替代后平均配方**是否处在训练配方覆盖范围内，不代表每一条被替代后的配方都在范围内。替代效应本身是冻结模型的计算对照；即使区间不跨 0，也不能直接升级为现实训练的因果结论。

工程方面，原配置 YAML 没有被主代码读取，旧审计命令也不会自动重建原有 `input_manifest.json`，而 `--input-zip` 参数实际不能完成解压。重构增加了明确的阶段入口、输入检查、路径参数、实际 SHA256 清单和阶段状态记录，保留原 YAML 作为说明而不再让人误以为修改它就会改变算法。原始代码、原报告及旧测试均已归档，旧结果表不被悄悄替换。

## 六、可用于报告的简要结论

在既定的五组质量指标与固定 A1 参考下，项目完成了全量质量评价和新旧样本比较；arxiv、github 扩展数据的平均评分与原样本接近，但 Q 对部分评价规则敏感，且尚缺人工效度验证。配比回归在 1M 独立检验集上表现较好，综合 Loss 的 R² 约 0.921，排序相关约 0.966；该结果支持当前范围内的配方比较，而不支持把同一公式直接用于更大模型的绝对 Loss 预测。较大规模观测数据仍保留部分排序信息，但大尺度估算表与小模型规律不一致，外推应谨慎。{postprocessing_conclusion}

复现步骤见 [复现顺序清单]({_link('docs/复现顺序清单.md')})；具体修正与验证范围见 [代码审查与重构记录]({_link('docs/代码审查与重构记录.md')}) 和 [本次验证记录]({_link('checks/验证记录.md')})。
'''
    (rt.OUTPUT/'现有结果分析报告.md').write_text(analysis,encoding='utf-8')
