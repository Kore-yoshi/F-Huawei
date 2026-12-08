"""从已保存CSV/JSON生成易读报告；不读取原始B，不加载外部Q1，不训练模型。"""
from __future__ import annotations
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd


def _json(root,name):return json.loads((root/name).read_text(encoding='utf8'))
def _csv(root,name):return pd.read_csv(root/'tables'/name)
def fmt(x,n=6):return '未定义/未提供' if pd.isna(x) else f'{float(x):.{n}f}'
def table(headers,rows):
    esc=lambda x:str(x).replace('|','\\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(esc(v) for v in row)+' |' for row in rows])

def write_identifiability(root):
    rows=[
        ('B1 classical scaling','reported real Pythia trajectories','True','same family and validation setup'),
        ('native B6 quality_kappa','semi-synthetic ND-Q grid','conditional','not direct observed quality experiment'),
        ('Q_A to Q_B scale','none paired','False','xi scenario only'),
        ('Q1 to B transport','none joint','False','transport_lambda scenario only'),
        ('unknown 11 domain quality','no Q1 direct mapping','False','NA original; scenario only'),
        ('large-model absolute prediction','B10 estimated baseline','False','estimate consistency only'),
        ('human Q1 validity','pending labels','False','no invented labels'),
    ]
    pd.DataFrame(rows,columns=['claim','evidence','identified','limit']).to_csv(root/'tables/identifiability_ledger.csv',index=False)


def write_reports(source: Path,destination: Path|None=None):
    source=Path(source).resolve();destination=source if destination is None else Path(destination).resolve()
    destination.mkdir(parents=True,exist_ok=True)
    def link(name,label=None):
        rel=os.path.relpath(source/name,destination).replace(os.sep,'/')
        return f'[{label or name}]({rel})'
    base=_json(source,'models/baseline_parameters.json')['parameters']
    k=_json(source,'models/quality_parameters.json')['quality_kappa']
    q1=_json(source,'models/q1_frozen_reference.json')
    q3=_json(source,'models/q3_named_interface.json')
    boot=_json(source,'models/bootstrap_status.json')
    audit=_json(source,'audit/audit_summary.json')
    internal=_csv(source,'baseline_internal_validation.csv')
    external=_csv(source,'source_validation_metrics.csv').set_index('label')
    quality=_csv(source,'quality_model_comparison.csv').set_index('label')
    onese=_csv(source,'quality_one_se_selection.csv').set_index('mode')
    params=_csv(source,'parameter_estimates.csv').set_index('parameter')
    eq=_csv(source,'quality_size_equivalence.csv')
    ex=eq[(eq.N_B==1)&(eq.D_B==100)&(eq.Q_A==.6)&(eq.delta==.1)&(eq.recipe=='p_ref')].iloc[0]
    supp=_csv(source,'support_summary.csv');ss=supp[(supp.delta==.01)&(supp.path=='fixed_Q_A')&(supp.support_subset=='in_hull')].iloc[0]
    refit=_csv(source,'Q1_reference_refit_sensitivity.csv')
    mapx=_csv(source,'bridge_mapping_scenarios.csv')
    grid=_csv(source,'bridge_scenario_grid.csv')
    comp=_csv(source,'domain_complementarity.csv')
    sub=_csv(source,'domain_substitution.csv')
    proc=_csv(source,'processing_sensitivity.csv')
    known=int(mapx.Q_point_assumed.notna().sum());unknown=int(mapx.Q_point_assumed.isna().sum())
    historical=source.name=='outputs_q2_v1'
    provenance=('本报告改写自原 ZIP 中的历史结果，保留其模型定义、数值和限制。原始 B 类数据和完整 Q1-v2.1 输入未随 Q2 包提供，不能把本次整理称为从原始数据完整复跑。'
                if historical else '本报告读取当前结果目录中的表格和参数，不在写报告时重新拟合。是否从原始数据重跑，以及哪些文件从历史结果导入，应查看 audit/refactor_stage_status.json 和 audit/cache_import_manifest.json；不能仅以本报告生成成功判断完整复现。')
    def val(label,c):return external.loc[label,c]
    param_table=table(['参数','保存的估计值','条件重抽样区间'],[(n,fmt(base[n] if n in base else k,10),f"[{fmt(params.loc[n,'ci_low'])}, {fmt(params.loc[n,'ci_high'])}]") for n in ['E','A','B','alpha','beta','quality_kappa']])
    source_rows=[('B1','B1_full_fit','同来源拟合，不是外部验证'),('B2','B2','半合成压力测试'),('B3','B3_interpolated','插值轨迹，只检查形状'),('B4非Pythia','B4_non_Pythia','标注为真实的跨族数据'),('B5','B5','文献汇总验证'),('B6','B6','半合成拟合结果'),('B7新增','B7_90_new_only','仅90个新增Q点'),('B8','B8','冲突数据隔离压力测试'),('B10','B10_estimate_consistency','估算一致性，不是真实大模型验证')]
    metric_table=table(['数据','记录数','RMSE','预测R²','Spearman','应怎样理解'],[(title,int(val(label,'n')),fmt(val(label,'rmse')),fmt(val(label,'r2')),fmt(val(label,'spearman')),note) for title,label,note in source_rows])
    quality_table=table(['质量模型','分组CV汇总RMSE','组内中心化MSE','进入最佳模型一标准误范围'],[(m,fmt(quality.loc['B6_groupCV_'+m,'rmse']),fmt(quality.loc['B6_groupCV_'+m,'centered_mse']),'是' if bool(onese.loc[m,'within_best_one_se']) else '否') for m in ['none','data_only','shared','dual']])
    out=rf'''# 问题二实施报告：怎样把规模、数据量、质量和配比放在一起

> {provenance}

## 一、问题二已经做到了什么

本项目先用已有训练记录建立“模型多大、数据多少，与 Loss 有什么关系”的基线，再用质量实验补充“质量变化会怎样改变 Loss”，最后把问题一学到的领域配比关系接进来。Loss 是验证集交叉熵，越低越好；这里没有重新训练大语言模型。

**已有结果支持：B1 同来源规模规律拟合和留出表现很好；B6/B7 支持当前半合成实验范围内的质量响应。还不能支持：质量分和配比关系跨来源迁移后，联合公式就成为普遍成立的实测规律。**

目前已经保存了数据审计、基线拟合、质量拟合、Q1条件桥接、边际和有限替代计算、分来源验证、重抽样结果、13张图及问题三接口。本项目没有求问题三的预算最优配置，也没有做问题四的能力前沿预测。

## 二、数据分别承担什么角色

原项目审计的是 B 类19个CSV：B1、B2、B4–B12各一个文件，加上B3的8个轨迹文件。Q1不是重新读取原始A数据，而是导入另一套已冻结的Q1-v2.1输出。

| 数据 | 当前处理 | 为什么这样处理 |
| --- | --- | --- |
| B1 | 1176行，8种规模、每种147个检查点；用于拟合经典基线 | 同一条训练轨迹的检查点不能随意当成完全独立实验 |
| B2 | 1029行半合成记录，只做来源外压力测试 | 三列全缺失保留；28条重复N/D坐标不自动删除 |
| B3 | 4000个插值点，单独检查轨迹形状 | 插值不是4000次新的训练观测 |
| B4 / B5 | 57行跨族与44行文献数据 | 分来源、分模型族评价，避免不同Loss口径直接混训 |
| B6 | 360点，即45组固定N/D、每组8个Q；拟合质量参数 | 只能支持其半合成实验条件下的质量关系 |
| B7 | 450行中360行与B6一致，只保留90个新增点做验证 | 新增Q点仍共享原来的N/D设计，不是全新N/D实验 |
| B8 | 保留全部1704行，隔离作压力测试，不参与质量拟合 | 150个固定N/D组的Q–Loss方向全部与B6相反，且362行Loss为0.5 |
| B9 / B10 | 按模型名匹配128条，另4条D=0只留审计 | B10是估算Loss，只能作估算一致性检查 |
| B11 / B12 | 仅做元数据和检查点核对 | 不凭空增加Loss样本 |

B6和B8有160个相同N/D/Q坐标，B7和B8有224个相同坐标，保存的审计表显示这些坐标的Loss均不相同。原项目没有翻转B8的Q方向去迎合主模型，而是保留冲突。来源标签是材料中的声明，不等于本次逐条从原发布者重新核实。

来源与单位依据：{link('audit/audit_summary.json')}、{link('audit/source_roles.csv')}、{link('audit/B8_direction_conflict.csv')}、{link('audit/B8_coordinate_conflicts.csv')}。原报告及原始脚本另行保留，没有删除失败或冲突结果。

## 三、模型怎样一步一步建立

### 1. 先建立只含N和D的基线

对外输入的 $N$ 是实际参数个数，$D$ 是实际Token个数。为便于数值拟合，内部使用 $n=N/10^9$、$d=D/10^{{11}}$。注意数据表中的 `D_tokens_B` 以十亿为单位，**内部d则以一千亿为单位**，两者不能混用。

$$
L_0(N,D)=E+A n^{{-\alpha}}+B d^{{-\beta}}.
$$

可以把E理解成该公式中的损失下限项；另两项分别表示模型规模有限、数据量有限所留下的损失。它们是待估参数，不是题目已经给好的值。只用B1拟合，采用4个固定起点、带边界的稳健最小二乘；E允许为0，其余参数有正下界。

{param_table}

表中 `quality_kappa` 来自下一步B6，其余五个参数来自B1。区间是固定模型设定下的分组重抽样结果，不包含所有跨来源误差。参数文件：{link('models/baseline_parameters.json')}、{link('models/quality_parameters.json')}；区间：{link('tables/parameter_estimates.csv')}。

### 2. 再加入B6里的质量变化

把上面的两个可降低损失项记为U和V，并定义：

$$
U=A n^{{-\alpha}},\quad V=B d^{{-\beta}},\quad H(q)=1+\kappa(1-q).
$$

原生质量模型为：

$$
L_B(N,D,Q_B)=E+(U+V)H(Q_B).
$$

$Q_B$ 是B6里的质量尺度。代码先固定B1五个参数，再在每个相同N/D组内减去该组均值，利用不同Q点的相对变化估计共享的 $\kappa={k:.10f}$。这样做的目的是减少每组基础Loss水平差异对质量斜率的干扰。

代码还比较不含质量、只影响数据项、共享一个系数、两个独立系数这四种结构。**当前实现预先把shared设为主模型，再检查它是否进入最佳模型的一标准误范围；并不是程序在四者中自动选定shared。**

{quality_table}

$Q_B=1$ 使原生质量模型回到基线。这是公式的参照条件，不能写成“已经测得B1的真实语料质量等于1”。依据：{link('tables/quality_one_se_selection.csv')}、{link('tables/quality_model_comparison.csv')}。

### 3. 最后接入问题一的质量与领域配比

Q1提供17个领域的配比响应 $F_A(\mathbf p)$，它原本对应另一批实验的13域平均Loss。这里不把Q1的绝对Loss直接加到B1上，而只使用相对变化：

$$
M(\mathbf p)=\left[\frac{{F_A(\mathbf p)}}{{F_A(\mathbf p_{{ref}})}}\right]^{{\lambda_t}}.
$$

$\mathbf p_{{ref}}$ 是Q1的512个A4配方的平均值，不是B1实测训练配比。保存的 $F_A(\mathbf p_{{ref}})={q1['F_A_pref']:.10f}$。交互项按 $i<j$ 只计算一次。遇到 $F_A\leq0$ 时，代码报出模型适用域错误，不继续做对数运算。

把Q1领域质量按配比加权，得到该配方的参照质量 $Q_0(\mathbf p)$。{known}个领域借用已有质量值，{unknown}个领域原值仍为NA；neutral情景临时以7个质量领域的平均值 {q3['quality_mapping']['neutral_assumption']:.10f} 填入未知部分。**填入只发生在情景计算中，不意味着未知领域质量被测出来了。**

Q1的 $Q_A$ 与B6的 $Q_B$ 不一定是同一把尺子，因此以 $Q_B=Q_A^\xi$ 作为情景关系。原主情景取 $\xi=1$、$\lambda_t=1$、neutral；它们是设定，不是从配对观测中估计的参数。

最终联合公式是：

$$
L^*(N,D,Q_A,\mathbf p)=E+
\frac{{H(Q_A^\xi)}}{{H(Q_0(\mathbf p)^\xi)}}
\left[A n^{{-\alpha}}+B d^{{-\beta}}M(\mathbf p)\right].
$$

分子/分母比值以原配方质量为参考，设计意图是避免无条件再叠加一次质量惩罚；它并没有证明“纯质量效应”和“配比效应”在现实中已经分离。当配比是参考配比、质量是该参考配比质量时，公式回到B1基线。

接口与情景依据：{link('models/q1_frozen_reference.json')}、{link('models/joint_model_spec.json')}、{link('tables/bridge_mapping_scenarios.csv')}、{link('tables/bridge_scenario_grid.csv')}。

## 四、现有结果说明模型在哪些地方有效

{metric_table}

B1训练内RMSE为 {float(val('B1_full_fit','rmse')):.8f}。还做了8次“留一种规模”、100000步后的时间留出和最大两种规模留出；这些检验仍然属于同一来源，不替代跨模型族验证。B6按整个N/D组进行五折验证，shared的汇总RMSE为 {fmt(quality.loc['B6_groupCV_shared','rmse'])}；B7只使用90个新增点，RMSE为 {fmt(val('B7_90_new_only','rmse'))}。

**跨来源结果并不一致。** B2的预测R²为 {fmt(val('B2','r2'))}，说明直接套用当前公式的平方误差比用B2自身均值作常数预测还大；不能用“代码运行成功”掩盖这一结果。B4非Pythia与B5有一定排序和预测能力，但仍有偏差。B8方向冲突时误差很大，应保留其隔离压力测试身份。

B10的误差虽很小，但比较对象本来就是估算Loss，因此只能说两套计算在这些点上接近，不能说已经用128次真实大模型实验验证了泛化能力。

完整数值：{link('tables/baseline_internal_validation.csv')}、{link('tables/source_validation_metrics.csv')}；图：{link('figures/chart_map.md')}。

## 五、能够做哪些条件比较

### 1. 增加规模、数据或质量，预计改善多少

在其他变量与情景固定时，程序给出对N、D、Q的解析导数，以及负导数转成的“Loss降低弹性”。因此输出的正弹性表示有助于降低Loss，不能误写成“增加资源使Loss上升”。导数使用实际参数数目和Token数作为单位。

这些比较只衡量模型预测的收益；要比较“同样一单位成本投在哪里”，还需要额外的成本函数。本问没有求预算最优。

### 2. 质量提高0.1，相当于模型扩大多少

固定数据量和配比，令 $t=H((Q+\Delta)^\xi)/H(Q^\xi)$，并令 $V=Bd^{{-\beta}}M(\mathbf p)$。则：

$$
b=t-(1-t)\frac{{V}}{{U}},\qquad \frac{{N_{{eq}}}}{{N}}=b^{{-1/\alpha}}\quad (b>0).
$$

b=0只在无限规模极限达到；b<0表示单独扩大N也达不到同样改善。历史保存的198个示例均落在finite分支，**代码支持另两种情况，不等于本批结果已经出现它们**。

具体例子：N=1B、D=100B、参考配比、主情景下，Q从0.6提升到0.7，对应 $N_{{eq}}/N={ex.N_eq_over_N:.6f}$，约为增加 {(ex.N_eq_over_N-1)*100:.2f}% 参数。这个例子不是任何数据或模型都适用的实测换算。

### 3. 换一种配比，或同时增加两类数据，会怎样

代码把0.5、1、2个百分点从供体域转给目标域，总和仍为1；分别检查固定 $Q_A$ 和随配方采用 $Q_A=Q_0(\mathbf p)$ 两条路径。互补分析以pile_cc为供体，比较不改、只加i、只加j、同时加i与j四个点。

这里逐个检查替代端点，以及互补的全部四个点是否位于512个Q1训练配方构成的范围内。1个百分点固定质量路径下，{int(ss.n_pairs_with_support)}个方向有范围内支持，共{int(ss.total_supported_endpoints)}个范围内端点；没有支持的结果保留NA，不填0。这样的支持只是Q1配方范围支持，不是B类联合观测或因果实验支持。

依据：{link('tables/marginal_effects.csv')}、{link('tables/elasticities.csv')}、{link('tables/quality_size_equivalence.csv')}、{link('tables/domain_substitution.csv')}、{link('tables/domain_complementarity.csv')}、{link('tables/support_summary.csv')}。

## 六、如何理解不确定性，以及还缺什么

当前保存记录请求{boot['requested']}次重抽样，有效{boot['valid']}次、失败{boot['failed']}次。每次按B1整条规模轨迹、B6完整N/D组重抽，并接入Q1已有的固定超参数模型抽样。这得到的是**模型结构与跨来源情景固定条件下的参数波动**。质量系数的条件区间为 [{fmt(params.loc['quality_kappa','ci_low'])}, {fmt(params.loc['quality_kappa','ci_high'])}]。

另有Q1参考尺度重抽20次敏感性；参照配方质量范围为 [{fmt(refit.Q0_pref.min())}, {fmt(refit.Q0_pref.max())}]。这与文档Bootstrap区间、跨来源情景范围不是同一回事。xi取0.5/1/2、迁移强度取0/0.5/1及反转压力-1，未知域取0/1或已知质量域端点、映射偏差等，都只作为单独情景计算。

下一步最重要的不是再给公式增加复杂项，而是补齐一致的Q1-v2.1导入、核对来源口径，并为质量尺度换算和配比迁移寻找真实联合观测。Q1人工文本效度仍按原材料记为pending。

{link('models/q3_named_interface.json')} 已保留三种预测接口、单位、参数、情景与限制；其中 `joint_observational_validation`、`quality_bridge_identified`、`transport_lambda_identified` 均为false。它可以供问题三在明确情景下使用，但本JSON本身不包含完整Q1系数；任意配方预测仍需原Q1接口。

**归纳结论：规模基线和原生质量响应已有相应数据支持；把它们与Q1配比合并后的公式，仍是有明确假设和范围限制的条件模型。它能够做条件比较，但还不能声称获得普适因果规律、真实质量换算系数或实际预算最优解。**
'''
    (destination/'final_report.md').write_text(out,encoding='utf8')
    _write_analysis(source,destination,link,provenance,base,k,q1,q3,boot,internal,external,quality,onese,params,eq,ex,ss,refit,grid,comp,sub,proc,metric_table)
    return [destination/'final_report.md',destination/'现有结果分析报告.md']


def _write_analysis(source,destination,link,provenance,base,k,q1,q3,boot,internal,external,quality,onese,params,eq,ex,ss,refit,grid,comp,sub,proc,metric_table):
    hold=internal[internal.label.ne('B1_full_fit')]
    single=sub[(sub.delta==.01)&(sub.path=='fixed_Q_A')&(sub.support_subset=='in_hull')]
    use=single[single.support_n>0]
    cmp=comp[(comp.delta==.01)&(comp.path=='fixed_Q_A')]
    b2=external.loc['B2'];b5=external.loc['B5'];b4=external.loc['B4_non_Pythia']
    cg=quality.loc['B6_groupCV_shared'];dg=quality.loc['B6_groupCV_dual']
    qi=float(params.loc['quality_kappa','ci_high']-params.loc['quality_kappa','ci_low'])
    sensitivity=table(['处理变化','E','alpha','beta','quality_kappa'],[(r.sensitivity,fmt(r.E),fmt(r.alpha),fmt(r.beta),fmt(r.quality_kappa)) for r in proc.itertuples()])
    valids=int(cmp.all_corners_in_hull.sum())
    text=rf'''# 问题二现有结果分析报告

> {provenance}

## 一、先给判断：已有计算链完整，但不同层次的结论强弱不同

| 层次 | 已完成的工作 | 目前可以支持的结论 | 不能据此声称的结论 |
| --- | --- | --- | --- |
| 规模与数据量 | B1五参数拟合、规模留出、时间留出 | 当前同来源轨迹可被基线公式很好地描述 | 跨模型族绝对Loss普遍准确 |
| 原生质量 | B6组内质量斜率、组级CV、B7新增点验证 | 在给定半合成设计下，共享质量响应具有解释力 | 已经测得真实训练中质量的普适因果收益 |
| Q1接入 | 17域配比相对响应、质量情景、单位与名称对齐 | 能在明确情景下推演配比与质量 | QA与QB标尺或迁移强度已经被数据识别 |
| 条件效应 | 导数、弹性、质量—规模换算、逐端点支持、四角互补 | 提供后续条件优化的计算接口 | 当前已经找到了真实预算最优解 |
| 稳健性 | 分组重抽样、处理方式变化、映射与标尺情景 | 能区分抽样波动与结构假设变化 | 区间已包含所有跨来源偏差 |

分析依据是原包的结果表和实现，不以原报告中的“已完成”一词代替当前本地复跑验证。

## 二、规模基线：同来源误差极小，跨来源偏移不可忽视

B1的1176条记录来自8种规模各147个检查点。基线训练内RMSE为 {external.loc['B1_full_fit','rmse']:.8f}；10个结构留出检验的RMSE范围为 [{hold.rmse.min():.8f}, {hold.rmse.max():.8f}]。这比只报告训练R²更有价值，因为整种规模、较晚检查点或最大规模没有参与对应折拟合。

但这些检验仍共享来源和评测口径。B1曲线几乎重合只能说明这批数据与当前函数很一致，不能替代其他来源的检验，也不能据此推断材料未说明的数据生成细节。

{metric_table}

**B2是明确的迁移失败例子。** RMSE={b2.rmse:.6f}，R²={b2.r2:.6f}，平均“预测减观测”偏差为 {b2.bias:.6f}，说明大部分预测存在向下偏移。Spearman仍为 {b2.spearman:.6f}，因此“还有排序关系”与“绝对值预测准确”必须分开。

B4非Pythia的RMSE={b4.rmse:.6f}、Spearman={b4.spearman:.6f}；B5的RMSE={b5.rmse:.6f}、Spearman={b5.spearman:.6f}。整体排序较强，但一些小样本模型族的R²仍为负。例如B5中的LLaMA/LLaMA-2不能因全表R²为正就被自动归为验证成功。样本只有1或2行时，部分相关指标为空是实现设定，不应填成0或1。

B3由已有轨迹插值，不能算独立训练证据。B10只有估算Loss；其RMSE约0.0011说明估算一致，不证明真实百亿参数以上泛化。

依据：{link('tables/baseline_internal_validation.csv')}、{link('tables/source_validation_metrics.csv')}、{link('figures/B1_holdout_predictions.png')}、{link('figures/external_residuals.png')}。

## 三、质量响应：共享系数可用，但证据来自半合成实验

主质量参数 $\kappa={k:.10f}$，在 $H(q)=1+\kappa(1-q)$ 中控制低质量对可降低损失项的放大。其条件参数区间宽度约为 {qi:.6f}，远大于B1五参数区间的量级；不能把“基线拟合很精确”理解成“质量效应同样确定”。

B6 shared组级交叉验证的汇总RMSE为 {cg.rmse:.6f}，dual为 {dg.rmse:.6f}，两者差约 {cg.rmse-dg.rmse:.6f}。shared落在最佳模型的一标准误范围内，因而保存的对照结果支持采用较简单的共享系数。不过代码是预先选择shared后做范围检查；不能改写成一个自动结构选择算法，更不能在未来新数据不满足条件时仍写“检验支持”。

B7仅90个新增点参与验证，RMSE约 {external.loc['B7_90_new_only','rmse']:.6f}。这些点共享原N/D网格，主要支持新增质量水平处的预测，而不是证明跨N/D、跨模型族或真实语料环境的泛化。

B8不宜与B6直接混合估计同一个质量方向：保存审计中B6的45组全部负向，而B8的150组全部正向；B8还有362条0.5下限记录。原项目保留其calibrated/extrapolated标签，分别报告压力测试失败，没有改变Q方向或悄悄删掉冲突。本次也沿用这一处理，不把“隔离”包装成冲突原因已经查明。

依据：{link('tables/quality_model_comparison.csv')}、{link('tables/quality_one_se_selection.csv')}、{link('tables/quality_leave_N_D.csv')}、{link('audit/B6_B7_overlap.csv')}、{link('audit/B8_direction_conflict.csv')}。

## 四、联合公式：作用是条件比较，不是已识别的跨来源规律

这里真正缺的是同一实验同时观测N、D、QA、配比和Loss的数据。当前Q1、B1、B6来源彼此不同；所以 $Q_B=Q_A^\xi$、配比响应迁移指数 $\lambda_t$、11个未映射领域质量都必须保留为情景设定。

主情景的1不是估计结果。$\lambda_t=0$ 只关闭M中的配比响应，**固定QA路径下，配比仍能通过Q0分母影响预测**；自然路径QA=Q0(p)才使质量比值抵消。报告两条路径的目的正是避免把这两种变化混为一谈。

{link('tables/bridge_scenario_grid.csv')}有{len(grid)}行，即2个配方×18个单因素情景。原先在参考配方处改变迁移强度时，因 $M(\mathbf p_{{ref}})=1$，预测不变属于构造恒等式，不是数据证明迁移参数不重要；非参考配方才会体现其影响。

### 质量提高0.1的例子如何引用

N=1B、D=100B、参考配比、QA从0.6到0.7、xi=1、迁移强度1、neutral映射下，等价参数倍率为 {ex.N_eq_over_N:.6f}。正确表述是“在这一模型和情景下相当于增加约{(ex.N_eq_over_N-1)*100:.2f}%参数”，不是“质量提高0.1普遍等于扩大26%模型”。当前保存的{len(eq)}个示例均为finite；无限规模与不可达分支是公式能力，不是本批实验观察结果。

### 领域替代和互补的支持有多强

1个百分点固定QA路径下，{len(use)}个有支持方向总共只有{int(use.support_n.sum())}个范围内端点，支持数最小/最大分别为{int(use.support_n.min())}/{int(use.support_n.max())}。因此这些方向的“均值”实际上各只有一个范围内模型端点，不宜写成大量独立配方一致支持的平均训练收益。其余方向可能供体不足、越界或没有支持；缺失不等于无效应。

同一批方向中，预测降低Loss的有{int((use.mean_loss_change<0).sum())}个，预测增加的有{int((use.mean_loss_change>0).sum())}个。这里只统计符号，不据此做跨情景的绝对领域优劣排名。

互补部分在1个百分点、pile_cc供体、固定QA路径下有{valids}/{len(cmp)}对通过全部四角范围检查。负四角差分表示相对分别转移有额外减损，正值表示联合收益减少。它依赖供体、基点、步长和路径，不能仅凭Q1某个gamma系数的正负判断。

依据：{link('tables/support_summary.csv')}、{link('tables/domain_substitution.csv')}、{link('tables/domain_complementarity.csv')}、{link('tables/quality_size_equivalence.csv')}。

## 五、稳定性：抽样区间较窄，不等于结构假设已解决

原保存结果为{boot['requested']}次请求、{boot['valid']}次有效、{boot['failed']}次失败。B1按8条规模轨迹重抽，B6按45个N/D单元重抽，同时传播Q1已有的固定超参数系数抽样。B1实际独立规模组只有8组，不能把1176检查点当作1176个独立规模实验；区间还以当前模型结构为条件，不包含模型选择的全部不确定性。

B1参数对当前两项处理变化较稳定；B6平方损失与Huber估计接近：

{sensitivity}

Q1参考尺度的20次重抽，Q0参考质量范围为 [{refit.Q0_pref.min():.6f}, {refit.Q0_pref.max():.6f}]。输出Loss变化小，只能说明当前参考配方和质量提升设定下，对这20次参考变动不敏感；它不是高精度95%区间，也不覆盖未知质量域或xi/lambda迁移假设。

此外，`observation_prediction_interval.csv` 是在固定B1点预测上加同来源残差重抽得到的经验区间，不是完整跨来源预测区间；`scenario_envelope.csv`是几种人为情景的最小/最大值，也不是置信区间。这三类范围在论文中应分别命名。

依据：{link('tables/parameter_estimates.csv')}、{link('tables/processing_sensitivity.csv')}、{link('tables/Q1_reference_refit_sensitivity.csv')}、{link('tables/scenario_envelope.csv')}、{link('tables/observation_prediction_interval.csv')}。

## 六、当前最需要补齐什么，以及可直接使用的结论

首先要补齐与历史哈希一致的Q1-v2.1八项导入，尤其是完整 `q2_named_interface.json`、300次原单位系数NPZ、含各领域Q均值的20次参考重抽表。前面Q1旧包不含这套完整接口；仅把旧文件改名不能保证字段、交互项口径和数值一致。Q2现有 `q1_frozen_reference.json` / `q3_named_interface.json` 只有摘要，不能恢复完整Q1系数。

其次，保留B2与B8的失败结果，标明B7新增点和B10估算的证据层次。报告不把半合成/估算结果改称真实实验，也不把情景参数改称拟合值。

最后，Q1人工效度仍沿用原状态pending；Q2接口只是后续条件优化的输入，不代表预算配置已经求解。现有最稳妥结论可概括为：

> **在给定材料中，经典标度律能很好描述B1的同来源训练轨迹；加入共享质量系数后，对B6半合成质量设计及B7新增质量点有较好的解释和预测能力。跨来源绝对Loss预测存在明显偏差，尤其B2和B8不能被当前主模型统一解释。把Q1配比响应接入后，可计算条件边际收益、质量—规模等价关系和领域组合效应，但质量标尺转换、配比迁移强度及未知领域质量仍是情景假设，尚未获得联合观测验证。**

原包的10项测试成功记录属于原作者那次执行；本次重构的实际检查范围另见项目 `checks/验证记录.md`，不能把两者合并成“本次所有原始数据已复跑”。
'''
    (destination/'现有结果分析报告.md').write_text(text,encoding='utf8')
