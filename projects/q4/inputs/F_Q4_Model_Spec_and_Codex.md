# F 题问题四：可比性分层桥接、统计演进与记录锚定前沿

版本：Q4-v1.0-design。主方案已定。本文件用于实现，不是最终计算验收报告。
工作根目录：`D:\华为杯26-F\F题`。固定种子：20260923。

## 0. 范围、证据等级与不可修改项

只实现问题四及四问结果汇总。不重训Q1/Q2，不重新运行Q3资源优化，不修改任何前三问质量定义、参数、成本函数、配方、样本划分或历史结果。

最终采用：
1. C6 High层的受约束局部Loss–Benchmark经验桥接，按任务验证；Medium层独立诊断，不伪装成同口径观测。
2. 冻结Q2 Scaling作为规模指数的三参数稳健演进回归，主样本为可严格匹配N、累计训练D和发布时间的pretrained；以Shapley分解模型化规模变化和非规模时间关联。
3. C4训练算力上分位趋势+已观测记录锚定的条件前沿，放缓情景显式给出；冻结Q3 Loss前沿由桥接层转换为条件Benchmark响应，不把静态质量收益和全部时间残差重复相加。

必须区分：真实/公开报告数据、由报告推导的数据、半合成、模型参考Loss、估计Loss、条件情景。没有共同实验支持时，保持如下状态：
`joint_observational_validation=false`；`quality_bridge_identified=false`；`transport_lambda_identified=false`；`Q1_human_validation=pending`。
Q4增加：`universal_loss_benchmark_identified=false`；`causal_technology_effect_identified=false`；`posttrained_trend_transfer_identified=false`。

程序可得出桥接预测不足、回测失败、贡献为负或预测区间很宽；不得为“完成题目”删除、反向编码或换模型。数据差异先报告再停受影响阶段，不静默调整核心定义。

## 1. 输入与冻结接口

原始：题目DOCX、数据说明PDF；`real_attachments/C_efficiency_evolution/`下C1–C10及可用来源清单。

|编号|文件/目录|角色|
|---|---|---|
|C1|leaderboard_cleaned.csv|发布的六维评分、型号、类型、提交日、许可；主评分口径|
|C2|leaderboard_enhanced.csv|C1副本+元数据线索，非额外样本；不自动相信派生模型日期|
|C3|leaderboard_extended_timeseries.csv|时序来源追踪、与C1重复核验、历史异质记录分层|
|C4|epoch_all_ai_models.csv|N、D、训练算力、权重开放、发布日期、Base model及原说明|
|C5|loss_benchmark_bridge.csv|C6的43条子集，只核验不作独立测试|
|C6|loss_benchmark_bridge_expanded.csv|7 High与68 Medium，桥接和异质性诊断|
|C7|model_architecture_metadata.csv|可选身份/架构核验，不改变Q3上下文|
|C8|detailed_results/**/*.json|全量逐任务提取与聚合，必用|
|C9|data/*.parquet|可选C1等价来源，不重复增加样本；主实现直接用C1|
|C10|pythia_*_eval_details/README*|仅说明，不能代替C8|

冻结Q2主入口：`Q2-answer/outputs_q2_v1/models/q3_named_interface.json`。
读取其中参数、单位、上游hash、质量映射状态、bootstrap接口；使用`tables/bootstrap_replicates.csv`/`models/bootstrap_parameters.npz`实际存在版本并按字段名解析。
冻结Q3主入口：`Q3-answer/outputs_q3_v1/q3_optima_interface.json`或相同的`models/`副本；核对二者一致。读取`tables/optimal_allocations.csv`、`optimal_recipes_long.csv`、`bounded_support_control.csv`、`parameter_bootstrap_optima.csv`、`reference_resample_optima.csv`、`structural_scenario_envelopes.csv`和`structural_events.csv`。不读取旧`pre_neighbor_repair`产物。

Q1只按Q2已声明的冻结依赖读取质量汇总、命名接口与状态。不要重新读取原A/B。若Q3归档缺恢复checkpoint，不影响本问；若本问实际引用的文件缺失，应报告、暂停相应传播，不伪造文件。CSV和NPZ替代须有字段/数值等价核验记录。

输入只读；对实际使用的文件建立路径、字节数、SHA256、用途清单，运行前后逐文件比对。Q4输出单独位于`Q4-answer/outputs_q4_v1/`。

## 2. 数据审计、时间与人口口径

### 2.1 C1/C2：不做黑箱填补，不选最高分去重

保留raw与canonical两层。核心六列为IFEval、BBH、MATH Lvl 5、GPQA、MUSR、MMLU-PRO，单位均为发布分数0–100。

定义 `S=mean(六列)`，要求六列齐全；与`Average ⬆️`逐行核验，容差1e-8。任一核心分数缺失时主综合置NA，不用已有分数平均，不补0。范围异常保留原值并报错。

Model仅trim；精确Model重复时按有效Submission Date升序、原行号升序取最后，日期缺失放在最前。保留全部重复映射，不按分数取最大，不将不同namespace、Instruct、版本、量化或merge名称简化成一个模型。每次回溯origin都应先按当时截止过滤raw，再去重，不能提前采用最终版本。

核验基准：C1 4576×12，4497个trim后名称，79条重复；12条日期缺失、3条参数缺失、7条参数为0，许可证缺失1753条。参数缺失可留在评分描述，但不得用于规模拟合。C2评分与C1按原记录对应容差1e-8核对，不能拼成9152行。

### 2.2 类型与开放性

主类型分别保留：literal `🟢 pretrained`；posttrained=literal chat+fine-tuned；merge、continued、multimodal、other单列。绝不将所有非pretrained称为相同训练机制，也不能把完整基模预算再次当作每个派生模型新训练预算。

规模/技术分解主拟合仅pretrained且可核验原作者身份、D和日期。后训练全群体只能描述和做明确迁移情景；有真实同基模对照才做配对差异，不宣称已估计独立后训练因果收益。

主“开源”操作口径为：附件元数据明确的开放权重/研究可访问群体，不等同全部为OSI许可证或均可商用。许可清单：
`apache-2.0, mit, llama3.1, llama3.2, llama3, llama2, llama3.3, gemma, cc-by-nc-4.0, gpl-3.0, cc-by-nc-sa-4.0, bigscience-bloom-rail-1.0, bigcode-openrail-m, cc-by-sa-4.0, cc-by-4.0, wtfpl, cc-by-nc-nd-4.0, openrail, apple-ascl, afl-3.0, bsd-3-clause-clear, osl-3.0, bigscience-openrail-m, creativeml-openrail-m`。

已列许可是来源分类依据，不是法律适用意见；记录各许可原值。`other/unknown/NA`不够证明开放，主口径排除，除非精确原作者C4对应明确Yes。若已核验C4No与许可冲突，标记冲突并从主群体排除，不能择一迎合。严格敏感性只纳入明确permissive标签`apache-2.0,mit,bsd-3-clause-clear,afl-3.0`；宽敏感性把unknown单独并入，明确为边界分析。

试算日期齐全主群体：pretrained204；chat443；fine-tuned1104。模型元数据并不完美，报告这些是操作性标签。

### 2.3 双时间轴与预测起点

- 记录前沿主轴：C1 `Submission Date`，不能称首次发布日。计分何时真正可用并不完全可知，回溯只能称提交日代理的回溯检验。
- 技术演进主轴：精确C4身份匹配的`Publication date`；C2粗匹配日期不可自动继承给微调/第三方上传。
- C8评测时间只用于版本筛选和辅助协议核验，不把2025最新评测冒充2023当时已知评分。

主资料截止 `t0=2025-03-13`（由C1有效提交日最大值核验），t0的12/24月目标为2026-03-13/2027-03-13。C8最大2025-03-14仅作逐任务辅助，不延长C1记录前沿。
另必须输出竞赛起点`2026-09-25`到`2027-09-25/2028-09-25`的扩展情景，实际从t0跨约2.54/3.54年，显式报告空窗长度和`unobserved_gap_extrapolation=true`。
C4中2025-03-13之后的发布日期记录只作完整性/覆盖审计，不参与主历史趋势或“更新”Benchmark。C4最新元数据版本不是历史as-of快照，历史回测不能宣称无元数据修订影响。

### 2.4 C3强制使用而不强行同尺度

检查Source。4573条Leaderboard与C1按Model/分数/N/日期核对，保存多对多重复行映射，不重复增加样本。26条Historical的原Average全部与六项均值不一致，最大42.3333分；历史六项156个单元中96个0。
保存`C3_historical_quarantine.csv`，所有原值保留；不能凭猜测把0都当缺测或都当真实错误率。历史Average按原来源分层展示，不能串到本次六任务主曲线。报告无法用这26条构成2019–2025同测量标尺时间序列。

### 2.5 C4身份与N、D口径

使用随包`audit/approved_nd_crosswalk.csv`及`c4_identity_and_eligibility.csv`作为已审核清单，逐条回到原C4核验；不能只读清单跳过原附件。字段至少保存Model_lb、Model_ep、erow、名称匹配规则、原作者验证、C4原N/D/Epochs/说明、N_input_B、D_seen、D_rule、排除原因、release和group。

匹配保留数字小数点，不能把OPT-1.3B变成OPT-13B；只允许case、空格/下划线/连接符规范化、末尾-hf、已列明确别名。原作者namespace白名单及HF developer id与实际清单核验；不把第三方复刻自动继承C4基模预算或日期。
明确别名：stablelm-2-12b→stable-lm-2-12b；stablelm-2-1_6b→stablelm-2-1.6b；phi-1_5→phi-1.5；starcoder2-3b/7b/15b→starcoder-2-3b/7b/15b。歧义不能自动选第一个。

主候选需literal pretrained、Domain=Language、Open model weights?=Yes、Base model为空、N>0、D>0、release<=t0、原作者对应成立；排除Parameters notes中active/activated/expert的MoE混合参数口径。名称碰撞必须停止匹配。

`Training dataset size (total)`不总等于累计Token。规则冻结：
- Phi-1.5用说明150e9、Phi-2用1.4e12、OLMo-7B用2.46e12、StableLM-2-12B用4e12；均保存原说明依据。
- GPT-NeoX-20B、StarCoder2的3/7/15B、OPT-1.3B/30B以明确语料量×Epochs推导，标derived，非直接观测。
- StableLM-2-1_6B、StableLM-3B-4e1t因累计/语料口径冲突排除；BLOOM-3B和560m因预训练/微调Token混合主拟合排除。
- 其余按报告点值，但含“up to”的Qwen2.5/Llama3.2单列为上限点情景，必须敏感性，不写精确观测。

49候选经上述4条排除，试算45条/15组。若原数值/说明不符合清单，停止对应行并报告，不为满足45而修改值。
7个C6 High Pythia主N采用C6/Q2口径（与冻结Q2一致），其他主N用C1报告值，C4N只做对照；保存源字段，不把总参数与非embedding/active混称。
D不是TB；不使用训练集大小字段填补所有模型的总训练Token。C4原Training compute、6ND派生值及相对差同时输出；不能声称二者独立实测。基础、finetune、posttraining compute分列，缺失不是0。

## 3. 能力测量与主模型选择

S为六任务发布分的等权平均，保留六维profile；它是本题定义的综合指标，不是通用智能真值。
用于回归的z=logit(clip(S/100,eps,1-eps))，eps=.005。保存clip掩码；反变换100*sigmoid(z)。不把连续分数当二项试验次数。

三类候选仅作固定对照：scale-only、time-only、scale+time。主选scale+time，有如下实际试算依据：45条、15组留一家族RMSE分别7.1119、8.8031、6.7777分。它略有改善而非压倒性胜出，后续保留模型对照和回溯弱点。
不用完整参数多元加高阶交互去拟合45条；不用九个月可比提交记录拟合多年ARIMA；不用无真实处理/控制组的DID或工具变量制造因果结论。

## 4. 两层Loss–Benchmark桥接（不能混淆证据）

### 4.1 High局部经验桥接

C5与C6完全去重。对C6 High的7条，宏分数和六个任务分别拟合：
`z_j=aH_j+bH_j*(2.3-Lobs), bH_j>=0`。
使用有界线性最小二乘；aH无界、bH非负。0分clip同上。模型常数对照在同样logit尺度以训练均值预测。逐点LOO，报告分数空间MAE/RMSE、方向相关、n与Loss范围；不使用C5作“外部验证”。

当前宏LOO .53797分，常数 .42559分，因此宏桥接没有证明优于常数。正式输出`empirical_macro_predictive_support=false`（由本次指标计算，不硬编码成成功）。不翻转GPQA/MUSR或删点。
`predict_empirical_high(L)`默认只在[2.0933,2.5978]内给经验映射值，范围外返回NA及状态；另可独立列`extrapolated_high_formula`，不得混入主经验有效表。

### 4.2 Medium层独立分析

68条按原Loss_Source与Type分层，记录每源范围、n和同源相关；n<3不强报相关。报告明确的同基模base/instruct对照，但保留原Loss_Source并不据相同数字认定评估口径相同。
作为固定诊断对照，按pretrained/posttrained分别拟合简单约束logit直线，做留Loss_Source交叉验证；只称mixed-source diagnostic，不与High合并拟合共同绝对Loss曲线，不使用它替代主桥接或覆盖高可比失败。
Loss_Source字符串别名没有可验证同测量依据时不要自动合并；按原字符串LOSO是偏乐观的最低标准，补按Model family留出。C6评分与C1同模型重复，只能选择一次，不算新数据。

### 4.3 条件参考桥接：为大范围和技术演进使用

对可用45条，冻结Q2：
`L_scale=E+A*(N/1e9)^(-alpha)+B*(D_seen/1e11)^(-beta)`。
注意它是模型参考Loss，不是这些模型的观测Val_Loss，不覆盖C6原值。

设`x=2.3-L_scale`，`t=(PublicationDate-2023-01-01).days/365.25`：
`z=a+b*x+gamma*t+e, b>=0`。
采用家族/组织组等权：原namespace作为group，但EleutherAI中Pythia与GPT系列分组，组清单冻结；w_i=1/n_group，再令w均值为1。
明确实现：残差`r_i=sqrt(w_i)*(Xtheta-z_i)`，`least_squares(loss='soft_l1', f_scale=.3)`。这是对加权残差施加soft_l1，与把权重放在rho外并不相同，不擅自互换。
数值边界a[-20,20]、b[0,50]、gamma[-5,5]；边界碰撞须报告，不把gamma强制非负。三固定起点[-3,2,.2]、[-2,1,0]、[-4,4,.5]，取目标最小并查一阶/收敛。所有超参已固定，不从外部验证选。

`B_cond(L,t)=100*sigmoid(a+b*(2.3-L)+gamma*t)`用于参考群体条件响应，永远输出`model_reference_bridge_assumed=true`。将Q3 Loss代入需要“同一参考Loss指标可迁移”的额外假设，不等于实际高可比检验通过。

试算a=-3.0535931772、b=2.8667324207、gamma=.2267649001/y，仅供复核；不强制配齐。

## 5. 参数验证与技术贡献分解

验证：
- 15组留一家族；每折从训练数据重算group权重。报告行平均和家族平均误差、R²定义和逐点预测。
- 发布批次截止2023-12-31、2024-04-30、2024-06-30，晚于截止作test。不使用其结果选择模型。若某折<15条或<5组，输出不足标记。
- 这是后来统一评测的老/新模型回溯验证，不是这些分数当年已知；题目用的时间口径必须明确。
- 宏目标主拟合及对照均固定；六任务作为分维诊断可同式拟合和LOFO，不要求所有任务单调或显著改善。
- 本轮发布批次测试RMSE约9.81/12.35/12.47分，不能只报较好LOFO而隐瞒。

贡献采用两因素Shapley，不声称因果：
选择2023/2024两个发布cohort，每年以组等权得到几何平均N、D和加权平均t；这些是代表性配置而非真实单个模型。
定义f(x,t)=100sigmoid(a+bx+gamma*t)，x由代表N,D的冻结L0计算。
`Delta_scale=.5*[f(x1,t0)-f(x0,t0)+f(x1,t1)-f(x0,t1)]`；
`Delta_time=.5*[f(x0,t1)-f(x0,t0)+f(x1,t1)-f(x1,t0)]`。
验算二者之和=f11-f00。分母接近0(绝对值<.1分)时百分比置NA，保留有符号分量；不能把负贡献剪到0或强制份额[0,1]。
实际cohort均分差与模型差另列residual，不能把模型内100%写成观测变化被全部解释。
命名`non_scale_time_association`，其含义还混有架构、数据工程、选择偏差、基准污染和模型失配，不能单独认定算法或对齐效应。
主分解限定pretrained匹配样本；后训练群体的能力提升未由此独立因果分解。对C6明确同基模base/chat配对展示任务和总分差，不把继承预训练C当新增SFT成本。

## 6. 预算趋势、未来前沿与前三问的真正衔接

### 6.1 前沿定义

F_g(t)=max_{i符合类型g/开放/日期<=t} S_i。它是一个模型同时实现的六项均值；禁止使用六个任务各自最高分再平均。
主g分别为pretrained及chat+finetuned；merge/continued/multimodal另列，unknown类型不混入。除record外保存滚动窗口.9/.95分位和每月样本数，说明record受模型提交数量影响。
主origin=t0=2025-03-13；从raw在截止内去重再取最高。主pilot锚点38.4411435725/51.2313230760，必须回溯到实际模型和许可/类型字段。

### 6.2 C4预算参照人群与拟合

先审计C4全部行。主预算趋势筛选：
Domain严格Language；Open model weights?=Yes；Base model为空；Parameters>=1e8；Training compute>0；Confidence∈{Confident,Likely}；Publication date从2019-01-01到t0。
Task（大小写不敏感）包含以下之一：`Language modeling|Language generation|Code generation|Text autocompletion|Chat`。
Model明确名称排除正则：`bert|electra|consert|xlmr|xlm-r|ernie-doc|code2seq|ernie 3\.0`，保存排除标签。这个由元数据定义的预算人群不保证全是decoder-only；不能声称等于45条模型群体。按正训练FLOPs趋势即使包括MoE，也不将其total参数代入密集Q2；另作排除MoE notes敏感性。

以Organization缺失时Model作为组织ID。每个组织-发布日期批次总权重相同，即w=1/批次大小。
`tC=(release-t0)/365.25`，yC=ln(C_reported/1e23)，用`QuantileRegressor(quantile=.9,alpha=.001,solver='highs')`拟合aC+gC*tC。固定主分位，不优化到更好看的数值。
它是训练算力上分位参照，不是样本最大值，不能将q=.9改称“90%概率的最高算力”。主试算240条/108组织，gC=.9364108913/y，C0=4.0691435174e24。
敏感性q=.8/.95、严格同45条C4对应群体、排除推算compute低置信、排除MoE、组织年权重；都保留主群体不变。

### 6.3 主条件前沿动力学

C4报告训练FLOPs不是Q3三项总预算。主日历预测只用冻结Q2的数量扩张参照，不将两者偷偷相等：在假设Ceq=C_reported下，以6ND=Ceq导出经典最优数量Loss。
令k=Ceq/(6e20)，
`n*(C)=[alpha*A/(beta*B)*k^beta]^(1/(alpha+beta))`；
`d*(C)=k/n*`；
`L_qty(C)=E+A*n*^-alpha+B*d*^-beta`。
这只是冻结Q2解析推导，不是重做Q3。另用Ceq/C_reported=.5,1,2作预算口径敏感性；密集等效N,D和超B1范围显式输出。

未来h年：`C_h=C0*exp(rhoC*gC*h)`；rhoC={0,.5,1}，主放缓=.5。若估计gC负值仍保存；非下降预算情景可使用max(gC,0)，必须注明它是情景约束而非估计修正。

`zF_g(h)=logit(F_g(t0)/100)+b*[L_qty(C0)-L_qty(C_h)]+rhoT*gamma*h`。
`Fhat_g(h)=max(F_g(t0),max_{0<=u<=h}100sigmoid(zF_g(u)))`，用月网格累计max保留已存在记录；同时保存未经累计max的潜在新模型曲线。主rhoT=1，敏感性0,.5；rhoC=rhoT=0为不再产生新记录基线，必须图表展示。

此处固定“领先群体相对均值的偏移”和posttrained共用基模增速都是条件假设；不能说由45条pretrained识别了chat的发展规律。预测是匹配资源/技术情景下可能形成的新记录，未建模模型到达数，不能宣称一定按时出现。

时间输出双套：archive_12m/24m；competition_origin_12m/24m（目标2027-09-25/2028-09-25）。后一套从2025原点实际外推全间隔h，不允许把t0伪改2026或忽略资料空窗。不联网补Bench或改题目附件主数据。

### 6.4 Q3静态资源前沿桥接——同一接口但不重复记技术收益

对Q3所有已保存配置按scenario/C_total/Lctx/cost_family读取Loss，不重新求解。
输出两条并列映射：
- `score_high_supported`：仅Loss在High观测范围内时给值并标桥接预测是否优于常数；否则NA。
- `score_conditional_reference`：B_cond(L_Q3,t_eval)，主t_eval对应资料截止，另保留来源参照日期。所有配置用相同t_eval比较资源策略，不能给不同预算不同时间从而把时间效应塞进预算。

Q3三主预算锚点全部超出High范围：必须逐条flag。条件映射只叫参考群体得分，不等同chat或记录前沿。
误差传播：对模型内部平滑映射dS/dL=-100*b*sigma(z)*(1-sigma(z))；可检查数值导数，但最后以模拟传播为主。将Q3的参数draw与同replicate的Q2参数和重拟合Q4桥接一致连接；没有replicate证据则不独立乱配，输出传播缺口。参数不确定性、非可比来源偏差、结构情景不能合并假称观测预测CI。

如用Q3改变质量/配方的静态效益单独比较，不再把整个gamma时间项同时解释成独立已识别质量/配方贡献；时间项本来包含这些技术因素。主日历预测用数量扩张L_qty避免把静态Q/p优化与完整时间残差重复相加。
Q3总预算与C4训练FLOPs是不同命名变量；对Q3表的范围之外不外插插值器、不运行新Q3优化，返回out_of_grid。

## 7. C8逐任务分析（必须真实读取，不仅引用行数）

全量扫描1958个JSON，4个损坏文件保存路径与异常；目录内按可解析文件时间排序取最新。时间应实际解析而非按字符串字典序；保留config.model_args/pretrained、评测版本、任务版本、fewshot/chat-template、原文件名。
1860个有效目录不等于1860个独立模型：config中的Model精确trim后还有重复目录，模型级比较再按时间去重。源文件/目录图谱全部保留。

原始指标：BBH acc_norm,none，MATH Hard exact_match,none，MUSR acc_norm,none。由`n-samples`的effective（缺时才original）对叶子任务加权：micro=sum(n*s)/sum(n)，macro=mean(s)。
BBH24叶子，MATH7，MUSR3；分别与JSON保存group分核验。缺叶子或n非法，保存不完整状态，不补0、不当完整模型。
当前pilot验证数：BBH1860、MATH1856、MUSR1856，最大micro误差<1.2e-16。正式核验阈值1e-8。

C8 raw与C1 published score两命名空间分开。原始IFEval prompt/inst、GPQA机会水平等可能有多种汇总/归一化，不根据相关拟合逆造比赛评分规则。无法证明同version同口径时，只报告不一致，不覆盖C1。

输出至少一项实质子任务分析，主固定BBH24项：每项全体/类型/参数档[0,3),[3,10),[10,40),[40,infty)B的n、缺失、均值、bootstrap区间；标明这些是描述性分层而非后训练因果效应。
同时提供MATH7与MUSR3的宏/微聚合敏感性。使用C1中正确匹配的参数和类型；MoE active/total不明的模型不强行按密集参数档比较。
对可用的主45条C8子集按2023/2024发布cohort做家族均衡逐任务差，样本不足的任务留NA；报告样本数及与六维宏结论是否一致。不制造全部24任务显著进步的结论。多重检验若使用p值采用BH-FDR并同时给效应大小，不靠显著性挑任务。

## 8. 不确定性、回溯与固定敏感性

### 8.1 300次正式传播

每replicate：按Q2保存同编号参数更新L_scale；家族/组织组块重抽45条（保留同组所有模型和抽样ID，重复抽到的组不能又去重）；重算权重并重拟合a,b,gamma；高可比桥接按模型配对重抽；C4预算趋势按组织块重抽并重拟合。C4与演进模块抽样独立属于模块化近似，额外做共享组织权重的相关敏感性，不能称完全联合观测bootstrap。
Q3 Loss不重新优化，读取同replicate已保存`parameter_bootstrap_optima.csv`。冻结参数抽样和Q3样本不能随机错配。Q1参考/transport等结构情景直接读取先前输出，不改成新的随机估计参数。

主报告分开：
1. 给定模型/口径的中心轨迹参数区间；
2. 家族外、发布批次预测残差与误差带；
3. rhoC/rhoT/开放性/D语义/桥接等结构情景包络。
不把参数区间叫未来观测最大值的95%覆盖保证。以留组logit残差构造的预测误差带可给出，但标记“回溯误差迁移假设”，不能称已在24月预测上校准。输出实际覆盖率仅对应留出验证。

已做的300次pilot仅固定上游/compute的演进家族重抽，不能误报成完成上述全传播。

### 8.2 回溯检验

演进LOFO和发布批次验证按第5节。
前沿回溯原点固定2024-08-31、09-30、10-31、11-30、12-31。预测3月和6月，仅目标<=2025-03-13者评价。每origin在C1 raw中截止过滤后去重，训练演进只用Submission及Publication均不晚于origin的行，C4按release截止。
如训练<15条/<5组则该窗口标不足，不沿用最终拟合参数偷看后期。当前C1提交时间是评测可用性代理、C4为后来元数据，名称“pseudo_hindcast_submission_proxy”，不得写严格真实as-of回测。
比较新记录point误差、interval覆盖、前沿持续不变基线、纯规模(rhoT0)与完整主模型。不能证明12/24月预测精度，因为可比评测窗口不足12月；这一限制强制写报告。

### 8.3 固定敏感性清单

- score clip eps=.001/.005/.01；六项逐一留一（仍主六等权），不重命名成同一S；
- 原行权重、家族等权、组织日期批次权重；
- 开放宽/主/严格、pretrained与posttrained/merge分层；
- D派生项排除、up-to项排除/0.5倍、原C4N替代；不知D绝不填中位数；
- High-only局部/Medium分层差异、C6来源/类型、Q3Loss是否在High范围；
- C4 compute q=.8/.9/.95、N与架构筛选、同45行匹配参照、年代窗口2021起；
- rhoC0/.5/1，rhoT0/.5/1，Ceq/C_reported=.5/1/2，posttrained共同趋势迁移vs仅显示其观察记录；
- Q1/Q2/Q3原结构情景映射到得分，禁止将其不确定性压成窄参数CI；
- 删掉一个家族/近期头部家族、预测顶端残差检查，前沿结论是否由单个异常上传驱动；不得删除异常后只报较好结果。

## 9. 必要产物和整题闭环

建议模块`io_audit, identity, score, bridge, evolution, decomposition, tasks, frontier, uncertainty, report`；CLI `python -s Q4-answer/run_q4.py --stage all`，单阶段audit/bridge/evolution/tasks/frontier/uncertainty/report/tests可复跑。记录依赖版本、seed、源码hash和失败日志。不要为了输出Parquet而无法执行，CSV是必需主交付，Parquet可选且明确依赖。

关键表：
- 输入用途/时间/开放群体/类型审计；C3排除清单；C4身份与D处置；
- High与Medium桥接验证、逐点预测、来源类型残差；
- 演进参数、LOFO和发布批次预测、三个对照；
- Shapley贡献（分数点、比例、observed residual、条件区间）；
- C8任务长表、macro/micro重聚合、类型/规模分层与逐任务cohort对比；
- C4计算趋势、组织权重、回溯验证与筛选流图；
- 资料原点与竞赛原点两套forecast表，所有scenario、h和uncertainty_kind；
- Q3逐配置的桥接支持与条件得分、预算类别、参数/结构传播；
- 四问变量字典：N原参数、D累计Token、QA、QB区别、p顺序、cross-entropy参考、Score0–100、Ctrain vs Ctotal、时间原点、source/confidence/version。

关键图：六维/类型分布；High局部桥接与常数基线；Medium类型冲突；演进LOFO和跨代残差；2023→2024贡献瀑布；BBH24项类型/规模热图；C4 compute上分位；实际record与情景预测（缺数据空窗阴影）；Q3 Loss→Score严格支持/条件外推并列图；参数区间和结构包络分面。所有图随附源CSV，PNG/PDF各一，指标单位/人群/时间和条件写入图注。

最终`final_report.md`为Q4结果；`F_integrated_results.md`为四问闭环，不宣称Q1人工已完成。
`models/q4_named_interface.json`保存全部定义、系数、范围、开放规则、时间、上游hash、三种预测API、bridge_validity_flags和known_gaps。
`audit/output_manifest.json`对发布文件hash，`release_manifest.json`与有意省略列表一致；接口不得悬空。不能重现Q3旧打包遗漏问题。

## 10. 必须通过的回归验收

1. C1六分数均值恢复Average、缺任一项综合不得悄悄改权重。
2. raw→canonical精确去重；重复记录选最新非最好；origin截止不泄漏未来。
3. Model小数点不丢失，OPT1.3和13不同；Instruct/namespace不被删。
4. C1/C2和C5/C6重复不能作为独立验证。
5. C3历史异质记录不进入主同尺度训练，原值保留。
6. D_seen提取依据存在；Phi/OLMo/StarCoder/OPT规则单测；4条歧义保持排除。
7. N,D原始单位转换与冻结Q2一致；High Pythia L_scale核对；不把N_B当原个数。
8. High宏桥接LOO与常数同折，无误把不支持写成通过。
9. High范围外主经验预测NA，Q3三个主锚点都应flag。
10. 演进gamma允许负，b非负；组外/时间切分没有混行。
11. Shapley和恒等于模型差；实际均值差残差未被吞掉。
12. C8有效时间选取、损坏捕获、重复目录、24/7/3任务micro恢复组分；raw与published不混算。
13. forecast h0恰好等于观测record；不得平均六项各自最大值。
14. rhoC=rhoT=0为record持平；未经过cummax的新模型曲线另存，不隐藏负趋势。
15. Ceq=6ND闭合和经典最优N/D一阶式；绝不能将Ctrain和Q3Ctotal等同而不标情景。
16. 所有target日期和h真实对应；2026原点预测包含2025起的空窗，不将archive_12m写成今天的未来。
17. bootstrap保留组内依赖、上游replicate匹配、失败保留；区间名不混淆。
18. Q3只读不重优化，上游hash前后一致；所有未识别/人工pending标志保持。
19. 输出接口相对路径全存在，manifest匹配；复跑命令与实际环境一致。
20. final报告同时包含失败/不支持结果，不仅选择好看的LOFO/系数。

## 11. 已运行与未运行

已运行审计、C8全量和三族叶子聚合、45点模型和三个候选LOFO/跨代留出、High局部LOO、C4 240点趋势、条件前沿point原型、固定compute的300次家族重抽。详见F_Q4_Data_Audit.md和证据包。
未运行正式完整联合传播、全部敏感性、全部前沿回溯、最终图及四问封版。Codex必须真实执行并按成功/失败/不支持分别报告，不能将本文件当作最终实算报告。

参考方法（仅方法依据，不替代附件数据）：Observational Scaling Laws and the Predictability of Language Model Performance（arXiv:2405.10938）；Why Has Predicting Downstream Capabilities of Frontier AI Models with Scale Remained Elusive?（arXiv:2406.04391）；scikit-learn QuantileRegressor官方文档。论文不能引用本助手回答作为数据证据，应引用实际附件、公开论文及可复算表。
