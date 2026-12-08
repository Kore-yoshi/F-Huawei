# 数据获取与放置

**直接预测配比或重新拟合配比模型，不需要下载额外数据。** 随代码提供的 14 个小型 CSV 和模型参数已足够。只有“从原始文本重新计算全部质量评分”才需要四个较大的原始文件。

“冻结输入”是已经保存的模型参数、领域顺序和参考表。它们随代码包提供，不要求使用者自己填写或猜测参数，也不是大语言模型权重。

## 一条命令取得完整数据

四个原始 `.xz` 文件作为 [v1.0.0 Release 数据附件](https://github.com/Kore-yoshi/F-Huawei/releases/tag/v1.0.0) 单独提供，合计约 295.6 MiB，避免让每次克隆代码都下载大语料。在本模块目录执行：

```powershell
python -s scripts/download_full_data.py
python -s scripts/verify_external_data.py --full
```

下载脚本只用 Python 标准库，自动选择原文件名、创建目录并逐文件核对字节数和 SHA-256。已经存在且相同的文件会跳过；存在不同文件时拒绝覆盖。网络中断或校验失败不会留下伪装成完整数据的文件，也不会改动已有数据，修复网络后重试即可。文件全部验证后才原子发布为正式文件；临时文件会清理。

也可以从 Release 手动下载下列四个附件并按表中相对路径放置，再执行校验。附件 basename 与原始文件相同，A2/A3 下载后需要放入 `slimpajama_quality_extended/` 子目录。

## 文件清单

发布包包含 A4–A15 配比/Loss 表，以及 A16 领域映射和 A17 原文样本汇总，共 14 个 CSV。它们足够运行配比预测、指标核对和配比模型重新拟合。

完整质量计算还需要下面四个文件，保持压缩格式、文件名和相对目录：

| 编号 | 放置于 `real_attachments/A_data_value/` 下的路径 | 字节数 |
| --- | --- | ---: |
| A1 | `slimpajama_quality_signal_sample.jsonl.xz` | 103349792 |
| A2 | `slimpajama_quality_extended/arxiv_part-6777d8857c6e-000486.jsonl.xz` | 3652724 |
| A3 | `slimpajama_quality_extended/github_part-6777d8857c6e-000275.jsonl.xz` | 37618172 |
| A18 | `regmix_domain_sample.jsonl.xz` | 165293312 |

如果已经有本项目使用的竞赛附件，也可从其 `real_attachments/A_data_value/` 原样复制这四个文件，避免重复下载。然后执行：

```powershell
python -s scripts/verify_external_data.py --full
```

完整 SHA-256 清单在 [provenance/input_manifest.json](provenance/input_manifest.json)，准备发布时已将 A1–A18 全部与本地原文件重新核对一致。默认命令不带 `--full` 时只要求随包文件齐全，会明确列出四个外部数据未包含。

也可保持数据位于外部磁盘：

```powershell
python -s scripts/download_full_data.py --data-dir D:/datasets/A_data_value
python -s scripts/verify_external_data.py --full --data-dir D:/datasets/A_data_value
python -s scripts/run_all.py --data-dir D:/datasets/A_data_value --output-dir runs/full_reproduction
```

`download_full_data.py --data-dir` 只下载四个大文件。若使用外部磁盘运行完整流程，还需将随包的 14 个小 CSV 按原结构复制到同一 `A_data_value/` 目录；`verify_external_data.py --full` 会检查全部 18 项。

题面把 A18 作为可选辅助，但当前完整审计实现会读取 A17/A18，因此复现此实现仍需补齐。A2/A3 扩展记录不含原文 content，不应假设现有数据能还原这些文本。

## 来源记录的真实边界

本地 `source_manifest.json` 记录的上游来源如下，原条目已逐文件收入哈希清单：

- [SlimPajama-Meta-rater](https://huggingface.co/datasets/opendatalab/SlimPajama-Meta-rater)：A1 来源记录为每域一个文件的范围抽样；这是原始数据集主页，不是比赛 A1 文件的直接下载地址。
- [RegMix 数据集](https://huggingface.co/datasets/sail/regmix-data)：A17 记录的原文采样来源。A18 没有记录可下载到同一比赛抽样文件的 URL。
- A4–A11 的 8 个文件有 `https://raw.githubusercontent.com/sail-sg/regmix/main/data/<文件名>` 形式的真实来源 URL，精确地址逐项保存在清单中。它们已经随包提供。
- A2/A3、A12–A16 和 A18 在原来源清单中没有上游逐文件直接下载 URL。本仓库 Release 提供的是原竞赛附件中四个大文件的按字节副本，身份仍以原清单的 SHA-256 为准。不能用上游任意版本、重新抽样或估算生成物冒充这些冻结输入。

上游链接是本地来源记录的转录；Release 下载地址属于本项目的发布副本，不是对上游来源记录的替换。第三方数据沿用各自来源条款，仓库没有为其重新授予许可。
