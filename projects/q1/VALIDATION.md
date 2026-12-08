# 发布验证记录

验证日期：2026-12-08。使用 Python 3.12（`python -s` 禁用用户 site），NumPy 1.26.4、pandas 2.2.2、SciPy 1.13.1、scikit-learn 1.4.2、PyArrow 14.0.2；未修改系统依赖。

| 命令/检查 | 本次结果 |
| --- | --- |
| `python -s scripts/verify_external_data.py` | 14 个随包 CSV 的 SHA-256 全部通过，明确列出 A1/A2/A3/A18 未包含 |
| `python -s scripts/verify_release.py` | 68 个复制文件哈希通过；五组保留集共 350 项指标通过；冻结方程与标准化 theta 表示一致；列重排不改变结果；非法配比被拒绝 |
| `python -s scripts/predict.py` | 生成 256 行、13 个目标的预测及综合均值 |
| `python -s scripts/prepare_mixture_data.py` | 从随包原始 CSV 审计并生成六组配比/Loss 配对数据 |
| `python -s scripts/03_fit_mixture.py --output-dir runs/mixture_reproduction` | 完成训练集交叉验证、选参和重新拟合 |
| `python -s scripts/verify_release.py --model runs/mixture_reproduction/models/frozen_main_model.json` | 重新拟合模型的同一组 350 项指标全部通过 |
| `python -s scripts/verify_external_data.py --full --data-dir <本地原始A数据目录>` | A1–A18 全部哈希通过；四个大文件仍留在原目录，未收入发布包 |

重新拟合的 1M 综合 RMSE=0.07786861632586123，R²=0.9213704737621482，与冻结发布指标一致。临时预测、配对 Parquet、拟合输出和 Python 缓存在核验后清理，不作为第二份结果提交。

本次没有重跑逐文本质量评分、500 次质量重抽样、冲突全量复核和制图；这些环节需要完整外部数据及更长运行。已有质量统计和历史冲突核验来自 `provenance/historical_checks/`，未冒充本次新验证。人工效度仍为 pending。

## 完整数据下载入口

`python -s -m unittest discover -s tests -v` 的 9 项离线测试通过，覆盖成功下载、重复执行不再下载、已有不同文件与并发产生文件不被覆盖、SHA-256 错误、长度不足/超长、网络失败、流中断、临时文件清理和路径穿越拒绝，并确认原清单四文件合计 309,914,000 字节。测试使用注入的内存响应，不下载大语料；没有将离线测试写成 GitHub Release 实际下载成功。发布链接和附件可达性由发布流程另行核对。
