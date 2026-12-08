# 发布核验（2026-12-08）

本次在发布目录实际执行；未运行完整 500 次 Bootstrap 或完整未来前沿流水线。

| 检查 | 结果 |
| --- | --- |
| C8 压缩包与成员验证 | SHA-256、大小、1958 文件数量全部通过；其余冻结输入逐文件校验通过 |
| 解包路径边界 | 5 类绝对路径、上级路径、Windows 路径拒绝检查通过 |
| 原始输入预检 | 通过，包含 C8=1958、Pythia README=7、`pdftotext` 可用 |
| `01_audit_data.py` | 通过；1973 项 C 类原始身份检查无不匹配 |
| `02_fit_loss_bridge.py` | 通过；实际重算局部桥接 |
| `03_fit_evolution.py` | 通过；新 LOFO 汇总表全部数值与归档值一致，最大绝对差为 0 |
| 单元/工程测试 | 共 34 项，30 通过，4 项历史 cache 检查跳过，无失败 |
| README 与两份归档主报告的本地链接 | 检查通过 |

四项跳过沿用原工程规则，只依赖最小发布未附带的完整历史 cache。数学、失效原子性、时间可见性、固定种子、阶段依赖和输入缺失检查实际执行。测试子进程明确使用 UTF-8 和 `-s`，修复 Windows 中文输出解码及用户 site-packages 干扰。

环境：Python 3.12.4，NumPy 1.26.4、Pandas 2.2.2、SciPy 1.13.1、scikit-learn 1.4.2、Matplotlib 3.8.4；运行设置 `PYTHONNOUSERSITE=1`，使用系统 `pdftotext`。演进验证中常数预测的 Spearman 相关系数未定义会产生 `ConstantInputWarning`，阶段正常完成，不伪造相关值。

```bash
python -s scripts/prepare_inputs.py
python -s scripts/00_check_inputs.py --mode raw --output-dir runs/release_check
python -s scripts/01_audit_data.py --mode raw --output-dir runs/release_check
python -s scripts/02_fit_loss_bridge.py --mode raw --output-dir runs/release_check
python -s scripts/03_fit_evolution.py --mode raw --output-dir runs/release_check
python -s -m unittest discover -s tests -v
```

归档 22/22 保存结果核验与 500/500 Bootstrap 是原 `model_alignment_final` 运行记录。本次轻量发布检查不替代它们，也没有重算上游 Q1/Q2/Q3 研究。原只用于库存检查的历史 ZIP 已用 SHA-256 来源记录替代，审核表和数值输入保留。发布时移除本次生成的 `runs/`、Python 缓存与展开 C8，下载后先执行 `prepare_inputs.py` 即可恢复输入；源目录保持不变。
