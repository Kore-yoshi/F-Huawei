# 发布核验（2026-12-08）

本次在发布目录实际执行，未运行完整预算扫描或抽样重优化。

| 检查 | 结果 |
| --- | --- |
| 数值核心输入预检 | 通过；显式接受近邻 Q1 命名接口 |
| `01_audit_data.py` | 通过；读取包内 C7 与冻结 Q1/Q2 输入 |
| `02_build_bridge.py` | 通过；新生成桥接摘要与归档 JSON 完全一致 |
| 单元/工程测试 | 共 37 项，35 通过，2 项跳过，无失败 |
| README 与归档主报告中的本地链接 | 检查通过 |

两项跳过仅针对不随最小发布携带的 `legacy/` 代码保存及旧/新实现对比。数学、梯度、预算闭合、Brent 内层、主动集、检查点、阶段顺序和异目录 CLI 测试均实际执行。测试子进程已明确使用 UTF-8 和 `-s`，修复 Windows 中文输出解码及用户 site-packages 干扰。

环境：Python 3.12.4，NumPy 1.26.4、Pandas 2.2.2、SciPy 1.13.1、Matplotlib 3.8.4、PyArrow 14.0.2；运行设置 `PYTHONNOUSERSITE=1`。本项目也提供 Python 3.11 的兼容依赖范围。

```bash
python -s scripts/00_check_inputs.py --mode raw --allow-input-version-change
python -s scripts/01_audit_data.py --allow-input-version-change --output-dir runs/release_check
python -s scripts/02_build_bridge.py --allow-input-version-change --output-dir runs/release_check
python -s -m unittest discover -s tests -v
```

归档 `results/audit/refactor_result_checks.md` 中的 23 项通过属于原运行的保存值核验，不是本次从头执行 1596 配置优化的声明。发布时移除本次生成的临时 `runs/` 和 Python 缓存；源目录保持不变。
