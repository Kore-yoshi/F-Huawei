# 配置记录与真正的算法设定

三个JSON保存原输入哈希、主运行环境、不确定性续算环境。它们用于追溯和身份核对，不是模型可调参数文件。主公式在`bridge.py`，成本在`costs.py`，预算与场景在`scenario_definitions.py`，数值求解在`reduced.py/hull_solver.py`。输出目录的solver_config/scenario_definitions也是运行记录；单独修改它们不会改变源码里的网格。

本版固定种子20260923；修改算法设定应建立新实验并重算相关下游，不能保留原版本的输入身份声明。
