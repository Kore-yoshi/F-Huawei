"""兼容原内部导入名；实现已拆到三个职责模块。"""
from .scenario_definitions import ANCHOR_LOGC,CONTEXTS,COST_NAMES,write_definitions
from .scan_diagnostics import profile_s,_allocation_row,_anchor_starts,_top_distinct,_record
from .budget_scan import optimize_scan
