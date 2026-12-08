"""扫描预算并优化配置；实际逻辑由 q3.cli 调度。"""
from _bootstrap import main_for

if __name__=="__main__":
    raise SystemExit(main_for("optimize"))
