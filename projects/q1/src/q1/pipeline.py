"""兼容旧命令的薄入口；算法现已拆入各模块。默认输出改为 runs/reproduction。"""
from pathlib import Path
import sys
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from q1.cli import main

if __name__=='__main__':
    raise SystemExit(main())
