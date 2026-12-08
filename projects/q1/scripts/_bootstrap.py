"""让 scripts 下的脚本可直接运行，不要求用户设置 PYTHONPATH。"""
from pathlib import Path
import os
import sys
# 在导入 NumPy 前设置默认线程数；已有用户环境设置优先，避免多折小矩阵过度并行。
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main_for(stage):
    from q1.cli import main
    return main(default_stage=stage)
