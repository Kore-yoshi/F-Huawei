"""先设置线程和源码目录，再进入共享命令行。"""
from pathlib import Path
import os
import sys
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(key,'1')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
def main_for(stage):
    from q3.cli import main
    return main(default_stage=stage)
