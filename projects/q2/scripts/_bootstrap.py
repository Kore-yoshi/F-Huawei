"""编号脚本的启动准备。线程设置只设默认值，不覆盖用户已有设置。"""
from pathlib import Path
import os,sys
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(name,'1')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
def main_for(stage):
    from q2.cli import main
    return main(default_stage=stage)
