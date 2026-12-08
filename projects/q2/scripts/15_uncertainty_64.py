"""Run 6.4 joint bootstrap and sensitivity using frozen 6.1/6.2 inputs."""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(name, '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from q2.phase64_uncertainty import run

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--frozen-dir', type=Path, default=ROOT / 'runs/q1_current_61_62')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'runs/q1_current_63_64/uncertainty')
    parser.add_argument('--bootstrap-reps', type=int, default=300)
    parser.add_argument('--seed', type=int, default=20260923)
    args = parser.parse_args()
    if not 1 <= args.bootstrap_reps <= 300:
        parser.error('--bootstrap-reps must be 1..300')
    result = run(ROOT, (ROOT / args.frozen_dir).resolve(),
                 (ROOT / args.output_dir).resolve(), args.bootstrap_reps, args.seed)
    print(result)

if __name__ == '__main__':
    main()
