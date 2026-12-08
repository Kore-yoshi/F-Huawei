"""Generate 6.4 source validation from frozen 6.1/6.2 without fitting."""
from __future__ import annotations
import argparse
from pathlib import Path
import _bootstrap  # noqa: F401 - adds src/ to sys.path
from q2.phase64_validation import run

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--frozen-dir', default='runs/q1_current_61_62')
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    source = (ROOT / args.frozen_dir).resolve()
    output = (ROOT / args.output_dir).resolve()
    if not output.is_relative_to(ROOT / 'runs'):
        raise ValueError('Output must be a new directory under runs/')
    table = run(source, output)
    print(f'Saved {len(table)} validation metric rows to {output}')


if __name__ == '__main__':
    main()
