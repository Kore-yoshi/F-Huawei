"""Numbered scripts work both from the project root and via absolute paths."""
from pathlib import Path
import sys
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))
def run(stage):
    from q4.cli import main
    raise SystemExit(main(stage))
