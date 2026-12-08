"""统一管理路径；不依赖运行命令时的工作目录。"""
from __future__ import annotations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'real_attachments' / 'A_data_value'
OUTPUT = ROOT / 'runs' / 'reproduction'
MAPPING_FILE: Path | None = None


def configure(root: str | Path | None = None, data_dir: str | Path | None = None,
              output_dir: str | Path | None = None,
              mapping_file: str | Path | None = None) -> None:
    """相对路径始终相对于项目根目录；默认不覆盖包内 outputs。"""
    global ROOT, DATA_DIR, OUTPUT, MAPPING_FILE
    if root is not None:
        ROOT = Path(root).expanduser().resolve()
    def resolve(value: str | Path) -> Path:
        path = Path(value).expanduser()
        return (path if path.is_absolute() else ROOT / path).resolve()
    DATA_DIR = resolve(data_dir) if data_dir is not None else ROOT / 'real_attachments' / 'A_data_value'
    OUTPUT = resolve(output_dir) if output_dir is not None else ROOT / 'runs' / 'reproduction'
    MAPPING_FILE = resolve(mapping_file) if mapping_file is not None else None
    if OUTPUT == DATA_DIR or DATA_DIR in OUTPUT.parents:
        raise ValueError('输出目录不能放在原始数据目录内。')


def outdir() -> Path:
    return OUTPUT


def prepare_output() -> None:
    for name in ('audit', 'intermediate', 'models', 'tables', 'figures', 'review', 'logs'):
        (OUTPUT / name).mkdir(parents=True, exist_ok=True)
