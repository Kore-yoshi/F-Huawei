"""文件定位、JSON/CSV 写入、输入清单与基本数据检查。原始文件始终只读。"""
from __future__ import annotations
import hashlib
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from . import runtime as rt
from .constants import PAIR_FILES


def display_path(path: str | Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(rt.ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _extension(pattern: str, original_name: str) -> Path:
    directory = rt.DATA_DIR / 'slimpajama_quality_extended'
    matches = sorted(directory.glob(pattern))
    if len(matches) > 1:
        raise ValueError(f'{directory} 中 {pattern} 匹配多个文件。原实现按每域一个文件读取；请先核对输入版本，不会静默漏读。')
    return matches[0] if matches else directory / original_name


def filespec() -> dict[str, Path]:
    a = rt.DATA_DIR
    return {
        'A1': a / 'slimpajama_quality_signal_sample.jsonl.xz',
        'A2': _extension('arxiv_*.jsonl.xz', 'arxiv_part-6777d8857c6e-000486.jsonl.xz'),
        'A3': _extension('github_*.jsonl.xz', 'github_part-6777d8857c6e-000275.jsonl.xz'),
        'A16': rt.MAPPING_FILE if rt.MAPPING_FILE is not None else a / 'domain_mapping_guide.csv',
        'A17': a / 'regmix_domain_summary.csv',
        'A18': a / 'regmix_domain_sample.jsonl.xz',
        'mixdir': a / 'regmix_tables',
    }


def input_files() -> list[tuple[str, Path]]:
    f = filespec()
    rows = [(tag, f[tag]) for tag in ('A1', 'A2', 'A3')]
    for i, (mf, lf, _, _, _) in enumerate(PAIR_FILES):
        rows.extend([(f'A{4 + 2*i}', f['mixdir'] / mf), (f'A{5 + 2*i}', f['mixdir'] / lf)])
    rows.extend([(tag, f[tag]) for tag in ('A16', 'A17', 'A18')])
    return rows


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dumpjson(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def safe_csv(df: pd.DataFrame, path: str | Path) -> None:
    """保留旧实现的 CSV 公式注入防护；仅处理字符串，不改变数值。"""
    x = df.copy()
    for col in x.select_dtypes(include='object'):
        x[col] = x[col].map(lambda value: "'" + value if isinstance(value, str)
                           and value.startswith(('=', '+', '-', '@', '\t', '\r')) else value)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x.to_csv(path, index=False, encoding='utf-8-sig')


def setup(logpath: str | Path) -> None:
    Path(logpath).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s', force=True,
        handlers=[logging.StreamHandler(), logging.FileHandler(logpath, encoding='utf-8')])


def validate_compositions(p: np.ndarray, context: str = '') -> None:
    """在闭合归一化前检查；不会用截断或填补掩盖非法输入。"""
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[1] != 17:
        raise ValueError(f'{context}: 配比必须是 n×17 矩阵。')
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError(f'{context}: 配比含缺失、无穷大或负数。')
    if (p.sum(axis=1) <= 0).any():
        raise ValueError(f'{context}: 配比存在总和为零的行。')


def write_input_manifest() -> None:
    """本次只核查问题一实际输入，不声称重新核查原包中的 B/C 数据。"""
    rows = [{'id': tag, 'path': display_path(path), 'bytes': path.stat().st_size,
             'sha256': sha256(path)} for tag, path in input_files()]
    dumpjson({'scope': 'Q1 A1–A18 actual input files', 'input_mode': 'read-only files',
              'files': rows}, rt.OUTPUT / 'audit' / 'input_manifest.json')
