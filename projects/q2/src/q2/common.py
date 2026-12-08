"""只读来源记录、文件哈希和误差指标；模型公式不在此处。"""
from __future__ import annotations
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from pathlib import Path
from . import runtime as rt
from .constants import Q1_FILES, Q1_CORE


def ensure_dirs() -> None:
    for name in ['audit','intermediate','models','tables','figures','logs']:
        (rt.OUT/name).mkdir(parents=True,exist_ok=True)


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')


def manifest(paths: list[Path]) -> list[dict]:
    return [dict(path=rt.display_path(p),bytes=p.stat().st_size,sha256=sha256(p)) for p in paths]


def input_paths():
    # Record every available Q1 artifact, while the 01-04 core stages require
    # only the four files listed in Q1_CORE. Later uncertainty checks enforce
    # their own additional inputs.
    return sorted(rt.BROOT.rglob('*.csv')), [rt.Q1/n for n in Q1_FILES if (rt.Q1/n).is_file()]


def snapshot_inputs(label: str) -> None:
    """完整审计的来源快照。缺少说明文档只记录缺失，不伪造正文。"""
    from .preflight import check_q1_contract
    ensure_dirs(); b,q=input_paths()
    if len(b)!=19:raise ValueError(f'此版本需要19个 B CSV（包括8个 B3轨迹），实际 {len(b)}。')
    check_q1_contract(required=Q1_CORE)
    docs=[rt.SPEC_FILE,rt.SOURCE_DOCS/'数据说明.pdf',rt.SOURCE_DOCS/'算力约束下提升大语言模型能力的资源配置建模.docx']
    more=[p for p in docs if p.is_file()]
    write_json(rt.OUT/'audit'/'source_document_availability.json',
               {'available':[rt.display_path(p) for p in more],
                'missing':[rt.display_path(p) for p in docs if not p.is_file()],
                'note':'说明文档不参与数值拟合。缺失时不声称复现原报告的全部原始文档哈希。'})
    for prefix,paths in [('input',b+more),('q1_import',q)]:
        now=manifest(paths);write_json(rt.OUT/'audit'/f'{prefix}_manifest_{label}.json',now)
        if label=='before':write_json(rt.OUT/'audit'/f'{prefix}_manifest.json',now)
        else:
            before=rt.OUT/'audit'/f'{prefix}_manifest_before.json'
            if not before.is_file():raise FileNotFoundError(f'缺少 before 清单：{before}')
            if json.loads(before.read_text(encoding='utf8'))!=now:raise RuntimeError(f'只读输入在运行中变化：{prefix}')


def environment():
    rt.environment_record('audit')
    obj=json.loads((rt.OUT/'audit/refactor_run_metadata.json').read_text(encoding='utf8'))
    write_json(rt.OUT/'audit/run_environment.json',obj)


def source_frame(filename, source_type, role, group_cols):
    path=rt.BROOT/filename;x=pd.read_csv(path)
    x.insert(0,'source_file',rt.display_path(path));x.insert(1,'source_row',np.arange(2,len(x)+2))
    x['source_type']=source_type;x['role']=role
    x['design_group']=x[group_cols].astype(str).agg('|'.join,axis=1) if group_cols else filename
    if 'Q_score' not in x:x['Q_score']=np.nan
    x['recipe_observed']=False
    return x


def metrics(y,yp,label,independent_groups=None):
    y=np.asarray(y,float);yp=np.asarray(yp,float);valid=np.isfinite(y)&np.isfinite(yp);y,yp=y[valid],yp[valid]
    d=dict(label=label,n=len(y),n_design_groups=(len(pd.unique(np.asarray(independent_groups)[valid])) if independent_groups is not None else None))
    if not len(y):
        d.update(mae=np.nan,rmse=np.nan,r2=np.nan,spearman=np.nan,kendall=np.nan,bias=np.nan,status='no_valid_rows');return d
    r=yp-y;sst=np.sum((y-y.mean())**2)
    rank_ok=len(y)>2 and len(np.unique(y))>1 and len(np.unique(yp))>1
    d.update(mae=float(np.mean(abs(r))),rmse=float(np.sqrt(np.mean(r**2))),r2=float(1-np.sum(r*r)/sst) if sst>0 else np.nan,
             spearman=float(spearmanr(y,yp).statistic) if rank_ok else np.nan,
             kendall=float(kendalltau(y,yp).statistic) if rank_ok else np.nan,
             bias=float(np.mean(r)),status='ok' if sst>0 else 'constant_target')
    return d
