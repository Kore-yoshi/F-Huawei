"""统一路径与运行记录。相对路径基于项目根目录，不基于终端当前目录。"""
from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import json
import platform
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/reproduction'
BROOT = ROOT / 'real_attachments/B_scaling_laws'
Q1 = ROOT / 'imports/Q1-v2.1'
SOURCE_DOCS = ROOT / 'source_documents'
SPEC_FILE = SOURCE_DOCS / 'F_Q2_Model_Spec_and_Codex.md'
SEED = 20260923
BOOTSTRAP_REPS = 300
ALLOW_Q1_VERSION_CHANGE = False


def path(value: str | Path) -> Path:
    p = Path(value).expanduser()
    return (ROOT / p).resolve() if not p.is_absolute() else p.resolve()


def display_path(value: str | Path) -> str:
    p = Path(value).resolve()
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)


def configure(args) -> None:
    global OUT, BROOT, Q1, SOURCE_DOCS, SPEC_FILE, SEED, BOOTSTRAP_REPS, ALLOW_Q1_VERSION_CHANGE
    OUT = path(args.output_dir)
    BROOT = path(args.data_dir)
    Q1 = path(args.q1_dir)
    SOURCE_DOCS = path(args.source_docs_dir)
    SPEC_FILE = path(args.spec_file) if args.spec_file else SOURCE_DOCS / 'F_Q2_Model_Spec_and_Codex.md'
    SEED = args.seed
    BOOTSTRAP_REPS = args.bootstrap_reps
    ALLOW_Q1_VERSION_CHANGE = args.allow_q1_version_change
    for protected in (ROOT/'outputs_q2_v1', ROOT/'legacy', BROOT, Q1, SOURCE_DOCS):
        if OUT == protected or OUT.is_relative_to(protected) or protected.is_relative_to(OUT):
            raise ValueError(f'输出目录与只读输入/历史目录重叠：{OUT}；请使用 runs/ 下的独立目录。')
    if SEED < 0 or BOOTSTRAP_REPS < 1:
        raise ValueError('seed 必须非负；bootstrap-reps 必须大于零。')


def stamp() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def read_status() -> dict:
    p = OUT/'audit/refactor_stage_status.json'
    return json.loads(p.read_text(encoding='utf8')) if p.exists() else {'implementation':'Q2-refactored-1.1','completed':{},'stale':{},'history':[]}


def save_status(obj: dict) -> None:
    p = OUT/'audit/refactor_stage_status.json'
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')


def begin(stage: str, downstream: list[str]) -> None:
    s=read_status()
    for name in [stage]+downstream:
        s.setdefault('completed',{}).pop(name,None)
        s.setdefault('stale',{})[name]=f'上游 {stage} 已开始重跑；旧文件尚未删除，不代表当前结果。'
    s['running']={'stage':stage,'started':stamp()}
    save_status(s)


def finish(stage: str, success: bool, error: str | None = None, manifest: list | None = None) -> None:
    s=read_status(); rec=s.pop('running',{'stage':stage})
    rec.update(finished=stamp(),status='complete' if success else 'failed',seed=SEED)
    if error:rec['error']=error
    if manifest is not None:rec['inputs']=manifest
    s.setdefault('history',[]).append(rec)
    if success:
        s.setdefault('completed',{})[stage]=rec
        s.setdefault('stale',{}).pop(stage,None)
    save_status(s)


def environment_record(stage: str) -> None:
    from importlib.metadata import version, PackageNotFoundError
    versions={}
    for name in ['numpy','pandas','scipy','scikit-learn','matplotlib','pyarrow','pypdf']:
        try:versions[name]=version(name)
        except PackageNotFoundError:versions[name]=None
    obj={'stage':stage,'timestamp':stamp(),'seed':SEED,'bootstrap_reps':BOOTSTRAP_REPS,
         'python':platform.python_version(),'platform':platform.platform(),'packages':versions,
         'command':sys.argv,'data_dir':str(BROOT),'q1_dir':str(Q1),'output_dir':str(OUT),
         'allow_q1_version_change':ALLOW_Q1_VERSION_CHANGE,
         'note':'仅记录当前阶段与环境；不把缓存导入或单独写报告称为原始数据完整复现。'}
    p=OUT/'audit/refactor_run_metadata.json';p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
