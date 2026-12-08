"""运行目录、阶段状态与检查点防串用；不参与数学模型。"""
from __future__ import annotations
from datetime import datetime,timezone
from pathlib import Path
import json
import os
import shutil
from . import common as c

def utc_now():return datetime.now(timezone.utc).isoformat()

def _path(value,default):
    p=Path(value) if value else Path(default)
    return (c.HERE/p).resolve() if not p.is_absolute() else p.resolve()

def configure(args):
    c.OUT=_path(getattr(args,'output_dir',None),os.environ.get('Q3_OUTPUT_DIR','runs/reproduction'))
    c.Q1=_path(getattr(args,'q1_dir',None),os.environ.get('Q3_Q1_DIR','inputs/Q1-v2.1'))
    c.Q2=_path(getattr(args,'q2_dir',None),os.environ.get('Q3_Q2_DIR','inputs/Q2-v1.0'))
    data=_path(getattr(args,'data_dir',None),os.environ.get('Q3_DATA_DIR','inputs/C_efficiency_evolution'))
    c.C7=data/'model_architecture_metadata.csv'
    c.DOCUMENT_DIR=_path(getattr(args,'document_dir',None),'inputs/documents')
    c.ALLOW_INPUT_VERSION_CHANGE=bool(getattr(args,'allow_input_version_change',False))
    c.REQUIRE_DOCUMENTS=bool(getattr(args,'require_documents',False))
    # A result directory may neither contain nor be contained by protected inputs/history/code.
    protected=[c.HERE/'results',c.HERE/'reference_results',c.HERE/'legacy',c.HERE/'src',c.HERE/'docs',c.HERE/'configs',c.HERE/'tests',
               c.HERE/'checks',c.HERE/'scripts',c.HERE/'inputs',c.Q1,c.Q2,data,c.DOCUMENT_DIR]
    for base in protected:
        b=base.resolve()
        if c.OUT==b or c.OUT.is_relative_to(b) or b.is_relative_to(c.OUT):
            raise ValueError(f'输出目录与受保护目录重叠：{c.OUT} / {b}。请选择 runs/ 下的新目录。')
    if getattr(args,'seed',c.SEED)!=c.SEED:
        raise ValueError('本方案原随机种子固定为 20260923；不能只改命令行并声称复现原实验。')
    c.INPUTS=c.core_inputs()+[c.DOCUMENT_DIR/x for x in c.DOC_FILES]
    for k,v in [('Q3_OUTPUT_DIR',c.OUT),('Q3_Q1_DIR',c.Q1),('Q3_Q2_DIR',c.Q2),('Q3_DATA_DIR',data)]:os.environ[k]=str(v)
    c.ensure_dirs()

def state():
    p=c.OUT/'audit/refactor_stage_status.json'
    return json.loads(p.read_text(encoding='utf8')) if p.exists() else dict(completed={},stale={},origin='new_output_directory')

def write_state(s):c.save_json(c.OUT/'audit/refactor_stage_status.json',s)

def invalidate(stage,dependencies):
    s=state();affected={stage}
    changed=True
    while changed:
        changed=False
        for key,parents in dependencies.items():
            if key not in affected and affected.intersection(parents):affected.add(key);changed=True
    for key in affected:
        s.setdefault('completed',{}).pop(key,None)
        if key!=stage:s.setdefault('stale',{})[key]=dict(reason=f'上游 {stage} 已开始重算',time=utc_now())
    s.setdefault('stale',{}).pop(stage,None)
    s['running']=dict(stage=stage,time=utc_now());write_state(s)

def complete(stage,input_records):
    s=state();s.pop('running',None);s.setdefault('stale',{}).pop(stage,None)
    s.setdefault('completed',{})[stage]=dict(time=utc_now(),seed=c.SEED,inputs=input_records)
    write_state(s)

def checkpoint_guard(stage,records,restart=False):
    if stage not in ['regimes','uncertainty']:return
    if stage=='regimes':
        paths=[c.OUT/f'tables/{x}' for x in ['event_refinement_checkpoint.csv','event_refinement_checkpoint_log.csv','event_solver_runs_checkpoint.csv']]
        paths+=[c.OUT/'audit/event_refinement_input_identity.json']
    else:paths=[c.OUT/'intermediate/uncertainty_checkpoint']
    code={p.name:c.sha256(p) for p in sorted((c.HERE/'src/q3').glob('*.py'))}
    expected=dict(inputs=records,code=code,seed=c.SEED)
    guard=c.OUT/f'audit/refactor_{stage}_checkpoint_identity.json'
    exists=any(p.exists() for p in paths)
    old=json.loads(guard.read_text(encoding='utf8')) if guard.exists() else None
    if exists and old!=expected and not restart:
        raise RuntimeError(f'{stage} 检查点来源/代码身份未匹配；确认需要重新计算后加 --restart-checkpoints。不会复用修复前检查点。')
    if restart and (exists or guard.exists()):
        dest=c.OUT/'audit/refactor_checkpoint_archive'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')/stage
        for p in paths+[guard]:
            if p.exists():
                target=dest/p.relative_to(c.OUT);target.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(p),target)
    c.save_json(guard,expected)
