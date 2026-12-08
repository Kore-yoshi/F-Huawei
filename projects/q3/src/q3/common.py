"""共享路径和 JSON/哈希工具。入口先配置路径，再加载计算模块。"""
from __future__ import annotations
import hashlib
import json
import platform
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parents[2]
ROOT=HERE
OUT=HERE/"runs/reproduction"
Q1=HERE/"inputs/Q1-v2.1"
Q2=HERE/"inputs/Q2-v1.0"
C7=HERE/"inputs/C_efficiency_evolution/model_architecture_metadata.csv"
DOCUMENT_DIR=HERE/"inputs/documents"
SEED=20260923
ALLOW_INPUT_VERSION_CHANGE=False
REQUIRE_DOCUMENTS=False
Q1_FILES=["models/q2_named_interface.json","models/fixed_hyperparameter_model_bootstrap300.npz",
          "tables/quality_domains.csv","tables/mapping_assumptions.csv",
          "tables/quality_reference_refit_resample20.csv","intermediate/paired_train_1m.parquet"]
Q2_FILES=["models/q3_named_interface.json","models/bootstrap_parameters.npz","tables/bootstrap_replicates.csv",
          "tables/bridge_mapping_scenarios.csv","audit/q1_import_manifest.json",
          "models/baseline_parameters.json","models/quality_parameters.json"]
DOC_FILES=["F_Q3_Model_Spec_and_Codex.md","算力约束下提升大语言模型能力的资源配置建模.docx","数据说明.pdf"]
INPUTS=[]

def ensure_dirs():
    for d in ["audit","models","tables","intermediate","figures","logs"]:
        (OUT/d).mkdir(parents=True,exist_ok=True)

def sha256(path:Path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()

def save_json(path:Path,obj):
    """原子化写入，拒绝 NaN，避免中断留下半个 JSON。"""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    temp.replace(path)

def display_path(p):
    p=Path(p).resolve()
    try:return p.relative_to(HERE).as_posix()
    except ValueError:return str(p)

def manifest(paths):
    return [dict(path=display_path(p),bytes=Path(p).stat().st_size,sha256=sha256(p)) for p in paths]

def resolve_historical_path(name):
    """把历史工作区相对路径映射到显式指定的 Q1/Q2/C7 目录。"""
    s=str(name).replace("\\","/")
    for prefix,base in [("Q1-answer/outputs_q1_v2_1/",Q1),("Q2-answer/outputs_q2_v1/",Q2)]:
        if s.startswith(prefix):
            rel=Path(s[len(prefix):]);target=(base/rel).resolve()
            if not target.is_relative_to(base.resolve()):raise ValueError("unsafe historical input path")
            return target
    if s in {"real_attachments/C_efficiency_evolution/model_architecture_metadata.csv",
             "inputs/C_efficiency_evolution/model_architecture_metadata.csv"}:return C7
    for prefix,base in [("inputs/Q1-v2.1/",Q1),("inputs/Q2-v1.0/",Q2)]:
        if s.startswith(prefix):
            rel=Path(s[len(prefix):]);target=(base/rel).resolve()
            if not target.is_relative_to(base.resolve()):raise ValueError("unsafe cleaned input path")
            return target
    if s in DOC_FILES:return DOCUMENT_DIR/s
    raise ValueError(f"不能自动解释的历史输入路径：{name}；请核对版本清单。")

def core_inputs():return [C7]+[Q2/x for x in Q2_FILES]+[Q1/x for x in Q1_FILES]

def snapshot_inputs(which):
    paths=core_inputs()+[DOCUMENT_DIR/x for x in DOC_FILES if (DOCUMENT_DIR/x).is_file()]
    missing=[str(p) for p in core_inputs() if not p.is_file()]
    if missing:raise FileNotFoundError(f"Q3 核心输入缺失：{missing}")
    ensure_dirs();obj=manifest(paths)
    save_json(OUT/"audit"/f"input_manifest_{which}.json",obj)
    if which=="after":
        before=OUT/"audit/input_manifest_before.json"
        if before.is_file() and json.loads(before.read_text(encoding="utf8"))!=obj:
            raise RuntimeError("输入在本轮 Q3 运行期间发生变化，请勿混用不同版本结果。")

def output_manifest():
    files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name not in ['refactor_output_manifest.json'])
    save_json(OUT/'audit/refactor_output_manifest.json',[
        dict(path=p.relative_to(OUT).as_posix(),bytes=p.stat().st_size,sha256=sha256(p)) for p in files])

def environment():
    import importlib.metadata as md
    versions={}
    for name in ['numpy','pandas','scipy','matplotlib','pyarrow','scikit-learn']:
        try:versions[name]=md.version(name)
        except md.PackageNotFoundError:versions[name]=None
    data=dict(seed=SEED,python=platform.python_version(),platform=platform.platform(),
              python_executable=sys.executable,dependencies=versions,
              paths=dict(output=str(OUT),q1=str(Q1),q2=str(Q2),C7=str(C7)),
              meaning='本次入口环境；不表示原始数据完整复跑，也不覆盖历史 run_environment.json')
    save_json(OUT/'audit/refactor_run_metadata.json',data)
    return data
