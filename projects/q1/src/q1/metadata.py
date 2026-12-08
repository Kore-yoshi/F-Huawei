"""记录本次执行环境与已完成阶段，不把旧日志中的成功当作本次验证。"""
from __future__ import annotations
import importlib.metadata
import json
import platform
import sys
import time
from . import runtime as rt
from .io_utils import dumpjson


# 上游重跑后，旧的下游完成标记不能继续代表当前输入的计算结果。
DOWNSTREAM = {
    'audit': {'quality', 'model', 'quality-checks', 'conflict', 'mapping', 'model-checks', 'figures', 'report'},
    'quality': {'quality-checks', 'conflict', 'mapping', 'figures', 'report'},
    'model': {'model-checks', 'figures', 'report'},
    'quality-checks': {'mapping', 'figures', 'report'},
    'conflict': {'figures', 'report'},
    'mapping': {'figures', 'report'},
    'model-checks': {'figures', 'report'},
    'figures': {'report'},
    'report': set(),
}


def begin_stage(stage: str) -> None:
    """清除当前及受影响下游的成功标记；失败不保留此前的“成功”。"""
    if stage not in DOWNSTREAM:
        raise ValueError(f'未知阶段 {stage}')
    path = rt.OUTPUT / 'audit/refactor_stage_status.json'
    status = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {
        'implementation': '2.1-refactor', 'completed': {}
    }
    invalidated = {stage} | DOWNSTREAM[stage]
    for item in invalidated:
        status.setdefault('completed', {}).pop(item, None)
    for dependent, flag in (
        ('mapping', 'mapping_aligned_by_domain_name'),
        ('model-checks', 'effect_delta_mask_fixed'),
        ('quality-checks', 'all_sensitivity_ranking_fields_written'),
    ):
        if dependent in invalidated:
            status.pop(flag, None)
    status['running_stage'] = stage
    status['invalidated_by_last_start'] = sorted(invalidated)
    dumpjson(status, path)


def mark_stage(stage: str, seed: int) -> None:
    path=rt.OUTPUT/'audit/refactor_stage_status.json'
    status=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'implementation':'2.1-refactor','completed':{}}
    status.pop('running_stage', None)
    status['completed'][stage]={'seed':seed,'finished_at':time.strftime('%Y-%m-%d %H:%M:%S %z')}
    if stage=='mapping':status['mapping_aligned_by_domain_name']=True
    if stage=='model-checks':status['effect_delta_mask_fixed']=True
    if stage=='quality-checks':status['all_sensitivity_ranking_fields_written']=True
    dumpjson(status,path)


def write_run_metadata(seed: int, stage: str) -> None:
    versions={}
    for name in ['numpy','pandas','scipy','scikit-learn','matplotlib','pyarrow','tabulate']:
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    dumpjson({'implementation':'2.1-refactor','seed':seed,'stage':stage,'python':sys.version,
              'platform':platform.platform(),'dependencies':versions,'data_dir':str(rt.DATA_DIR),
              'output_dir':str(rt.OUTPUT),'timestamp':time.strftime('%Y-%m-%d %H:%M:%S %z'),
              'note':'此文件只说明已执行阶段与环境；未声明原始数据完整复跑成功。'},
             rt.OUTPUT/'audit/refactor_run_metadata.json')
