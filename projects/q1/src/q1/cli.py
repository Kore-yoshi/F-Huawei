"""各阶段命令入口。数学函数在独立模块中，本文件只负责顺序、路径与缺失输入检查。"""
from __future__ import annotations
import argparse
import json
import logging
import sys
from pathlib import Path
from . import runtime as rt
from .constants import DEFAULT_SEED, PAIR_FILES

STAGES=('audit','quality','model','quality-checks','conflict','mapping','model-checks','figures','report')


def _need(paths: list[str], prior: str) -> None:
    missing=[str(rt.OUTPUT/p) for p in paths if not (rt.OUTPUT/p).is_file()]
    if missing:
        raise FileNotFoundError('缺少前置产物：\n  '+'\n  '.join(missing)+f'\n请先执行 {prior}，并确保使用相同 --output-dir。')


def _pairs() -> list[str]:
    return [f'intermediate/paired_{split}_{scale}.parquet' for _,_,split,scale,_ in PAIR_FILES]


def _frozen():
    import numpy as np
    value=json.loads((rt.OUTPUT/'models/frozen_main_model.json').read_text(encoding='utf-8'))
    for key in ('beta','a','gamma','feature_std','target_mean','target_std','theta','pref'):
        value[key]=np.asarray(value[key])
    value['train_indices']=np.array([])
    return value


def run_stage(stage: str, seed: int) -> None:
    from .io_utils import filespec, write_input_manifest
    from .metadata import begin_stage, mark_stage, write_run_metadata
    logging.info('开始阶段 %s；输出目录 %s',stage,rt.OUTPUT)
    begin_stage(stage)
    if stage=='audit':
        from .preflight import check
        status=check('raw')
        if not status['ok']:
            missing=[x['expected'] for x in status['files'] if not x['ok']]
            missing.extend('Python dependency: '+d['package'] for d in status['dependencies'] if d['required'] and not d['installed'])
            raise FileNotFoundError('完整审计缺少输入/依赖：\n  '+'\n  '.join(missing)+'\n先运行 scripts/00_check_inputs.py --mode raw。')
        from .audit import audit_and_load,audit_mixtures,write_a_inventory
        _,_,_,identity=audit_and_load()
        audit_mixtures()
        write_a_inventory(identity)
        write_input_manifest()
    elif stage=='quality':
        _need(['intermediate/quality_unique_documents_raw.parquet'],'01_audit_data.py')
        import pandas as pd
        from .quality_scoring import score_quality
        unique=pd.read_parquet(rt.OUTPUT/'intermediate/quality_unique_documents_raw.parquet')
        score_quality(None,unique)
    elif stage=='model':
        _need(_pairs(),'01_audit_data.py')
        from .audit import load_pairdata_from_parquet
        from .mixture_training import model_stage
        model_stage(load_pairdata_from_parquet(),seed)
    elif stage=='quality-checks':
        _need(['intermediate/quality_scored_unique.parquet','intermediate/quality_utilities_imputed.parquet',
               'intermediate/quality_unique_documents_raw.parquet','intermediate/quality_source_records.parquet',
               'intermediate/indicators_utility_unimputed.parquet','models/quality_reference_fit.json',
               'tables/quality_redundancy_correlations.csv'],'01、02 阶段')
        from .quality_validation import quality_bootstrap,sensitivity_stage,evaluator_leave_one_source_out
        from .review_viewer import write_review_readme
        quality_bootstrap(500,seed)
        sensitivity_stage(seed)
        evaluator_leave_one_source_out()
        write_review_readme()
    elif stage=='conflict':
        _need(['intermediate/quality_scored_unique.parquet',
               'intermediate/quality_utilities_imputed.parquet',
               'intermediate/quality_unique_documents_raw.parquet',
               'models/quality_reference_fit.json'], '02_score_quality.py')
        from .quality_conflict import resolve_quality_conflicts
        resolve_quality_conflicts()
    elif stage=='mapping':
        _need(_pairs()+['tables/quality_domains.csv','tables/quality_document_bootstrap500.csv'],'01、02、04 阶段')
        f=filespec()
        if not f['A16'].is_file():
            raise FileNotFoundError(f"映射需要 A16：{f['A16']}。缓存复算可显式用 --mapping-file 指向旧 mapping_assumptions.csv，不能将其写成重新审计原始 A16。")
        from .audit import load_pairdata_from_parquet
        from .mapping import mapping_stage
        mapping_stage(load_pairdata_from_parquet())
    elif stage=='model-checks':
        _need(_pairs()+['models/frozen_main_model.json'],'01、03 阶段')
        from .audit import load_pairdata_from_parquet
        from .mixture_validation import model_bootstrap,rounding_sensitivity
        from .mixture_effects import effect_stage
        pairs=load_pairdata_from_parquet();frozen=_frozen()
        model_bootstrap(pairs,frozen,300,seed)
        effect_stage(pairs,frozen,300,seed)
        rounding_sensitivity(pairs,frozen,100,seed)
    elif stage=='figures':
        _need(['intermediate/quality_scored_unique.parquet','intermediate/quality_utilities_imputed.parquet',
               'intermediate/quality_unique_documents_raw.parquet','intermediate/qmix_all_recipes.parquet',
               'intermediate/quality_conflict_resolved.parquet',
               'tables/quality_conflict_domains.csv','tables/quality_conflict_classes.csv',
               'intermediate/predictions_test_1m.parquet','tables/quality_domains.csv',
               'tables/quality_redundancy_correlations.csv','tables/cross_scale_and_estimate_consistency.csv',
               'tables/exact_replacement_effects.csv','tables/quality_sensitivity.csv'],'02–06 阶段')
        from .figures import render_figures
        render_figures()
    elif stage=='report':
        _need(['tables/quality_domains.csv','tables/frozen_model_metrics.csv',
               'tables/quality_conflict_domains.csv','tables/quality_conflict_classes.csv',
               'models/selected_hyperparameters.json','models/frozen_main_model.json','audit/identity_report.json',
               'tables/extension_stability_old_new.csv','tables/quality_sensitivity.csv',
               'tables/mapping_assumptions.csv','tables/fixed_control_metrics.csv',
               'tables/rank_regret_test_1m.csv','tables/rounding_sensitivity_summary.csv',
               'tables/mixture_model_bootstrap300_summary.csv'],'01–06 阶段，或指定现有 outputs')
        from .reports import write_reports
        write_reports()
    else:
        raise ValueError(f'未知阶段 {stage}')
    mark_stage(stage,seed)
    write_run_metadata(seed,stage)
    logging.info('阶段完成 %s',stage)


def main(argv=None, default_stage: str='all') -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=[*STAGES,'post','all'],default=default_stage)
    parser.add_argument('--data-dir',help='原始 A_data_value 文件夹；相对路径按项目根目录解析')
    parser.add_argument('--mapping-file',help='显式替代 A16 的映射表，仅用于有说明的缓存复算')
    parser.add_argument('--output-dir',default='runs/reproduction',help='默认 runs/reproduction，不覆盖历史 outputs')
    parser.add_argument('--seed',type=int,default=DEFAULT_SEED,help='控制模型 CV 和重抽样；质量评分的固定参考抽样设定保持原 20260923')
    args=parser.parse_args(argv)
    rt.configure(data_dir=args.data_dir,output_dir=args.output_dir,mapping_file=args.mapping_file)
    rt.prepare_output()
    from .io_utils import setup
    setup(rt.OUTPUT/'logs/q1_refactor_run.log')
    stages=STAGES if args.stage=='all' else (STAGES[3:] if args.stage=='post' else [args.stage])
    try:
        for stage in stages:run_stage(stage,args.seed)
    except (FileNotFoundError,ImportError,ValueError) as error:
        logging.error('%s',error)
        return 2
    return 0
