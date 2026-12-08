"""One public CLI for the numbered, independently runnable project stages."""
from __future__ import annotations
import argparse
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

PROJECT = Path(__file__).resolve().parents[2]
ORDER = ['audit','bridge','evolution','tasks','frontier','uncertainty','population-sensitivity',
         'historical-validation','contribution-bootstrap','sensitivity-propagation','figures','report','verify']
DEPS = {
    'audit': [], 'bridge': ['audit'], 'evolution': ['audit'], 'tasks': ['evolution'],
    'frontier': ['bridge','evolution'], 'uncertainty': ['frontier'],
    'population-sensitivity': ['frontier'], 'historical-validation': ['frontier'],
    'contribution-bootstrap': ['uncertainty'],
    'sensitivity-propagation': ['population-sensitivity','contribution-bootstrap'],
    'figures': ['tasks','historical-validation','sensitivity-propagation'],
    'report': ['tasks','historical-validation','sensitivity-propagation'],
    'verify': ['report'],
}
MODULES = {'audit':'io_audit','bridge':'bridge','evolution':'evolution','tasks':'tasks',
           'frontier':'frontier','uncertainty':'uncertainty','population-sensitivity':'population_sensitivity',
           'historical-validation':'historical_validation','contribution-bootstrap':'contribution_bootstrap',
           'sensitivity-propagation':'sensitivity_propagation','report':'reporting'}
PRIMARY = {
    'audit': ['tables/C1_canonical_models.csv','tables/approved_nd_verified.csv','tables/C4_compute_population.csv'],
    'bridge': ['tables/C6_high_bridge_fits.csv','tables/C6_named_join.csv'],
    'evolution': ['tables/evolution_training45.csv','models/evolution_main.json','models/shapley_decomposition.json'],
    'tasks': ['tables/C8_task_long_canonical.csv','tables/C8_BBH24_stratified.csv',
              'tables/C8_BBH24_standardized_year.csv'],
    'frontier': ['tables/frontier_target_dates.csv','tables/frontier_pseudo_hindcast.csv'],
    'uncertainty': ['tables/uncertainty_replicate_parameters.csv','tables/uncertainty_Q3_paired_draws.csv'],
    'population-sensitivity': ['tables/R3_C4_N_field_sources.csv','tables/fixed_evolution_sensitivities.csv'],
    'historical-validation': ['tables/frontier_pseudo_hindcast_v1_1.csv','tables/forecast_record_error_bands.csv'],
    'contribution-bootstrap': ['tables/shapley_bootstrap_draws.csv','tables/shapley_conditional_intervals.csv'],
    'sensitivity-propagation': ['tables/forecast_parameter_intervals_v1_2.csv',
                                'tables/structural_same_metric_envelopes_v1_2.csv',
                                'tables/sensitivity_propagated_forecasts.csv'],
    'figures': ['figures/three_uncertainty_kinds.png','figures/shapley_signed_intervals.png'],
    'report': ['final_report.md','现有结果分析报告.md','q4_named_interface.json'],
    'verify': ['audit/current_validation.json'],
}

def parse(stage, argv=None):
    p = argparse.ArgumentParser(description=f'Q4 step: {stage}; paths are relative to project root, not current directory.')
    p.add_argument('--config', default='configs/paths.json')
    p.add_argument('--mode', choices=['raw','cache'], default='cache' if stage == 'prepare-cache' else 'raw')
    for name in ['workspace-root','data-dir','reference-dir','q1-dir','q2-dir','q3-dir','output-dir','cache-dir']:
        p.add_argument('--'+name)
    p.add_argument('--seed', type=int)
    return p.parse_args(argv)

def configure(args):
    def absolute(value):
        p=Path(value).expanduser()
        return (PROJECT/p).resolve() if not p.is_absolute() else p.resolve()
    config_path=absolute(args.config)
    cfg=json.loads(config_path.read_text(encoding='utf-8'))
    allowed={'workspace_root','data_dir','reference_dir','q1_dir','q2_dir','q3_dir','output_dir','cache_dir','seed'}
    extra=set(cfg)-allowed
    if extra: raise ValueError(f'未知配置项：{sorted(extra)}')
    seed=args.seed if args.seed is not None else cfg.get('seed',20260923)
    if seed != 20260923: raise ValueError('本项目保留原随机调用顺序；复现种子必须为 20260923。')
    workspace=absolute(args.workspace_root or cfg.get('workspace_root','inputs'))
    defaults={'data_dir':workspace/'real_attachments/C_efficiency_evolution',
              'reference_dir':workspace/'Q4-reference','q1_dir':workspace/'Q1-answer/outputs_q1_v2_1',
              'q2_dir':workspace/'Q2-answer/outputs_q2_v1','q3_dir':workspace/'Q3-answer/outputs_q3_v1',
              'output_dir':PROJECT/'runs/reproduction','cache_dir':PROJECT/'reference_outputs'}
    paths={'workspace_root':workspace}
    for key,default in defaults.items():
        paths[key]=absolute(getattr(args,key,None) or cfg.get(key) or default)
    out=paths['output_dir']
    protected=[PROJECT/'results',PROJECT/'reference_outputs',PROJECT/'legacy',PROJECT/'src',PROJECT/'docs',PROJECT/'templates',PROJECT/'configs',PROJECT/'tests',PROJECT/'scripts',PROJECT/'checks',paths['cache_dir']]
    protected += [paths[k] for k in ['workspace_root','data_dir','reference_dir','q1_dir','q2_dir','q3_dir']]
    if out==PROJECT or out==Path(out.anchor): raise ValueError('输出不能是项目根目录或磁盘根目录。')
    for root in protected:
        if out.is_relative_to(root) or root.is_relative_to(out):
            raise ValueError(f'输出路径与只读输入/源码目录重叠：{out} ↔ {root}')
    for key,value in paths.items(): os.environ['Q4_'+key.upper()]=str(value)
    paths={k:str(v) for k,v in paths.items()}
    paths['seed']=seed
    return paths

def check_inputs(mode, paths):
    """No scientific-library import is needed just to list missing dependencies."""
    checks=[]
    for distribution in ['numpy','pandas','scipy','scikit-learn','matplotlib']:
        try:
            version=importlib.metadata.version(distribution); ok=True
        except importlib.metadata.PackageNotFoundError:
            version='not installed'; ok=False
        checks.append(dict(kind='dependency',name=distribution,ok=ok,detail=version))
    if mode=='cache':
        cache=Path(paths['cache_dir'])
        needed=set(sum((PRIMARY[k] for k in PRIMARY if k not in ['figures','report','verify']), []))
        needed.update(['audit/C1_raw_scored.csv','models/C4_compute_trend.json','models/C6_empirical_high_bridge.json'])
        for name in sorted(needed): checks.append(dict(kind='cache',name=name,ok=(cache/name).is_file(),detail=str(cache/name)))
    else:
        # Build the dependency inventory without importing numpy/pandas when missing.
        root=Path(paths['workspace_root']); raw=Path(paths['data_dir']); ref=Path(paths['reference_dir'])
        q1,q2,q3=(Path(paths[k]) for k in ['q1_dir','q2_dir','q3_dir'])
        need=[root/n for n in ['算力约束下提升大语言模型能力的资源配置建模.docx','数据说明.pdf','F_Q4_Model_Spec_and_Codex.md','ARCHIVE_PROVENANCE.json']]
        need += [ref/n for n in ['release_manifest.json','audit/approved_nd_crosswalk.csv','audit/c4_identity_and_eligibility.csv','audit/input_manifest.json','audit/current_problem_text.txt','docs/F_Q4_Data_Audit.md','pilot/compute_population_final.csv','pilot/approved_evolution_training.csv']]
        need += [q1/'models/q2_named_interface.json',q1/'tables/quality_domains.csv',q2/'models/q3_named_interface.json',q2/'models/bootstrap_parameters.npz',q2/'tables/bootstrap_replicates.csv',q3/'q3_optima_interface.json',q3/'models/q3_optima_interface.json']
        need += [q3/'tables'/n for n in ['optimal_allocations.csv','optimal_recipes_long.csv','bounded_support_control.csv','parameter_bootstrap_optima.csv','reference_resample_optima.csv','structural_scenario_envelopes.csv','structural_events.csv']]
        need += [raw/n for n in ['leaderboard_cleaned.csv','leaderboard_enhanced.csv','leaderboard_extended_timeseries.csv','epoch_all_ai_models.csv','loss_benchmark_bridge.csv','loss_benchmark_bridge_expanded.csv','model_architecture_metadata.csv']]
        for path in need: checks.append(dict(kind='raw_input',name=path.name,ok=path.is_file(),detail=str(path)))
        jsons=list((raw/'detailed_results').rglob('*.json'))
        readmes=list(raw.glob('pythia*_eval_details/README*'))
        checks += [dict(kind='raw_inventory',name='C8 JSON count',ok=len(jsons)==1958,detail=f'{len(jsons)} / expected 1958'),
                   dict(kind='raw_inventory',name='C10 README count',ok=len(readmes)==7,detail=f'{len(readmes)} / expected 7'),
                   dict(kind='external_program',name='pdftotext',ok=bool(shutil.which('pdftotext')),detail=shutil.which('pdftotext') or 'not on PATH')]
    for row in checks: print(('OK ' if row['ok'] else 'MISSING ')+row['name']+': '+row['detail'],flush=True)
    out=Path(paths['output_dir'])/'audit';out.mkdir(parents=True,exist_ok=True)
    report=dict(mode=mode,passed=all(x['ok'] for x in checks),paths=paths,checks=checks)
    (out/f'input_check_{mode}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('检查通过。' if report['passed'] else '检查未通过：请补齐文件/依赖；没有执行模型计算。',flush=True)
    return report

def prepare_cache(paths):
    from .filesystem import sha256, save_json
    out,cache=Path(paths['output_dir']),Path(paths['cache_dir'])
    if (out/'audit/refactor_stage_status.json').exists():
        raise RuntimeError('输出目录已有阶段记录；请继续后续阶段，或换一个新的 --output-dir。')
    if any((out/name).exists() for name in ['tables','models','intermediate']):
        raise RuntimeError('输出目录已有数值结果；为避免混用，请换一个空输出目录。')
    copied=[]
    for folder in ['tables','models','intermediate','figures']:
        for source in sorted((cache/folder).rglob('*')):
            if source.is_file():
                relative=source.relative_to(cache)
                if source.name=='q4_named_interface.json': continue
                dest=out/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
                digest=sha256(dest)
                if digest!=sha256(source): raise IOError(f'复制校验失败：{relative}')
                copied.append(dict(path=relative.as_posix(),sha256=digest,bytes=dest.stat().st_size))
    keep_json={'audit_summary.json','C8_summary.json','validation_provenance.json'}
    for source in sorted((cache/'audit').glob('*')):
        if source.is_file() and (source.suffix=='.csv' or source.name in keep_json):
            relative=source.relative_to(cache);dest=out/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
            copied.append(dict(path=relative.as_posix(),sha256=sha256(dest),bytes=dest.stat().st_size))
    save_json(out/'audit/cache_import_manifest.json',dict(source=str(cache),kind='historical_results_copied_not_raw_recomputed',files=copied))
    return dict(copied_files=len(copied),raw_data_recomputed=False,source=str(cache))

def run_stage(stage,paths):
    from .filesystem import ensure_dirs,save_json,environment,output_manifest,input_manifest
    out=Path(paths['output_dir']); state_path=out/'audit/refactor_stage_status.json'
    state=json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {'mode':'cache' if stage=='prepare-cache' else 'raw','paths':paths,'stages':{}}
    if state['paths'] != paths:
        raise RuntimeError('该输出目录已有不同的输入路径/种子配置；请使用同一配置或新的输出目录。')
    cache_mode=state['mode']=='cache'
    if cache_mode and stage not in ['prepare-cache','figures','report','verify']:
        raise RuntimeError('缓存输出不能接着冒充原始数据重跑。请用新的输出目录从 01 开始。')
    if stage!='prepare-cache':
        prerequisites=['prepare-cache'] if cache_mode else DEPS[stage]
        for parent in prerequisites:
            if state['stages'].get(parent,{}).get('status')!='complete':
                raise RuntimeError(f'前置阶段尚未完成或已失效：{parent}；请按复现顺序清单运行。')
    if stage in ORDER:
        # Conservatively invalidate all later stages; leftover files are not new successes.
        for later in ORDER[ORDER.index(stage)+1:]:
            if later in state['stages']: state['stages'][later]['status']='stale'
    started=time.time()
    state['stages'][stage]={'status':'running','started_unix':started}
    # Cache import checks for an existing stage file, so defer the first state write.
    if stage!='prepare-cache':
        ensure_dirs();save_json(state_path,state)
    print(f'开始阶段 {stage}；输出目录 {out}',flush=True)
    try:
        if stage=='prepare-cache':
            result=prepare_cache(paths);ensure_dirs();environment()
        elif stage=='figures':
            from .figures_base import figures
            from .figures_repairs import _figures
            figures();_figures();result={'figures_regenerated_from_current_tables':True}
        elif stage=='verify':
            from .validation import verify_results
            result=verify_results(out,refit=True)
            save_json(out/'audit/current_validation.json',result)
            if not result['passed']: raise RuntimeError('结果检查失败，详见 audit/current_validation.json。')
            from .reporting import run as refresh_reports
            refresh_reports(verification=result)
            if not cache_mode:
                entries=input_manifest('after')
                save_json(out/'audit/current_input_postcheck.json',dict(inputs=len(entries),changed=0,scope='this_run_inputs_only_not_old_v1_archive'))
        else:
            module=importlib.import_module('q4.'+MODULES[stage])
            result=module.run()
            if stage=='audit':
                from .result_metadata import _variable_dictionary,_processing_inventory
                _variable_dictionary();_processing_inventory()
            if isinstance(result,dict):
                failkeys=['failures','n_failed','failed','replay_coefficient_mismatches']
                if any(isinstance(result.get(k),int) and result[k]>0 for k in failkeys):
                    raise RuntimeError(f'该阶段有失败分支，不能记为完成：{result}')
                if isinstance(result.get('monthly'),dict) and result['monthly'].get('failures',0):
                    raise RuntimeError('月网格抽样存在失败。')
        for relative in PRIMARY.get(stage,[]):
            path=out/relative
            if not path.is_file() or path.stat().st_size==0: raise RuntimeError(f'缺少阶段关键输出：{relative}')
        row=dict(status='complete',started_unix=started,finished_unix=time.time(),result=result,
                 result_origin='cached_historical_tables' if cache_mode else 'current_raw_pipeline')
        print(f'阶段完成 {stage}',flush=True)
    except Exception as exc:
        row=dict(status='failed',started_unix=started,finished_unix=time.time(),error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc())
        raise
    finally:
        state['stages'][stage]=row
        save_json(state_path,state)
        log=out/'logs/current_stage_runs.jsonl';log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('a',encoding='utf-8') as handle:
            handle.write(json.dumps(dict(stage=stage,**row),ensure_ascii=False,default=str)+'\n')
    if stage=='verify': output_manifest()
    return result

def main(stage,argv=None):
    try:
        args=parse(stage,argv);paths=configure(args)
        if stage=='check':
            return 0 if check_inputs(args.mode,paths)['passed'] else 2
        if stage=='all':
            if not check_inputs(args.mode,paths)['passed']: return 2
            sequence=ORDER if args.mode=='raw' else ['prepare-cache','figures','report','verify']
            for part in sequence:run_stage(part,paths)
        else:run_stage(stage,paths)
        return 0
    except Exception as exc:
        print(f'ERROR {type(exc).__name__}: {exc}',file=sys.stderr,flush=True)
        if os.environ.get('Q4_DEBUG')=='1':traceback.print_exc()
        return 1
