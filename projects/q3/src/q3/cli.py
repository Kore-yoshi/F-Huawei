"""逐阶段执行。数学模块懒加载，所有相对路径从项目根目录解释。"""
from __future__ import annotations
import argparse
import json
import sys
import traceback
from . import common as c
from . import runtime
from .stages import STAGES,ORDER,DEPENDENCIES
from .preflight import require,external_for

def parser(default):
    p=argparse.ArgumentParser(description='Q3 条件资源配置复现入口')
    p.add_argument('--stage',choices=['all','preflight']+ORDER,default=default or 'all')
    p.add_argument('--output-dir',default=None,help='新输出目录；默认 runs/reproduction，禁止覆盖历史结果')
    p.add_argument('--data-dir',default=None,help='C_efficiency_evolution 目录，不是其父目录')
    p.add_argument('--q1-dir',default=None,help='完整 Q1-v2.1 冻结结果目录')
    p.add_argument('--q2-dir',default=None,help='完整 Q2-v1.0 冻结结果目录')
    p.add_argument('--document-dir',default=None,help='可选题面/数据说明/原Q3规范目录')
    p.add_argument('--mode',choices=['raw','report','figures','check'],default='raw')
    p.add_argument('--seed',type=int,default=c.SEED,help='本版固定 20260923')
    p.add_argument('--allow-input-version-change',action='store_true',help='明确接受不同历史哈希作为新实验；不绕过内容一致性检查')
    p.add_argument('--require-documents',action='store_true',help='额外要求三份历史来源文档齐全且身份匹配')
    p.add_argument('--restart-checkpoints',action='store_true',help='归档当前阶段旧检查点并重新计算，不删除历史发布结果')
    p.add_argument('--strict',action='store_true',help='结果检查时有任何跳过也返回非零状态')
    return p

def execute(stage,args):
    if stage=='audit':
        from .audit import run
        return run()
    if stage=='bridge':
        from .bridge import Bridge,MAIN
        from .scenario_definitions import write_definitions
        b=Bridge();write_definitions(b)
        r=dict(F_ref=b.fref,p_ref=b.pref.tolist(),input_domains=b.names,target_domains=b.targets,Q0_ref_neutral=b.q0(b.pref,'neutral'),parameters=vars(b.params),scenario=vars(MAIN))
        c.save_json(c.OUT/'models/frozen_bridge_summary.json',r);return r
    if stage=='optimize':
        from .budget_scan import optimize_scan
        return dict(rows=len(optimize_scan()))
    if stage=='repair':
        from .repair import run
        return run()
    if stage=='controls':
        from .bridge import Bridge
        from .baselines import fixed_pref_and_no_quality
        from .controls import finite_recipe_library,bounded_support_control,fixed_pref_direct_2d_crosscheck,full_512_weight_crosscheck
        from .support_annotations import annotate_support
        b=Bridge();fixed_pref_and_no_quality(b);finite_recipe_library(b);bounded_support_control(b);fixed_pref_direct_2d_crosscheck(b);full_512_weight_crosscheck(b);annotate_support(["bounded_support_control.csv","fixed_pref_baseline.csv","no_quality_baseline.csv","finite_recipe_library_control.csv","finite_recipe_library_all.csv"])
        return dict(status='controls_computed')
    if stage=='regimes':
        from .regimes import refine_events
        return dict(events=len(refine_events()))
    if stage=='sensitivity':
        from .sensitivity import run
        from .support_annotations import annotate_support
        n=len(run());annotate_support(["sensitivity_allocations.csv"]);return dict(rows=n)
    if stage=='uncertainty':
        from .uncertainty import run
        from .support_annotations import annotate_support
        n=len(run());annotate_support(["parameter_bootstrap_optima.csv","reference_resample_optima.csv"]);return dict(summary_rows=n,parameter_draws=300,reference_draws=20)
    if stage=='figures':
        from .figures import run
        return dict(figures=len(run()))
    if stage=='handoff':
        from .handoff import run
        return dict(version=run()['version'])
    if stage=='report':
        from .reports import run
        return run()
    if stage=='check':
        from .checks import run
        r=run()
        if r['failed'] or (args.strict and r['skipped']):
            raise RuntimeError(f"验算：通过 {r['passed']}，失败 {r['failed']}，跳过 {r['skipped']}。见 audit/refactor_result_checks.md")
        return r
    raise ValueError(stage)

def main(default_stage=None,argv=None):
    args=parser(default_stage).parse_args(argv)
    try:
        runtime.configure(args)
        if args.stage=='preflight':
            from .preflight import run
            run(args.mode);return 0
        seq=ORDER if args.stage=='all' else [args.stage]
        for stage in seq:
            spec=STAGES[stage];require(stage,spec['inputs'])
            s=runtime.state()
            stale=[d for d in spec['parents'] if d in s.get('stale',{})]
            if stale:raise RuntimeError(f'{stage} 的前置阶段失效：{stale}；必须重算，不可读取残留旧表。')
            paths=list(dict.fromkeys(external_for(stage)+[c.OUT/x for x in spec['inputs']]))
            before=c.manifest(paths)
            runtime.checkpoint_guard(stage,before,args.restart_checkpoints)
            runtime.invalidate(stage,DEPENDENCIES)
            c.environment();start=runtime.utc_now()
            print(f'开始 {stage}：{spec["title"]}；输出 {c.OUT}',flush=True)
            try:
                result=execute(stage,args)
                # Repair explicitly changes some of its input tables; other numerical stages are read-only.
                after=c.manifest(paths)
                if stage!='repair' and before!=after:raise RuntimeError(f'{stage} 运行期间输入被修改。')
                missing=[x for x in spec['outputs'] if not (c.OUT/x).is_file()]
                if missing:raise RuntimeError(f'{stage} 输出不完整：{missing}')
                runtime.complete(stage,after if stage=='repair' else before)
                record=dict(stage=stage,status='complete',started_at=start,finished_at=runtime.utc_now(),result=result)
                print(f'完成 {stage}',flush=True)
            except Exception as e:
                record=dict(stage=stage,status='failed',started_at=start,finished_at=runtime.utc_now(),error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
                s=runtime.state();s['last_failure']=record;s.pop('running',None);s.setdefault('stale',{})[stage]={'reason':'阶段失败，已有输出不可视为完整结果'};runtime.write_state(s)
                raise
            finally:
                with (c.OUT/'logs/q3_refactor_run.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(record,ensure_ascii=False,default=str)+'\n')
        return 0
    except Exception as e:
        print(f'ERROR {type(e).__name__}: {e}',file=sys.stderr)
        return 1
