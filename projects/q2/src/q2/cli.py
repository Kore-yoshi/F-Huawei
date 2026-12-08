"""统一入口：逐阶段检查输入、只读哈希、异常日志、下游失效标记。"""
from __future__ import annotations
import argparse
import importlib.util
import json
import logging
import sys
from pathlib import Path
from . import runtime as rt
from .stages import SPECS, BY_KEY, ORDER, paths_for, downstream


def parser():
    p=argparse.ArgumentParser(description='Q2分阶段复现：默认写入 runs/reproduction，原结果只读保留。')
    p.add_argument('--stage',choices=['all','tests']+ORDER)
    p.add_argument('--mode',choices=['raw','core','cache','report'],default='raw',help='仅用于00检查；core 检查 01–04 所需四项 Q1 接口')
    p.add_argument('--data-dir',default='real_attachments/B_scaling_laws',help='直接指向B_scaling_laws')
    p.add_argument('--q1-dir',default='imports/Q1-v2.1',help='直接指向包含models/tables/intermediate的Q1-v2.1输出目录')
    p.add_argument('--output-dir',default='runs/reproduction')
    p.add_argument('--source-docs-dir',default='source_documents')
    p.add_argument('--spec-file',default=None,help='可选，原F_Q2_Model_Spec_and_Codex.md；不重建不存在的原规范')
    p.add_argument('--seed',type=int,default=20260923)
    p.add_argument('--bootstrap-reps',type=int,default=300,help='仅控制07重抽次数；小于300是调试新实验，不能冒充完整300次')
    p.add_argument('--allow-q1-version-change',action='store_true',help='明确允许非历史Q1输入；数值需作为新实验解释')
    p.add_argument('--strict',action='store_true',help='11检查时若有跳过项也返回非零')
    return p


def load_base():
    from .baseline_model import Baseline
    return Baseline(**json.loads((rt.OUT/'models/baseline_parameters.json').read_text(encoding='utf8'))['parameters'])


def load_model(with_bridge=True):
    from .joint_model import JointModel
    bridge=None
    if with_bridge:
        from .bridge_model import Q1Bridge
        bridge=Q1Bridge()
    k=json.loads((rt.OUT/'models/quality_parameters.json').read_text(encoding='utf8'))['quality_kappa']
    return JointModel(load_base(),k,bridge)


def check_inputs(key):
    s=BY_KEY[key]
    if key not in ['report','check'] and importlib.util.find_spec('pyarrow') is None:
        raise ImportError('该阶段需要 PyArrow 读取/写入真实 Parquet。安装 requirements.txt；不会用假扩展名替代格式。')
    absent=[p for p in paths_for(key) if not p.is_file()]
    if absent:raise FileNotFoundError('缺少前置文件：\n'+'\n'.join(map(str,absent)))
    if key=='audit' and len(list((rt.BROOT/'training_trajectories').glob('*.csv')))!=8:
        raise ValueError('B3需要8个轨迹CSV；未补齐前不执行审计。')
    status=rt.read_status()
    for dep in s.deps:
        if dep in status.get('stale',{}):raise RuntimeError(f'前置阶段 {dep} 需要重跑：{status["stale"][dep]}')
    if s.q1_inputs:
        from .preflight import check_q1_contract
        check_q1_contract(required=s.q1_inputs)


def execute(key,args):
    if key=='audit':
        from .audit import run
        from .common import snapshot_inputs
        run();snapshot_inputs('after')
    elif key=='baseline':
        from .baseline_fit import run_baseline
        run_baseline()
    elif key=='quality':
        from .quality_fit import run_quality
        run_quality(load_base())
    elif key=='bridge':
        from .bridge_scenarios import run_bridge
        run_bridge(load_model())
    elif key=='effects':
        from .effects import run_marginals_equivalence,run_substitution,run_complementarity
        model=load_model();run_marginals_equivalence(model);run_substitution(model);run_complementarity(model)
    elif key=='validate':
        from .validation import run
        run(load_model(with_bridge=False))
    elif key=='uncertainty':
        from .sensitivity import run_sensitivity
        from .bootstrap import run_bootstrap
        model=load_model();run_sensitivity(model);run_bootstrap(model,n_reps=rt.BOOTSTRAP_REPS)
    elif key=='figures':
        from .figures import figures
        figures()
    elif key=='handoff':
        from .handoff import interface
        from .reports import write_identifiability
        interface(load_model());write_identifiability(rt.OUT)
    elif key=='report':
        from .reports import write_reports
        write_reports(rt.OUT)
    elif key=='check':
        from .checks import check_saved_results
        result=check_saved_results(rt.OUT)
        if result['failed'] or (args.strict and result['skipped']):raise RuntimeError('已保存结果检查未完全通过；见 audit/refactor_result_checks.md。')
    else:raise ValueError(key)


def main(default_stage=None):
    args=parser().parse_args()
    try:rt.configure(args)
    except ValueError as e:print(f'路径/参数错误：{e}',file=sys.stderr);return 2
    stage=args.stage or default_stage or 'all'
    if stage=='preflight':
        from .preflight import run
        return run(args.mode)
    if stage=='tests':stage='check'
    from .common import ensure_dirs,manifest,sha256,write_json
    ensure_dirs()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(rt.OUT/'logs/q2_refactor_run.log',encoding='utf8')],force=True)
    for key in (ORDER if stage=='all' else [stage]):
        started=False
        try:
            check_inputs(key)
            inputs=paths_for(key);before=manifest(inputs)
            rt.begin(key,downstream(key));started=True;rt.environment_record(key)
            logging.info('开始 %s：%s；输出 %s',key,BY_KEY[key].title,rt.OUT)
            execute(key,args)
            after=manifest(inputs)
            if before!=after:raise RuntimeError('阶段运行中只读输入发生变化，请检查并停止使用结果。')
            missing=[name for name in BY_KEY[key].outputs if not (rt.OUT/name).is_file()]
            if missing:raise RuntimeError('阶段未生成全部约定输出：'+', '.join(missing))
            rt.finish(key,True,manifest=before)
            write_json(rt.OUT/'audit/refactor_output_manifest.json',manifest(sorted(p for p in rt.OUT.rglob('*') if p.is_file() and p.name not in ['refactor_output_manifest.json','q2_refactor_run.log'])))
            logging.info('阶段完成 %s',key)
        except Exception as e:
            logging.exception('阶段失败 %s',key)
            if started:rt.finish(key,False,error=str(e))
            return 1
    return 0
