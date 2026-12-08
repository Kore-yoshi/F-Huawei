"""运行前检查：原始数据完整复现与已有 CSV/JSON 阅读是不同的检查范围。"""
from __future__ import annotations
import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
from . import runtime as rt

BASICS = {'numpy':'numpy', 'pandas':'pandas', 'scipy':'scipy', 'sklearn':'scikit-learn',
          'matplotlib':'matplotlib', 'pyarrow':'pyarrow', 'tabulate':'tabulate'}
RAW_PATHS = {
'A1': 'slimpajama_quality_signal_sample.jsonl.xz',
'A2': 'slimpajama_quality_extended/arxiv_*.jsonl.xz',
'A3': 'slimpajama_quality_extended/github_*.jsonl.xz',
'A4': 'regmix_tables/train_mixture_1m.csv', 'A5': 'regmix_tables/train_pile_loss_1m.csv',
'A6': 'regmix_tables/test_mixture_1m.csv', 'A7': 'regmix_tables/test_pile_loss_1m.csv',
'A8': 'regmix_tables/test_mixture_60m.csv', 'A9': 'regmix_tables/test_pile_loss_60m.csv',
'A10':'regmix_tables/test_mixture_1B.csv', 'A11':'regmix_tables/test_pile_loss_1B.csv',
'A12':'regmix_tables/est_mixture_10b.csv', 'A13':'regmix_tables/est_pile_loss_10b.csv',
'A14':'regmix_tables/est_mixture_70b.csv', 'A15':'regmix_tables/est_pile_loss_70b.csv',
'A16':'domain_mapping_guide.csv', 'A17':'regmix_domain_summary.csv', 'A18':'regmix_domain_sample.jsonl.xz'}
SNAPSHOT_PATHS = ('audit/identity_report.json', 'models/selected_hyperparameters.json',
                  'models/frozen_main_model.json', 'tables/quality_domains.csv',
                  'tables/frozen_model_metrics.csv', 'tables/extension_stability_old_new.csv',
                  'tables/quality_sensitivity.csv', 'tables/mapping_assumptions.csv',
                  'tables/fixed_control_metrics.csv', 'tables/rank_regret_test_1m.csv',
                  'tables/rounding_sensitivity_summary.csv', 'tables/mixture_model_bootstrap300_summary.csv')


def check(mode: str) -> dict:
    dependencies = []
    for module, dist in BASICS.items():
        installed = importlib.util.find_spec(module) is not None
        try:
            version = importlib.metadata.version(dist) if installed else None
        except importlib.metadata.PackageNotFoundError:
            version = 'unknown'
        # The snapshot check only promises CSV/JSON/report reading, not Parquet training.
        required = mode == 'raw' or module in ('numpy', 'pandas', 'tabulate')
        dependencies.append({'package':dist, 'installed':installed, 'version':version, 'required':required})
    items=[]
    if mode == 'raw':
        for tag, rel in RAW_PATHS.items():
            paths = sorted(rt.DATA_DIR.glob(rel)) if '*' in rel else [rt.DATA_DIR / rel]
            good = [p for p in paths if p.is_file() and p.stat().st_size > 0]
            items.append({'id':tag, 'expected':str(rt.DATA_DIR/rel), 'matches':[str(p) for p in good], 'ok':len(good)==1})
    else:
        items=[{'id':rel, 'expected':str(rt.OUTPUT/rel), 'ok':(rt.OUTPUT/rel).is_file()} for rel in SNAPSHOT_PATHS]
    ok = all(i['ok'] for i in items) and all(d['installed'] for d in dependencies if d['required'])
    return {'mode':mode, 'ok':ok, 'data_dir':str(rt.DATA_DIR), 'output_dir':str(rt.OUTPUT),
            'dependencies':dependencies, 'files':items,
            'scope_note':'snapshot 仅检查现有报告输入；不等于原始数据完整复跑通过。'}


def main(argv=None) -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['raw','snapshot'],default='raw')
    p.add_argument('--data-dir',help='直接指向 A_data_value 文件夹')
    p.add_argument('--output-dir',help='snapshot 模式默认 outputs；raw 模式默认 runs/reproduction')
    args=p.parse_args(argv)
    rt.configure(data_dir=args.data_dir,output_dir=args.output_dir or ('outputs' if args.mode=='snapshot' else 'runs/reproduction'))
    result=check(args.mode)
    for dep in result['dependencies']:
        print(f"{'OK' if dep['installed'] else 'MISSING'} dependency {dep['package']}: {dep['version']}" + (' (本模式必需)' if dep['required'] else ' (本模式不要求)'))
    for item in result['files']:
        print(f"{'OK' if item['ok'] else 'MISSING/AMBIGUOUS'} {item['id']}: {item['expected']}")
    if args.mode=='raw':
        rt.prepare_output()
        (rt.OUTPUT/'audit/preflight.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('检查通过。' if result['ok'] else '检查未通过：请先补齐上述文件/依赖，不会开始训练或覆盖旧结果。')
    return 0 if result['ok'] else 2
