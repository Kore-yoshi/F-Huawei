"""Read-only input manifests and output provenance; no original archive mutation."""
from pathlib import Path
import hashlib
import json
import platform
import sys
import importlib.metadata
from .settings import HERE, ROOT, OUT, RAW, REF, Q1, Q2, Q3, SEED

def ensure_dirs():
    for name in ('audit','tables','models','figures','logs','intermediate'):
        (OUT / name).mkdir(parents=True, exist_ok=True)

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()

def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding='utf-8')
    temporary.replace(path)

def used_inputs() -> list[Path]:
    paths = [ROOT / n for n in (
        '算力约束下提升大语言模型能力的资源配置建模.docx',
        '数据说明.pdf', 'F_Q4_Model_Spec_and_Codex.md', 'ARCHIVE_PROVENANCE.json')]
    paths += [REF / n for n in (
        'release_manifest.json','audit/approved_nd_crosswalk.csv',
        'audit/c4_identity_and_eligibility.csv','audit/input_manifest.json',
        'audit/current_problem_text.txt','docs/F_Q4_Data_Audit.md',
        'pilot/compute_population_final.csv','pilot/approved_evolution_training.csv')]
    paths += [Q1 / 'models/q2_named_interface.json', Q1 / 'tables/quality_domains.csv',
              Q2 / 'models/q3_named_interface.json', Q2 / 'models/bootstrap_parameters.npz',
              Q2 / 'tables/bootstrap_replicates.csv', Q3 / 'q3_optima_interface.json',
              Q3 / 'models/q3_optima_interface.json']
    paths += [Q3 / 'tables' / n for n in (
        'optimal_allocations.csv','optimal_recipes_long.csv','bounded_support_control.csv',
        'parameter_bootstrap_optima.csv','reference_resample_optima.csv',
        'structural_scenario_envelopes.csv','structural_events.csv')]
    paths += [RAW / n for n in (
        'leaderboard_cleaned.csv','leaderboard_enhanced.csv','leaderboard_extended_timeseries.csv',
        'epoch_all_ai_models.csv','loss_benchmark_bridge.csv',
        'loss_benchmark_bridge_expanded.csv','model_architecture_metadata.csv')]
    paths += sorted((RAW / 'detailed_results').rglob('*.json'))
    paths += sorted(RAW.glob('pythia*_eval_details/README*'))
    return sorted(set(paths), key=str)

def input_manifest(which: str):
    ensure_dirs()
    paths = used_inputs()
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError('缺少原始数据或冻结依赖：\n' + '\n'.join(missing))
    entries = [dict(path=str(p), bytes=p.stat().st_size, sha256=sha256(p)) for p in paths]
    if which == 'after':
        before = json.loads((OUT/'audit/input_manifest_before.json').read_text(encoding='utf-8'))
        if entries != before:
            raise RuntimeError('本次实际使用的输入文件已改变；停止验收，不能覆盖原清单。')
    save_json(OUT/f'audit/input_manifest_{which}.json', entries)
    return entries

def environment():
    data = dict(seed=SEED, executable=sys.executable, python=platform.python_version(),
                platform=platform.platform(), command=sys.argv, packages={})
    for name in ('numpy','pandas','scipy','scikit-learn','matplotlib','tabulate'):
        try: data['packages'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: data['packages'][name] = None
    save_json(OUT/'audit/current_environment.json', data)
    return data

def output_manifest():
    paths = sorted(p for p in OUT.rglob('*') if p.is_file() and p.name != 'output_manifest.json' and not p.name.endswith('.tmp'))
    records = [dict(path=p.relative_to(OUT).as_posix(), bytes=p.stat().st_size, sha256=sha256(p)) for p in paths]
    save_json(OUT/'audit/output_manifest.json', records)
    return records
