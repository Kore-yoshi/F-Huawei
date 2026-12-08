"""按阶段检查真正要读的文件；缺失输入不补造、不用摘要冒充完整模型。"""
from __future__ import annotations
import importlib.util
import json
from . import common as c

BRIDGE_Q1=['models/q2_named_interface.json','tables/quality_domains.csv','tables/mapping_assumptions.csv','intermediate/paired_train_1m.parquet']
OPTIONAL_Q1_IMPORTS={'final_report.md','audit/q2_interface_inventory.md'}

def _optional_q1_import(path):
    return path in {(c.Q1/name).resolve() for name in OPTIONAL_Q1_IMPORTS}

def external_for(stage):
    if stage=='audit':
        paths=c.core_inputs()
        p=c.Q2/'audit/q1_import_manifest.json'
        if p.is_file():
            for item in json.loads(p.read_text(encoding='utf8')):
                imported=c.resolve_historical_path(item['path'])
                if imported.is_file() or not _optional_q1_import(imported):
                    paths.append(imported)
        paths += [c.DOCUMENT_DIR/x for x in c.DOC_FILES if c.REQUIRE_DOCUMENTS or (c.DOCUMENT_DIR/x).is_file()]
        return list(dict.fromkeys(paths))
    if stage in ['bridge','optimize','repair','controls','regimes','sensitivity','uncertainty','handoff']:
        paths=[c.Q1/x for x in BRIDGE_Q1]+[c.Q2/'models/q3_named_interface.json']
        if stage=='uncertainty':paths += [c.Q1/'models/fixed_hyperparameter_model_bootstrap300.npz',c.Q1/'tables/quality_reference_refit_resample20.csv',c.Q2/'models/bootstrap_parameters.npz',c.Q2/'tables/bootstrap_replicates.csv']
        return paths
    return []

def check_dependencies(stage):
    libs=['numpy','pandas']
    if stage in ['audit','bridge','optimize','repair','controls','regimes','sensitivity','uncertainty','handoff']:libs+=['scipy','pyarrow']
    if stage=='figures':libs+=['matplotlib']
    return [dict(kind='dependency',name=x,exists=importlib.util.find_spec(x) is not None,required=True) for x in libs]

def inspect(stage,internal=()):
    records=check_dependencies(stage)
    hist=json.loads((c.HERE/'configs/historical_input_manifest.json').read_text(encoding='utf8'))
    expected={c.resolve_historical_path(x['path']):x['sha256'] for x in hist}
    for p in external_for(stage):
        optional_import=_optional_q1_import(p)
        r=dict(kind='external_input',path=str(p),exists=p.is_file(),required=not optional_import)
        if p.is_file():
            r['sha256']=c.sha256(p)
            if p in expected:
                r['matches_historical_hash']=r['sha256']==expected[p]
                # Optional explanatory documents are recorded but do not change the mathematical inputs.
                optional_doc=p.parent==c.DOCUMENT_DIR and not c.REQUIRE_DOCUMENTS
                versioned_q1_interface=c.ALLOW_INPUT_VERSION_CHANGE and p==(c.Q1/'models/q2_named_interface.json').resolve()
                r['hash_required']=not (versioned_q1_interface or optional_doc or optional_import)
        records.append(r)
    if stage=='audit':
        manifest=c.Q2/'audit/q1_import_manifest.json'
        if manifest.is_file():
            for item in json.loads(manifest.read_text(encoding='utf8')):
                imported=c.resolve_historical_path(item['path'])
                if _optional_q1_import(imported) and not imported.is_file():
                    records.append(dict(kind='external_input',path=str(imported),exists=False,required=False,
                                        note='Q2 source document; not used in Q3 calculations'))
    for rel in internal:
        p=c.OUT/rel;records.append(dict(kind='stage_output_input',path=str(p),exists=p.is_file(),required=True))
    return records

def failures(records):
    return [r for r in records if (r.get('required',False) and not r['exists']) or (r.get('hash_required') and not r.get('matches_historical_hash',False))]

def require(stage,internal=()):
    rows=inspect(stage,internal);bad=failures(rows)
    if bad:
        c.save_json(c.OUT/f'audit/preflight_{stage}_failure.json',rows)
        details='\n'.join('  - '+str(x.get('path',x.get('name')))+('：历史哈希不符' if x.get('exists') else '：缺失') for x in bad)
        raise RuntimeError(f'{stage} 前置检查未通过：\n{details}\n见 docs/复现顺序清单.md；没有完整输入时使用缓存阅读路径。')
    return rows

def run(mode='raw'):
    from .stages import STAGES
    key={'raw':'audit','report':'report','figures':'figures','check':'check'}[mode]
    rows=inspect(key,STAGES[key]['inputs'])
    for r in rows:
        ok=not failures([r]);print(('OK ' if ok else 'MISSING/MISMATCH ')+str(r.get('path',r.get('name'))),flush=True)
    c.save_json(c.OUT/f'audit/preflight_{mode}.json',dict(mode=mode,checks=rows,passed=not failures(rows)))
    if failures(rows):raise RuntimeError('前置检查未通过；未启动求解。')
    return dict(mode=mode,passed=True)
