"""在拟合前报告真实缺项；不自动从不兼容的旧Q1目录拼装接口。"""
from __future__ import annotations
from pathlib import Path
from importlib.util import find_spec
import json
from . import runtime as rt
from .constants import B_FILES,Q1_FILES,Q1_CORE
from .common import sha256


def check_q1_contract(full=False, required=None):
    required=list(Q1_FILES if full else (required or Q1_CORE))
    missing=[n for n in required if not (rt.Q1/n).is_file()]
    if missing:raise FileNotFoundError('缺少 Q1 冻结产物（Q2并未包含完整系数）：\n'+'\n'.join(str(rt.Q1/n) for n in missing))
    hist=json.loads((rt.ROOT/'configs/historical_q1_manifest.json').read_text(encoding='utf8'))
    lookup={x['relative_path']:x['sha256'] for x in hist}
    changes=[n for n in required if n in lookup and sha256(rt.Q1/n)!=lookup[n]]
    if changes and not rt.ALLOW_Q1_VERSION_CHANGE:
        raise ValueError('Q1文件与原Q2记录的Q1-v2.1哈希不同：'+', '.join(changes)+'。不要静默混用版本；确认是新实验后显式传 --allow-q1-version-change，并重新跑全部受影响阶段。')
    if Q1_FILES[0] in required:
        interface=json.loads((rt.Q1/Q1_FILES[0]).read_text(encoding='utf8'))
        for name in ['version','input_domains','targets','pref','tau','lambda','kappa','beta','a','gamma']:
            if name not in interface:raise ValueError(f'Q1接口缺少字段 {name}')
        if len(interface['input_domains'])!=17 or len(set(interface['input_domains']))!=17 or len(interface['targets'])!=13:
            raise ValueError('Q1接口必须有17个不重复输入域和13个目标。')
    return {'required':required,'changed_from_historical':changes,'version_change_explicit':rt.ALLOW_Q1_VERSION_CHANGE}


def check_dependencies(mode):
    packages={'numpy':'numpy','pandas':'pandas','scipy':'scipy','scikit-learn':'sklearn'}
    if mode in ['raw','core','cache','figures','baseline','quality','bridge','effects','validate','uncertainty','handoff','audit']:
        packages['pyarrow']='pyarrow'
    if mode in ['raw','cache','figures']:packages['matplotlib']='matplotlib'
    missing=[]
    for label,module in packages.items():
        ok=find_spec(module) is not None
        print(f'{"OK" if ok else "MISSING"} dependency {label}')
        if not ok:missing.append(label)
    return missing


def run(mode='raw'):
    missing=check_dependencies(mode)
    if mode in ('raw','core'):
        for key,name in B_FILES.items():
            p=rt.BROOT/name;ok=p.is_file();print(f'{"OK" if ok else "MISSING"} {key}: {p}')
            if not ok:missing.append(str(p))
        b3=sorted((rt.BROOT/'training_trajectories').glob('*.csv'))
        print(f'{"OK" if len(b3)==8 else "MISMATCH"} B3: {len(b3)} / 8 trajectories')
        if len(b3)!=8:missing.append('B3: expected 8 trajectories')
        try:print('OK Q1 contract:',check_q1_contract(full=(mode=='raw')))
        except (FileNotFoundError,ValueError) as e:print(e);missing.append(str(e))
        for p in [rt.SPEC_FILE,rt.SOURCE_DOCS/'数据说明.pdf',rt.SOURCE_DOCS/'算力约束下提升大语言模型能力的资源配置建模.docx']:
            print(f'{"OK" if p.is_file() else "OPTIONAL MISSING"} source document: {p}')
    else:
        from .stages import BY_KEY
        keys=['report'] if mode=='report' else ['baseline','quality','figures','report','check']
        files=sorted(set(n for k in keys for n in BY_KEY[k].inputs))
        for name in files:
            p=rt.OUT/name;ok=p.is_file();print(f'{"OK" if ok else "MISSING"} cached result: {p}')
            if not ok:missing.append(str(p))
        print('缓存检查不证明原始B数据或Q1完整接口已恢复。')
    print('检查通过。' if not missing else f'检查未通过：{len(missing)} 项缺失或不一致。')
    return 0 if not missing else 1
