"""Paths are resolved before numerical modules are imported; no caller-CWD paths."""
from pathlib import Path
import os
import pandas as pd

HERE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get('Q4_WORKSPACE_ROOT', str(HERE / 'inputs'))).resolve()
OUT = Path(os.environ.get('Q4_OUTPUT_DIR', str(HERE / 'runs/reproduction'))).resolve()
RAW = Path(os.environ.get('Q4_DATA_DIR', str(ROOT / 'real_attachments/C_efficiency_evolution'))).resolve()
REF = Path(os.environ.get('Q4_REFERENCE_DIR', str(ROOT / 'Q4-reference'))).resolve()
Q1 = Path(os.environ.get('Q4_Q1_DIR', str(ROOT / 'Q1-answer/outputs_q1_v2_1'))).resolve()
Q2 = Path(os.environ.get('Q4_Q2_DIR', str(ROOT / 'Q2-answer/outputs_q2_v1'))).resolve()
Q3 = Path(os.environ.get('Q4_Q3_DIR', str(ROOT / 'Q3-answer/outputs_q3_v1'))).resolve()
SEED = 20260923
T0 = pd.Timestamp('2025-03-13')
SIX = ['IFEval','BBH','MATH Lvl 5','GPQA','MUSR','MMLU-PRO']
HIGH_TASKS = ['LB_Average','LB_IFEval','LB_BBH','LB_MATH','LB_GPQA','LB_MUSR','LB_MMLU_PRO']
# These are the archived study's group definitions, NOT current legal advice.
OPEN_LICENSES = set('apache-2.0 mit llama3.1 llama3.2 llama3 llama2 llama3.3 gemma cc-by-nc-4.0 gpl-3.0 cc-by-nc-sa-4.0 bigscience-bloom-rail-1.0 bigcode-openrail-m cc-by-sa-4.0 cc-by-4.0 wtfpl cc-by-nc-nd-4.0 openrail apple-ascl afl-3.0 bsd-3-clause-clear osl-3.0 bigscience-openrail-m creativeml-openrail-m'.split())
STRICT_LICENSES = {'apache-2.0','mit','bsd-3-clause-clear','afl-3.0'}

def resolve_input_reference(relative: str) -> Path:
    """Resolve archived workspace-relative input paths after a path override."""
    mappings = {
        'real_attachments/C_efficiency_evolution/': RAW,
        'Q4-reference/': REF,
        'Q1-answer/outputs_q1_v2_1/': Q1,
        'Q2-answer/outputs_q2_v1/': Q2,
        'Q3-answer/outputs_q3_v1/': Q3,
    }
    relative = relative.replace('\\', '/')
    for prefix, root in mappings.items():
        if relative.startswith(prefix):
            result = (root / relative[len(prefix):]).resolve()
            if not result.is_relative_to(root):
                raise ValueError('Input reference escapes its root')
            return result
    result = (ROOT / relative).resolve()
    if not result.is_relative_to(ROOT):
        raise ValueError('Input reference escapes workspace')
    return result
