"""报告读取和格式化工具；不回写数值输入。"""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from . import common as c

def read_table(name,base=None):
    p=Path(base or c.OUT)/'tables'/name
    return pd.read_csv(p) if p.is_file() else None

def read_json(name,base=None):return json.loads((Path(base or c.OUT)/name).read_text(encoding='utf8'))

def fmt(x,d=6):
    if x is None:return '未提供'
    if isinstance(x,(bool,np.bool_)):return '是' if x else '否'
    if isinstance(x,(float,np.floating,int,np.integer)):
        return f'{float(x):.{d}g}' if np.isfinite(x) else 'NA'
    return str(x)

def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(fmt(x).replace('|',' / ').replace('\n',' ') for x in row)+' |' for row in rows])

def link(label,path,base,dest):
    rel=Path(os.path.relpath(Path(base)/path,Path(dest))).as_posix()
    return f'[{label}]({rel})'
