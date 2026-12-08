"""用冻结 Q1 配比模型预测 13 域 Loss；不训练大语言模型。"""
import _bootstrap
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from q1.constants import MIX_NAMES
from q1.io_utils import validate_compositions
from q1.mixture_core import equation_predict

ROOT = Path(__file__).resolve().parents[1]


def resolve(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_model(path):
    return json.loads(resolve(path).read_text(encoding='utf-8'))


def composition(frame):
    """按领域名排列并闭合归一化；拒绝非法值，不按输入列位置猜测。"""
    names = ['train_the_pile_' + name for name in MIX_NAMES]
    if not set(names).issubset(frame.columns):
        raise ValueError('输入必须含全部 17 个 train_the_pile_<domain> 列。')
    values = frame[names].to_numpy(float)
    validate_compositions(values, context='prediction input')
    return values / values.sum(axis=1, keepdims=True)


def predict(frame, model):
    return equation_predict(composition(frame), *[np.asarray(model[k]) for k in ('beta', 'a', 'gamma')], model['tau'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='real_attachments/A_data_value/regmix_tables/test_mixture_1m.csv')
    parser.add_argument('--model', default='reference_results/models/frozen_main_model.json')
    parser.add_argument('--output', default='runs/quickstart/predictions_test_1m.csv')
    args = parser.parse_args()
    frame = pd.read_csv(resolve(args.input))
    model = load_model(args.model)
    values = predict(frame, model)
    result = pd.DataFrame(values, columns=['pred_' + name for name in model['targets']])
    result.insert(0, 'index', frame['index'] if 'index' in frame else np.arange(len(frame)))
    result['pred_equal_weight_13_target_mean'] = values.mean(axis=1)
    target = resolve(args.output).resolve()
    for protected in [ROOT / 'reference_results', ROOT / 'real_attachments', ROOT / 'provenance', ROOT / 'src', ROOT / 'scripts']:
        if target == protected or protected in target.parents:
            parser.error('输出必须位于输入、源码、冻结结果与来源记录目录之外。')
    target.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(target, index=False, encoding='utf-8-sig')
    print(json.dumps({'rows': len(result), 'targets': len(model['targets']), 'output': str(target)}, ensure_ascii=False))
