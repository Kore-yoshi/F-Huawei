"""只读核验发布内容、五组保留数据指标及冻结模型两种参数表示。"""
import _bootstrap
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from predict import ROOT, composition, load_model, predict, resolve
from q1.constants import PAIR_FILES
from q1.mixture_core import build_features
from q1.mixture_validation import regress_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='reference_results/models/frozen_main_model.json')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'provenance/copied_files.json').read_text(encoding='utf-8'))
    for row in manifest['files']:
        path = ROOT / row['path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('发布文件哈希不同：' + row['path'])
    model = load_model(args.model)
    expected = pd.read_csv(ROOT / 'reference_results/tables/frozen_model_metrics.csv').set_index(['dataset', 'target'])
    metrics = ['MAE', 'RMSE', 'R2', 'Spearman', 'Kendall']
    reports = []
    for mf, lf, split, scale, real in PAIR_FILES:
        if split == 'train':
            continue
        directory = ROOT / 'real_attachments/A_data_value/regmix_tables'
        frame = pd.read_csv(directory / mf).set_index('index', verify_integrity=True)
        labels = pd.read_csv(directory / lf).set_index('index', verify_integrity=True)
        if set(frame.index) != set(labels.index):
            raise ValueError('配比与 Loss 的 index 不匹配')
        y = labels.loc[frame.index, ['metric/the_pile_' + name + '_val_loss' for name in model['targets']]].to_numpy(float)
        pred = predict(frame, model)
        p = composition(frame)
        # 与训练标准化后的 theta 表示独立核对，检查原单位参数变换。
        x = build_features(p, model['tau']) / np.asarray(model['feature_std'])
        x[:, 34:] /= np.sqrt(model['kappa'])
        theta_pred = np.asarray(model['target_mean']) + np.asarray(model['target_std']) * (x @ np.asarray(model['theta']))
        np.testing.assert_allclose(pred, theta_pred, rtol=0, atol=1e-10)
        np.testing.assert_allclose(pred, predict(frame[frame.columns[::-1]], model), rtol=0, atol=1e-12)
        rows = regress_metrics(y, pred, model['targets'])
        rows += regress_metrics(y.mean(axis=1), pred.mean(axis=1), ['equal_weight_13_target_mean'])
        dataset = f'{split}_{scale}'
        for row in rows:
            saved = expected.loc[(dataset, row['target'])]
            if int(saved['n']) != len(frame):
                raise AssertionError('样本数不同')
            np.testing.assert_allclose([row[k] for k in metrics], saved[metrics].to_numpy(float), rtol=1e-9, atol=1e-9)
        reports.append({'dataset': dataset, 'rows': len(frame), 'nature': 'observed' if real else 'estimated', 'RMSE': rows[-1]['RMSE'], 'R2': rows[-1]['R2']})
    # 三种无效配比应明确失败，不能静默填补或截断。
    for invalid in (np.nan, -1.0, 0.0):
        bad = frame.copy()
        bad.loc[:, :] = 0.0
        bad.iloc[0, 0] = invalid
        try:
            composition(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('非法配比未被拒绝')
    print(json.dumps({'status': 'passed', 'copied_file_hashes': len(manifest['files']), 'metrics_checked': 5 * 14 * 5, 'datasets': reports, 'scope': '冻结模型与原始小型配比表验证；不代表质量全量重算或人工效度验证'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
