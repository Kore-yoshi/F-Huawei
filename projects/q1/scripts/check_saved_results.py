"""用 PyArrow 正常读取已有中间文件，复算冻结预测和领域汇总；不重新训练模型。"""
import _bootstrap
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from q1 import runtime as rt
from q1.constants import MIX_NAMES
from q1.mixture_core import equation_predict
from q1.mixture_validation import regress_metrics

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',default='outputs')
    args=parser.parse_args();rt.configure(output_dir=args.output_dir)
    try:
        import pyarrow
    except ImportError:
        parser.error('请先安装 requirements.txt 中的 pyarrow；此检查不使用自制替代读取器。')
    m=json.loads((rt.OUTPUT/'models/frozen_main_model.json').read_text(encoding='utf-8'))
    be,a,g=[np.asarray(m[k]) for k in ('beta','a','gamma')]
    records=[]
    for key in ['test_1m','test_60m','test_1B','est_10b','est_70b']:
        d=pd.read_parquet(rt.OUTPUT/'intermediate'/f'paired_{key}.parquet')
        saved=pd.read_parquet(rt.OUTPUT/'intermediate'/f'predictions_{key}.parquet')
        pred=equation_predict(d[['p_'+x for x in MIX_NAMES]].to_numpy(),be,a,g,m['tau'])
        expected=saved[['pred_'+x for x in m['targets']]].to_numpy()
        diff=float(np.max(np.abs(pred-expected)))
        np.testing.assert_allclose(pred,expected,atol=1e-10)
        records.append({'dataset':key,'max_absolute_prediction_difference':diff})
    q=pd.read_parquet(rt.OUTPUT/'intermediate/quality_scored_unique.parquet',columns=['domain','Q'])
    summary=pd.read_csv(rt.OUTPUT/'tables/quality_domains.csv');summary=summary[summary.stratum.eq('joint_unique')].set_index('domain')
    actual=q.groupby('domain').Q.mean();np.testing.assert_allclose(actual.loc[summary.index],summary.Q_mean,atol=1e-10)
    print(json.dumps({'check':'saved-model and cached-data consistency, not raw-data reproduction','predictions':records,'quality_summary':'matched'},ensure_ascii=False,indent=2))
