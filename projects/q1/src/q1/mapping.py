"""按领域名称对齐七域质量信息与十七域配方；未知映射保留 NA，单独列出假设情景。

原数学计算从 archive/legacy/pipeline_original.py 拆出；明确修正项见 docs/代码审查与重构记录.md。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .runtime import outdir
from .constants import MIX_NAMES
from .io_utils import filespec, safe_csv

def align_mapping_rows(mapping: pd.DataFrame) -> pd.DataFrame:
    """明确按配比矩阵领域顺序对齐，拒绝重复或遗漏，防止位置错配。"""
    if 'mixture_domain' not in mapping:
        raise ValueError('映射表缺少 mixture_domain 列')
    if mapping['mixture_domain'].duplicated().any():
        raise ValueError('映射表存在重复领域')
    missing = set(MIX_NAMES) - set(mapping['mixture_domain'])
    extra = set(mapping['mixture_domain']) - set(MIX_NAMES)
    if missing or extra:
        raise ValueError(f'映射领域不一致：缺失 {sorted(missing)}；多余 {sorted(extra)}')
    return mapping.set_index('mixture_domain').loc[MIX_NAMES].reset_index()

def mapping_stage(pairdata):
    """先按 MIX_NAMES 对齐映射表，再计算已知份额与未知区间；不把 Q_mix 加入主回归。"""
    f = filespec()
    guide = pd.read_csv(f['A16'])
    qdom = pd.read_csv(outdir() / 'tables' / 'quality_domains.csv')
    qdom = qdom[qdom.stratum == 'joint_unique'].set_index('domain')
    qboot = pd.read_csv(outdir() / 'tables' / 'quality_document_bootstrap500.csv')
    qboot = qboot[qboot.stratum == 'joint_unique'].set_index('domain')
    amap = []
    for _, r in guide.iterrows():
        typ = r.mapping_type
        qname = r.quality_domain
        if qname in qdom.index and typ in ('direct', 'near_direct'):
            v = float(qdom.loc[qname, 'Q_mean'])
            lo = float(qboot.loc[qname, 'Q_mean_ci_low']) if qname in qboot.index else np.nan
            hi = float(qboot.loc[qname, 'Q_mean_ci_high']) if qname in qboot.index else np.nan
            status = 'mapping_assumed'
        else:
            v = lo = hi = np.nan
            status = 'unmapped_quality_NA'
        amap.append({
            'mixture_domain': r.mixture_domain,
            'quality_domain': qname,
            'mapping_type': typ,
            'Q_point_assumed': v,
            'Q_ci_low': lo,
            'Q_ci_high': hi,
            'status': status,
            'note': r.note,
        })
    maps = align_mapping_rows(pd.DataFrame(amap))
    safe_csv(maps, outdir() / 'tables' / 'mapping_assumptions.csv')
    qmean = float(qdom.Q_mean.mean())
    qmin = float(qdom.Q_mean.min())
    qmax = float(qdom.Q_mean.max())
    mixrows = []
    for key, (P, Y, ix, tg, sums) in pairdata.items():
        mapped = np.array([x for x in maps.Q_point_assumed])
        mapped_valid = np.isfinite(mapped)
        qlow = np.nansum(P[:, mapped_valid] * mapped[mapped_valid], axis=1)
        unknown = 1 - P[:, mapped_valid].sum(1)
        loq = np.array([x for x in maps.Q_ci_low])
        hiq = np.array([x for x in maps.Q_ci_high])
        low_known = np.sum(P[:, mapped_valid] * loq[mapped_valid], axis=1)
        high_known = np.sum(P[:, mapped_valid] * hiq[mapped_valid], axis=1)
        rec = pd.DataFrame({
            'index': ix,
            'split': key.split('_')[0],
            'scale': key.split('_')[-1],
            'known_mapping_mass': P[:, mapped_valid].sum(1),
            'unknown_mass': unknown,
            'Q_mix_lower_unknown_0': qlow,
            'Q_mix_upper_unknown_1': qlow + unknown,
            'Q_mix_neutral_scenario': qlow + unknown * qmean,
            'Q_mix_convex_envelope_lower': qlow + unknown * qmin,
            'Q_mix_convex_envelope_upper': qlow + unknown * qmax,
            'Q_mix_mapped_ci_lower': low_known,
            'Q_mix_mapped_ci_upper': high_known,
            'Q_mix_total_ci_lower_unknown_0': low_known,
            'Q_mix_total_ci_upper_unknown_1': high_known + unknown,
            'estimated': key.startswith('est'),
        })
        for j, name in enumerate(MIX_NAMES):
            rec['p_' + name] = P[:, j]
        for bias in [0.05, 0.1]:
            shifted = mapped.copy()
            for i, row in maps.iterrows():
                if row.mapping_type == 'direct':
                    shifted[i] = np.clip(shifted[i] + bias, 0.0, 1.0)
                elif row.mapping_type == 'near_direct':
                    shifted[i] = np.clip(shifted[i] + bias, 0.0, 1.0)
            rec[f'Q_mix_mapping_bias_plus_{bias:.2f}'] = np.sum(P[:, mapped_valid] * shifted[mapped_valid], axis=1) + unknown * qmean
            shifted = mapped.copy()
            for i, row in maps.iterrows():
                if row.mapping_type == 'direct':
                    shifted[i] = np.clip(shifted[i] - bias, 0.0, 1.0)
                elif row.mapping_type == 'near_direct':
                    shifted[i] = np.clip(shifted[i] - bias, 0.0, 1.0)
            rec[f'Q_mix_mapping_bias_minus_{bias:.2f}'] = np.sum(P[:, mapped_valid] * shifted[mapped_valid], axis=1) + unknown * qmean
        rec.to_parquet(outdir() / 'intermediate' / f'qmix_{key}.parquet', index=False)
        mixrows.append(rec)
    allq = pd.concat(mixrows, ignore_index=True)
    allq.to_parquet(outdir() / 'intermediate' / 'qmix_all_recipes.parquet', index=False)
    safe_csv(pd.DataFrame([{
        'domain': r.mixture_domain,
        'mapping_type': r.mapping_type,
        'quality_domain': r.quality_domain,
        'Q_assumed': r.Q_point_assumed,
        'known_mapping': r.status == 'mapping_assumed',
        'n_recipe_rows': len(allq),
        'mean_known_mass': allq.known_mapping_mass.mean(),
        'mean_unknown_mass': allq.unknown_mass.mean(),
    } for _, r in maps.iterrows()]), outdir() / 'tables' / 'mapping_coverage.csv')
