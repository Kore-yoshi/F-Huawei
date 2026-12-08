"""质量评分的基础计算：列表解码、加权分位数、相对位置转换和长度分组。

原数学计算从 archive/legacy/pipeline_original.py 拆出；明确修正项见 docs/代码审查与重构记录.md。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .constants import DOMAINS

def wquantile(x, w, qs):
    """按给定权重计算分位数，忽略非有限值和非正权重。"""
    x = np.asarray(x, float)
    w = np.asarray(w, float)
    qs = np.atleast_1d(qs)
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    x = x[ok]
    w = w[ok]
    if not len(x):
        return np.full(len(qs), np.nan)
    ix = np.argsort(x, kind='mergesort')
    x = x[ix]
    w = w[ix]
    c = np.cumsum(w) - 0.5 * w
    return np.interp(np.clip(qs, 0, 1) * w.sum(), c, x, left=x[0], right=x[-1])

def midcdf(x, ref, rw):
    """把数值转换为固定参考中的相对位置；相同数值使用中间秩。"""
    x = np.asarray(x, float)
    ref = np.asarray(ref, float)
    rw = np.asarray(rw, float)
    ok = np.isfinite(ref) & np.isfinite(rw) & (rw > 0)
    ref = ref[ok]
    rw = rw[ok]
    out = np.full(x.shape, np.nan)
    if not len(ref):
        return out
    uniq, inv = np.unique(ref, return_inverse=True)
    mass = np.bincount(inv, weights=rw)
    cum = np.cumsum(mass)
    denom = mass.sum()
    ix = np.searchsorted(uniq, x)
    valid = np.isfinite(x)
    clipped = np.minimum(ix, len(uniq) - 1)
    v = np.zeros_like(x, dtype=float)
    inside = valid & (ix < len(uniq)) & (uniq[clipped] == x)
    v[inside] = (cum[clipped[inside]] - 0.5 * mass[clipped[inside]]) / denom
    below = valid & (ix == 0) & ~inside
    above = valid & (ix == len(uniq))
    v[below] = 0.0
    v[above] = 1.0
    between = valid & ~inside & ~below & ~above
    v[between] = cum[ix[between] - 1] / denom
    out[valid] = v[valid]
    return out

def domain_weights(domains):
    """让 A1 的七个质量领域各占七分之一参考权重，而不是让大领域支配评分尺子。"""
    c = pd.Series(domains).value_counts().to_dict()
    return np.asarray([1 / (len(DOMAINS) * c[d]) for d in domains], float)

def quantity_utility(x, p5, p90):
    """清单规定的 A1 P5/P90 对数长度截断归一化。"""
    if not (np.isfinite(p5) and np.isfinite(p90) and 0 <= p5 < p90):
        raise ValueError(f'Invalid A1 length reference P5/P90: {p5}/{p90}')
    x = np.asarray(x, float)
    with np.errstate(invalid='ignore'):
        return np.clip((np.log1p(x) - np.log1p(p5)) /
                       (np.log1p(p90) - np.log1p(p5)), 0, 1)

def qurater_utility(parts, saturation=3.0, penalty=0.2):
    """按四维 A1 midcdf、专业度饱和和四维标准差冲突惩罚压缩。"""
    parts = np.asarray(parts, float)
    if parts.ndim != 2 or parts.shape[1] != 4:
        raise ValueError('qurater requires four A1 midcdf dimensions')
    if saturation <= 0 or penalty < 0:
        raise ValueError('Invalid qurater saturation or conflict penalty')
    z = parts.copy()
    z[:, 1] = -np.expm1(-saturation * z[:, 1]) / -np.expm1(-saturation)
    mu = np.mean(z, axis=1)
    conflict = np.sqrt(np.mean((z - mu[:, None]) ** 2, axis=1))
    return np.clip(mu - penalty * conflict, 0, 1)

def stable_softmax_score(arr, kind):
    """按原实现的固定字段顺序解码列表。ad_en 取第二类概率；类别含义仍需源定义支持。"""
    try:
        x = np.asarray(arr, dtype=float).reshape(-1)
    except Exception:
        return np.nan
    need = 1 if kind == 'fineweb_edu' else 2 if kind in ('fluency_en', 'ad_en') else 4 if kind == 'qurater' else 6
    if len(x) != need or not np.isfinite(x).all():
        return np.nan
    if kind == 'fineweb_edu':
        return x[0]
    if kind == 'qurater':
        return x.copy()
    z = x - x.max()
    p = np.exp(z)
    p = p / p.sum()
    if kind == 'fluency_en':
        return p[1]
    if kind == 'ad_en':
        return p[1]
    return float(np.dot(np.arange(6), p) / 5.0)

def length_bins(ref_length, ref_domain, all_length):
    """用 A1 七域等权的 log1p 字数十分位边界，为全部文档分配长度组。"""
    w = domain_weights(ref_domain)
    q = wquantile(np.log1p(ref_length), w, np.arange(0.1, 1, 0.1))
    q = np.unique(q[np.isfinite(q)])
    if len(q) < 2:
        raise ValueError('A1 length reference produced fewer than two effective bins')
    lab = np.searchsorted(q, np.log1p(all_length), side='right')
    return (q, lab)
