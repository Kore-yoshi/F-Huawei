"""读取并核查原始 A1–A18 数据。保留来源行、文档去重、配方与 Loss 配对及审计表。

原数学计算从 archive/legacy/pipeline_original.py 拆出；明确修正项见 docs/代码审查与重构记录.md。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import json
import logging
import hashlib
import lzma
from collections import Counter
from .runtime import outdir
from .constants import MIX_NAMES, PAIR_FILES, QUALITY
from .io_utils import display_path, dumpjson, filespec, safe_csv, validate_compositions

def audit_and_load():
    """读取质量来源，核查重叠文档，扫描 A18 并与 A17 核对；不重新抓取外部数据。"""
    f = filespec()
    log = logging.getLogger('q1')
    records = []
    dup_cmp = Counter()
    dup_conf = []
    nsrc = Counter()
    counts = Counter()
    fieldsets = {}
    rows_per = []
    paths = [('A1', f['A1'], 'sample'), ('A2', f['A2'], 'arxiv'), ('A3', f['A3'], 'github')]
    for tag, path, forced in paths:
        with lzma.open(path, 'rt', encoding='utf-8') as z:
            for line_no, line in enumerate(z, 1):
                obj = json.loads(line)
                nsrc[tag] += 1
                if tag == 'A1':
                    domain = obj.get('_source_domain')
                else:
                    domain = forced
                if not fieldsets.get(tag):
                    fieldsets[tag] = sorted(obj)
                ident = (domain, str(obj.get('id')))
                row = {k: v for k, v in obj.items() if k != 'content'}
                row.update({'_domain': domain, '_source_file': display_path(path), '_source_line': line_no, '_source_tag': tag})
                records.append(row)
                if tag == 'A1' and domain in ('arxiv', 'github'):
                    continue
        log.info('%s records read: %s', tag, nsrc[tag])
    source = pd.DataFrame(records)
    keys = ['_domain', 'id']
    a1 = source[source._source_tag.eq('A1')].set_index(keys, drop=False)
    ext = source[source._source_tag.isin(['A2', 'A3'])].set_index(keys, drop=False)
    overlap = a1.index.intersection(ext.index)
    for k in overlap:
        ar = a1.loc[k]
        er = ext.loc[k]
        if isinstance(ar, pd.DataFrame):
            ar = ar.iloc[0]
        if isinstance(er, pd.DataFrame):
            er = er.iloc[0]
        for c in QUALITY:
            av, ev = (ar.get(c), er.get(c))
            if isinstance(av, float) and np.isnan(av) and isinstance(ev, float) and np.isnan(ev):
                continue
            if av != ev:
                if json.dumps(av, sort_keys=True, allow_nan=True) == json.dumps(ev, sort_keys=True, allow_nan=True):
                    continue
                dup_conf.append({'domain': k[0], 'id': k[1], 'field': c, 'A1': av, 'extension': ev})
            else:
                dup_cmp[c] += 1
    source['_doc_key'] = source['_domain'].astype(str) + '\x1f' + source['id'].astype(str)
    first = source.drop_duplicates('_doc_key', keep='first').copy()
    bridge = source[['_doc_key', '_source_tag', '_source_file', '_source_line']].copy()
    prefix = {}
    for domain, tag, n in [('arxiv', 'A2', 1419), ('github', 'A3', 10000)]:
        s1 = source[(source._source_tag == 'A1') & (source._domain == domain)].sort_values('_source_line')
        se = source[source._source_tag == tag].sort_values('_source_line')
        prefix[domain] = {
            'A1_domain_rows': len(s1),
            'extension_rows': len(se),
            'prefix_n': n,
            'ids_equal': s1.id.astype(str).tolist() == se.id.astype(str).iloc[:n].tolist(),
        }
    domains = source[source._source_tag.eq('A1')]._domain.value_counts().to_dict()
    report = {
        'sources': dict(nsrc),
        'source_rows': len(source),
        'unique_documents': len(first),
        'unique_by_domain': first._domain.value_counts().to_dict(),
        'A1_by_domain': domains,
        'fields': {k: {'count': len(v), 'fields': v} for k, v in fieldsets.items()},
        'prefix_checks': prefix,
        'overlap_documents': len(overlap),
        'overlap_field_mismatches': len(dup_conf),
        'overlap_mismatch_examples': dup_conf[:50],
    }
    source.to_parquet(outdir() / 'intermediate' / 'quality_source_records.parquet', index=False)
    first.to_parquet(outdir() / 'intermediate' / 'quality_unique_documents_raw.parquet', index=False)
    bridge.to_parquet(outdir() / 'intermediate' / 'source_to_unique.parquet', index=False)
    dumpjson(report, outdir() / 'audit' / 'quality_identity_audit.json')
    a18 = Counter()
    a18fields = None
    domains18 = Counter()
    chars18 = Counter()
    ascii18 = Counter()
    cjk18 = Counter()
    code18 = Counter()
    with lzma.open(f['A18'], 'rt', encoding='utf-8') as z:
        for ln, line in enumerate(z, 1):
            o = json.loads(line)
            a18['rows'] += 1
            a18['missing_text'] += o.get('text') is None
            dom = o.get('_source_domain')
            domains18[dom] += 1
            txt = o.get('text') or ''
            chars18[dom] += len(txt)
            ascii18[dom] += sum((ch.isascii() and ch.isalpha() for ch in txt))
            cjk18[dom] += sum(('一' <= ch <= '鿿' for ch in txt))
            code18[dom] += int(any((tok in txt for tok in ('```', 'def ', 'function ', '<html', 'SELECT '))))
            if a18fields is None:
                a18fields = sorted(o)
    report['A18'] = {
        'rows': a18['rows'],
        'fields': a18fields,
        'domains': dict(domains18),
        'missing_text': a18['missing_text'],
        'avg_text_chars_by_domain': {d: chars18[d] / n for d, n in domains18.items()},
        'ascii_letter_fraction_by_domain': {d: ascii18[d] / max(chars18[d], 1) for d in domains18},
        'cjk_fraction_by_domain': {d: cjk18[d] / max(chars18[d], 1) for d in domains18},
        'code_marker_record_fraction_by_domain': {d: code18[d] / n for d, n in domains18.items()},
    }
    m = pd.read_csv(f['A16'])
    report['A16'] = {
        'rows': len(m),
        'columns': list(m.columns),
        'mapping_types': m.mapping_type.value_counts().to_dict(),
        'unmapped_literal_none': int(m.quality_domain.eq('(none)').sum()),
    }
    s17 = pd.read_csv(f['A17'])
    report['A17'] = {'rows': len(s17), 'columns': list(s17.columns)}
    a18_rows = []
    for _, r in s17.iterrows():
        d = r['domain']
        actual_n = int(domains18.get(d, 0))
        actual_mean = chars18[d] / actual_n if actual_n else np.nan
        a18_rows.append({
            'domain': d,
            'A17_sample_rows': int(r['sample_rows']),
            'A18_rows': actual_n,
            'row_count_match': int(r['sample_rows']) == actual_n,
            'A17_avg_chars': float(r['avg_text_chars']),
            'A18_avg_chars': actual_mean,
            'avg_chars_difference': actual_mean - float(r['avg_text_chars']),
            'A18_ascii_letter_fraction': ascii18[d] / max(chars18[d], 1),
            'A18_cjk_fraction': cjk18[d] / max(chars18[d], 1),
            'A18_code_marker_record_fraction': code18[d] / actual_n if actual_n else np.nan,
        })
    safe_csv(pd.DataFrame(a18_rows), outdir() / 'audit' / 'A17_vs_A18_full_scan.csv')
    missing_by_field = {}
    for fld in ['modernbert_cleanliness', 'modernbert_readability', 'modernbert_reasoning', 'modernbert_professionalism']:
        arr = np.stack([np.asarray(v, dtype=float) if isinstance(v, (np.ndarray, list)) else np.full(6, np.nan) for v in first[fld]])
        missing_by_field[fld] = {
            'all_six_nan': int(np.isnan(arr).all(axis=1).sum()),
            'any_nonfinite': int((~np.isfinite(arr)).any(axis=1).sum()),
        }
    mixture_sums = []
    for mf, lf, split, scale, is_real in PAIR_FILES:
        mi = pd.read_csv(f['mixdir'] / mf)
        cols = [c for c in mi.columns if c.startswith('train_the_pile_')]
        ps = mi[cols].to_numpy(float).sum(1)
        mixture_sums.append({
            'pair': split + '_' + scale,
            'n': len(ps),
            'raw_sum_min': float(ps.min()),
            'raw_sum_max': float(ps.max()),
            'rows_outside_0.996_1.003_tol': int(((ps < 0.996 - 1e-12) | (ps > 1.003 + 1e-12)).sum()),
        })
    report['all_six_nan_checks'] = missing_by_field
    report['mixture_raw_sum_checks'] = mixture_sums
    dumpjson(report, outdir() / 'audit' / 'identity_report.json')
    discrepancies = [{
        'item': 'Input archive',
        'expected': 'F题.zip',
        'actual': 'This run reads extracted A1–A18 files in the configured data directory; an original-data archive checksum has not been verified.',
        'impact': 'Can hash every actual input file but cannot assert an archive-level checksum or exercise zip path-traversal checks.',
        'recommendation': 'Keep the actual-file SHA256 manifest; supply the original zip only if archive identity is required.',
    }]
    bad = [x for x in mixture_sums if x['rows_outside_0.996_1.003_tol']]
    if bad:
        discrepancies.append({
            'item': '配方原始行和',
            'expected': '约0.996–1.003',
            'actual': bad,
            'impact': 'Values are kept as supplied; only closure normalization p=raw/sum(raw) is applied, preserving zeros.',
            'recommendation': 'Continue with the specified closure correction; inspect out-of-range rows using raw source files.',
        })
    pd.DataFrame(discrepancies).to_markdown(outdir() / 'audit' / 'discrepancy_report.md', index=False)
    dumpjson(report, outdir() / 'audit' / 'identity_report.json')
    return (source, first, bridge, report)

def audit_mixtures():
    """按 index 和领域名称配对六组配比/Loss 表，归一化行和但保留真实零值。"""
    f = filespec()
    d = f['mixdir']
    outputs = []
    pairdata = {}
    for mf, lf, split, scale, is_real in PAIR_FILES:
        m = pd.read_csv(d / mf)
        y = pd.read_csv(d / lf)
        ixm = m.set_index('index', drop=False)
        ixy = y.set_index('index', drop=False)
        if ixm.index.has_duplicates or ixy.index.has_duplicates:
            raise ValueError('Duplicate index ' + mf + '/' + lf)
        common = ixm.index.intersection(ixy.index)
        if len(common) != len(m) or len(common) != len(y):
            raise ValueError(f'index mismatch {mf}/{lf}')
        m = ixm.loc[common].copy()
        y = ixy.loc[common].copy()
        pc = {c.removeprefix('train_the_pile_'): c for c in m.columns if c.startswith('train_the_pile_')}
        yc = {c.removeprefix('metric/the_pile_').removesuffix('_val_loss'): c for c in y.columns if c.startswith('metric/the_pile_')}
        if len(pc) != 17 or len(yc) != 13:
            raise ValueError(f'Unexpected feature/target dims {mf}: {len(pc)}/{len(yc)}')
        p = m[[pc[k] for k in MIX_NAMES]].to_numpy(float)
        validate_compositions(p, context=mf)
        sums = p.sum(1)
        closed = p / sums[:, None]
        ycols = [yc[k] for k in MIX_NAMES if k in yc]
        Y = y[ycols].to_numpy(float)
        if not np.isfinite(Y).all():
            raise ValueError(f'Non-finite Loss in {lf}')
        row = pd.DataFrame({
            'index': m['index'].to_numpy(),
            'split': split,
            'scale': scale,
            'recipe_hash': [hashlib.sha256(np.round(r, 12).tobytes()).hexdigest() for r in closed],
            'raw_sum': sums,
            'closed_sum': closed.sum(1),
            'estimated': not is_real,
        })
        for i, n in enumerate(MIX_NAMES):
            row['p_' + n] = closed[:, i]
        outputs.append(row)
        full = pd.DataFrame({
            'index': m['index'].to_numpy(),
            'split': split,
            'scale': scale,
            'recipe_hash': row.recipe_hash,
            'raw_sum': sums,
            'estimated': not is_real,
        })
        for i, n in enumerate(MIX_NAMES):
            full['p_' + n] = closed[:, i]
        for j, name in enumerate([c.split('/')[-1].removesuffix('_val_loss') for c in ycols]):
            full['loss_' + name] = Y[:, j]
        full.to_parquet(outdir() / 'intermediate' / f'paired_{split}_{scale}.parquet', index=False)
        pairdata[split + '_' + scale] = (closed, Y, m['index'].to_numpy(), [c.split('/')[-1].removesuffix('_val_loss').removeprefix('the_pile_') for c in ycols], sums)
        report = {
            'mixture_file': mf,
            'loss_file': lf,
            'n_mixture': len(m),
            'n_loss': len(y),
            'n_joined': len(common),
            'n_input_domains': len(pc),
            'n_targets': len(yc),
            'target_columns': list(yc),
            'input_domains_without_same_name_loss': sorted(set(pc) - set(yc)),
            'sum_min': float(sums.min()),
            'sum_max': float(sums.max()),
            'n_sum_outside_0.996_1.003_with_1e-12_tolerance': int(((sums < 0.996 - 1e-12) | (sums > 1.003 + 1e-12)).sum()),
            'n_zero_cells': int((p == 0).sum()),
            'zero_fraction': float((p == 0).mean()),
            'all_positive_rows': int((p > 0).all(1).sum()),
            'minimum_positive': float(p[p > 0].min()),
            'index_unique': True,
            'column_name_alignment': True,
        }
        safe_csv(pd.DataFrame([report]), outdir() / 'audit' / f'mixture_audit_{split}_{scale}.csv')
    pd.concat(outputs, ignore_index=True).to_parquet(outdir() / 'intermediate' / 'mixture_recipe_index.parquet', index=False)

    def pdata(key):
        return pairdata[key][0]
    rel = {
        'A6_A8_same_composition': bool(np.allclose(pdata('test_1m'), pdata('test_60m'), atol=1e-12, rtol=0)),
        'A12_A14_same_composition': bool(np.allclose(pdata('est_10b'), pdata('est_70b'), atol=1e-12, rtol=0)),
        'A12_equals_first63_A4': bool(np.allclose(pdata('est_10b'), pdata('train_1m')[:63], atol=1e-12, rtol=0)),
    }
    dumpjson(rel, outdir() / 'audit' / 'recipe_identity_relations.json')
    return pairdata

def write_a_inventory(identity):
    """把实际 A1–A18 文件名、规模与用途写入审计清单。"""
    f = filespec()
    a = f['A1'].parent
    rows = []
    specs = [('A1', 'slimpajama_quality_signal_sample.jsonl.xz', '质量主样本 / A1参考拟合', '真实抽样', '22 quality signals; 27 fields'), ('A2', 'slimpajama_quality_extended/arxiv_part-6777d8857c6e-000486.jsonl.xz', 'arxiv完整扩展 / 前缀重叠核验', '真实扩展', '22 signals; 24 fields'), ('A3', 'slimpajama_quality_extended/github_part-6777d8857c6e-000275.jsonl.xz', 'github完整扩展 / 前缀重叠核验', '真实扩展', '22 signals; 24 fields')]
    for no, path, use, nature, fields in specs:
        p = f[no]
        key = no
        n = identity['sources'][no]
        rows.append({
            'id': no,
            'path': display_path(p),
            'rows': n,
            'columns': 27 if no == 'A1' else 24,
            'nature': nature,
            'role': use,
            'fields_or_schema': fields,
            'bytes': p.stat().st_size,
        })
    files = [
        ('A4', 'train_mixture_1m.csv', 'training mixtures', '512 × 17 inputs', 'train'),
        ('A5', 'train_pile_loss_1m.csv', 'training Loss', '512 × 13 targets', 'train'),
        ('A6', 'test_mixture_1m.csv', '1M holdout mixtures', '256 × 17 inputs', 'test'),
        ('A7', 'test_pile_loss_1m.csv', '1M holdout Loss', '256 × 13 targets', 'test'),
        ('A8', 'test_mixture_60m.csv', '60M holdout mixtures', '256 × 17 inputs', 'test'),
        ('A9', 'test_pile_loss_60m.csv', '60M holdout Loss', '256 × 13 targets', 'test'),
        ('A10', 'test_mixture_1B.csv', '1B holdout mixtures', '64 × 17 inputs', 'test'),
        ('A11', 'test_pile_loss_1B.csv', '1B holdout Loss', '64 × 13 targets', 'test'),
        ('A12', 'est_mixture_10b.csv', '10B estimated mixture subset', '63 × 17 inputs', 'estimated subset'),
        ('A13', 'est_pile_loss_10b.csv', '10B estimated Loss', '63 × 13 targets', 'estimated'),
        ('A14', 'est_mixture_70b.csv', '70B estimated mixture subset', '63 × 17 inputs', 'estimated subset'),
        ('A15', 'est_pile_loss_70b.csv', '70B estimated Loss', '63 × 13 targets', 'estimated'),
    ]
    for no, name, role, shape, nature in files:
        p = f['mixdir'] / name if no in ('A4', 'A6', 'A8', 'A10', 'A12', 'A14') else f['mixdir'] / name
        df = pd.read_csv(p)
        rows.append({
            'id': no,
            'path': display_path(p),
            'rows': len(df),
            'columns': len(df.columns) - 1,
            'nature': nature,
            'role': role,
            'fields_or_schema': shape + '; index-keyed',
            'bytes': p.stat().st_size,
        })
    for no, p, role, nature in [('A16', f['A16'], '17-to-7 mapping guide', 'reference'), ('A17', f['A17'], 'domain text summary checked against A18', 'observed summary'), ('A18', f['A18'], 'raw text auxiliary scan; not a 22-indicator label set', 'optional raw text')]:
        if no == 'A18':
            rows.append({
                'id': no,
                'path': display_path(p),
                'rows': identity['A18']['rows'],
                'columns': 3,
                'nature': nature,
                'role': role,
                'fields_or_schema': ','.join(identity['A18']['fields']),
                'bytes': p.stat().st_size,
            })
        else:
            df = pd.read_csv(p)
            rows.append({
                'id': no,
                'path': display_path(p),
                'rows': len(df),
                'columns': len(df.columns),
                'nature': nature,
                'role': role,
                'fields_or_schema': ','.join(df.columns),
                'bytes': p.stat().st_size,
            })
    safe_csv(pd.DataFrame(rows), outdir() / 'audit' / 'A1_A18_inventory.csv')

def load_pairdata_from_parquet():
    """从审计阶段生成的六个 paired_*.parquet 读取配比、目标、编号与原始行和。"""
    pairdata = {}
    for _, _, split, scale, _ in PAIR_FILES:
        path = outdir() / 'intermediate' / f'paired_{split}_{scale}.parquet'
        d = pd.read_parquet(path)
        P = d[['p_' + x for x in MIX_NAMES]].to_numpy(float)
        tcols = [x for x in d.columns if x.startswith('loss_')]
        Y = d[tcols].to_numpy(float)
        targets = [x.removeprefix('loss_').removeprefix('the_pile_') for x in tcols]
        pairdata[split + '_' + scale] = (P, Y, d['index'].to_numpy(), targets, d.raw_sum.to_numpy())
    return pairdata
