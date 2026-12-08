"""检查质量评分的稳定性：文档/来源分块重抽样、规则敏感性和评价器来源留一检查。

原数学计算从 archive/legacy/pipeline_original.py 拆出；明确修正项见 docs/代码审查与重构记录.md。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import json
import logging
from scipy.cluster.hierarchy import linkage
from scipy.cluster.hierarchy import fcluster
from scipy.spatial.distance import squareform
from scipy.stats import wasserstein_distance
from .runtime import outdir
from .constants import DOMAINS, GROUPS, QUALITY, SCALARS
from .io_utils import safe_csv
from .quality_reference import (domain_weights, midcdf, quantity_utility,
                                qurater_utility, wquantile)

def quality_bootstrap(nboot=500, seed=20260923):
    """固定评分尺子后进行文档重抽样；扩展新旧文档分开抽样，避免把重叠当独立数据。"""
    q = pd.read_parquet(outdir() / 'intermediate' / 'quality_scored_unique.parquet')
    jthr = float(json.loads((outdir() / 'models' / 'quality_reference_fit.json').read_text(encoding='utf-8'))['J_A1_domainbalanced_p95'])
    rng = np.random.default_rng(seed)
    rows = []
    for dom in DOMAINS:
        a = q[(q.domain == dom) & (q.source_tag == 'A1')]
        ext = q[(q.domain == dom) & q.source_tag.isin(['A2', 'A3'])]
        for stratum, frame in [('A1', a), ('extension_full', pd.concat([a, ext], ignore_index=True) if len(ext) else a.iloc[0:0]), ('extension_new', ext)]:
            if frame.empty:
                continue
            vals = frame.Q.to_numpy()
            J = frame.J.to_numpy()
            C = frame.C.to_numpy()
            D = frame.D.to_numpy()
            thr = frame.D_threshold_A1_p99.to_numpy()
            boot = np.empty((nboot, 5), float)
            for b in range(nboot):
                ix = rng.integers(0, len(frame), len(frame))
                boot[b] = [
                    vals[ix].mean(),
                    np.quantile(vals[ix], 0.5),
                    J[ix].mean(),
                    np.mean(J[ix] > jthr),
                    np.nanmean(D[ix] > thr[ix]),
                ]
            rows.append({
                'domain': dom,
                'stratum': stratum,
                'n': len(frame),
                'Q_mean': vals.mean(),
                'Q_mean_ci_low': np.quantile(boot[:, 0], 0.025),
                'Q_mean_ci_high': np.quantile(boot[:, 0], 0.975),
                'Q_median': np.median(vals),
                'Q_p05': np.quantile(vals, 0.05),
                'Q_p95': np.quantile(vals, 0.95),
                'J_mean': J.mean(),
                'J_conflict_rate': np.mean(J > jthr),
                'D_A1_p99_rate': np.nanmean(D > thr),
                'bootstrap': 'document resampling conditional on frozen A1 scoring function',
                'n_boot': nboot,
            })
    df = pd.DataFrame(rows)
    additions = []
    joint_draws = {}
    for dom in ['arxiv', 'github']:
        a = q[(q.domain == dom) & (q.source_tag == 'A1')]
        ext = q[(q.domain == dom) & q.source_tag.isin(['A2', 'A3'])]
        if not len(ext):
            continue
        rr = np.random.default_rng(seed + DOMAINS.index(dom))
        draws = []
        for b in range(nboot):
            ai = rr.integers(0, len(a), len(a))
            ei = rr.integers(0, len(ext), len(ext))
            xx = np.r_[a.Q.to_numpy()[ai], ext.Q.to_numpy()[ei]]
            draws.append([xx.mean(), np.quantile(xx, 0.5)])
        full = pd.concat([a, ext], ignore_index=True)
        draws = np.asarray(draws)
        joint_draws[dom] = draws
        old_mean = a.Q.mean()
        new_mean = ext.Q.mean()
        full_mean = (len(a) * old_mean + len(ext) * new_mean) / (len(a) + len(ext))
        additions.append({
            'domain': dom,
            'n_old': len(a),
            'n_new': len(ext),
            'n_full': len(full),
            'Q_old': old_mean,
            'Q_new': new_mean,
            'Q_full_reconstructed': full_mean,
            'Q_full_direct': full.Q.mean(),
            'identity_error': full_mean - full.Q.mean(),
            'Q_full_boot_ci_low': np.quantile(draws[:, 0], 0.025),
            'Q_full_boot_ci_high': np.quantile(draws[:, 0], 0.975),
            'Q_median_boot_ci_low': np.quantile(draws[:, 1], 0.025),
            'Q_median_boot_ci_high': np.quantile(draws[:, 1], 0.975),
            'Q_mean_difference_new_minus_old': new_mean - old_mean,
            'Q_p50_difference': ext.Q.median() - a.Q.median(),
            'Wasserstein_1': wasserstein_distance(a.Q, ext.Q),
            'J_conflict_rate_difference': ext.high_conflict_J.mean() - a.high_conflict_J.mean(),
            'D_conflict_rate_difference': np.mean(ext.D > ext.D_threshold_A1_p99) - np.mean(a.D > a.D_threshold_A1_p99),
            'n_boot': nboot,
            'bootstrap': 'independent resampling of disjoint old and new documents, full rebuilt per replicate',
        })
    for dom in DOMAINS:
        frame = q[q.domain.eq(dom)]
        vals = frame.Q.to_numpy()
        if dom in joint_draws:
            qm = joint_draws[dom][:, 0]
        else:
            qm = np.array([vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(nboot)])
        rows.append({
            'domain': dom,
            'stratum': 'joint_unique',
            'n': len(frame),
            'Q_mean': float(vals.mean()),
            'Q_mean_ci_low': float(np.quantile(qm, 0.025)),
            'Q_mean_ci_high': float(np.quantile(qm, 0.975)),
            'Q_median': float(np.median(vals)),
            'Q_p05': float(np.quantile(vals, 0.05)),
            'Q_p95': float(np.quantile(vals, 0.95)),
            'J_mean': float(frame.J.mean()),
            'J_conflict_rate': float(np.mean(frame.J > jthr)),
            'D_A1_p99_rate': float(np.nanmean(frame.D > frame.D_threshold_A1_p99)),
            'bootstrap': 'A1 reference frozen; old/new resampled separately and full rebuilt where extension exists',
            'n_boot': nboot,
        })
    df = pd.DataFrame(rows)
    safe_csv(df, outdir() / 'tables' / 'quality_document_bootstrap500.csv')
    safe_csv(pd.DataFrame(additions), outdir() / 'tables' / 'extension_stability_old_new.csv')
    source = pd.read_parquet(outdir() / 'intermediate' / 'quality_source_records.parquet')
    source['_block'] = (source._source_line.astype(int) - 1) // 100
    doc = q.set_index('id')
    block_rows = []
    for (tag, dom), g in source.groupby(['_source_tag', '_domain'], sort=False):
        lookup = q[q.domain.eq(dom)].set_index('id').Q
        g = g.drop_duplicates('_doc_key')
        g['Q'] = g.id.astype(str).map(lookup)
        blocks = [x.Q.dropna().to_numpy(float) for _, x in g.groupby('_block') if x.Q.notna().any()]
        if len(blocks) < 5:
            block_rows.append({
                'source': tag,
                'domain': dom,
                'n_blocks': len(blocks),
                'status': 'unreliable: fewer than 5 contiguous 100-row blocks',
                'ci_low': np.nan,
                'ci_high': np.nan,
            })
            continue
        bb = []
        rr = np.random.default_rng(seed + len(block_rows))
        for _ in range(nboot):
            chosen = rr.integers(0, len(blocks), len(blocks))
            bb.append(np.concatenate([blocks[k] for k in chosen]).mean())
        block_rows.append({
            'source': tag,
            'domain': dom,
            'n_blocks': len(blocks),
            'status': 'block bootstrap 100 contiguous source rows',
            'ci_low': np.quantile(bb, 0.025),
            'ci_high': np.quantile(bb, 0.975),
            'point_mean': g.Q.mean(),
            'n_docs': g.Q.notna().sum(),
        })
    safe_csv(pd.DataFrame(block_rows), outdir() / 'tables' / 'quality_source_block_bootstrap.csv')
    logging.info('quality document bootstrap completed: %d replicates', nboot)

def sensitivity_stage(seed=20260923):
    """复算评分规则变化与 20 次参考重抽样，包括清单规定的 QuRating 参数。"""
    q = pd.read_parquet(outdir() / 'intermediate' / 'quality_scored_unique.parquet')
    util = pd.read_parquet(outdir() / 'intermediate' / 'quality_utilities_imputed.parquet')
    raw = pd.read_parquet(outdir() / 'intermediate' / 'quality_unique_documents_raw.parquet')
    dec = pd.read_parquet(outdir() / 'intermediate' / 'indicators_utility_unimputed.parquet')
    domains = q.domain.to_numpy()
    ref = q.source_tag.eq('A1').to_numpy()
    n = len(q)
    U = util[['u_' + x for x in QUALITY]].to_numpy(float)
    ix = {x: i for i, x in enumerate(QUALITY)}
    fit = json.loads((outdir() / 'models' / 'quality_reference_fit.json').read_text(encoding='utf-8'))
    basew = np.array([fit['weights'][x] for x in QUALITY])
    eps = 0.01

    def q_from(u, w=basew, e=eps):
        return (np.exp(np.sum(np.log(e + (1 - e) * u) * w[None, :], axis=1)) - e) / (1 - e)
    baseline = q.Q.to_numpy()
    variants = []

    def add(name, Ux=U, w=basew, e=eps, kind='geometric'):
        if kind == 'geometric':
            qq = q_from(Ux, w, e)
        else:
            vals = []
            for g, fields in GROUPS.items():
                js = [ix[x] for x in fields]
                gw = w[js]
                gw = gw / gw.sum()
                vals.append((Ux[:, js] * gw[None, :]).sum(1))
            qq = np.mean(np.column_stack(vals), axis=1)
        ut = e + (1 - e) * Ux
        ar = np.sum(ut * w[None, :], axis=1)
        jv = np.log(ar) - np.sum(np.log(ut) * w[None, :], axis=1)
        jthr = fit['J_A1_domainbalanced_p95']
        row = {
            'sensitivity': name,
            'Q_max_abs_change': float(np.max(np.abs(qq - baseline))),
            'Q_mean_change': float(np.mean(qq - baseline)),
            'Q_mean': float(np.mean(qq)),
            'J_conflict_rate': float(np.mean(jv > jthr)),
            'J_conflict_rate_change_vs_primary': float(np.mean(jv > jthr) - np.mean(q.J > jthr)),
            'status': 'computed; frozen A1 reference except where variation named',
        }
        for dom in DOMAINS:
            sel = domains == dom
            row['Q_mean_' + dom] = float(np.mean(qq[sel]))
            row['Q_rank_' + dom] = None
        variants.append((name, qq, w.copy(), e, kind, row))
    for g in GROUPS:
        for factor in [0.5, 1.5]:
            gw = np.ones(5)
            gw[list(GROUPS).index(g)] = factor
            gw = gw / gw.sum()
            w = basew.copy()
            for h, fields in GROUPS.items():
                js = [ix[x] for x in fields]
                w[js] = gw[list(GROUPS).index(h)] * (basew[js] / basew[js].sum())
            add(f'group_{g}_weight_x{factor}', w=w)
    add('equal_group_arithmetic', kind='arithmetic')
    corr = pd.read_csv(outdir() / 'tables' / 'quality_redundancy_correlations.csv')
    for threshold in [0.75, 0.9, None]:
        w = np.zeros(len(QUALITY))
        clusters_out = {}
        for g, fields in GROUPS.items():
            m = len(fields)
            cor = np.eye(m)
            for a, f1 in enumerate(fields):
                for b, f2 in enumerate(fields):
                    z = corr[(corr.group == g) & (corr.field_1 == f1) & (corr.field_2 == f2)]
                    if len(z):
                        cor[a, b] = float(z.iloc[0].rho_domain_mean)
            dist = 1 - np.maximum(cor, 0)
            np.fill_diagonal(dist, 0)
            labs = fcluster(
                linkage(squareform(dist, checks=False), method='complete'),
                t=1 - threshold if threshold is not None else 0,
                criterion='distance',
            ) if m > 1 else np.ones(1, int)
            if threshold is None:
                labs = np.arange(1, m + 1)
            cl = []
            for lab in sorted(set(labs)):
                members = np.where(labs == lab)[0]
                cl.append(members.tolist())
            clusters_out[g] = cl
            for c in cl:
                for k in c:
                    w[ix[fields[k]]] = 0.2 / (len(cl) * len(c))
        add('redundancy_threshold_' + ('none' if threshold is None else str(threshold)), w=w)
    add('epsilon_0.005', e=0.005)
    add('epsilon_0.02', e=0.02)
    a1count = pd.Series(domains[ref]).value_counts().to_dict()
    rweight = np.zeros(n)
    rweight[ref] = domain_weights(domains[ref])
    qraw = np.stack([np.asarray(v, float) for v in raw.qurater.to_numpy()])
    qparts_main = np.column_stack([
        midcdf(qraw[:, k], qraw[ref, k], rweight[ref]) for k in range(4)
    ])
    for penalty in [0.0, 0.1, 0.2, 0.3]:
        ux = U.copy()
        ux[:, ix['qurater']] = qurater_utility(qparts_main, penalty=penalty)
        add(f'qurater_lambda_{penalty}', Ux=ux)
    for saturation in [2.0, 3.0, 5.0]:
        ux = U.copy()
        ux[:, ix['qurater']] = qurater_utility(qparts_main, saturation=saturation)
        add(f'qurater_a_{saturation}', Ux=ux)
    for cap, label in [(0.75, 'P75'), (0.95, 'P95')]:
        ux = U.copy()
        for fld in ('rps_doc_word_count', 'rps_doc_num_sentences'):
            x = pd.to_numeric(raw[fld], errors='coerce').to_numpy(float)
            p5, upper = wquantile(x[ref], rweight[ref], [0.05, cap])
            ux[:, ix[fld]] = quantity_utility(x, p5, upper)
        add(f'quantity_cap_{label}', Ux=ux)
    for tail in [0.025, 0.1]:
        ux = U.copy()
        for fld in [
            'rps_doc_frac_no_alph_words',
            'rps_lines_uppercase_letter_fraction',
            'rps_lines_numerical_chars_fraction',
            'rps_lines_ending_with_terminal_punctution_mark',
            'rps_doc_mean_word_length',
        ]:
            j = ix[fld]
            x = pd.to_numeric(raw[fld], errors='coerce').to_numpy(float)
            for dom in DOMAINS:
                rr = ref & (domains == dom)
                cur = domains == dom
                r = midcdf(x[cur], x[rr], rweight[rr])
                ux[cur, j] = np.minimum(1, np.minimum(r / tail, (1 - r) / tail))
                valid = rr & np.isfinite(ux[:, j])
                ux[(domains == dom) & ~np.isfinite(ux[:, j]), j] = np.median(ux[valid, j])
        add(f'format_tail_{tail}', Ux=ux)
    ux = U.copy()
    for fld in ['dsir_books', 'dsir_wiki', 'dsir_math']:
        j = ix[fld]
        x = pd.to_numeric(raw[fld], errors='coerce').to_numpy(float)
        ux[:, j] = midcdf(x, x[ref], rweight[ref])
        for dom in DOMAINS:
            rr = ref & (domains == dom) & np.isfinite(ux[:, j])
            ux[(domains == dom) & ~np.isfinite(ux[:, j]), j] = np.median(ux[rr, j])
    add('DSIR_global_CDF_no_length_adjustment', Ux=ux)
    w = basew.copy()
    w[ix['fluency_en']] = 0
    w[ix['modernbert_readability']] = 0.2
    add('remove_fluency_applicability_pressure_test', w=w)
    for temp in [0.5, 2.0, 'argmax']:
        ux = U.copy()
        for fld in [
            'fluency_en',
            'ad_en',
            'modernbert_cleanliness',
            'modernbert_readability',
            'modernbert_reasoning',
            'modernbert_professionalism',
        ]:
            vals = []
            for v in raw[fld].tolist():
                try:
                    x = np.asarray(v, float).reshape(-1)
                except Exception:
                    x = np.array([])
                want = 2 if fld in ('fluency_en', 'ad_en') else 6
                if len(x) != want or not np.isfinite(x).all():
                    vals.append(np.nan)
                    continue
                if temp == 'argmax':
                    z = int(np.argmax(x)) / 5.0 if want == 6 else float(int(np.argmax(x) == 1))
                else:
                    z = (x - x.max()) / float(temp)
                    pp = np.exp(z)
                    pp /= pp.sum()
                    z = float(pp[1]) if want == 2 else float(np.dot(np.arange(6), pp) / 5)
                vals.append(z)
            scores = np.asarray(vals, float)
            j = ix[fld]
            ux[:, j] = midcdf(scores, scores[ref], rweight[ref])
            for dom in DOMAINS:
                rr = ref & (domains == dom) & np.isfinite(ux[:, j])
                ux[(domains == dom) & ~np.isfinite(ux[:, j]), j] = np.median(ux[rr, j])
        add('softmax_' + str(temp), Ux=ux)
    for z in variants:
        name, qq, _, _, _, row = z
        order = np.argsort([-row['Q_mean_' + d] for d in DOMAINS])
        for rank, d in enumerate([DOMAINS[k] for k in order], 1):
            row['Q_rank_' + d] = rank
        row['A1_domain_ranking'] = ','.join(sorted(DOMAINS, key=lambda d: -float(np.mean(qq[(domains == d) & ref]))))
        row['joint_domain_ranking'] = ','.join(sorted(DOMAINS, key=lambda d: -row['Q_mean_' + d]))
    rw_sample = np.zeros(n)
    rw_sample[ref] = 1 / ref.sum()
    ux = U.copy()
    qparts = np.column_stack([midcdf(qraw[:, k], qraw[ref, k], rw_sample[ref]) for k in range(4)])
    ux[:, ix['qurater']] = qurater_utility(qparts)
    for fld in ['rps_doc_word_count', 'rps_doc_num_sentences']:
        j = ix[fld]
        x = pd.to_numeric(raw[fld], errors='coerce').to_numpy(float)
        p5, p90 = wquantile(x[ref], rw_sample[ref], [0.05, 0.90])
        ux[:, j] = quantity_utility(x, p5, p90)
    edges = np.unique(wquantile(
        np.log1p(pd.to_numeric(raw['rps_doc_word_count'], errors='coerce').to_numpy(float)[ref]),
        rw_sample[ref],
        np.arange(0.1, 1, 0.1),
    ))
    bins_sample = np.searchsorted(
        edges,
        np.log1p(pd.to_numeric(raw['rps_doc_word_count'], errors='coerce').to_numpy(float)),
        side='right',
    )
    for fld in [
        'dsir_books',
        'dsir_wiki',
        'dsir_math',
        'rps_doc_unigram_entropy',
        'rps_doc_frac_unique_words',
        'rps_doc_frac_chars_top_2gram',
        'rps_doc_frac_chars_top_3gram',
    ]:
        j = ix[fld]
        x = pd.to_numeric(raw[fld], errors='coerce').to_numpy(float)
        if fld in ['dsir_books', 'dsir_wiki', 'dsir_math', 'rps_doc_unigram_entropy', 'rps_doc_frac_unique_words']:
            for b in np.unique(bins_sample):
                rr = ref & (bins_sample == b)
                cur = bins_sample == b
                ux[cur, j] = midcdf(x[cur], x[rr], rw_sample[rr])
        else:
            ux[:, j] = 1 - midcdf(x, x[ref], rw_sample[ref])
        for dom in DOMAINS:
            rr = ref & (domains == dom) & np.isfinite(ux[:, j])
            ux[(domains == dom) & ~np.isfinite(ux[:, j]), j] = np.median(ux[rr, j])
    add('A1_unweighted_sample_reference_vs_domain_balanced', Ux=ux)
    rng = np.random.default_rng(seed)
    boot_rows = []
    for b in range(20):
        chosen = []
        for dom in DOMAINS:
            rr = np.flatnonzero(ref & (domains == dom))
            chosen.extend(rng.choice(rr, size=len(rr), replace=True).tolist())
        rs = np.asarray(chosen, int)
        brw = domain_weights(domains[rs])
        ux = U.copy()
        edges = np.unique(wquantile(
            np.log1p(pd.to_numeric(raw['rps_doc_word_count'], errors='coerce').to_numpy(float)[rs]),
            brw,
            np.arange(0.1, 1, 0.1),
        ))
        bins_refit = np.searchsorted(
            edges,
            np.log1p(pd.to_numeric(raw['rps_doc_word_count'], errors='coerce').to_numpy(float)),
            side='right',
        )
        qraw_b = np.stack([np.asarray(v, float) for v in raw.qurater.to_numpy()])
        qparts_b = np.column_stack([midcdf(qraw_b[:, k], qraw_b[rs, k], brw) for k in range(4)])
        ux[:, ix['qurater']] = qurater_utility(qparts_b)
        for fld in ['rps_doc_word_count', 'rps_doc_num_sentences']:
            j = ix[fld]
            x = pd.to_numeric(raw[fld], errors='coerce').to_numpy(float)
            p5, p90 = wquantile(x[rs], brw, [0.05, 0.90])
            ux[:, j] = quantity_utility(x, p5, p90)
        for fld in ['dsir_books', 'dsir_wiki', 'dsir_math', 'rps_doc_unigram_entropy', 'rps_doc_frac_unique_words']:
            j = ix[fld]
            x = pd.to_numeric(raw[fld], errors='coerce').to_numpy(float)
            for bbin in np.unique(bins_refit):
                bm = bins_refit[rs] == bbin
                rr = rs[bm]
                cur = bins_refit == bbin
                ux[cur, j] = midcdf(x[cur], x[rr], brw[bm])
        for fld in ['rps_doc_frac_chars_top_2gram', 'rps_doc_frac_chars_top_3gram']:
            j = ix[fld]
            x = pd.to_numeric(raw[fld], errors='coerce').to_numpy(float)
            ux[:, j] = 1 - midcdf(x, x[rs], brw)
        for dom in DOMAINS:
            rr = np.isin(np.arange(n), rs) & (domains == dom)
            if rr.any():
                for j in range(len(QUALITY)):
                    miss = (domains == dom) & ~np.isfinite(ux[:, j])
                    ux[miss, j] = np.nanmedian(ux[rr, j])
        qq = q_from(ux, basew, eps)
        boot_rows.append({
            'replicate': b + 1,
            'Q_max_abs_change': np.max(np.abs(qq - baseline)),
            'Q_mean_change': np.mean(qq - baseline),
            'Q_mean': np.mean(qq),
            'A1_reference_stratified_resample': True,
        })
    safe_csv(pd.DataFrame(boot_rows), outdir() / 'tables' / 'quality_reference_refit_resample20.csv')
    for name, qq, _, _, _, row in variants:
        ordered = sorted(DOMAINS, key=lambda d: -row['Q_mean_' + d])
        for rank, dom in enumerate(ordered, 1):
            row['Q_rank_' + dom] = rank
        row['A1_domain_ranking'] = ','.join(sorted(DOMAINS, key=lambda d: -float(np.mean(qq[(domains == d) & ref]))))
        row['joint_domain_ranking'] = ','.join(ordered)
    safe_csv(pd.DataFrame([v[-1] for v in variants]), outdir() / 'tables' / 'quality_sensitivity.csv')

def evaluator_leave_one_source_out():
    """对高 D 文档，逐次去掉一类评价器来源，观察 Q 的变化范围。"""
    q = pd.read_parquet(outdir() / 'intermediate' / 'quality_scored_unique.parquet')
    util = pd.read_parquet(outdir() / 'intermediate' / 'quality_utilities_imputed.parquet')
    U = util[['u_' + x for x in QUALITY]].to_numpy(float)
    domains = q.domain.to_numpy()
    eps = 0.01
    ix = {x: i for i, x in enumerate(QUALITY)}
    cor = pd.read_csv(outdir() / 'tables' / 'quality_redundancy_correlations.csv')
    threshold = float(json.loads((outdir() / 'models' / 'quality_reference_fit.json').read_text(encoding='utf-8'))['J_A1_domainbalanced_p95'])
    sources = {
        'FineWeb': ['fineweb_edu'],
        'Wanjuan': ['fluency_en', 'ad_en'],
        'ModernBERT': ['modernbert_cleanliness', 'modernbert_readability', 'modernbert_reasoning', 'modernbert_professionalism'],
        'QuRating': ['qurater'],
        'DSIR': ['dsir_books', 'dsir_wiki', 'dsir_math'],
        'RPS': [x for x in SCALARS if x.startswith('rps_')],
    }
    high = (q.D.to_numpy() > q.D_threshold_A1_p99.to_numpy()) & np.isfinite(q.D.to_numpy())
    results = []
    for source, remove in sources.items():
        active_groups = [(g, [x for x in fields if x not in remove]) for g, fields in GROUPS.items() if any((x not in remove for x in fields))]
        w = np.zeros(len(QUALITY))
        for g, fields in active_groups:
            m = len(fields)
            cm = np.eye(m)
            for a, f1 in enumerate(fields):
                for b, f2 in enumerate(fields):
                    z = cor[(cor.group == g) & (cor.field_1 == f1) & (cor.field_2 == f2)]
                    if len(z):
                        cm[a, b] = float(z.iloc[0].rho_domain_mean)
            dist = 1 - np.maximum(cm, 0)
            np.fill_diagonal(dist, 0)
            labels = fcluster(linkage(squareform(dist, checks=False), method='complete'), t=0.15, criterion='distance') if m > 1 else np.ones(1, int)
            cls = [np.where(labels == lab)[0].tolist() for lab in sorted(set(labels))]
            for c in cls:
                for k in c:
                    w[ix[fields[k]]] = 1 / (len(active_groups) * len(cls) * len(c))
        active = np.flatnonzero(w > 0)
        ww = w[active] / w[active].sum()
        ut = eps + (1 - eps) * U[:, active]
        qq = (np.exp(np.sum(np.log(ut) * ww[None, :], axis=1)) - eps) / (1 - eps)
        for i in np.flatnonzero(high):
            results.append({
                'doc_id': q.id.iloc[i],
                'domain': domains[i],
                'source_removed': source,
                'Q_primary': q.Q.iloc[i],
                'Q_source_omitted': qq[i],
                'J_primary': q.J.iloc[i],
                'D': q.D.iloc[i],
                'source_file': q.source_file.iloc[i],
                'source_line': q.source_line.iloc[i],
            })
    d = pd.DataFrame(results)
    d.to_parquet(outdir() / 'intermediate' / 'source_loo_high_D.parquet', index=False)
    summ = d.groupby(['doc_id', 'domain'], as_index=False).agg(
        Q_primary=('Q_primary', 'first'),
        Q_loo_min=('Q_source_omitted', 'min'),
        Q_loo_max=('Q_source_omitted', 'max'),
        Q_envelope_width=('Q_source_omitted', lambda x: x.max() - x.min()),
        D=('D', 'first'),
    )
    summ.to_parquet(outdir() / 'intermediate' / 'source_loo_envelopes_high_D.parquet', index=False)
    safe_csv(summ.groupby('domain').agg(
        n_high_D_docs=('doc_id', 'nunique'),
        median_envelope_width=('Q_envelope_width', 'median'),
        p95_envelope_width=('Q_envelope_width', lambda x: x.quantile(0.95)),
        max_envelope_width=('Q_envelope_width', 'max'),
    ).reset_index(), outdir() / 'tables' / 'source_loo_envelope_summary.csv')
