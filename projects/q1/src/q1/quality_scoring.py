"""建立并冻结 A1 参考，计算每份文档的 Q、冲突指标及七个质量领域的汇总。

原数学计算从 archive/legacy/pipeline_original.py 拆出；明确修正项见 docs/代码审查与重构记录.md。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import logging
from scipy.cluster.hierarchy import linkage
from scipy.cluster.hierarchy import fcluster
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from .runtime import outdir
from .constants import DOMAINS, GROUPS, GROUP_NAMES, LISTS, QUALITY, SCALARS
from .io_utils import dumpjson, safe_csv
from .quality_reference import (domain_weights, length_bins, midcdf,
                                quantity_utility, qurater_utility,
                                stable_softmax_score, wquantile)

def score_quality(source, unique):
    """输出 Q、五组分数、属性取舍 J/C、评价器分歧 D、缺失上下界和人工复核模板。

参数 source 是保留的旧接口参数，当前不使用。主评分仍为原来的几何综合，
不会因为冲突较大再额外扣分，也没有改为熵权法或新的训练模型。"""
    log = logging.getLogger('q1')
    domains = unique._domain.to_numpy()
    n = len(unique)
    refmask = unique._source_tag.eq('A1').to_numpy()
    rd = domains[refmask]
    rw = domain_weights(rd)
    rweights = np.zeros(n, float)
    rweights[refmask] = rw
    raw = {}
    decode_issues = []
    for fld in LISTS:
        vals = []
        for i, v in enumerate(unique[fld].tolist()):
            z = stable_softmax_score(v, fld)
            if fld == 'qurater':
                try:
                    z = np.asarray(v, float).reshape(-1) if len(np.asarray(v).reshape(-1)) == 4 and np.isfinite(v).all() else np.full(4, np.nan)
                except Exception:
                    z = np.full(4, np.nan)
            vals.append(z)
        raw[fld] = np.asarray(vals, dtype=object if fld == 'qurater' else float)
    for fld in SCALARS:
        raw[fld] = pd.to_numeric(unique[fld], errors='coerce').to_numpy(float)
    lengths = raw['rps_doc_word_count']
    qedges, bins = length_bins(lengths[refmask], rd, lengths)
    ref_obj = {
        'reference': 'A1 only; seven domains equally weighted',
        'domain_weights': '1/(7*n_domain)',
        'length_log1p_decile_edges': qedges.tolist(),
        'n_length_bins': int(len(qedges) + 1),
        'group_order': list(GROUPS),
        'epsilon': 0.01,
        'quantity_reference_quantiles': [0.05, 0.90],
        'qurater_expertise_saturation': 3.0,
        'qurater_conflict_penalty': 0.2,
        'seed': 20260923,
    }
    dumpjson(ref_obj, outdir() / 'models' / 'quality_reference_config.json')
    U = np.full((n, len(QUALITY)), np.nan)
    idx = {s: i for i, s in enumerate(QUALITY)}
    fw = np.asarray(raw['fineweb_edu'], float)
    U[:, idx['fineweb_edu']] = np.clip(fw / 5, 0, 1)
    for fld in [
        'fluency_en',
        'ad_en',
        'modernbert_cleanliness',
        'modernbert_readability',
        'modernbert_reasoning',
        'modernbert_professionalism',
    ]:
        U[:, idx[fld]] = np.asarray(raw[fld], float)
    qraw = np.stack(raw['qurater'])
    qparts = np.full((n, 4), np.nan)
    for j in range(4):
        qparts[:, j] = midcdf(qraw[:, j], qraw[refmask, j], rw)
    U[:, idx['qurater']] = qurater_utility(qparts)
    for fld in ['dsir_books', 'dsir_wiki', 'dsir_math', 'rps_doc_unigram_entropy', 'rps_doc_frac_unique_words']:
        x = np.asarray(raw[fld], float)
        u = np.full(n, np.nan)
        for b in np.unique(bins):
            ref = refmask & (bins == b)
            cur = bins == b
            u[cur] = midcdf(x[cur], x[ref], rweights[ref])
        U[:, idx[fld]] = u
    quantity_quantiles = {}
    for fld in ['rps_doc_word_count', 'rps_doc_num_sentences']:
        x = np.asarray(raw[fld], float)
        p5, p90 = wquantile(x[refmask], rw, [0.05, 0.90])
        quantity_quantiles[fld] = {'P5': float(p5), 'P90': float(p90)}
        U[:, idx[fld]] = quantity_utility(x, p5, p90)
    for fld in ['rps_doc_frac_chars_top_2gram', 'rps_doc_frac_chars_top_3gram']:
        x = np.asarray(raw[fld], float)
        U[:, idx[fld]] = 1 - midcdf(x, x[refmask], rw)
    formats = [
        'rps_doc_frac_no_alph_words',
        'rps_lines_uppercase_letter_fraction',
        'rps_lines_numerical_chars_fraction',
        'rps_lines_ending_with_terminal_punctution_mark',
        'rps_doc_mean_word_length',
    ]
    for fld in formats:
        x = np.asarray(raw[fld], float)
        u = np.full(n, np.nan)
        for dom in DOMAINS:
            rr = refmask & (domains == dom)
            cur = domains == dom
            r = midcdf(x[cur], x[rr], rweights[rr])
            u[cur] = np.minimum(1, np.minimum(r / 0.05, (1 - r) / 0.05))
        U[:, idx[fld]] = u
    decoded = pd.DataFrame({
        'id': unique.id.astype(str),
        'domain': domains,
        'source_file': unique._source_file,
        'source_line': unique._source_line,
        'source_tag': unique._source_tag,
        'length_bin': bins,
    })
    for fld in QUALITY:
        if fld == 'qurater':
            for k, name in enumerate(['writing_style', 'required_expertise', 'facts_trivia', 'educational_value']):
                decoded['qurater_' + name] = qraw[:, k]
        elif fld in LISTS:
            decoded[fld + '_decoded'] = np.asarray(raw[fld], float)
        else:
            decoded[fld + '_raw'] = np.asarray(raw[fld], float)
        decoded[fld + '_u_raw'] = U[:, idx[fld]]
    decoded['fineweb_edu_out_of_range'] = ((fw < 0) | (fw > 5)) & np.isfinite(fw)
    decoded.to_parquet(outdir() / 'intermediate' / 'indicators_utility_unimputed.parquet', index=False)
    Uimp = U.copy()
    missing = ~np.isfinite(U)
    medians = {}
    for dom in DOMAINS:
        for j, fld in enumerate(QUALITY):
            rr = refmask & (domains == dom) & np.isfinite(U[:, j])
            if not rr.any():
                raise ValueError(f'No valid A1 reference utility for {dom}/{fld}; pause domain scoring.')
            med = float(np.median(U[rr, j]))
            medians[f'{dom}:{fld}'] = med
            fill = (domains == dom) & missing[:, j]
            Uimp[fill, j] = med
    if not np.isfinite(Uimp).all():
        raise AssertionError('Unimputed utility remains.')
    clusters = {}
    corrout = []
    corr_by_domain = []
    weight_map = {}
    for g, fields in GROUPS.items():
        ids = [idx[x] for x in fields]
        m = len(ids)
        cor = np.eye(m)
        for a, fld in enumerate(fields):
            for dom in DOMAINS:
                rr = refmask & (domains == dom) & np.isfinite(U[:, ids[a]])
                corr_by_domain.append({
                    'group': g, 'domain': dom, 'field_1': fld, 'field_2': fld,
                    'n_valid_A1_pairs': int(rr.sum()), 'spearman_rho': 1.0 if rr.any() else np.nan,
                })
        for a in range(m):
            for b in range(a + 1, m):
                vals = []
                for dom in DOMAINS:
                    rr = refmask & (domains == dom) & np.isfinite(U[:, ids[a]]) & np.isfinite(U[:, ids[b]])
                    rho = np.nan
                    if rr.sum() >= 3 and np.ptp(U[rr, ids[a]]) > 0 and np.ptp(U[rr, ids[b]]) > 0:
                        rho = spearmanr(U[rr, ids[a]], U[rr, ids[b]]).statistic
                    for f1, f2 in ((fields[a], fields[b]), (fields[b], fields[a])):
                        corr_by_domain.append({
                            'group': g, 'domain': dom, 'field_1': f1, 'field_2': f2,
                            'n_valid_A1_pairs': int(rr.sum()), 'spearman_rho': rho,
                        })
                    if np.isfinite(rho):
                        vals.append(rho)
                cor[a, b] = cor[b, a] = np.mean(vals) if vals else 0.0
        dist = 1 - np.maximum(cor, 0)
        np.fill_diagonal(dist, 0)
        labels = fcluster(linkage(squareform(dist, checks=False), method='complete'), t=0.15, criterion='distance') if m > 1 else np.ones(1, int)
        groups = []
        for lab in sorted(set(labels), key=lambda z: min(np.where(labels == z)[0])):
            group = [fields[k] for k in np.where(labels == lab)[0]]
            groups.append(group)
        clusters[g] = groups
        for i, fld in enumerate(fields):
            c = next((x for x in groups if fld in x))
            weight_map[fld] = 0.2 / (len(groups) * len(c))
        for a, f1 in enumerate(fields):
            for b, f2 in enumerate(fields):
                corrout.append({'group': g, 'field_1': f1, 'field_2': f2, 'rho_domain_mean': cor[a, b], 'distance': dist[a, b]})
    w = np.array([weight_map[x] for x in QUALITY])
    w = w / w.sum()
    eps = 0.01
    Ut = eps + (1 - eps) * Uimp
    logs = np.log(Ut)

    def geomq(v, weights):
        return (np.exp(np.sum(np.log(eps + (1 - eps) * v) * weights, axis=1)) - eps) / (1 - eps)
    Q = geomq(Uimp, w)
    bounds = []
    low = Uimp.copy()
    high = Uimp.copy()
    low[missing] = 0.0
    high[missing] = 1.0
    Qlo = geomq(low, w)
    Qhi = geomq(high, w)
    sub = {g: geomq(Uimp[:, [idx[x] for x in fs]], np.array([weight_map[x] / 0.2 for x in fs]) / sum((weight_map[x] / 0.2 for x in fs))) for g, fs in GROUPS.items()}
    A = np.sum(Ut * w[None, :], axis=1)
    G = np.exp(np.sum(np.log(Ut) * w[None, :], axis=1))
    J = np.log(A) - np.sum(np.log(Ut) * w[None, :], axis=1)
    C = A - G
    j95 = float(wquantile(J[refmask], rw, 0.95)[0])
    highconf = J > j95
    submat = np.column_stack([sub[g] for g in GROUPS])
    highlow = (submat.max(1) >= 0.8) & (submat.min(1) <= 0.2)
    pairs = [('fineweb_edu', 'qurater_educational_value'), ('modernbert_professionalism', 'qurater_required_expertise'), ('modernbert_readability', 'qurater_writing_style'), ('fluency_en', 'modernbert_readability')]
    rawvals = {k: np.asarray(raw[k], float) for k in QUALITY if k != 'qurater'}
    rawvals['qurater_educational_value'] = qraw[:, 3]
    rawvals['qurater_required_expertise'] = qraw[:, 1]
    rawvals['qurater_writing_style'] = qraw[:, 0]
    vvals = {}
    for l, r in pairs:
        for k in (l, r):
            if k not in vvals:
                vvals[k] = midcdf(rawvals[k], rawvals[k][refmask], rw)
    D = np.full(n, np.nan)
    Dpairs = []
    resid_by_pair = []
    strata_stats = {}
    for l, r in pairs:
        diff = vvals[l] - vvals[r]
        resid = np.full(n, np.nan)
        valid = np.isfinite(diff)
        for dom in DOMAINS:
            for b in np.unique(bins):
                rr = refmask & (domains == dom) & (bins == b) & valid
                cur = (domains == dom) & (bins == b) & valid
                if rr.sum() < 50:
                    rr = refmask & (domains == dom) & valid
                if rr.sum() < 50:
                    strata_stats[f'{l}|{r}|{dom}|{b}'] = 'n<50 domain fallback; no all-domain fallback'
                    continue
                m0 = float(np.median(diff[rr]))
                mad = float(np.median(np.abs(diff[rr] - m0)))
                resid[cur] = np.abs(diff[cur] - m0) / max(1.4826 * mad, 0.05)
                strata_stats[f'{l}|{r}|{dom}|{b}'] = {'median_difference': m0, 'MAD': mad, 'n_reference': int(rr.sum())}
        resid_by_pair.append(resid)
    RR = np.vstack(resid_by_pair).T
    nvalid = np.isfinite(RR).sum(1)
    D = np.nanmax(RR, axis=1)
    D[nvalid == 0] = np.nan
    Dth = {}
    trigger = []
    for dom in DOMAINS:
        rr = refmask & (domains == dom) & np.isfinite(D)
        threshold = float(wquantile(D[rr], rweights[rr], 0.99)[0]) if rr.any() else np.nan
        Dth[dom] = threshold
    for i in range(n):
        trigger.append('|'.join((pairs[j][0] + '~' + pairs[j][1] for j in range(4) if np.isfinite(RR[i, j]) and RR[i, j] == D[i])))
    contribution = np.log(Ut) * w[None, :]
    imax = np.argmax(Uimp, axis=1)
    imin = np.argmin(Uimp, axis=1)
    cmax = np.argmax(contribution, axis=1)
    cmin = np.argmin(contribution, axis=1)
    scored = pd.DataFrame({
        'id': unique.id.astype(str),
        'domain': domains,
        'source_file': unique._source_file,
        'source_line': unique._source_line,
        'source_tag': unique._source_tag,
        'length_bin': bins,
        'Q': Q,
        'Q_missing_lower': Qlo,
        'Q_missing_upper': Qhi,
        'missing_indicator_count': missing.sum(1),
        'missing_rate': missing.mean(1),
        'highest_u_indicator': [QUALITY[x] for x in imax],
        'highest_u': Uimp[np.arange(n), imax],
        'lowest_u_indicator': [QUALITY[x] for x in imin],
        'lowest_u': Uimp[np.arange(n), imin],
        'largest_log_contribution_indicator': [QUALITY[x] for x in cmax],
        'largest_log_contribution': contribution[np.arange(n), cmax],
        'smallest_log_contribution_indicator': [QUALITY[x] for x in cmin],
        'smallest_log_contribution': contribution[np.arange(n), cmin],
        'J': J,
        'C': C,
        'high_conflict_J': highconf,
        'high_low_group_conflict': highlow,
        'D': D,
        'D_n_valid_pairs': nvalid,
        'D_threshold_A1_p99': [Dth[d] for d in domains],
        'D_trigger_pair': trigger,
    })
    for g in GROUPS:
        scored['Q_' + GROUP_NAMES[g]] = sub[g]
    scored.to_parquet(outdir() / 'intermediate' / 'quality_scored_unique.parquet', index=False)
    utility = pd.DataFrame(Uimp, columns=['u_' + x for x in QUALITY])
    utility.insert(0, 'id', unique.id.astype(str))
    utility.insert(1, 'domain', domains)
    utility.to_parquet(outdir() / 'intermediate' / 'quality_utilities_imputed.parquet', index=False)
    contrib = pd.DataFrame(contribution, columns=['wlog_' + x for x in QUALITY])
    contrib.insert(0, 'id', unique.id.astype(str))
    contrib.insert(1, 'domain', domains)
    contrib.to_parquet(outdir() / 'intermediate' / 'quality_attribute_contributions.parquet', index=False)
    safe_csv(pd.DataFrame(corrout), outdir() / 'tables' / 'quality_redundancy_correlations.csv')
    safe_csv(pd.DataFrame(corr_by_domain), outdir() / 'tables' / 'quality_redundancy_correlations_by_domain.csv')
    safe_csv(pd.DataFrame([
        {'group': g, 'indicator': fld,
         'cluster': next(i + 1 for i, members in enumerate(clusters[g]) if fld in members),
         'weight': weight_map[fld]}
        for g, fields in GROUPS.items() for fld in fields
    ]), outdir() / 'tables' / 'quality_indicator_weights.csv')
    dumpjson({
        'clusters': clusters,
        'weights': weight_map,
        'weights_sum': float(w.sum()),
        'group_weights': {g: 0.2 for g in GROUPS},
        'redundancy_correlation': 'A1 valid-pair Spearman within each domain; mean of available domain correlations',
        'redundancy_distance': '1 - max(mean Spearman rho, 0)',
        'redundancy_linkage': 'complete',
        'redundancy_similarity_threshold': 0.85,
        'a1_domain_medians': medians,
        'quantity_quantiles': quantity_quantiles,
        'qurater_expertise_saturation': 3.0,
        'qurater_conflict_penalty': 0.2,
        'length_edges': qedges.tolist(),
        'J_A1_domainbalanced_p95': j95,
        'D_A1_p99_by_domain': Dth,
        'D_strata_reference': strata_stats,
        'fineweb_out_of_range_count': int(np.sum((fw < 0) | (fw > 5) & np.isfinite(fw))),
        'imputed_total_cells': int(missing.sum()),
        'group_indicator_count': {g: len(x) for g, x in GROUPS.items()},
    }, outdir() / 'models' / 'quality_reference_fit.json')
    data = scored.copy()
    data['_is_A1'] = unique._source_tag.eq('A1').to_numpy()
    data['_is_new'] = ~data['_is_A1']
    domain_rows = []
    for dom in DOMAINS:
        for label, mask in [('A1', data._is_A1), ('extension_full', data.domain.isin(['arxiv', 'github'])), ('extension_new', data._is_new & data.domain.isin(['arxiv', 'github'])), ('joint_unique', np.ones(n, bool))]:
            sel = data[(data.domain == dom) & mask]
            if len(sel) == 0:
                continue
            rec = {
                'domain': dom,
                'stratum': label,
                'n': len(sel),
                'Q_mean': sel.Q.mean(),
                'Q_missing_rate': sel.missing_indicator_count.sum() / (len(sel) * len(QUALITY)),
                'Q_missing_document_rate': (sel.missing_indicator_count > 0).mean(),
                'J_conflict_rate': sel.high_conflict_J.mean(),
                'high_low_rate': sel.high_low_group_conflict.mean(),
                'D_rate_above_A1_p99': (sel.D > sel.D_threshold_A1_p99).mean(),
                'J_mean': sel.J.mean(),
                'C_mean': sel.C.mean(),
                'D_mean': sel.D.mean(),
            }
            for qq in [0.05, 0.25, 0.5, 0.75, 0.95]:
                rec[f'Q_p{int(qq * 100):02d}'] = sel.Q.quantile(qq)
            for g in GROUPS:
                rec['Q_' + GROUP_NAMES[g] + '_mean'] = sel['Q_' + GROUP_NAMES[g]].mean()
            domain_rows.append(rec)
    safe_csv(pd.DataFrame(domain_rows), outdir() / 'tables' / 'quality_domains.csv')
    rng = np.random.default_rng(20260923)
    loc = unique[['id', '_domain', '_source_file', '_source_line', '_source_tag']].copy()
    loc.columns = ['id', 'domain', 'source_file', 'source_line', 'source_tag']
    loc = loc.join(scored[['Q', 'J', 'D']])
    review = []
    for dom in DOMAINS:
        dd = loc[loc.domain.eq(dom)]
        random_ids = set(dd.sample(min(40, len(dd)), random_state=20260923 + DOMAINS.index(dom)).index)
        extra_j = list(dd[~dd.index.isin(random_ids)].nlargest(min(10, len(dd)), columns='J').index)
        used = random_ids | set(extra_j)
        extra_d = list(dd[~dd.index.isin(used)].nlargest(min(10, len(dd)), columns='D').index)
        for i in list(random_ids) + extra_j + extra_d:
            r = loc.loc[i]
            review.append({
                'domain': dom,
                'sample_stratum': 'random' if i in random_ids else 'high_J' if i in extra_j else 'high_D',
                'id': r.id,
                'source_file': r.source_file,
                'source_line': r.source_line,
                'source_tag': r.source_tag,
                'Q_blinded': '',
                'annotator_1_score_0_4': '',
                'annotator_2_score_0_4': '',
                'advertising': '',
                'repetition': '',
                'language': '',
                'code_formula': '',
                'format': '',
                'evaluator_mismatch': '',
                'notes': '',
            })
    safe_csv(pd.DataFrame(review), outdir() / 'review' / 'blind_review_template.csv')
    scored[['id', 'domain', 'source_file', 'source_line', 'source_tag']].to_csv(
        outdir() / 'review' / 'review_locators.csv',
        index=False,
        encoding='utf-8-sig',
    )
    logging.info(
        'Quality scores created unique=%s missing cells=%s meanQ=%.5f',
        n,
        int(missing.sum()),
        float(np.mean(Q)),
    )
    return (scored, Uimp, missing, clusters, weight_map)
