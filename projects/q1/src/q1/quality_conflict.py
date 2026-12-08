"""按《质量冲突消解.md》在冻结的基础 Q 之上识别并消解冲突。"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from .constants import DOMAINS, QUALITY
from .io_utils import dumpjson, safe_csv
from .quality_reference import domain_weights, midcdf
from .runtime import outdir


EPS = 0.01
PAIR_SPECS = (
    ('fineweb_edu', 'qurater[3]', 'edu'),
    ('modernbert_professionalism', 'qurater[1]', 'professional'),
    ('modernbert_readability', 'qurater[0]', 'readability'),
    ('fluency_en', 'modernbert_readability', 'readability'),
)
CONSENSUS = {
    'edu': ('fineweb_edu', 'qurater[2]', 'qurater[3]', 'modernbert_reasoning'),
    'professional': ('modernbert_professionalism', 'qurater[1]', 'modernbert_reasoning'),
    'readability': ('modernbert_readability', 'fluency_en', 'qurater[0]'),
}
VALUE = ('fineweb_edu', 'qurater[2]', 'qurater[3]', 'modernbert_reasoning')
DEFECT = ('ad_en', 'modernbert_cleanliness',
          'rps_doc_frac_chars_top_2gram', 'rps_doc_frac_chars_top_3gram')
PROFESSIONAL = ('modernbert_professionalism', 'qurater[1]', 'modernbert_reasoning')
READABILITY = ('modernbert_readability', 'fluency_en', 'qurater[0]')
SCORERS = tuple(dict.fromkeys(x for a, b, _ in PAIR_SPECS for x in (a, b)))
DEFAULT = {
    'conflict_percentile': 95,
    'source_coverage': 0.80,
    'high_q': 0.90,
    'low_q': 0.10,
    'pair_percentile': 99,
    'lambda_A': 0.20,
    'kappa_C': 1.0,
    'rho_ambiguous': 0.75,
    'kappa_D': 1.0,
}


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _array_json(values) -> str:
    return _json([float(v) for v in values])


class ConflictResolver:
    def __init__(self, scored: pd.DataFrame, utilities: pd.DataFrame,
                 raw: pd.DataFrame, fit: dict):
        if len(scored) != len(utilities) or len(scored) != len(raw):
            raise ValueError('Frozen quality inputs have unequal row counts')
        if not (scored.id.to_numpy() == utilities.id.to_numpy()).all() or not (
                scored.id.to_numpy() == raw.id.to_numpy()).all():
            raise ValueError('Frozen quality input IDs are out of order')
        self.scored = scored
        self.n = len(scored)
        self.domains = scored.domain.to_numpy()
        self.bins = scored.length_bin.to_numpy(int)
        self.is_a1 = scored.source_tag.eq('A1').to_numpy()
        self.U = utilities[['u_' + x for x in QUALITY]].to_numpy(float)
        self.weights = np.array([fit['weights'][x] for x in QUALITY], float)
        self.weights /= self.weights.sum()
        self.index = {x: j for j, x in enumerate(QUALITY)}
        if len(QUALITY) != 22 or not np.isfinite(self.U).all():
            raise ValueError('Conflict stage requires 22 complete frozen utilities')
        # F must be identical to the frozen base Q aggregation.
        self.log_utility = np.log(EPS + (1 - EPS) * self.U)
        q_rebuilt = (np.exp(self.log_utility @ self.weights) - EPS) / (1 - EPS)
        if not np.allclose(q_rebuilt, scored.Q.to_numpy(float), rtol=0, atol=1e-12):
            raise ValueError('Frozen base Q and utilities/weights do not agree')
        self.Q = scored.Q.to_numpy(float)
        self.A = self.U @ self.weights
        self.G = np.exp(np.log(self.U + EPS) @ self.weights)
        self.J = np.log(self.A + EPS) - np.log(self.G + EPS)
        self.s = self.U - self.A[:, None]
        contribution = self.weights[None, :] * self.s ** 2
        total = contribution.sum(axis=1)
        self.r = np.divide(contribution, total[:, None],
                           out=np.zeros_like(contribution), where=total[:, None] > 0)
        self.order = np.argsort(-self.r, axis=1, kind='stable')
        self.q = np.full_like(self.U, np.nan)
        self.reference = {
            'source_document': '质量冲突消解.md',
            'base_Q': 'frozen quality_scored_unique.parquet; 22 indicators',
            'epsilon': EPS,
            'J_definition': 'log(sum(w*z)+epsilon)-log(exp(sum(w*log(z+epsilon)))+epsilon)',
            'quantile_method': 'numpy linear interpolation',
            'q_definition': 'A1 same-domain midcdf of frozen imputed utility',
            'qurater_resolution': ('User clarification: retain 22 parent dimensions for J/r/s/S; '
                                   'each child z uses its own A1 domain-balanced midcdf; '
                                   'child belongs to S only when parent qurater belongs to S; '
                                   'C child reliability applies to parent qurater weight.'),
            'missing_C_stratum_resolution': ('User clarification: an A2/A3 text without A1 '
                                            'in its same domain and length bin cannot trigger C; '
                                            'if it is neither A nor B it is D.'),
            'parameters': DEFAULT,
            'A1_domain_J_thresholds': {},
            'A1_domain_length_reference': {},
        }
        self.j_thresholds = {}
        for d in DOMAINS:
            a1 = self.is_a1 & (self.domains == d)
            if not a1.any():
                raise ValueError(f'No A1 conflict reference for domain {d}')
            self.j_thresholds[d] = {
                p: float(np.quantile(self.J[a1], p / 100)) for p in (90, 95)
            }
            self.reference['A1_domain_J_thresholds'][d] = {
                'n_A1': int(a1.sum()), **{f'P{p}': v for p, v in self.j_thresholds[d].items()}
            }
            for j in range(len(QUALITY)):
                self.q[self.domains == d, j] = midcdf(
                    self.U[self.domains == d, j], self.U[a1, j],
                    np.ones(int(a1.sum())))
        # The four raw QuRating scores are auxiliary to the frozen 22-dimensional Q.
        qraw = np.full((self.n, 4), np.nan)
        for i, value in enumerate(raw.qurater):
            try:
                arr = np.asarray(value, float).reshape(-1)
                if len(arr) == 4 and np.isfinite(arr).all():
                    qraw[i] = arr
            except (TypeError, ValueError):
                pass
        rw = domain_weights(self.domains[self.is_a1])
        self.child_z = np.column_stack([
            midcdf(qraw[:, k], qraw[self.is_a1, k], rw) for k in range(4)
        ])
        self.child_q = np.full_like(self.child_z, np.nan)
        for d in DOMAINS:
            cur = self.domains == d
            rr = self.is_a1 & cur
            for k in range(4):
                self.child_q[cur, k] = midcdf(
                    self.child_z[cur, k], self.child_z[rr, k],
                    np.ones(int(rr.sum())))
        self.z_by_name = {x: self.U[:, j] for j, x in enumerate(QUALITY)}
        self.q_by_name = {x: self.q[:, j] for j, x in enumerate(QUALITY)}
        for k in range(4):
            self.z_by_name[f'qurater[{k}]'] = self.child_z[:, k]
            self.q_by_name[f'qurater[{k}]'] = self.child_q[:, k]
        self.pair_delta = np.column_stack([
            np.abs(self.z_by_name[a] - self.z_by_name[b]) for a, b, _ in PAIR_SPECS
        ])
        self.deviation = {}
        for a, b, group in PAIR_SPECS:
            for scorer in (a, b):
                if scorer not in self.deviation:
                    others = [self.z_by_name[x] for x in CONSENSUS[group] if x != scorer]
                    self.deviation[scorer] = np.abs(
                        self.z_by_name[scorer] - np.median(np.column_stack(others), axis=1))
        self.pair_threshold = {p: np.full_like(self.pair_delta, np.nan) for p in (95, 99)}
        self.dev_threshold = {p: {x: np.full(self.n, np.nan) for x in SCORERS}
                              for p in (95, 99)}
        for d in DOMAINS:
            for b in np.unique(self.bins):
                cur = (self.domains == d) & (self.bins == b)
                rr = cur & self.is_a1
                info = {'n_A1': int(rr.sum()), 'n_all': int(cur.sum()),
                        'pair_thresholds': {}, 'scorer_deviation_thresholds': {}}
                for p in (95, 99):
                    for pair_idx, (a, c, _) in enumerate(PAIR_SPECS):
                        vals = self.pair_delta[rr, pair_idx]
                        vals = vals[np.isfinite(vals)]
                        if len(vals):
                            threshold = float(np.quantile(vals, p / 100))
                            self.pair_threshold[p][cur, pair_idx] = threshold
                            info['pair_thresholds'].setdefault(f'{a}~{c}', {})[f'P{p}'] = threshold
                    for scorer in SCORERS:
                        vals = self.deviation[scorer][rr]
                        vals = vals[np.isfinite(vals)]
                        if len(vals):
                            threshold = float(np.quantile(vals, p / 100))
                            self.dev_threshold[p][scorer][cur] = threshold
                            info['scorer_deviation_thresholds'].setdefault(scorer, {})[f'P{p}'] = threshold
                self.reference['A1_domain_length_reference'][f'{d}|{int(b)}'] = info

    def _main_set(self, coverage: float) -> np.ndarray:
        sorted_r = np.take_along_axis(self.r, self.order, axis=1)
        selected_count = np.sum(np.cumsum(sorted_r, axis=1) < coverage, axis=1) + 1
        selected = np.zeros((self.n, len(QUALITY)), bool)
        selected[np.arange(self.n)[:, None], self.order] = (
            np.arange(len(QUALITY))[None, :] < selected_count[:, None])
        return selected

    def _geom(self, local_weights: np.ndarray) -> np.ndarray:
        return (np.exp(np.sum(self.log_utility * local_weights, axis=1)) - EPS) / (1 - EPS)

    def evaluate(self, params: dict, detailed: bool = False) -> dict:
        high_threshold = np.array([self.j_thresholds[d][params['conflict_percentile']]
                                   for d in self.domains])
        high = self.J > high_threshold
        main = self._main_set(params['source_coverage'])

        def membership(name: str) -> np.ndarray:
            parent = 'qurater' if name.startswith('qurater[') else name
            return main[:, self.index[parent]]

        def high_signal(name: str) -> np.ndarray:
            z = self.z_by_name[name]
            return membership(name) & (z > self.A) & (self.q_by_name[name] > params['high_q'])

        def low_signal(name: str) -> np.ndarray:
            z = self.z_by_name[name]
            return membership(name) & (z < self.A) & (self.q_by_name[name] < params['low_q'])

        value_triggers = np.column_stack([high_signal(x) for x in VALUE])
        defect_triggers = np.column_stack([low_signal(x) for x in DEFECT])
        professional_triggers = np.column_stack([high_signal(x) for x in PROFESSIONAL])
        readability_triggers = np.column_stack([low_signal(x) for x in READABILITY])
        class_a = high & value_triggers.any(axis=1) & defect_triggers.any(axis=1)
        class_b = (high & ~class_a & np.isin(self.domains, ('arxiv', 'github', 'stackexchange'))
                   & professional_triggers.any(axis=1) & readability_triggers.any(axis=1))
        threshold = self.pair_threshold[params['pair_percentile']]
        pair_triggers = np.column_stack([
            (self.pair_delta[:, k] > threshold[:, k]) &
            (membership(a) | membership(b))
            for k, (a, b, _) in enumerate(PAIR_SPECS)
        ])
        class_c = high & ~class_a & ~class_b & pair_triggers.any(axis=1)
        class_d = high & ~class_a & ~class_b & ~class_c
        labels = np.full(self.n, 'none', dtype='<U4')
        for label, mask in (('A', class_a), ('B', class_b), ('C', class_c), ('D', class_d)):
            labels[mask] = label
        q_star = self.Q.copy()
        gate = np.ones((self.n, 3))
        low_q = params['low_q']
        for col, defect_col in ((0, 0), (1, 1)):
            severity = np.maximum(0, (low_q - self.q_by_name[DEFECT[defect_col]]) / low_q)
            gate[:, col] = np.where(defect_triggers[:, defect_col],
                                    1 - params['lambda_A'] * severity, 1)
        repeat_severity = np.maximum.reduce([
            np.where(defect_triggers[:, k],
                     np.maximum(0, (low_q - self.q_by_name[DEFECT[k]]) / low_q), 0)
            for k in (2, 3)
        ])
        gate[:, 2] = 1 - params['lambda_A'] * repeat_severity
        q_star[class_a] = self.Q[class_a] * np.prod(gate[class_a], axis=1)

        reliability = np.ones((self.n, len(SCORERS)))
        scorer_index = {x: k for k, x in enumerate(SCORERS)}
        pair_details = []
        for pair_idx, (a, b, _) in enumerate(PAIR_SPECS):
            rows = np.flatnonzero(class_c & pair_triggers[:, pair_idx])
            if not len(rows):
                continue
            ta = self.dev_threshold[params['pair_percentile']][a][rows]
            tb = self.dev_threshold[params['pair_percentile']][b][rows]
            ea = self.deviation[a][rows] / (ta + EPS)
            eb = self.deviation[b][rows] / (tb + EPS)
            if not np.isfinite(ea).all() or not np.isfinite(eb).all():
                raise ValueError(f'Nonfinite C consensus for {a}~{b}')
            abnormal_a, abnormal_b = ea > 1, eb > 1
            rho_a = np.where(abnormal_a, 1 / (1 + params['kappa_C'] * (ea - 1)),
                             np.where(~abnormal_b, params['rho_ambiguous'], 1))
            rho_b = np.where(abnormal_b, 1 / (1 + params['kappa_C'] * (eb - 1)),
                             np.where(~abnormal_a, params['rho_ambiguous'], 1))
            reliability[rows, scorer_index[a]] = np.minimum(
                reliability[rows, scorer_index[a]], rho_a)
            reliability[rows, scorer_index[b]] = np.minimum(
                reliability[rows, scorer_index[b]], rho_b)
            if detailed:
                pair_details.extend({
                    'sample_id': str(self.scored.id.iat[int(i)]),
                    'domain': str(self.domains[i]),
                    'length_bin': int(self.bins[i]),
                    'pair': f'{a}~{b}',
                    'difference': float(self.pair_delta[i, pair_idx]),
                    'threshold': float(threshold[i, pair_idx]),
                    'ratio': (float(self.pair_delta[i, pair_idx] / threshold[i, pair_idx])
                              if threshold[i, pair_idx] > 0 else float('inf')),
                    'scorer_a': a, 'scorer_b': b,
                    'deviation_a': float(self.deviation[a][i]),
                    'deviation_b': float(self.deviation[b][i]),
                    'deviation_ratio_a': float(ea[t]),
                    'deviation_ratio_b': float(eb[t]),
                    'reliability_a': float(rho_a[t]),
                    'reliability_b': float(rho_b[t]),
                } for t, i in enumerate(rows))
        parent_reliability = np.ones((self.n, len(QUALITY)))
        for scorer, k in scorer_index.items():
            parent = 'qurater' if scorer.startswith('qurater[') else scorer
            j = self.index[parent]
            parent_reliability[:, j] = np.minimum(parent_reliability[:, j], reliability[:, k])
        if class_c.any():
            adjusted = self.weights[None, :] * parent_reliability[class_c]
            adjusted /= adjusted.sum(axis=1, keepdims=True)
            q_star[class_c] = self._geom_for_rows(adjusted, class_c)
        if class_d.any():
            d_local = np.where(main[class_d],
                               self.weights[None, :] / (1 + params['kappa_D'] * self.r[class_d]),
                               self.weights[None, :])
            d_local /= d_local.sum(axis=1, keepdims=True)
            q_star[class_d] = self._geom_for_rows(d_local, class_d)
        result = {'labels': labels, 'Q_star': q_star, 'high': high,
                  'J_domain_threshold': high_threshold}
        if detailed:
            result.update({'main': main, 'value_triggers': value_triggers,
                           'defect_triggers': defect_triggers,
                           'professional_triggers': professional_triggers,
                           'readability_triggers': readability_triggers,
                           'pair_triggers': pair_triggers, 'pair_threshold': threshold,
                           'gate': gate, 'reliability': reliability,
                           'parent_reliability': parent_reliability,
                           'pair_details': pair_details})
        return result

    def _geom_for_rows(self, local_weights: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return (np.exp(np.sum(self.log_utility[mask] * local_weights, axis=1)) - EPS) / (1 - EPS)

    def save(self, result: dict) -> None:
        labels, main = result['labels'], result['main']
        table = self.scored[['id', 'domain', 'source_file', 'source_line', 'source_tag',
                             'length_bin', 'Q', 'Q_knowledge_education', 'Q_readability',
                             'Q_cleanliness', 'Q_structure', 'Q_target_adaptation']].copy()
        table['Q_star'] = result['Q_star']
        table['J'] = self.J
        table['J_domain_p95'] = result['J_domain_threshold']
        table['high_conflict'] = result['high']
        table['conflict_class'] = labels
        # Four JSON arrays share the same indicator order, descending in r.
        indicators, contributions, directions, percentiles = [], [], [], []
        source_rows = []
        for i in range(self.n):
            if not result['high'][i]:
                indicators.append('[]'); contributions.append('[]')
                directions.append('[]'); percentiles.append('[]')
                continue
            js = [int(j) for j in self.order[i] if main[i, j]]
            indicators.append(_json([QUALITY[j] for j in js]))
            contributions.append(_array_json(self.r[i, js]))
            directions.append(_array_json(self.s[i, js]))
            percentiles.append(_array_json(self.q[i, js]))
            for j in js:
                source_rows.append({
                    'sample_id': str(self.scored.id.iat[i]), 'domain': str(self.domains[i]),
                    'indicator': QUALITY[j], 'z': float(self.U[i, j]),
                    'weight': float(self.weights[j]), 'r': float(self.r[i, j]),
                    's': float(self.s[i, j]), 'q': float(self.q[i, j]),
                    'in_main_set': True,
                })
        table['main_conflict_indicators'] = indicators
        table['main_conflict_contributions'] = contributions
        table['main_conflict_directions'] = directions
        table['main_conflict_domain_percentiles'] = percentiles
        for field in ('A_high_value_triggers', 'A_hard_defect_triggers',
                      'B_high_professional_triggers', 'B_low_readability_triggers',
                      'C_suspected_scorer', 'C_scorer_reliability',
                      'C_child_scorer_reliability',
                      'D_downweighted_indicators', 'D_original_weights',
                      'D_adjusted_weights'):
            table[field] = '[]'
        for field in ('A_ad_gate', 'A_cleanliness_gate', 'A_repetition_gate',
                      'C_pair_difference', 'C_pair_threshold'):
            table[field] = np.nan
        table['B_source_domain'] = ''
        table['C_trigger_pair'] = ''
        a_rows = np.flatnonzero(labels == 'A')
        for i in a_rows:
            table.at[i, 'A_high_value_triggers'] = _json([
                x for k, x in enumerate(VALUE) if result['value_triggers'][i, k]])
            table.at[i, 'A_hard_defect_triggers'] = _json([
                x for k, x in enumerate(DEFECT) if result['defect_triggers'][i, k]])
        for k, field in enumerate(('A_ad_gate', 'A_cleanliness_gate', 'A_repetition_gate')):
            table.loc[a_rows, field] = result['gate'][a_rows, k]
        b_rows = np.flatnonzero(labels == 'B')
        table.loc[b_rows, 'B_source_domain'] = self.domains[b_rows]
        for i in b_rows:
            table.at[i, 'B_high_professional_triggers'] = _json([
                x for k, x in enumerate(PROFESSIONAL)
                if result['professional_triggers'][i, k]])
            table.at[i, 'B_low_readability_triggers'] = _json([
                x for k, x in enumerate(READABILITY)
                if result['readability_triggers'][i, k]])
        c_rows = np.flatnonzero(labels == 'C')
        threshold = result['pair_threshold']
        for i in c_rows:
            triggered = np.flatnonzero(result['pair_triggers'][i])
            ratios = np.divide(self.pair_delta[i, triggered], threshold[i, triggered],
                               out=np.full(len(triggered), np.inf),
                               where=threshold[i, triggered] > 0)
            k = int(triggered[np.argmax(ratios)])
            a, b, _ = PAIR_SPECS[k]
            table.at[i, 'C_trigger_pair'] = f'{a}~{b}'
            table.at[i, 'C_pair_difference'] = self.pair_delta[i, k]
            table.at[i, 'C_pair_threshold'] = threshold[i, k]
            factors = {x: float(result['reliability'][i, j]) for j, x in enumerate(SCORERS)
                       if result['reliability'][i, j] < 1}
            table.at[i, 'C_suspected_scorer'] = _json(list(factors))
            table.at[i, 'C_child_scorer_reliability'] = _json(factors)
            table.at[i, 'C_scorer_reliability'] = _json({
                x: float(result['parent_reliability'][i, j])
                for j, x in enumerate(QUALITY) if result['parent_reliability'][i, j] < 1
            })
        d_rows = np.flatnonzero(labels == 'D')
        for i in d_rows:
            js = [int(j) for j in self.order[i] if main[i, j]]
            adjusted = np.where(main[i], self.weights / (1 + self.r[i]), self.weights)
            adjusted /= adjusted.sum()
            table.at[i, 'D_downweighted_indicators'] = _json([QUALITY[j] for j in js])
            table.at[i, 'D_original_weights'] = _array_json(self.weights[js])
            table.at[i, 'D_adjusted_weights'] = _array_json(adjusted[js])
        output = outdir()
        table.to_parquet(output / 'intermediate/quality_conflict_resolved.parquet', index=False)
        pd.DataFrame(source_rows).to_parquet(
            output / 'intermediate/quality_conflict_sources.parquet', index=False)
        pd.DataFrame(result['pair_details']).to_parquet(
            output / 'intermediate/quality_conflict_pairs.parquet', index=False)
        domain_rows = []
        for d in DOMAINS:
            m = self.domains == d
            row = {'domain': d, 'n_documents': int(m.sum()),
                   'Q_mean': float(self.Q[m].mean()),
                   'Q_star_mean': float(result['Q_star'][m].mean()),
                   'Q_to_Qstar_mean_change': float((result['Q_star'][m] - self.Q[m]).mean()),
                   'conflict_rate': float(result['high'][m].mean()),
                   'high_conflict_count': int(result['high'][m].sum())}
            for c in 'ABCD':
                row[f'{c}_count'] = int(np.sum(m & (labels == c)))
                row[f'{c}_rate'] = float(np.mean(labels[m] == c))
            domain_rows.append(row)
        safe_csv(pd.DataFrame(domain_rows), output / 'tables/quality_conflict_domains.csv')
        class_rows = []
        n_high = int(result['high'].sum())
        for c in ('none', 'A', 'B', 'C', 'D'):
            m = labels == c
            class_rows.append({
                'conflict_class': c, 'n': int(m.sum()),
                'share_all': float(m.mean()),
                'share_high_conflict': float(m.sum() / n_high) if c != 'none' else 0.0,
                'Q_mean': float(self.Q[m].mean()) if m.any() else np.nan,
                'Q_star_mean': float(result['Q_star'][m].mean()) if m.any() else np.nan,
                'mean_change': float((result['Q_star'][m] - self.Q[m]).mean()) if m.any() else np.nan,
            })
        safe_csv(pd.DataFrame(class_rows), output / 'tables/quality_conflict_classes.csv')
        self.reference['n_documents'] = self.n
        self.reference['n_high_conflict'] = n_high
        self.reference['n_missing_C_reference'] = int(np.sum(
            result['high'] & np.isnan(result['pair_threshold']).all(axis=1)))
        dumpjson(self.reference, output / 'models/quality_conflict_reference.json')

    def sensitivity(self, baseline: dict) -> None:
        variations = {
            'conflict_percentile': (90, 95),
            'source_coverage': (0.70, 0.80, 0.90),
            'high_q': (0.85, 0.90, 0.95),
            'low_q': (0.05, 0.10, 0.15),
            'pair_percentile': (95, 99),
            'lambda_A': (0.10, 0.20, 0.30),
            'kappa_C': (0.5, 1.0, 2.0),
            'rho_ambiguous': (0.5, 0.75, 0.9),
            'kappa_D': (0.5, 1.0, 2.0),
        }
        rows = []
        for parameter, values in variations.items():
            for value in values:
                if value == DEFAULT[parameter]:
                    continue
                params = DEFAULT | {parameter: value}
                result = self.evaluate(params)
                labels = result['labels']
                rows.append({
                    'parameter': parameter, 'baseline_value': DEFAULT[parameter],
                    'tested_value': value, 'n_high_conflict': int(result['high'].sum()),
                    **{f'n_{c}': int(np.sum(labels == c)) for c in 'ABCD'},
                    'n_changed_class': int(np.sum(labels != baseline['labels'])),
                    'Q_star_mean': float(result['Q_star'].mean()),
                    'mean_Q_star_minus_Q': float((result['Q_star'] - self.Q).mean()),
                    'mean_abs_change_from_baseline_Q_star': float(
                        np.mean(np.abs(result['Q_star'] - baseline['Q_star']))),
                })
        safe_csv(pd.DataFrame(rows), outdir() / 'tables/quality_conflict_sensitivity.csv')


def resolve_quality_conflicts() -> None:
    """读取已验证的 A1/A2/A3 质量结果，另写冲突模块产物。"""
    root = outdir()
    scored = pd.read_parquet(root / 'intermediate/quality_scored_unique.parquet')
    utilities = pd.read_parquet(root / 'intermediate/quality_utilities_imputed.parquet')
    raw = pd.read_parquet(root / 'intermediate/quality_unique_documents_raw.parquet',
                          columns=['id', 'qurater'])
    fit = json.loads((root / 'models/quality_reference_fit.json').read_text(encoding='utf-8'))
    resolver = ConflictResolver(scored, utilities, raw, fit)
    result = resolver.evaluate(DEFAULT, detailed=True)
    resolver.save(result)
    resolver.sensitivity(result)
    logging.info('Conflict resolution: n=%s high=%s A=%s B=%s C=%s D=%s',
                 resolver.n, int(result['high'].sum()),
                 *(int(np.sum(result['labels'] == c)) for c in 'ABCD'))
