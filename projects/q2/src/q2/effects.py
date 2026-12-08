from __future__ import annotations
import json
import numpy as np
import pandas as pd
from . import runtime as rt
import itertools
from .hull import HULL_TOL, changed, hull_membership
from .joint_model import MAIN_SCENARIO, JointModel


def run_derivative_checks(model: JointModel):
    """Check analytic derivatives in original N/D units against central differences."""
    p = model.bridge.pref
    rows = []
    for n, d, q in [(0.1, 10, 0.2), (1, 100, 0.6), (10, 300, 0.8), (100, 1000, 0.4)]:
        N, D = n * 1e9, d * 1e9
        analytic = model.marginals(N, D, q, p, MAIN_SCENARIO)
        for variable, value, key in [('N', N, 'dL_dN'), ('D', D, 'dL_dD'), ('Q', q, 'dL_dQ')]:
            h = value * 1e-5 if variable != 'Q' else 1e-5
            args_plus = {'N': N, 'D': D, 'Q': q}
            args_minus = args_plus.copy()
            args_plus[variable] += h
            args_minus[variable] -= h
            plus = float(model.predict_joint(args_plus['N'], args_plus['D'], args_plus['Q'], p, MAIN_SCENARIO))
            minus = float(model.predict_joint(args_minus['N'], args_minus['D'], args_minus['Q'], p, MAIN_SCENARIO))
            numeric = (plus - minus) / (2 * h)
            relative_error = abs(numeric - analytic[key]) / max(abs(analytic[key]), 1e-30)
            rows.append(dict(N_B=n, D_B=d, Q_A=q, variable=variable,
                             analytic=analytic[key], central_difference=numeric,
                             relative_error=relative_error, passed=relative_error < 1e-7))
    checks = pd.DataFrame(rows)
    checks.to_csv(rt.OUT / 'audit' / 'effect_derivative_checks.csv', index=False)
    if not checks.passed.all():
        raise AssertionError('N/D/Q analytic derivative and finite difference disagree')
    b = model.bridge
    if not np.isclose(np.exp(b.r(p)), 1, atol=1e-12):
        raise AssertionError('M(p_ref) != 1')
    q0 = b.q0(p)
    expected = float(model.predict_reference(1e9, 1e11))
    actual = float(model.predict_joint(1e9, 1e11, q0, p, MAIN_SCENARIO))
    if not np.isclose(actual, expected, atol=1e-12):
        raise AssertionError('L*(p_ref,Q0) != L0')
    return checks

def run_marginals_equivalence(model: JointModel):
    b = model.bridge
    p = b.pref
    s = MAIN_SCENARIO
    rows = []
    eq = []
    for n, d, q in itertools.product([0.1, 1, 10, 100], [10, 100, 300, 1000], [0.2, 0.4, 0.6, 0.8]):
        N = n * 1000000000.0
        D = d * 1000000000.0
        m = model.marginals(N, D, q, p, s)
        rows.append(dict(N_B=n, D_B=d, Q_A=q, recipe='p_ref', scenario='xi1_lambda1_neutral', **m))
        for delta in [0.05, 0.1, 0.2]:
            if q + delta <= 1:
                item = model.equivalent_N(N, D, q, delta, p, s)
                if item['status'] == 'finite':
                    lhs = float(model.predict_joint(N, D, q + delta, p, s))
                    rhs = float(model.predict_joint(N * item['N_eq_over_N'], D, q, p, s))
                    if not np.isclose(lhs, rhs, atol=1e-10):
                        raise AssertionError('quality-size finite equivalence fails forward check')
                eq.append(dict(N_B=n, D_B=d, Q_A=q, delta=delta, recipe='p_ref', scenario='xi1_lambda1_neutral', **item))
    for index in [int(b.train.iloc[i]['index']) for i in [0, len(b.train) // 2, len(b.train) - 1]]:
        p2 = b.train.loc[b.train['index'].eq(index), [f'p_{x}' for x in b.names]].iloc[0].to_numpy(float)
        for q in [0.4, 0.6]:
            item = model.equivalent_N(1000000000.0, 100000000000.0, q, 0.1, p2, s)
            eq.append(dict(N_B=1, D_B=100, Q_A=q, delta=0.1, recipe=f'A4_index_{index}', scenario='xi1_lambda1_neutral', **item))
    z = pd.DataFrame(rows)
    z.to_csv(rt.OUT / 'tables' / 'marginal_effects.csv', index=False)
    z[['N_B', 'D_B', 'Q_A', 'recipe', 'scenario', 'elasticity_N', 'elasticity_D', 'elasticity_Q', 'reducible_elasticity_N', 'reducible_elasticity_D', 'reducible_elasticity_Q']].to_csv(rt.OUT / 'tables' / 'elasticities.csv', index=False)
    pd.DataFrame(eq).to_csv(rt.OUT / 'tables' / 'quality_size_equivalence.csv', index=False)

def _base_recipes(model):
    b = model.bridge
    f = np.array([b.F(p) for p in b.train_p])
    positions = np.argsort(f)[[0, len(f) // 2, -1]].tolist()
    ix85 = np.flatnonzero(b.train['index'].to_numpy() == 85)
    if len(ix85):
        positions.append(int(ix85[0]))
    selected = [('p_ref', b.pref, None)]
    for pos in dict.fromkeys(positions):
        selected.append((f"A4_index_{int(b.train.iloc[pos]['index'])}", b.train_p[pos], int(b.train.iloc[pos]['index'])))
    return selected

def run_substitution(model: JointModel):
    b = model.bridge
    vertices = b.train_p
    names = b.names
    N = 1000000000.0
    D = 100000000000.0
    s = MAIN_SCENARIO
    endpoint = []
    effects = []
    cache = {}

    def status(p):
        key = tuple(np.round(p, 12))
        if key not in cache:
            cache[key] = hull_membership(p, vertices)
        return cache[key]
    for base_label, p, index in _base_recipes(model):
        qa_fixed = b.q0(p) + 0.1
        if qa_fixed > 1:
            continue
        base_hull = status(p)
        base_fixed = float(model.predict_joint(N, D, qa_fixed, p, s))
        base_natural = float(model.predict_joint(N, D, b.q0(p), p, s))
        for delta in [0.005, 0.01, 0.02]:
            for i, j in itertools.permutations(range(17), 2):
                endpoint_p = changed(p, i, j, delta)
                if endpoint_p is None:
                    endpoint.append(dict(base=base_label, index=index, destination_i=names[i], source_j=names[j], delta=delta, donor_feasible=False, base_in_hull=base_hull['in_hull'], endpoint_in_hull=np.nan, in_hull=np.nan, status='donor_insufficient', hull_check_tolerance=HULL_TOL))
                    continue
                h = status(endpoint_p)
                supported = bool(base_hull['in_hull'] is True and h['in_hull'] is True) if h['in_hull'] is not None and base_hull['in_hull'] is not None else None
                endpoint.append(dict(base=base_label, index=index, destination_i=names[i], source_j=names[j], delta=delta, donor_feasible=True, base_in_hull=base_hull['in_hull'], endpoint_in_hull=h['in_hull'], in_hull=supported, status=h['status'], max_residual=h['max_residual'], vertex_count=h['vertex_count'], hull_check_tolerance=HULL_TOL))
                for path in ['fixed_Q_A', 'natural_Q_A_equals_Q0']:
                    qa = qa_fixed if path == 'fixed_Q_A' else b.q0(endpoint_p)
                    y = float(model.predict_joint(N, D, qa, endpoint_p, s))
                    effects.append(dict(base=base_label, index=index, destination_i=names[i], source_j=names[j], delta=delta, path=path, effect=y - (base_fixed if path == 'fixed_Q_A' else base_natural), base_in_hull=base_hull['in_hull'], endpoint_in_hull=h['in_hull'], in_hull=supported, hull_status=h['status'], N_B=1, D_B=100, qa_fixed=qa_fixed))
    ep = pd.DataFrame(endpoint)
    ep.to_parquet(rt.OUT / 'intermediate' / 'substitution_endpoint_hull.parquet', index=False)
    endpoint_support = []
    for (base, delta), x in ep.groupby(['base', 'delta'], sort=False):
        endpoint_support.append(dict(base=base, delta=delta, n_candidates=len(x),
                                     n_donor_feasible=int(x.donor_feasible.sum()),
                                     n_in_hull=int(x.in_hull.eq(True).sum()),
                                     n_out_of_hull=int(x.in_hull.eq(False).sum()),
                                     n_solver_uncertain=int((x.donor_feasible & x.in_hull.isna()).sum()),
                                     n_donor_insufficient=int((~x.donor_feasible).sum())))
    pd.DataFrame(endpoint_support).to_csv(rt.OUT / 'tables' / 'endpoint_support_by_delta.csv', index=False)
    ef = pd.DataFrame(effects)
    ef.to_parquet(rt.OUT / 'intermediate' / 'substitution_endpoint_effects.parquet', index=False)
    stable = []
    for (base, i, j, path), x in ef.groupby(['base', 'destination_i', 'source_j', 'path'], sort=False):
        supported = x[x.in_hull.eq(True)]
        signs = np.sign(supported.effect.to_numpy(float))
        stable.append(dict(base=base, destination_i=i, source_j=j, path=path,
                           n_supported_deltas=supported.delta.nunique(),
                           all_three_deltas_supported=supported.delta.nunique() == 3,
                           same_sign_all_supported=bool(len(signs) > 0 and np.all(signs == signs[0])),
                           stable_all_three=bool(len(signs) == 3 and np.all(signs == signs[0]))))
    pd.DataFrame(stable).to_csv(rt.OUT / 'tables' / 'substitution_sign_stability.csv', index=False)
    group = []
    for keys, x in ef.groupby(['destination_i', 'source_j', 'delta', 'path'], sort=False):
        for subset, mask in [('in_hull', x.in_hull.eq(True)), ('out_of_hull', x.in_hull.eq(False)), ('all_feasible', x.in_hull.notna())]:
            y = x.loc[mask, 'effect']
            group.append(dict(destination_i=keys[0], source_j=keys[1], delta=keys[2], path=keys[3], support_subset=subset, support_n=len(y), mean_loss_change=float(y.mean()) if len(y) else np.nan, n_in_hull=int(x.in_hull.eq(True).sum()), n_out_of_hull=int(x.in_hull.eq(False).sum()), n_solver_uncertain=int(x.in_hull.isna().sum())))
    pd.DataFrame(group).to_csv(rt.OUT / 'tables' / 'domain_substitution.csv', index=False)
    pd.DataFrame(group).groupby(['delta', 'path', 'support_subset'], as_index=False).agg(n_pairs_with_support=('support_n', lambda y: int((y > 0).sum())), total_supported_endpoints=('support_n', 'sum')).to_csv(rt.OUT / 'tables' / 'support_summary.csv', index=False)
    return ef

def run_complementarity(model: JointModel):
    b = model.bridge
    names = b.names
    k = names.index('pile_cc')
    p = b.pref
    s = MAIN_SCENARIO
    N = 1000000000.0
    D = 100000000000.0
    qa_fixed = b.q0(p) + 0.1
    vertices = b.train_p
    rows = []
    corners = []
    for delta in [0.005, 0.01, 0.02]:
        for i, j in itertools.combinations([x for x in range(17) if x != k], 2):
            p_i = changed(p, i, k, delta)
            p_j = changed(p, j, k, delta)
            p_ij = None if p[k] < 2 * delta else changed(p_i, j, k, delta)
            pts = [p, p_i, p_j, p_ij]
            checks = [hull_membership(x, vertices) if x is not None else dict(in_hull=False, status='donor_insufficient') for x in pts]
            all_feasible = all((x is not None for x in pts))
            all_hull = all((c['in_hull'] is True for c in checks))
            for corner, x, c in zip(['base', 'i', 'j', 'ij'], pts, checks):
                corners.append(dict(delta=delta, recipient_i=names[i], recipient_j=names[j], donor='pile_cc', corner=corner, in_hull=c['in_hull'], status=c['status'], hull_check_tolerance=HULL_TOL))
            for path in ['fixed_Q_A', 'natural_Q_A_equals_Q0']:
                if all_feasible:
                    losses = [float(model.predict_joint(N, D, qa_fixed if path == 'fixed_Q_A' else b.q0(x), x, s)) for x in pts]
                    interaction = losses[3] - losses[1] - losses[2] + losses[0]
                else:
                    interaction = np.nan
                rows.append(dict(delta=delta, recipient_i=names[i], recipient_j=names[j], donor='pile_cc', path=path, four_corner_interaction=interaction, all_corners_feasible=all_feasible, all_corners_in_hull=all_hull if all_feasible else False, supported_effect=interaction if all_hull else np.nan, interpretation='negative=additional_joint_loss_reduction; positive=diminishing_returns'))
    pd.DataFrame(corners).to_parquet(rt.OUT / 'intermediate' / 'complementarity_corner_hull.parquet', index=False)
    result = pd.DataFrame(rows)
    result.to_csv(rt.OUT / 'tables' / 'domain_complementarity.csv', index=False)
    result.groupby(['delta', 'path'], as_index=False).agg(
        n_pairs=('recipient_i', 'size'), n_feasible=('all_corners_feasible', 'sum'),
        n_all_corners_in_hull=('all_corners_in_hull', 'sum')).to_csv(
            rt.OUT / 'tables' / 'complementarity_support_summary.csv', index=False)


def run_donor_sensitivity(model: JointModel):
    """Additional high-share donors; never replace the pile_cc main definition."""
    b = model.bridge
    p = b.pref
    names = b.names
    vertices = b.train_p
    donor_indices = [int(i) for i in np.argsort(-p) if names[int(i)] != 'pile_cc' and p[int(i)] >= 0.04][:2]
    rows, corners = [], []
    cache = {}

    def status(x):
        key = tuple(np.round(x, 12))
        if key not in cache:
            cache[key] = hull_membership(x, vertices)
        return cache[key]

    for k in donor_indices:
        for delta in [0.005, 0.01, 0.02]:
            for i, j in itertools.combinations([x for x in range(17) if x != k], 2):
                p_i = changed(p, i, k, delta)
                p_j = changed(p, j, k, delta)
                p_ij = None if p[k] < 2 * delta else changed(p_i, j, k, delta)
                pts = [p, p_i, p_j, p_ij]
                checks = [status(x) if x is not None else dict(in_hull=False, status='donor_insufficient') for x in pts]
                feasible = all(x is not None for x in pts)
                supported = feasible and all(c['in_hull'] is True for c in checks)
                for corner, check in zip(['base', 'i', 'j', 'ij'], checks):
                    corners.append(dict(delta=delta, recipient_i=names[i], recipient_j=names[j], donor=names[k],
                                        corner=corner, in_hull=check['in_hull'], status=check['status'], hull_check_tolerance=HULL_TOL))
                for path in ['fixed_Q_A', 'natural_Q_A_equals_Q0']:
                    if feasible:
                        qa_fixed = b.q0(p) + 0.1
                        losses = [float(model.predict_joint(1e9, 1e11,
                                  qa_fixed if path == 'fixed_Q_A' else b.q0(x), x, MAIN_SCENARIO)) for x in pts]
                        effect = losses[3] - losses[1] - losses[2] + losses[0]
                    else:
                        effect = np.nan
                    rows.append(dict(delta=delta, recipient_i=names[i], recipient_j=names[j], donor=names[k],
                                     path=path, four_corner_interaction=effect, all_corners_feasible=feasible,
                                     all_corners_in_hull=supported, supported_effect=effect if supported else np.nan,
                                     analysis='donor_sensitivity'))
    sensitivity = pd.DataFrame(rows)
    sensitivity.to_csv(rt.OUT / 'tables' / 'domain_complementarity_donor_sensitivity.csv', index=False)
    pd.DataFrame(corners).to_parquet(rt.OUT / 'intermediate' / 'donor_sensitivity_corner_hull.parquet', index=False)
    main = pd.read_csv(rt.OUT / 'tables' / 'domain_complementarity.csv')
    join = main.merge(sensitivity, on=['delta', 'recipient_i', 'recipient_j', 'path'], suffixes=('_pile_cc', '_other'))
    both = join.all_corners_in_hull_pile_cc & join.all_corners_in_hull_other
    join['both_supported'] = both
    join['same_sign'] = np.where(both, np.sign(join.supported_effect_pile_cc) == np.sign(join.supported_effect_other), np.nan)
    join[['delta', 'recipient_i', 'recipient_j', 'path', 'donor_other', 'both_supported', 'same_sign',
          'supported_effect_pile_cc', 'supported_effect_other']].to_csv(
              rt.OUT / 'tables' / 'donor_sensitivity_sign_stability.csv', index=False)
    return sensitivity
