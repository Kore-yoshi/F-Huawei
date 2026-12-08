from __future__ import annotations
import json
import numpy as np
import pandas as pd
from . import runtime as rt
from .joint_model import JointModel

def run_bridge(model: JointModel):
    b = model.bridge
    pref = b.pref
    N = 1000000000.0
    D = 100000000000.0
    order = np.argsort([b.F(p) for p in b.train_p])
    pos = int(order[0])
    p_alt = b.train_p[pos]
    alt_index = int(b.train.iloc[pos]['index'])
    recipes = [('p_ref', None, pref), (f'A4_low_F_index_{alt_index}', alt_index, p_alt)]
    rows = []
    mappings = ['neutral', 'unknown_zero', 'unknown_one', 'unknown_domain_min', 'unknown_domain_max', 'bias_direct_minus_05', 'bias_direct_plus_05', 'bias_near_minus_05', 'bias_near_plus_05', 'bias_near_minus_10', 'bias_near_plus_10']
    scenarios = []
    for xi in [0.5, 1, 2]:
        scenarios.append((f'xi_{xi}', xi, 1, 'neutral', 'quality_scale'))
    for lam in [0, 0.5, 1, -1]:
        scenarios.append((f'lambda_{lam}', 1, lam, 'neutral', 'transport' if lam >= 0 else 'reversal_stress'))
    for mapping in mappings:
        scenarios.append((f'mapping_{mapping}', 1, 1, mapping, 'unknown_quality' if mapping.startswith('unknown') else 'mapping_bias'))
    for recipe_name, recipe_index, p in recipes:
        qbase = b.q0(p)
        for name, xi, lam, mapping, axis in scenarios:
            s = {'xi': xi, 'transport_lambda': lam, 'mapping': mapping}
            q0 = b.q0(p, mapping)
            qa = qbase + 0.1
            rows.append(dict(recipe=recipe_name, recipe_index=recipe_index, scenario=name, axis=axis, xi=xi, transport_lambda=lam, mapping=mapping, N_params=N, D_tokens=D, Q_A=qa, Q0_recipe=q0, F_ref=b.fref, F_recipe=b.F(p), predicted_loss=float(model.predict_joint(N, D, qa, p, s)), estimated_xi=False, estimated_transport_lambda=False, estimated_unknown_quality=False))
    z = pd.DataFrame(rows)
    z.to_parquet(rt.OUT / 'intermediate' / 'scenario_grid.parquet', index=False)
    z.to_csv(rt.OUT / 'tables' / 'bridge_scenario_grid.csv', index=False)
    pd.DataFrame([{'domain': name, 'mapping_type': row.mapping_type, 'quality_domain': row.quality_domain, 'Q_point_assumed': row.Q_point_assumed, 'neutral_scenario_value': b.quality_vector('neutral')[i], 'main_value_is_unknown': bool(pd.isna(row.Q_point_assumed))} for i, (name, row) in enumerate(b.mapping.iterrows())]).to_csv(rt.OUT / 'tables' / 'bridge_mapping_scenarios.csv', index=False)
    return z
