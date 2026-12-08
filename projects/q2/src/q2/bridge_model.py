from __future__ import annotations
import json
import numpy as np
import pandas as pd
from . import runtime as rt
from .common import sha256

class Q1Bridge:

    def __init__(self):
        from .preflight import check_q1_contract
        check_q1_contract()
        path = rt.Q1 / 'models/q2_named_interface.json'
        self.interface = json.loads(path.read_text(encoding='utf8'))
        x = self.interface
        self.names = list(x['input_domains'])
        self.targets = list(x['targets'])
        self.pref = np.asarray(x['pref'], float)
        self.tau = float(x['tau'])
        self.beta = np.asarray(x['beta'], float).mean(axis=1)
        self.a = np.asarray(x['a'], float).mean(axis=1)
        self.gamma = np.asarray(x['gamma'], float).mean(axis=2)
        self.beta_full = np.asarray(x['beta'], float)
        self.a_full = np.asarray(x['a'], float)
        self.gamma_full = np.asarray(x['gamma'], float)
        self.sha256 = sha256(path)
        assert self.beta_full.shape == (17, 13) and self.gamma_full.shape == (17, 17, 13)
        assert np.isclose(self.pref.sum(), 1, atol=1e-09)
        self.fref = self.F(self.pref)
        mapping = pd.read_csv(rt.Q1 / 'tables/mapping_assumptions.csv')
        assert mapping.mixture_domain.is_unique and set(mapping.mixture_domain) == set(self.names)
        mapping = mapping.set_index('mixture_domain').reindex(self.names)
        assert mapping.index.tolist() == self.names
        self.mapping = mapping
        self.quality_domains = pd.read_csv(rt.Q1 / 'tables/quality_domains.csv').query("stratum == 'joint_unique'")
        self.neutral = float(self.quality_domains.Q_mean.mean())
        self.train = pd.read_parquet(rt.Q1 / 'intermediate/paired_train_1m.parquet')
        self.train_p = self.train[[f'p_{n}' for n in self.names]].to_numpy(float)

    def recipe(self, p):
        if isinstance(p, (pd.Series, dict)):
            keys = p.index if isinstance(p, pd.Series) else p.keys()
            if set(keys) != set(self.names):
                raise ValueError('recipe names must match all 17 Q1 domains')
            p = np.array([p[n] for n in self.names], float)
        p = np.asarray(p, float)
        if p.shape != (17,) or not np.isfinite(p).all() or (p < 0).any() or (not np.isclose(p.sum(), 1, atol=1e-08)):
            raise ValueError('recipe must be a closed 17-domain simplex vector')
        return p

    def F(self, p, beta=None, a=None, gamma=None):
        p = self.recipe(p)
        be = self.beta if beta is None else np.asarray(beta).mean(axis=-1)
        aa = self.a if a is None else np.asarray(a).mean(axis=-1)
        ga = self.gamma if gamma is None else np.asarray(gamma).mean(axis=-1)
        f = float(p @ be + np.log1p(p / self.tau) @ aa + np.einsum('i,ij,j->', p, np.triu(ga, 1), p))
        if not np.isfinite(f) or f <= 0:
            raise ValueError('Q1 macro response F_A nonpositive or invalid; outside model domain')
        return f

    def gradF(self, p):
        p = self.recipe(p)
        upper = np.triu(self.gamma, 1)
        return self.beta + self.a / (self.tau + p) + (upper + upper.T) @ p

    def r(self, p):
        return float(np.log(self.F(p) / self.fref))

    def quality_vector(self, scenario: str='neutral', reference_means: dict | None=None):
        m = self.mapping
        q = m.Q_point_assumed.to_numpy(float).copy()
        known = np.isfinite(q)
        if reference_means is not None:
            for i, domain in enumerate(m.quality_domain):
                if known[i]:
                    q[i] = reference_means[domain]
        neutral = self.neutral if reference_means is None else float(np.mean(list(reference_means.values())))
        if scenario == 'neutral':
            q[~known] = neutral
        elif scenario == 'unknown_zero':
            q[~known] = 0
        elif scenario == 'unknown_one':
            q[~known] = 1
        elif scenario == 'unknown_domain_min':
            q[~known] = float(self.quality_domains.Q_mean.min()) if reference_means is None else min(reference_means.values())
        elif scenario == 'unknown_domain_max':
            q[~known] = float(self.quality_domains.Q_mean.max()) if reference_means is None else max(reference_means.values())
        elif scenario.startswith('bias_'):
            q[~known] = neutral
            bias = {'bias_direct_minus_05': (-0.05, 0), 'bias_direct_plus_05': (0.05, 0), 'bias_near_minus_05': (0, -0.05), 'bias_near_plus_05': (0, 0.05), 'bias_near_minus_10': (0, -0.1), 'bias_near_plus_10': (0, 0.1)}.get(scenario)
            if bias is None:
                raise ValueError('unknown scenario')
            q[m.mapping_type.eq('direct').to_numpy()] += bias[0]
            q[m.mapping_type.eq('near_direct').to_numpy()] += bias[1]
        else:
            raise ValueError('unknown quality scenario')
        if (q < 0).any() or (q > 1).any():
            raise ValueError('scenario quality out of [0,1]')
        return q

    def q0(self, p, scenario='neutral'):
        return float(self.recipe(p) @ self.quality_vector(scenario))
