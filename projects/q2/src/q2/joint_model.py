from __future__ import annotations
import json
import numpy as np
import pandas as pd
from . import runtime as rt
from .baseline_model import Baseline
from .bridge_model import Q1Bridge

class JointModel:

    def __init__(self, base: Baseline, quality_kappa: float, bridge: Q1Bridge):
        if not 0 <= quality_kappa <= 10:
            raise ValueError('quality_kappa out of bounds')
        self.base = base
        self.quality_kappa = float(quality_kappa)
        self.bridge = bridge

    def H(self, q):
        return 1 + self.quality_kappa * (1 - np.asarray(q, float))

    def predict_reference(self, N, D):
        return self.base.predict_reference(N, D)

    def predict_native_quality(self, N, D, Q_B):
        q = np.asarray(Q_B, float)
        if np.any(~np.isfinite(q)) or np.any((q < 0) | (q > 1)):
            raise ValueError('Q_B must be in [0,1]')
        u, v = self.base.terms(N, D)
        return self.base.E + (u + v) * self.H(q)

    def predict_joint(self, N, D, Q_A, recipe, scenario: dict):
        if scenario is None or not {'xi', 'transport_lambda', 'mapping'} <= set(scenario):
            raise ValueError('explicit scenario with xi, transport_lambda, mapping required')
        q = np.asarray(Q_A, float)
        if np.any(~np.isfinite(q)) or np.any((q < 0) | (q > 1)):
            raise ValueError('Q_A must be in [0,1]')
        xi = float(scenario['xi'])
        lam = float(scenario['transport_lambda'])
        if xi <= 0:
            raise ValueError('xi must be positive')
        p = self.bridge.recipe(recipe)
        q0 = self.bridge.q0(p, scenario['mapping'])
        u, v = self.base.terms(N, D)
        m = np.exp(lam * self.bridge.r(p))
        return self.base.E + self.H(q ** xi) / self.H(q0 ** xi) * (u + v * m)

    def marginals(self, N, D, Q_A, recipe, scenario):
        p = self.bridge.recipe(recipe)
        xi = float(scenario['xi'])
        lam = float(scenario['transport_lambda'])
        q = float(Q_A)
        q0 = self.bridge.q0(p, scenario['mapping'])
        if not 0 < q <= 1 or xi <= 0:
            raise ValueError('marginal Q requires 0<Q<=1')
        u, v0 = self.base.terms(N, D)
        u = float(u)
        v = float(v0) * np.exp(lam * self.bridge.r(p))
        h0 = float(self.H(q0 ** xi))
        r = float(self.H(q ** xi)) / h0
        loss = float(self.base.E + r * (u + v))
        dn = -r * self.base.alpha * u / N
        dd = -r * self.base.beta * v / D
        dq = -self.quality_kappa * xi * q ** (xi - 1) * (u + v) / h0
        return dict(loss=loss, dL_dN=dn, dL_dD=dd, dL_dQ=dq, elasticity_N=-dn * N / loss, elasticity_D=-dd * D / loss, elasticity_Q=-dq * q / loss, reducible_elasticity_N=-dn * N / (loss - self.base.E), reducible_elasticity_D=-dd * D / (loss - self.base.E), reducible_elasticity_Q=-dq * q / (loss - self.base.E))

    def recipe_gradient(self, N, D, Q_A, recipe, scenario, natural=False):
        p = self.bridge.recipe(recipe)
        xi = float(scenario['xi'])
        lam = float(scenario['transport_lambda'])
        qv = self.bridge.quality_vector(scenario['mapping'])
        q0 = float(p @ qv)
        f = self.bridge.F(p)
        grad_r = self.bridge.gradF(p) / f
        u, v0 = self.base.terms(N, D)
        v = float(v0) * np.exp(lam * self.bridge.r(p))
        s = float(u) + v
        if natural:
            return v * lam * grad_r
        q = float(Q_A)
        r = float(self.H(q ** xi)) / float(self.H(q0 ** xi))
        if q0 == 0 and xi < 1:
            raise ValueError('Q0=0 with xi<1 is nondifferentiable')
        c = self.quality_kappa * xi * q0 ** (xi - 1) / float(self.H(q0 ** xi)) if q0 > 0 else self.quality_kappa if xi == 1 else 0
        return r * (v * lam * grad_r + s * c * qv)

    def equivalent_N(self, N, D, Q_A, delta, recipe, scenario, tol=1e-12):
        q = float(Q_A)
        if not 0 < q < q + delta <= 1:
            raise ValueError('need 0<Q<Q+delta<=1')
        p = self.bridge.recipe(recipe)
        xi = float(scenario['xi'])
        lam = float(scenario['transport_lambda'])
        u, v0 = self.base.terms(N, D)
        u = float(u)
        v = float(v0) * np.exp(lam * self.bridge.r(p))
        t = float(self.H((q + delta) ** xi) / self.H(q ** xi))
        b = t - (1 - t) * v / u
        status = 'finite' if b > tol else 'infinite' if abs(b) <= tol else 'unreachable'
        return dict(status=status, b=b, t=t, N_eq_over_N=float(b ** (-1 / self.base.alpha)) if status == 'finite' else np.nan)
MAIN_SCENARIO = {'xi': 1.0, 'transport_lambda': 1.0, 'mapping': 'neutral'}
