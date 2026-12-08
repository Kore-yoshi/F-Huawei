from __future__ import annotations
import json
import numpy as np
import pandas as pd
from . import runtime as rt
from dataclasses import dataclass

@dataclass(frozen=True)
class Baseline:
    E: float
    A: float
    B: float
    alpha: float
    beta: float

    def terms(self, N, D):
        N, D = (np.asarray(N, float), np.asarray(D, float))
        if np.any(~np.isfinite(N)) or np.any(~np.isfinite(D)) or np.any(N <= 0) or np.any(D <= 0):
            raise ValueError('N and D must be finite positive original counts')
        return (self.A * (N / 1000000000.0) ** (-self.alpha), self.B * (D / 100000000000.0) ** (-self.beta))

    def predict_reference(self, N, D):
        u, v = self.terms(N, D)
        return self.E + u + v
