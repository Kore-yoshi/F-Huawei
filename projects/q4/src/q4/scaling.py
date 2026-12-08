"""Frozen Q2 scaling parameters and the Q4 log-reducible-loss coordinate."""
from __future__ import annotations
import hashlib
import json
import platform
import sys
from pathlib import Path
import numpy as np
import pandas as pd


from .settings import Q2

def frozen_parameters() -> dict:
    obj = json.loads((Q2 / "models/q3_named_interface.json").read_text(encoding="utf-8"))
    pars = obj.get("parameters") or obj.get("baseline_parameters")
    if not isinstance(pars, dict) or not all(k in pars for k in ("E", "A", "B", "alpha", "beta")):
        raise ValueError("Q2 frozen five-parameter interface missing or changed")
    if obj.get("N_scale") != 1e9 or obj.get("D_scale") != 1e11:
        raise ValueError("Q2 N/D scale mismatch")
    return {k: float(pars[k]) for k in ("E", "A", "B", "alpha", "beta")}


def lscale(N: np.ndarray | float, D: np.ndarray | float, pars: dict) -> np.ndarray:
    N, D = np.broadcast_arrays(np.asarray(N, float), np.asarray(D, float))
    if np.any(~np.isfinite(N)) or np.any(~np.isfinite(D)) or np.any(N <= 0) or np.any(D <= 0):
        raise ValueError("positive original N and cumulative D required")
    return pars["E"] + pars["A"] * (N / 1e9) ** (-pars["alpha"]) + pars["B"] * (D / 1e11) ** (-pars["beta"])


def scale_coordinate(N: np.ndarray | float, D: np.ndarray | float,
                     pars: dict, c_ref: float = 1.) -> np.ndarray:
    """Logarithm of the pure-scale reducible loss, evaluated without L-E cancellation."""
    N, D = np.broadcast_arrays(np.asarray(N, float), np.asarray(D, float))
    if (np.any(~np.isfinite(N)) or np.any(~np.isfinite(D))
            or np.any(N <= 0) or np.any(D <= 0) or not np.isfinite(c_ref)
            or c_ref <= 0):
        raise ValueError("positive finite N, D and c_ref required")
    reducible = (pars["A"] * (N / 1e9) ** (-pars["alpha"])
                 + pars["B"] * (D / 1e11) ** (-pars["beta"]))
    if np.any(~np.isfinite(reducible)) or np.any(reducible <= 0):
        raise ValueError("Q2 reducible loss must be positive and finite")
    return -np.log(reducible / c_ref)


def compute_exponent(pars: dict) -> float:
    """Exponent omega in the compute-optimal reducible-loss power law."""
    alpha, beta = float(pars["alpha"]), float(pars["beta"])
    if not np.isfinite(alpha + beta) or alpha <= 0 or beta <= 0:
        raise ValueError("positive finite Q2 scaling exponents required")
    return alpha * beta / (alpha + beta)


def quantity_optimum(C: np.ndarray | float, pars: dict) -> dict:
    C = np.asarray(C, float)
    if np.any(~np.isfinite(C)) or np.any(C <= 0):
        raise ValueError("positive finite training FLOPs required")
    k = C / 6e20
    n = (pars["alpha"] * pars["A"] / (pars["beta"] * pars["B"]) * k ** pars["beta"]) ** (1 / (pars["alpha"] + pars["beta"]))
    d = k / n
    N, D = n * 1e9, d * 1e11
    return dict(N=N, D=D, Loss=lscale(N, D, pars), Ctrain=6 * N * D)
