from __future__ import annotations
import json
import numpy as np
import pandas as pd
from . import runtime as rt
from scipy.optimize import linprog

HULL_TOL = 1e-08

def hull_membership(p, vertices, tol=HULL_TOL):
    p = np.asarray(p, float)
    v = np.asarray(vertices, float)
    if not np.isfinite(p).all() or (p < -tol).any() or (not np.isclose(p.sum(), 1, atol=tol)):
        return dict(in_hull=False, status='invalid_simplex', max_residual=np.nan, vertex_count=0)
    if (p < v.min(axis=0) - tol).any() or (p > v.max(axis=0) + tol).any():
        return dict(in_hull=False, status='outside_coordinate_bounds', max_residual=np.nan, vertex_count=0)
    allowed = np.all(v[:, p <= tol] <= tol, axis=1)
    w = v[allowed]
    if not len(w):
        return dict(in_hull=False, status='outside_zero_support', max_residual=np.nan, vertex_count=0)
    Aeq = np.vstack([w.T, np.ones(len(w))])
    beq = np.r_[p, 1.0]
    result = linprog(np.zeros(len(w)), A_eq=Aeq, b_eq=beq, bounds=(0, None), method='highs', options={'primal_feasibility_tolerance': 1e-09, 'dual_feasibility_tolerance': 1e-09})
    if result.success:
        residual = float(np.max(np.abs(Aeq @ result.x - beq)))
        return dict(in_hull=bool(residual <= tol), status='lp_feasible' if residual <= tol else 'lp_numerical_uncertain', max_residual=residual, vertex_count=len(w))
    return dict(in_hull=False if result.status == 2 else None, status='lp_infeasible' if result.status == 2 else 'lp_solver_uncertain', max_residual=np.nan, vertex_count=len(w))

def changed(p, i, j, delta):
    x = np.asarray(p, float).copy()
    if i == j or x[j] + 1e-12 < delta:
        return None
    x[i] += delta
    x[j] -= delta
    if x[j] < 0 and x[j] > -1e-12:
        x[j] = 0
    return x
