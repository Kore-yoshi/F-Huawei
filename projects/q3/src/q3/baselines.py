"""固定参考配方、关闭质量提升这两个基线。"""
from __future__ import annotations
import json
import math
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from .bridge import Bridge,Scenario,MAIN
from .bounded import BoundedProblem
from .common import OUT
from .costs import Cost
from .hull_solver import pref_start,make_starts,solve_multistart
from .reduced import ReducedProblem
from .scenario_definitions import COST_NAMES
from .scan_diagnostics import profile_s
ANCHORS=[1e19,1e22,1e24]

def no_quality_recipe(bridge:Bridge):
    P=bridge.P
    runs=[]
    for initial in [int(np.argmin(bridge.F_train)),int(np.argmax(bridge.F_train)),None]:
        if initial is None:
            st=pref_start(bridge,.0);atoms=st.atoms;w=np.array(st.weights,float)
        else:atoms=[initial];w=np.array([1.])
        for _ in range(35):
            Q=P[atoms]
            def calc(x):
                p=x@Q;f=bridge.F(p)
                return np.log(f),Q@(bridge.F_grad(p)/f)
            res=minimize(lambda x:calc(x)[0],w,jac=lambda x:calc(x)[1],method="SLSQP",
                         bounds=[(0,1)]*len(atoms),constraints=[{"type":"eq","fun":lambda x:x.sum()-1,"jac":lambda x:np.ones(len(x))}],
                         options={"ftol":1e-12,"maxiter":500})
            if not np.all(np.isfinite(res.x)):break
            w=np.maximum(0,res.x);w=w/w.sum()
            p=w@Q;f=bridge.F(p);grad=bridge.F_grad(p)/f
            vals=P@grad;j=int(np.argmin(vals));gap=float(p@grad-vals[j])
            if gap<1e-7 or j in atoms:break
            atoms.append(j);w=np.r_[w,0.]
        runs.append(dict(F=bridge.F(p),p=p,atoms=atoms,w=w,gap=gap,sqp_success=bool(res.success)))
    best=min(runs,key=lambda x:x["F"])
    if best["gap"]>1e-6:raise RuntimeError("no-quality recipe FW gap unresolved")
    return best


def fixed_pref_and_no_quality(bridge:Bridge):
    noq=no_quality_recipe(bridge)
    fixed=[];noq_rows=[]
    for cost in COST_NAMES:
        scenario=Scenario(cost_name=cost)
        for C in ANCHORS:
            problem=ReducedProblem(bridge,scenario,C)
            prof=profile_s(problem,bridge.pref)
            e=problem.evaluate(bridge.pref,prof["best_s"])
            fixed.append(dict(cost=cost,Lctx=2048,budget=C,s=prof["best_s"],N=e.N,D=e.D,Q0=e.Q0,Q=e.Q,Loss=e.Loss,
                              p_type="p_ref",profile_n=prof["n_grid"],n_valleys=prof["n_local_valleys"],
                              budget_residual=(e.train_cost+e.attention_cost+e.quality_cost-C)/C))
            p=noq["p"]
            e0=problem.evaluate(p,0)
            nclosed=problem.no_quality_closed_N(p)
            noq_rows.append(dict(cost=cost,Lctx=2048,budget=C,N=e0.N,D=e0.D,Q0=e0.Q0,Q=e0.Q,Loss=e0.Loss,
                                 F_A=bridge.F(p),FW_gap=noq["gap"],N_closed=nclosed,N_Brent_vs_closed_rel=abs(e0.N-nclosed)/nclosed,
                                 p_certificate_atoms=len(noq["atoms"])))
    pd.DataFrame(fixed).to_csv(OUT/"tables"/"fixed_pref_baseline.csv",index=False)
    pd.DataFrame(noq_rows).to_csv(OUT/"tables"/"no_quality_baseline.csv",index=False)
    pd.DataFrame([dict(domain=bridge.names[i],share=float(noq["p"][i])) for i in range(17)]).to_csv(OUT/"tables"/"no_quality_recipe.csv",index=False)
    return noq

