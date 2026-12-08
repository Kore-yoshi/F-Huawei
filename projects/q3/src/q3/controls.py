"""完整有限配方库、规模范围限制、独立数值交叉检查。"""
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

from .baselines import no_quality_recipe,fixed_pref_and_no_quality

def finite_recipe_library(bridge:Bridge,quick=False):
    rows=[];best_rows=[]
    indices=range(512) if not quick else range(10)
    for cost in COST_NAMES:
        sc=Scenario(cost_name=cost)
        for C in ANCHORS:
            problem=ReducedProblem(bridge,sc,C)
            for row in indices:
                p=bridge.P[row]
                try:
                    prof=profile_s(problem,p)
                    e=problem.evaluate(p,prof["best_s"])
                    rows.append(dict(cost=cost,budget=C,atom_row_0based=row,A4_index=int(bridge.recipe_index[row]),
                                     N=e.N,D=e.D,Q=e.Q,Q0=e.Q0,s=e.s,Loss=e.Loss,F_A=e.F_A,
                                     n_profile_valleys=prof["n_local_valleys"],status="ok"))
                except Exception as exc:
                    rows.append(dict(cost=cost,budget=C,atom_row_0based=row,A4_index=int(bridge.recipe_index[row]),status=f"failed:{exc}"))
            good=[x for x in rows if x["cost"]==cost and x["budget"]==C and x["status"]=="ok"]
            if good:best_rows.append(min(good,key=lambda z:z["Loss"]))
            print(f"library {cost} C={C:.0e} complete",flush=True)
    pd.DataFrame(rows).to_csv(OUT/"tables"/"finite_recipe_library_all.csv",index=False)
    pd.DataFrame(best_rows).to_csv(OUT/"tables"/"finite_recipe_library_control.csv",index=False)
    return pd.DataFrame(best_rows)


def bounded_support_control(bridge:Bridge):
    rows=[];runs=[]
    for C in ANCHORS:
        problem=BoundedProblem(bridge,MAIN,C)
        starts=make_starts(bridge,MAIN,seed=20260923,anchor=True)
        best,allruns,_=solve_multistart(problem,starts)
        for j,z in enumerate(allruns):runs.append(z.row(problem,f"bounded_{C:.0e}_{j}"))
        if best is None or not best.converged:
            rows.append(dict(budget=C,status="not_converged"))
            continue
        e=best.eval;spent=e.train_cost+e.attention_cost+e.quality_cost
        rows.append(dict(budget=C,status="converged",N=e.N,D=e.D,N_B=e.N/1e9,D_B=e.D/1e9,Q0=e.Q0,Q=e.Q,s=e.s,
                         Loss=e.Loss,Ctrain=e.train_cost,Cattention=e.attention_cost,Cquality=e.quality_cost,
                         spent_budget=spent,unused_budget=C-spent,unused_fraction=(C-spent)/C,
                         bounded_mode=e.bounded_mode,outer_gap=best.outer_gap,fw_gap=best.fw_gap,
                         n_active_atoms=len(best.atoms),p_json=json.dumps(best.p.tolist()),
                         atoms_json=json.dumps(best.atoms),weights_json=json.dumps(best.weights.tolist()),
                         N_at_max=bool(np.isclose(e.N,problem.Nmax)),D_at_max=bool(np.isclose(e.D,problem.Dmax))))
    pd.DataFrame(rows).to_csv(OUT/"tables"/"bounded_support_control.csv",index=False)
    pd.DataFrame(runs).to_csv(OUT/"tables"/"bounded_support_solver_runs.csv",index=False)
    return pd.DataFrame(rows)


def fixed_pref_direct_2d_crosscheck(bridge:Bridge):
    rows=[]
    for cost in COST_NAMES:
        sc=Scenario(cost_name=cost)
        for C in ANCHORS:
            problem=ReducedProblem(bridge,sc,C);p=bridge.pref;q0=bridge.q0(p,sc.mapping)
            Ncenter=problem.no_quality_closed_N(p)
            xgrid=np.linspace(math.log(Ncenter/1e9)-4,math.log(Ncenter/1e9)+4,161)
            sgrid=np.linspace(0,1,257)
            F=bridge.F(p);M=(F/bridge.fref)**sc.transport_lambda
            def direct(x,s):
                Q=q0+(1-q0)*s
                G=problem.cost.increment(Q,q0)
                N=1e9*math.exp(x);D=C/(problem.a_ctx*N+G)
                U=bridge.params.A*math.exp(-bridge.params.alpha*x)
                V=bridge.params.B*(D/1e11)**(-bridge.params.beta)*M
                return bridge.params.E+bridge.H(Q,sc.xi)/bridge.H(q0,sc.xi)*(U+V)
            # Independent two-dimensional grid plus local bounded correction.
            best=(math.inf,None,None)
            for s in sgrid:
                vals=[direct(float(x),float(s)) for x in xgrid]
                j=int(np.argmin(vals))
                if vals[j]<best[0]:best=(float(vals[j]),float(xgrid[j]),float(s))
            res=minimize(lambda z:direct(float(z[0]),float(z[1])),[best[1],best[2]],method="L-BFGS-B",
                         bounds=[(float(xgrid[0]),float(xgrid[-1])),(0,1)],options={"ftol":1e-14,"maxiter":200})
            prof=profile_s(problem,p);reference=problem.evaluate(p,prof["best_s"])
            rows.append(dict(cost=cost,budget=C,grid_Loss=best[0],local_2d_Loss=float(res.fun),
                             reduced_profile_Loss=reference.Loss,difference=float(res.fun-reference.Loss),
                             numerical_logN_grid_range=f"{xgrid[0]:.5f}|{xgrid[-1]:.5f}",
                             grid_points=161*257,local_success=bool(res.success),status="independent_direct_2d_check"))
    z=pd.DataFrame(rows);z.to_csv(OUT/"tables"/"fixed_pref_direct_2d_crosscheck.csv",index=False)
    return z


def full_512_weight_crosscheck(bridge:Bridge):
    """Independent all-weight SLSQP diagnostic at the 1e22 primary anchor."""
    alloc=pd.read_csv(OUT/"tables"/"optimal_allocations.csv")
    row=alloc[(alloc.grid=="main")&(alloc.cost=="exp")&(alloc.Lctx==2048)&(np.isclose(alloc.budget_FLOPs,1e22))].iloc[0]
    witness=pd.read_csv(OUT/"tables"/"recipe_hull_witness.csv")
    z=witness[witness.run_id==row.run_id]
    w=np.zeros(512);w[z.atom_row_0based.to_numpy(int)]=z.weight.to_numpy(float)
    problem=ReducedProblem(bridge,MAIN,1e22)
    cache={"key":None,"ev":None}
    def calc(x):
        key=x.tobytes()
        if key!=cache["key"]:
            cache["ev"]=problem.evaluate(x[:-1]@bridge.P,float(x[-1]))
            cache["key"]=key
        return cache["ev"]
    cons={"type":"eq","fun":lambda x:x[:-1].sum()-1,
          "jac":lambda x:np.r_[np.ones(512),0.]}
    res=minimize(lambda x:calc(x).log_reducible,np.r_[w,row.s],
                 jac=lambda x:np.r_[bridge.P@calc(x).grad_p,calc(x).grad_s],
                 method="SLSQP",bounds=[(0,1)]*513,constraints=[cons],
                 options={"ftol":1e-12,"maxiter":100,"disp":False})
    feasible=(np.all(np.isfinite(res.x)) and res.x[:-1].min()>=-1e-10 and abs(res.x[:-1].sum()-1)<1e-8)
    e=calc(res.x) if feasible else None
    gap=(max(0.,float((res.x[:-1]@bridge.P)@e.grad_p-np.min(bridge.P@e.grad_p)))+
         max(0.,float(res.x[-1]*e.grad_s-min(0.,e.grad_s)))) if feasible else np.nan
    out=dict(budget=1e22,status="feasible" if feasible else "infeasible",sqp_success=bool(res.success),
             sqp_message=str(res.message),iterations=int(res.nit),full_weight_Loss=e.Loss if e else np.nan,
             active_set_Loss=float(row.Loss),difference=(e.Loss-row.Loss) if e else np.nan,
             full_weight_outer_gap=gap,
             n_nonzero=int((res.x[:-1]>1e-10).sum()) if feasible else 0,
             note="diagnostic_only_no_global_optimality_certificate")
    pd.DataFrame([out]).to_csv(OUT/"tables"/"full_512_weight_crosscheck.csv",index=False)
    return out

