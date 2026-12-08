"""Active-set convex-mixture SLSQP with full 512-recipe linear oracle."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog,minimize

from .bridge import Bridge
from .reduced import ReducedProblem,Eval

GAP_TOL=1e-6


@dataclass
class Start:
    name:str
    atoms:list[int]
    weights:list[float]
    s:float
    branch_id:str="cold"


@dataclass
class Solution:
    start:Start
    atoms:list[int]
    weights:np.ndarray
    p:np.ndarray
    s:float
    value:float
    eval:Eval|None
    status:str
    converged:bool
    fw_gap:float
    s_gap:float
    outer_gap:float
    p_reconstruction_residual:float
    budget_relative_residual:float
    sqp_success:bool
    sqp_message:str
    active_iterations:int

    def row(self,problem:ReducedProblem,run_id:str):
        return dict(run_id=run_id,scenario=problem.scenario.key,budget=problem.C,start_id=self.start.name,branch_id=self.start.branch_id,
                    status=self.status,converged=self.converged,Loss=self.eval.Loss if self.eval else np.nan,
                    log_reducible=self.value,fw_gap=self.fw_gap,s_gap=self.s_gap,outer_gap=self.outer_gap,
                    budget_relative_residual=self.budget_relative_residual,p_reconstruction_residual=self.p_reconstruction_residual,
                    inner_root_residual=self.eval.root_residual if self.eval else np.nan,
                    sqp_success=self.sqp_success,sqp_message=self.sqp_message,active_iterations=self.active_iterations,
                    active_atoms=len(self.atoms),N=self.eval.N if self.eval else np.nan,D=self.eval.D if self.eval else np.nan,
                    Q=self.eval.Q if self.eval else np.nan,Q0=self.eval.Q0 if self.eval else np.nan,s=self.s)


def pref_start(bridge:Bridge,s=.5):
    Aeq=np.vstack([bridge.P.T,np.ones(len(bridge.P))]);beq=np.r_[bridge.pref,1]
    lp=linprog(np.zeros(len(bridge.P)),A_eq=Aeq,b_eq=beq,bounds=(0,None),method="highs")
    if not lp.success:raise RuntimeError("p_ref not represented by Q1 training hull")
    atoms=np.flatnonzero(lp.x>1e-10)
    weights=lp.x[atoms]
    assert np.max(np.abs(weights@bridge.P[atoms]-bridge.pref))<1e-9
    return Start(name=f"pref_s{s:g}",atoms=atoms.tolist(),weights=(weights/weights.sum()).tolist(),s=s,branch_id="pref")


def vertex_start(index,s,name=None,branch="vertex"):
    return Start(name=name or f"vertex_{index}_s{s:g}",atoms=[int(index)],weights=[1.0],s=float(s),branch_id=branch)


def from_solution(sol:Solution,name,branch):
    return Start(name=name,atoms=sol.atoms.copy(),weights=sol.weights.tolist(),s=sol.s,branch_id=branch)


def make_starts(bridge:Bridge,scenario,seed=20260923,anchor=False,include=None):
    rng=np.random.default_rng(seed)
    qv=bridge.qvector(scenario.mapping)
    loF=int(np.argmin(bridge.F_train));loQ=int(np.argmin(bridge.P@qv));hiQ=int(np.argmax(bridge.P@qv))
    out=[]
    if include:out.extend(include)
    if anchor:
        out.extend(pref_start(bridge,s) for s in [0,.5,1])
        out.extend(vertex_start(loF,s,"low_F_s"+str(s)) for s in [0,.5,1])
        out.extend(vertex_start(loQ,s,"low_Q0_s"+str(s)) for s in [0,.5,1])
        out.extend(vertex_start(hiQ,s,"high_Q0_s"+str(s)) for s in [0,1])
        ii=rng.choice(len(bridge.P),3,replace=False);w=rng.dirichlet(np.ones(3))
        out.append(Start("random_mix",ii.tolist(),w.tolist(),.5,"random"))
    else:
        out.append(pref_start(bridge,.5))
        out.append(vertex_start(loF,1,"cold_low_F_s1"))
    seen=set();unique=[]
    for start in out:
        key=(tuple(start.atoms),tuple(np.round(start.weights,9)),round(start.s,9))
        if key not in seen:unique.append(start);seen.add(key)
    return unique


def solve_start(problem:ReducedProblem,start:Start,gap_tol=GAP_TOL,max_active=35,sqp_ftol=1e-12):
    P=problem.bridge.P
    atoms=list(start.atoms)
    w=np.asarray(start.weights,float)
    if len(atoms)!=len(w) or np.any(w<0) or abs(w.sum()-1)>1e-8:
        raise ValueError("invalid start certificate")
    w=w/w.sum();s=float(start.s)
    trace=[]
    last_status="not_started";last_sqp=None;active_iter=0
    best_snapshot=None
    for active_iter in range(1,max_active+1):
        Q=P[atoms]
        cache={"key":None,"eval":None}
        def calc(x):
            key=x.tobytes()
            if cache["key"]!=key:
                px=x[:-1]@Q
                cache["eval"]=problem.evaluate(px,x[-1])
                cache["key"]=key
            return cache["eval"]
        accepted=[]
        def callback(x):
            px=x[:-1]@Q
            if np.min(x[:-1])>=-1e-10 and abs(x[:-1].sum()-1)<=1e-8:
                try:
                    e=problem.evaluate(px,x[-1])
                    accepted.append(dict(active_iteration=active_iter,objective=e.log_reducible,s=e.s,
                                         p_sum=float(px.sum()),p_min=float(px.min()),active_atoms=len(atoms),
                                         inner_root_residual=e.root_residual))
                except Exception:pass
        x0=np.r_[w,s]
        constraint={"type":"eq","fun":lambda x:np.sum(x[:-1])-1,
                    "jac":lambda x:np.r_[np.ones(len(x)-1),0.]}
        result=minimize(lambda x:calc(x).log_reducible,x0,
                        jac=lambda x:np.r_[Q@calc(x).grad_p,calc(x).grad_s],method="SLSQP",
                        bounds=[(0,1)]*len(atoms)+[(0,1)],constraints=[constraint],callback=callback,
                        options={"ftol":sqp_ftol,"maxiter":500,"disp":False})
        trace.extend(accepted)
        last_sqp=result
        if np.any(~np.isfinite(result.x)) or np.min(result.x[:-1])<-1e-10 or abs(result.x[:-1].sum()-1)>1e-8:
            last_status="SLSQP_infeasible";break
        w=np.maximum(0,result.x[:-1]);w=w/w.sum();s=float(np.clip(result.x[-1],0,1))
        keep=w>=1e-12
        if not np.all(keep):
            atoms=[a for a,k in zip(atoms,keep) if k]
            w=w[keep];w=w/w.sum()
        p=w@P[atoms]
        try:e=problem.evaluate(p,s)
        except Exception as exc:last_status=f"eval_failed:{type(exc).__name__}:{exc}";break
        vals=P@e.grad_p
        best_idx=int(np.argmin(vals))
        fw_gap=max(0.,float(p@e.grad_p-vals[best_idx]))
        s_gap=max(0.,float(s*e.grad_s-min(0.,e.grad_s)))
        gap=fw_gap+s_gap
        best_snapshot=(atoms.copy(),w.copy(),p.copy(),s,e,fw_gap,s_gap,gap)
        trace.append(dict(active_iteration=active_iter,objective=e.log_reducible,s=s,p_sum=float(p.sum()),p_min=float(p.min()),
                          active_atoms=len(atoms),inner_root_residual=e.root_residual,fw_gap=fw_gap,s_gap=s_gap,
                          sqp_success=bool(result.success),sqp_message=str(result.message),oracle_index=best_idx))
        if gap<=gap_tol:
            last_status="converged";break
        if best_idx in atoms:
            last_status="oracle_atom_active_gap_unresolved";break
        atoms.append(best_idx);w=np.r_[w,0.]
        last_status="active_limit"
    if best_snapshot is None:
        return Solution(start,atoms,w,np.full(17,np.nan),s,np.inf,None,last_status,False,np.inf,np.inf,np.inf,np.inf,np.inf,
                        bool(last_sqp.success) if last_sqp is not None else False,str(last_sqp.message) if last_sqp is not None else "not_run",active_iter),trace
    atoms,w,p,s,e,fw,sg,gap=best_snapshot
    rebuild=float(np.max(np.abs(w@P[atoms]-p)))
    spent=e.train_cost+e.attention_cost+e.quality_cost
    budget=(abs(spent-problem.C) if problem.has_budget_equality else max(0.,spent-problem.C))/problem.C
    converged=(gap<=gap_tol and rebuild<=1e-9 and budget<=1e-9 and abs(p.sum()-1)<=1e-10 and p.min()>=-1e-12 and e.root_residual<=1e-8)
    status="converged" if converged else last_status
    return Solution(start,atoms,w,p,s,e.log_reducible,e,status,converged,fw,sg,gap,rebuild,budget,
                    bool(last_sqp.success),str(last_sqp.message),active_iter),trace


def solve_multistart(problem,starts,gap_tol=GAP_TOL,sqp_ftol=1e-12):
    runs=[];traces=[]
    for start in starts:
        try:
            sol,trace=solve_start(problem,start,gap_tol=gap_tol,sqp_ftol=sqp_ftol)
            runs.append(sol)
            for j,z in enumerate(trace):traces.append(dict(start_id=start.name,branch_id=start.branch_id,step=j,**z))
        except Exception as exc:
            runs.append(Solution(start,start.atoms,np.asarray(start.weights),np.full(17,np.nan),start.s,np.inf,None,
                                 f"exception:{type(exc).__name__}:{exc}",False,np.inf,np.inf,np.inf,np.inf,np.inf,False,"exception",0))
    valid=[x for x in runs if x.converged]
    if not valid:
        valid=[x for x in runs if x.eval is not None and np.isfinite(x.value)]
    best=min(valid,key=lambda x:x.value) if valid else None
    return best,runs,traces
