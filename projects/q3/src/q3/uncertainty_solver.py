"""单次参数/参考重优化、局部事件跟踪及原子化检查点写入。"""
import json
import math
import os
from pathlib import Path
import numpy as np
import pandas as pd
from .bridge import MAIN
from .common import SEED
from .hull_solver import Start,from_solution,make_starts,solve_multistart
from .reduced import ReducedProblem

def _main_starts(alloc, witness, C):
    z=alloc[(alloc.grid=="main")&(alloc.cost=="exp")&(alloc.Lctx==2048)&
            np.isclose(alloc.budget_FLOPs,C,rtol=1e-9)]
    if len(z)!=1:raise ValueError(f"missing main anchor {C}")
    row=z.iloc[0]
    w=witness[witness.run_id==row.run_id]
    if not len(w):raise ValueError("missing convex-combination witness")
    return Start("frozen_main_policy",w.atom_row_0based.astype(int).tolist(),w.weight.tolist(),float(row.s),"frozen_main"),row


def _solve(bridge,C,warm,replicate,kind,extra=False):
    problem=ReducedProblem(bridge,MAIN,C)
    starts=[warm]+make_starts(bridge,MAIN,seed=SEED+replicate,anchor=False)
    best,runs,_=solve_multistart(problem,starts)
    valid=[r for r in runs if r.converged]
    if not valid or extra:
        more=make_starts(bridge,MAIN,seed=SEED+1000+replicate,anchor=True)
        _,extra_runs,_=solve_multistart(problem,more)
        runs+=extra_runs
        valid=[r for r in runs if r.converged]
    best=min(valid,key=lambda x:x.value) if valid else None
    logs=[r.row(problem,f"{kind}|rep{replicate}|C{C:.0e}|start{i}")|
          dict(kind=kind,replicate=replicate) for i,r in enumerate(runs)]
    if best is None:
        row=dict(kind=kind,replicate=replicate,budget_FLOPs=C,status="failed_or_unconverged")
    else:
        e=best.eval
        row=dict(kind=kind,replicate=replicate,budget_FLOPs=C,status="converged",N=e.N,D=e.D,
                 Q0=e.Q0,Q=e.Q,s=e.s,Loss=e.Loss,F_ref=bridge.fref,F_A=e.F_A,M=e.M,
                 outer_gap=best.outer_gap,budget_relative_residual=best.budget_relative_residual,
                 N_above_B1_max_factor=max(1.,e.N/(11.965825e9)),D_above_B1_max_factor=max(1.,e.D/(299.893e9)),
                 inside_B1_rectangle=bool(.070542e9<=e.N<=11.965825e9 and .134e9<=e.D<=299.893e9),
                 p_json=json.dumps(best.p.tolist()),atoms_json=json.dumps(best.atoms),
                 weights_json=json.dumps(best.weights.tolist()))
    return row,logs,best


def _event_window(alloc):
    a=alloc[(alloc.grid=="main")&(alloc.cost=="exp")&(alloc.Lctx==2048)].sort_values("log10C")
    x=a.log10C.to_numpy(float);s=a.s.to_numpy(float)
    crossing=np.flatnonzero((s[:-1]<1-1e-5)&(s[1:]>=1-1e-5))
    if not len(crossing):return None
    i=int(crossing[0]);return float(x[i]),float(x[i+1])


def _local_event(bridge,replicate,kind,window,anchor_solutions):
    if window is None:return [],dict(kind=kind,replicate=replicate,status="nominal_event_not_observed"),[]
    lo,hi=window
    # Nine local points (under the 41-point cap), with continuation and cold starts.
    grid=np.linspace(max(17,lo-.1),min(25,hi+.1),9)
    rows=[];run_logs=[];warm=anchor_solutions.get(1e22)
    for logC in grid:
        if warm is None:
            start=make_starts(bridge,MAIN,seed=SEED+replicate,anchor=False)[0]
        else:start=from_solution(warm,f"event_warm_{logC:.4f}","event_continuation")
        r,rr,best=_solve(bridge,10**float(logC),start,replicate,kind)
        for item in rr:item.update(event_local_log10C=float(logC))
        run_logs+=rr
        rows.append(dict(kind=kind,replicate=replicate,log10C=float(logC),status=r["status"],
                         s=r.get("s",np.nan),Loss=r.get("Loss",np.nan),Q=r.get("Q",np.nan)))
        if best is not None:warm=best
    good=pd.DataFrame(rows).query("status == 'converged'")
    if len(good)<2:
        event=dict(kind=kind,replicate=replicate,status="failed_to_track",n_grid=len(rows))
    else:
        xs=good.log10C.to_numpy();ss=good.s.to_numpy()
        crossings=np.flatnonzero((ss[:-1]<1-1e-5)&(ss[1:]>=1-1e-5))
        event=(dict(kind=kind,replicate=replicate,status="observed_bracket",log10C_lo=float(xs[crossings[0]]),
                    log10C_hi=float(xs[crossings[0]+1]),n_grid=len(rows)) if len(crossings) else
               dict(kind=kind,replicate=replicate,status="not_observed",n_grid=len(rows)))
    return rows,event,run_logs


def _checkpoint(path:Path,data):
    def clean(x):
        if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [clean(v) for v in x]
        if isinstance(x,np.generic):return clean(x.item())
        if isinstance(x,float) and not math.isfinite(x):return None
        return x
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(clean(data),ensure_ascii=False,allow_nan=False),encoding="utf8")
    os.replace(temp,path)

