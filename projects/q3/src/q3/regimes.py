"""在候选区间重新优化，细化质量状态/领域份额/分支事件。"""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from types import SimpleNamespace
import numpy as np
import pandas as pd
from .bridge import Bridge,Scenario,MAIN
from .common import OUT,sha256,save_json
from .hull_solver import Start,make_starts,solve_multistart
from .reduced import ReducedProblem
from .event_detection import quality_state,recipe_map,detect_candidates

_EVENT_BRIDGE=None


def _init_worker(bridge):
    global _EVENT_BRIDGE
    _EVENT_BRIDGE=bridge

def _start_from_witness(rid,alloc,witness,name):
    row=alloc.loc[alloc.run_id.eq(rid)].iloc[0]
    z=witness[witness.run_id.eq(rid)]
    return Start(name,z.atom_row_0based.to_numpy(int).tolist(),z.weight.to_numpy(float).tolist(),float(row.s),"event_boundary")


def _solve_logc(bridge,scenario,logc,left_start,right_start,event_id,level):
    problem=ReducedProblem(bridge,scenario,10**logc)
    starts=make_starts(bridge,scenario,seed=20260923+round(logc*10000)%1000,
                       anchor=(level==0),include=[left_start,right_start])
    best,runs,_=solve_multistart(problem,starts,gap_tol=1e-7,sqp_ftol=1e-14)
    row=dict(event_id=event_id,level=level,log10C=logc,n_starts=len(starts),
             n_converged=sum(x.converged for x in runs),best_Loss=best.eval.Loss if best else np.nan,
             best_Q=best.eval.Q if best else np.nan,best_Q0=best.eval.Q0 if best else np.nan,
             best_gap=best.outer_gap if best else np.nan,
             min_branch_Loss=min([x.eval.Loss for x in runs if x.converged],default=np.nan),
             max_branch_Loss=max([x.eval.Loss for x in runs if x.converged],default=np.nan))
    return best,row,runs


def _refine_one(job,bridge=None):
    """Refine one independent event without reading or writing checkpoints."""
    bridge=bridge if bridge is not None else _EVENT_BRIDGE
    if bridge is None:raise RuntimeError("event worker bridge was not initialized")
    event,left_row,right_row,leftstart,rightstart=job
    ev=SimpleNamespace(**event)
    left=SimpleNamespace(**left_row)
    right=SimpleNamespace(**right_row)
    log=[];run_rows=[]
    sc=Scenario(cost_name=left.cost,Lctx=int(left.Lctx),eta=float(left.eta),cost_multiplier=float(left.cost_multiplier),
                xi=float(left.xi),transport_lambda=float(left.transport_lambda),mapping=left.mapping,
                matched_increment=bool(left.matched_increment))
    lo=float(ev.lo_log10C);hi=float(ev.hi_log10C)
    lstate=ev.left_quality_state;rstate=ev.right_quality_state
    l_p=leftstart.weights@bridge.P[leftstart.atoms]
    r_p=rightstart.weights@bridge.P[rightstart.atoms]
    initial_tv=.5*np.abs(l_p-r_p).sum()
    final_left=left;final_right=right
    for level in range(12):
        if hi-lo<=1e-4:break
        mid=(lo+hi)/2
        best,record,runs=_solve_logc(bridge,sc,mid,leftstart,rightstart,ev.event_id,level)
        log.append(record)
        problem_mid=ReducedProblem(bridge,sc,10**mid)
        for j,run in enumerate(runs):
            run_rows.append(run.row(problem_mid,f"event|{ev.event_id}|level{level}|start{j}")|
                            dict(event_id=ev.event_id,level=level,log10C=mid))
        if best is None or not best.converged:
            break
        state=quality_state(best.eval)
        if ev.event_type=="A_quality_regime":
            choose_left=state==lstate
        elif ev.event_type=="C_domain_activation":
            # Refine the first changed named domain at the prescribed 1e-4 threshold.
            dom=ev.domains.split("|")[0];i=bridge.names.index(dom)
            choose_left=(best.p[i]>1e-4)==(l_p[i]>1e-4)
        else:
            choose_left=.5*np.abs(best.p-l_p).sum()<.5*np.abs(best.p-r_p).sum()
        if choose_left:
            lo=mid;leftstart=Start("event_mid_left",best.atoms,best.weights.tolist(),best.s,"event_refine");l_p=best.p;final_left=best
        else:
            hi=mid;rightstart=Start("event_mid_right",best.atoms,best.weights.tolist(),best.s,"event_refine");r_p=best.p;final_right=best
    # A branch claim needs a persistent jump and comparable branch values at a common budget.
    final_tv=.5*np.abs(l_p-r_p).sum()
    if ev.event_type=="B_possible_branch_or_smooth":
        if final_tv>=.05 and hi-lo<=1e-3:
            status="persistent_jump_candidate_unproven_branch_crossing"
        elif final_tv<.05:
            status="smooth_or_optimizer_switch_no_structural_jump"
        else:status="unresolved"
    elif ev.event_type=="A_quality_regime":status="refined_quality_regime_change" if hi-lo<=1e-3 else "unresolved"
    else:
        i=bridge.names.index(ev.domains.split("|")[0]);
        robust=((l_p[i]>5e-5)!=(r_p[i]>5e-5)) and ((l_p[i]>2e-4)!=(r_p[i]>2e-4))
        status="refined_true_share_activation" if robust and hi-lo<=1e-3 else "threshold_sensitive_or_unresolved"
    row=dict(event_id=ev.event_id,event_type=ev.event_type,grid=ev.grid,cost=ev.cost,Lctx=ev.Lctx,
                    initial_lo=ev.lo_log10C,initial_hi=ev.hi_log10C,refined_lo=lo,refined_hi=hi,
                    width=hi-lo,status=status,initial_p_TV=initial_tv,refined_p_TV=final_tv,
                    left_Q=float(final_left.Q if hasattr(final_left,"Q") else final_left.eval.Q),
                    right_Q=float(final_right.Q if hasattr(final_right,"Q") else final_right.eval.Q),
                    left_Loss=float(final_left.Loss if hasattr(final_left,"Loss") else final_left.eval.Loss),
                    right_Loss=float(final_right.Loss if hasattr(final_right,"Loss") else final_right.eval.Loss),
                    domains=getattr(ev,"domains",None),global_optimality_certificate=False)
    return row,log,run_rows


def refine_events(max_events=None,workers=None):
    candidates=detect_candidates()
    allocations=pd.read_csv(OUT/"tables"/"optimal_allocations.csv")
    witness=pd.read_csv(OUT/"tables"/"recipe_hull_witness.csv")
    bridge=Bridge()
    selected=candidates[candidates.event_type.isin(["A_quality_regime","B_possible_branch_or_smooth","C_domain_activation"])]
    if max_events is not None:selected=selected.head(max_events)
    checkpoint=OUT/"tables"/"event_refinement_checkpoint.csv"
    checkpoint_log=OUT/"tables"/"event_refinement_checkpoint_log.csv"
    checkpoint_runs=OUT/"tables"/"event_solver_runs_checkpoint.csv"
    identity=OUT/"audit"/"event_refinement_input_identity.json"
    source_hash=sha256(OUT/"tables"/"optimal_allocations.csv")
    if identity.is_file():
        old=json.loads(identity.read_text(encoding="utf8"))
        if old["optimal_allocations_sha256"]!=source_hash:raise RuntimeError("event refinement checkpoint belongs to different scan")
    else:save_json(identity,{"optimal_allocations_sha256":source_hash,"candidate_count":len(candidates)})
    done=set(pd.read_csv(checkpoint).event_id) if checkpoint.is_file() else set()
    selected=selected[~selected.event_id.isin(done)]
    jobs=[]
    for ev in selected.itertuples(index=False):
        left=allocations.loc[allocations.run_id.eq(ev.left_run_id)].iloc[0]
        right=allocations.loc[allocations.run_id.eq(ev.right_run_id)].iloc[0]
        jobs.append((ev._asdict(),left.to_dict(),right.to_dict(),
                     _start_from_witness(ev.left_run_id,allocations,witness,"event_left"),
                     _start_from_witness(ev.right_run_id,allocations,witness,"event_right")))
    n_workers=min(8,os.cpu_count() or 1,len(jobs)) if workers is None else int(workers)
    if n_workers<1:raise ValueError("workers must be positive")
    if n_workers==1 or not jobs:
        results=(_refine_one(job,bridge) for job in jobs)
        pool=None
    else:
        pool=ProcessPoolExecutor(max_workers=n_workers,mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker,initargs=(bridge,))
        results=pool.map(_refine_one,jobs,chunksize=1)
    try:
        for row,event_log,event_runs in results:
            # Only the parent writes checkpoints, in the original candidate order.
            pd.DataFrame([row]).to_csv(checkpoint,mode="a",header=not checkpoint.is_file(),index=False)
            if event_log:pd.DataFrame(event_log).to_csv(checkpoint_log,mode="a",header=not checkpoint_log.is_file(),index=False)
            if event_runs:pd.DataFrame(event_runs).to_csv(checkpoint_runs,mode="a",header=not checkpoint_runs.is_file(),index=False)
            print(f"refined {row['event_id']} {row['event_type']} {row['status']}",flush=True)
    finally:
        if pool is not None:pool.shutdown(wait=True,cancel_futures=True)
    all_events=pd.concat([pd.read_csv(checkpoint) if checkpoint.is_file() else pd.DataFrame(),
                          candidates[candidates.event_type.eq("D_smooth_share_crossing")]],ignore_index=True)
    lookup=candidates.set_index("event_id")
    for field in ["left_quality_state","right_quality_state","left_run_id","right_run_id"]:
        all_events[field]=all_events.event_id.map(lookup[field])
    all_events.to_csv(OUT/"tables"/"structural_events.csv",index=False)
    pd.read_csv(checkpoint_log).to_csv(OUT/"tables"/"event_refinement_log.csv",index=False) if checkpoint_log.is_file() else pd.DataFrame().to_csv(OUT/"tables"/"event_refinement_log.csv",index=False)
    pd.read_csv(checkpoint_runs).to_csv(OUT/"tables"/"event_solver_runs.csv",index=False) if checkpoint_runs.is_file() else pd.DataFrame().to_csv(OUT/"tables"/"event_solver_runs.csv",index=False)
    return all_events
