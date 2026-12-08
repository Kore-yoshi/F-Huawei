"""三种成本、五档上下文的正反向预算扫描。"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import numpy as np
import pandas as pd
from .bridge import Bridge, Scenario, MAIN
from .common import OUT,SEED
from .scenario_definitions import ANCHOR_LOGC,CONTEXTS,COST_NAMES,write_definitions
from .scan_diagnostics import profile_s,_anchor_starts,_top_distinct,_record,_allocation_row
from .hull_solver import from_solution,make_starts,solve_multistart,solve_start
from .reduced import ReducedProblem

def _scan_scenario(job):
    """A whole scenario is independent; keep continuation within it sequential."""
    bridge,grid_label,logs,scenario=job
    run_rows=[];iteration_rows=[];branch_rows=[];alloc=[];recipe_rows=[];witness_rows=[];near=[];profile_rows=[]
    warnings=[]
    indexed={float(c):[] for c in logs}
    for pass_name,sequence in [("forward",logs),("backward",logs[::-1])]:
        previous=[]
        for logC in sequence:
            logC=float(logC);problem=ReducedProblem(bridge,scenario,10**logC)
            anchor=bool(any(abs(logC-a)<1e-8 for a in ANCHOR_LOGC))
            if pass_name=="forward" and anchor:
                warm=[from_solution(x,f"forward_anchor_warm{k}_{logC:.3f}",f"forward_branch{k}") for k,x in enumerate(previous[:2])]
                starts=_anchor_starts(bridge,scenario)+warm
            else:
                warm=[from_solution(x,f"{pass_name}_warm{k}_{logC:.3f}",f"{pass_name}_branch{k}") for k,x in enumerate(previous[:2])]
                starts=make_starts(bridge,scenario,seed=SEED+round(logC*100)+int(pass_name=="backward"),anchor=False,include=warm)
                if anchor and pass_name=="backward":starts+=_anchor_starts(bridge,scenario)[:3]
            best,runs,traces=solve_multistart(problem,starts)
            _record(runs,traces,problem,pass_name,grid_label,logC,run_rows,iteration_rows,branch_rows)
            indexed[logC].extend(runs)
            previous=_top_distinct(runs+indexed[logC],2)
    for logC in logs:
        logC=float(logC);problem=ReducedProblem(bridge,scenario,10**logC)
        runs=indexed[logC];good=[x for x in runs if x.converged]
        if not good:
            warnings.append(dict(grid=grid_label,scenario=scenario.key,log10C=logC,status="no_converged_start"))
            continue
        best=min(good,key=lambda x:x.value)
        profile=profile_s(problem,best.p)
        if profile["best_log_reducible"]<best.value-1e-9:
            restart=from_solution(best,f"profile_restart_{logC:.4f}","profile")
            restart.s=profile["best_s"]
            improved,trace=solve_start(problem,restart,gap_tol=1e-7 if logC in ANCHOR_LOGC else 1e-6)
            _record([improved],[dict(start_id=restart.name,branch_id=restart.branch_id,step=j,**x) for j,x in enumerate(trace)],problem,"profile_restart",grid_label,logC,run_rows,iteration_rows,branch_rows)
            if improved.converged and improved.value<best.value:
                best=improved
                profile=profile_s(problem,best.p)
        profile_rows.append(dict(grid=grid_label,scenario=scenario.key,log10C=logC,selected_loss=best.eval.Loss,
                                 selected_s=best.s,profile_improvement=best.value-profile["best_log_reducible"],**profile))
        row=_allocation_row(best,problem,logC,grid_label)
        alloc.append(row)
        for i,name in enumerate(bridge.names):recipe_rows.append(dict(run_id=row["run_id"],domain=name,share=best.p[i]))
        for atom,weight in zip(best.atoms,best.weights):
            witness_rows.append(dict(run_id=row["run_id"],atom_row_0based=int(atom),A4_index=int(bridge.recipe_index[atom]),weight=float(weight)))
        for other in good:
            rel=(other.eval.Loss-best.eval.Loss)/(best.eval.Loss-bridge.params.E)
            tv=.5*np.abs(other.p-best.p).sum()
            if rel<=1e-6 and (tv>=.05 or abs(other.eval.Q-best.eval.Q)>=.01):
                near.append(dict(run_id=row["run_id"],other_start=other.start.name,relative_reducible_gap=rel,
                                 p_TV=tv,Q_difference=abs(other.eval.Q-best.eval.Q),interpretation="near_optimal_structure_uncertain"))
    return run_rows,iteration_rows,branch_rows,alloc,recipe_rows,witness_rows,near,profile_rows,warnings

def optimize_scan(bridge=None,quick=False,workers=None):
    bridge=bridge or Bridge();write_definitions(bridge)
    scenarios=[Scenario(cost_name=cost,Lctx=L) for cost in COST_NAMES for L in CONTEXTS]
    grids=[("main",np.round(np.linspace(19,24,101),10),scenarios),
           ("diagnostic",np.round(np.linspace(17,25,81),10),[MAIN])]
    if quick:grids=[("quick",np.array([19.,22.,24.]),[MAIN])]
    jobs=[(bridge,grid_label,logs,scenario) for grid_label,logs,scenario_list in grids for scenario in scenario_list]
    if workers is None:workers=1 if quick else min(8,max(1,(os.cpu_count() or 1)//2))
    if workers<1:raise ValueError("workers must be positive")
    if workers==1:
        results=[_scan_scenario(job) for job in jobs]
        for _,grid_label,_,scenario in jobs:
            print(f"scan {grid_label} {scenario.cost_name} L={scenario.Lctx} complete",flush=True)
    else:
        results=[None]*len(jobs)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            future_index={pool.submit(_scan_scenario,job):i for i,job in enumerate(jobs)}
            for future in as_completed(future_index):
                i=future_index[future]
                results[i]=future.result()
                _,grid_label,_,scenario=jobs[i]
                print(f"scan {grid_label} {scenario.cost_name} L={scenario.Lctx} complete ({i+1}/{len(jobs)})",flush=True)
    run_rows=[];iteration_rows=[];branch_rows=[];alloc=[];recipe_rows=[];witness_rows=[];near=[];profile_rows=[];warnings=[]
    for result in results:
        for target,source in zip((run_rows,iteration_rows,branch_rows,alloc,recipe_rows,witness_rows,near,profile_rows,warnings),result):
            target.extend(source)
    allocations=pd.DataFrame(alloc)
    allocations.to_csv(OUT/"tables"/"optimal_allocations.csv",index=False)
    pd.DataFrame(recipe_rows).to_csv(OUT/"tables"/"optimal_recipes_long.csv",index=False)
    wit=pd.DataFrame(witness_rows);wit.to_csv(OUT/"tables"/"recipe_hull_witness.csv",index=False)
    packed=[];indptr=[0]
    for rid in allocations.run_id:
        z=wit[wit.run_id.eq(rid)]
        packed.extend(zip(z.atom_row_0based.to_numpy(int),z.weight.to_numpy(float)))
        indptr.append(len(packed))
    np.savez_compressed(OUT/"models"/"recipe_hull_witness.npz",run_id=allocations.run_id.to_numpy(str),
        indptr=np.asarray(indptr,int),atom_row=np.array([x[0] for x in packed],int),weight=np.array([x[1] for x in packed],float),
        A4_index=bridge.recipe_index)
    pd.DataFrame(run_rows).to_csv(OUT/"tables"/"solver_runs.csv",index=False)
    pd.DataFrame(iteration_rows).to_parquet(OUT/"intermediate"/"solver_iterations.parquet",index=False)
    pd.DataFrame(branch_rows).to_parquet(OUT/"intermediate"/"budget_branches.parquet",index=False)
    pd.DataFrame(profile_rows).to_csv(OUT/"tables"/"quality_s_profiles.csv",index=False)
    pd.DataFrame(near,columns=["run_id","other_start","relative_reducible_gap","p_TV","Q_difference","interpretation"]).to_csv(OUT/"tables"/"near_optimal_sets.csv",index=False)
    pd.DataFrame(warnings,columns=["grid","scenario","log10C","status"]).to_csv(OUT/"tables"/"solver_failures.csv",index=False)
    return allocations
