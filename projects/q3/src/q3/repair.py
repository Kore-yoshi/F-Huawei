"""Exact neighboring-budget feasibility audit and reproducible continuation repair."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd

from .bridge import Bridge,Scenario
from .common import OUT,sha256,save_json
from .hull_solver import Start,solve_start
from .reduced import ReducedProblem
from .scenarios import _allocation_row,profile_s


def _recipe(wit,rid,P):
    z=wit[wit.run_id==rid]
    return z.weight.to_numpy(float)@P[z.atom_row_0based.to_numpy(int)]


def neighbor_audit(alloc,wit,bridge):
    rows=[]
    for (grid,cost,Lctx),g in alloc.groupby(["grid","cost","Lctx"]):
        ordered=list(g.sort_values("log10C").itertuples(index=False))
        scenario=Scenario(cost_name=cost,Lctx=int(Lctx))
        for i,target in enumerate(ordered):
            problem=ReducedProblem(bridge,scenario,float(target.budget_FLOPs))
            for j in [i-1,i+1]:
                if not 0<=j<len(ordered):continue
                source=ordered[j]
                p=_recipe(wit,source.run_id,bridge.P)
                e=problem.evaluate(p,float(source.s))
                rows.append(dict(target_run_id=target.run_id,source_run_id=source.run_id,grid=grid,cost=cost,Lctx=Lctx,
                                 target_log10C=target.log10C,source_log10C=source.log10C,
                                 selected_Loss=target.Loss,source_feasible_Loss=e.Loss,
                                 feasible_improvement=target.Loss-e.Loss,
                                 violation=bool(e.Loss<target.Loss-1e-8)))
    return pd.DataFrame(rows)


def _backups():
    dest=OUT/"audit"/"pre_neighbor_repair"
    dest.mkdir(parents=True,exist_ok=True)
    files=["tables/optimal_allocations.csv","tables/optimal_recipes_long.csv","tables/recipe_hull_witness.csv",
           "models/recipe_hull_witness.npz","tables/solver_runs.csv","intermediate/solver_iterations.parquet",
           "intermediate/budget_branches.parquet","tables/quality_s_profiles.csv","tables/near_optimal_sets.csv"]
    records=[]
    for name in files:
        source=OUT/name
        if not source.is_file():raise FileNotFoundError(source)
        target=dest/source.name
        if not target.exists():shutil.copy2(source,target)
        records.append(dict(source=name,sha256_pre=sha256(target),backup=str(target.relative_to(OUT)).replace("\\","/")))
    save_json(dest/"backup_manifest.json",records)


def run():
    bridge=Bridge();alloc=pd.read_csv(OUT/"tables"/"optimal_allocations.csv")
    wit=pd.read_csv(OUT/"tables"/"recipe_hull_witness.csv")
    before=neighbor_audit(alloc,wit,bridge)
    before_path=OUT/"tables"/"neighbor_feasible_audit_before.csv"
    if before.violation.any() or not before_path.is_file():before.to_csv(before_path,index=False)
    violations=before[before.violation].sort_values("feasible_improvement",ascending=False)
    if not len(violations):
        before.to_csv(OUT/"tables"/"neighbor_feasible_audit_after.csv",index=False)
        diff_path=OUT/"tables"/"neighbor_repair_diff.csv"
        if not diff_path.is_file():
            pd.DataFrame(columns=["run_id","source_run_id","old_Loss","new_Loss","improvement","status"]).to_csv(diff_path,index=False)
        return dict(violations_before=0,repaired=0,violations_after=0,prior_repairs_preserved=True)
    _backups()
    rec=pd.read_csv(OUT/"tables"/"optimal_recipes_long.csv")
    solver=pd.read_csv(OUT/"tables"/"solver_runs.csv")
    iterations=pd.read_parquet(OUT/"intermediate"/"solver_iterations.parquet")
    branches=pd.read_parquet(OUT/"intermediate"/"budget_branches.parquet")
    profiles=pd.read_csv(OUT/"tables"/"quality_s_profiles.csv")
    near=pd.read_csv(OUT/"tables"/"near_optimal_sets.csv")
    log=[];added_runs=[];added_iter=[];added_branches=[]
    for repair_pass in range(20):
        violations=neighbor_audit(alloc,wit,bridge)
        violations=violations[violations.violation].sort_values("feasible_improvement",ascending=False)
        if not len(violations):break
        progress=0
        for rid,g in violations.groupby("target_run_id"):
            target=alloc.loc[alloc.run_id==rid].iloc[0]
            source=g.sort_values("feasible_improvement",ascending=False).iloc[0]
            z=wit[wit.run_id==source.source_run_id]
            start=Start("neighbor_budget_continuation",z.atom_row_0based.to_numpy(int).tolist(),z.weight.to_numpy(float).tolist(),
                        float(alloc.loc[alloc.run_id==source.source_run_id].iloc[0].s),"neighbor_repair")
            scenario=Scenario(cost_name=target.cost,Lctx=int(target.Lctx))
            problem=ReducedProblem(bridge,scenario,float(target.budget_FLOPs))
            solution,trace=solve_start(problem,start,gap_tol=1e-7,max_active=100,sqp_ftol=1e-14)
            if solution.eval is None or not solution.converged or solution.eval.Loss>=target.Loss-1e-8:
                log.append(dict(repair_pass=repair_pass,run_id=rid,source_run_id=source.source_run_id,old_Loss=target.Loss,
                                new_Loss=solution.eval.Loss if solution.eval else np.nan,improvement=np.nan,
                                status=f"unresolved:{solution.status}"))
                continue
            prof=profile_s(problem,solution.p)
            if prof["best_log_reducible"]<solution.value-1e-8:raise RuntimeError(f"quality profile improves repaired solution {rid}")
            row=_allocation_row(solution,problem,float(target.log10C),str(target.grid))
            idx=alloc.index[alloc.run_id==rid][0]
            for key,value in row.items():alloc.at[idx,key]=value
            rec=rec[rec.run_id!=rid]
            rec=pd.concat([rec,pd.DataFrame([dict(run_id=rid,domain=name,share=float(solution.p[i])) for i,name in enumerate(bridge.names)])],ignore_index=True)
            wit=wit[wit.run_id!=rid]
            wit=pd.concat([wit,pd.DataFrame([dict(run_id=rid,atom_row_0based=int(atom),
                                 A4_index=int(bridge.recipe_index[atom]),weight=float(weight))
                                 for atom,weight in zip(solution.atoms,solution.weights)])],ignore_index=True)
            mask=(profiles.grid==target.grid)&(profiles.scenario==scenario.key)&np.isclose(profiles.log10C,target.log10C)
            for key,value in dict(selected_loss=solution.eval.Loss,selected_s=solution.s,
                                  profile_improvement=solution.value-prof["best_log_reducible"],**prof).items():
                profiles.loc[mask,key]=value
            near=near[near.run_id!=rid]
            run_id=f"{rid}|neighbor_repair_pass{repair_pass}"
            runrow=solution.row(problem,run_id)|dict(pass_name="neighbor_repair",grid=target.grid,log10C=target.log10C,
                                                     extra_extrapolation=bool(target.extra_extrapolation))
            added_runs.append(runrow)
            added_branches.append(runrow|dict(p_json=json.dumps(solution.p.tolist()),atoms_json=json.dumps(solution.atoms),
                                              weights_json=json.dumps(solution.weights.tolist())))
            for step,item in enumerate(trace):
                added_iter.append(dict(grid=target.grid,pass_name="neighbor_repair",scenario=scenario.key,
                                       log10C=target.log10C,start_id=start.name,branch_id=start.branch_id,step=step,**item))
            log.append(dict(repair_pass=repair_pass,run_id=rid,source_run_id=source.source_run_id,old_Loss=target.Loss,
                            new_Loss=solution.eval.Loss,improvement=target.Loss-solution.eval.Loss,status="repaired_converged"))
            progress+=1
        if not progress:break
    diff=pd.DataFrame(log)
    if not len(diff) or not diff.status.eq("repaired_converged").all():
        diff.to_csv(OUT/"tables"/"neighbor_repair_diff.csv",index=False)
        raise RuntimeError("some feasible neighbor violations remain unresolved; original artifacts preserved in audit/pre_neighbor_repair")
    after=neighbor_audit(alloc,wit,bridge)
    after.to_csv(OUT/"tables"/"neighbor_feasible_audit_after.csv",index=False)
    if after.violation.any():raise RuntimeError("neighbor repair did not remove all feasible improvements")
    alloc.to_csv(OUT/"tables"/"optimal_allocations.csv",index=False)
    rec.to_csv(OUT/"tables"/"optimal_recipes_long.csv",index=False)
    wit.to_csv(OUT/"tables"/"recipe_hull_witness.csv",index=False)
    packed=[];indptr=[0]
    for rid in alloc.run_id:
        z=wit[wit.run_id==rid]
        packed.extend(zip(z.atom_row_0based.to_numpy(int),z.weight.to_numpy(float)))
        indptr.append(len(packed))
    np.savez_compressed(OUT/"models"/"recipe_hull_witness.npz",run_id=alloc.run_id.to_numpy(str),
        indptr=np.asarray(indptr,int),atom_row=np.array([x[0] for x in packed],int),
        weight=np.array([x[1] for x in packed],float),A4_index=bridge.recipe_index)
    pd.concat([solver,pd.DataFrame(added_runs)],ignore_index=True).to_csv(OUT/"tables"/"solver_runs.csv",index=False)
    pd.concat([iterations,pd.DataFrame(added_iter)],ignore_index=True).to_parquet(OUT/"intermediate"/"solver_iterations.parquet",index=False)
    pd.concat([branches,pd.DataFrame(added_branches)],ignore_index=True).to_parquet(OUT/"intermediate"/"budget_branches.parquet",index=False)
    profiles.to_csv(OUT/"tables"/"quality_s_profiles.csv",index=False)
    near.to_csv(OUT/"tables"/"near_optimal_sets.csv",index=False)
    diff.to_csv(OUT/"tables"/"neighbor_repair_diff.csv",index=False)
    return dict(violations_before=int(before.violation.sum()),repaired=len(diff),violations_after=int(after.violation.sum()),
                max_Loss_improvement=float(diff.improvement.max()))
