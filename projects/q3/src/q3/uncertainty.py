"""300 组参数重优化与 20 次参考重优化的调度、检查点和汇总。"""
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from .bridge import Bridge,MAIN,Parameters
from .common import OUT,Q1,Q2,SEED,sha256,save_json
from .resampling_inputs import _matched_draws,_reference_draws
from .uncertainty_solver import _main_starts,_solve,_event_window,_local_event,_checkpoint
ANCHORS=(1e19,1e22,1e24)

def _worker_init(out_dir,q1_dir,q2_dir):
    """Windows spawn 不继承运行时改写的模块路径。"""
    global OUT,Q1,Q2
    from . import common as c,bridge as bridge_module,resampling_inputs as inputs_module
    OUT=Path(out_dir);Q1=Path(q1_dir);Q2=Path(q2_dir)
    c.OUT=OUT;c.Q1=Q1;c.Q2=Q2
    bridge_module.Q1=Q1;bridge_module.Q2=Q2
    inputs_module.Q1=Q1;inputs_module.Q2=Q2

def _paired_job(task):
    replicate,params,beta,a,gamma,q2_fref,anchors,window,event_scan,cp=task
    local_rows=[];local_logs=[];local_grid=[];local_events=[];local_failed=[]
    try:
        bridge=Bridge(params=params,beta=beta,a=a,gamma=gamma)
        if not np.isclose(bridge.fref,q2_fref,rtol=1e-8,atol=1e-8):
            raise ValueError(f"replicate {replicate}: F_ref mismatch Q2 matched sample")
        solutions={}
        for C in ANCHORS:
            row,rr,sol=_solve(bridge,C,anchors[C],replicate,"paired_parameter",extra=False)
            row["Q2_F_ref_saved"]=q2_fref;local_rows.append(row);local_logs+=rr
            if sol is not None:solutions[C]=sol
        if event_scan:
            trace,event,rr=_local_event(bridge,replicate,"paired_parameter",window,solutions)
            local_grid+=trace;local_events.append(event);local_logs+=rr
    except Exception as exc:
        local_failed.append(dict(kind="paired_parameter",replicate=replicate,error=f"{type(exc).__name__}: {exc}"))
        local_rows=[];local_events=[]
        for C in ANCHORS:local_rows.append(dict(kind="paired_parameter",replicate=replicate,budget_FLOPs=C,status="failed_exception"))
        if event_scan:local_events.append(dict(kind="paired_parameter",replicate=replicate,status="failed_exception"))
    package=dict(rows=local_rows,logs=local_logs,event_grid=local_grid,events=local_events,failed=local_failed)
    _checkpoint(cp,package)
    return replicate,package

def _reference_job(task):
    replicate,means,anchors,cp=task
    local_rows=[];local_logs=[];local_failed=[]
    try:
        bridge=Bridge(ref_means=means)
        for C in ANCHORS:
            row,rr,_=_solve(bridge,C,anchors[C],replicate,"Q1_full_reference",extra=False)
            local_rows.append(row);local_logs+=rr
    except Exception as exc:
        local_failed.append(dict(kind="Q1_full_reference",replicate=replicate,error=f"{type(exc).__name__}: {exc}"))
        local_rows=[]
        for C in ANCHORS:local_rows.append(dict(kind="Q1_full_reference",replicate=replicate,budget_FLOPs=C,status="failed_exception"))
    package=dict(rows=local_rows,logs=local_logs,failed=local_failed)
    _checkpoint(cp,package)
    return replicate,package

def _collect_jobs(pool,job_fn,tasks,packages,total,label):
    futures={pool.submit(job_fn,task):task[0] for task in tasks}
    completed=len(packages)
    for future in as_completed(futures):
        replicate,package=future.result()
        packages[replicate]=package
        completed+=1
        if completed%25==0 or completed==total:
            print(f"{label} {completed}/{total}",flush=True)

def run(event_scan=True):
    alloc=pd.read_csv(OUT/"tables"/"optimal_allocations.csv")
    witness=pd.read_csv(OUT/"tables"/"recipe_hull_witness.csv")
    anchors={C:_main_starts(alloc,witness,C)[0] for C in ANCHORS}
    window=_event_window(alloc)
    checkpoint_dir=OUT/"intermediate"/"uncertainty_checkpoint"
    checkpoint_dir.mkdir(parents=True,exist_ok=True)
    identity=checkpoint_dir/"input_identity.json"
    current=dict(alloc_sha256=sha256(OUT/"tables"/"optimal_allocations.csv"),
                 witness_sha256=sha256(OUT/"tables"/"recipe_hull_witness.csv"),event_scan=bool(event_scan))
    if identity.is_file():
        if json.loads(identity.read_text(encoding="utf8"))!=current:raise RuntimeError("uncertainty checkpoint input identity mismatch")
    else:save_json(identity,current)
    rows=[];logs=[];event_grid=[];events=[];failed=[]
    paired_packages={};paired_tasks=[]
    for replicate,params,beta,a,gamma,q2_fref in _matched_draws():
        cp=checkpoint_dir/f"paired_{replicate:03d}.json"
        if cp.is_file():
            paired_packages[replicate]=json.loads(cp.read_text(encoding="utf8"))
        else:paired_tasks.append((replicate,params,beta,a,gamma,q2_fref,anchors,window,event_scan,cp))
    workers=min(8,os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers,initializer=_worker_init,
                             initargs=(str(OUT),str(Q1),str(Q2))) as pool:
        _collect_jobs(pool,_paired_job,paired_tasks,paired_packages,300,"paired parameter reoptimization")
        for replicate in range(300):
            package=paired_packages[replicate]
            rows+=package["rows"];logs+=package["logs"];event_grid+=package["event_grid"]
            events+=package["events"];failed+=package["failed"]
    pd.DataFrame(rows).to_csv(OUT/"tables"/"parameter_bootstrap_optima.csv",index=False)
    pd.DataFrame(rows).to_parquet(OUT/"intermediate"/"parameter_bootstrap_optima.parquet",index=False)
    pd.DataFrame(logs).to_csv(OUT/"tables"/"parameter_bootstrap_solver_runs.csv",index=False)
    pd.DataFrame(event_grid,columns=["kind","replicate","log10C","status","s","Loss","Q"]).to_csv(OUT/"tables"/"parameter_event_local_scan.csv",index=False)
    event_df=pd.DataFrame(events)
    event_df.to_csv(OUT/"tables"/"parameter_event_status.csv",index=False)
    observed=event_df[event_df.status=="observed_bracket"] if len(event_df) else pd.DataFrame()
    mids=(observed.log10C_lo+observed.log10C_hi)/2 if len(observed) else pd.Series(dtype=float)
    pd.DataFrame([dict(kind="paired_parameter",event="quality_upper_onset_local_window",
                       n_replicates=300,n_observed=len(mids),n_not_observed=int((event_df.status=="not_observed").sum()) if len(event_df) else 0,
                       n_failed=int((event_df.status=="failed_to_track").sum()) if len(event_df) else 0,
                       log10C_q025=float(mids.quantile(.025)) if len(mids) else np.nan,
                       log10C_median=float(mids.median()) if len(mids) else np.nan,
                       log10C_q975=float(mids.quantile(.975)) if len(mids) else np.nan,
                       interpretation="conditional_local_event_bracket_only_missing_events_retained")]).to_csv(
                           OUT/"tables"/"parameter_event_summary.csv",index=False)
    refrows=[];reflogs=[]
    reference_packages={};reference_tasks=[]
    for replicate,means in _reference_draws():
        cp=checkpoint_dir/f"reference_{replicate:02d}.json"
        if cp.is_file():reference_packages[replicate]=json.loads(cp.read_text(encoding="utf8"))
        else:reference_tasks.append((replicate,means,anchors,cp))
    with ProcessPoolExecutor(max_workers=workers,initializer=_worker_init,
                             initargs=(str(OUT),str(Q1),str(Q2))) as pool:
        _collect_jobs(pool,_reference_job,reference_tasks,reference_packages,20,"full-reference sensitivity")
    for replicate in range(1,21):
        package=reference_packages[replicate]
        refrows+=package["rows"];reflogs+=package["logs"];failed+=package["failed"]
    pd.DataFrame(refrows).to_csv(OUT/"tables"/"reference_resample_optima.csv",index=False)
    pd.DataFrame(refrows).to_parquet(OUT/"intermediate"/"reference_resample_optima.parquet",index=False)
    pd.DataFrame(reflogs).to_csv(OUT/"tables"/"reference_resample_solver_runs.csv",index=False)
    pd.DataFrame(failed,columns=["kind","replicate","error"]).to_csv(OUT/"tables"/"uncertainty_failures.csv",index=False)
    summary=[]
    for kind,df in [("paired_parameter",pd.DataFrame(rows)),("Q1_full_reference",pd.DataFrame(refrows))]:
        for C in ANCHORS:
            z=df[(df.budget_FLOPs==C)&(df.status=="converged")]
            for metric in ["Loss","N","D","Q","Q0"]:
                v=z[metric].to_numpy(float) if metric in z else np.array([])
                summary.append(dict(kind=kind,budget_FLOPs=C,metric=metric,n_valid=len(v),
                                    n_expected=300 if kind=="paired_parameter" else 20,
                                    q025=np.quantile(v,.025) if len(v) else np.nan,
                                    median=np.median(v) if len(v) else np.nan,
                                    q975=np.quantile(v,.975) if len(v) else np.nan,
                                    interval_label="conditional_parameter_quantile_not_total_CI" if kind=="paired_parameter" else "Q1_full_reference_sensitivity_quantile_not_CI"))
    pd.DataFrame(summary).to_csv(OUT/"tables"/"conditional_uncertainty_summary.csv",index=False)
    return pd.DataFrame(summary)
