"""Propagate predetermined six-task variants to contribution and all target dates."""
from __future__ import annotations

import hashlib
import json
import numpy as np
import pandas as pd

from .common import OUT,Q2,RAW,SIX,T0,frozen_parameters,lscale,scale_coordinate,save_json
from .evolution import fit_model
from .frontier import TARGETS,_raw_with_open,asof,potential
from .contribution_bootstrap import shapley


def _hash_frame(frame,fields):
    text=frame[fields].astype(str).to_csv(index=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _variant_frame(name,base,c4):
    f=base.copy(); fit_kwargs={}; weight="family"
    if name=="raw_row_weight":
        fit_kwargs["weight_mode"]="row"
        f["contribution_group"]=np.arange(len(f)).astype(str)
        weight="row_equal"
    elif name=="organization_date_batch_weight":
        group=f.erow.map(c4.Organization).fillna(f.family).astype(str)+"|"+f.release.astype(str)
        f["org_date_batch"]=group
        f["contribution_group"]=group
        fit_kwargs["group_col"]="org_date_batch";weight="organization_date_equal"
    elif name=="exclude_derived_D":
        f=f[~f.D_rule.astype(str).str.contains("derived|compute",case=False,regex=True)].copy()
    elif name=="exclude_up_to_D":
        f=f[~f.D_rule.astype(str).str.contains("up.to|up_to",case=False,regex=True)].copy()
    elif name=="up_to_D_half":
        mask=f.D_rule.astype(str).str.contains("up.to|up_to",case=False,regex=True)
        f.loc[mask,"D_cumulative"]*=.5
    elif name=="C4_raw_N_alternative":
        f["N_input"]=pd.to_numeric(f.C4_N_raw,errors="raise")
    elif name.startswith("leave_family_"):
        f=f[~f.family.eq(name.removeprefix("leave_family_"))].copy()
    elif name.startswith("huber_delta_"):
        fit_kwargs["delta"]=float(name.removeprefix("huber_delta_"))
    elif name!="main":
        raise ValueError(name)
    f["L_scale"]=lscale(f.N_input,f.D_cumulative,frozen_parameters())
    f["x"]=scale_coordinate(f.N_input,f.D_cumulative,frozen_parameters())
    if "contribution_group" not in f:f["contribution_group"]=f.family
    return f,fit_kwargs,weight


def _contribution(frame,coef,weight):
    q=frame.copy()
    if "contribution_group" in q:q["family"]=q.contribution_group
    return shapley(q,coef,frozen_parameters())


def _record_weight(population):
    if population == "chat_finetuned":
        return 0.
    grid=pd.read_csv(OUT/"tables/frontier_target_dates.csv")
    main=grid[grid.population.eq(population)&grid.rhoC.eq(.5)&grid.tau.eq(2.)&grid.compute_conversion.eq(1.)]
    if main.empty or main.w.isna().any() or main.w.nunique()!=1:
        raise ValueError(f"No unique calibrated record weight for {population}")
    return float(main.w.iloc[0])


def _forecast_rows(name,coef,comp,anchors,source_hash,source,metric="six_task",changed_factor=None):
    rows=[]
    for pop in ("pretrained","chat_finetuned"):
        S0=float(anchors[pop])
        w=_record_weight(pop)
        for label,target in TARGETS:
            h=(target-T0).days/365.25
            if pop == "pretrained":
                grid=np.unique(np.r_[np.arange(0,h,1/12),h])
                p=potential(grid,S0,comp["C0"],comp["gC"],coef[1],coef[2],frozen_parameters(),tau=2.,w=w)
                formal=float(p["potential"][-1])
                record=float(max(S0,np.max(p["potential"])))
                structural=float(p["structural_potential"][-1])
                structural_record=float(max(S0,np.max(p["structural_potential"])))
                status="calibrated_record_sensitivity"
            else:
                formal=np.nan
                record=S0
                structural=np.nan
                structural_record=np.nan
                status="hold_observed_record_insufficient_lineages"
            rows.append(dict(sensitivity=name,changed_factor=changed_factor or name,
                  frozen_factors="Q2_five_parameters|main_rhoC_0.5|main_tau_2|calibrated_w|compute_conversion_1|2025-03-13_origin",
                  coefficient_source=source,sample_ids_hash=source_hash,
                  metric=metric,population=pop,label=label,target_date=str(target.date()),
                  h_years=h,S0=S0,a=coef[0],b=coef[1],gamma=coef[2],
                  C0=comp["C0"],gC=comp["gC"],rhoC=.5,tau=2.,w=w,
                  potential_new_model=formal,structural_potential=structural,
                  record_frontier=record,structural_record_frontier=structural_record,
                  forecast_kind=status))
    return rows


def _main_anchors():
    a=pd.read_csv(OUT/"tables/observed_record_anchors.csv")
    a=a[a.open_rule.eq("open_main")]
    return a.set_index("population").S0.to_dict()


def _task_anchors(task):
    raw=_raw_with_open();c=asof(raw,T0)
    tasks=[x for x in SIX if x!=task]
    c["score5"]=c[tasks].mean(axis=1)
    result={}
    for pop,classes in (("pretrained",["pretrained"]),("chat_finetuned",["chat","finetuned"])):
        g=c[c.open_main.eq(True)&c.type_class.isin(classes)&c[tasks].notna().all(axis=1)]
        row=g.loc[g.score5.idxmax()]
        result[pop]=dict(S0=float(row.score5),Model=row.Model_trim,n=len(g))
    return result


def _monthly_draws(anchors):
    old=pd.read_csv(OUT/"tables/uncertainty_replicate_parameters.csv")
    q2=pd.read_csv(Q2/"tables/bootstrap_replicates.csv").set_index("replicate")
    rows=[];fails=[]
    for r in old.itertuples():
        rep=int(r.replicate)
        try:
            rep_rows=[]
            source_id=int(r.upstream_replicate)
            p=q2.loc[source_id]
            pars={k:float(p[k]) for k in ("E","A","B","alpha","beta")}
            for pop,S0 in anchors.items():
                w=_record_weight(pop)
                for label,target in TARGETS:
                    h=(target-T0).days/365.25
                    months=np.arange(0,h,1/12)
                    grid=np.unique(np.r_[months,h])
                    if pop == "pretrained":
                        p=potential(grid,S0,r.C0,r.gC,r.b,r.gamma,pars,tau=2.,w=w)
                        points=np.asarray(p["potential"],float)
                    else:
                        points=np.full(len(grid),S0,dtype=float)
                    record=float(max(S0,np.max(points)))
                    terminal=float(max(S0,points[-1]))
                    rep_rows.append(dict(replicate=rep,upstream_replicate=source_id,population=pop,label=label,
                                     target_date=str(target.date()),h_years=h,
                                     terminal_potential=float(points[-1]) if pop == "pretrained" else np.nan,
                                     endpoint_max_only=terminal,monthly_cumulative_record=record,
                                     difference_vs_endpoint=record-terminal,
                                     uncertainty_kind="conditional_grouped_parameter_draw_monthly_envelope"))
            rows.extend(rep_rows)
        except Exception as exc:
            fails.append(dict(replicate=rep,status=f"{type(exc).__name__}:{exc}"))
    pd.DataFrame(fails).to_csv(OUT/"logs/monthly_parameter_draw_failures.csv",index=False)
    d=pd.DataFrame(rows);d.to_csv(OUT/"tables/forecast_parameter_draws_v1_2.csv",index=False)
    summaries=[]
    for (pop,label),g in d.groupby(["population","label"]):
        summaries.append(dict(population=pop,label=label,n=len(g),
                   p025=float(g.monthly_cumulative_record.quantile(.025)),
                   median=float(g.monthly_cumulative_record.median()),
                   p975=float(g.monthly_cumulative_record.quantile(.975)),
                   uncertainty_kind="conditional_grouped_parameter_interval_not_future_coverage"))
    pd.DataFrame(summaries).to_csv(OUT/"tables/forecast_parameter_intervals_v1_2.csv",index=False)
    return dict(n_rows=len(d),failures=len(fails),nonzero_monthly_vs_endpoint=int((d.difference_vs_endpoint>1e-12).sum()))


def run():
    base=pd.read_csv(OUT/"tables/evolution_training45.csv")
    base["release"]=pd.to_datetime(base.release)
    c4=pd.read_csv(RAW/"epoch_all_ai_models.csv",low_memory=False)
    main=json.loads((OUT/"models/evolution_main.json").read_text(encoding="utf-8"))
    maincoef=np.array([main["a"],main["b"],main["gamma"]])
    comp=json.loads((OUT/"models/C4_compute_trend.json").read_text(encoding="utf-8"))
    anchors=_main_anchors()
    fixed=pd.read_csv(OUT/"tables/fixed_evolution_sensitivities.csv")
    evrows=[];contrib=[];forecasts=[];fails=[]
    variant_names=["main",*fixed[fixed.status.eq("fitted") & ~fixed.sensitivity.str.startswith("leave_one_task_")].sensitivity]
    for name in variant_names:
        try:
            f,kwargs,weight=_variant_frame(name,base,c4)
            if name=="main":coef=maincoef;source="models/evolution_main.json";replay_diff=0.
            else:
                row=fixed[fixed.sensitivity.eq(name)].iloc[0]
                coef=row[["a","b","gamma"]].to_numpy(float)
                refit=fit_model(f,**kwargs)["coefficients"]
                replay_diff=float(np.max(np.abs(coef-refit)))
                if replay_diff>1e-6:raise RuntimeError(f"stored coefficient not reproducible from variant frame: {replay_diff}")
                source="tables/fixed_evolution_sensitivities.csv"
            hsh=_hash_frame(f,["Model_lb","N_input","D_cumulative","S_mean6","contribution_group"])
            s=_contribution(f,coef,weight)
            contrib.append(dict(sensitivity=name,changed_factor=name,metric="six_task",status="propagated",
                                weighting=weight,coefficient_source=source,sample_ids_hash=hsh,
                                frozen_factors="Q2_parameters|C4_main_compute|main_record_anchors",**s))
            forecasts+=_forecast_rows(name,coef,comp,anchors,hsh,source)
            evrows.append(dict(sensitivity=name,n=len(f),groups=f.family.nunique(),weighting=weight,
                               sample_ids_hash=hsh,a=coef[0],b=coef[1],gamma=coef[2],
                               coefficient_replay_max_abs_difference=replay_diff,status="propagated"))
        except Exception as exc:
            fails.append(dict(sensitivity=name,branch="evolution",error=f"{type(exc).__name__}:{exc}"))
    compute=pd.read_csv(OUT/"tables/C4_compute_sensitivity.csv")
    mainhash=_hash_frame(base,["Model_lb","N_input","D_cumulative","S_mean6","family"])
    baseline_contrib=_contribution(base,maincoef,"family")
    for row in compute.itertuples():
        name=f"compute_{row.sensitivity}"
        if row.status!="fitted":
            fails.append(dict(sensitivity=name,branch="compute",error=row.status));continue
        c=dict(C0=float(row.C0),gC=float(row.gC))
        ids=hashlib.sha256(f"{row.sensitivity}|{row.n}|{row.organizations}|{row.weight}".encode()).hexdigest()
        contrib.append(dict(sensitivity=name,changed_factor="C4_compute_trend",metric="six_task",status="propagated",
                            weighting="family",coefficient_source="models/evolution_main.json",
                            sample_ids_hash=mainhash,compute_sample_ids_hash=ids,
                            contribution_unchanged_due_to_compute_only=True,
                            frozen_factors="Q2_parameters|Q4_main_evolution|main_record_anchors",**baseline_contrib))
        forecasts+=_forecast_rows(name,maincoef,c,anchors,ids,"tables/C4_compute_sensitivity.csv",
                                 changed_factor="C4_compute_trend")
    # Existing shared organization scenario varies weighting/group assumptions jointly.
    shared=json.loads((OUT/"models/shared_organization_sensitivity.json").read_text(encoding="utf-8"))
    if shared["status"]=="fixed_correlated_weight_sensitivity":
        try:
            f=base.copy();f["shared_org"]=f.erow.map(c4.Organization).fillna(f.family).astype(str)
            overlap=set(f.shared_org)&set(pd.read_csv(OUT/"tables/C4_compute_population.csv").org_group.astype(str))
            f["contribution_group"]=np.where(f.shared_org.isin(overlap),f.shared_org,f.family)
            coef=np.array([shared["a"],shared["b"],shared["gamma"]])
            hsh=_hash_frame(f,["Model_lb","N_input","D_cumulative","S_mean6","contribution_group"])
            contrib.append(dict(sensitivity="shared_organization_weight_and_group",changed_factor="shared_organization_weight_group_assumption",
                                metric="six_task",status="propagated",weighting="shared_organization_group",
                                coefficient_source="models/shared_organization_sensitivity.json",sample_ids_hash=hsh,
                                fully_joint_covariance_estimate=False,
                                frozen_factors="Q2_parameters|main_record_anchors",**_contribution(f,coef,"shared_org")))
            forecasts+=_forecast_rows("shared_organization_weight_and_group",coef,
                                      dict(C0=shared["C0"],gC=shared["gC"]),anchors,hsh,
                                      "models/shared_organization_sensitivity.json",
                                      changed_factor="shared_organization_weight_group_assumption")
        except Exception as exc:fails.append(dict(sensitivity="shared_organization",branch="joint_weight_assumption",error=str(exc)))
    # Six leave-one-task targets are different metrics and cannot enter the six-task envelope.
    task_rows=[];task_contrib=[];task_anchors=[]
    for omitted in SIX:
        name=f"leave_one_task_{omitted}"
        try:
            tasks=[x for x in SIX if x!=omitted]
            row=fixed[fixed.sensitivity.eq(name)].iloc[0]
            coef=row[["a","b","gamma"]].to_numpy(float)
            f=base.copy();f["S_mean6"]=f[tasks].mean(axis=1);f["contribution_group"]=f.family
            hsh=_hash_frame(f,["Model_lb","S_mean6","family"])
            anchor=_task_anchors(omitted)
            for pop,v in anchor.items():task_anchors.append(dict(omitted_task=omitted,population=pop,
                        metric_tasks="|".join(tasks),S0=v["S0"],Model=v["Model"],n=v["n"]))
            task_contrib.append(dict(sensitivity=name,metric="five_task_leave_one_out",omitted_task=omitted,
                       sample_ids_hash=hsh,**_contribution(f,coef,"family")))
            task_rows+=_forecast_rows(name,coef,comp,{p:v["S0"] for p,v in anchor.items()},hsh,
                                      "tables/fixed_evolution_sensitivities.csv",
                                      metric="five_task_leave_one_out",changed_factor="score_definition_and_record_anchor")
            for r in task_rows[-8:]:r["omitted_task"]=omitted;r["metric_tasks"]="|".join(tasks)
        except Exception as exc:fails.append(dict(sensitivity=name,branch="metric_definition",error=str(exc)))
    pd.DataFrame(evrows).to_csv(OUT/"tables/R4_evolution_variant_sources.csv",index=False)
    pd.DataFrame(contrib).to_csv(OUT/"tables/sensitivity_propagated_contributions.csv",index=False)
    same=pd.DataFrame(forecasts);same.to_csv(OUT/"tables/sensitivity_propagated_forecasts.csv",index=False)
    pd.DataFrame(task_anchors).to_csv(OUT/"tables/task_definition_record_anchors.csv",index=False)
    pd.DataFrame(task_contrib).to_csv(OUT/"tables/task_definition_contributions.csv",index=False)
    pd.DataFrame(task_rows).to_csv(OUT/"tables/task_definition_forecasts.csv",index=False)
    pd.DataFrame(fails).to_csv(OUT/"logs/R4_propagation_failures.csv",index=False)
    envelope=[]
    for (pop,label),g in same.groupby(["population","label"]):
        envelope.append(dict(population=pop,label=label,metric="six_task",scenario_count=len(g),
                        low=float(g.record_frontier.min()),high=float(g.record_frontier.max()),
                        structural_potential_low=float(g.structural_record_frontier.min()) if g.structural_record_frontier.notna().any() else np.nan,
                        structural_potential_high=float(g.structural_record_frontier.max()) if g.structural_record_frontier.notna().any() else np.nan,
                        included_axes="D_semantics|N_source|row_family_organization_weights|leave_family|C4_compute_quantile_population|shared_org_weight_group",
                        excluded_axes="five_task_metric_definition|parameter_draws|prediction_error_band",
                        uncertainty_kind="same_metric_single_factor_structural_envelope_not_CI"))
    pd.DataFrame(envelope).to_csv(OUT/"tables/structural_same_metric_envelopes_v1_2.csv",index=False)
    monthly=_monthly_draws(anchors)
    summary=dict(evolution_variants_propagated=len(evrows),compute_variants_propagated=int(compute.status.eq("fitted").sum()),
                 same_metric_forecast_rows=len(same),same_metric_contribution_rows=len(contrib),
                 five_task_forecast_rows=len(task_rows),failures=len(fails),monthly=monthly)
    save_json(OUT/"models/R4_propagation_summary.json",summary)
    return summary
