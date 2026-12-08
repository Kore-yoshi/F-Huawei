"""Fixed diagnostic variants around the final Q4 model."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from scipy.special import expit,logit

from .common import OUT, RAW, Q3, SIX, T0, SEED, lscale, scale_coordinate, frozen_parameters, save_json
from .evolution import fit_model
from .frontier import TARGETS, fit_compute, potential


def run():
    train=pd.read_csv(OUT/"tables/evolution_training45.csv")
    pop=pd.read_csv(OUT/"tables/C4_compute_population.csv")
    main=json.loads((OUT/"models/evolution_main.json").read_text(encoding="utf-8"))
    comp=json.loads((OUT/"models/C4_compute_trend.json").read_text(encoding="utf-8"))
    pars=frozen_parameters()
    rows=[]
    def add(name,frame,**kw):
        try:
            fit=fit_model(frame,**kw)
            a,b,gamma=(fit["coefficients"] if fit["model"]=="scale_time" else [np.nan]*3)
            rows.append(dict(sensitivity=name,status="fitted",n=len(frame),groups=frame.family.nunique(),
                             a=a,b=b,gamma=gamma,objective=fit["objective"],bound_hit=fit["bound_hit"]))
        except Exception as exc:
            rows.append(dict(sensitivity=name,status=f"failed:{type(exc).__name__}:{exc}",n=len(frame)))
    for delta in (2.,8.):add(f"huber_delta_{delta:g}",train,delta=delta)
    for task in SIX:
        temp=train.copy();temp["leave_one_score"]=temp[SIX].drop(columns=task).mean(axis=1)
        add(f"leave_one_task_{task}",temp,target="leave_one_score")
    add("raw_row_weight",train,weight_mode="row")
    c4=pd.read_csv(RAW/"epoch_all_ai_models.csv",low_memory=False)
    train["org_date_batch"]=train.erow.map(c4.Organization).fillna(train.family).astype(str)+"|"+train.release.astype(str)
    add("organization_date_batch_weight",train,group_col="org_date_batch")
    add("exclude_derived_D",train[~train.D_rule.astype(str).str.contains("derived|compute",case=False,regex=True)])
    add("exclude_up_to_D",train[~train.D_rule.astype(str).str.contains("up.to|up_to",case=False,regex=True)])
    up=train.copy();mask=up.D_rule.astype(str).str.contains("up.to|up_to",case=False,regex=True)
    up.loc[mask,"D_cumulative"]*=.5
    up["L_scale"]=lscale(up.N_input,up.D_cumulative,pars);up["x"]=scale_coordinate(up.N_input,up.D_cumulative,pars)
    add("up_to_D_half",up)
    rawN=train.copy();rawN["N_input"]=pd.to_numeric(rawN.C4_N_raw,errors="raise")
    rawN["L_scale"]=lscale(rawN.N_input,rawN.D_cumulative,pars);rawN["x"]=scale_coordinate(rawN.N_input,rawN.D_cumulative,pars)
    add("C4_raw_N_alternative",rawN)
    for fam in sorted(train.family.unique()):add(f"leave_family_{fam}",train[~train.family.eq(fam)])
    for typ in ("pretrained","chat_finetuned","merge","continued","multimodal","other"):
        can=pd.read_csv(OUT/"tables/C1_canonical_models.csv")
        g=can[can.type_class.isin(["chat","finetuned"])] if typ=="chat_finetuned" else can[can.type_class.eq(typ)]
        rows.append(dict(sensitivity=f"type_population_{typ}",status="descriptive_only",n=len(g),
                         groups=np.nan,score_mean=g.S_mean6.mean(),score_max=g.S_mean6.max()))
    pd.DataFrame(rows).to_csv(OUT/"tables/fixed_evolution_sensitivities.csv",index=False)
    # Fixed openness, time, budget conversion and horizon scenarios are all retained.
    targ=pd.read_csv(OUT/"tables/frontier_target_dates.csv")
    targ=targ[targ.rhoC.isin([0.,.5,1.]) & targ.tau.isin([1.,2.,np.inf])]
    targ[["population","label","target_date","rhoC","tau","w","compute_conversion","potential_new_model","record_frontier"]].to_csv(
        OUT/"tables/fixed_forecast_sensitivity.csv",index=False)
    env=targ.groupby(["population","label"],as_index=False).record_frontier.agg(["min","max","count"]).reset_index()
    env["uncertainty_kind"]="rhoC_tau_compute_conversion_structural_envelope_not_CI"
    env.to_csv(OUT/"tables/frontier_structural_scenario_envelopes.csv",index=False)
    anchors=pd.read_csv(OUT/"tables/observed_record_anchors.csv")
    calibrated=targ[targ.rhoC.eq(.5)&targ.tau.eq(2.)&targ.compute_conversion.eq(1.)]
    weights={}
    for population,group in calibrated.groupby("population"):
        if group.w.isna().any() or group.w.nunique()!=1:
            raise ValueError(f"No unique record calibration for {population}")
        weights[population]=float(group.w.iloc[0])
    openrows=[]
    for row in anchors.itertuples():
        if pd.isna(row.S0):continue
        for label,target in TARGETS:
            h=(target-T0).days/365.25
            if row.population=="pretrained":
                grid=np.unique(np.r_[np.arange(0,h,1/12),h])
                pred=potential(grid,row.S0,comp["C0"],comp["gC"],main["b"],main["gamma"],pars,
                               tau=2.,w=weights[row.population])
                score=float(np.max(pred["potential"]))
                status="calibrated_pretrained"
            else:
                score=float(row.S0)
                status="hold_observed_record_insufficient_lineages"
            openrows.append(dict(population=row.population,open_rule=row.open_rule,label=label,
                                 S0=row.S0,record_frontier=max(row.S0,score),w=weights.get(row.population,0.),
                                 forecast_status=status,uncertainty_kind="openness_structural_scenario"))
    pd.DataFrame(openrows).to_csv(OUT/"tables/openness_sensitivity.csv",index=False)
    # Q3 structural cases are mapped at one fixed t; no Q3 optimization is invoked.
    q3struct=pd.read_csv(Q3/"tables/structural_scenario_envelopes.csv")
    te=(T0-pd.Timestamp("2023-01-01")).days/365.25
    reducible_min=q3struct["min"]-pars["E"]
    reducible_max=q3struct["max"]-pars["E"]
    if (reducible_min<=0).any() or (reducible_max<=0).any():
        raise ValueError("Q3 structural Loss must exceed frozen irreducible Loss E")
    q3struct["score_at_loss_min"]=100*expit(main["a"]-main["b"]*np.log(reducible_min)+main["gamma"]*te)
    q3struct["score_at_loss_max"]=100*expit(main["a"]-main["b"]*np.log(reducible_max)+main["gamma"]*te)
    q3struct["score_envelope_low"]=q3struct[["score_at_loss_min","score_at_loss_max"]].min(axis=1)
    q3struct["score_envelope_high"]=q3struct[["score_at_loss_min","score_at_loss_max"]].max(axis=1)
    q3struct["uncertainty_kind"]="Q3_unidentified_structural_scenario_envelope_not_CI"
    q3struct.to_csv(OUT/"tables/Q3_structural_score_envelopes.csv",index=False)
    # Correlated organization sensitivity: shared C4 organization weights across
    # overlapping population, with unmapped training rows retained separately.
    tr=train.copy();tr["shared_org"]=tr.erow.map(c4.Organization)
    tr["shared_org"]=tr.shared_org.fillna(tr.family).astype(str)
    overlap=set(tr.shared_org)&set(pop.org_group.astype(str))
    shared=dict(overlap_organizations=len(overlap),training_rows_with_shared_org=int(tr.shared_org.isin(overlap).sum()),
                status="fixed_correlated_weight_sensitivity",fully_joint_bootstrap=False)
    try:
        tr["shared_group"] = np.where(tr.shared_org.isin(overlap),tr.shared_org,tr.family)
        f=fit_model(tr,group_col="shared_group")
        c=fit_compute(pop,weight="org_year")
        shared.update(a=float(f["coefficients"][0]),b=float(f["coefficients"][1]),
                      gamma=float(f["coefficients"][2]),gC=c["gC"],C0=c["C0"])
    except Exception as exc:shared["status"]=f"failed:{type(exc).__name__}:{exc}"
    save_json(OUT/"models/shared_organization_sensitivity.json",shared)
    # The highest historical upload can strongly influence a record anchor.
    can=pd.read_csv(OUT/"tables/C1_canonical_models.csv")
    top=[]
    for typ,classes in (("pretrained",["pretrained"]),("chat_finetuned",["chat","finetuned"])):
        g=can[can.open_main.eq(True)&can.type_class.isin(classes)&can.S_mean6.notna()].sort_values("S_mean6",ascending=False)
        top.append(dict(population=typ,top_Model=g.iloc[0].Model_trim,top_score=g.iloc[0].S_mean6,
                        after_removing_top_Model=g.iloc[1].Model_trim,second_score=g.iloc[1].S_mean6,
                        record_drop=float(g.iloc[0].S_mean6-g.iloc[1].S_mean6),
                        uncertainty_kind="single_upload_influence_diagnostic"))
    pd.DataFrame(top).to_csv(OUT/"tables/record_top_upload_influence.csv",index=False)
    return dict(evolution_variants=len(rows),forecast_scenarios=len(targ),
                openness_scenarios=len(openrows),Q3_structure_rows=len(q3struct),shared_org=shared,
                n_failed=sum(str(row["status"]).startswith("failed:") for row in rows)
                         + int(str(shared["status"]).startswith("failed:")))
