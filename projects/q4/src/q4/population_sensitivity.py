"""Repair the three sensitivity data joins without changing Q4 main definitions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import OUT,HERE,T0,frozen_parameters,lscale,scale_coordinate,save_json
from .evolution import fit_model
from .frontier import _raw_with_open,record_at
from .sensitivity import run as run_fixed_sensitivity


def run():
    old=pd.read_csv(OUT/"tables/observed_record_anchors.csv")
    # This is a same-run before/after check, NOT a reconstructed v1.0 archive comparison.
    raw=_raw_with_open()
    updated=[];changes=[]
    for population in ("pretrained","chat_finetuned"):
        for rule in ("open_main","open_strict","open_wide_unknown"):
            new=record_at(raw,T0,population,rule)
            prior=old[old.population.eq(population)&old.open_rule.eq(rule)].iloc[0]
            if rule in ("open_main","open_strict") and (
                int(new["n_eligible"])!=int(prior.n_eligible) or not np.isclose(new["S0"],prior.S0)):
                raise RuntimeError(f"Frozen main/strict population changed: {population}/{rule}")
            updated.append(new)
            changes.append(dict(population=population,open_rule=rule,
                        baseline_kind="same_run_before_sensitivity",
                        old_n=int(prior.n_eligible),new_n=int(new["n_eligible"]),
                        old_S0=float(prior.S0),new_S0=float(new["S0"]),
                        changed_count=int(new["n_eligible"])-int(prior.n_eligible),
                        changed_point=float(new["S0"])-float(prior.S0)))
    pd.DataFrame(updated).to_csv(OUT/"tables/observed_record_anchors.csv",index=False)
    pd.DataFrame(changes).to_csv(OUT/"audit/R3_open_population_impact.csv",index=False)
    canonical=pd.read_csv(OUT/"tables/C1_canonical_models.csv")
    canonical["submit"]=pd.to_datetime(canonical.submit,errors="coerce")
    rows=[]
    for pop,types in (("pretrained",["pretrained"]),("chat_finetuned",["chat","finetuned"]),
                      ("merge",["merge"]),("continued",["continued"]),
                      ("multimodal",["multimodal"]),("other",["other"])):
        allrows=canonical[canonical.type_class.isin(types)]
        restricted=allrows[allrows.open_main.eq(True)&allrows.submit.le(T0)]
        for definition,g in (("all_canonical_no_open_or_date_filter",allrows),
                             ("main_open_and_submission_at_archive_cutoff",restricted)):
            rows.append(dict(population=pop,member_types="|".join(types),definition=definition,
                             n=len(g),score_mean=g.S_mean6.mean(),score_max=g.S_mean6.max()))
    pd.DataFrame(rows).to_csv(OUT/"tables/R3_type_population_counts.csv",index=False)
    train=pd.read_csv(OUT/"tables/evolution_training45.csv")
    alt=train.copy()
    alt["N_input"]=pd.to_numeric(alt.C4_N_raw,errors="raise")
    if alt.N_input.isna().any() or (alt.N_input<=0).any():raise RuntimeError("C4 raw N missing/nonpositive")
    alt["L_scale"]=lscale(alt.N_input,alt.D_cumulative,frozen_parameters())
    alt["x"]=scale_coordinate(alt.N_input,alt.D_cumulative,frozen_parameters())
    fit=fit_model(alt)
    source=pd.DataFrame(dict(Model_lb=train.Model_lb,main_N_source=train.N_source,
                      main_N_original_parameters=train.N_input,C1_N_B=train.N_B,
                      C4_N_raw_original_parameters=alt.N_input,
                      alternate_source="verified_C4_N_raw_no_extra_1e9",
                      main_L_scale=train.L_scale,alternate_L_scale=alt.L_scale))
    source.to_csv(OUT/"tables/R3_C4_N_field_sources.csv",index=False)
    summary=dict(corrected_C4_N_coefficients=list(map(float,fit["coefficients"])),
                 old_wrong_C1_N_branch="N_B*1e9",corrected_source="C4_N_raw_original_parameters",
                 main_N_unchanged=True,corrected_wide_counts={r["population"]:r["new_n"] for r in changes if r["open_rule"]=="open_wide_unknown"},
                 composite_chat_types=["chat","finetuned"])
    save_json(OUT/"models/R3_field_and_population_repairs.json",summary)
    fixed=run_fixed_sensitivity()
    return summary|dict(fixed_sensitivity_variants=fixed["evolution_variants"],
                        n_failed=int(fixed.get("n_failed",0)))
