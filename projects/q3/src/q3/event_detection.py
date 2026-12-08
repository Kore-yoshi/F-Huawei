"""只从预算扫描中提出四类事件候选，不把候选直接当作已证实转移。"""
import numpy as np
import pandas as pd
from .bridge import Bridge
from .common import OUT

def quality_state(row):
    if row.Q-row.Q0<=1e-6:return "Q_lower"
    if 1-row.Q<=1e-6:return "Q_upper"
    return "Q_interior"


def recipe_map():
    z=pd.read_csv(OUT/"tables"/"optimal_recipes_long.csv")
    return {key:g.set_index("domain").share for key,g in z.groupby("run_id")}


def detect_candidates():
    allocations=pd.read_csv(OUT/"tables"/"optimal_allocations.csv")
    names=Bridge().names
    recipes=recipe_map()
    rows=[];eid=0
    keys=["grid","cost","Lctx","eta","cost_multiplier","xi","transport_lambda","mapping","matched_increment"]
    for key,g in allocations.groupby(keys,dropna=False):
        g=g.sort_values("log10C")
        for left,right in zip(g.itertuples(index=False),list(g.itertuples(index=False))[1:]):
            lstate=quality_state(left);rstate=quality_state(right)
            lp=recipes[left.run_id].reindex(names).to_numpy(float)
            rp=recipes[right.run_id].reindex(names).to_numpy(float)
            tv=.5*np.abs(lp-rp).sum();dq=abs(right.Q-left.Q)
            base=dict(grid=left.grid,cost=left.cost,Lctx=left.Lctx,scenario_key="|".join(map(str,key)),
                      lo_log10C=left.log10C,hi_log10C=right.log10C,
                      left_run_id=left.run_id,right_run_id=right.run_id,
                      left_Loss=left.Loss,right_Loss=right.Loss,left_Q=left.Q,right_Q=right.Q,
                      left_quality_state=lstate,right_quality_state=rstate,
                      p_TV=tv,Q_change=dq)
            if lstate!=rstate:
                rows.append(dict(event_id=f"E{eid:05d}",event_type="A_quality_regime",status="candidate",**base));eid+=1
            # A coarse jump is a warning only. It must persist after refinement to become a branch event.
            if tv>=.05 or dq>=.01:
                rows.append(dict(event_id=f"E{eid:05d}",event_type="B_possible_branch_or_smooth",status="candidate",**base));eid+=1
            lmask=lp>1e-4;rmask=rp>1e-4
            if not np.array_equal(lmask,rmask):
                changed=[names[i] for i in np.flatnonzero(lmask!=rmask)]
                rows.append(dict(event_id=f"E{eid:05d}",event_type="C_domain_activation",status="candidate",
                                 domains="|".join(changed),**base));eid+=1
            for a,b,label in [(left.strain,left.squality,"train_vs_quality"),(left.sattn,left.squality,"attention_vs_quality")]:
                pass
            for nm,la,lb,ra,rb in [
                ("train_quality",left.strain,left.squality,right.strain,right.squality),
                ("attention_quality",left.sattn,left.squality,right.sattn,right.squality),
                ("train_attention",left.strain,left.sattn,right.strain,right.sattn)]:
                if (la-lb)*(ra-rb)<0:
                    rows.append(dict(event_id=f"E{eid:05d}",event_type="D_smooth_share_crossing",status="crossing_not_structural",
                                     share_pair=nm,**base));eid+=1
    out=pd.DataFrame(rows)
    out.to_csv(OUT/"tables"/"structural_event_candidates.csv",index=False)
    return out

