"""One-factor structural reoptimization and feasible policy regret."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from .bridge import Bridge,Scenario,MAIN
from .common import OUT
from .hull_solver import Start,make_starts,solve_multistart
from .reduced import ReducedProblem


ANCHORS=[1e19,1e22,1e24]


def _main_start(budget,alloc,wit,name="main_policy"):
    row=alloc.loc[(alloc.grid.eq("main"))&(alloc.cost.eq("exp"))&(alloc.Lctx.eq(2048))&(np.isclose(alloc.budget_FLOPs,budget,rtol=1e-9))].iloc[0]
    z=wit[wit.run_id.eq(row.run_id)]
    return Start(name,z.atom_row_0based.to_numpy(int).tolist(),z.weight.to_numpy(float).tolist(),float(row.s),"main_warm"),row


def _optimize(bridge,sc,C,warm:Start,seed):
    problem=ReducedProblem(bridge,sc,C)
    starts=make_starts(bridge,sc,seed=seed,anchor=False,include=[warm])
    best,runs,_=solve_multistart(problem,starts)
    if best is None or not best.converged:
        extra=make_starts(bridge,sc,seed=seed,anchor=True)
        best2,runs2,_=solve_multistart(problem,extra)
        runs+=runs2
        if best2 is not None and (best is None or best2.value<best.value):best=best2
    return problem,best,runs


def scenario_list():
    out=[]
    for eta in [0,.0001,.0004]:out.append((f"eta_{eta:g}","eta",Scenario(eta=eta)))
    for cost in ["exp","power","log"]:
        for rho in [.1,10]:out.append((f"rho_{cost}_{rho:g}","cost_scale",Scenario(cost_name=cost,cost_multiplier=rho)))
    for name in ["power","log"]:out.append((f"matched_{name}","matched_increment",Scenario(cost_name=name,matched_increment=True)))
    for xi in [.5,2]:out.append((f"xi_{xi:g}","quality_bridge",Scenario(xi=xi)))
    for lam in [0,.5]:out.append((f"lambda_{lam:g}","transport",Scenario(transport_lambda=lam)))
    out.append(("lambda_minus_1_pressure","reversal_pressure",Scenario(transport_lambda=-1)))
    for mapping in ["unknown_zero","unknown_one","unknown_domain_min","unknown_domain_max",
                    "bias_direct_minus_05","bias_direct_plus_05","bias_near_minus_05","bias_near_plus_05","bias_near_minus_10","bias_near_plus_10"]:
        out.append((f"mapping_{mapping}","mapping",Scenario(mapping=mapping)))
    return out


def run(bridge=None):
    bridge=bridge or Bridge()
    alloc=pd.read_csv(OUT/"tables"/"optimal_allocations.csv")
    wit=pd.read_csv(OUT/"tables"/"recipe_hull_witness.csv")
    rows=[];policy=[];run_rows=[]
    for name,axis,sc in scenario_list():
        for C in ANCHORS:
            warm,base_row=_main_start(C,alloc,wit)
            problem,best,runs=_optimize(bridge,sc,C,warm,20260923+int(np.log10(C)))
            if best is None or not best.converged:
                for i,z in enumerate(runs):run_rows.append(z.row(problem,f"sensitivity|{name}|{C:.0e}|{i}")|{"sensitivity":name,"axis":axis})
                rows.append(dict(sensitivity=name,axis=axis,budget=C,status="failed_or_unconverged"))
                continue
            p=np.asarray(warm.weights,float)@bridge.P[warm.atoms]
            s=float(base_row.s);N=float(base_row.N)
            q0=float(p@problem.qv);Q=q0+(1-q0)*s
            G=problem.cost.increment(Q,q0)
            D=C/(problem.a_ctx*N+G)
            policy_loss=bridge.predict_joint(N,D,Q,p,sc)
            if policy_loss<best.eval.Loss-1e-6*(best.eval.Loss-bridge.params.E):
                retry=make_starts(bridge,sc,seed=20260923+10000+int(np.log10(C)),anchor=True,include=[warm])
                _,more,_=solve_multistart(problem,retry)
                runs+=more
                good=[z for z in runs if z.converged]
                if good:best=min(good,key=lambda z:z.value)
            for i,z in enumerate(runs):run_rows.append(z.row(problem,f"sensitivity|{name}|{C:.0e}|{i}")|{"sensitivity":name,"axis":axis})
            e=best.eval
            rows.append(dict(sensitivity=name,axis=axis,budget=C,status="converged",cost=sc.cost_name,Lctx=sc.Lctx,eta=sc.eta,
                             cost_multiplier=sc.cost_multiplier,matched_increment=sc.matched_increment,
                             xi=sc.xi,transport_lambda=sc.transport_lambda,mapping=sc.mapping,
                             N=e.N,D=e.D,Q0=e.Q0,Q=e.Q,s=e.s,Loss=e.Loss,outer_gap=best.outer_gap,
                             Ctrain=e.train_cost,Cattention=e.attention_cost,Cquality=e.quality_cost,
                             p_json=json.dumps(best.p.tolist()),atoms_json=json.dumps(best.atoms),weights_json=json.dumps(best.weights.tolist()),
                             N_above_B1_max_factor=max(1.,e.N/(11.965825e9)),D_above_B1_max_factor=max(1.,e.D/(299.893e9)),
                             inside_B1_rectangle=bool(.070542e9<=e.N<=11.965825e9 and .134e9<=e.D<=299.893e9),
                             joint_observational_validation=False))
            # Deploy original N,p,s under new scenario; D adjusts to preserve the budget.
            regret=(policy_loss-e.Loss)/(e.Loss-bridge.params.E)
            policy.append(dict(sensitivity=name,axis=axis,budget=C,policy_N=N,policy_D_adjusted=D,
                               policy_Q0=q0,policy_Q=Q,policy_s=s,policy_Loss=policy_loss,
                               best_scenario_Loss=e.Loss,relative_regret=regret,
                               strategy="same_N_p_s_then_adjust_D_to_budget",feasible=True,
                               numerical_warning=bool(regret<-1e-6)))
        print(f"sensitivity {name} complete",flush=True)
    pd.DataFrame(rows).to_csv(OUT/"tables"/"sensitivity_allocations.csv",index=False)
    pd.DataFrame(policy).to_csv(OUT/"tables"/"feasible_policy_regret.csv",index=False)
    pd.DataFrame(run_rows).to_csv(OUT/"tables"/"sensitivity_solver_runs.csv",index=False)
    valid=pd.DataFrame(rows).query("status == 'converged'")
    env=valid.groupby(["axis","budget"]).Loss.agg(["min","max","count"]).reset_index()
    env["interval_type"]="unidentified_structural_scenario_envelope_not_CI"
    env.to_csv(OUT/"tables"/"structural_scenario_envelopes.csv",index=False)
    return valid
