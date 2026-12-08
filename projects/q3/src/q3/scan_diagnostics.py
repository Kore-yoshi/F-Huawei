"""质量 s 剖面、起点构造、求解日志与单个配置的结果行。"""
import json
import numpy as np
from .bridge import Bridge
from .common import SEED
from .hull_solver import make_starts
from .reduced import ReducedProblem

def profile_s(problem:ReducedProblem,p,n=257):
    from scipy.optimize import minimize_scalar
    xs=np.linspace(0,1,n)
    values=np.array([problem.evaluate(p,float(s)).log_reducible for s in xs])
    candidates=[(float(values[0]),0.),(float(values[-1]),1.)]
    valleys=np.flatnonzero((values[1:-1]<=values[:-2])&(values[1:-1]<=values[2:]))+1
    for ix in valleys:
        lo=float(xs[ix-1]);hi=float(xs[ix+1])
        opt=minimize_scalar(lambda s:problem.evaluate(p,float(s)).log_reducible,bounds=(lo,hi),method="bounded",
                            options={"xatol":1e-11,"maxiter":200})
        if opt.success:candidates.append((float(opt.fun),float(opt.x)))
    value,s=min(candidates)
    return dict(best_log_reducible=value,best_s=s,n_grid=n,n_local_valleys=len(valleys),
                endpoint_s0=float(values[0]),endpoint_s1=float(values[-1]),
                max_grid_step=1/(n-1))


def _anchor_starts(bridge,scenario):
    out=make_starts(bridge,scenario,seed=SEED,anchor=True)
    for seed in [SEED+1,SEED+2]:
        more=make_starts(bridge,scenario,seed=seed,anchor=True)
        random=[x for x in more if x.name=="random_mix"]
        if random:
            random[0].name=f"random_mix_seed{seed}"
            out.extend(random)
    return out


def _top_distinct(runs,k=2):
    good=sorted((x for x in runs if x.converged),key=lambda x:x.value)
    chosen=[]
    for sol in good:
        if all(abs(sol.eval.Q-other.eval.Q)>.005 or .5*np.abs(sol.p-other.p).sum()>.02 for other in chosen):
            chosen.append(sol)
            if len(chosen)>=k:break
    return chosen


def _record(runs,traces,problem,pass_name,grid_label,logC,run_rows,iteration_rows,branch_rows):
    for j,sol in enumerate(runs):
        rid=f"{grid_label}|{problem.scenario.cost_name}|L{problem.scenario.Lctx}|c{logC:.5f}|{pass_name}|{j}"
        row=sol.row(problem,rid)|{"pass":pass_name,"grid":grid_label,"log10C":logC,"extra_extrapolation":bool(logC<19 or logC>24)}
        run_rows.append(row)
        if sol.eval is not None:
            branch_rows.append(row|{"p_json":json.dumps(sol.p.tolist()),"atoms_json":json.dumps(sol.atoms),"weights_json":json.dumps(sol.weights.tolist())})
    for trace in traces:
        iteration_rows.append(dict(grid=grid_label,pass_name=pass_name,scenario=problem.scenario.key,log10C=logC,**trace))


def _allocation_row(sol,problem,logC,grid_label):
    e=sol.eval;b=problem.bridge;sc=problem.scenario
    nB=e.N/1e9;dB=e.D/1e9
    Nlo,Nhi=.070542,11.965825;Dlo,Dhi=.134,299.893
    return dict(run_id=f"{grid_label}|{sc.cost_name}|L{sc.Lctx}|c{logC:.5f}",grid=grid_label,cost=sc.cost_name,Lctx=sc.Lctx,
        eta=sc.eta,cost_multiplier=sc.cost_multiplier,matched_increment=sc.matched_increment,
        xi=sc.xi,transport_lambda=sc.transport_lambda,mapping=sc.mapping,
        log10C=logC,budget_FLOPs=problem.C,N=e.N,N_B=nB,D=e.D,D_B=dB,Q0=e.Q0,Q=e.Q,s=e.s,
        Loss=e.Loss,reducible_Loss=e.Loss-b.params.E,log_reducible=e.log_reducible,
        F_A=e.F_A,F_ref=b.fref,M=e.M,G_FLOPs_per_token=e.G,K_FLOPs_per_token=e.K,
        Ctrain=e.train_cost,Cattention=e.attention_cost,Cquality=e.quality_cost,Ctotal=e.train_cost+e.attention_cost+e.quality_cost,
        strain=e.train_share,sattn=e.attention_share,squality=e.quality_share,unused_budget=max(0.,problem.C-(e.train_cost+e.attention_cost+e.quality_cost)),
        shadow_price=e.shadow_price,budget_relative_residual=sol.budget_relative_residual,
        inner_root_residual=e.root_residual,outer_gap=sol.outer_gap,fw_gap=sol.fw_gap,s_gap=sol.s_gap,
        p_hull_certificate=True,p_sum=float(sol.p.sum()),p_min=float(sol.p.min()),n_active_atoms=len(sol.atoms),
        N_above_B1_max_factor=max(1.,nB/Nhi),N_below_B1_min_factor=max(1.,Nlo/nB),
        D_above_B1_max_factor=max(1.,dB/Dhi),D_below_B1_min_factor=max(1.,Dlo/dB),
        N_above_B6_max_factor=max(1.,nB/11.97),D_above_B6_max_factor=max(1.,dB/600),
        inside_B1_rectangle=bool(Nlo<=nB<=Nhi and Dlo<=dB<=Dhi),
        inside_B6_rectangle=bool(.07<=nB<=11.97 and 10<=dB<=600),
        Q_A_power_xi_inside_B6_numeric_range=bool(.1<=e.Q**sc.xi<=1),
        joint_observational_validation=False,quality_bridge_identified=False,transport_lambda_identified=False,
        human_validation="pending",extra_extrapolation=bool(logC<19 or logC>24),
        numerical_claim="best_found_conditional_nonconvex")

