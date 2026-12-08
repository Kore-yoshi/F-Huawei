"""场景常量和运行参数记录；不是从数据拟合的新参数。"""
from .bridge import Bridge, Scenario, MAIN
from .common import OUT, SEED, save_json
from .costs import Cost, matched_multiplier
ANCHOR_LOGC={19.0,22.0,24.0}
CONTEXTS=[2048,4096,8192,32768,131072]
COST_NAMES=["exp","power","log"]

def write_definitions(bridge:Bridge):
    qref=bridge.q0(bridge.pref,"neutral")
    save_json(OUT/"audit"/"cost_functions.json",{
        "units":"FLOPs per token","eta":.0002,"Lcrit":30000,
        "exp":{"g":"1e7*exp(6Q)","g1":Cost("exp").g(1),"gp_ref":Cost("exp").gp(qref),"gpp_ref":Cost("exp").gpp(qref)},
        "power":{"g":"5e9*Q^4","g1":Cost("power").g(1),"gp_ref":Cost("power").gp(qref),"gpp_ref":Cost("power").gpp(qref)},
        "log":{"g":"2e9*log1p(10Q)","g1":Cost("log").g(1),"gp_ref":Cost("log").gp(qref),"gpp_ref":Cost("log").gpp(qref)},
        "matched_increment_multipliers":{x:matched_multiplier(x,qref) for x in COST_NAMES},
    })
    save_json(OUT/"audit"/"scenario_definitions.json",{
        "primary":{"cost":"exp","Lctx":2048,"xi":1,"transport_lambda":1,"mapping":"neutral","estimated":False},
        "cost_comparison":COST_NAMES,"contexts":CONTEXTS,"anchor_budgets":[1e19,1e22,1e24],
        "main_log10C":{"from":19,"to":24,"step":.05,"n":101},
        "diagnostic_log10C":{"from":17,"to":25,"step":.1,"n":81},
        "eta":[0,.0001,.0002,.0004],"cost_multipliers":[.1,1,10],
        "xi":[.5,1,2],"transport_lambda":[0,.5,1],"lambda_reversal_pressure":-1,
        "mapping":["neutral","unknown_zero","unknown_one","unknown_domain_min","unknown_domain_max",
                   "bias_direct_minus_05","bias_direct_plus_05","bias_near_minus_05","bias_near_plus_05","bias_near_minus_10","bias_near_plus_10"],
        "joint_observational_validation":False,"quality_bridge_identified":False,"transport_lambda_identified":False,"human_validation":"pending"})
    save_json(OUT/"models"/"solver_config.json",{
        "spec":"Q3-v1.0","seed":SEED,"inner":"Brent in log(N/1e9) with automatic numerical bracket",
        "outer":"active-set convex-mixture SLSQP with all-512 linear oracle",
        "outer_objective":"log(L-E)","SLSQP_ftol":1e-12,"SLSQP_maxiter":500,
        "main_outer_gap_tolerance":1e-6,"event_gap_tolerance":1e-7,"event_SLSQP_ftol":1e-14,
        "final_quality_s_profile_points":257,"event_log10C_width_target":1e-4,
        "anchor_seeds":[SEED,SEED+1,SEED+2],"forward_and_backward_continuation":True,
        "neighbor_budget_feasible_audit_and_repair":True,
        "nonconvex_global_certificate":False})

