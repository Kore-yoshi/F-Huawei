"""仅导出 Q3 最优配置接口；不生成图、不写正文、不启动优化。"""
import numpy as np
import pandas as pd
from .bridge import Bridge
from .common import OUT,Q1,Q2,sha256,save_json
from .report_data import read_table as _read

def run():
    bridge=Bridge();alloc=_read("optimal_allocations.csv")
    if alloc is None:raise FileNotFoundError("optimization scan must finish before report")
    main=alloc.query("grid == 'main' and cost == 'exp' and Lctx == 2048")
    anchors=main[main.log10C.isin([19.,22.,24.])].sort_values("log10C")
    if len(anchors)!=3:raise RuntimeError("all three principal anchors required")
    Q1hash=sha256(Q1/"models/q2_named_interface.json")
    Q2hash=sha256(Q2/"models/q3_named_interface.json")
    interface={
        "version":"Q3-v1.0","numerical_claim":"best_found_conditional_nonconvex_no_global_certificate",
        "objective":"minimize E+H(Q^xi)/H(Q0_z(p)^xi)*[A*(N/1e9)^(-alpha)+B*(D/1e11)^(-beta)*(F_A(p)/F_A(pref))^transport_lambda]",
        "cost":"Ctotal=D*[(6+eta*Lctx)*N+g(Q)-g(Q0)]",
        "units":{"N":"original parameter count","D":"original token count","budget":"FLOPs","Q":"unitless [0,1]","N_scale":1e9,"D_scale":1e11},
        "parameters":vars(bridge.params),"quality_kappa":bridge.params.quality_kappa,
        "input_domains":bridge.names,"target_domains":bridge.targets,"p_ref":bridge.pref.tolist(),
        "Q1_interface_sha256":Q1hash,"Q2_interface_sha256":Q2hash,
        "Q1_training_recipes_sha256":sha256(Q1/"intermediate/paired_train_1m.parquet"),
        "Q1_mapping_sha256":sha256(Q1/"tables/mapping_assumptions.csv"),
        "Q1_quality_sha256":sha256(Q1/"tables/quality_domains.csv"),
        "Q1_version":"Q1-v2.1","Q2_version":"Q2-v1.0",
        "main_scenario":{"xi":1,"transport_lambda":1,"mapping":"neutral","cost":"exp","Lctx":2048,"eta":.0002,"status":"structural_assumption_not_estimated"},
        "mapping_unknown_count":11,
        "quality_mapping":[dict(input_domain=name,mapping_type=str(bridge.mapping.loc[name,"mapping_type"]),
                                quality_domain=(None if pd.isna(bridge.mapping.loc[name,"quality_domain"]) else str(bridge.mapping.loc[name,"quality_domain"])),
                                Q_point_assumed=(None if pd.isna(bridge.mapping.loc[name,"Q_point_assumed"]) else float(bridge.mapping.loc[name,"Q_point_assumed"])),
                                unknown_quality=bool(pd.isna(bridge.mapping.loc[name,"Q_point_assumed"]))) for name in bridge.names],
        "neutral_unknown_quality_assumption":float(bridge.quality.Q_mean.mean()),
        "hull":"convex hull of saved Q1 512 original training recipes",
        "optima_table":"tables/optimal_allocations.csv","recipes_table":"tables/optimal_recipes_long.csv",
        "convex_certificate":"models/recipe_hull_witness.npz","scenario_table":"tables/sensitivity_allocations.csv",
        "conditional_parameter_quantiles":"tables/conditional_uncertainty_summary.csv",
        "parameter_draws_source":"Q2-answer/outputs_q2_v1/models/bootstrap_parameters.npz paired by replicate with Q1-answer/outputs_q1_v2_1/models/fixed_hyperparameter_model_bootstrap300.npz",
        "reference_resampling_source":"Q1-answer/outputs_q1_v2_1/tables/quality_reference_refit_resample20.csv",
        "cost_functions":{"exp":"1e7*exp(6Q)","power":"5e9*Q^4","log":"2e9*log1p(10Q)"},
        "support":{"B1_N_B":[.070542,11.965825],"B1_D_B":[.134,299.893],"B6_N_B":[.07,11.97],"B6_D_B":[10,600],
                   "convex_hull_not_joint_observational_validation":True},
        "callable_implementation":{"bridge":"src/q3/bridge.py:Bridge.predict_joint",
                                   "budget_reduction":"src/q3/reduced.py:ReducedProblem.evaluate",
                                   "outer_gradients":"Eval.grad_p and Eval.grad_s with Q0 and cost chain terms",
                                   "numerical_optimizer":"src/q3/hull_solver.py:solve_multistart",
                                   "finite_substitution":"evaluate each new named recipe and its hull witness; do not infer a causal effect"},
        "warnings":["conditional structural optimization only","N/D beyond B1 or B6 are extrapolation",
                    "Q1 convex hull does not establish joint N/D/Q/p observational validation",
                    "quality QA scale is not automatically equivalent to native B quality"],
        "numerical_continuation_audit":{"repair_diff":"tables/neighbor_repair_diff.csv",
                                       "feasible_neighbor_after":"tables/neighbor_feasible_audit_after.csv",
                                       "pre_repair_backup":"audit/pre_neighbor_repair"},
        "anchor_optima":anchors[["budget_FLOPs","N","D","Q0","Q","s","Loss","run_id","inside_B1_rectangle"]].to_dict("records"),
        "quality_bridge_identified":False,"transport_lambda_identified":False,"joint_observational_validation":False,
        "human_validation":"pending","Q4_benchmark_prediction_included":False}
    interface["implementation"]="Q3-refactored-v1.0"
    interface["parameter_draws_source"]=str(Q2/"models/bootstrap_parameters.npz")+" paired by replicate with "+str(Q1/"models/fixed_hyperparameter_model_bootstrap300.npz")
    interface["reference_resampling_source"]=str(Q1/"tables/quality_reference_refit_resample20.csv")
    save_json(OUT/"models"/"q3_optima_interface.json",interface)
    save_json(OUT/"q3_optima_interface.json",interface)
    return interface
