"""Q4 tables, figures, named interface, integrated interpretation."""
from __future__ import annotations
import json
import shutil
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .common import OUT, HERE, T0, SEED, save_json



def _variable_dictionary():
    rows=[
        ("N","original parameter count","Q2/C6 High; C4 reviewed crosswalk","C4 N may describe total MoE parameters"),
        ("D_seen","cumulative training tokens","C4 notes/rules","not corpus size when repeated epochs"),
        ("QA","Q1 quality coordinate","Q1 frozen interface","not Q2 observed QB"),
        ("QB","Q2 quality coordinate","Q2 frozen interface","QA and QB are distinct"),
        ("p","17 domain recipe proportions","Q1/Q3 frozen order","convex-hull support is conditional"),
        ("Loss","cross-entropy reference","Q2 frozen coefficients","Q3 and C6 loss comparability limited"),
        ("x","negative log reducible pure-scale Loss relative to c_ref=1","Q2 frozen N,D scale coefficients","historical attribution uses verified N,D only"),
        ("S","six task arithmetic mean, 0–100","C1","one model record, no missing score fill"),
        ("Ctrain","6ND dense training FLOPs equivalent","Q2 analytic quantity scenario","distinct from C4 reported and Q3 total"),
        ("Ctotal","Q3 three-component FLOPs","Q3 frozen output","not C4 training compute"),
        ("t","years from 2023-01-01 publication","C4","submission is a separate availability axis"),
        ("h","years after 2025-03-13 archive origin","Q4","2026 origin forecasts include archive gap"),
        ("tau","years of non-scale trend damping","Q4 structural scenario","main value 2; sensitivity values 1 and infinity"),
        ("w","historical record increment calibration, 0 to 1","Q4 mature three-month backtests","zero when fewer than three independent mature windows"),
    ]
    pd.DataFrame(rows,columns=["variable","definition_unit","source","limitation"]).to_csv(OUT/"tables/F_variable_dictionary.csv",index=False)


def _processing_inventory():
    rows=[
        ("C1","leaderboard_cleaned.csv","main six-task scores and submission dates","latest valid row after each origin cutoff"),
        ("C2","leaderboard_enhanced.csv","identity/license/type check","C1 overlap; no double count"),
        ("C3","leaderboard_extended_timeseries.csv","historical audit","26 heterogeneous Historical rows quarantined"),
        ("C4","epoch_all_ai_models.csv","reviewed N,D,release,compute,organization","49 identity checks; 45 evolution; 240 compute"),
        ("C5","loss_benchmark_bridge.csv","subset identity check","C6 overlap; no external validation"),
        ("C6","loss_benchmark_bridge_expanded.csv","High 7 empirical and Medium 68 diagnostic","source stratification retained"),
        ("C7","model_architecture_metadata.csv","Q3 context only","Q3 frozen outputs read; no Q4 context optimization"),
        ("C8","detailed_results/*.json","all raw task metrics","all 1958 JSON parsed or logged; version and model dedupe"),
        ("C9","data/train-00000-of-00001.parquet","C1-equivalent role per specification","not independently weighted or parsed for Q4"),
        ("C10","pythia*_eval_details/README.md","evaluation provenance","seven READMEs inspected; no new validation population"),
    ]
    pd.DataFrame(rows,columns=["attachment","raw_path","Q4_use","processing_rule"]).to_csv(
        OUT/"audit/data_processing_inventory.csv",index=False)
    save_json(OUT/"audit/run_config.json",dict(version="Q4-v1.2-final-model",seed=SEED,
        archive_origin="2025-03-13",score_tasks=["IFEval","BBH","MATH Lvl 5","GPQA","MUSR","MMLU-PRO"],
        evolution_population="reviewed_pretrained_45_15families",
        evolution_loss="score_scale_pseudo_huber",evolution_delta=4.,
        compute_population="reviewed_language_open_240",
        compute_quantile=.9,compute_alpha=.001,main_rhoC=.5,main_tau_years=2.,
        calibration_candidates=[0.,.25,.5,.75,1.],calibration_horizon_months=3,
        calibration_min_independent_windows=3,
        compute_conversion=1.,bootstrap_replicates=500,reference_high_n=7,
        empirical_high_minmax_extrapolation=False,prior_questions_read_only=True))
