"""Re-read every C8 JSON and analyze raw BBH/MATH/MUSR leaf metrics."""
from __future__ import annotations
import json
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from .common import OUT, RAW, SEED, SIX, save_json
FAMILIES = {
    "BBH": ("leaderboard_bbh_", "leaderboard_bbh", "acc_norm,none", 24),
    "MATH": ("leaderboard_math_", "leaderboard_math_hard", "exact_match,none", 7),
    "MUSR": ("leaderboard_musr_", "leaderboard_musr", "acc_norm,none", 3),
}
MOE_NAME = re.compile(r"(?:moe|mixtral|dbrx|deepseek-v2|switch|qwen1\.5-moe)", re.I)

from .task_reader import scan_raw
from .task_analysis import _stratified, _cohort_contrast, standardized_year_contrast

def run() -> dict:
    selected, leaves, groups, invalid = scan_raw()
    if len(invalid) != 4 or len(selected) != 1860:
        raise RuntimeError(f"C8 raw scan differs from expected: invalid={len(invalid)}, valid_dirs={len(selected)}")
    selected["Model_trim"] = selected.Model.astype(str).str.strip()
    selected.to_csv(OUT / "audit/C8_selected_directory_versions.csv", index=False)
    leaves.to_csv(OUT / "tables/C8_task_long.csv", index=False)
    groups.to_csv(OUT / "tables/C8_reaggregated.csv", index=False)
    invalid.to_csv(OUT / "audit/C8_invalid_json.csv", index=False)
    complete = groups[groups.complete.eq(True)]
    bad = complete[complete.micro_minus_raw_group.abs().gt(1e-8)]
    if len(bad):
        bad.to_csv(OUT / "audit/C8_group_mismatch.csv", index=False)
        raise RuntimeError(f"C8 effective-n group discrepancy in {len(bad)} rows")
    canon = selected.sort_values(["selected_stamp", "file"], kind="stable").drop_duplicates("Model_trim", keep="last")
    duplicates = selected[selected.Model_trim.duplicated(keep=False)].copy()
    duplicates["selected_model_level"] = duplicates.file.isin(canon.file)
    duplicates.to_csv(OUT / "audit/C8_duplicate_directories.csv", index=False)
    canon.to_csv(OUT / "tables/C8_canonical_models.csv", index=False)
    long_canonical = leaves[leaves.file.isin(canon.file)].copy()
    long_canonical.to_csv(OUT / "tables/C8_task_long_canonical.csv", index=False)
    strat = _stratified(long_canonical, canon)
    strat.to_csv(OUT / "tables/C8_BBH24_stratified.csv", index=False)
    contrast = _cohort_contrast(long_canonical, canon)
    contrast.to_csv(OUT / "tables/C8_BBH24_cohort_contrast.csv", index=False)
    standardized = standardized_year_contrast(long_canonical, canon)
    if standardized.task.nunique() != 24:
        raise RuntimeError("C8 BBH 标准化结果未覆盖 24 个叶任务")
    standardized.to_csv(OUT / "tables/C8_BBH24_standardized_year.csv", index=False)
    gcanon = groups[groups.file.isin(canon.file)]
    mm = gcanon[gcanon.family.isin(["MATH", "MUSR"])].copy()
    mm["macro_minus_micro"] = mm.macro - mm.micro
    mm.to_csv(OUT / "tables/C8_MATH_MUSR_macro_micro.csv", index=False)
    by_family = complete.groupby("family").agg(n=("Model", "size"),
               max_abs_group_error=("micro_minus_raw_group",lambda x:float(x.abs().max()))).reset_index()
    by_family.to_csv(OUT / "tables/C8_group_reconstruction_summary.csv", index=False)
    result = dict(json_files=len(list((RAW / "detailed_results").rglob("*.json"))),
                  invalid_json=len(invalid), valid_directories=len(selected),
                  distinct_models=len(canon), duplicate_directory_rows=len(duplicates),
                  complete_groups=by_family.set_index("family").n.to_dict(),
                  max_micro_group_error=float(complete.micro_minus_raw_group.abs().max()),
                  BBH24_tasks=contrast.task.nunique(),
                  BBH24_standardized_tasks=standardized.task.nunique(),
                  BBH24_standardized_supported=int(
                      standardized.status.eq("descriptive_common_support_standardized").sum()),
                  BBH24_common_type_size_strata=int(standardized.n_common_strata.max()),
                  BBH24_release_known=int(standardized.n_open_C1_with_C2_release.iloc[0]),
                  BBH24_C8_model_count=int(standardized.n_C8_BBH_models.iloc[0]))
    save_json(OUT / "audit/C8_summary.json", result)
    return result
