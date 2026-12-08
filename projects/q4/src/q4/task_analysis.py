"""Re-read every C8 JSON and analyze raw BBH/MATH/MUSR leaf metrics."""
from __future__ import annotations
import json
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from .common import OUT, RAW, SEED, SIX, T0, save_json
FAMILIES = {
    "BBH": ("leaderboard_bbh_", "leaderboard_bbh", "acc_norm,none", 24),
    "MATH": ("leaderboard_math_", "leaderboard_math_hard", "exact_match,none", 7),
    "MUSR": ("leaderboard_musr_", "leaderboard_musr", "acc_norm,none", 3),
}
MOE_NAME = re.compile(r"(?:moe|mixtral|dbrx|deepseek-v2|switch|qwen1\.5-moe)", re.I)



def _stratified(leaves: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    bb = leaves[leaves.family.eq("BBH")].copy()
    c1 = pd.read_csv(OUT / "tables/C1_canonical_models.csv")
    meta = c1[["Model_trim", "type_class", "#Params (B)", "open_main"]].rename(columns={"Model_trim": "Model"})
    bb = bb.merge(meta, on="Model", how="left", validate="many_to_one")
    bb = bb[bb.file.isin(selected.file)].copy()
    bb["size_band"] = pd.cut(pd.to_numeric(bb["#Params (B)"], errors="coerce"),
                             bins=[0,3,10,40,np.inf], labels=["[0,3)B", "[3,10)B", "[10,40)B", "[40,inf)B"],
                             right=False)
    bb["moe_size_ambiguous"] = bb.Model.str.contains(MOE_NAME, na=False)
    bb.loc[bb.moe_size_ambiguous, "size_band"] = np.nan
    bb["group_posttrain"] = np.where(bb.type_class.eq("pretrained"), "pretrained",
                              np.where(bb.type_class.isin(["chat", "finetuned"]), "posttrained", "other"))
    rng = np.random.default_rng(SEED)
    rows = []
    group_specs = [("all", "all", bb)]
    group_specs += [("type", str(k), g) for k,g in bb.groupby("group_posttrain")]
    group_specs += [("size", str(k), g) for k,g in bb.groupby("size_band", observed=True)]
    group_specs += [("type_size", f"{a}|{b}", g) for (a,b),g in bb.groupby(["group_posttrain", "size_band"], observed=True)]
    all_tasks = sorted(bb.task.unique())
    for axis, group, g in group_specs:
        for task in all_tasks:
            z = g[g.task.eq(task)]
            vals = z.raw_value.to_numpy(float)
            vals = vals[np.isfinite(vals)]
            n_missing = int(len(z) - len(vals))
            if len(vals):
                boots = np.mean(rng.choice(vals, size=(300, len(vals)), replace=True), axis=1)
                qlo, qhi = np.quantile(boots, [.025, .975])
                mean = float(vals.mean())
            else:
                mean, qlo, qhi = np.nan, np.nan, np.nan
            rows.append(dict(axis=axis, group=group, task=task, n_models=len(vals),
                             n_missing=n_missing, mean_raw=mean, bootstrap_q025=qlo,
                             bootstrap_q975=qhi, interval_type="descriptive_model_resample_not_causal"))
    return pd.DataFrame(rows)


def _cohort_contrast(leaves: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    tr = pd.read_csv(OUT / "tables/evolution_training45.csv")
    keys = tr[["Model_lb", "family", "release"]].rename(columns={"Model_lb": "Model", "family": "model_family"})
    keys["year"] = pd.to_datetime(keys.release).dt.year
    z = leaves[leaves.family.eq("BBH") & leaves.file.isin(selected.file)].merge(keys, on="Model", how="inner")
    rows = []
    for task, g in z.groupby("task"):
        year_data = {}
        for year in (2023, 2024):
            x = g[g.year.eq(year)]
            means = x.groupby("model_family").raw_value.mean()
            year_data[year] = means
        a, b = year_data[2023], year_data[2024]
        rows.append(dict(task=task, n_2023_models=int(g[g.year.eq(2023)].Model.nunique()),
                         n_2024_models=int(g[g.year.eq(2024)].Model.nunique()),
                         n_2023_families=len(a), n_2024_families=len(b),
                         mean_2023=float(a.mean()) if len(a) >= 3 else np.nan,
                         mean_2024=float(b.mean()) if len(b) >= 3 else np.nan,
                         difference_2024_minus_2023=float(b.mean()-a.mean()) if len(a)>=3 and len(b)>=3 else np.nan,
                         status="descriptive_matched_release_cohort" if len(a)>=3 and len(b)>=3 else "insufficient_family_count"))
    return pd.DataFrame(rows)


def _standardize_bbh_years(bb: pd.DataFrame) -> pd.DataFrame:
    """Directly standardize 2023/2024 BBH means to one pooled type × size mix.

    The same strata and weights are used in both years. A stratum needs at
    least two distinct models per year; unavailable C2 release dates and
    ambiguous MoE parameter counts are excluded and reported as coverage.
    """
    tasks = sorted(bb.task.dropna().unique())
    frame = bb[bb.year.isin([2023, 2024])
               & bb.type_group.isin(["pretrained", "posttrained"])
               & bb.size_band.notna()
               & ~bb.moe_size_ambiguous].copy()
    frame["stratum"] = frame.type_group + "|" + frame.size_band.astype(str)
    model = frame[["Model", "year", "stratum"]].drop_duplicates()
    counts = model.groupby(["stratum", "year"]).Model.nunique().unstack(fill_value=0)
    for year in (2023, 2024):
        if year not in counts:
            counts[year] = 0
    common = counts[(counts[2023] >= 2) & (counts[2024] >= 2)]
    pool = common[2023] + common[2024]
    weights = pool / pool.sum() if len(pool) else pd.Series(dtype=float)
    reference = json.dumps({name: float(value) for name, value in weights.items()},
                           ensure_ascii=False, sort_keys=True)
    n_base = {year: int(model[model.year.eq(year)].Model.nunique()) for year in (2023, 2024)}
    n_covered = {year: int(model[model.year.eq(year) & model.stratum.isin(common.index)].Model.nunique())
                 for year in (2023, 2024)}
    rows = []
    for task in tasks:
        sample = frame[frame.task.eq(task) & frame.stratum.isin(common.index)
                       & pd.to_numeric(frame.raw_value, errors="coerce").notna()].copy()
        summaries = sample.groupby(["stratum", "year"]).agg(
            mean=("raw_value", "mean"), n=("Model", "nunique"))
        available = len(common) >= 1
        values = {}
        for year in (2023, 2024):
            by_cell = []
            for stratum, weight in weights.items():
                key = (stratum, year)
                if key not in summaries.index or summaries.loc[key, "n"] < 2:
                    available = False
                    break
                by_cell.append(float(weight * summaries.loc[key, "mean"]))
            values[year] = float(sum(by_cell)) if available else np.nan
        rows.append(dict(
            task=task, standardized_mean_2023=values[2023],
            standardized_mean_2024=values[2024],
            standardized_difference_2024_minus_2023=(
                values[2024] - values[2023] if available else np.nan),
            n_common_strata=len(common), n_2023_eligible=n_base[2023],
            n_2024_eligible=n_base[2024], n_2023_common=n_covered[2023],
            n_2024_common=n_covered[2024],
            coverage_2023=n_covered[2023] / n_base[2023] if n_base[2023] else np.nan,
            coverage_2024=n_covered[2024] / n_base[2024] if n_base[2024] else np.nan,
            reference_stratum_weights=reference,
            time_axis="C2_Epoch_AI_Publication_Date",
            interval_type="descriptive_common_support_not_causal",
            status=("descriptive_common_support_standardized" if available
                    else "insufficient_common_type_size_support")))
    return pd.DataFrame(rows)


def standardized_year_contrast(leaves: pd.DataFrame,
                               selected: pd.DataFrame) -> pd.DataFrame:
    c1 = pd.read_csv(OUT / "tables/C1_canonical_models.csv")
    c2 = pd.read_csv(RAW / "leaderboard_enhanced.csv",
                     usecols=["Epoch_AI_Publication_Date"])
    positions = c1.source_row_0based.astype(int).to_numpy()
    c1["release_c2"] = pd.to_datetime(
        c2.iloc[positions]["Epoch_AI_Publication_Date"].to_numpy(), errors="coerce")
    c1["year"] = c1.release_c2.dt.year
    c1["submit"] = pd.to_datetime(c1["Submission Date"], errors="coerce")
    c1 = c1[c1.submit.notna() & c1.submit.le(T0)
            & c1.open_main.eq(True)].copy()
    c1["type_group"] = np.where(c1.type_class.eq("pretrained"), "pretrained",
                         np.where(c1.type_class.isin(["chat", "finetuned"]),
                                  "posttrained", "other"))
    c1["size_band"] = pd.cut(pd.to_numeric(c1["#Params (B)"], errors="coerce"),
                             bins=[0, 3, 10, 40, np.inf],
                             labels=["[0,3)B", "[3,10)B", "[10,40)B", "[40,inf)B"],
                             right=False)
    c1["moe_size_ambiguous"] = c1.Model_trim.str.contains(MOE_NAME, na=False)
    meta = c1[["Model_trim", "year", "type_group", "size_band",
               "moe_size_ambiguous"]].rename(columns={"Model_trim": "Model"})
    bb = leaves[leaves.family.eq("BBH") & leaves.file.isin(selected.file)].copy()
    bb["Model"] = bb.Model.astype(str).str.strip()
    n_c8 = bb.Model.nunique()
    bb = bb.merge(meta, on="Model", how="left", validate="many_to_one")
    bb["moe_size_ambiguous"] = bb.moe_size_ambiguous.astype("boolean").fillna(False)
    result = _standardize_bbh_years(bb)
    result["n_C8_BBH_models"] = n_c8
    result["n_open_C1_with_C2_release"] = bb.loc[bb.year.notna(), "Model"].nunique()
    dated = bb.year.dropna()
    result["earliest_C2_release_year"] = int(dated.min()) if len(dated) else np.nan
    result["latest_C2_release_year"] = int(dated.max()) if len(dated) else np.nan
    return result
