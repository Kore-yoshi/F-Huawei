"""C3/C1 measurement cross-check without silently extending the six-task scale.

The C3 leaderboard stratum identifies C1 records by the literal model name,
parameter count and all six task scores.  Historical names identify *candidate*
C1 models only: C3 contains neither a model revision nor an evaluation protocol
for those 26 records, so numerical agreement alone cannot certify a task.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .settings import SIX


C3_TASKS = ("IFEval", "BBH", "MATH_Lvl5", "GPQA", "MUSR", "MMLU_PRO")
TASK_PAIRS = tuple(zip(C3_TASKS, SIX))
STATUS_VALUES = ("compatible", "incompatible", "unknown")

# Explicit nominal-name candidates, never treated as verified identity or
# evidence that the old evaluation used the current benchmark protocol.
HISTORICAL_C1_CANDIDATES = {
    "GPT-2 (1.5B)": "openai-community/gpt2-xl",
    "GPT-Neo (2.7B)": "EleutherAI/gpt-neo-2.7B",
    "GPT-J (6B)": "EleutherAI/gpt-j-6b",
    "OPT (1.3B)": "facebook/opt-1.3b",
    "OPT (30B)": "facebook/opt-30b",
    "BLOOM (7B)": "bigscience/bloom-7b1",
    "LLaMA (7B)": "huggyllama/llama-7b",
    "LLaMA (13B)": "huggyllama/llama-13b",
    "LLaMA (65B)": "huggyllama/llama-65b",
    "Pythia-1B": "EleutherAI/pythia-1b",
    "Pythia-6.9B": "EleutherAI/pythia-6.9b",
    "Pythia-12B": "EleutherAI/pythia-12b",
    "Falcon (7B)": "tiiuae/falcon-7b",
    "Falcon (40B)": "tiiuae/falcon-40b",
    "Mistral (7B)": "mistralai/Mistral-7B-v0.1",
    "Mixtral (8x7B)": "mistralai/Mixtral-8x7B-v0.1",
    "Yi (6B)": "01-ai/Yi-6B",
    "Yi (34B)": "01-ai/Yi-34B",
    "Gemma (7B)": "google/gemma-7b",
    "Gemma (2B)": "google/gemma-2b",
}


def _number(value) -> float:
    return float(pd.to_numeric(value, errors="coerce"))


def _close(a, b, *, atol: float = 1e-8) -> bool:
    return bool(np.isfinite(a) and np.isfinite(b) and np.isclose(a, b, rtol=1e-9, atol=atol))


def _status_counts(values) -> dict[str, int]:
    counts = Counter(values)
    return {status: int(counts[status]) for status in STATUS_VALUES}


def _leaderboard_crosscheck(c1: pd.DataFrame, c3: pd.DataFrame) -> pd.DataFrame:
    """Retain every C3 leaderboard row and all same-score C1 duplicate IDs."""
    c1_by_name = {name: group for name, group in c1.groupby(c1.Model.astype(str).str.strip(), sort=False)}
    rows = []
    leader = c3[c3.Source.eq("Open LLM Leaderboard")]
    for c3_id, old in leader.iterrows():
        name = str(old.Model).strip()
        group = c1_by_name.get(name)
        matches = []
        if group is not None:
            for c1_id, current in group.iterrows():
                same_tasks = all(_close(_number(old[left]), _number(current[right]))
                                 for left, right in TASK_PAIRS)
                same_params = _close(_number(old.Params_B), _number(current["#Params (B)"]))
                # The C3 leaderboard Average was rounded to two decimals.
                same_average = _close(_number(old.Average), _number(current["Average ⬆️"]), atol=0.005000001)
                if same_tasks and same_params and same_average:
                    matches.append((int(c1_id), current))
        if matches:
            known_years = [pd.to_datetime(row["Submission Date"], errors="coerce").year
                           for _, row in matches]
            if any(np.isfinite(year) and int(year) == int(old.Year) for year in known_years):
                year_status = "compatible"
                year_reason = "C1_submission_year_equals_C3_year"
            elif all(not np.isfinite(year) for year in known_years):
                year_status = "unknown"
                year_reason = "C1_submission_date_missing"
            else:
                year_status = "incompatible"
                year_reason = "C1_submission_year_differs"
            measurement_status = "compatible"
            measurement_reason = "same_leaderboard_source_name_parameters_six_tasks_and_rounded_average"
            first = matches[0][1]
            max_task_delta = max(abs(_number(old[left]) - _number(first[right]))
                                 for left, right in TASK_PAIRS)
            average_delta = _number(old.Average) - _number(first["Average ⬆️"])
        else:
            year_status = "unknown"
            year_reason = "no_verified_C1_measurement_match"
            measurement_status = "incompatible" if group is not None else "unknown"
            measurement_reason = ("same_name_but_no_joint_six_task_parameter_average_match"
                                  if group is not None else "no_exact_C1_model_name")
            max_task_delta = np.nan
            average_delta = np.nan
        comparison = dict(
            c3_source_row_0based=int(c3_id), c3_model=name, c3_year=int(old.Year),
            c3_params_b=_number(old.Params_B), c3_average=_number(old.Average),
            c1_matching_source_rows_0based="|".join(str(i) for i, _ in matches),
            c1_matching_row_count=len(matches),
            max_abs_six_task_delta=max_task_delta,
            c3_minus_c1_average=average_delta,
            measurement_status=measurement_status, measurement_reason=measurement_reason,
            year_status=year_status, year_reason=year_reason,
        )
        comparison_row = matches[0][1] if matches else (group.iloc[0] if group is not None else None)
        for old_task, new_task in TASK_PAIRS:
            old_score = _number(old[old_task])
            new_score = (_number(comparison_row[new_task])
                         if comparison_row is not None else np.nan)
            comparison[f"c3_{old_task}"] = old_score
            comparison[f"c1_{old_task}"] = new_score
            comparison[f"delta_{old_task}"] = (old_score - new_score
                                                 if np.isfinite(new_score) else np.nan)
            comparison[f"status_{old_task}"] = ("compatible" if matches else
                                                "incompatible" if comparison_row is not None
                                                and not _close(old_score, new_score) else "unknown")
        rows.append(comparison)
    return pd.DataFrame(rows)


def _historical_crosscheck(c1: pd.DataFrame, c3: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Match the same C1 canonical choice used by the main audit: latest
    # submission, then latest source row for an exact-trimmed model name.
    current = c1.copy()
    current["_source_row_0based"] = np.arange(len(current))
    current["_name"] = current.Model.astype(str).str.strip()
    current["_submit"] = pd.to_datetime(current["Submission Date"], errors="coerce")
    canonical = (current.sort_values(["_name", "_submit", "_source_row_0based"],
                                     kind="stable", na_position="first")
                 .drop_duplicates("_name", keep="last").set_index("_name"))
    details, records = [], []
    historical = c3[c3.Source.astype(str).str.startswith("Historical")]
    for c3_id, old in historical.iterrows():
        name = str(old.Model).strip()
        candidate_name = HISTORICAL_C1_CANDIDATES.get(name)
        candidate = canonical.loc[candidate_name] if candidate_name in canonical.index else None
        six = [_number(old[col]) for col in C3_TASKS]
        mean6 = float(np.mean(six)) if all(np.isfinite(six)) else np.nan
        old_average = _number(old.Average)
        average_error = old_average - mean6 if np.isfinite(mean6) else np.nan
        # Historical averages are printed as integers.  An error of up to
        # half a point might therefore be rounding rather than a contradiction.
        composite_status = ("incompatible" if np.isfinite(average_error)
                            and abs(average_error) > 0.500000001 else "unknown")
        if candidate is None:
            composite_reason = ("C3_Average_not_six_task_mean_even_with_integer_rounding;"
                                "no_C1_identity_candidate" if composite_status == "incompatible"
                                else "no_C1_identity_candidate_and_no_protocol_metadata")
        else:
            composite_reason = ("C3_Average_not_six_task_mean_even_with_integer_rounding"
                                if composite_status == "incompatible"
                                else "C3_Average_rounding_possible_but_protocol_unverified")
        statuses = []
        for old_task, new_task in TASK_PAIRS:
            old_score = _number(old[old_task])
            new_score = _number(candidate[new_task]) if candidate is not None else np.nan
            delta = old_score - new_score if np.isfinite(new_score) else np.nan
            if candidate is None:
                status = "unknown"
                reason = "no_verified_C1_model_identity_or_task_protocol"
            elif not np.isfinite(old_score) or not np.isfinite(new_score):
                status = "unknown"
                reason = "task_score_missing_or_non_numeric"
            elif abs(delta) > 0.050000001:
                status = "incompatible"
                reason = ("historical_zero_differs_from_positive_C1_score;zero_semantics_unresolved"
                          if old_score == 0 else "score_differs_beyond_historical_one_decimal_rounding")
            else:
                status = "unknown"
                reason = ("numerical_agreement_but_zero_semantics_and_protocol_unverified"
                          if old_score == 0 else "numerical_agreement_but_protocol_unverified")
            statuses.append(status)
            details.append(dict(
                c3_source_row_0based=int(c3_id), c3_model=name, c3_year=int(old.Year),
                task=new_task, c3_score=old_score,
                c1_candidate_model=candidate_name or "",
                c1_candidate_source_row_0based=(int(candidate["_source_row_0based"])
                                                 if candidate is not None else np.nan),
                c1_candidate_score=new_score, c3_minus_c1_score=delta,
                status=status, reason=reason, identity_evidence="nominal_name_candidate_only"
                if candidate is not None else "none",
                protocol_evidence="none_in_C3_historical_source",
            ))
        record_status = ("incompatible" if composite_status == "incompatible"
                         or "incompatible" in statuses else "unknown")
        reasons = [composite_reason]
        if "incompatible" in statuses:
            reasons.append("one_or_more_tasks_disagree_with_nominal_C1_candidate")
        if candidate is None:
            reasons.append("no_C1_candidate")
        reasons.append("evaluation_protocol_unverified")
        records.append(dict(
            c3_source_row_0based=int(c3_id), c3_model=name, c3_year=int(old.Year),
            c1_candidate_model=candidate_name or "",
            c1_candidate_source_row_0based=(int(candidate["_source_row_0based"])
                                             if candidate is not None else np.nan),
            candidate_identity_evidence="nominal_name_candidate_only"
            if candidate is not None else "none",
            c3_average=old_average, c3_literal_six_task_mean=mean6,
            c3_average_minus_six_task_mean=average_error,
            c3_zero_task_cells=sum(score == 0 for score in six),
            c3_task_incompatible_cells=statuses.count("incompatible"),
            c3_task_unknown_cells=statuses.count("unknown"),
            composite_status=composite_status, record_status=record_status,
            quarantine=True, isolation_reason="|".join(reasons),
        ))
    return pd.DataFrame(details), pd.DataFrame(records)


def audit_c3_compatibility(c1: pd.DataFrame, c3: pd.DataFrame, out: Path) -> tuple[dict, pd.DataFrame]:
    """Write traceable C3/C1 comparisons and return historical quarantine labels."""
    required_c1 = {"Model", "#Params (B)", "Submission Date", "Average ⬆️", *SIX}
    required_c3 = {"Model", "Year", "Params_B", "Average", "Source", *C3_TASKS}
    if required_c1 - set(c1) or required_c3 - set(c3):
        raise ValueError("C1/C3 schema missing required compatibility fields")
    audit_dir = out / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    leader = _leaderboard_crosscheck(c1, c3)
    tasks, historical = _historical_crosscheck(c1, c3)
    leader.to_csv(audit_dir / "C3_C1_leaderboard_overlap.csv", index=False)
    tasks.to_csv(audit_dir / "C3_C1_historical_task_comparison.csv", index=False)
    historical.to_csv(audit_dir / "C3_historical_compatibility.csv", index=False)
    leader_years = sorted(set(int(y) for y in leader.loc[
        leader.measurement_status.eq("compatible") & leader.year_status.eq("compatible"), "c3_year"]))
    historical_years = sorted(set(int(y) for y in historical.c3_year))
    lost_older_years = [y for y in historical_years if not leader_years or y < min(leader_years)]
    summary = dict(
        rule="Six-task use requires verified source/identity, score scale and evaluation protocol; historical aliases are comparison candidates only.",
        historical_protocol_verified=False,
        C3_leaderboard_rows=int(len(leader)),
        C3_leaderboard_measurement_status_counts=_status_counts(leader.measurement_status),
        C3_leaderboard_C1_measurement_compatible=int(leader.measurement_status.eq("compatible").sum()),
        C3_leaderboard_year_compatible=int(leader.year_status.eq("compatible").sum()),
        C3_leaderboard_year_unknown=int(leader.year_status.eq("unknown").sum()),
        C3_historical_rows=int(len(historical)),
        C3_historical_C1_candidate_rows=int(historical.c1_candidate_model.ne("").sum()),
        C3_historical_candidate_coverage=float(historical.c1_candidate_model.ne("").mean()),
        C3_historical_record_status_counts=_status_counts(historical.record_status),
        C3_historical_composite_status_counts=_status_counts(historical.composite_status),
        C3_historical_task_cells=int(len(tasks)),
        C3_historical_task_C1_candidate_cells=int(tasks.c1_candidate_model.ne("").sum()),
        C3_historical_task_candidate_coverage=float(tasks.c1_candidate_model.ne("").mean()),
        C3_historical_task_status_counts=_status_counts(tasks.status),
        C3_historical_task_compatible_cells=int(tasks.status.eq("compatible").sum()),
        C3_historical_quarantined_rows=int(historical.quarantine.sum()),
        C3_historical_quarantine_fraction=float(historical.quarantine.mean()),
        C3_historical_years=historical_years,
        C3_compatible_leaderboard_years=leader_years,
        years_lost_from_historical_extension=lost_older_years,
        lost_older_calendar_year_count=len(lost_older_years),
        output_tables=["audit/C3_C1_leaderboard_overlap.csv",
                       "audit/C3_C1_historical_task_comparison.csv",
                       "audit/C3_historical_compatibility.csv",
                       "audit/C3_historical_quarantine.csv"],
    )
    return summary, historical
