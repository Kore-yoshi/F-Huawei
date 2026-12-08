"""Read-only source audit, exact leaderboard population and reviewed C4 crosswalk verification."""
from __future__ import annotations
import json
import re
import shutil
import subprocess
import zipfile
from collections import Counter
from xml.etree import ElementTree as ET
import numpy as np
import pandas as pd
from .common import (OUT, ROOT, RAW, REF, Q2, Q3, SIX, T0, OPEN_LICENSES,
                     STRICT_LICENSES, environment, input_manifest, save_json, sha256)

from .settings import resolve_input_reference
from .source_audit import extract_documents, _identity_candidates, _crosswalk
from .population_audit import canonical_asof, type_class, _compute_population
from .c3_compatibility import audit_c3_compatibility

def run() -> dict:
    input_manifest("before")
    environment()
    docs = extract_documents()
    c1 = pd.read_csv(RAW / "leaderboard_cleaned.csv")
    c2 = pd.read_csv(RAW / "leaderboard_enhanced.csv")
    c3 = pd.read_csv(RAW / "leaderboard_extended_timeseries.csv")
    c4 = pd.read_csv(RAW / "epoch_all_ai_models.csv")
    c5 = pd.read_csv(RAW / "loss_benchmark_bridge.csv")
    c6 = pd.read_csv(RAW / "loss_benchmark_bridge_expanded.csv")
    c7 = pd.read_csv(RAW / "model_architecture_metadata.csv")
    if [c1.shape, c2.shape, c3.shape, c4.shape, c5.shape, c6.shape, c7.shape] != [
            (4576, 12), (4576, 15), (4599, 11), (3523, 57), (43, 13), (75, 13), (45, 7)]:
        raise RuntimeError("C1-C7 source shape conflicts with Q4-v1.0 specification")
    for col in c1.columns:
        if not np.allclose(pd.to_numeric(c1[col], errors="coerce"), pd.to_numeric(c2[col], errors="coerce"), equal_nan=True) if col in SIX + ["#Params (B)", "Average ⬆️"] else not c1[col].fillna("<NA>").equals(c2[col].fillna("<NA>")):
            raise RuntimeError(f"C1/C2 repeated source mismatch: {col}")
    if not c5.merge(c6, on=list(c5.columns), how="left", indicator=True)._merge.eq("both").all():
        raise RuntimeError("C5 is not a full C6 subset")
    raw = c1.copy()
    raw["source_row_0based"] = np.arange(len(raw))
    raw["Model_trim"] = raw.Model.astype(str).str.strip()
    raw["submit"] = pd.to_datetime(raw["Submission Date"], errors="coerce")
    scores = raw[SIX].apply(pd.to_numeric, errors="coerce")
    bad_range = ((scores < 0) | (scores > 100)).any(axis=1)
    if bad_range.any():
        raise RuntimeError(f"C1 published score outside 0-100 at rows {raw.index[bad_range].tolist()[:10]}")
    raw["S_mean6"] = scores.mean(axis=1).where(scores.notna().all(axis=1))
    discrepancy = np.abs(raw.S_mean6 - raw["Average ⬆️"])
    if discrepancy.dropna().max() > 1e-8:
        raise RuntimeError("C1 six-score mean does not reproduce published Average")
    raw["type_class"] = raw.Type.map(type_class)
    raw["license_normalized"] = raw["Hub License"].fillna("").astype(str).str.strip().str.lower()
    raw["N_params"] = pd.to_numeric(raw["#Params (B)"], errors="coerce") * 1e9
    raw.to_csv(OUT / "audit/C1_raw_scored.csv", index=False)
    canonical = raw.sort_values(["Model_trim", "submit", "source_row_0based"], kind="stable", na_position="first").drop_duplicates("Model_trim", keep="last").copy()
    if len(canonical) != 4497 or len(raw) - len(canonical) != 79:
        raise RuntimeError("C1 exact-trim duplicate inventory mismatch")
    selected = set(canonical.source_row_0based)
    raw["selected_final"] = raw.source_row_0based.isin(selected)
    raw[raw.Model_trim.duplicated(keep=False)].to_csv(OUT / "audit/C1_duplicate_mapping.csv", index=False)
    ident, c4_open, c4_no = _identity_candidates(c4)
    canonical["C4_open_verified"] = canonical.Model_trim.map(c4_open)
    license_yes = canonical.license_normalized.isin(OPEN_LICENSES)
    canonical["open_conflict"] = license_yes & canonical.C4_open_verified.eq("No")
    canonical["open_main"] = (license_yes | canonical.C4_open_verified.eq("Yes")) & ~canonical.open_conflict
    canonical["open_strict"] = canonical.license_normalized.isin(STRICT_LICENSES) & ~canonical.open_conflict
    canonical["open_wide_unknown"] = (canonical.open_main | canonical.license_normalized.isin(["", "other", "unknown"])) & ~canonical.open_conflict
    canonical.to_csv(OUT / "tables/C1_canonical_models.csv", index=False)
    historic = c3[c3.Source.astype(str).str.startswith("Historical")].copy()
    historic["mean6_if_literal"] = historic[["IFEval", "BBH", "MATH_Lvl5", "GPQA", "MUSR", "MMLU_PRO"]].mean(axis=1)
    historic["published_minus_mean6"] = historic.Average - historic.mean6_if_literal
    historic["zero_task_cells"] = historic[["IFEval", "BBH", "MATH_Lvl5", "GPQA", "MUSR", "MMLU_PRO"]].eq(0).sum(axis=1)
    historic["main_series_eligible"] = False
    c3_compatibility, c3_historical_status = audit_c3_compatibility(c1, c3, OUT)
    historic = historic.join(c3_historical_status.set_index("c3_source_row_0based").drop(
        columns=["c3_model", "c3_year", "c3_average", "c3_literal_six_task_mean",
                 "c3_average_minus_six_task_mean", "c3_zero_task_cells"]), how="left")
    historic.to_csv(OUT / "audit/C3_historical_quarantine.csv", index=False)
    leader = c3[~c3.Source.astype(str).str.startswith("Historical")].copy()
    if len(historic) != 26 or len(leader) != 4573 or int(historic.zero_task_cells.sum()) != 96:
        raise RuntimeError("C3 source split or zero audit conflicts with specification")
    c6.Model = c6.Model.astype(str).str.strip()
    cross = _crosswalk(c4, canonical, c6, ident)
    pop = _compute_population(c4)
    # Compare C-file identities in the independent reference inventory, without
    # accepting its reviewed crosswalk as a numerical result.
    ref_manifest = json.loads((REF / "audit/input_manifest.json").read_text(encoding="utf-8"))
    c_refs = [x for x in ref_manifest if x["path"].startswith("real_attachments/C_efficiency_evolution/")]
    ref_mismatch = [x["path"] for x in c_refs if not resolve_input_reference(x["path"]).is_file() or
                    resolve_input_reference(x["path"]).stat().st_size != x["size"] or sha256(resolve_input_reference(x["path"])) != x["sha256"]]
    save_json(OUT / "audit/reference_raw_identity.json", dict(C_files_checked=len(c_refs), mismatch=ref_mismatch,
              docx_distinct_binary_but_Q4_section_equal=docs["q4_section_matches_reference"]))
    if ref_mismatch:
        raise RuntimeError(f"C raw identity conflict against reviewed inventory: {ref_mismatch[:5]}")
    if (Q3 / "q3_optima_interface.json").read_bytes() != (Q3 / "models/q3_optima_interface.json").read_bytes():
        raise RuntimeError("Q3 frozen interface copies differ")
    q2_hash = sha256(Q2 / "models/q3_named_interface.json")
    q3_hash = sha256(Q3 / "q3_optima_interface.json")
    if q2_hash != "2de57a34f104ef5278dc9bc7ea3d42d90b67cab41f22f73c3502076088bcf866" or q3_hash != "db9004d7f8d469c1173e7977a42e3635d9e9ef4aa6b49bb5cd15a4fc11e6205f":
        raise RuntimeError("Q2/Q3 frozen interface hash conflicts with Q4 reviewed inputs")
    for readme in sorted(RAW.glob("pythia*_eval_details/README*")):
        readme.read_text(encoding="utf-8", errors="replace")
    result = dict(document=docs, C1_rows=len(c1), C1_canonical=len(canonical),
                  C1_average_max_error=float(discrepancy.dropna().max()), C3_historical=len(historic),
                  C3_measurement_compatibility=c3_compatibility,
                  C4_rows=len(c4), C4_crosswalk_rows=len(cross), C4_main_model_rows=int(cross.eligible_main.sum()),
                  C4_compute_population=len(pop), C_files_identity_checked=len(c_refs),
                  Q2_interface_sha256=q2_hash, Q3_interface_sha256=q3_hash,
                  Q1_human_validation="pending")
    save_json(OUT / "audit/audit_summary.json", result)
    return result

