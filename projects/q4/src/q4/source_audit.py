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



def extract_documents() -> dict:
    doc = ROOT / "算力约束下提升大语言模型能力的资源配置建模.docx"
    with zipfile.ZipFile(doc) as z:
        tree = ET.fromstring(z.read("word/document.xml"))
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    m = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
    paragraphs = ["".join((x.text or "") for x in p.iter() if x.tag in {w + "t", m + "t"})
                  for p in tree.iter() if p.tag == w + "p"]
    text = "\n".join(p for p in paragraphs if p.strip())
    (OUT / "audit/problem_docx_extracted.txt").write_text(text, encoding="utf-8")
    ref = (REF / "audit/current_problem_text.txt").read_text(encoding="utf-8")
    marker1, marker2 = "问题四：技术演进分析与前沿预测", "四、附件与数据说明"
    norm = lambda x: re.sub(r"\s+", "", x[x.index(marker1):x.index(marker2)])
    if norm(text) != norm(ref):
        raise RuntimeError("Q4 section in local DOCX conflicts with reference package")
    pdf = ROOT / "数据说明.pdf"
    converter = shutil.which("pdftotext")
    if not converter:
        raise RuntimeError("pdftotext missing; cannot complete required PDF read")
    pdftext = subprocess.run([converter, "-layout", "-enc", "UTF-8", str(pdf), "-"],
                             check=True, capture_output=True).stdout.decode("utf-8", errors="replace")
    if "C_efficiency_evolution" not in pdftext or "detailed_results" not in pdftext:
        raise RuntimeError("data description PDF extraction incomplete")
    (OUT / "audit/data_description_pdf_extracted.txt").write_text(pdftext, encoding="utf-8")
    return dict(docx_chars=len(text), pdf_chars=len(pdftext), q4_section_matches_reference=True,
                docx_sha256=sha256(doc), pdf_sha256=sha256(pdf))


def _equal_nullable(a, b, *, rtol=1e-10) -> bool:
    if pd.isna(a) and pd.isna(b):
        return True
    if pd.isna(a) or pd.isna(b):
        return False
    try:
        return bool(np.isclose(float(a), float(b), rtol=rtol, atol=1e-9))
    except (ValueError, TypeError):
        return str(a) == str(b)


def _identity_candidates(epoch: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str], set[str]]:
    v = pd.read_csv(REF / "audit/c4_identity_and_eligibility.csv")
    issues = []
    for r in v.itertuples(index=False):
        erow = int(r.erow)
        if erow < 0 or erow >= len(epoch) or str(epoch.iloc[erow]["Model"]).strip() != str(r.Model_ep).strip():
            issues.append(dict(erow=erow, Model_lb=r.Model_lb, issue="C4 identity erow/name mismatch"))
    if issues:
        pd.DataFrame(issues).to_csv(OUT / "audit/c4_identity_conflicts.csv", index=False)
        raise RuntimeError("reviewed C4 identity crosswalk conflicts with original C4")
    v.to_csv(OUT / "audit/c4_identity_verified.csv", index=False)
    open_map, no_set = {}, set()
    for name, g in v[v.owner_ok.eq(True)].groupby("Model_lb"):
        statuses = set(g["Open model weights?"].dropna().astype(str))
        if statuses == {"Yes"}:
            open_map[name.strip()] = "Yes"
        elif statuses == {"No"}:
            open_map[name.strip()] = "No"
            no_set.add(name.strip())
    return v, open_map, no_set


def _crosswalk(epoch: pd.DataFrame, canonical: pd.DataFrame, c6: pd.DataFrame,
               identities: pd.DataFrame) -> pd.DataFrame:
    x = pd.read_csv(REF / "audit/approved_nd_crosswalk.csv")
    if len(x) != 49 or x.erow.duplicated().any() or x.Model_lb.duplicated().any():
        raise RuntimeError("approved crosswalk identity count or uniqueness mismatch")
    canon = canonical.set_index("Model_trim")
    high = c6[c6.Loss_Comparability.str.startswith("High")].set_index("Model")
    id_pairs = {(int(r.erow), str(r.Model_lb).strip()) for r in identities[identities.owner_ok.eq(True)].itertuples()}
    errors = []
    verified = []
    explicit = {"microsoft/phi-1_5": 150e9, "microsoft/phi-2": 1.4e12,
                "allenai/OLMo-7B-hf": 2.46e12,
                "stabilityai/stablelm-2-12b": 4e12}
    for r in x.itertuples(index=False):
        name = str(r.Model_lb).strip(); erow = int(r.erow)
        src = epoch.iloc[erow]
        reasons = []
        if (erow, name) not in id_pairs:
            reasons.append("not_in_owner_verified_identity_list")
        if str(src["Model"]).strip() != str(r.Model_ep).strip():
            reasons.append("C4_model_name_mismatch")
        if name not in canon.index:
            reasons.append("C1_exact_name_absent")
            lb = None
        else:
            lb = canon.loc[name]
            if isinstance(lb, pd.DataFrame):
                reasons.append("C1_canonical_name_nonunique")
                lb = lb.iloc[-1]
            if not _equal_nullable(lb["#Params (B)"], r.N_B):
                reasons.append("C1_parameter_mismatch")
            if lb["Type"] != "🟢 pretrained":
                reasons.append("C1_type_not_literal_pretrained")
        for raw_col, col in (("Training dataset size (total)", "D"),
                             ("Epochs", "Epochs"), ("Training compute (FLOP)", "C")):
            if not _equal_nullable(src[raw_col], getattr(r, col)):
                reasons.append(f"C4_{col}_mismatch")
        if name in explicit:
            if r.D_rule != "explicit_consumed_tokens_in_C4_notes" or not np.isclose(r.D_seen, explicit[name]):
                reasons.append("explicit_D_rule_mismatch")
            if pd.isna(src["Dataset size notes"]):
                reasons.append("explicit_D_evidence_missing")
        elif r.D_rule == "corpus_times_reported_epochs_derived":
            if not np.isclose(r.D_seen, float(r.D) * float(r.Epochs), rtol=1e-9):
                reasons.append("derived_D_arithmetic_mismatch")
        elif r.D_rule in ("reported_tokens_point_assumption", "reported_up_to_tokens_point_scenario"):
            if not np.isclose(r.D_seen, float(r.D), rtol=1e-9):
                reasons.append("reported_D_mismatch")
        elif bool(r.D_conflict):
            if not pd.isna(r.D_seen):
                reasons.append("ambiguous_D_must_be_NA")
        else:
            reasons.append("unrecognized_D_rule")
        if r.N_source == "C6_high_Q2_same_definition":
            if name not in high.index or not np.isclose(r.N_input_B, high.loc[name, "N_params_B"]):
                reasons.append("C6_High_N_mismatch")
        elif not _equal_nullable(r.N_input_B, r.N_B):
            reasons.append("C1_N_input_mismatch")
        if reasons:
            errors.append(dict(Model_lb=name, erow=erow, issues="|".join(reasons)))
        row = r._asdict()
        row.update(C4_name_raw=src["Model"], C4_N_raw=src["Parameters"],
                   C4_D_raw=src["Training dataset size (total)"],
                   C4_Epochs_raw=src["Epochs"], C4_compute_raw=src["Training compute (FLOP)"],
                   C4_dataset_notes_raw=src["Dataset size notes"],
                   C4_compute_notes_raw=src["Training compute notes"],
                   C4_base_model_raw=src["Base model"], C4_weights_raw=src["Open model weights?"],
                   C4_release_raw=src["Publication date"],
                   C4_finetune_compute_raw=src["Finetune compute (FLOP)"],
                   C4_posttrain_compute_raw=src["Post-training compute (FLOP)"],
                   C1_source_row_0based=(int(lb.source_row_0based) if lb is not None else None),
                   C1_type_raw=(lb["Type"] if lb is not None else None),
                   C1_submit_raw=(str(lb["Submission Date"]) if lb is not None else None),
                   release=src["Publication date"],
                   eligible_main=not bool(r.D_conflict),
                   verification_status="verified" if not reasons else "conflict")
        verified.append(row)
    pd.DataFrame(errors, columns=["Model_lb", "erow", "issues"]).to_csv(OUT / "audit/approved_crosswalk_conflicts.csv", index=False)
    out = pd.DataFrame(verified)
    out.to_csv(OUT / "tables/approved_nd_verified.csv", index=False)
    if errors:
        raise RuntimeError(f"approved N/D crosswalk conflicts with original C1/C4/C6: {len(errors)} rows")
    # The exclusions are based on observed ambiguity, not a requested row count.
    if int(out.eligible_main.sum()) != 45:
        raise RuntimeError("crosswalk verified but main eligibility differs from expected 45")
    return out


