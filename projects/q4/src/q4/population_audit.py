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



def canonical_asof(raw: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    x = raw[raw["submit"].le(origin)].copy()
    x = x.sort_values(["Model_trim", "submit", "source_row_0based"], kind="stable", na_position="first")
    return x.drop_duplicates("Model_trim", keep="last")


def type_class(value: str) -> str:
    return {"🟢 pretrained": "pretrained",
            "💬 chat models (RLHF, DPO, IFT, ...)": "chat",
            "🔶 fine-tuned on domain-specific datasets": "finetuned",
            "🤝 base merges and moerges": "merge",
            "🟩 continuously pretrained": "continued",
            "🌸 multimodal": "multimodal"}.get(value, "other")


def _compute_population(epoch: pd.DataFrame) -> pd.DataFrame:
    e = epoch.copy()
    e["erow"] = np.arange(len(e))
    e["release"] = pd.to_datetime(e["Publication date"], errors="coerce")
    e["C_reported"] = pd.to_numeric(e["Training compute (FLOP)"], errors="coerce")
    e["N_reported"] = pd.to_numeric(e["Parameters"], errors="coerce")
    generation = e.Task.fillna("").str.contains("Language modeling|Language generation|Code generation|Text autocompletion|Chat", case=False, regex=True)
    encoder = e.Model.fillna("").str.contains(r"bert|electra|consert|xlmr|xlm-r|ernie-doc|code2seq|ernie 3\.0", case=False, regex=True)
    base_empty = e["Base model"].isna() | e["Base model"].astype(str).str.strip().eq("")
    eligible = (e.Domain.eq("Language") & e["Open model weights?"].eq("Yes") & base_empty &
                e.N_reported.ge(1e8) & e.C_reported.gt(0) & e.Confidence.isin(["Confident", "Likely"]) &
                e.release.between(pd.Timestamp("2019-01-01"), T0) & generation & ~encoder)
    e["generation_task"] = generation
    e["encoder_name_excluded"] = encoder
    e["main_compute_eligible"] = eligible
    e[["erow", "Model", "Domain", "Task", "N_reported", "C_reported", "Publication date",
       "Open model weights?", "Base model", "Confidence", "generation_task",
       "encoder_name_excluded", "main_compute_eligible", "Parameters notes",
       "Training compute notes", "Training compute estimation method"]].to_csv(
           OUT / "audit/C4_compute_population_audit.csv", index=False)
    pop = e[eligible].copy()
    pop["org_group"] = pop.Organization.where(pop.Organization.notna(), pop.Model)
    pop["batch_key"] = pop.org_group.astype(str) + "|" + pop.release.dt.strftime("%Y-%m-%d")
    pop["batch_weight"] = 1 / pop.groupby("batch_key").Model.transform("size")
    pop["tC"] = (pop.release - T0).dt.days / 365.25
    pop["logC_1e23"] = np.log(pop.C_reported / 1e23)
    pop.to_csv(OUT / "tables/C4_compute_population.csv", index=False)
    pilot = pd.read_csv(REF / "pilot/compute_population_final.csv")
    if set(pop.erow) != set(pilot.erow):
        raise RuntimeError("C4 main compute population differs from reviewed 240 rows")
    return pop


