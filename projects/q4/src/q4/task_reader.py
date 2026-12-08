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



def _stamp(file: Path, payload: dict) -> pd.Timestamp:
    match = re.search(r"(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}(?:\.\d+)?)", file.stem)
    if match:
        text = match.group(1).replace("T", " ").replace("-", ":", 2)  # overwritten below safely
        text = match.group(1)
        date, clock = text.split("T")
        pieces = clock.split("-", 2)
        return pd.to_datetime(date + " " + ":".join(pieces), errors="coerce")
    return pd.to_datetime(payload.get("date"), errors="coerce")


def _model_name(config: dict, payload: dict, folder: str) -> str:
    args = config.get("model_args", {})
    if isinstance(args, str):
        match = re.search(r"(?:^|,)pretrained=([^,]+)", args)
        if match:
            return match.group(1).strip()
    elif isinstance(args, dict) and args.get("pretrained"):
        return str(args["pretrained"]).strip()
    return str(payload.get("model_name") or payload.get("model_name_sanitized") or folder).strip()


def _effective(ns, task):
    d = ns.get(task, {})
    if isinstance(d, dict):
        return d.get("effective", d.get("original", np.nan))
    return d


def scan_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    files = sorted((RAW / "detailed_results").rglob("*.json"))
    bydir = defaultdict(list)
    invalid, versions = [], []
    for file in files:
        rel = file.relative_to(RAW).as_posix()
        try:
            payload = json.loads(file.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("results"), dict):
                raise ValueError("missing object results")
            stamp = _stamp(file, payload)
            if pd.isna(stamp):
                raise ValueError("no parseable C8 result timestamp")
            bydir[file.parent].append((stamp, file, payload))
            versions.append(dict(file=rel, folder=file.parent.name, stamp=stamp.isoformat(),
                                 parse_status="valid"))
        except Exception as exc:
            invalid.append(dict(file=rel, error=f"{type(exc).__name__}: {exc}"))
            versions.append(dict(file=rel, folder=file.parent.name, stamp=None,
                                 parse_status="invalid"))
    pd.DataFrame(invalid, columns=["file", "error"]).to_csv(OUT / "audit/C8_invalid_json.csv", index=False)
    pd.DataFrame(versions).to_csv(OUT / "audit/C8_all_versions.csv", index=False)
    selected, leaves, groups = [], [], []
    for directory, vals in sorted(bydir.items()):
        stamp, file, payload = max(vals, key=lambda v: (v[0], v[1].as_posix()))
        folder = directory.relative_to(RAW / "detailed_results").as_posix()
        config = payload.get("config", {}) or {}
        name = _model_name(config, payload, folder)
        res, ns = payload["results"], payload.get("n-samples", {})
        selected.append(dict(folder=folder, Model=name, file=file.relative_to(RAW).as_posix(),
                             selected_stamp=stamp.isoformat(), n_versions=len(vals),
                             model_name_raw=payload.get("model_name"),
                             model_name_sanitized=payload.get("model_name_sanitized"),
                             model_args=str(config.get("model_args")),
                             model_sha=config.get("model_sha"),
                             git_hash=payload.get("git_hash"),
                             task_versions_json=json.dumps(payload.get("versions", {}), ensure_ascii=False),
                             nshot_json=json.dumps(payload.get("n-shot", {}), ensure_ascii=False),
                             chat_template=payload.get("chat_template"),
                             fewshot_as_multiturn=payload.get("fewshot_as_multiturn")))
        for family, (prefix, group_name, metric, expected) in FAMILIES.items():
            family_leaves = []
            for task, values in res.items():
                if task.startswith(prefix) and task != group_name:
                    value = values.get(metric, np.nan) if isinstance(values, dict) else np.nan
                    n = _effective(ns, task)
                    row = dict(Model=name, folder=folder, file=file.relative_to(RAW).as_posix(),
                               family=family, task=task, metric=metric, raw_value=value,
                               n_effective=n, task_version=payload.get("versions", {}).get(task),
                               nshot=payload.get("n-shot", {}).get(task))
                    leaves.append(row)
                    family_leaves.append(row)
            good = [r for r in family_leaves if pd.notna(r["raw_value"]) and
                    pd.notna(r["n_effective"]) and float(r["n_effective"]) > 0]
            complete = len(family_leaves) == expected and len(good) == expected
            macro = float(np.mean([r["raw_value"] for r in good])) if complete else np.nan
            micro = float(np.average([r["raw_value"] for r in good],
                                     weights=[r["n_effective"] for r in good])) if complete else np.nan
            raw_group = res.get(group_name, {}).get(metric, np.nan)
            groups.append(dict(Model=name, folder=folder, file=file.relative_to(RAW).as_posix(),
                               family=family, expected_tasks=expected, observed_tasks=len(family_leaves),
                               usable_tasks=len(good), complete=complete, macro=macro, micro=micro,
                               raw_group=raw_group,
                               micro_minus_raw_group=(micro-raw_group if pd.notna(micro) and pd.notna(raw_group) else np.nan)))
    return (pd.DataFrame(selected), pd.DataFrame(leaves), pd.DataFrame(groups),
            pd.DataFrame(invalid, columns=["file", "error"]))


