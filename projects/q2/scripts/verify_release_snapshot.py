"""Verify the published, portable Q2 snapshot without reading Q1 source blobs.

The original 6.3/6.4 audit records hashes from the freeze-time machine.  This
entry point checks the released Q2 copies against those hashes and rebases
paths for the current checkout.  It deliberately does not claim to recheck
the byte identity of the original Q1 model or report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PUBLISHED_CONTRACT = ROOT / "runs/q1_current_63_64/audit/frozen_input_contract.json"
FROZEN = ROOT / "runs/q1_current_61_62"
IMPORT = ROOT / "imports/Q1-current"
Q1_OUTPUT = IMPORT
EXPECTED_FROZEN = {
    "models/baseline_parameters.json",
    "models/quality_parameters.json",
    "intermediate/B1_clean.parquet",
    "intermediate/B6_fit.parquet",
    "tables/baseline_internal_validation.csv",
    "tables/quality_model_comparison.csv",
    "tables/bridge_mapping_scenarios.csv",
    "tables/bridge_scenario_grid.csv",
    "audit/input_manifest.json",
    "audit/q1_import_manifest.json",
}
EXPECTED_EXPORTS = {
    "models/q2_named_interface.json",
    "tables/quality_domains.csv",
    "tables/mapping_assumptions.csv",
    "intermediate/paired_train_1m.parquet",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def require_hash(path: Path, expected: str, expected_bytes: int | None = None) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Published snapshot file is missing: {path}")
    if expected_bytes is not None and path.stat().st_size != expected_bytes:
        raise ValueError(f"Size differs from published snapshot: {path}")
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 differs from published snapshot: {path}; got {actual}, expected {expected}")


def frozen_relative(record: dict) -> str:
    # Freeze-time paths may belong to another operating system or checkout.
    normalized = record["path"].replace("\\", "/")
    marker = "/runs/q1_current_61_62/"
    if marker not in normalized:
        raise ValueError(f"Unexpected frozen path in published contract: {record['path']}")
    return normalized.split(marker, 1)[1]


def verify_snapshot(contract: dict) -> dict:
    if set(contract.get("frozen_stages", [])) != {"audit", "baseline", "quality", "bridge"}:
        raise ValueError("Published contract does not identify the four frozen 6.1/6.2 stages")
    records = contract["frozen_files"]
    by_relative = {frozen_relative(entry): entry for entry in records}
    if len(records) != len(by_relative) or set(by_relative) != EXPECTED_FROZEN:
        raise ValueError("Published contract does not have the expected ten frozen Q2 files")
    for relative, entry in by_relative.items():
        current = FROZEN / relative
        require_hash(current, entry["sha256"], entry["bytes"])
        entry["path"] = str(current)

    spec = ROOT / "Q2_6.3_6.4_资源效应与模型检验实施说明.md"
    require_hash(spec, contract["specification"]["sha256"])
    contract["specification"]["path"] = str(spec)
    require_hash(ROOT / "src/q2/joint_model.py", contract["joint_formula_code_sha256"])
    require_hash(ROOT / "src/q2/bridge_model.py", contract["bridge_code_sha256"])

    imports = read_json(FROZEN / "audit/q1_import_manifest.json")
    relative_imports = {}
    for entry in imports:
        relative = entry["path"].replace("\\", "/")
        marker = "imports/Q1-current/"
        if not relative.startswith(marker):
            raise ValueError(f"Unexpected Q1 import path: {relative}")
        relative = relative[len(marker):]
        if relative in relative_imports:
            raise ValueError(f"Duplicate Q1 import: {relative}")
        relative_imports[relative] = entry
    if set(relative_imports) != EXPECTED_EXPORTS:
        raise ValueError("Published Q1-to-Q2 manifest does not have the four required interface files")
    for relative, entry in relative_imports.items():
        require_hash(IMPORT / relative, entry["sha256"], entry["bytes"])

    named = IMPORT / "models/q2_named_interface.json"
    require_hash(named, contract["q1_interface_sha256"])
    interface = read_json(named)
    export_manifest = IMPORT / "audit/q1_current_export_manifest.json"
    exported = read_json(export_manifest)
    domains = interface["input_domains"]
    if interface.get("version") != contract["q1_interface_version"] or len(domains) != 17 or len(set(domains)) != 17:
        raise ValueError("Q1 interface version or 17-domain definition changed")
    if exported.get("input_domains") != domains:
        raise ValueError("Export manifest domain order differs from named interface")
    exports = exported.get("exports", [])
    if len(exports) != 4:
        raise ValueError("Q1 export manifest does not describe exactly four core artifacts")
    export_hashes = {}
    for entry in exports:
        normalized = entry["export"].replace("\\", "/")
        marker = "/imports/Q1-current/"
        if marker not in normalized:
            raise ValueError(f"Unexpected historical export path: {normalized}")
        relative = normalized.split(marker, 1)[1]
        export_hashes[relative] = entry["export_sha256"]
    if export_hashes != {rel: item["sha256"] for rel, item in relative_imports.items()}:
        raise ValueError("Export manifest hashes disagree with frozen import manifest")
    mapping = pd.read_csv(IMPORT / "tables/mapping_assumptions.csv")
    train = pd.read_parquet(IMPORT / "intermediate/paired_train_1m.parquet")
    if mapping["mixture_domain"].tolist() != domains:
        raise ValueError("Q1 mapping domain order differs from named interface")
    if [column for column in train.columns if column.startswith("p_")] != [f"p_{name}" for name in domains]:
        raise ValueError("Q1 training recipe domain order differs from named interface")
    if len(interface["beta"]) != 17 or any(len(row) != 13 for row in interface["beta"]):
        raise ValueError("Q1 beta matrix is not 17 by 13")
    if len(interface["a"]) != 17 or any(len(row) != 13 for row in interface["a"]):
        raise ValueError("Q1 a matrix is not 17 by 13")
    if len(interface["gamma"]) != 17 or any(len(rows) != 17 or any(len(row) != 13 for row in rows) for rows in interface["gamma"]):
        raise ValueError("Q1 gamma tensor is not 17 by 17 by 13")
    if abs(sum(interface["pref"]) - 1.0) > 1e-10:
        raise ValueError("Q1 reference recipe is not closed")
    if interface.get("quality_reference") != "tables/quality_domains.csv, stratum=joint_unique":
        raise ValueError("Frozen Q1 quality reference definition changed")
    if int(mapping["Q_point_assumed"].notna().sum()) != 6 or int(mapping["Q_point_assumed"].isna().sum()) != 11:
        raise ValueError("Q1 mapped/unmapped quality domain count changed")

    conflict = IMPORT / "models/quality_conflict_reference.json"
    require_hash(conflict, contract["q1_formal_conflict_reference_sha256"])
    coverage = read_json(conflict)["parameters"]["source_coverage"]
    if abs(float(coverage) - 0.8) > 1e-12 or abs(float(coverage) - float(contract["q1_conflict_source_coverage"])) > 1e-12:
        raise ValueError("Q1 formal quality conflict source coverage is not frozen at 80%")

    # The upstream Q1 checkout may contain another version of these small
    # audit inputs.  The release uses Q2-local freeze-time copies exclusively.
    equivalence = read_json(ROOT / "runs/q1_current_63_64/audit/q1_bootstrap_equivalence.json")
    if equivalence.get("status") != "verified_current_equivalent" or equivalence.get("matching_replicates_at_absolute_tolerance_1e_minus_10") != 300:
        raise ValueError("Published Q1 bootstrap equivalence audit is incomplete")
    relative_hashes = equivalence.get("inputs_sha256_relative", {})
    expected_snapshots = {
        "models/frozen_main_model.json": contract["q1_frozen_model_sha256"],
        "models/quality_conflict_reference.json": contract["q1_formal_conflict_reference_sha256"],
        "final_report.md": contract["q1_final_report_sha256"],
        "intermediate/paired_test_1m.parquet": relative_hashes.get("imports/Q1-current/intermediate/paired_test_1m.parquet"),
        "tables/mixture_model_bootstrap300_replicates.csv": relative_hashes.get("imports/Q1-current/tables/mixture_model_bootstrap300_replicates.csv"),
        "tables/quality_reference_refit_resample20.csv": relative_hashes.get("imports/Q1-current/tables/quality_reference_refit_resample20.csv"),
    }
    if any(value is None for value in expected_snapshots.values()):
        raise ValueError("Published Q1 audit lacks checkout-independent snapshot hashes")
    prior_snapshots = contract.get("q1_validation_snapshot_files", [])
    if prior_snapshots:
        previous_hashes = {}
        for item in prior_snapshots:
            normalized = item["path"].replace("\\", "/")
            marker = "/imports/Q1-current/"
            if marker not in normalized:
                raise ValueError(f"Unexpected published Q1 snapshot path: {item['path']}")
            relative = normalized.split(marker, 1)[1]
            previous_hashes[relative] = item["sha256"]
        if previous_hashes != expected_snapshots:
            raise ValueError("Q1 snapshot hashes differ from published contract")
    for relative, expected in expected_snapshots.items():
        require_hash(IMPORT / relative, expected)

    contract["frozen_61_62_source"] = str(FROZEN)
    contract["q1_core_source_export_manifest"] = str(export_manifest)
    contract["q1_output_path"] = str(Q1_OUTPUT)
    contract["q1_formal_conflict_reference_copy"] = str(conflict)
    contract["q1_output_kind"] = "frozen_q1_snapshot_within_q2"
    contract["q1_validation_snapshot_files"] = [
        {"path": str(IMPORT / relative), "bytes": (IMPORT / relative).stat().st_size, "sha256": expected}
        for relative, expected in expected_snapshots.items()
    ]
    contract["audit_mode"] = "published_q2_snapshot"
    contract["q1_source_byte_identity_checked"] = False
    contract["q1_source_hashes_note"] = (
        "Q1 model/report source hashes are carried from the published freeze contract; "
        "this portable check validates Q2 copies only, not current Q1 source bytes."
    )
    return contract


def write_json_safely(target: Path, data: dict) -> Path | None:
    target.parent.mkdir(parents=True, exist_ok=True)
    backup = None
    if target.is_file():
        existing = target.read_bytes()
        formatted = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        if existing == formatted:
            return None
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = target.with_name(f"{target.stem}.backup-{stamp}{target.suffix}")
        shutil.copy2(target, backup)
    else:
        formatted = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    fd, temporary = tempfile.mkstemp(prefix=f".{target.stem}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(formatted)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return backup


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Write a smoke-test contract to DIR/audit/ without changing the published contract")
    args = parser.parse_args()
    contract = read_json(PUBLISHED_CONTRACT)
    result = verify_snapshot(contract)
    destination = PUBLISHED_CONTRACT if args.output_dir is None else args.output_dir.resolve() / "audit/frozen_input_contract.json"
    backup = write_json_safely(destination, result)
    print(f"Verified published Q2 snapshot: {len(result['frozen_files'])} frozen Q2 files, 4 Q1 interface files, 17 domains, formal conflict coverage 0.80")
    print(f"Wrote {destination}")
    if backup is not None:
        print(f"Previous contract backup: {backup}")
    print("Q1 source byte identity checked: false")


if __name__ == "__main__":
    main()
