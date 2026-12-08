"""Download the four original Q1 data files and verify their frozen identities.

Only Python's standard library is needed. Existing files are never replaced.
Verified temporary files are published atomically with a no-overwrite hard link.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://github.com/Kore-yoshi/F-Huawei/releases/download/v1.0.0/"
PREFIX = PurePosixPath("real_attachments/A_data_value")
EXTERNAL_IDS = {"A1", "A2", "A3", "A18"}
BLOCK_SIZE = 1024 * 1024


def external_records(manifest_path: Path) -> list[dict]:
    records = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    selected = [row for row in records if row["id"] in EXTERNAL_IDS]
    if len(selected) != 4 or {row["id"] for row in selected} != EXTERNAL_IDS:
        raise ValueError("Manifest must contain exactly one A1, A2, A3 and A18")
    names = set()
    for row in selected:
        relative = PurePosixPath(row["path"])
        if ".." in relative.parts or "\\" in row["path"] or ":" in row["path"]:
            raise ValueError("Unsafe data path in manifest")
        relative.relative_to(PREFIX)
        if (not relative.name.endswith(".xz") or relative.name in names
                or not isinstance(row["bytes"], int) or row["bytes"] <= 0
                or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"])):
            raise ValueError("Invalid external-data identity in manifest")
        names.add(relative.name)
    return selected


def matches(path: Path, row: dict) -> bool:
    if path.is_symlink() or not path.is_file() or path.stat().st_size != row["bytes"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest() == row["sha256"]


def download_one(row: dict, data_dir: Path, base_url: str = BASE_URL,
                 opener=urlopen) -> str:
    """Return 'downloaded' or 'already verified'; raise on any identity mismatch."""
    data_dir = data_dir.resolve()
    relative = PurePosixPath(row["path"]).relative_to(PREFIX)
    if ".." in relative.parts or "\\" in str(relative) or ":" in str(relative):
        raise ValueError("Unsafe data path")
    target = data_dir.joinpath(*relative.parts)
    if not target.resolve().is_relative_to(data_dir):
        raise ValueError("Data path escapes destination")
    if target.exists() or target.is_symlink():
        if matches(target, row):
            return "already verified"
        raise ValueError(f"Refusing to overwrite different existing file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    request = Request(base_url.rstrip("/") + "/" + quote(relative.name),
                      headers={"User-Agent": "F-Huawei-Q1-data-downloader/1.0"})
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", prefix=".q1-download-",
                                         suffix=".part", dir=target.parent,
                                         delete=False) as output:
            temporary = Path(output.name)
            digest = hashlib.sha256()
            size = 0
            with opener(request, timeout=60) as response:
                while block := response.read(BLOCK_SIZE):
                    size += len(block)
                    if size > row["bytes"]:
                        raise ValueError(f"Downloaded data exceeds expected size: {row['id']}")
                    digest.update(block)
                    output.write(block)
            if size != row["bytes"] or digest.hexdigest() != row["sha256"]:
                raise ValueError(f"Downloaded size/SHA-256 mismatch: {row['id']}")
            output.flush()
            os.fsync(output.fileno())
        # Both paths are on the same filesystem. link() publishes atomically and
        # fails if another process created the destination; replace() would not.
        try:
            os.link(temporary, target)
        except FileExistsError:
            if matches(target, row):
                return "already verified"
            raise ValueError(f"Refusing to overwrite concurrently created file: {target}")
        return "downloaded"
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=ROOT / "real_attachments/A_data_value",
                        help="Destination containing the A_data_value files")
    args = parser.parse_args()
    try:
        rows = external_records(ROOT / "provenance/input_manifest.json")
        print(f"Full Q1 data: {sum(row['bytes'] for row in rows) / 1024**2:.1f} MiB; "
              "already verified files are skipped.")
        for row in rows:
            print(f"{row['id']}: {PurePosixPath(row['path']).name}", flush=True)
            print("  " + download_one(row, args.data_dir), flush=True)
    except (OSError, ValueError, KeyError, URLError) as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        print("Existing data was not overwritten. Check the release/network and retry.",
              file=sys.stderr)
        return 1
    print("OK: all four external Q1 inputs match the frozen size and SHA-256.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
