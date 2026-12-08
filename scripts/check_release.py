"""Check a release manifest, source syntax, publication hygiene and local links.

Standard-library only. Findings never include matched credential values.
The manifest must contain entries with path, bytes and sha256; it excludes
itself. Optional release_check_policy.json may document exact omitted links.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit


CACHE_PARTS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
               ".ipynb_checkpoints", "node_modules", ".venv", "venv"}
SECRET_NAMES = {"credentials.json", ".netrc", ".npmrc", "id_rsa", "id_ed25519",
                "id_ecdsa", "cookies.txt", "cookies.json"}
TEXT_SUFFIXES = {".py", ".md", ".json", ".jsonl", ".csv", ".txt", ".yaml",
                 ".yml", ".toml", ".ini", ".cfg", ".sh", ".ps1", ".html"}
SECRET_PATTERNS = [
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{50,}\b"),
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b"),
    re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{40,}\b"),
    re.compile(r"(?i)\bauthorization\s*[:=]\s*[\"']?Bearer\s+[A-Za-z0-9._-]{32,}"),
]
PERSONAL_PATH = re.compile(
    r"[A-Za-z]:[\\/]+(?:Users|用户)[\\/]+[^\\/\s\"']+|/(?:Users|home)/[^/\s\"']+",
    re.IGNORECASE,
)
INLINE_LINK = re.compile(r"!?\[[^\]\n]*\]\(\s*(<[^>]+>|(?:\\.|[^()\s]|\([^()]*\))+)(?:\s+[\"'][^\n]*?[\"'])?\s*\)")
REFERENCE_LINK = re.compile(r"^\s*\[(?!\^)[^\]]+\]:\s*(<[^>]+>|\S+)", re.MULTILINE)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def relative_files(root: Path) -> dict[str, Path]:
    return {p.relative_to(root).as_posix(): p for p in root.rglob("*")
            if p.is_file() and p.relative_to(root).parts[0] != ".git"}


def check_manifest(root: Path, path: Path, files: dict[str, Path], errors: list[str]) -> bool:
    if not path.is_file():
        errors.append("manifest missing: release_manifest.json must be generated before checking")
        return False
    try:
        entries = json.loads(path.read_text(encoding="utf-8-sig"))["entries"]
        if not isinstance(entries, list):
            raise ValueError("entries must be a list")
    except (ValueError, KeyError, TypeError):
        errors.append("manifest format invalid: expected an object with entries[]")
        return False
    manifest_name = path.relative_to(root).as_posix()
    listed: set[str] = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"manifest entry {index} is not an object")
            continue
        name, size, expected = (entry.get(k) for k in ("path", "bytes", "sha256"))
        if (not isinstance(name, str) or not name or "\\" in name or ":" in name
                or PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts
                or PurePosixPath(name).as_posix() != name):
            errors.append(f"manifest entry {index} has an unsafe or noncanonical relative path")
            continue
        if name == manifest_name or name in listed:
            errors.append(f"manifest self-reference or duplicate: {name}")
            continue
        listed.add(name)
        if (not isinstance(size, int) or isinstance(size, bool) or size < 0
                or not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected)):
            errors.append(f"manifest size/hash field invalid: {name}")
            continue
        item = files.get(name)
        if item is None:
            errors.append(f"manifest file missing: {name}")
        elif item.is_symlink() or not item.resolve().is_relative_to(root):
            errors.append(f"manifest link escapes or aliases release: {name}")
        elif item.stat().st_size != size or digest(item) != expected.lower():
            errors.append(f"manifest size/SHA-256 mismatch: {name}")
    for name in sorted(set(files) - listed - {manifest_name}):
        errors.append(f"unlisted release file: {name}")
    return True


def read_policy(root: Path, errors: list[str]) -> dict[tuple[str, str], str]:
    path = root / "release_check_policy.json"
    if not path.exists():
        return {}
    try:
        rows = json.loads(path.read_text(encoding="utf-8-sig")).get("allowed_missing_links", [])
        allowed = {}
        for row in rows:
            source, target, reason = (row[k] for k in ("source", "target", "reason"))
            if not all(isinstance(v, str) and v.strip() for v in (source, target, reason)):
                raise ValueError("empty policy field")
            if (source, target) in allowed or not (root / source).is_file():
                raise ValueError("duplicate or missing source")
            allowed[source, target] = reason
        return allowed
    except (ValueError, KeyError, TypeError):
        errors.append("invalid release_check_policy.json; exact source/target/reason records required")
        return {}


def check_contents(root: Path, files: dict[str, Path], max_bytes: int,
                   errors: list[str], warnings: list[str]) -> None:
    allowed_links = read_policy(root, errors)
    for name, path in sorted(files.items()):
        parts, suffix, base = set(path.relative_to(root).parts), path.suffix.lower(), path.name.lower()
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            errors.append(f"symbolic link is not a release artifact: {name}")
            continue
        if ".git" in parts:
            errors.append(f"nested Git metadata: {name}")
        if parts & CACHE_PARTS or suffix in {".pyc", ".pyo"} or base in {".ds_store", "thumbs.db"}:
            errors.append(f"cache/build artifact: {name}")
        if suffix in {".zip", ".7z", ".rar"}:
            errors.append(f"historical archive: {name}")
        if path.stat().st_size > max_bytes:
            errors.append(f"file exceeds configured size limit: {name}")
        env_secret = (base == ".env" or base.startswith(".env.")) and not base.endswith((".example", ".sample", ".template"))
        if env_secret or base in SECRET_NAMES or suffix in {".pem", ".key", ".p12", ".pfx"}:
            errors.append(f"possible credential filename: {name}")
        if suffix not in TEXT_SUFFIXES and base not in {".gitignore", ".gitattributes"}:
            continue
        try:
            content = path.read_text(encoding="utf-8-sig")
        except UnicodeError:
            errors.append(f"text file is not UTF-8: {name}")
            continue
        if any(pattern.search(content) for pattern in SECRET_PATTERNS):
            errors.append(f"possible credential content: {name}")
        if PERSONAL_PATH.search(content):
            warnings.append(f"personal-machine path recorded; inspect provenance without altering raw evidence: {name}")
        if suffix == ".py":
            try:
                ast.parse(content, filename=name)
            except (SyntaxError, ValueError):
                errors.append(f"Python syntax invalid: {name}")
        if suffix != ".md":
            continue
        # Example code is not a rendered document link.
        prose = re.sub(r"(?ms)^\s*(`{3,}|~{3,}).*?^\s*\1\s*$", "", content)
        targets = {m.group(1).strip("<>") for pattern in (INLINE_LINK, REFERENCE_LINK)
                   for m in pattern.finditer(prose)}
        for target in sorted(targets):
            if target.startswith("#"):
                continue
            if re.match(r"^[A-Za-z]:[\\/]", target) or target.startswith("file:"):
                errors.append(f"nonportable local Markdown link: {name}")
                continue
            if urlsplit(target).scheme or target.startswith("//"):
                continue
            local = unquote(target.split("#", 1)[0].split("?", 1)[0])
            resolved = ((root / local.lstrip("/")) if local.startswith("/") else (path.parent / local)).resolve()
            if resolved.is_relative_to(root) and resolved.exists():
                continue
            if (name, target) in allowed_links:
                warnings.append(f"documented omitted full-run link: {name} -> {target}")
            else:
                errors.append(f"missing required Markdown target: {name} -> {target}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--max-file-mib", type=float, default=50,
                        help="Release policy size ceiling, default 50 MiB; source tar.xz is allowed")
    args = parser.parse_args()
    if args.max_file_mib <= 0:
        parser.error("--max-file-mib must be positive")
    root = args.root.resolve()
    errors: list[str] = []
    warnings: list[str] = []
    files = relative_files(root)
    parsed = check_manifest(root, root / "release_manifest.json", files, errors)
    if parsed:
        check_contents(root, files, int(args.max_file_mib * 1024 ** 2), errors, warnings)
    for finding in sorted(set(warnings)):
        print("WARN", finding)
    for finding in sorted(set(errors)):
        print("FAIL", finding)
    print(f"Checked {len(files)} files; {len(set(errors))} failure(s), {len(set(warnings))} warning(s).")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
