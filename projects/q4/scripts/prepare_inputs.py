"""Restore the archived C8 JSON inputs using only Python's standard library."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import tarfile

PROJECT = Path(__file__).resolve().parents[1]
DESTINATION = PROJECT / 'inputs/real_attachments/C_efficiency_evolution/detailed_results'


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def safe_target(name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or '..' in relative.parts or '\\' in name or ':' in name:
        raise ValueError(f'Unsafe archive path: {name}')
    target = (DESTINATION / name).resolve()
    if not target.is_relative_to(DESTINATION.resolve()):
        raise ValueError(f'Archive path escapes destination: {name}')
    return target


def main():
    manifest = json.loads((PROJECT / 'data/c8_manifest.json').read_text(encoding='utf-8'))
    archive = PROJECT / 'data' / manifest['archive']
    if archive.parent.resolve() != (PROJECT / 'data').resolve():
        raise ValueError('Unsafe archive filename')
    if digest(archive) != manifest['archive_sha256']:
        raise ValueError('C8 archive SHA-256 mismatch')
    expected = {row['path']: row for row in manifest['files']}
    if len(expected) != manifest['count'] or len(expected) != 1958:
        raise ValueError('C8 manifest count mismatch')
    seen = set()
    with tarfile.open(archive, 'r:xz') as package:
        for member in package:
            if not member.isfile() or member.name in seen or member.name not in expected:
                raise ValueError(f'Unexpected/duplicate/non-file archive member: {member.name}')
            row = expected[member.name]
            target = safe_target(member.name)
            if member.size != row['bytes']:
                raise ValueError(f'Archive member size mismatch: {member.name}')
            with package.extractfile(member) as stream:
                content = stream.read()
            if hashlib.sha256(content).hexdigest() != row['sha256']:
                raise ValueError(f'Archive member SHA-256 mismatch: {member.name}')
            if target.exists():
                if not target.is_file() or digest(target) != row['sha256']:
                    raise ValueError(f'Refusing to overwrite different existing input: {target}')
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
            seen.add(member.name)
    if seen != set(expected):
        raise ValueError('Archive is missing expected files')
    actual = {p.relative_to(DESTINATION).as_posix() for p in DESTINATION.rglob('*.json')}
    if actual != set(expected):
        raise ValueError('Unexpected JSON files in restored C8 directory')
    supplied = json.loads((PROJECT / 'INPUT_MANIFEST.json').read_text(encoding='utf-8'))
    for row in supplied['files']:
        path = (PROJECT / row['path']).resolve()
        if not path.is_relative_to((PROJECT / 'inputs').resolve()):
            raise ValueError('Unsafe frozen-input manifest path')
        if path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
            raise ValueError(f'Frozen input mismatch: {row["path"]}')
    print(f'OK: restored/verified {len(seen)} C8 JSON files; all other frozen inputs verified.')


if __name__ == '__main__':
    main()
