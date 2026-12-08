"""按发布清单核对 A1–A18；默认核对随包文件，--full 要求全量输入齐备。"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'real_attachments/A_data_value')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'provenance/input_manifest.json').read_text(encoding='utf-8'))
    checked, omitted, problems = [], [], []
    for row in manifest['files']:
        relative = Path(row['path']).relative_to('real_attachments/A_data_value')
        path = args.data_dir / relative
        if not path.is_file():
            if args.full or row['included']:
                problems.append(row['id'] + ': missing ' + str(relative))
            else:
                omitted.append(row['id'])
            continue
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != row['sha256']:
            problems.append(row['id'] + ': SHA-256 mismatch')
        else:
            checked.append(row['id'])
    print(json.dumps({'status': 'failed' if problems else 'passed', 'checked': checked, 'external_not_included': omitted, 'problems': problems}, ensure_ascii=False, indent=2))
    raise SystemExit(1 if problems else 0)
