"""Package the project as a zip.

    python scripts/make_zip.py                 # dist/BTP_full.zip  (code + demos + models, ~1.9 GB)
    python scripts/make_zip.py --no-models     # dist/BTP_code_and_demos.zip (models download on first run)
"""
from pathlib import Path
import argparse
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {'.venv', 'outputs', '__pycache__', '.cache', 'dist', 'hf_home', '.git'}
SKIP_FILES = {'voice-settings.json'}
STORED = {'.safetensors', '.bin', '.mp4', '.jpg', '.png', '.wav', '.zip'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-models', action='store_true')
    args = parser.parse_args()
    name = 'BTP_code_and_demos.zip' if args.no_models else 'BTP_full.zip'
    target = ROOT / 'dist' / name
    target.parent.mkdir(exist_ok=True)
    count = 0
    with zipfile.ZipFile(target, 'w', allowZip64=True) as archive:
        for path in sorted(ROOT.rglob('*')):
            relative = path.relative_to(ROOT)
            if path.is_dir() or path.name in SKIP_FILES or any(part in SKIP_DIRS for part in relative.parts):
                continue
            if args.no_models and relative.parts[0] == '.models':
                continue
            method = zipfile.ZIP_STORED if path.suffix.lower() in STORED else zipfile.ZIP_DEFLATED
            archive.write(path, Path('BTP') / relative, compress_type=method)
            count += 1
    print(f'{target}  ({count} files, {target.stat().st_size / 1e6:.0f} MB)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
