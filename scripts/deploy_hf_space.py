"""Publish the web app as a Hugging Face Space (free CPU hardware works; a GPU Space is much faster).

1. Create a free account at https://huggingface.co and an access token with WRITE permission
   (https://huggingface.co/settings/tokens).
2. Log in once:              huggingface-cli login        (or set the HF_TOKEN environment variable)
3. Deploy:                   python scripts/deploy_hf_space.py --space YOUR_USERNAME/voice-annotator
4. Open the printed URL. The first build takes ~5-10 minutes; the models download inside the Space on first use.

Re-run step 3 after changing the code to update the Space. Add --private to keep it private.
"""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]

SPACE_HEADER = """---
title: Voice Guided Annotator
emoji: 🐟
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.50.0
python_version: "3.11"
app_file: app.py
pinned: false
short_description: Text/voice prompts -> Grounding DINO + SAM 2.1 masks
---

"""

IGNORE = ['.models/**', '.venv/**', 'outputs/**', '**/__pycache__/**', '.cache/**', '*.zip', 'README.md',
          'voice-settings.json', 'docs/previous_verification/**']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--space', required=True, help='USERNAME/SPACE_NAME')
    parser.add_argument('--private', action='store_true')
    parser.add_argument('--token', help='Hugging Face write token (default: saved login / HF_TOKEN).')
    args = parser.parse_args()
    from huggingface_hub import HfApi
    api = HfApi(token=args.token)
    try:
        user = api.whoami()['name']
    except Exception:
        print('Not logged in. Run  huggingface-cli login  (token with WRITE access) or pass --token.')
        return 1
    print(f'Logged in as {user}. Creating/updating Space {args.space} ...')
    api.create_repo(args.space, repo_type='space', space_sdk='gradio', private=args.private, exist_ok=True)
    readme = SPACE_HEADER + (ROOT / 'README.md').read_text(encoding='utf-8')
    api.upload_file(path_or_fileobj=readme.encode('utf-8'), path_in_repo='README.md', repo_id=args.space,
                    repo_type='space', commit_message='Update README')
    api.upload_file(path_or_fileobj=b'ffmpeg\nlibportaudio2\n', path_in_repo='packages.txt', repo_id=args.space,
                    repo_type='space', commit_message='System packages')
    api.upload_folder(folder_path=str(ROOT), repo_id=args.space, repo_type='space', ignore_patterns=IGNORE,
                      commit_message='Deploy annotator')
    print(f'\nDone: https://huggingface.co/spaces/{args.space}')
    print('The first build takes a few minutes. Settings -> Hardware lets you switch to a GPU for fast video.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
