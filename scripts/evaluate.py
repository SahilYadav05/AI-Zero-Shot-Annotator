"""Run the annotator on every labelled clip and score it.

    python scripts/evaluate.py --tag baseline                     # all clips in data/eval with status verified
    python scripts/evaluate.py --tag baseline --clips fraunhofer_b
    python scripts/evaluate.py --score-only outputs/eval/<run>     # re-score saved predictions (no models)

Each clip is a folder data/eval/<clip>/ with groundtruth.json (see btp_voice/evaluation.py) and its video.
Draft ground truth (status "draft", not yet checked by a person) is skipped unless --include-drafts.

Writes outputs/eval/<timestamp>_<tag>/: one prediction folder per (clip, prompt), results.json with every
score plus the exact settings and code version, and results.md with the table for the report.
"""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from btp_voice.cli_common import configure_runtime, HUB  # noqa: E402

configure_runtime(offline=True)

from btp_voice.evaluation import (load_groundtruth, load_prediction, markdown_table, score,  # noqa: E402
                                  summarize)


# Thresholds and the verifier are tuned on DEV only; TEST numbers are reported. Fixed before any tuning.
SPLITS = {'dev': ['fraunhofer_b', 'koi_red_white', 'white_seabream', 'bedroom'],
          'test': ['fraunhofer_a', 'koi_orange_white', 'highway_cars', 'zebras', 'hippos']}


def clips(names=None, include_drafts=False):
    found = []
    for path in sorted((ROOT / 'data' / 'eval').glob('*/groundtruth.json')):
        gt = load_groundtruth(path)
        if names and gt['name'] not in names and path.parent.name not in names:
            continue
        if gt.get('status') != 'verified' and not include_drafts:
            print(f'[eval] skipping {path.parent.name}: ground truth is a draft (correct it in the app first)')
            continue
        found.append(gt)
    return found


def code_version():
    try:
        head = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return head.strip() + ('+uncommitted' if dirty else '')
    except OSError:
        return 'unknown'


def score_folder(out, gts):
    rows = []
    for gt in gts:
        for prompt_dir in sorted((out / gt['name']).glob('*')):
            if not (prompt_dir / 'frames.jsonl').exists():
                continue
            prediction = load_prediction(prompt_dir)
            result = score(gt, prediction)
            frames = prediction.get('processed_frames') or 0
            result.update(clip=gt['name'], annotation=gt.get('annotation', 'masks'),
                          seconds_per_frame=round(prediction['elapsed_seconds'] / frames, 2) if frames else None)
            rows.append(result)
    return rows


def write_report(out, rows, settings):
    total = summarize(rows)
    (out / 'results.json').write_text(json.dumps({'settings': settings, 'summary': total, 'rows': rows}, indent=1),
                                      encoding='utf-8')
    lines = [f"# Evaluation: {settings.get('tag')}", '',
             f"Code {settings.get('code')}, {settings.get('date')}. Settings: `{json.dumps(settings.get('options'))}`",
             '', markdown_table(rows), '', '**Overall (micro-average):** ' +
             ', '.join(f'{k} {v}' for k, v in total.items()), '',
             'Box-annotated clips (public benchmarks) are matched by box IoU >= 0.5; mask-annotated clips by mask '
             'IoU >= 0.5, so their mean_iou is mask quality.']
    (out / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tag', default='run', help='Name for this experiment, e.g. baseline or self-correct.')
    parser.add_argument('--clips', nargs='*', help='Only these clips (folder names in data/eval).')
    parser.add_argument('--prompts', nargs='*', help='Override the prompts stored with each clip.')
    parser.add_argument('--include-drafts', action='store_true')
    parser.add_argument('--score-only', type=Path, help='Re-score an existing outputs/eval/<run> folder.')
    parser.add_argument('--max-side', type=int, default=960)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--detect-every', type=int, default=10)
    parser.add_argument('--max-tracks', type=int, default=300)
    parser.add_argument('--max-objects', type=int, default=200)
    parser.add_argument('--box-threshold', type=float, default=.25)
    parser.add_argument('--detector', default='tiny')
    parser.add_argument('--tracker', choices=['sam2', 'detect'], default='sam2')
    parser.add_argument('--fp32', action='store_true')
    parser.add_argument('--split', choices=sorted(SPLITS), help='Use the dev (tuning) or test (reporting) clips.')
    parser.add_argument('--self-correct', action='store_true', help='Two-pass annotation with self-correction.')
    parser.add_argument('--sc-options', default='{}', help='JSON overrides, e.g. {"backward": false}.')
    parser.add_argument('--recorrect', type=Path, help='Re-run only self-correction on this self-corrected run.')
    args = parser.parse_args()
    if args.split:
        args.clips = (args.clips or []) + SPLITS[args.split]
    gts = clips(args.clips, args.include_drafts)
    if not gts:
        raise SystemExit('No ground-truth clips found under data/eval (see scripts/import_fraunhofer.py).')
    if args.recorrect:
        # Re-run only the self-correction pass on an existing self-corrected run (pass-1 tracking reused).
        import shutil
        from btp_voice.annotation import Annotator
        from btp_voice.prompts import parse_commands
        from btp_voice.selfcorrect import self_correct
        from btp_voice.video import SamVideoTracker
        engine = Annotator(HUB, 'auto', True, args.detector, 'tiny')
        tracker = SamVideoTracker(HUB, engine.device, True, 'tiny')
        out = ROOT / 'outputs' / 'eval' / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.tag}"
        for gt in gts:
            for prompt_dir in sorted((args.recorrect / gt['name']).glob('*')):
                if not (prompt_dir / 'raw_frames.jsonl').exists():
                    continue
                target = out / gt['name'] / prompt_dir.name
                target.mkdir(parents=True, exist_ok=True)
                for name in ('raw_frames.jsonl', 'raw_video.json', 'raw_annotated.mp4'):
                    if (prompt_dir / name).exists():
                        shutil.copyfile(prompt_dir / name, target / name)
                prompt = json.loads((prompt_dir / 'video.json').read_text(encoding='utf-8'))['prompt']
                print(f'[recorrect] {gt["name"]}: "{prompt}"', flush=True)
                self_correct(target, ROOT / gt['video'], parse_commands(prompt), engine, tracker,
                             json.loads(args.sc_options))
        settings = {'tag': args.tag, 'code': code_version(), 'date': time.strftime('%Y-%m-%d %H:%M'),
                    'recorrected_from': str(args.recorrect), 'sc_options': json.loads(args.sc_options)}
        write_report(out, score_folder(out, gts), settings)
        return
    if args.score_only:
        settings = json.loads((args.score_only / 'results.json').read_text()).get('settings', {}) \
            if (args.score_only / 'results.json').exists() else {'tag': args.tag}
        write_report(args.score_only, score_folder(args.score_only, gts), settings)
        return
    from btp_voice.annotation import Annotator
    from btp_voice.prompts import parse_commands
    from btp_voice.video import SamVideoTracker, annotate_video
    options = {'box_threshold': args.box_threshold, 'max_objects': args.max_objects}
    sc_options = json.loads(args.sc_options)
    settings = {'tag': args.tag, 'code': code_version(), 'date': time.strftime('%Y-%m-%d %H:%M'),
                'options': {'max_side': args.max_side, 'stride': args.stride, 'detect_every': args.detect_every,
                            'max_tracks': args.max_tracks, 'detector': args.detector, 'tracker': args.tracker,
                            'fp32': args.fp32, 'self_correct': args.self_correct, 'sc_options': sc_options,
                            **options}}
    out = ROOT / 'outputs' / 'eval' / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.tag}"
    engine = Annotator(HUB, 'auto', True, args.detector, 'tiny')
    tracker = SamVideoTracker(HUB, engine.device, True, 'tiny', half=False if args.fp32 else None) \
        if args.tracker == 'sam2' else None
    pass1 = {}     # (clip, object kinds) -> run folder whose pass-1 tracking can be reused
    for gt in gts:
        for prompt in args.prompts or gt.get('prompts', []):
            print(f'\n[eval] {gt["name"]}: "{prompt}"')
            common = dict(stride=args.stride, max_side=args.max_side, duration=gt.get('duration'),
                          detect_every=args.detect_every, max_tracks=args.max_tracks, save_masks=False,
                          save_frames=False, detection_options=options)
            target = out / gt['name'] / prompt.replace(' ', '_')
            if args.self_correct:
                from btp_voice.selfcorrect import annotate_video_corrected, tracking_queries
                queries = parse_commands(prompt)
                kinds = (gt['name'], tuple(q.object_name for q in tracking_queries(queries)))
                annotate_video_corrected(ROOT / gt['video'], target, queries, engine, tracker,
                                         correction_options=sc_options, reuse_pass1=pass1.get(kinds), **common)
                pass1.setdefault(kinds, target)
            else:
                annotate_video(ROOT / gt['video'], target, parse_commands(prompt), engine, tracker, **common)
    write_report(out, score_folder(out, gts), settings)


if __name__ == '__main__':
    main()
