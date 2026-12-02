"""Extra training data for the track verifier: track-level labels (real object or not), no masks needed.

    python scripts/verifier_tracks.py run   goldfish_plants --prompt fish     # pass 1 + 2, verifier switched off
    python scripts/verifier_tracks.py sheet goldfish_plants                   # crops of every candidate track
    python scripts/verifier_tracks.py save  goldfish_plants --real 1,2,5 --fake 3,4
    python scripts/verifier_tracks.py refresh all      # recompute features after the feature set changed

Clips live in data/verifier_train/<clip>/video.mp4 (never use test clips here). `save` writes
data/verifier_train/<clip>/track_labels.json with each track's features and label, so scripts/fit_verifier.py
can use it without the run folder.
"""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from btp_voice.cli_common import configure_runtime, HUB  # noqa: E402

configure_runtime(offline=True)

TRAIN = ROOT / 'data' / 'verifier_train'


def run(clip, prompt, max_side):
    from btp_voice.annotation import Annotator
    from btp_voice.prompts import parse_commands
    from btp_voice.selfcorrect import annotate_video_corrected
    from btp_voice.video import SamVideoTracker
    engine = Annotator(HUB, 'auto', True, 'tiny', 'tiny')
    tracker = SamVideoTracker(HUB, engine.device, True, 'tiny')
    out = TRAIN / clip / 'run'
    import shutil
    shutil.rmtree(out, ignore_errors=True)
    annotate_video_corrected(TRAIN / clip / 'video.mp4', out, parse_commands(prompt), engine, tracker,
                             correction_options={'verify': False, 'attributes': False}, stride=2, max_side=max_side,
                             max_tracks=150, save_masks=False, save_frames=False,
                             detection_options={'max_objects': 150})
    print(f'{clip}: {out}')


def sheet(clip, per_track=4):
    from PIL import Image, ImageDraw
    from btp_voice.annotation import mask_box
    from btp_voice.selfcorrect import Run, load_frames, _sample
    run_dir = TRAIN / clip / 'run'
    run = Run(run_dir)
    # Candidate tracks = those in candidates.jsonl (after geometric repairs).
    cand = {}
    for line in (run_dir / 'candidates.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        cand[row['source_frame']] = {o['track_id']: o['rle'] for o in row['objects']}
    run.rles = {s: cand.get(s, {}) for s in run.sources}
    frames = load_frames(TRAIN / clip / 'video.mp4', run.sources, run.size)
    tids = sorted({t for s in run.sources for t in run.rles[s]})
    rows = []
    for tid in tids:
        picked = _sample(run.frames_of(tid), per_track)
        row = Image.new('RGB', (40 + 200 * per_track, 150), (20, 20, 20))
        ImageDraw.Draw(row).text((4, 60), f'#{tid}', fill=(255, 255, 0))
        for k, s in enumerate(picked):
            mask = run.mask(s, tid)
            x1, y1, x2, y2 = mask_box(mask)
            pad = max(12, 0.5 * max(x2 - x1, y2 - y1))
            img = Image.fromarray(frames[s])
            ImageDraw.Draw(img).rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=2)
            crop = img.crop((max(0, x1 - pad), max(0, y1 - pad), min(img.width, x2 + pad), min(img.height, y2 + pad)))
            crop.thumbnail((195, 145))
            row.paste(crop, (40 + 200 * k, 2))
        rows.append(row)
    out = []
    for start in range(0, len(rows), 8):
        group = rows[start:start + 8]
        page = Image.new('RGB', (group[0].width, 150 * len(group)))
        for k, r in enumerate(group):
            page.paste(r, (0, 150 * k))
        path = TRAIN / clip / f'tracks_{start // 8}.jpg'
        page.save(path, quality=88)
        out.append(path)
    print('\n'.join(str(p) for p in out))
    print('tracks:', tids)


def save(clip, real, fake, note=''):
    report = json.loads((TRAIN / clip / 'run' / 'video.json').read_text(encoding='utf-8'))
    features = report['self_correction']['features']
    raw = json.loads((TRAIN / clip / 'run' / 'raw_video.json').read_text(encoding='utf-8'))
    nouns = {t['track_id']: t.get('noun') for t in raw['tracks']}
    rows = []
    for tid, label in [(t, 1) for t in real] + [(t, 0) for t in fake]:
        if str(tid) not in features:
            raise SystemExit(f'track {tid} has no features (rejected before verification or wrong id)')
        rows.append({'track': tid, 'real': label, 'noun': nouns.get(tid), 'frames': features[str(tid)]['frames'],
                     'features': features[str(tid)]})
    data = {'clip': clip, 'labelled_by': 'claude (visual review of track crops)', 'note': note, 'tracks': rows}
    (TRAIN / clip / 'track_labels.json').write_text(json.dumps(data, indent=1), encoding='utf-8')
    print(f'{clip}: {len(real)} real, {len(fake)} not real -> track_labels.json')


def refresh(clip, engine=None, tracker=None):
    """Recompute pass 2 (and so the features) on the stored pass-1 run after the feature set changed, keeping the
    labels. Refuses if the candidate tracks are no longer the same."""
    from btp_voice.annotation import Annotator
    from btp_voice.prompts import parse_commands
    from btp_voice.selfcorrect import self_correct
    from btp_voice.video import SamVideoTracker
    run_dir = TRAIN / clip / 'run'
    before = {o['track_id'] for line in (run_dir / 'candidates.jsonl').read_text(encoding='utf-8').splitlines()
              for o in json.loads(line)['objects']}
    engine = engine or Annotator(HUB, 'auto', True, 'tiny', 'tiny')
    tracker = tracker or SamVideoTracker(HUB, engine.device, True, 'tiny')
    prompt = json.loads((run_dir / 'video.json').read_text(encoding='utf-8'))['prompt']
    self_correct(run_dir, TRAIN / clip / 'video.mp4', parse_commands(prompt), engine, tracker,
                 {'verify': False, 'attributes': False})
    after = {o['track_id'] for line in (run_dir / 'candidates.jsonl').read_text(encoding='utf-8').splitlines()
             for o in json.loads(line)['objects']}
    labels_path = TRAIN / clip / 'track_labels.json'
    data = json.loads(labels_path.read_text(encoding='utf-8'))
    labelled = {t['track'] for t in data['tracks']}
    if not labelled <= after:
        raise SystemExit(f'{clip}: labelled tracks {sorted(labelled - after)} no longer exist - relabel this clip')
    if before != after:
        print(f'{clip}: note - candidate set changed ({len(before)} -> {len(after)} tracks), labelled ones kept')
    features = json.loads((run_dir / 'video.json').read_text(encoding='utf-8'))['self_correction']['features']
    for t in data['tracks']:
        t['features'] = features[str(t['track'])]
    labels_path.write_text(json.dumps(data, indent=1), encoding='utf-8')
    print(f'{clip}: features refreshed for {len(data["tracks"])} labelled tracks')
    return engine, tracker


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['run', 'sheet', 'save', 'refresh'])
    parser.add_argument('clip')
    parser.add_argument('--prompt', default='fish')
    parser.add_argument('--max-side', type=int, default=960)
    parser.add_argument('--real', default='')
    parser.add_argument('--fake', default='')
    parser.add_argument('--note', default='')
    args = parser.parse_args()
    ids = lambda text: [int(x) for x in text.split(',') if x.strip()]
    if args.command == 'run':
        run(args.clip, args.prompt, args.max_side)
    elif args.command == 'sheet':
        sheet(args.clip)
    elif args.command == 'refresh':
        models = (None, None)
        for clip in ([p.parent.name for p in sorted(TRAIN.glob('*/track_labels.json'))]
                     if args.clip == 'all' else [args.clip]):
            models = refresh(clip, *models)
    else:
        save(args.clip, ids(args.real), ids(args.fake), args.note)


if __name__ == '__main__':
    main()
