"""Annotation-effort study: labelling from scratch vs correcting the tool's pre-labels (docs/EFFORT_STUDY.md).

    python scripts/effort_study.py

Reads data/effort_study/<clip>__<condition>/groundtruth.json after a person has labelled them in the web app's
Ground truth tab (the tab records time and actions per save in "effort"). Reports, per clip and condition:
time, actions, labelled objects, seconds per object, and agreement of the person's labels with the reference
ground truth in data/eval/<clip> (which also serves as a human check of that reference). For pre-labelled clips
it also reports how well the untouched pre-labels matched the reference.
"""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from btp_voice.evaluation import load_groundtruth, score   # noqa: E402

STUDY = ROOT / 'data' / 'effort_study'


def as_prediction(gt):
    return {'size': gt['size'], 'frames': {f['source_frame']: {o['track_id']: o['rle'] for o in f['objects']}
                                           for f in gt['frames']}}


def prompt_for(reference):
    kinds = sorted({t['category'] for t in reference['tracks'].values() if t.get('category')})
    return ' and '.join(kinds) or 'object'


def main():
    rows = []
    for path in sorted(STUDY.glob('*/groundtruth.json')):
        done = load_groundtruth(path)
        reference = load_groundtruth(ROOT / 'data' / 'eval' / done['study_of'] / 'groundtruth.json')
        effort = done.get('effort', [])
        seconds = sum(e['seconds'] for e in effort)
        actions = {}
        for e in effort:
            for k, v in e['actions'].items():
                actions[k] = actions.get(k, 0) + v
        objects = sum(len(f['objects']) for f in reference['frames'])
        prompt = prompt_for(reference)
        agreement = score(reference, as_prediction(done), prompt)
        row = {'clip': done['study_of'], 'condition': done['condition'], 'status': done.get('status'),
               'minutes': round(seconds / 60, 1), 'actions': sum(actions.values()), 'action_types': actions,
               'reference_objects': objects,
               'seconds_per_object': round(seconds / objects, 1) if objects and seconds else None,
               'agreement_f1': agreement['f1'], 'agreement_mask_iou': agreement['mean_iou'],
               'agreement_idf1': agreement['idf1']}
        rows.append(row)
    # How good were the untouched pre-labels? (the drafts the pre-labelled condition started from)
    for row in rows:
        if row['condition'] != 'prelabelled':
            continue
        start = STUDY / f"{row['clip']}__prelabelled" / 'start.json'
        if start.exists():
            reference = load_groundtruth(ROOT / 'data' / 'eval' / row['clip'] / 'groundtruth.json')
            s = score(reference, as_prediction(json.loads(start.read_text())), prompt_for(reference))
            row.update(prelabel_f1=s['f1'], prelabel_mask_iou=s['mean_iou'], prelabel_idf1=s['idf1'])
    if not any(r['minutes'] for r in rows):
        print('No timed sessions yet: label the study clips in the Ground truth tab first (docs/EFFORT_STUDY.md).')
    lines = ['| Clip | Condition | Minutes | Actions | Objects | s / object | Agreement F1 | Mask IoU | IDF1 |',
             '|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append(f"| {r['clip']} | {r['condition']} | {r['minutes']} | {r['actions']} | {r['reference_objects']} | "
                     f"{r['seconds_per_object']} | {r['agreement_f1']} | {r['agreement_mask_iou']} | {r['agreement_idf1']} |")
    for cond in ('scratch', 'prelabelled'):
        group = [r for r in rows if r['condition'] == cond and r['minutes']]
        if group:
            secs = sum(r['minutes'] * 60 for r in group) / sum(r['reference_objects'] for r in group)
            lines.append(f'\n**{cond}:** {secs:.1f} s per object over {len(group)} clip(s)')
    text = '\n'.join(lines)
    print(text)
    (STUDY / 'results.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')
    (STUDY / 'results.md').write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
