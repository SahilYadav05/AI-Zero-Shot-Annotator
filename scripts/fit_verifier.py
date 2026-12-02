"""Fit the track-level object verifier on DEV self-correction runs.

    python scripts/fit_verifier.py outputs/eval/<dev run 1> [<dev run 2> ...]

For every candidate track (after the geometric repairs, before rejection) the label is: does it match a real
object of the requested kind in at least half of the labelled frames where it is visible? Features come from
video.json (self_correction.features). A logistic regression (L2, standardised features) is fitted; the
decision threshold maximises frame-weighted F1, so wrongly rejecting a long real track costs more than keeping a
short false one. Leave-one-clip-out accuracy is printed to show how well it generalises.
Track-level labels from scripts/verifier_tracks.py (data/verifier_train/*/track_labels.json) are added
automatically. Never put test clips there.
Writes btp_voice/verifier.json.
"""
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from btp_voice.evaluation import (_box_iou_matrix, _iou_matrix, _match, _resize, _scaled_box,   # noqa: E402
                                  expected_tracks, load_groundtruth)
from btp_voice.exports import rle_decode                                                     # noqa: E402
from btp_voice.selfcorrect import FEATURE_SETS, FEATURES, VERIFIER_PATH, derived                                    # noqa: E402


def track_labels(gt, run_dir, noun):
    """{candidate track: (is_real_object, frames_seen_in_gt_frames)}"""
    report = json.loads((run_dir / 'video.json').read_text(encoding='utf-8'))
    size_pred = report['working_size']
    expected = expected_tracks(gt, noun)
    # Only tracks of this object kind (a "person" track is not a false "bed").
    raw = json.loads((run_dir / 'raw_video.json').read_text(encoding='utf-8'))
    own_kind = {t['track_id'] for t in raw['tracks'] if t.get('noun', noun) == noun}
    cand = {}
    for line in (run_dir / 'candidates.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        cand[row['source_frame']] = {o['track_id']: o['rle'] for o in row['objects'] if o['track_id'] in own_kind}
    hits, seen = {}, {}
    for frame in gt['frames']:
        source = frame['source_frame']
        if source not in cand:
            continue
        objects = frame['objects']
        preds = list(cand[source].items())
        if not preds:
            continue
        if any('rle' not in o for o in objects):
            gboxes = [o['box'] for o in objects]
            pboxes = [_scaled_box(rle_decode(r), size_pred, gt['size']) for _, r in preds]
            iou = _box_iou_matrix(gboxes, [b if b is not None else [0, 0, 0, 0] for b in pboxes])
        else:
            iou = _iou_matrix([rle_decode(o['rle']).astype(bool) for o in objects],
                              [_resize(rle_decode(r).astype(bool), gt['size']) for _, r in preds])
        matched = {p: objects[g]['track_id'] for g, p, _ in _match(iou)}
        for p, (tid, _) in enumerate(preds):
            seen[tid] = seen.get(tid, 0) + 1
            if matched.get(p) in expected:
                hits[tid] = hits.get(tid, 0) + 1
    return {tid: (hits.get(tid, 0) >= 0.5 * n, n) for tid, n in seen.items()}


def collect(run_dirs):
    rows, seen_keys = [], set()
    gts = {p.parent.name: load_groundtruth(p) for p in (ROOT / 'data' / 'eval').glob('*/groundtruth.json')}
    for run in run_dirs:
        for clip_dir in sorted(Path(run).iterdir()):
            if clip_dir.name not in gts:
                continue
            for prompt_dir in sorted(clip_dir.iterdir()):
                if not (prompt_dir / 'candidates.jsonl').exists():
                    continue
                report = json.loads((prompt_dir / 'video.json').read_text(encoding='utf-8'))
                features = report.get('self_correction', {}).get('features', {})
                nouns = {q['object_name'] for q in report['requests']}
                for noun in nouns:
                    labels = track_labels(gts[clip_dir.name], prompt_dir, noun)
                    for tid, (real, frames) in labels.items():
                        f = features.get(str(tid))
                        # Prompts of one clip share pass 1: count each (clip, object kind, track) once.
                        key = (clip_dir.name, noun, tid, round(f['det_mean'], 4) if f else None)
                        if f is None or key in seen_keys:
                            continue
                        seen_keys.add(key)
                        rows.append({'clip': clip_dir.name, 'prompt': prompt_dir.name, 'track': tid,
                                     'real': int(real), 'weight': frames, 'f': derived(f)})
    return rows


def collect_track_labels(folder=ROOT / 'data' / 'verifier_train'):
    """Extra rows from scripts/verifier_tracks.py (track-level labels). Weight = visible share of the clip x 15,
    the same scale as a fully visible track on an own ground-truth clip (15 labelled frames)."""
    rows = []
    for path in sorted(Path(folder).glob('*/track_labels.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        for t in data['tracks']:
            f = t['features']
            rows.append({'clip': data['clip'], 'prompt': 'track_labels', 'track': t['track'], 'real': t['real'],
                         'weight': max(1.0, 15 * f['length_fraction']), 'f': derived(f)})
    return rows


def matrix(rows, names=None):
    return np.array([[r['f'][k] for k in (names or FEATURES)] for r in rows], float)


def fit(rows, l2=1.0):
    from scipy.optimize import minimize
    x = matrix(rows)
    y = np.array([r['real'] for r in rows], float)
    w = np.array([r['weight'] for r in rows], float)
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = (x - mean) / std
    pos = w[y == 1].sum()
    neg = w[y == 0].sum()
    cw = np.where(y == 1, 0.5 / max(pos, 1), 0.5 / max(neg, 1)) * w     # balance classes, weight by frames

    def loss(params):
        logits = z @ params[:-1] + params[-1]
        p = 1 / (1 + np.exp(-np.clip(logits, -30, 30)))
        eps = 1e-9
        return -(cw * (y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))).sum() + l2 * (params[:-1] ** 2).sum() / len(y)

    result = minimize(loss, np.zeros(z.shape[1] + 1), method='L-BFGS-B')
    return {'weights': result.x[:-1].tolist(), 'bias': float(result.x[-1]), 'mean': mean.tolist(),
            'std': std.tolist(), 'features': list(FEATURES)}


def predict(model, rows):
    z = (matrix(rows, model['features']) - model['mean']) / model['std']
    return 1 / (1 + np.exp(-(z @ np.array(model['weights']) + model['bias'])))


def best_threshold(probs, rows):
    y = np.array([r['real'] for r in rows])
    w = np.array([r['weight'] for r in rows], float)
    best = (0.5, -1)
    for t in np.linspace(0.05, 0.95, 91):
        keep = probs >= t
        tp = w[keep & (y == 1)].sum()
        fp = w[keep & (y == 0)].sum()
        fn = w[~keep & (y == 1)].sum()
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0
        if f1 > best[1] + 1e-9:
            best = (float(t), f1)
    return best


def main():
    import argparse
    global FEATURES
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', nargs='+', type=Path, help='Self-correction runs on dev clips (verify off).')
    parser.add_argument('--features', choices=sorted(FEATURE_SETS), default='local')
    parser.add_argument('--dry-run', action='store_true', help='Report held-out results without saving.')
    args = parser.parse_args()
    FEATURES = FEATURE_SETS[args.features]
    print(f'feature set: {args.features}')
    runs = args.runs
    rows = collect(runs)
    extra = collect_track_labels()
    print(f'{len(rows)} tracks from ground-truth clips, {len(extra)} from track-level labels')
    rows += extra
    if len(rows) < 10:
        raise SystemExit(f'Only {len(rows)} labelled tracks - need self-correction runs on dev clips.')
    real = sum(r['real'] for r in rows)
    print(f'{len(rows)} candidate tracks ({real} real, {len(rows) - real} not), clips: {sorted({r["clip"] for r in rows})}')
    # Leave-one-clip-out: how well does a verifier fitted on the other clips decide this clip's tracks?
    held_rows, held_probs = [], []
    for clip in sorted({r['clip'] for r in rows}):
        train = [r for r in rows if r['clip'] != clip]
        test = [r for r in rows if r['clip'] == clip]
        if len({r['real'] for r in train}) < 2:
            continue
        model = fit(train)
        t, _ = best_threshold(predict(model, train), train)
        probs = predict(model, test)
        held_rows += test
        held_probs += list(probs)
        p = probs >= t
        y = np.array([r['real'] for r in test])
        w = np.array([r['weight'] for r in test], float)
        print(f'  held-out {clip:18} frame-weighted accuracy {w[p == y].sum() / w.sum():.3f} '
              f'(real kept {w[p & (y == 1)].sum():.0f}/{w[y == 1].sum():.0f}, '
              f'false kept {w[p & (y == 0)].sum():.0f}/{w[y == 0].sum():.0f})')
    model = fit(rows)
    # Threshold from held-out predictions (each clip scored by a model that never saw it): not optimistic.
    threshold, f1 = best_threshold(np.array(held_probs), held_rows)
    _, train_f1 = best_threshold(predict(model, rows), rows)
    model.update(threshold=threshold, heldout_f1=round(f1, 4), train_f1=round(train_f1, 4),
                 trained_on=sorted({r['clip'] for r in rows}), tracks=len(rows))
    print(f'held-out frame-weighted F1 at the chosen threshold: {f1:.3f}')
    if args.dry_run:
        print('dry run: verifier not saved')
        return
    VERIFIER_PATH.write_text(json.dumps(model, indent=1), encoding='utf-8')
    print(f'threshold {threshold:.2f}, frame-weighted F1 on dev {f1:.3f}')
    for name, weight in sorted(zip(FEATURES, model['weights']), key=lambda kv: -abs(kv[1])):
        print(f'  {name:16} {weight:+.3f}')
    print(f'saved {VERIFIER_PATH}')


if __name__ == '__main__':
    main()
