"""Ground truth and scoring for the annotator (no models needed).

Ground truth: one ``groundtruth.json`` per clip::

    {"name": "koi_red_white", "video": "demo_videos/koi_red_white_aquarium.mp4", "size": [W, H],
     "tracks": {"1": {"category": "fish", "species": "koi", "colors": ["red", "white"]}, ...},
     "frames": [{"source_frame": 0, "objects": [{"track_id": 1, "rle": {...}}, ...]}, ...],
     "prompts": ["fish", "red fish", "white fish"]}

Only the listed frames are scored; every visible object of the clip's kind must be labelled in them. Masks
use the uncompressed COCO RLE of ``exports.rle_encode``. ``size`` is the mask size; predictions made at
another working resolution are resized before matching.

Prompt-based scoring: for "red fish" the expected objects are the tracks whose category or species is
"fish" and whose colours include red (``color_mode`` "all" needs every listed colour). Quantity and
position words are not used to pick the expected set; for those prompts read precision, not recall.

Metrics per (clip, prompt), objects matched by mask IoU >= 0.5:
  precision / recall / F1   detections that hit an expected object / expected objects found
  mean_iou                  mask quality of the matched objects
  MOTA                      1 - (misses + false positives + ID switches) / expected objects
  IDF1, id_switches         identity consistency over time (IDF1: best one-to-one ID mapping)
"""
from pathlib import Path
import json

import numpy as np

from .exports import rle_decode, rle_encode
from .prompts import parse_commands, singular_phrase

MATCH_IOU = 0.5


# ---------------------------------------------------------------------------------------------- I/O
def load_groundtruth(path):
    path = Path(path)
    data = json.loads(path.read_text(encoding='utf-8'))
    data['tracks'] = {int(k): v for k, v in data.get('tracks', {}).items()}
    data['_path'] = str(path)
    return data


def save_groundtruth(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in data.items() if not k.startswith('_')}
    clean['tracks'] = {str(k): v for k, v in sorted(data.get('tracks', {}).items())}
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(clean, indent=1), encoding='utf-8')
    tmp.replace(path)
    return path


def load_prediction(run_dir):
    """A video run folder from video.py: frames.jsonl + video.json. Returns {source_frame: {pred_id: rle}}."""
    run_dir = Path(run_dir)
    frames = {}
    with open(run_dir / 'frames.jsonl', encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            frames[row['source_frame']] = {o['track_id']: o['rle'] for o in row['objects']}
    report = json.loads((run_dir / 'video.json').read_text(encoding='utf-8'))
    return {'frames': frames, 'size': report.get('working_size'), 'prompt': report.get('prompt'),
            'elapsed_seconds': report.get('elapsed_seconds'), 'processed_frames': report.get('processed_frames')}


# ---------------------------------------------------------------------------------------------- expected set
def _matches_name(track, name):
    name = singular_phrase(name.lower())
    names = {singular_phrase(str(track.get(key, '')).lower()) for key in ('category', 'species', 'common_name')}
    names |= {singular_phrase(str(a).lower()) for a in track.get('aliases', [])}
    return name in names


def expected_tracks(groundtruth, prompt):
    """Track IDs a correct annotator returns for this prompt (union over the prompt's requests)."""
    expected = set()
    for query in parse_commands(prompt):
        for tid, track in groundtruth['tracks'].items():
            if not _matches_name(track, query.object_name):
                continue
            colors = set(track.get('colors', []))
            if query.colors:
                wanted = set(query.colors)
                if query.color_mode == 'all' and not wanted <= colors:
                    continue
                if query.color_mode != 'all' and not wanted & colors:
                    continue
            expected.add(tid)
    return expected


# ---------------------------------------------------------------------------------------------- matching
def _resize(mask, size):
    if size is None or (mask.shape[1], mask.shape[0]) == tuple(size):
        return mask
    import cv2
    return cv2.resize(mask.astype(np.uint8), tuple(size), interpolation=cv2.INTER_NEAREST).astype(bool)


def _iou_matrix(gt_masks, pred_masks):
    if not gt_masks or not pred_masks:
        return np.zeros((len(gt_masks), len(pred_masks)))
    g = np.stack([m.ravel() for m in gt_masks]).astype(np.float32)
    p = np.stack([m.ravel() for m in pred_masks]).astype(np.float32)
    inter = g @ p.T
    union = g.sum(1)[:, None] + p.sum(1)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


def _scaled_box(mask, from_size, to_size):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    sx = sy = 1.0
    if from_size and to_size:
        sx, sy = to_size[0] / from_size[0], to_size[1] / from_size[1]
    return [xs.min() * sx, ys.min() * sy, (xs.max() + 1) * sx, (ys.max() + 1) * sy]


def _box_iou_matrix(gt_boxes, pred_boxes):
    if not gt_boxes or not pred_boxes:
        return np.zeros((len(gt_boxes), len(pred_boxes)))
    g = np.asarray(gt_boxes, float)[:, None, :]
    p = np.asarray(pred_boxes, float)[None, :, :]
    w = np.clip(np.minimum(g[..., 2], p[..., 2]) - np.maximum(g[..., 0], p[..., 0]), 0, None)
    h = np.clip(np.minimum(g[..., 3], p[..., 3]) - np.maximum(g[..., 1], p[..., 1]), 0, None)
    inter = w * h
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    union = area(g) + area(p) - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def _match(iou):
    """One-to-one matching maximising IoU, keeping pairs with IoU >= MATCH_IOU."""
    if iou.size == 0:
        return []
    from scipy.optimize import linear_sum_assignment
    rows, cols = linear_sum_assignment(-iou)
    return [(r, c, float(iou[r, c])) for r, c in zip(rows, cols) if iou[r, c] >= MATCH_IOU]


# ---------------------------------------------------------------------------------------------- scoring
def score(groundtruth, prediction, prompt=None, ignore_unexpected=True):
    """Score one prediction run against one ground-truth clip for one prompt.

    Detections that overlap a labelled object which is *not* expected (a white fish returned for "red fish")
    are false positives. Detections that overlap no labelled object at all are false positives too.
    """
    prompt = prompt or prediction.get('prompt')
    expected = expected_tracks(groundtruth, prompt)
    size = groundtruth.get('size')
    tp = fp = fn = switches = 0
    ious = []
    pair_counts = {}                    # (gt_id, pred_id) -> frames matched
    gt_counts, pred_counts = {}, {}
    last_match = {}                     # gt_id -> pred_id it was last matched to
    scored_frames = 0
    for frame in groundtruth['frames']:
        source = frame['source_frame']
        if source not in prediction['frames']:
            continue                     # run did not process this frame (stride / duration)
        scored_frames += 1
        boxes_only = any('rle' not in o for o in frame['objects'])
        if boxes_only:      # box ground truth (public tracking benchmarks): compare bounding boxes
            gt_items = [(o['track_id'], o['box']) for o in frame['objects']]
            pred_items = [(pid, _scaled_box(rle_decode(r), prediction.get('size'), size))
                          for pid, r in prediction['frames'][source].items()]
            pred_items = [(pid, b) for pid, b in pred_items if b is not None]
            iou = _box_iou_matrix([b for _, b in gt_items], [b for _, b in pred_items])
        else:
            gt_items = [(o['track_id'], rle_decode(o['rle']).astype(bool)) for o in frame['objects']]
            pred_items = [(pid, _resize(rle_decode(r).astype(bool), size))
                          for pid, r in prediction['frames'][source].items()]
            iou = _iou_matrix([m for _, m in gt_items], [m for _, m in pred_items])
        # "Don't care" regions (e.g. a horizon where tiny objects are only partly labelled): objects whose box
        # bottom-centre lies inside are ignored for every method - neither hits, misses nor false positives.
        regions = groundtruth.get('ignore_regions', [])
        if regions:
            def ignored(item):
                b = item if isinstance(item, list) else _scaled_box(item, size, size)
                if b is None:
                    return True
                cx, bottom = (b[0] + b[2]) / 2, b[3]
                return any(r[0] <= cx <= r[2] and r[1] <= bottom <= r[3] for r in regions)
            gt_ignored = {g for g, (_, item) in enumerate(gt_items) if ignored(item)}
            pred_ignored = {p for p, (_, item) in enumerate(pred_items) if ignored(item)}
        else:
            gt_ignored, pred_ignored = set(), set()
        # Match predictions against *all* labelled objects first, so a hit on a non-expected object is a FP.
        matches = _match(iou)
        matched_pred = set()
        for g, p, iou in matches:
            gid, pid = gt_items[g][0], pred_items[p][0]
            matched_pred.add(p)
            if g in gt_ignored:
                continue
            if gid not in expected:
                fp += 1
                pred_counts[pid] = pred_counts.get(pid, 0) + 1
                continue
            tp += 1
            ious.append(iou)
            pair_counts[(gid, pid)] = pair_counts.get((gid, pid), 0) + 1
            pred_counts[pid] = pred_counts.get(pid, 0) + 1
            if gid in last_match and last_match[gid] != pid:
                switches += 1
            last_match[gid] = pid
        hit_gt = {gt_items[g][0] for g, _, _ in matches}
        for g, (gid, _) in enumerate(gt_items):
            if gid in expected and g not in gt_ignored:
                gt_counts[gid] = gt_counts.get(gid, 0) + 1
                if gid not in hit_gt:
                    fn += 1
        for p, (pid, _) in enumerate(pred_items):
            if p not in matched_pred and p not in pred_ignored:
                fp += 1
                pred_counts[pid] = pred_counts.get(pid, 0) + 1
    gt_total = sum(gt_counts.values())
    pred_total = sum(pred_counts.values())
    idtp = _best_identity_overlap(pair_counts)
    precision = tp / (tp + fp) if tp + fp else (1.0 if not gt_total else 0.0)
    recall = tp / gt_total if gt_total else 1.0
    return {
        'prompt': prompt, 'expected_tracks': sorted(expected), 'scored_frames': scored_frames,
        'gt_objects': gt_total, 'pred_objects': pred_total, 'tp': tp, 'fp': fp, 'fn': fn, 'id_switches': switches,
        'precision': round(precision, 4), 'recall': round(recall, 4),
        'f1': round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0,
        'mean_iou': round(float(np.mean(ious)), 4) if ious else 0.0,
        'mota': round(1 - (fn + fp + switches) / gt_total, 4) if gt_total else (1.0 if not fp else 0.0),
        'idf1': round(2 * idtp / (gt_total + pred_total), 4) if gt_total + pred_total else 1.0,
    }


def _best_identity_overlap(pair_counts):
    """IDF1 numerator: frames matched under the best one-to-one mapping of GT IDs to predicted IDs."""
    if not pair_counts:
        return 0
    from scipy.optimize import linear_sum_assignment
    gids = sorted({g for g, _ in pair_counts})
    pids = sorted({p for _, p in pair_counts})
    weight = np.zeros((len(gids), len(pids)))
    for (g, p), count in pair_counts.items():
        weight[gids.index(g), pids.index(p)] = count
    rows, cols = linear_sum_assignment(-weight)
    return int(weight[rows, cols].sum())


def summarize(rows):
    """Micro-average a list of score() results (sums counts, then recomputes the ratios)."""
    tp = sum(r['tp'] for r in rows)
    fp = sum(r['fp'] for r in rows)
    fn = sum(r['fn'] for r in rows)
    sw = sum(r['id_switches'] for r in rows)
    gt = sum(r['gt_objects'] for r in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / gt if gt else 0.0
    weighted_iou = sum(r['mean_iou'] * r['tp'] for r in rows) / tp if tp else 0.0
    return {'runs': len(rows), 'gt_objects': gt, 'tp': tp, 'fp': fp, 'fn': fn, 'id_switches': sw,
            'precision': round(precision, 4), 'recall': round(recall, 4),
            'f1': round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0,
            'mean_iou': round(weighted_iou, 4), 'mota': round(1 - (fn + fp + sw) / gt, 4) if gt else 0.0,
            'idf1_mean': round(float(np.mean([r['idf1'] for r in rows])), 4) if rows else 0.0}


def markdown_table(rows, columns=('clip', 'prompt', 'precision', 'recall', 'f1', 'mean_iou', 'mota', 'idf1',
                                  'id_switches', 'seconds_per_frame')):
    lines = ['| ' + ' | '.join(columns) + ' |', '|' + '---|' * len(columns)]
    for row in rows:
        lines.append('| ' + ' | '.join(str(row.get(c, '')) for c in columns) + ' |')
    return '\n'.join(lines)


# ---------------------------------------------------------------------------------------------- drafts
def draft_from_run(run_dir, name, video, category, every=5, colors_by_track=None):
    """Start a ground-truth file from an annotator run: every Nth processed frame, tracks labelled with the
    prompt's category. A person then corrects it in the web app's Ground truth tab."""
    run_dir = Path(run_dir)
    prediction = load_prediction(run_dir)
    sources = sorted(prediction['frames'])[::every]
    track_ids = sorted({pid for s in sources for pid in prediction['frames'][s]})
    return {
        'name': name, 'video': str(video), 'size': prediction['size'], 'labelled_every': every,
        'status': 'draft', 'source_run': run_dir.name,
        'tracks': {tid: {'category': category, 'species': '', 'colors': list((colors_by_track or {}).get(tid, []))}
                   for tid in track_ids},
        'frames': [{'source_frame': s, 'objects': [{'track_id': pid, 'rle': rle}
                                                    for pid, rle in sorted(prediction['frames'][s].items())]}
                   for s in sources],
        'prompts': [category],
    }


def mask_objects(frame_masks):
    """{track_id: bool mask} -> ground-truth frame objects."""
    return [{'track_id': int(tid), 'rle': rle_encode(mask)} for tid, mask in sorted(frame_masks.items())]
