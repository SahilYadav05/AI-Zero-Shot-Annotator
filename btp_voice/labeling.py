"""Editing operations for ground-truth clips (used by the web app's Ground truth tab; no UI code here).

A ground-truth dict is the format described in evaluation.py. Frame positions (``index``) refer to
``gt['frames'][index]``; objects keep masks as RLE, decoded on demand.
"""
from pathlib import Path

import numpy as np
from PIL import Image

from .exports import draw_instances, rle_decode, rle_encode

COLOR_WORDS = ['red', 'orange', 'yellow', 'green', 'blue', 'purple', 'pink', 'brown', 'black', 'white', 'gray',
               'silver', 'gold', 'dark']


def frame_image(video, source_frame, size):
    """The clip's frame at the ground truth's resolution."""
    import cv2
    capture = cv2.VideoCapture(str(video))
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(source_frame))
    ok, bgr = capture.read()
    capture.release()
    if not ok:
        raise ValueError(f'Cannot read frame {source_frame} of {video}')
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if size and (rgb.shape[1], rgb.shape[0]) != tuple(size):
        rgb = cv2.resize(rgb, tuple(size), interpolation=cv2.INTER_AREA)
    return Image.fromarray(rgb)


def masks(gt, index):
    return {o['track_id']: rle_decode(o['rle']).astype(bool) for o in gt['frames'][index]['objects']}


def _label(gt, tid):
    track = gt['tracks'].get(tid, {})
    text = track.get('species') or track.get('category') or 'object'
    if track.get('colors'):
        text = '/'.join(track['colors']) + ' ' + text
    return text


def render(image, gt, index, selected=None, pending=None, points=()):
    """Overlay of the frame's objects; the selected one drawn last, the mask being drawn shown in white."""
    from .annotation import mask_box
    current = masks(gt, index)
    order = [t for t in sorted(current) if t != selected] + ([selected] if selected in current else [])
    instances = [{'track_id': t, 'label': _label(gt, t) + (' (selected)' if t == selected else ''),
                  'mask': current[t], 'box': mask_box(current[t]), 'score': None} for t in order if current[t].any()]
    result = draw_instances(image, instances, show_ids=True)
    if pending is not None and pending.any() or points:
        from PIL import ImageDraw
        rgb = np.asarray(result).copy()
        if pending is not None and pending.any():
            rgb[pending] = (0.4 * rgb[pending] + 0.6 * 255).astype(np.uint8)
        result = Image.fromarray(rgb)
        draw = ImageDraw.Draw(result)
        radius = max(4, round(max(result.size) / 150))
        for x, y, positive in points:
            draw.ellipse([x - radius, y - radius, x + radius, y + radius],
                         fill=(40, 220, 60) if positive else (230, 40, 40), outline=(255, 255, 255))
    return result


def object_at(gt, index, x, y):
    """Track ID of the smallest object covering pixel (x, y), or None."""
    hits = [(m.sum(), t) for t, m in masks(gt, index).items() if 0 <= y < m.shape[0] and 0 <= x < m.shape[1]
            and m[int(y), int(x)]]
    return min(hits)[1] if hits else None


def set_mask(gt, index, tid, mask, category=None):
    """Add or replace one object's mask in one frame. New track IDs get a track entry."""
    objects = [o for o in gt['frames'][index]['objects'] if o['track_id'] != tid]
    objects.append({'track_id': int(tid), 'rle': rle_encode(mask)})
    gt['frames'][index]['objects'] = sorted(objects, key=lambda o: o['track_id'])
    if tid not in gt['tracks']:
        gt['tracks'][tid] = {'category': category or 'object', 'species': '', 'colors': []}


def delete_object(gt, index, tid):
    gt['frames'][index]['objects'] = [o for o in gt['frames'][index]['objects'] if o['track_id'] != tid]
    _drop_unused(gt)


def delete_track(gt, tid):
    for frame in gt['frames']:
        frame['objects'] = [o for o in frame['objects'] if o['track_id'] != tid]
    gt['tracks'].pop(tid, None)


def relabel(gt, index, old, new, scope='this'):
    """Give object `old` the ID `new` in this frame ('this'), from here on ('forward') or everywhere ('all').
    If `new` is already present in an affected frame, the two IDs are swapped there (fixes ID switches)."""
    if old == new:
        return
    indices = {'this': [index], 'forward': range(index, len(gt['frames'])), 'all': range(len(gt['frames']))}[scope]
    for i in indices:
        for obj in gt['frames'][i]['objects']:
            if obj['track_id'] == old:
                obj['track_id'] = -1
        for obj in gt['frames'][i]['objects']:
            if obj['track_id'] == new:
                obj['track_id'] = old
        for obj in gt['frames'][i]['objects']:
            if obj['track_id'] == -1:
                obj['track_id'] = new
        gt['frames'][i]['objects'].sort(key=lambda o: o['track_id'])
    if new not in gt['tracks']:
        gt['tracks'][new] = dict(gt['tracks'].get(old, {'category': 'object', 'species': '', 'colors': []}))
    _drop_unused(gt)


def _drop_unused(gt):
    used = {o['track_id'] for f in gt['frames'] for o in f['objects']}
    for tid in [t for t in gt['tracks'] if t not in used]:
        del gt['tracks'][tid]


def next_id(gt):
    return max(gt['tracks'], default=0) + 1


def track_rows(gt):
    """Rows for the track table: id, category, species, colours, frames visible."""
    counts = {}
    for frame in gt['frames']:
        for obj in frame['objects']:
            counts[obj['track_id']] = counts.get(obj['track_id'], 0) + 1
    return [[tid, t.get('category', ''), t.get('species', ''), ', '.join(t.get('colors', [])), counts.get(tid, 0)]
            for tid, t in sorted(gt['tracks'].items())]


def apply_track_rows(gt, rows):
    """Write edited table rows back. Unknown colour words are rejected so typos cannot reach the scores."""
    problems = []
    for row in rows:
        if not row or row[0] in ('', None):
            continue
        tid = int(float(row[0]))
        if tid not in gt['tracks']:
            continue
        colors = [c.strip().lower() for c in str(row[3] or '').replace(';', ',').split(',') if c.strip()]
        bad = [c for c in colors if c not in COLOR_WORDS]
        if bad:
            problems.append(f'#{tid}: unknown colour {", ".join(bad)} (use: {", ".join(COLOR_WORDS)})')
            colors = [c for c in colors if c in COLOR_WORDS]
        gt['tracks'][tid].update(category=str(row[1] or '').strip().lower(), species=str(row[2] or '').strip(),
                                 colors=colors)
    return problems


def list_clips(root):
    """Mask-annotated clips under data/eval (box-only benchmarks are not editable here)."""
    import json
    found = []
    for path in sorted(Path(root).glob('*/groundtruth.json')):
        try:
            head = json.loads(path.read_text(encoding='utf-8'))
        except ValueError:
            continue
        if head.get('annotation', 'masks') == 'masks':
            found.append((f"{path.parent.name} [{head.get('status', 'draft')}]", str(path)))
    return found
