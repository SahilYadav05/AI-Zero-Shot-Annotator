"""Self-correcting second pass for video annotation.

Pass 1 (video.annotate_video) tracks every object of the requested kinds ("fish", not "red fish"), so an object
whose colour check fails in early frames is still followed from the start. This module then reads the finished
tracks and corrects them as a whole, logging every change with its reason:

  1. backward    - extend tracks that started late back to the frames before their first detection (SAM 2 run in
                   reverse); a backward extension that lands on an older, ended track merges the two IDs.
  1b. gaps       - frames inside a track's life where tracking lost the object (crossings, hidden duplicates):
                   followed back from the fresh detection after the gap, then forward from before it.
  2. overlaps    - remove "group" masks that swallowed a neighbouring object (mask minus the other object).
  3. merge       - join a track that ends with a track that starts right after it at the same place.
  4. verify      - track-level object check: detector confidence over time, how often the detector confirmed
                   the track, CLIP "requested object vs look-alike" over several frames, own motion relative
                   to the camera and mask stability, combined by a small logistic model fitted on dev clips.
  5. attributes  - colour words decided by a vote over the whole track; quantity / position words applied to
                   whole tracks.

Raw pass-1 outputs are kept as raw_frames.jsonl / raw_video.json / raw_annotated.mp4.
"""
from pathlib import Path
from dataclasses import asdict
import json
import math
import time

import numpy as np
from PIL import Image

from .annotation import (SceneColor, color_decision, mask_box, mask_iou, masked_crop, select)
from .exports import atomic_json, class_list, draw_instances, rle_decode, rle_encode, yolo_polygon
from .prompts import Query

DEFAULT_OPTIONS = {'backward': True, 'gaps': True, 'overlaps': True, 'merge': True, 'verify': True,
                   # Species check: general CLIP, keep if the median rank is in the top 5 (chosen on the dev half
                   # of scripts/eval_species.py; BioCLIP is available as 'bioclip').
                   'attributes': True, 'species': True, 'species_backend': 'clip', 'species_rank': 5,
                   'samples_per_track': 8, 'color_vote': 0.5, 'backward_max_frames': 300,
                   # Category check (experimental, OFF): the requested word must rank in CLIP's top 5 everyday
                   # object names, so cars asked for as "human" are rejected. Not enabled: on the test koi pond it
                   # also rejected real koi (CLIP calls them knives / TVs from above). See annotation.COMMON_OBJECTS.
                   'category': False, 'category_rank': 5}
VERIFIER_PATH = Path(__file__).with_name('verifier.json')
# Generic look-alikes for the object check (scene "stuff" and man-made objects, not tuned to any clip).
DISTRACTORS = ['a rock', 'a stone', 'coral', 'a plant', 'seaweed', 'a statue', 'a toy', 'a pipe', 'a hose',
               'a shadow', 'a reflection', 'water', 'sand', 'the background', 'a wall', 'a piece of furniture']


# ====================================================================== data access
class Run:
    """Pass-1 results: processed source frames in order, RLE masks per frame and track metadata."""

    def __init__(self, run_dir):
        self.dir = Path(run_dir)
        raw = self.dir / 'raw_frames.jsonl'
        path = raw if raw.exists() else self.dir / 'frames.jsonl'
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        self.sources = [r['source_frame'] for r in rows]
        self.timestamps = {r['source_frame']: r.get('timestamp_s') for r in rows}
        self.rles = {r['source_frame']: {o['track_id']: o['rle'] for o in r['objects']} for r in rows}
        report_path = self.dir / ('raw_video.json' if (self.dir / 'raw_video.json').exists() else 'video.json')
        self.report = json.loads(report_path.read_text(encoding='utf-8'))
        self.tracks = {t['track_id']: dict(t) for t in self.report['tracks']}
        self.size = tuple(self.report['working_size'])
        self.log = []
        self._cache = {}

    def ids(self, source):
        return sorted(self.rles[source])

    def mask(self, source, tid):
        key = (source, tid)
        if key not in self._cache:
            if len(self._cache) > 400:
                self._cache.clear()
            self._cache[key] = rle_decode(self.rles[source][tid]).astype(bool)
        return self._cache[key]

    def set(self, source, tid, mask):
        self.rles[source][tid] = rle_encode(mask)
        self._cache[(source, tid)] = mask

    def remove(self, source, tid):
        self.rles[source].pop(tid, None)
        self._cache.pop((source, tid), None)

    def frames_of(self, tid):
        return [s for s in self.sources if tid in self.rles[s]]

    def relabel(self, old, new):
        for s in self.sources:
            if old in self.rles[s]:
                self.rles[s][new] = self.rles[s].pop(old)
                self._cache.pop((s, old), None)
        self.tracks.pop(old, None)

    def note(self, kind, **details):
        self.log.append({'type': kind, **details})


def load_frames(video, sources, size):
    """Frames of the processed source indices, resized exactly like pass 1."""
    import cv2
    wanted = set(sources)
    capture = cv2.VideoCapture(str(video))
    first = min(sources)
    capture.set(cv2.CAP_PROP_POS_FRAMES, first)
    frames, index = {}, first
    while index <= max(sources):
        ok, bgr = capture.read()
        if not ok:
            break
        if index in wanted:
            frames[index] = cv2.cvtColor(cv2.resize(bgr, tuple(size), interpolation=cv2.INTER_AREA),
                                         cv2.COLOR_BGR2RGB)
        index += 1
    capture.release()
    return frames


def _overlap(a, b):
    small = min(a.sum(), b.sum())
    return float(np.logical_and(a, b).sum() / small) if small else 0.0


# ====================================================================== 1. backward pass
def extend_backward(run, frames, tracker, max_frames=300, max_step_ratio=1.8):
    """Track late-starting objects back in time with SAM 2 (frames fed in reverse order)."""
    order = run.sources
    first = {}
    for i, s in enumerate(order):
        for tid in run.ids(s):
            first.setdefault(tid, i)
    late = {tid: i for tid, i in first.items() if i > 0}
    if not late or tracker is None:
        return
    start = max(late.values())
    stop_at = max(0, start - max_frames)
    session = tracker.new_session(run.size[1], run.size[0])
    previous_area, stopped, added, merges = {}, set(), {}, {}
    for k, i in enumerate(range(start, stop_at - 1, -1)):
        source = order[i]
        seeds = [tid for tid, i0 in late.items() if i0 == i]
        masks = [run.mask(source, tid) for tid in seeds]
        for tid, m in zip(seeds, masks):
            previous_area[tid] = m.sum()
        output = tracker.step(session, k, frames[source], seeds, masks)
        for tid, mask in output.items():
            if tid in stopped or i >= late.get(tid, -1):
                continue
            area = mask.sum()
            if not area or not 1 / max_step_ratio <= area / max(previous_area[tid], 1) <= max_step_ratio:
                stopped.add(tid)
                continue
            same = [other for other in run.ids(source) if other != tid
                    and mask_iou(mask, run.mask(source, other)) > 0.5]
            if same:
                stopped.add(tid)
                other = same[0]
                if run.frames_of(other) and order.index(run.frames_of(other)[-1]) < late[tid]:
                    merges[tid] = other      # the older track lost this object; same object -> same ID
                continue
            if any(_drifted(mask, run.mask(source, other)) for other in run.ids(source) if other != tid):
                stopped.add(tid)             # would sit on top of another object
                continue
            run.set(source, tid, mask)
            previous_area[tid] = area
            added[tid] = added.get(tid, 0) + 1
    for tid, count in added.items():
        run.note('backward', track=tid, frames_added=count,
                 reason='object tracked back to frames before its first detection')
    for tid, older in merges.items():
        if tid in run.tracks and older in run.tracks:
            _merge(run, keep=older, drop=tid, reason='backward extension reached the older track of the same object')


def _drifted(mask, other):
    """True when a propagated mask has become another object: nearly the same mask, or inside an object of
    about the same size. Lying inside a much larger mask is allowed - that larger mask is a "group" mask
    around two objects, which the overlap stage trims afterwards."""
    if mask_iou(mask, other) > 0.5:
        return True
    return _overlap(mask, other) > 0.85 and other.sum() < 1.6 * mask.sum()


def _propagate(run, frames, tracker, tid, seed_index, indices, max_step_ratio=1.8):
    """Follow one object from its mask at processed index `seed_index` through `indices` (in that order) with a
    fresh single-object SAM 2 session. Stops when the mask vanishes, changes size abruptly, or lands on another
    object. Returns the indices filled."""
    order = run.sources
    session = tracker.new_session(run.size[1], run.size[0])
    seed = run.mask(order[seed_index], tid)
    tracker.step(session, 0, frames[order[seed_index]], [tid], [seed])
    previous, filled = seed.sum(), []
    for k, i in enumerate(indices, start=1):
        source = order[i]
        mask = tracker.step(session, k, frames[source]).get(tid)
        if mask is None or not mask.any():
            break
        area = mask.sum()
        if not 1 / max_step_ratio <= area / max(previous, 1) <= max_step_ratio:
            break
        if any(_drifted(mask, run.mask(source, o)) for o in run.ids(source) if o != tid):
            break
        run.set(source, tid, mask)
        previous = area
        filled.append(i)
    return filled


def fill_gaps(run, frames, tracker, max_gap=40):
    """Frames inside a track's life where it has no mask (lost during a crossing, hidden as a duplicate):
    track it back from the fresh detection after the gap, then forward from before the gap."""
    order = run.sources
    for tid in sorted(run.tracks):
        present = [order.index(s) for s in run.frames_of(tid)]
        for a, b in zip(present, present[1:]):
            if b - a <= 1 or b - a - 1 > max_gap:
                continue
            gap = list(range(a + 1, b))
            back = _propagate(run, frames, tracker, tid, b, gap[::-1])
            rest = [i for i in gap if i not in back]
            fwd = _propagate(run, frames, tracker, tid, a, rest) if rest else []
            if back or fwd:
                run.note('gap_filled', track=tid, frames_added=len(back) + len(fwd), gap=len(gap),
                         reason='object followed through frames where tracking had lost it')


def _merge(run, keep, drop, reason):
    clash = [s for s in run.sources if keep in run.rles[s] and drop in run.rles[s]]
    for s in clash:                         # both present: keep the earlier track's mask
        run.remove(s, drop)
    for s in run.sources:
        if drop in run.rles[s]:
            run.rles[s][keep] = run.rles[s].pop(drop)
            run._cache.pop((s, drop), None)
    for key in ('detection_scores',):
        run.tracks[keep][key] = run.tracks[keep].get(key, []) + run.tracks.get(drop, {}).get(key, [])
    run.tracks[keep]['detection_misses'] = (run.tracks[keep].get('detection_misses', 0)
                                            + run.tracks.get(drop, {}).get('detection_misses', 0))
    run.tracks.pop(drop, None)
    run.note('merge', kept=keep, merged=drop, reason=reason)


# ====================================================================== 2. overlaps
def resolve_overlaps(run, contain=0.8, ratio=1.6, keep_fraction=0.25):
    """A mask that covers most of a smaller neighbour (one mask around two fish) loses the neighbour's pixels."""
    import cv2
    kernel = np.ones((5, 5), np.uint8)
    for source in run.sources:
        ids = run.ids(source)
        boxes = {t: mask_box(run.mask(source, t)) for t in ids}
        for a in ids:
            for b in ids:
                if a == b or a not in run.rles[source] or b not in run.rles[source]:
                    continue
                ba, bb = boxes[a], boxes[b]
                if ba is None or bb is None or ba[0] > bb[2] or bb[0] > ba[2] or ba[1] > bb[3] or bb[1] > ba[3]:
                    continue
                ma, mb = run.mask(source, a), run.mask(source, b)
                if mb.sum() == 0 or ma.sum() < ratio * mb.sum():
                    continue
                if np.logical_and(ma, mb).sum() / mb.sum() < contain:
                    continue
                trimmed = ma & ~cv2.dilate(mb.astype(np.uint8), kernel).astype(bool)
                if trimmed.sum() < keep_fraction * ma.sum():
                    run.remove(source, a)
                    run.note('overlap_removed', track=a, frame=source, covered=b,
                             reason='mask was almost entirely another object')
                else:
                    run.set(source, a, trimmed)
                    run.note('overlap_trimmed', track=a, frame=source, covered=b,
                             reason='mask also covered a neighbouring object')


# ====================================================================== 3. merge fragments
def merge_fragments(run, max_gap=20, distance=1.0):
    """Track B starts shortly after track A ended, close to where A was: one object, one ID.
    Only unambiguous pairs (one candidate each way) are merged."""
    order = run.sources
    spans = {}
    for tid in list(run.tracks):
        frames = run.frames_of(tid)
        if frames:
            spans[tid] = (order.index(frames[0]), order.index(frames[-1]))
    candidates = []
    for a, (a0, a1) in spans.items():
        box_a = mask_box(run.mask(order[a1], a))
        if box_a is None:
            continue
        size_a = math.hypot(box_a[2] - box_a[0], box_a[3] - box_a[1])
        for b, (b0, b1) in spans.items():
            if a == b or not 0 < b0 - a1 <= max_gap:
                continue
            if run.tracks[a].get('request_index') != run.tracks[b].get('request_index'):
                continue
            box_b = mask_box(run.mask(order[b0], b))
            centre = lambda bx: ((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2)
            gap = math.dist(centre(box_a), centre(box_b))
            size_b = math.hypot(box_b[2] - box_b[0], box_b[3] - box_b[1])
            if gap <= distance * max(size_a, size_b) and 0.4 <= size_b / max(size_a, 1) <= 2.5:
                candidates.append((gap, a, b))
    used_a, used_b = {}, {}
    for _, a, b in candidates:
        used_a[a] = used_a.get(a, 0) + 1
        used_b[b] = used_b.get(b, 0) + 1
    for gap, a, b in sorted(candidates):
        if used_a[a] == 1 and used_b[b] == 1 and a in run.tracks and b in run.tracks:
            _merge(run, keep=a, drop=b, reason=f'track ended and a new one started {round(gap)} px away')


# ====================================================================== 4./5. evidence per track
def _camera_shift(frames, sources):
    """Global translation between consecutive processed frames (phase correlation on small grayscale)."""
    import cv2
    shifts = {}
    previous = None
    for source in sources:
        gray = cv2.cvtColor(frames[source], cv2.COLOR_RGB2GRAY)
        scale = 320 / max(gray.shape)
        small = cv2.resize(gray, None, fx=scale, fy=scale).astype(np.float32)
        if previous is not None and previous.shape == small.shape:
            (dx, dy), _ = cv2.phaseCorrelate(previous, small)
            shifts[source] = (dx / scale, dy / scale)
        else:
            shifts[source] = (0.0, 0.0)
        previous = small
    return shifts


FLOW_SIDE = 320


def _dense_flow(frames, sources):
    """Optical flow (Farneback) between consecutive processed frames on small grayscale images.
    flows[cur] maps a pixel of the previous frame to the current one; stored small, float16."""
    import cv2
    flows, previous = {}, None
    for source in sources:
        gray = cv2.cvtColor(frames[source], cv2.COLOR_RGB2GRAY)
        scale = FLOW_SIDE / max(gray.shape)
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if previous is not None and previous.shape == small.shape:
            flow = cv2.calcOpticalFlowFarneback(previous, small, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            flows[source] = (flow.astype(np.float16), scale)
        previous = small
    return flows


def _inside(box, size, margin=2):
    """The object's box does not touch the frame border (it is fully in view)."""
    return box[0] > margin and box[1] > margin and box[2] < size[0] - margin and box[3] < size[1] - margin


def _local_motion(prev_mask, cur_mask, flow, scale):
    """How differently the object moves from the background right around it, in object sizes per frame: the
    median optical flow inside the object's mask minus the median flow in a ring around it. A can or a pipe
    moves like the water around it (about 0), even when it is half outside the frame; a swimming fish does not.
    Flow-based, so it does not depend on the mask outline (which changes when an object is cut by the frame)."""
    import cv2
    h, w = flow.shape[:2]
    small = cv2.resize(prev_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    if small.sum() < 4:
        return None
    radius = max(3, int(0.5 * math.sqrt(small.sum())))
    ring = cv2.dilate(small.astype(np.uint8), np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)).astype(bool)
    ring &= ~small
    if ring.sum() < 10:
        return None
    inside = np.median(flow[small].astype(np.float32), axis=0)
    around = np.median(flow[ring].astype(np.float32), axis=0)
    size = max(1.0, math.sqrt(cur_mask.sum()))
    return float(np.hypot(*(inside - around)) / scale / size)


def _sample(frames_list, count):
    if len(frames_list) <= count:
        return frames_list
    picks = np.linspace(0, len(frames_list) - 1, count).round().astype(int)
    return [frames_list[i] for i in sorted(set(picks))]


class Evidence:
    """Computes per-track features (and per-frame colour evidence) with the pass-1 models."""

    def __init__(self, engine, run, frames):
        self.engine, self.run, self.frames = engine, run, frames
        self._text = {}
        self._scene = {}
        self.shifts = _camera_shift(frames, run.sources)
        self.flows = _dense_flow(frames, run.sources)

    def scene(self, source):
        if source not in self._scene:
            if len(self._scene) > 12:
                self._scene.clear()
            self._scene[source] = SceneColor(self.frames[source])
        return self._scene[source]

    def _text_features(self, noun):
        import torch
        if noun not in self._text:
            prompts = [f'a photo of a {noun}'] + [f'a photo of {d}' for d in DISTRACTORS]
            tokens = self.engine.clip_processor(text=prompts, return_tensors='pt', padding=True).to(self.engine.device)
            with torch.inference_mode():
                feats = self.engine.clip.get_text_features(**tokens)
            self._text[noun] = feats / feats.norm(dim=-1, keepdim=True)
        return self._text[noun]

    def object_probability(self, crops, noun):
        """CLIP probability of the requested object against generic look-alikes, per crop."""
        import torch
        if not getattr(self.engine, 'clip_name', None) or not crops:
            return []
        text = self._text_features(noun)
        pixels = self.engine.clip_processor(images=crops, return_tensors='pt').to(self.engine.device)
        with torch.inference_mode():
            feats = self.engine.clip.get_image_features(**pixels)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            probs = (self.engine.clip.logit_scale.exp() * feats @ text.T).softmax(-1)[:, 0]
        return [float(p) for p in probs.cpu().numpy()]

    def category_rank(self, tid, noun, samples=8):
        """Median rank of the requested word among everyday object names over masked crops, and CLIP's most
        frequent top name."""
        from .annotation import category_ranks
        crops = []
        for s in _sample(self.run.frames_of(tid), samples):
            x1, y1, x2, y2 = mask_box(self.run.mask(s, tid))
            pad = 0.15 * max(x2 - x1, y2 - y1)   # some surroundings: a masked koi seen from above looks like a knife
            crops.append(Image.fromarray(self.frames[s]).crop((max(0, x1 - pad), max(0, y1 - pad), x2 + pad, y2 + pad)))
        ranks = category_ranks(self.engine, crops, noun)
        if not ranks:
            return 1.0, noun
        tops = [top for _, top in ranks]
        return float(np.median([r for r, _ in ranks])), max(set(tops), key=tops.count)

    def features(self, tid, noun, samples=8):
        run = self.run
        frames = run.frames_of(tid)
        track = run.tracks.get(tid, {})
        areas = np.array([run.mask(s, tid).sum() for s in frames], float)
        picked = _sample(frames, samples)
        masked, boxed = [], []
        for s in picked:
            mask = run.mask(s, tid)
            box = mask_box(mask)
            masked.append(masked_crop(self.frames[s], mask, box))
            x1, y1, x2, y2 = box
            pad = 0.15 * max(x2 - x1, y2 - y1)
            boxed.append(Image.fromarray(self.frames[s]).crop((max(0, x1 - pad), max(0, y1 - pad),
                                                              x2 + pad, y2 + pad)))
        clip_masked = self.object_probability(masked, noun)
        clip_boxed = self.object_probability(boxed, noun)
        # Motion of the object relative to the camera, in object sizes per processed frame.
        motion = []
        for prev, cur in zip(frames, frames[1:]):
            if run.sources.index(cur) - run.sources.index(prev) != 1:
                continue
            b0, b1 = mask_box(run.mask(prev, tid)), mask_box(run.mask(cur, tid))
            c0 = ((b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2)
            c1 = ((b1[0] + b1[2]) / 2, (b1[1] + b1[3]) / 2)
            dx, dy = self.shifts.get(cur, (0, 0))
            size = max(1.0, math.sqrt(run.mask(cur, tid).sum()))
            motion.append(math.hypot(c1[0] - c0[0] - dx, c1[1] - c0[1] - dy) / size)
        # Edge-aware, local versions: only while the object is fully in view (an object drifting in and out of
        # the frame edge seems to move and change size), and relative to the background around it.
        local, inside_areas = [], []
        for s, area in zip(frames, areas):
            if _inside(mask_box(run.mask(s, tid)), run.size):
                inside_areas.append(area)
        for prev, cur in zip(frames, frames[1:]):
            if run.sources.index(cur) - run.sources.index(prev) != 1 or cur not in self.flows:
                continue
            value = _local_motion(run.mask(prev, tid), run.mask(cur, tid), *self.flows[cur])
            if value is not None:
                local.append(value)
        inside_areas = np.array(inside_areas, float)
        area_cv = float(areas.std() / areas.mean()) if len(areas) > 1 and areas.mean() else 0.0
        scores = track.get('detection_scores', [])
        misses = track.get('detection_misses', 0)
        return {
            'frames': len(frames), 'length_fraction': len(frames) / max(1, len(run.sources)),
            'det_mean': float(np.mean(scores)) if scores else 0.0,
            'det_max': float(np.max(scores)) if scores else 0.0,
            'det_hit_rate': len(scores) / max(1, len(scores) + misses),
            'clip_masked': float(np.mean(clip_masked)) if clip_masked else 0.5,
            'clip_boxed': float(np.mean(clip_boxed)) if clip_boxed else 0.5,
            'clip_min': float(np.min(clip_masked + clip_boxed)) if clip_masked else 0.5,
            'motion': float(np.median(motion)) if motion else 0.0,
            'motion_p90': float(np.percentile(motion, 90)) if motion else 0.0,
            'area_cv': area_cv,
            # No fully-in-view frame pairs: fall back to the global values (no better evidence available).
            'local_motion': float(np.median(local)) if len(local) >= 2 else (float(np.median(motion)) if motion else 0.0),
            'local_motion_p90': float(np.percentile(local, 90)) if len(local) >= 2 else (
                float(np.percentile(motion, 90)) if motion else 0.0),
            'area_cv_inside': float(inside_areas.std() / inside_areas.mean()) if len(inside_areas) >= 3
            and inside_areas.mean() else area_cv,
            'inside_fraction': len(inside_areas) / max(1, len(frames)),
            'log_area': float(np.log(max(1.0, np.median(areas)) / (run.size[0] * run.size[1]))),
        }

    backend = 'clip'

    def species_votes(self, tid, name, kind, samples=8):
        """Species scores over boxed crops (with context) from up to `samples` frames: median rank of the
        requested species among the other species of its kind, and its mean probability."""
        from .species import scorer, track_species_score
        crops = []
        for s in _sample(self.run.frames_of(tid), samples):
            x1, y1, x2, y2 = mask_box(self.run.mask(s, tid))
            pad = 0.2 * max(x2 - x1, y2 - y1)
            crops.append(Image.fromarray(self.frames[s]).crop((max(0, x1 - pad), max(0, y1 - pad), x2 + pad, y2 + pad)))
        return track_species_score(scorer(self.engine, self.backend), crops, name, kind)

    def color_votes(self, tid, query, samples=8, ratio=0.25):
        """Share of sampled frames whose per-frame colour decision accepts the query's colours. Each frame
        counts by the square root of the object's area: colour is judged far more reliably on a clear view
        than on a few-pixel speck (a red car near the horizon looks gray)."""
        frames = _sample(self.run.frames_of(tid), samples)
        votes, weights = [], []
        for s in frames:
            mask = self.run.mask(s, tid)
            scene = self.scene(s)
            evidence = scene.describe(mask)
            probs = self.engine.clip_color_probs(scene, mask, mask_box(mask), query.object_name)
            votes.append(color_decision(query, evidence, probs, ratio)[0])
            weights.append(math.sqrt(mask.sum()))
        return float(np.average(votes, weights=weights)) if votes and sum(weights) else 0.0


# ====================================================================== verifier model
_BASE = ['det_mean', 'det_max', 'det_hit_rate', 'clip_masked', 'clip_boxed', 'clip_min', 'length_fraction',
         'log_area']
FEATURE_SETS = {
    # v2: motion relative to one global camera shift, size change over all frames
    'global': _BASE + ['log_motion', 'log_motion_p90', 'log_area_cv'],
    # v3: motion relative to the surrounding background, size change only while fully in view
    'local': _BASE + ['log_local_motion', 'log_local_motion_p90', 'log_area_cv_inside', 'inside_fraction'],
}
# Both views: global motion separates still decorations from fish under a steady camera; local motion copes
# with a moving camera but sees swaying plants as moving. The model learns how to combine them.
FEATURE_SETS['both'] = _BASE + [f for f in FEATURE_SETS['global'] + FEATURE_SETS['local'] if f not in _BASE]
FEATURES = FEATURE_SETS['local']


def derived(features):
    """Log-scaled motion and shape change: an ornament (0.00-0.02) and a fish (0.05+) differ near zero, where a
    linear model on raw values cannot separate them."""
    f = dict(features)
    f.setdefault('motion_p90', f.get('motion', 0.0))
    f.setdefault('local_motion', f.get('motion', 0.0))
    f.setdefault('local_motion_p90', f['motion_p90'])
    f.setdefault('area_cv_inside', f.get('area_cv', 0.0))
    f.setdefault('inside_fraction', 1.0)
    f['log_motion'] = math.log(f.get('motion', 0.0) + 0.005)
    f['log_motion_p90'] = math.log(f['motion_p90'] + 0.005)
    f['log_area_cv'] = math.log(f.get('area_cv', 0.0) + 0.01)
    f['log_local_motion'] = math.log(f['local_motion'] + 0.005)
    f['log_local_motion_p90'] = math.log(f['local_motion_p90'] + 0.005)
    f['log_area_cv_inside'] = math.log(f['area_cv_inside'] + 0.01)
    return f


def load_verifier():
    if VERIFIER_PATH.exists():
        return json.loads(VERIFIER_PATH.read_text(encoding='utf-8'))
    return None


def object_score(features, verifier):
    """Probability that a track is a real object of the requested kind."""
    if verifier is None:
        # Untrained fallback: confident detections or clear CLIP agreement.
        return float(0.5 * min(1.0, features['det_mean'] / 0.4) + 0.5 * features['clip_masked'])
    features = derived(features)
    names = verifier.get('features', FEATURES)
    x = np.array([(features[f] - verifier['mean'][i]) / verifier['std'][i] for i, f in enumerate(names)])
    z = float(np.dot(verifier['weights'], x) + verifier['bias'])
    return 1 / (1 + math.exp(-z))


# ====================================================================== main entry
def self_correct(run_dir, video, queries, engine, tracker=None, options=None, progress=None):
    """Correct a pass-1 run folder in place (raw outputs kept) for the user's original queries."""
    options = {**DEFAULT_OPTIONS, **(options or {})}
    started = time.perf_counter()
    run_dir = Path(run_dir)
    run = Run(run_dir)
    for name in ('frames.jsonl', 'video.json', 'annotated.mp4'):
        src, dst = run_dir / name, run_dir / f'raw_{name}'
        if src.exists() and not dst.exists():
            src.replace(dst)
    frames = load_frames(video, run.sources, run.size)
    run.sources = [s for s in run.sources if s in frames]
    if options['backward'] and tracker is not None:
        extend_backward(run, frames, tracker, options['backward_max_frames'])
    if options['gaps'] and tracker is not None:
        fill_gaps(run, frames, tracker)
    if options['overlaps']:
        resolve_overlaps(run)
    if options['merge']:
        merge_fragments(run)
    # Tracks after the geometric repairs, before any are rejected: training data for the verifier.
    with open(run_dir / 'candidates.jsonl', 'w', encoding='utf-8') as handle:
        for source in run.sources:
            handle.write(json.dumps({'source_frame': source, 'objects': [
                {'track_id': t, 'rle': run.rles[source][t]} for t in run.ids(source)]}) + '\n')
    evidence = Evidence(engine, run, frames)
    verifier = load_verifier()
    threshold = (verifier or {}).get('threshold', 0.5)
    features, kept = {}, []
    for tid in sorted(run.tracks):
        if not run.frames_of(tid):
            run.tracks.pop(tid)
            continue
        noun = run.tracks[tid].get('noun') or run.tracks[tid]['label']
        features[tid] = evidence.features(tid, noun, options['samples_per_track'])
        features[tid]['object_score'] = round(object_score(features[tid], verifier), 4)
        if options['verify'] and features[tid]['object_score'] < threshold:
            run.note('rejected', track=tid, reason='track-level check: not a real ' + noun,
                     object_score=features[tid]['object_score'])
            continue
        if options['category']:
            rank, top = evidence.category_rank(tid, noun, options['samples_per_track'])
            features[tid]['category_rank'] = rank
            if rank > options['category_rank']:
                run.note('rejected', track=tid, reason=f'looks like a {top}, not a {noun} '
                                                       f'("{noun}" ranked {rank:g} among everyday objects)')
                continue
        kept.append(tid)
    # Attributes: assign tracks to the user's requests (colour vote, then quantity / position on whole tracks).
    final = {}
    from .species import species_of
    for index, query in enumerate(queries):
        noun = detect_noun(query)
        species = species_of(query)
        candidates = [t for t in kept if (run.tracks[t].get('noun') or run.tracks[t]['label']) == noun]
        matching = []
        for tid in candidates:
            if species and options['species']:
                # Species check on the whole track (colour words are part of the species name here).
                evidence.backend = options['species_backend']
                rank, prob = evidence.species_votes(tid, *species, options['samples_per_track'])
                features[tid].setdefault('species', {})[query.label] = {'median_rank': rank,
                                                                        'probability': round(prob, 4)}
                if rank <= options['species_rank']:
                    matching.append(tid)
                else:
                    run.note('species_rejected', track=tid, request=query.label, median_rank=rank,
                             reason=f'"{species[0]}" ranked {rank:g} among {species[1]} species (needs top '
                                    f'{options["species_rank"]})')
                continue
            vote = evidence.color_votes(tid, query, options['samples_per_track']) if (
                query.colors and options['attributes']) else 1.0
            features[tid].setdefault('color_votes', {})[query.label] = round(vote, 3)
            if vote >= options['color_vote'] or not query.colors:
                matching.append(tid)
            elif query.colors:
                run.note('color_rejected', track=tid, request=query.label, vote=round(vote, 3),
                         reason=f'colour "{" ".join(query.colors)}" not seen in most frames')
        chosen = _select_tracks(run, matching, query, features)
        for tid in chosen:
            better = final.get(tid)
            vote = features[tid].get('color_votes', {}).get(query.label, 1.0)
            if better is None or vote > better[1]:
                final[tid] = (index, vote)
        for tid in set(matching) - set(chosen):
            run.note('not_selected', track=tid, request=query.label,
                     reason=f'"{query.label}": quantity / position rule kept other objects')
    _write(run, run_dir, frames, queries, final, features, options, time.perf_counter() - started)
    return run


def _select_tracks(run, tids, query, features):
    """Quantity / position words on whole tracks: position at first appearance, size = median area."""
    if query.quantity is None and query.selection == 'confidence':
        return tids
    items = []
    for tid in tids:
        frames = run.frames_of(tid)
        first = run.mask(frames[0], tid)
        items.append({'tid': tid, 'box': mask_box(first), 'area': float(np.median([run.mask(s, tid).sum()
                                                                                     for s in _sample(frames, 8)])),
                      # Whole-track confidence: a real object, detected confidently, visible for long.
                      'score': features[tid]['object_score'] * (0.5 + features[tid]['det_mean'])
                      * math.sqrt(features[tid].get('length_fraction', 1.0))})
    picked = select(items, query, run.size[0], run.size[1])
    return [item['tid'] for item in picked]


def _write(run, run_dir, frames, queries, final, features, options, seconds):
    """Rewrite frames.jsonl, coco.json, labels/, annotated.mp4 and video.json with the corrected tracks."""
    import cv2
    from .video import _encode_h264
    classes = class_list(queries)
    report = dict(run.report)
    fps = report.get('output_fps') or 10
    raw_video = run_dir / 'annotated_raw.mp4'
    writer = cv2.VideoWriter(str(raw_video), cv2.VideoWriter_fourcc(*'mp4v'), fps, tuple(run.size))
    labels_dir = run_dir / 'labels'
    labels_dir.mkdir(exist_ok=True)
    coco = {'info': {'description': 'Self-corrected video annotation', 'prompt': queries[0].raw},
            'images': [], 'categories': [{'id': i + 1, 'name': n} for i, n in enumerate(classes)], 'annotations': []}
    visible = {tid: 0 for tid in final}
    with open(run_dir / 'frames.jsonl', 'w', encoding='utf-8') as jsonl:
        for k, source in enumerate(run.sources):
            instances, records, lines = [], [], []
            stem = f'frame_{source:06d}'
            coco['images'].append({'id': k + 1, 'file_name': f'frames/{stem}.jpg', 'width': run.size[0],
                                   'height': run.size[1], 'source_frame': source,
                                   'timestamp_s': run.timestamps.get(source)})
            for tid in sorted(final):
                if tid not in run.rles[source]:
                    continue
                mask = run.mask(source, tid)
                if not mask.any():
                    continue
                label = queries[final[tid][0]].label
                class_id = classes.index(label)
                box = mask_box(mask)
                rle = run.rles[source][tid]
                visible[tid] += 1
                instances.append({'track_id': tid, 'label': label, 'mask': mask, 'box': box, 'score': None})
                records.append({'track_id': tid, 'label': label, 'class_id': class_id, 'box': box,
                                'area': int(mask.sum()), 'rle': rle})
                x1, y1, x2, y2 = box
                coco['annotations'].append({'id': len(coco['annotations']) + 1, 'image_id': k + 1,
                                            'category_id': class_id + 1, 'track_id': tid, 'iscrowd': 0,
                                            'area': int(mask.sum()), 'segmentation': rle,
                                            'bbox': [round(x1, 2), round(y1, 2), round(x2 - x1, 2),
                                                     round(y2 - y1, 2)]})
                polygon = yolo_polygon(mask)
                if polygon:
                    lines.append(' '.join([str(class_id)] + [f'{v:.6f}' for v in polygon]))
            jsonl.write(json.dumps({'frame': k, 'source_frame': source, 'timestamp_s': run.timestamps.get(source),
                                    'objects': records}) + '\n')
            (labels_dir / f'{stem}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
            annotated = np.asarray(draw_instances(Image.fromarray(frames[source]), instances, show_ids=True))
            writer.write(cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
    writer.release()
    final_path, encoder = _encode_h264(raw_video, run_dir / 'annotated.mp4', fps)
    atomic_json(run_dir / 'coco.json', coco)
    (run_dir / 'classes.txt').write_text('\n'.join(classes) + '\n', encoding='utf-8')
    tracks = []
    for tid in sorted(final):
        track = dict(run.tracks[tid])
        track.update(label=queries[final[tid][0]].label, request_index=final[tid][0], visible_frames=visible[tid])
        tracks.append(track)
    counts = [sum(1 for t in final.values() if t[0] == i) for i in range(len(queries))]
    report['quantity_shortfalls'] = {q.label: q.quantity - counts[i] for i, q in enumerate(queries)
                                     if q.quantity and counts[i] < q.quantity}
    report.update(prompt=queries[0].raw, requests=[asdict(q) for q in queries], classes=classes, tracks=tracks,
                  self_correction={'options': options, 'seconds': round(seconds, 2), 'log': run.log,
                                   'features': {str(k): v for k, v in features.items()},
                                   'summary': _summary(run.log)},
                  elapsed_seconds=round(report.get('elapsed_seconds', 0) + seconds, 2), output_video=str(final_path),
                  encoder=encoder)
    atomic_json(run_dir / 'video.json', report)


def _summary(log):
    counts = {}
    for entry in log:
        counts[entry['type']] = counts.get(entry['type'], 0) + 1
    return counts


def detect_noun(query):
    """What pass 1 tracks for a request: the object name, or the broad kind of a species ("clownfish" -> fish)."""
    from .species import species_of
    info = species_of(query)
    return info[1] if info else query.object_name


def tracking_queries(queries):
    """Pass-1 queries: one per object kind, without colour / quantity / position / species words."""
    seen, result = set(), []
    for q in queries:
        noun = detect_noun(q)
        if noun in seen:
            continue
        seen.add(noun)
        result.append(Query(q.raw, noun, noun, None, [], 'any', 'confidence'))
    return result


def annotate_video_corrected(video, out_dir, queries, engine, tracker=None, correction_options=None,
                             reuse_pass1=None, **kwargs):
    """Two-pass annotation: track every object of the requested kinds, then self-correct for the real prompt.

    reuse_pass1: a run folder made by this function for the same video, object kinds and settings; its pass-1
    tracking is copied instead of recomputed ("red fish" and "white fish" share the tracking of "fish")."""
    import shutil
    from .video import annotate_video
    out_dir = Path(out_dir)
    plain = tracking_queries(queries)
    if reuse_pass1 is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in ('frames.jsonl', 'video.json', 'annotated.mp4'):
            source = Path(reuse_pass1) / f'raw_{name}'
            if source.exists():
                shutil.copyfile(source, out_dir / name)
    else:
        annotate_video(video, out_dir, plain, engine, tracker, **kwargs)
        # Remember each track's object kind for the second pass.
        data = json.loads((out_dir / 'video.json').read_text(encoding='utf-8'))
        for track in data['tracks']:
            track['noun'] = plain[track['request_index']].object_name
        atomic_json(out_dir / 'video.json', data)
    self_correct(out_dir, video, queries, engine, tracker, correction_options)
    return out_dir / 'annotated.mp4', json.loads((out_dir / 'video.json').read_text(encoding='utf-8'))
