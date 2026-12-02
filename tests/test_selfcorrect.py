"""Self-correction stages that need no models (synthetic tracks)."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from btp_voice import selfcorrect as S           # noqa: E402
from btp_voice.exports import rle_encode         # noqa: E402
from btp_voice.prompts import parse_commands     # noqa: E402

W, H = 80, 40


def box(x, y=10, w=10, h=10):
    mask = np.zeros((H, W), bool)
    mask[y:y + h, x:x + w] = True
    return mask


def make_run(folder, frames, tracks):
    """frames: [{tid: mask}] per processed frame (source = index * 2)."""
    with open(Path(folder) / 'frames.jsonl', 'w') as handle:
        for k, objs in enumerate(frames):
            handle.write(json.dumps({'frame': k, 'source_frame': 2 * k, 'timestamp_s': k / 10, 'objects': [
                {'track_id': t, 'rle': rle_encode(m)} for t, m in objs.items()]}) + '\n')
    report = {'working_size': [W, H], 'output_fps': 10, 'tracks': [
        {'track_id': t, 'label': 'fish', 'noun': 'fish', 'request_index': 0, **extra} for t, extra in tracks.items()]}
    (Path(folder) / 'video.json').write_text(json.dumps(report))
    return S.Run(folder)


class Stages(unittest.TestCase):
    def test_group_mask_is_trimmed(self):
        with tempfile.TemporaryDirectory() as d:
            group = box(0, w=40)
            run = make_run(d, [{1: group, 2: box(25)}], {1: {}, 2: {}})
            S.resolve_overlaps(run)
            trimmed = run.mask(0, 1)
            self.assertFalse((trimmed & box(25)).any())
            self.assertTrue(trimmed[:, :20].any())
            self.assertEqual(run.log[0]['type'], 'overlap_trimmed')

    def test_mask_that_is_only_the_neighbour_is_removed(self):
        with tempfile.TemporaryDirectory() as d:
            # Mask 1 is 1.7x object 2 and almost nothing else (a stray on top of another object).
            run = make_run(d, [{1: box(20, w=17), 2: box(21)}], {1: {}, 2: {}})
            S.resolve_overlaps(run)
            self.assertEqual(run.ids(0), [2])

    def test_fragments_merge_when_unambiguous(self):
        with tempfile.TemporaryDirectory() as d:
            frames = [{1: box(10)}, {1: box(12)}, {}, {2: box(16)}, {2: box(18)}]
            run = make_run(d, frames, {1: {'detection_scores': [0.5]}, 2: {'detection_scores': [0.4]}})
            S.merge_fragments(run)
            self.assertEqual(sorted(run.tracks), [1])
            self.assertEqual(run.frames_of(1), [0, 2, 6, 8])
            self.assertEqual(run.tracks[1]['detection_scores'], [0.5, 0.4])

    def test_far_or_ambiguous_fragments_stay_apart(self):
        with tempfile.TemporaryDirectory() as d:
            frames = [{1: box(0)}, {}, {2: box(65)}]
            run = make_run(d, frames, {1: {}, 2: {}})
            S.merge_fragments(run)
            self.assertEqual(sorted(run.tracks), [1, 2])
            frames = [{1: box(30)}, {}, {2: box(28), 3: box(34)}]
            run = make_run(d, frames, {1: {}, 2: {}, 3: {}})
            S.merge_fragments(run)
            self.assertEqual(sorted(run.tracks), [1, 2, 3])

    def test_quantity_and_position_on_whole_tracks(self):
        with tempfile.TemporaryDirectory() as d:
            frames = [{1: box(50), 2: box(5), 3: box(30)}]
            run = make_run(d, frames, {1: {}, 2: {}, 3: {}})
            feats = {t: {'object_score': 0.9, 'det_mean': 0.5} for t in (1, 2, 3)}
            q = parse_commands('two leftmost fish')[0]
            self.assertEqual(S._select_tracks(run, [1, 2, 3], q, feats), [2, 3])
            self.assertEqual(S._select_tracks(run, [1, 2, 3], parse_commands('fish')[0], feats), [1, 2, 3])

    def test_tracking_queries_drop_attributes(self):
        plain = S.tracking_queries(parse_commands('two red fish and one white fish and a car'))
        self.assertEqual([(q.object_name, q.colors, q.quantity) for q in plain],
                         [('fish', [], None), ('car', [], None)])

    def test_drift_rule(self):
        self.assertTrue(S._drifted(box(20), box(21)))                     # same object
        self.assertFalse(S._drifted(box(20), box(0, w=40)))               # inside a group mask: allowed
        self.assertFalse(S._drifted(box(20), box(40)))                    # elsewhere

    def test_fitted_verifier_score(self):
        verifier = {'weights': [1.0] + [0.0] * (len(S.FEATURES) - 1), 'bias': 0.0,
                    'mean': [0.3] * len(S.FEATURES), 'std': [0.1] * len(S.FEATURES)}
        f = {k: 0.3 for k in S.FEATURES}
        self.assertAlmostEqual(S.object_score(f, verifier), 0.5)
        f['det_mean'] = 0.6
        self.assertGreater(S.object_score(f, verifier), 0.9)

    def test_local_motion_ignores_moving_background(self):
        prev, cur = box(20), box(30)                          # object moved 10 px to the right
        scale = 0.5
        flow = np.zeros((H // 2, W // 2, 2), np.float16)
        flow[..., 0] = 10 * scale                             # ...and so did the water around it
        self.assertLess(S._local_motion(prev, cur, flow, scale), 0.05)      # carried along: not swimming
        fish = np.zeros_like(flow)
        fish[5:10, 10:15, 0] = 10 * scale                     # only the object's pixels move: swimming
        self.assertGreater(S._local_motion(prev, cur, fish, scale), 0.9)
        cut = box(0)                                          # half outside the frame, moving with the water
        self.assertLess(S._local_motion(cut, cut, flow, scale), 0.05)

    def test_inside_frame(self):
        self.assertTrue(S._inside([10, 10, 20, 20], (W, H)))
        self.assertFalse(S._inside([0, 10, 20, 20], (W, H)))
        self.assertFalse(S._inside([10, 10, W, 20], (W, H)))

    def test_derived_features_have_both_sets(self):
        f = S.derived({k: 0.1 for k in ('det_mean', 'motion', 'area_cv')})
        for name in S.FEATURE_SETS['global'] + S.FEATURE_SETS['local']:
            if name.startswith(('log_', 'inside')) and name != 'log_area':      # log_area is measured, not derived
                self.assertIn(name, f)

    def test_fallback_object_score_in_range(self):
        f = {k: 0.5 for k in S.FEATURES}
        self.assertTrue(0 <= S.object_score(f, None) <= 1)


if __name__ == '__main__':
    unittest.main()
