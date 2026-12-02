"""Scorer tests with hand-made masks (no models):  python -m unittest discover -s tests -v"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from btp_voice.evaluation import expected_tracks, score, summarize   # noqa: E402
from btp_voice.exports import rle_encode                              # noqa: E402

W, H = 60, 40


def box(x, y=10, w=10, h=10):
    mask = np.zeros((H, W), bool)
    mask[y:y + h, x:x + w] = True
    return mask


def gt_clip(frames, tracks):
    return {'size': [W, H], 'tracks': tracks,
            'frames': [{'source_frame': s, 'objects': [{'track_id': t, 'rle': rle_encode(m)} for t, m in objs.items()]}
                       for s, objs in frames.items()]}


def prediction(frames, prompt):
    return {'size': [W, H], 'prompt': prompt,
            'frames': {s: {p: rle_encode(m) for p, m in objs.items()} for s, objs in frames.items()}}


TRACKS = {1: {'category': 'fish', 'species': 'koi', 'colors': ['red', 'white']},
          2: {'category': 'fish', 'species': 'koi', 'colors': ['white']},
          3: {'category': 'rock', 'species': '', 'colors': ['gray']}}


class ExpectedSet(unittest.TestCase):
    def test_prompt_selects_tracks_by_name_and_colour(self):
        gt = gt_clip({}, TRACKS)
        self.assertEqual(expected_tracks(gt, 'fish'), {1, 2})
        self.assertEqual(expected_tracks(gt, 'koi'), {1, 2})
        self.assertEqual(expected_tracks(gt, 'red fish'), {1})
        self.assertEqual(expected_tracks(gt, 'white fish'), {1, 2})
        self.assertEqual(expected_tracks(gt, 'fish with both red and white'), {1})
        self.assertEqual(expected_tracks(gt, 'two fish and a rock'), {1, 2, 3})


class Scoring(unittest.TestCase):
    def test_perfect_run(self):
        frames = {0: {1: box(0), 2: box(20)}, 5: {1: box(2), 2: box(22)}}
        result = score(gt_clip(frames, TRACKS), prediction({0: {7: box(0), 8: box(20)}, 5: {7: box(2), 8: box(22)}},
                                                           'fish'))
        self.assertEqual((result['precision'], result['recall'], result['mota'], result['idf1']), (1, 1, 1, 1))
        self.assertEqual(result['id_switches'], 0)

    def test_wrong_colour_is_a_false_positive(self):
        frames = {0: {1: box(0), 2: box(20)}}
        result = score(gt_clip(frames, TRACKS), prediction({0: {7: box(0), 8: box(20)}}, 'red fish'))
        self.assertEqual((result['tp'], result['fp'], result['fn']), (1, 1, 0))
        self.assertEqual(result['precision'], 0.5)
        self.assertEqual(result['recall'], 1.0)

    def test_miss_and_poor_mask(self):
        frames = {0: {1: box(0), 2: box(20)}}
        # Pred 7 overlaps object 1 by IoU 0.43 (< 0.5) -> a miss plus a false positive.
        result = score(gt_clip(frames, TRACKS), prediction({0: {7: box(4), 8: box(20)}}, 'fish'))
        self.assertEqual((result['tp'], result['fp'], result['fn']), (1, 1, 1))

    def test_identity_switch_lowers_idf1(self):
        frames = {s: {1: box(0), 2: box(30)} for s in range(4)}
        swapped = {s: ({7: box(0), 8: box(30)} if s < 2 else {8: box(0), 7: box(30)}) for s in range(4)}
        result = score(gt_clip(frames, TRACKS), prediction(swapped, 'fish'))
        self.assertEqual(result['id_switches'], 2)
        self.assertEqual(result['recall'], 1.0)
        self.assertAlmostEqual(result['idf1'], 0.5)

    def test_prediction_at_other_resolution_is_resized(self):
        frames = {0: {1: box(0, 0, 20, 20)}}
        small = np.zeros((20, 30), bool)
        small[0:10, 0:10] = True
        pred = {'size': [30, 20], 'prompt': 'fish', 'frames': {0: {1: rle_encode(small)}}}
        self.assertEqual(score(gt_clip(frames, TRACKS), pred)['tp'], 1)

    def test_box_ground_truth(self):
        gt = {'size': [W, H], 'tracks': TRACKS,
              'frames': [{'source_frame': 0, 'objects': [{'track_id': 1, 'box': [0, 10, 10, 20]},
                                                         {'track_id': 2, 'box': [30, 10, 40, 20]}]}]}
        result = score(gt, prediction({0: {7: box(0), 8: box(45)}}, 'fish'))
        self.assertEqual((result['tp'], result['fp'], result['fn']), (1, 1, 1))

    def test_ignore_region_counts_nothing_inside(self):
        frames = {0: {1: box(0, y=0, h=5), 2: box(30)}}           # object 1 lies in the top band
        gt = gt_clip(frames, TRACKS)
        gt['ignore_regions'] = [[0, 0, W, 6]]
        pred = prediction({0: {7: box(45, y=0, h=4), 8: box(30)}}, 'fish')   # 7: unlabelled speck at the top
        result = score(gt, pred)
        self.assertEqual((result['tp'], result['fp'], result['fn']), (1, 0, 0))

    def test_unscored_frames_are_skipped_and_summary_sums(self):
        frames = {0: {1: box(0)}, 5: {1: box(0)}}
        result = score(gt_clip(frames, TRACKS), prediction({0: {7: box(0)}}, 'fish'))
        self.assertEqual(result['scored_frames'], 1)
        total = summarize([result, result])
        self.assertEqual((total['tp'], total['gt_objects'], total['recall']), (2, 2, 1.0))


if __name__ == '__main__':
    unittest.main()
