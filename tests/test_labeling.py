"""Ground-truth editing operations (no models)."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from btp_voice import labeling as L          # noqa: E402
from btp_voice.exports import rle_encode     # noqa: E402


def box(x):
    mask = np.zeros((20, 60), bool)
    mask[5:15, x:x + 10] = True
    return mask


def clip():
    frames = [{'source_frame': s, 'objects': [{'track_id': 1, 'rle': rle_encode(box(0))},
                                              {'track_id': 2, 'rle': rle_encode(box(30))}]} for s in (0, 10, 20)]
    return {'size': [60, 20], 'frames': frames,
            'tracks': {1: {'category': 'fish', 'species': '', 'colors': []},
                       2: {'category': 'fish', 'species': '', 'colors': []}}}


def ids(gt, index):
    return [o['track_id'] for o in gt['frames'][index]['objects']]


class Editing(unittest.TestCase):
    def test_select_by_click(self):
        gt = clip()
        self.assertEqual(L.object_at(gt, 0, 3, 8), 1)
        self.assertEqual(L.object_at(gt, 0, 33, 8), 2)
        self.assertIsNone(L.object_at(gt, 0, 20, 8))

    def test_swap_ids_from_here_on(self):
        gt = clip()
        L.relabel(gt, 1, 1, 2, scope='forward')
        self.assertEqual(L.object_at(gt, 0, 3, 8), 1)          # earlier frame untouched
        self.assertEqual(L.object_at(gt, 1, 3, 8), 2)          # swapped from frame 1 on
        self.assertEqual(L.object_at(gt, 2, 33, 8), 1)

    def test_rename_to_new_id_and_cleanup(self):
        gt = clip()
        L.relabel(gt, 0, 2, 9, scope='all')
        self.assertEqual(ids(gt, 2), [1, 9])
        self.assertNotIn(2, gt['tracks'])
        self.assertIn(9, gt['tracks'])

    def test_add_and_delete(self):
        gt = clip()
        new = L.next_id(gt)
        L.set_mask(gt, 1, new, box(45), category='fish')
        self.assertEqual(ids(gt, 1), [1, 2, 3])
        L.delete_object(gt, 1, 3)
        self.assertNotIn(3, gt['tracks'])
        L.delete_track(gt, 2)
        self.assertEqual([ids(gt, i) for i in range(3)], [[1], [1], [1]])

    def test_track_table_round_trip_rejects_unknown_colours(self):
        gt = clip()
        rows = L.track_rows(gt)
        rows[0][2], rows[0][3] = 'koi', 'Red, white, reddish'
        problems = L.apply_track_rows(gt, rows)
        self.assertEqual(gt['tracks'][1]['colors'], ['red', 'white'])
        self.assertEqual(gt['tracks'][1]['species'], 'koi')
        self.assertEqual(len(problems), 1)


if __name__ == '__main__':
    unittest.main()
