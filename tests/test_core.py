"""Fast unit tests (no model downloads):  python -m unittest discover -s tests -v"""
from pathlib import Path
import json
import sys
import tempfile
import types
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from btp_voice.prompts import parse_commands, Query                       # noqa: E402
from btp_voice.cli_common import classify_prompt, choose_prompt_input     # noqa: E402
from btp_voice.exports import rle_encode, rle_decode, yolo_polygon, export_result   # noqa: E402
from btp_voice.annotation import (color_decision, SceneColor, select, nms, suppress_groups, balance,  # noqa: E402
                                  mask_iou)
from btp_voice.video import _assign                                         # noqa: E402


def labels(text):
    return [(q.label, q.quantity, q.selection) for q in parse_commands(text)]


class PromptParsing(unittest.TestCase):
    def test_white_fish_variants(self):
        for text in ['white fish', 'Whitefish.', 'annotate the white fish please', 'White fishes',
                     'Annotate, uh, the white fish.', 'whitish fish']:
            self.assertEqual(labels(text), [('white fish', None, 'confidence')], text)

    def test_colors_any_and_all(self):
        any_query = parse_commands('orange and yellow fish')[0]
        self.assertEqual((any_query.colors, any_query.color_mode), (['orange', 'yellow'], 'any'))
        both = parse_commands('fish with both orange and yellow')[0]
        self.assertEqual((both.colors, both.color_mode), (['orange', 'yellow'], 'all'))
        zebra = parse_commands('two black and white zebras')[0]
        self.assertEqual((zebra.object_name, zebra.quantity, zebra.color_mode), ('zebra', 2, 'all'))

    def test_counts_and_shared_nouns(self):
        self.assertEqual(labels('two orange fish and one yellow fish'),
                         [('orange fish', 2, 'confidence'), ('yellow fish', 1, 'confidence')])
        self.assertEqual(labels('one orange and two yellow fish'),
                         [('orange fish', 1, 'confidence'), ('yellow fish', 2, 'confidence')])
        self.assertEqual(labels('one orange fish one yellow fish two white car'),
                         [('orange fish', 1, 'confidence'), ('yellow fish', 1, 'confidence'),
                          ('white car', 2, 'confidence')])
        self.assertEqual(labels('Two, white fish.'), [('white fish', 2, 'confidence')])

    def test_positions(self):
        self.assertEqual(labels('two leftmost orange fish'), [('orange fish', 2, 'leftmost')])
        self.assertEqual(labels('the fish on the left'), [('fish', 1, 'leftmost')])
        self.assertEqual(labels('The largest, white fish.'), [('white fish', 1, 'largest')])
        self.assertEqual(labels('the car on the right side'), [('car', 1, 'rightmost')])

    def test_misc(self):
        self.assertEqual(labels('two cars in this video please'), [('car', 2, 'confidence')])
        self.assertEqual(labels('greyhound'), [('greyhound', None, 'confidence')])
        self.assertEqual(labels('grey cat'), [('gray cat', None, 'confidence')])
        self.assertEqual(labels('Redfish and white car.'),
                         [('red fish', None, 'confidence'), ('white car', None, 'confidence')])
        self.assertEqual(labels('one white car and two dark cars'),
                         [('white car', 1, 'confidence'), ('dark car', 2, 'confidence')])

    def test_compound_object_names(self):
        self.assertEqual(labels('traffic light'), [('traffic light', None, 'confidence')])
        self.assertEqual(labels('two traffic lights'), [('traffic light', 2, 'confidence')])
        self.assertEqual(labels('a top hat'), [('top hat', 1, 'confidence')])
        self.assertEqual(labels('the top fish'), [('fish', 1, 'topmost')])
        self.assertEqual(labels('porch light'), [('porch light', None, 'confidence')])
        self.assertEqual(labels('two red pandas and a blue jay'),
                         [('red panda', 2, 'confidence'), ('blue jay', 1, 'confidence')])
        self.assertEqual(parse_commands('red panda')[0].colors, [])
        self.assertEqual(labels('two light blue cars'), [('blue car', 2, 'confidence')])

    def test_errors(self):
        for text in ['', 'fish except red fish', 'orange', 'two']:
            with self.assertRaises(ValueError, msg=text):
                parse_commands(text)


class PromptInput(unittest.TestCase):
    def test_text_is_default_and_number_means_voice(self):
        self.assertEqual(classify_prompt('white fish'), ('text', 'white fish'))
        self.assertEqual(classify_prompt('1'), ('voice', None))
        self.assertEqual(classify_prompt(' 2 '), ('voice', None))
        self.assertEqual(classify_prompt('q'), ('quit', None))
        self.assertEqual(classify_prompt('  '), ('empty', None))
        self.assertEqual(classify_prompt('2 fish'), ('text', '2 fish'))

    def test_choose_prompt_input_with_flags_does_not_ask(self):
        args = types.SimpleNamespace(text='fish', audio=None, voice=False)
        self.assertTrue(choose_prompt_input(args))


class Colour(unittest.TestCase):
    def scene(self, background, fish, cast=(1.0, 1.0, 1.0)):
        """Textured background + one object, then a multiplicative colour cast (like water absorbing red)."""
        rng = np.random.default_rng(1)
        rgb = np.clip(np.array(background, float) * rng.uniform(0.5, 1.3, (100, 100, 1)), 0, 255)
        rgb[60:, :50] = (150, 70, 40)       # some coloured rocks / coral so the scene is not uniform
        rgb[60:, 50:] = (60, 120, 70)
        mask = np.zeros((100, 100), bool)
        mask[20:50, 20:80] = True
        rgb[mask] = fish
        return np.clip(rgb * np.array(cast), 0, 255).astype(np.uint8), mask

    def decide(self, text, rgb, mask, clip=None):
        query = parse_commands(text)[0]
        evidence = SceneColor(rgb).describe(mask)
        return color_decision(query, evidence, clip or {}, 0.25)[0]

    def test_white_fish_under_blue_light_is_white(self):
        # A white fish under blue aquarium light: every raw pixel is "blue", but after white balance and
        # relative to the scene it is the brightest, least saturated object.
        rgb, mask = self.scene((110, 110, 110), (235, 235, 235), cast=(0.35, 0.6, 1.0))
        self.assertTrue(self.decide('white fish', rgb, mask))

    def test_white_fish_under_green_cast(self):
        rgb, mask = self.scene((110, 110, 110), (235, 235, 235), cast=(0.45, 0.9, 0.75))
        self.assertTrue(self.decide('white fish', rgb, mask))

    def test_orange_fish_is_not_white(self):
        rgb, mask = self.scene((110, 110, 110), (240, 120, 20), cast=(0.8, 0.9, 1.0))
        self.assertFalse(self.decide('white fish', rgb, mask))
        self.assertTrue(self.decide('orange fish', rgb, mask))

    def test_dark_object(self):
        rgb, mask = self.scene((150, 150, 150), (30, 30, 60))
        self.assertTrue(self.decide('dark car', rgb, mask))
        self.assertFalse(self.decide('white car', rgb, mask))

    @staticmethod
    def clip_ranks(raw, balanced=None):
        return {'raw': {}, 'balanced': {}, 'raw_rank': raw, 'balanced_rank': balanced or raw}

    def test_red_and_white_koi_is_a_red_fish(self):
        # Mostly white body with saturated red patches: fewer red pixels than the 25 % pixel test needs.
        rgb, mask = self.scene((60, 70, 60), (235, 235, 235))
        rgb[20:50, 20:30] = (200, 30, 30)
        clip = self.clip_ranks(['white', 'red', 'silver'])
        self.assertTrue(self.decide('red fish', rgb, mask, clip))
        self.assertFalse(self.decide('blue fish', rgb, mask, clip))

    def test_faint_tint_is_not_an_accent(self):
        # A light gray car with a faint blue tint is not a blue car.
        rgb, mask = self.scene((120, 120, 120), (190, 195, 215))
        self.assertFalse(self.decide('blue car', rgb, mask, self.clip_ranks(['gray', 'silver', 'white'])))

    def test_clip_overrules_pixels_for_a_different_colour(self):
        # Brown coral has many "orange" pixels, but CLIP clearly sees brown.
        rgb, mask = self.scene((110, 110, 110), (150, 85, 40))
        self.assertTrue(self.decide('orange fish', rgb, mask, self.clip_ranks(['orange', 'brown', 'red'])))
        self.assertFalse(self.decide('orange fish', rgb, mask, self.clip_ranks(['brown', 'pink', 'purple'])))

    def test_water_does_not_make_fish_blue(self):
        # A yellow fish under strong blue water: raw pixels and the raw CLIP crop say blue.
        rgb, mask = self.scene((110, 110, 110), (230, 220, 150), cast=(0.2, 0.5, 1.0))
        clip = {'raw': {'blue': 0.95}, 'balanced': {'yellow': 0.8}, 'raw_rank': ['blue', 'green', 'silver'],
                'balanced_rank': ['yellow', 'orange', 'green']}
        self.assertFalse(self.decide('blue fish', rgb, mask, clip))
        self.assertFalse(self.decide('red fish', rgb, mask, clip))

    def test_balance_neutralises_cast(self):
        rgb = np.zeros((10, 10, 3), np.uint8)
        rgb[:] = (40, 90, 200)
        means = balance(rgb).reshape(-1, 3).mean(0)
        self.assertLess(means.max() - means.min(), 10)


class Geometry(unittest.TestCase):
    def item(self, x, score=0.5, area=100):
        mask = np.zeros((50, 200), bool)
        mask[10:20, x:x + 10] = True
        return {'box': [x, 10, x + 10, 20], 'score': score, 'area': area, 'mask': mask}

    def test_select_rules(self):
        items = [self.item(100, .9), self.item(10, .5), self.item(50, .7)]
        query = Query('', 'fish', 'fish', 2, [], 'any', 'leftmost')
        self.assertEqual([i['box'][0] for i in select(items, query, 200, 50)], [10, 50])
        query.selection = 'confidence'
        self.assertEqual([i['score'] for i in select(items, query, 200, 50)], [.9, .7])

    def test_nms(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]], float)
        self.assertEqual(sorted(nms(boxes, np.array([.9, .8, .7]), .5)), [0, 2])

    def test_group_mask_removed(self):
        a, b = self.item(10), self.item(40)
        group = {'mask': a['mask'] | b['mask'], 'score': .9, 'box': [10, 10, 50, 20]}
        group['area'] = int(group['mask'].sum())
        a['area'], b['area'] = int(a['mask'].sum()), int(b['mask'].sum())
        kept = suppress_groups([group, a, b])
        self.assertNotIn(group, kept)
        self.assertEqual(len(kept), 2)

    def test_track_assignment_is_one_to_one(self):
        previous = {1: self.item(10)['mask'], 2: self.item(30)['mask']}
        detections = [self.item(31), self.item(11), self.item(150)]
        matches, unmatched = _assign(previous, detections)
        self.assertEqual(matches, {1: 1, 2: 0})
        self.assertEqual(unmatched, [2])
        self.assertAlmostEqual(mask_iou(previous[1], previous[1]), 1.0)


class Exports(unittest.TestCase):
    def test_rle_round_trip(self):
        mask = np.random.default_rng(0).random((37, 53)) > 0.6
        rle = rle_encode(mask)
        self.assertEqual(sum(rle['counts']), mask.size)
        self.assertTrue((rle_decode(rle) == mask).all())
        empty = np.zeros((4, 5), bool)
        self.assertTrue((rle_decode(rle_encode(empty)) == empty).all())

    def test_yolo_polygon_normalised(self):
        mask = np.zeros((100, 200), bool)
        mask[20:60, 50:150] = True
        polygon = yolo_polygon(mask)
        self.assertGreaterEqual(len(polygon), 6)
        self.assertTrue(all(0 <= v <= 1 for v in polygon))

    def test_export_files(self):
        from PIL import Image
        image = Image.new('RGB', (64, 48), (0, 80, 160))
        mask = np.zeros((48, 64), bool)
        mask[10:30, 10:40] = True
        query = parse_commands('white fish')[0]
        instance = {'label': 'white fish', 'mask': mask, 'box': [10, 10, 40, 30], 'score': .8, 'area': int(mask.sum())}
        with tempfile.TemporaryDirectory() as folder:
            preview = export_result(Path(folder) / 'run', image, [instance], query, {'requests': []})
            run = preview.parent
            for name in ['annotated.png', 'image.png', 'coco.json', 'image.txt', 'classes.txt', 'annotations.json']:
                self.assertTrue((run / name).exists(), name)
            coco = json.loads((run / 'coco.json').read_text())
            self.assertEqual(coco['annotations'][0]['category_id'], 1)
            self.assertTrue((rle_decode(coco['annotations'][0]['segmentation']) == mask).all())
            self.assertTrue((run / 'image.txt').read_text().startswith('0 '))


if __name__ == '__main__':
    unittest.main()
