"""Species prompts: name resolution and pass-1 queries (no models)."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from btp_voice.prompts import parse_commands               # noqa: E402
from btp_voice.selfcorrect import detect_noun, tracking_queries   # noqa: E402
from btp_voice.species import contrast_set, resolve, species_of   # noqa: E402


class Species(unittest.TestCase):
    def test_resolve_kinds(self):
        cases = {'clownfish': 'fish', 'moorish idol': 'fish', 'spotted eagle ray': 'fish', 'bald eagle': 'bird',
                 'monarch butterfly': 'insect', 'red panda': 'animal', 'green sea turtle': 'animal'}
        for name, kind in cases.items():
            self.assertEqual(resolve(name), kind, name)

    def test_generic_and_non_species_names_stay_ordinary(self):
        for name in ('fish', 'car', 'koi', 'zebra', 'top hat', 'coffee mug', 'traffic light'):
            self.assertIsNone(resolve(name), name)

    def test_colour_words_rejoin_species_names(self):
        self.assertEqual(species_of(parse_commands('two yellow tangs')[0]), ('yellow tang', 'fish'))
        self.assertIsNone(species_of(parse_commands('red fish')[0]))

    def test_pass1_tracks_the_broad_kind(self):
        queries = parse_commands('clownfish and blue tang and a car')
        self.assertEqual([detect_noun(q) for q in queries], ['fish', 'fish', 'car'])
        self.assertEqual([q.object_name for q in tracking_queries(queries)], ['fish', 'car'])

    def test_contrast_set_excludes_the_species(self):
        names = contrast_set('Clownfish', 'fish')
        self.assertEqual(names[0], 'clownfish')
        self.assertNotIn('clownfish', names[1:])


class Underwater(unittest.TestCase):
    def test_restore_keeps_shape_and_neutralises_a_uniform_cast(self):
        import numpy as np
        from btp_voice.underwater import restore
        rng = np.random.default_rng(0)
        gray = rng.uniform(60, 200, (60, 80, 1)) * np.ones((1, 1, 3))
        tinted = np.clip(gray * np.array([0.4, 0.8, 1.0]), 0, 255).astype(np.uint8)   # blue-green water cast
        distance = np.tile(np.linspace(0, 1, 80), (60, 1))
        out = restore(tinted, distance)
        self.assertEqual(out.shape, tinted.shape)
        means = out.reshape(-1, 3).mean(0)
        self.assertLess(means.max() - means.min(), 25)        # cast largely removed


if __name__ == '__main__':
    unittest.main()
