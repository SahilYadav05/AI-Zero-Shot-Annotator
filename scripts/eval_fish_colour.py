"""Colour words on underwater fish: gray-world white balance vs depth-aware restoration (btp_voice/underwater.py).

    python scripts/eval_fish_colour.py

Uses the fish masks of docs/white_fish_eval_set.json with the colour words in docs/fish_colour_eval_set.json.
For each labelled fish and each colour (white/silver, yellow, orange, red, black) the colour check is asked
"<colour> fish"; the answer is right if it matches the label. Images are split (alphabetical even / odd, fixed in
advance): restoration settings are chosen on the dev images, results reported on the test images.
"""
from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from btp_voice.cli_common import configure_runtime, HUB  # noqa: E402

configure_runtime()

from btp_voice.annotation import Annotator, SceneColor, color_decision  # noqa: E402
from btp_voice.exports import rle_decode                                  # noqa: E402
from btp_voice.prompts import parse_commands                              # noqa: E402

COLOURS = ['white', 'yellow', 'orange', 'red', 'black']
VARIANTS = {'gray-world (current)': None,
            'backscatter only': {'attenuation': False},
            'restore, near 0.0': {'near_offset': 0.0},
            'restore, near 0.5': {'near_offset': 0.5},
            'restore, near 0.8': {'near_offset': 0.8}}


def main():
    from btp_voice.underwater import depth_model, restore
    items = json.loads((ROOT / 'docs' / 'white_fish_eval_set.json').read_text())['items']
    labels = {int(k): v for k, v in json.loads((ROOT / 'docs' / 'fish_colour_eval_set.json').read_text())['labels'].items()}
    images = sorted({items[i]['image'] for i in labels})
    split = {img: ('dev' if k % 2 == 0 else 'test') for k, img in enumerate(images)}
    engine = Annotator(HUB, 'auto', clip='base')
    depth = depth_model(engine.device)
    queries = {c: parse_commands(f'{c} fish')[0] for c in COLOURS}
    results = {}
    for name, options in VARIANTS.items():
        scenes = {}
        counts = {s: {c: [0, 0, 0] for c in COLOURS} for s in ('dev', 'test')}      # tp, fp, fn
        for index, colours in labels.items():
            item = items[index]
            if item['image'] not in scenes:
                rgb = np.asarray(Image.open(ROOT / 'demo_images' / item['image']).convert('RGB'))
                restored = None if options is None else restore(rgb, depth.relative_distance(rgb), **options)
                scenes[item['image']] = SceneColor(rgb, restored)
            scene = scenes[item['image']]
            mask = rle_decode(item['mask']).astype(bool)
            evidence = scene.describe(mask)
            probs = engine.clip_color_probs(scene, mask, item['box'], 'fish')
            truth = {'white' if c in ('white', 'silver') else c for c in colours}
            for c in COLOURS:
                said = color_decision(queries[c], evidence, probs, 0.25)[0]
                real = c in truth
                k = counts[split[item['image']]][c]
                k[0] += said and real
                k[1] += said and not real
                k[2] += real and not said
        results[name] = {}
        for s in ('dev', 'test'):
            f1s = []
            for c in COLOURS:
                tp, fp, fn = counts[s][c]
                if tp + fn == 0:
                    continue                      # colour absent from this split
                f1s.append(2 * tp / (2 * tp + fp + fn))
            tp, fp, fn = (sum(counts[s][c][i] for c in COLOURS) for i in range(3))
            results[name][s] = {'macro_f1': round(float(np.mean(f1s)), 3), 'micro_f1': round(2 * tp / (2 * tp + fp + fn), 3),
                                'tp': tp, 'fp': fp, 'fn': fn,
                                'per_colour': {c: counts[s][c] for c in COLOURS}}
        print(f"{name:24} dev macro-F1 {results[name]['dev']['macro_f1']:.3f} | test macro-F1 "
              f"{results[name]['test']['macro_f1']:.3f} (micro {results[name]['test']['micro_f1']:.3f})", flush=True)
    best = max(VARIANTS, key=lambda n: results[n]['dev']['macro_f1'])
    print(f'chosen on dev: {best}')
    out = {'split': split, 'chosen_on_dev': best, 'results': results}
    (ROOT / 'docs' / 'fish_colour_eval_result.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
