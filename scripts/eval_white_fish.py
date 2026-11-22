"""Measure the colour stage on hand-labelled fish masks: old pixel-only rule vs the new combined rule.

    python scripts/eval_white_fish.py

The evaluation set (docs/white_fish_eval_set.json) holds 69 fish candidate masks produced by Grounding DINO +
SAM 2.1 on the demo images; each is labelled "white/silver fish" or not by hand. Only the colour decision is
evaluated here (detection/segmentation are held fixed), so the numbers isolate the white-fish fix.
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

from btp_voice.annotation import SceneColor, color_decision, _hue_fractions, Annotator  # noqa: E402
from btp_voice.exports import rle_decode  # noqa: E402
from btp_voice.prompts import parse_commands  # noqa: E402


def old_rule(scene, mask, ratio=0.25):
    """Previous behaviour: raw-image HSV, white = low saturation + bright, needs >= 25 % of the mask."""
    hsv = scene.hsv_raw[mask]
    fractions = _hue_fractions(hsv, max(140.0, float(np.percentile(hsv[:, 2], 90)) * 0.75))
    return fractions['white'] >= ratio


def score(predictions, truth):
    tp = sum(p and t for p, t in zip(predictions, truth))
    fp = sum(p and not t for p, t in zip(predictions, truth))
    fn = sum(t and not p for p, t in zip(predictions, truth))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'true_positive': tp, 'false_positive': fp, 'false_negative': fn, 'precision': round(precision, 3),
            'recall': round(recall, 3), 'f1': round(f1, 3)}


def main():
    data = json.loads((ROOT / 'docs' / 'white_fish_eval_set.json').read_text())
    query = parse_commands('white fish')[0]
    engine = Annotator(HUB, 'auto', clip='base')
    scenes, truth, old, new_no_clip, new = {}, [], [], [], []
    for item in data['items']:
        if item['image'] not in scenes:
            scenes[item['image']] = SceneColor(np.asarray(Image.open(ROOT / 'demo_images' / item['image']).convert('RGB')))
        scene = scenes[item['image']]
        mask = rle_decode(item['mask'])
        evidence = scene.describe(mask)
        clip = engine.clip_color_probs(scene, mask, item['box'], 'fish')
        truth.append(item['is_white_or_silver_fish'])
        old.append(old_rule(scene, mask))
        new_no_clip.append(color_decision(query, evidence, {}, 0.25)[0])
        new.append(color_decision(query, evidence, clip, 0.25)[0])
    report = {'candidates': len(truth), 'white_or_silver_fish': sum(truth),
              'previous_pixel_rule': score(old, truth),
              'new_rule_without_clip': score(new_no_clip, truth),
              'new_rule_with_clip': score(new, truth)}
    print(json.dumps(report, indent=2))
    (ROOT / 'docs' / 'white_fish_eval_result.json').write_text(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
