# Underwater colour: physics-based restoration (negative result)

**Question:** does a depth-aware underwater colour model (a simplified Sea-thru) name fish colours better than
the gray-world white balance the colour check uses?

**Answer on our data: no.** The simple white balance stays the default; the restoration is kept as an option
(`btp_voice/underwater.py`, `SceneColor(rgb, restored=...)`).

## Method (`btp_voice/underwater.py`)

1. Relative distance per pixel from Depth Anything V2 Small (monocular, no absolute scale).
2. Backscatter: the darkest pixels in each of 10 distance bins are nearly pure backscatter; per colour channel
   B(z) = B∞ (1 − e^(−b z)) + c is fitted to them and subtracted.
3. Attenuation: per channel, one robust line (Theil–Sen) through log mid-tone brightness against distance; the
   faster-fading channels (usually red) are boosted by e^(β z). A first version that white-balanced each distance
   bin separately was dropped after visual checks: bins full of fish forced the fish themselves to gray (yellow
   butterflyfish turned white).
4. One global white balance on the result.

## Evaluation (`scripts/eval_fish_colour.py`)

The 69 fish masks of the white-fish set, 50 of them labelled with colour words (true colour as a person would
name it; 19 excluded as not a single fish). For each fish and each colour (white/silver, yellow, orange, red,
black) the colour check answers "<colour> fish". Images split alphabetically even/odd: settings chosen on dev
images, reported on test images.

| Colour image used by the check | Dev macro-F1 | Test macro-F1 | Test micro-F1 |
| --- | --- | --- | --- |
| **Gray-world white balance (current)** | **0.531** | 0.556 | **0.872** |
| Backscatter removal only | 0.526 | 0.590 | 0.688 |
| Restoration, nearest water path 0.0 | 0.475 | 0.444 | 0.545 |
| Restoration, nearest water path 0.5 | 0.429 | 0.556 | 0.529 |
| Restoration, nearest water path 0.8 | 0.465 | 0.485 | 0.353 |

## Why it did not help

- **No absolute distance.** Sea-thru needs the range through water (from stereo or structure-from-motion). A
  monocular depth model only orders pixels, so the water path of the nearest fish has to be guessed (the
  "nearest" setting); every guess shifted the fish colours (silver seabream turned pink, yellow butterflyfish
  green in visual checks).
- **Fish dominate the near range.** Statistics per distance assume varied surfaces at every distance; in these
  images the near range is mostly the fish being judged.
- **The colour rules were built on white-balanced images** (thresholds, scene-relative tests, CLIP on the
  balanced crop), which favours the current method. A fairer test would re-tune the rules per image type.
- Small set: 50 fish from 9 images.

A worthwhile follow-up needs real range data (stereo or multi-frame structure-from-motion on video), which
Sea-thru itself relies on.
