# Self-correcting video annotation

A zero-shot annotator decides each frame on its own: it can label a statue "fish" in one frame, miss a koi whose
colour test fails in another, or let two IDs collapse onto one object when animals cross. The self-correcting
framework adds a second pass that looks at **whole tracks** and fixes these mistakes, logging every change with
its reason.

```text
 prompt ──► parser ──► pass 1: track every object of the kind ("fish", not "red fish")
                         Grounding DINO + SAM 2.1 video memory (+ duplicate-ID guard)
                                     │  tracks, per-frame masks, detector evidence
                                     ▼
            pass 2: self-correction (btp_voice/selfcorrect.py)
              1  backward    track late-found objects back in time (SAM 2 in reverse)
              1b gaps        follow lost objects through gaps (back from the next detection, then forward)
              2  overlaps    trim "group" masks that swallowed a neighbour
              3  merge       join a track that ends with one that starts at the same place
              4  verify      track-level object check (fitted logistic model, see below)
              5  attributes  colour by vote over the track; quantity / position on whole tracks
                                     │
                                     ▼
            corrected masks + track IDs ─► COCO / YOLO / video, plus a correction log
```

## Why two passes

Pass 1 deliberately tracks every object of the requested kind. "red fish" becomes "fish" for tracking, so a
red-and-white koi whose colour check fails in the first frames is still followed from frame 0; the colour is
decided later from the whole track. "red fish", "white fish" and "two fish" share the same pass 1.

## Stages

| Stage | Problem it fixes | How |
| --- | --- | --- |
| backward | Objects first detected late are missing at the start | A SAM 2 session over the frames in reverse order, seeded with each late track's first mask. Stops when the mask vanishes, changes size by more than 1.8× in one step, or becomes another object. If it lands on an older track that had ended, the two IDs are merged. |
| gaps | A track loses its object for some frames (crossings; a duplicate hidden by pass 1) | For each gap: track back from the mask after the gap, then forward from the mask before it, with the same stop rules. Lying inside a much larger "group" mask is allowed; becoming a same-sized neighbour is not. |
| overlaps | One mask around two animals | If a mask contains ≥80 % of a neighbour and is ≥1.6× its size, the neighbour's pixels are removed; if almost nothing is left, the mask is dropped for that frame. |
| merge | One object split into two IDs | Track B starts ≤20 processed frames after track A ends, within one object size of A's last position, similar size, and the pair is unambiguous. |
| verify | Non-objects labelled as the object (statue, rock, coral, hose, teddy bear) | Ten track-level features → logistic model → reject if the probability is below the threshold. |
| attributes | Colour, quantity and position words judged per frame | Colour: share of sampled frames whose colour check passes (≥0.5). Quantity / position: applied to whole tracks (position at first appearance, size = median area, confidence = object probability × detector confidence × √visibility). |

### Track-level object check (verify)

Features per track: mean and max detector confidence, how often the detector confirmed the track at
re-detection frames, CLIP probability of the requested object against generic look-alikes (rock, coral, plant,
statue, toy, pipe, shadow, reflection, background, …) on masked and boxed crops from up to 8 frames,
**local motion**, mask-area stability while fully in view, the share of frames fully in view, visibility and
size. Local motion is the median optical flow inside the object's mask minus the median flow in a ring around
it (Farneback flow on 320-px frames; median and 90th percentile, log-scaled): a can or pipe moves exactly like
the water around it even when half of it is outside the frame (measured 0.003–0.007 object sizes per frame in
the koi pond), while swimming fish move against it (0.07–0.08). Log scaling matters because these differences sit
close to zero. An earlier version measured motion against one global camera shift, which fails with hand-held
cameras.

The model is fitted by `scripts/fit_verifier.py` on 125 tracks: 35 from the dev ground-truth clips (a track is
real if it matches a ground-truth object of its kind in at least half of the labelled frames where it is
visible) and 90 from 7 extra MUOT clips labelled per track with `scripts/verifier_tracks.py` (goldfish among
ornaments, artificial flowers, stones and an aerator; guppies by a submarine ornament; a school behind a net
with coral and rope; a snapper by mesh cages; a cornetfish by a diver's tank). Tracks are weighted by length,
classes are balanced, and the threshold is chosen from leave-one-clip-out predictions, so it is not tuned on the
data it is scored on. The fitted model is `btp_voice/verifier.json`; earlier versions are kept as
`btp_voice/verifier_v1.json` and `verifier_v2.json` (see "Verifier versions").

## Use

```powershell
.\.venv\Scripts\python.exe video_annotator.py --video clip.mp4 --text "red fish" --self-correct
```

In the web app, the Video tab has a *Self-correct* checkbox (on by default). The run folder contains
`video.json → self_correction` (options, every correction with its reason, per-track features) and the
uncorrected pass-1 outputs as `raw_*`.

## Evaluation protocol

Clips are split before any tuning (`scripts/evaluate.py`, `SPLITS`): **dev** = fraunhofer_b, koi_red_white,
white_seabream, bedroom (used to fit the verifier and check each stage); **test** = fraunhofer_a,
koi_orange_white, highway_cars, zebras, hippos (reported). Each stage can be switched off with
`--sc-options '{"<stage>": false}'` for the ablation study.

## Results (2026-12-02, RTX 3050 Laptop GPU, Turbo mode)

Baseline = the same annotator without self-correction (single pass, per-frame colour checks), same settings.
Own clips are processed at every 2nd frame, Fraunhofer clips at every frame; labelled frames are always included.

### Test set (never used for tuning)

| Test set | Runs | F1 | Precision | Recall | Mask / box IoU | MOTA | ID switches |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All | 12 | 0.615 → **0.675** | 0.801 → **0.868** | 0.498 → **0.551** | 0.850 → 0.849 | 0.369 → **0.462** | 59 → 57 |
| Own clips (masks) | 11 | 0.739 → **0.774** | 0.734 → **0.777** | 0.743 → **0.771** | 0.929 → **0.938** | 0.468 → **0.544** | 3 → 3 |
| Fraunhofer A (public, ~91 fish per frame) | 1 | 0.606 → **0.668** | 0.807 → **0.876** | 0.485 → **0.540** | 0.844 → 0.843 | 0.363 → **0.458** | 56 → 54 |

Fraunhofer A IDF1: 0.504 → 0.552. Per-prompt rows: [RESULTS_TABLES.md](RESULTS_TABLES.md). These numbers use the
current verifier (v4); every verifier version gives test F1 0.674–0.676 (see "Verifier versions").

Largest test gains: "red car" 0.529 → 0.980 (colour decided over the whole track, weighted by object size, and
cars tracked back to the horizon), "white car" 0.174 → 0.486, "dark car" 0.702 → 0.851, "fish" on the koi pond
0.488 → 0.557.

### Dev set (used for fitting and checking)

| Dev set | F1 | Precision | Recall | MOTA |
| --- | --- | --- | --- | --- |
| Own clips (9 runs) | 0.769 → **0.863** | 0.758 → **0.869** | 0.781 → **0.857** | 0.485 → **0.684** |
| Fraunhofer B | 0.382 → **0.494** | 0.701 → **0.973** | 0.262 → **0.331** | 0.148 → **0.319** |

### Ablation (dev set, one stage switched off at a time)

| Configuration | Own dev F1 | Own dev precision | Own dev recall | Fraunhofer B F1 | Fraunhofer B precision | Fraunhofer B recall | Fraunhofer B IDF1 |
|---|---|---|---|---|---|---|---|
| Baseline (no self-correction) | 0.769 | 0.758 | 0.781 | 0.382 | 0.701 | 0.262 | 0.332 |
| **Full self-correction** | **0.863** | 0.869 | 0.857 | **0.494** | 0.973 | 0.331 | **0.438** |
| without backward | 0.870 | 0.884 | 0.857 | 0.405 | 0.964 | 0.257 | 0.349 |
| without gaps | 0.858 | 0.884 | 0.834 | 0.491 | 0.977 | 0.328 | 0.437 |
| without overlaps | 0.873 | 0.879 | 0.867 | 0.492 | 0.970 | 0.330 | 0.436 |
| without merge | 0.863 | 0.869 | 0.857 | 0.494 | 0.973 | 0.331 | 0.438 |
| without verify | 0.776 | 0.709 | 0.857 | 0.469 | 0.696 | 0.354 | 0.419 |
| without attributes | 0.863 | 0.869 | 0.857 | 0.494 | 0.973 | 0.331 | 0.438 |

Reading the ablation:

- **verify** is the largest contributor (own dev F1 −0.087 without it; false positives 39 → 106). It removed a
  statue-like chair, rocks, coral and plant leaves.
- **backward** matters on dense scenes (Fraunhofer B F1 −0.089 without it) and costs a little precision on the
  own clips. On the test highway it is what labels the red cars from the horizon onwards.
- **gaps** helps both (recall during crossings).
- **overlaps** is a near tie: it improves mask quality (koi "two fish" IoU 0.903 → 0.922) but costs one koi match
  in one frame (counted in three prompts). Kept for the cleaner masks.
- **merge** and **attributes** did not trigger on the dev clips (no qualifying fragments; all dev colour
  prompts match every object). attributes is what fixes the colour prompts on the test highway.

### Time cost

Pass 2 adds about 1–15 s per prompt on short clips and ~6 min on Fraunhofer A (79 tracks); prompts on the same
clip reuse pass 1. Per processed frame: highway 1.1–1.5 → 2.4–2.5 s, Fraunhofer A 18.4 → 24.8 s (dense: ~91 fish).

### Verifier versions

| | v1 | v2 | v3 (not kept) | **v4 (current)** |
| --- | --- | --- | --- | --- |
| Training tracks | 35 (4 dev clips) | 125 (+ 7 clips with look-alikes) | 125 | 125 |
| Motion evidence | centroid vs one global camera shift, raw | same, log-scaled + 90th percentile | + centroid vs local background, only while fully in view | **flow inside the mask vs flow in a ring around it** (works when cut by the frame edge) |
| Held-out F1, all labelled tracks (leave one clip out) | — | 0.965 | 0.967 | **0.973** |
| Fraunhofer B held out: real kept · false kept | 600/669 · 101/333 | 662/669 · **0/333** | 669/669 · 101/333 | 662/669 · **0/333** |
| white_seabream held out: false kept | 4/38* | 13/38 | 13/38 | **4/38** |
| Test F1: all / own clips / Fraunhofer A | 0.674 / **0.790** / 0.667 | **0.676** / 0.778 / **0.669** | not run on all (superseded) | 0.675 / 0.774 / 0.668 |
| Koi pond "fish" (test) | **0.557** | 0.500 | 0.531 | 0.480 |

*v1 held-out numbers come from a model trained on the 4 dev clips only.

Each version was chosen on held-out non-test results before its test run (v4 over an equally scoring
"global + local" combination because it is simpler). On held-out data each step helped (0.954 → 0.973); on the
test set all versions are within ±0.002 F1, so the gain does not show there.

The koi pond (hand-held camera, man-made objects) is the case that started this work. v4's local motion does
separate the objects correctly — can 0.003, pipe 0.007, hose 0.015 object sizes per frame against 0.070–0.079 for
the koi — and their scores fell (can 0.75 → 0.38, pipe 0.93 → 0.55), but they stay above the 0.32 threshold
because other evidence (size changes from being cut by the frame edge, detector confidence) pulls them up. The
threshold was not lowered: that would tune on a test clip. More hand-held training clips with man-made objects
are the honest next step.

### Failure cases (test)

- **Koi pond is worse than the baseline on colour prompts** ("fish" 0.488 → 0.480, "orange fish" 0.754 → 0.538,
  "white fish" 0.812 → 0.743, "orange fish and red container" 0.886 → 0.754). Causes, from the correction log and
  video: the red coffee can, a white pipe and a hose are kept as "fish" (v4 scores 0.38–0.91, see "Verifier
  versions"), one dark-koi track drifts onto the hose, and the mostly-white koi with orange
  patches passes the "orange" vote in only 25 % of its frames (whether it is an "orange fish" is debatable; the
  ground truth says white and orange).
- **"one person and one white bed"** (dev): the pale pink bed cover passes as white.
- **Quantity prompts** ("two fish", "two zebras") are scored against every matching object, so recall is low by
  design for both methods; read precision (0.96 and 1.00 with self-correction).

### Honesty notes on the protocol

- The verifier and every threshold were fitted or chosen on dev clips only; the verifier threshold comes from
  leave-one-clip-out predictions.
- The test set was run once with the complete method. Inspecting its outputs revealed two problems that were
  then fixed before the final numbers above, and both are disclosed here:
  1. **Colour vote weighting** (method): votes were counted equally over sampled frames, so a red car seen as a
     few gray pixels at the horizon out-voted its clear close-ups. Votes are now weighted by √(object area).
     This is a general rule, not a threshold; dev results were unchanged by it.
  2. **Horizon ignore band** (evaluation): unlabelled tiny vehicles at the horizon of `highway_cars` were being
     counted as false positives (the labels there were already noted as incomplete). The band is applied to the
     baseline and the self-corrected runs alike.
- No verifier weights or thresholds were changed after seeing test results. The koi-pond failure on the test
  set did motivate new training data (v2) and new motion evidence (v3, v4); this is disclosed here. None of
  their training clips is a test clip, and each version was chosen on held-out non-test results before it was
  run on the test set. The test results of all versions are reported, not only the best.

### Limitations and next steps

- Hand-held footage with man-made objects (the koi pond) remains the main failure case. The local-motion
  evidence now measures those objects correctly, but none of the 125 training tracks comes from a hand-held
  clip where objects are cut by the frame edge, so the model does not yet trust that evidence enough there.
  Training clips of that kind are the next step.
- Own-clip ground truth was reviewed by an AI assistant, not an independent human annotator (see
  [EVALUATION.md](EVALUATION.md)); a human spot-check would strengthen the claims.
- Dense scenes are slow: SAM 2 tracks every object separately (Fraunhofer A: ~25 s per frame on a laptop GPU).
