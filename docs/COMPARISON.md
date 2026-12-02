# Comparison with Grounded-SAM-2

**Grounded-SAM-2** (IDEA-Research) is the best-known open pipeline for text-prompted video segmentation and
tracking. We ran its official continuous-ID tracking code (`grounded_sam2_tracking_demo_with_continuous_id.py`,
commit `b7a9c29`) on our evaluation clips and scored it with the same scorer (`btp_voice/evaluation.py`).

## Setup — kept equal on purpose

| | Grounded-SAM-2 | Ours |
| --- | --- | --- |
| Detector | Grounding DINO tiny (same weights) | Grounding DINO tiny |
| Segmenter / tracker | SAM 2.1 tiny (official checkpoint) | SAM 2.1 tiny (transformers) |
| Frames | identical (same start, stride, duration, resize) | |
| Re-detection | every 10 processed frames (demo default: 20) | every 10 processed frames |
| ID continuity | mask IoU ≥ 0.8 with existing objects | Hungarian matching + duplicate guard (+ self-correction) |
| Prompt | the plain category ("fish.") | the plain category |

Run in a separate environment (`baselines/`, outside the project) with `baselines/run_gsam2.py`. Memory-only
changes for a 4 GB GPU: SAM 2 box prompts in batches of 16, SAM 2 state in CPU memory for Fraunhofer A. Only
plain category prompts are compared: Grounded-SAM-2 has no colour, quantity or species handling (one bedroom
row, "one person and one white bed", ran before this restriction and is shown for completeness).

## Results

| Clip / prompt | Grounded-SAM-2: F1 · IDF1 · ID sw. | Ours single pass | **Ours self-correcting** |
| --- | --- | --- | --- |
| bedroom / bed | 0.833 · 0.833 · 0 | 0.732 · 0.732 · 0 | **1.000 · 1.000 · 0** |
| bedroom / person | 0.812 · 0.531 · 5 | 0.889 · 0.857 · 1 | **0.906 · 0.875 · 1** |
| bedroom / one person and one white bed | 0.406 · 0.406 · 0 | 0.508 · 0.508 · 0 | 0.508 · 0.508 · 0 |
| highway_cars / car | 0.956 · 0.933 · 1 | 0.983 · 0.983 · 0 | **0.994 · 0.994 · 0** |
| hippos / hippopotamus | 0.968 · 0.968 · 0 | 1.000 · 1.000 · 0 | 1.000 · 1.000 · 0 |
| koi_orange_white / fish | 0.452 · 0.323 · 4 | **0.488 · 0.488 · 0** | 0.480 · 0.480 · 0 |
| koi_red_white / fish | 0.758 · 0.232 · 11 | 0.911 · 0.658 · 4 | **0.916 · 0.675 · 4** |
| white_seabream / fish | 0.590 · 0.253 · 5 | 0.714 · 0.714 · 0 | **0.938 · 0.938 · 0** |
| zebras / zebra | 0.876 · 0.660 · 9 | 0.916 · 0.804 · 3 | **0.919 · 0.811 · 3** |
| fraunhofer_b / fish (public) | 0.411 · 0.302 · 35 | 0.382 · 0.332 · 4 | **0.489 · 0.433 · 5** |
| fraunhofer_a / fish (public, ~91 fish) | **out of GPU memory (4 GB)** | 0.606 · 0.504 · 56 | **0.668 · 0.552 · 54** |

| Own clips, all rows above | F1 | Precision | Recall | Mask IoU | MOTA | ID switches | Mean IDF1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Grounded-SAM-2 | 0.759 | 0.674 | 0.870 | 0.931 | 0.361 | 35 | 0.571 |
| Ours, single pass | 0.815 | 0.753 | 0.887 | 0.945 | 0.576 | 8 | 0.750 |
| **Ours, self-correcting** | **0.850** | **0.802** | **0.905** | 0.944 | **0.662** | **8** | **0.809** |

## Reading

- **Identity is the main difference.** Grounded-SAM-2 re-registers objects at every detection frame and keeps
  an ID only if the new mask overlaps an old one by IoU ≥ 0.8; masks of moving animals change more than that, so
  one fish becomes many IDs (18 tracks for 3 koi, 35 ID switches on Fraunhofer B). Our one-to-one matching,
  duplicate guard and self-correction keep IDs far more stable (IDF1 0.571 → 0.809 on our clips).
- **Precision**: Grounded-SAM-2 keeps every detection; our track-level check removes look-alikes (bedroom chair,
  rocks and coral in the seabream clip).
- **Memory**: the official SAM 2 video predictor runs memory attention over all objects as one batch, which needs
  more than 9 GB with ~90 fish (Fraunhofer A) even with its state offloaded to the CPU. Ours tracks objects
  individually with bounded memory and runs on a 4 GB laptop GPU.
- **Where Grounded-SAM-2 is close or better**: plain, uncluttered scenes (hippos, cars) and the "bed" prompt
  against our single-pass version.
- Speed on the same GPU is similar for few objects (0.35–0.5 s per frame) and grows with object count for both.

Grounded-SAM-2 is Apache-2.0 licensed; it is not included in this repository (re-create with `git clone` and
`baselines/run_gsam2.py`).
