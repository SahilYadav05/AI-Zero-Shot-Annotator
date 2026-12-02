# Evaluation

Every change to the annotator is measured on the same labelled clips, with the same script, so the report can
show a before/after number for each feature.

## Clips

| Clip set | Labels | What it measures | Source |
| --- | --- | --- | --- |
| `fraunhofer_a`, `fraunhofer_b` | Boxes + track IDs on all 101 frames (A: ~91 fish/frame, 260 tracks; B: ~20 fish/frame, 45 tracks) | Detection and tracking on a public benchmark | Fraunhofer HHI Fish Tracking and Segmentation Dataset |
| Our clips (`koi_red_white`, `koi_orange_white`, `white_seabream`, `yellow_school`, `silver_batfish`, `highway_cars`, `zebras`, `hippos`, `bedroom`) | Masks + track IDs + species + colour words, every 10th frame of the first 5 s | Mask quality, tracking, colour and species prompts, non-fish objects | Demo clips (`demo_videos/sources.json`) |

The Fraunhofer data publishes boxes, not masks, so those clips are scored by box overlap. Any text that uses
them must cite: *Palm T., Seibold C., Hilsmann A., Eisert P., Video-Based Locomotion Analysis for Fish Health
Monitoring, VISAPP 2026.* The downloaded data is not committed to git.

## Metrics (`btp_voice/evaluation.py`)

For each clip and prompt, the expected objects are the labelled tracks that the prompt describes ("red fish":
tracks of category or species *fish* whose colours include *red*). Objects are matched one-to-one per frame
when their overlap (IoU) is at least 0.5.

| Metric | Meaning |
| --- | --- |
| Precision | Share of the tool's objects that are expected objects (a white fish returned for "red fish" counts against it) |
| Recall | Share of expected objects the tool found |
| F1 | Balance of the two |
| Mean IoU | Mask (or box) quality of the matched objects |
| MOTA | 1 − (misses + false positives + ID switches) / expected objects |
| IDF1 | How consistently each object keeps one ID over time (best one-to-one ID mapping) |
| ID switches | Times an object's ID changed |

Quantity and position words ("two fish", "leftmost fish") do not narrow the expected set, so for those prompts
read precision rather than recall.

## Workflow

```powershell
# 1. Public benchmark (once): download as described in scripts/import_fraunhofer.py, then
.\.venv\Scripts\python.exe scripts\import_fraunhofer.py

# 2. Our clips (once): pre-annotate with the tool -> draft ground truth
.\.venv\Scripts\python.exe scripts\make_drafts.py

# 3. Correct each draft in the app: Ground truth tab -> Load -> fix -> Save as verified
.\.venv\Scripts\python.exe app.py

# 4. Score a version of the annotator
.\.venv\Scripts\python.exe scripts\evaluate.py --tag baseline
```

`evaluate.py` writes `outputs/eval/<time>_<tag>/results.md` (the table for the report) and `results.json`
(every number plus the exact settings and code version).

## Correcting a draft (step 3)

The drafts come from the tool itself, so they share its mistakes until a person fixes them. In every listed
frame:

1. **Every visible object of the clip's kind is labelled**, including small, partly hidden and edge objects.
   Add missed ones: mode *Draw: add*, click inside the object, add *Draw: remove* points where the mask spills,
   then *Save drawing as new object*.
2. **Masks are tight.** Redraw a bad mask: select it, draw, *Save drawing as selected mask*.
3. **Each physical object keeps one ID through the clip.** Fix a swap with *Change ID* → "this and later frames".
4. **Nothing else is labelled** (rocks, reflections, statues): *Delete object*.
5. **Track table:** category (e.g. fish), species (if known), and the colour words a person would use for that
   object, comma separated (e.g. `red, white` for a red-and-white koi). Then *Apply table*.

Save as verified only when all frames are checked. Expect roughly 5–15 minutes per clip.

Because the masks start from the tool's output, the reported mask quality may be slightly optimistic; mention
this in the report (common practice for model-assisted labelling). Colour words are always typed by a person.

## Dev / test split

Fixed in `scripts/evaluate.py` (`SPLITS`) before any tuning:

| Split | Clips | Used for |
| --- | --- | --- |
| dev | fraunhofer_b, koi_red_white, white_seabream, bedroom | fitting the track verifier, checking each stage, ablations |
| test | fraunhofer_a, koi_orange_white, highway_cars, zebras, hippos | reported results only |

`silver_batfish` and `yellow_school` stay drafts: too dense (20–30 overlapping fish, mixed species) to verify
reliably without a human annotator, so they are not scored.

## Who checked the ground truth

The own clips were pre-labelled by the tool and then reviewed frame by frame by Claude (an AI assistant): every
listed frame was inspected, non-objects deleted (statue, rock, coral, hose, chair, teddy bear), missing objects
added with box-prompted SAM, ID switches fixed, and colour words chosen from the clearest view of each object.
Each file records this in `verified_by` and `review_note`. This is not an independent human annotation; a
human spot-check would strengthen the results. Because masks start from model output, mask IoU may be
slightly optimistic for both methods alike.

## "Don't care" regions

`highway_cars` has an ignore band at the horizon (box bottom within the top 25 px): vehicles there are a few
pixels tall and were only partly labelled (noted during labelling). Objects in the band are ignored for every
method, like KITTI's DontCare regions. Without it, real but unlabelled vehicles count as false positives.

## Baseline

| Date | Clip | Prompt | Precision | Recall | F1 | Mean IoU | MOTA | IDF1 | ID sw. | s/frame |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-02 | fraunhofer_b | fish | 0.701 | 0.262 | 0.382 | 0.834 (box) | 0.148 | 0.332 | 4 | 1.7 (RTX 3050, Silent mode) |

Most misses on `fraunhofer_b` are small fish behind plants; some "false positives" are visible fish the
benchmark did not label. Full before/after tables: [SELF_CORRECTION.md](SELF_CORRECTION.md).
