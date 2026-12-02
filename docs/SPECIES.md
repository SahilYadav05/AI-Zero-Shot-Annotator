# Any-species annotation

Type or say a species name — "clownfish", "moorish idol", "nurse shark", "two yellow tangs" — and the video
annotator keeps only that species. Grounding DINO cannot tell species apart, so species prompts run through the
self-correcting pipeline:

1. **Resolve the kind** (`btp_voice/species.py`, `resolve`): a transparent word list maps the name to something
   the detector finds ("clownfish" → fish, "spotted eagle ray" → fish, "bald eagle" → bird, "red panda" →
   animal). The last word decides first. Ordinary names (fish, car, koi, zebra, "top hat") take the normal path.
   Colour words that belong to the name are re-joined ("yellow tang", "green sea turtle"). Scientific names need
   the kind added ("Amphiprion ocellaris fish"). CLIP-style text-to-text matching was tried for this step and
   rejected: it mapped "clownfish" and "bald eagle" alike to "jellyfish".
2. **Track** every object of that kind (pass 1).
3. **Check each whole track**: crops from up to 8 frames are scored against the requested species and ~60 other
   species of the same kind; the track is kept if the requested species' median rank is in the top 5. Every
   rejection is logged with the rank.

```powershell
.\.venv\Scripts\python.exe video_annotator.py --video reef.mp4 --text "clownfish"
```

Species prompts switch on self-correction automatically (CLI and web app).

## Evaluation (`scripts/eval_species.py`)

20 MUOT-3M test videos whose captions name the species of one target fish (box per frame), 20 different
species. For each clip the check is asked with the true species and with two other species from the set (fixed
choice). Clips are split in two halves (even / odd position in the list, fixed in advance): the rank threshold
and the scoring model were chosen on the dev half, results are reported on the test half.

| Model | k (dev) | Test half: target kept for true name | Test half: target kept for a wrong name | All 14 clips |
| --- | --- | --- | --- | --- |
| General CLIP (LAION ViT-B/32, already loaded) | 5 | 4/7 | **0/14** | 10/14 · 1/28 |
| BioCLIP (TreeOfLife-10M) | 3 | 4/7 | **0/14** | 8/14 · 1/28 |

- In 6 of the 20 clips the target fish was not tracked at all (small fish in schools or dense reefs: lionfish,
  blackspot snapper, striated fusilier, great barracuda, yellowfin goatfish, damselfish), so the species check
  could not be scored there; these are detection/tracking misses, not species errors.
- A wrong species name almost never keeps the target (1 of 28 over all clips).
- BioCLIP did **not** beat general CLIP on these common reef species; the dev half chose CLIP (balanced
  accuracy 0.89 vs 0.75), which also avoids loading an extra 600 MB model. BioCLIP stays available
  (`species_backend: "bioclip"`) and may matter for scientific names, which this set does not test.
- 14 scored clips is a small sample; the numbers show the method works, not a fine-grained comparison.

The clips are MUOT-3M excerpts (CC BY-NC-ND 4.0) and are not committed; `prepare` re-creates them.
