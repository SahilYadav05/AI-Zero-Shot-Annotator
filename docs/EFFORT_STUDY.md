# Annotation-effort study

**Question:** how much human time does the annotator save? A person labels two clips from scratch and corrects
the tool's pre-labels on two others in the web app's **Ground truth** tab, which records the time from *Load*
to each save and every action (clicks, new objects, redrawn masks, ID changes, deletions, table edits).
Time is compared per labelled object, and every result is compared with the reference ground truth
(`data/eval/<clip>`), which also gives a human check of that reference.

| Clip in the tab | Condition | Objects (reference) |
| --- | --- | --- |
| `koi_red_white__scratch` | from scratch (empty) | 42 |
| `white_seabream__scratch` | from scratch (empty) | 30 |
| `zebras__prelabelled` | correct the tool's pre-labels | 92 |
| `bedroom__prelabelled` | correct the tool's pre-labels | 44 |

Different clips per condition, because labelling the same clip twice would be faster the second time.

## How to do it (about 30–40 minutes)

1. Start the app: `.\.venv\Scripts\python.exe app.py`, open the **Ground truth** tab, choose a study clip and
   press **Load**. The timer starts at Load — work without long breaks (if you must pause, press *Save draft*
   first and *Load* again when you come back; the time between is not counted).
2. In **every** frame (use *Next frame*), make the labels correct:
   - every fish / zebra / person / bed visible is labelled (draw missed ones: *Draw: add*, click inside, save);
   - nothing else is labelled (delete rocks, chairs, toys…);
   - each object keeps the same ID in all frames (*Change ID* → "this and later frames").
   Colours and species are not needed for this study.
3. Press **Save as verified** when the clip is done.
4. Afterwards: `.\.venv\Scripts\python.exe scripts\effort_study.py` prints the table.

Order: do one scratch clip, then one pre-labelled clip, then the other two (alternating reduces the effect of
getting faster with practice).

## Results

Untouched pre-labels compared with the reference, before any human work: zebras F1 0.98 (mask IoU 0.99,
IDF1 0.90), bedroom F1 0.85 (the chair and teddy bear the reference removed).

(timed results: run `scripts/effort_study.py` after labelling; it writes `data/effort_study/results.md`)
