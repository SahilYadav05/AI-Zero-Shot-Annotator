# AI Zero-Shot Annotator

**Describe it. Get masks.** Type or say *“two orange fish and two white fish”*, and the annotator finds exactly those
objects. It draws a pixel mask for each one, keeps the same track ID for each object across video frames, and exports
COCO and YOLO labels. Nothing is trained for the object you name: it uses pretrained open-vocabulary models, so a new
class needs a sentence, not a dataset.

On video, a **self-correcting second pass** looks at whole tracks instead of single frames. It recovers objects that
were missed, repairs broken IDs and rejects look-alikes such as rocks, coral or statues, and it logs every change with
its reason. Underwater scenes, where colour shifts with depth and fish crowd together, were the main test case.

| `three cars` | `two leftmost zebras` |
|---|---|
| ![Three cars outlined on a highway](docs/assets/highway_three_cars.jpg) | ![The two leftmost zebras outlined](docs/assets/zebras_two_leftmost.jpg) |

*Untouched outputs from the demo website (example media from Grounded-SAM-2, Apache-2.0).*

B.Tech project, Department of Computer Science and Engineering, IIT Goa, under the guidance of Dr. Shitala Prasad.

## What it can do

- **Rich prompts**: object names with counts (*two*, *a dozen*), colours (*white*, *reddish*), position and size
  (*leftmost*, *largest*), and several requests in one sentence. Speech is supported through Faster-Whisper.
- **Images, video and a live camera** in a local website, plus a command-line interface.
- **Self-correction for video**: six stages (backward tracking, gap filling, overlap trimming, fragment merging, a
  fitted track verifier and whole-track colour votes).
- **Any species**: ask for *“nurse shark”* or *“two yellow tangs”*. Every fish is tracked, and each whole track is
  ranked against about 60 similar species with CLIP.
- **Colour under water**: colour is judged on the mask, relative to the scene's lighting, with CLIP as a second
  opinion.
- **Standard exports**: COCO JSON (run-length masks), YOLO segmentation labels, an annotated image or video, and a
  decision log.
- **Runs on a 4 GB laptop GPU** (RTX 3050). A CPU also works for images.

## Results

All numbers come from the evaluation in [docs/](docs/). Clips were split into dev and test sets before any tuning;
the test set was used only for reporting.

| On our labelled clips | Grounded-SAM-2 | Ours, single pass | **Ours, self-correcting** |
|---|---|---|---|
| F1 | 0.759 | 0.815 | **0.850** |
| Precision | 0.674 | 0.753 | **0.802** |
| MOTA | 0.361 | 0.576 | **0.662** |
| Mean IDF1 | 0.571 | 0.750 | **0.809** |
| ID switches | 35 | 8 | **8** |
| ~91 fish per frame on a 4 GB GPU | out of memory | runs | runs |

Same detector (Grounding DINO tiny), same SAM 2.1 tiny checkpoint, identical frames and the same scorer.
[Comparison](docs/COMPARISON.md)

- **Self-correction on the unseen test set**: F1 0.615 → 0.675, MOTA 0.369 → 0.462.
  [Details, ablation and failure cases](docs/SELF_CORRECTION.md)
- **White fish under water**: F1 0.368 → 0.754 with the new colour check.
  [Results](docs/white_fish_eval_result.json)
- **Species check**: a wrong species name kept the target fish in 1 of 28 tries. [Species](docs/SPECIES.md)
- **Negative result**: physics-based colour restoration (a simplified Sea-thru) did not beat simple white balance.
  [Write-up](docs/UNDERWATER_COLOUR.md)

## Quick start

You need Git, Python **3.10–3.13** and internet access for the first setup. The models take about **1.9 GB** of disk.

```sh
git clone https://github.com/SahilYadav05/AI-Zero-Shot-Annotator.git
cd AI-Zero-Shot-Annotator
```

**Windows (PowerShell)**

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1          # add -Cuda for an NVIDIA GPU
.\.venv\Scripts\python.exe web\server.py                      # or double-click run_demo.bat
```

**Linux / macOS**

```bash
bash setup.sh            # add --cuda for an NVIDIA GPU on Linux
.venv/bin/python web/server.py
```

The setup scripts create a virtual environment, install the dependencies, download the models into `.models/` and run
the unit tests. Open **http://127.0.0.1:8000**. The first annotation loads the models (about 30 s); after that an
image takes 1–3 s on the GPU.

Optional media for more examples: `python scripts/download_demos.py --images --videos`. The underwater example
frames come from MUOT-3M and are re-created locally by `web/make_examples.py`, because their licence does not allow
redistribution.

## Using the website

1. **Choose a mode**: Image, Video or Live.
2. **Pick an example or upload your own.** The new input appears as *Original* in the viewer.
3. **Type or speak a prompt.** The page shows how it understood the prompt before anything runs.
4. **Press Annotate.**
   - **Image**: masks plus a ZIP of labels.
   - **Video**: runs as a background job with progress and a **Cancel** button. With self-correction on, you can
     compare *before* and *after* side by side.
5. **Live**: press **Start camera** and type what to look for (for example *pen* or *cup*). The page updates about
   once per second. The camera works on `localhost` or over `https`.

More detail, including sharing the demo on Wi-Fi or through a temporary public link: [web/README.md](web/README.md).

## What can I ask for?

| Prompt | Result |
|---|---|
| `fish` | every fish |
| `two cars` | up to two cars, most confident first |
| `three leftmost zebras` | the three zebras furthest to the left |
| `the largest suitcase` | the suitcase with the largest mask |
| `two orange fish and two white fish` | two requests, each with its own count and colour |
| `fish with both orange and white` | fish that show both colours |
| `nurse shark` (video) | only that species, checked on whole tracks |

Short English noun phrases work best. Check the *understood as* line, and ask only for objects that are in the
picture: like every zero-shot detector, it returns the closest match even when the object is absent.

## Command line

```sh
python voice_annotator.py demo --image demo_images/aquarium_colorful.jpg --text "fish" --offline
python video_annotator.py --video clip.mp4 --text "two white fish" --self-correct
python video_annotator.py --video reef.mp4 --text "clownfish"          # species prompts self-correct automatically
```

Use `.\.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on Linux and macOS. `python app.py` starts the
older Gradio interface on port 7860. It also has the **Ground truth** tab used to correct evaluation labels.

## How it works

```mermaid
flowchart LR
    A[Speech or text] --> B[Prompt parser]
    B --> C[Grounding DINO<br/>boxes]
    C --> D[SAM 2.1<br/>masks]
    D --> E[Selection<br/>count, position, colour]
    E --> H[Export<br/>COCO, YOLO, log]
    D -. video .-> F[SAM 2.1 memory<br/>re-detect every 10 frames]
    F -.-> G[Self-correction<br/>whole tracks]
    G -.-> H
```

1. **Parse**: a transparent, rule-based parser turns the sentence into requests (object, count, colours, position).
2. **Detect and segment**: Grounding DINO finds boxes for the object word, and SAM 2.1 turns each box into a mask.
3. **Select**: count, size and position rules. Colour is judged on the mask's own pixels, relative to the scene's
   lighting, with CLIP as a second opinion.
4. **Video, pass 1**: SAM 2.1 video memory carries every mask forward. Grounding DINO re-detects every 10 frames,
   and one-to-one Hungarian matching with a duplicate guard keeps one ID per object. Pass 1 tracks every object of
   the kind (for *“red fish”* it tracks every *fish*).
5. **Video, pass 2 (self-correction)**:

   | Stage | What it does |
   |---|---|
   | backward | tracks late-found objects back in time |
   | gaps | fills frames where a track was lost |
   | overlaps | trims masks that swallowed a neighbour |
   | merge | joins two IDs that belong to one object |
   | verify | rejects look-alikes using ten track-level features (including local motion) and a fitted logistic model |
   | attributes | decides colour, count and position on whole tracks |

Code: [annotation.py](btp_voice/annotation.py) · [prompts.py](btp_voice/prompts.py) ·
[video.py](btp_voice/video.py) · [selfcorrect.py](btp_voice/selfcorrect.py) · [species.py](btp_voice/species.py)

## Evaluation and reproducibility

```powershell
.\.venv\Scripts\python.exe scripts\download_demos.py --videos         # evaluation clips
.\.venv\Scripts\python.exe scripts\evaluate.py --split test --self-correct --tag mine
.\.venv\Scripts\python.exe -m unittest discover -s tests              # 57 tests, no model weights needed
```

- **Labels**: the ground-truth labels for our clips are in [data/eval/](data/eval/). The public Fraunhofer HHI fish
  benchmark is imported with `scripts/import_fraunhofer.py` (cite Palm et al., VISAPP 2026; not redistributed).
- **Guides**: [Evaluation guide](docs/EVALUATION.md) · [All result tables](docs/RESULTS_TABLES.md) ·
  [Annotation-effort study](docs/EFFORT_STUDY.md)
- **How the labels were checked**: the ground truth for our own clips was reviewed frame by frame by an AI assistant,
  not by an independent human annotator. This is documented in [docs/EVALUATION.md](docs/EVALUATION.md).

## Project layout

| Path | Contents |
|---|---|
| `btp_voice/` | the library: parsing, detection and segmentation, colour, video tracking, self-correction, species, evaluation, exports |
| `web/` | the live demo website (FastAPI server and page) |
| `scripts/` | evaluation, verifier fitting, demo downloads, studies |
| `tests/` | unit tests |
| `data/` | ground-truth labels, species and verifier training labels (no copyrighted video) |
| `docs/` | method write-ups and results |
| `app.py`, `voice_annotator.py`, `video_annotator.py` | Gradio app and command-line tools |

## Limitations

- **Hand-held footage with man-made objects**: on the koi pond test clip, a can, a pipe and a hose still pass the
  verifier, so colour prompts are worse there with self-correction.
- **Absent objects**: asking for something that is not in the scene returns the closest-looking objects.
- **Dense scenes are slow**: about 25 s per frame with ~91 fish, because every object is tracked separately to save
  memory.
- **Live mode** detects each frame afresh, so fast objects can change ID.

## Data and licences

- **Models**: Grounding DINO (IDEA-Research), SAM 2.1 (Meta), CLIP (LAION ViT-B/32) and Faster-Whisper are
  downloaded from Hugging Face under their own licences.
- **MUOT-3M media** (underwater clips and frames, CC BY-NC-ND 4.0) are not included. Scripts re-create them locally.
- **Grounded-SAM-2 example media** (cars, zebras, bedroom, hippos) are Apache-2.0.
- **Sources**: each example's origin and suggested prompts are listed in
  [demo_videos/sources.json](demo_videos/sources.json), [demo_images/sources.json](demo_images/sources.json) and
  [web/examples/sources.json](web/examples/sources.json).

## References

Grounding DINO (Liu et al., ECCV 2024) · SAM 2 (Ravi et al., 2024) · CLIP (Radford et al., ICML 2021) ·
Whisper (Radford et al., ICML 2023) · Grounded-SAM-2 (IDEA-Research) · BioCLIP (Stevens et al., CVPR 2024) ·
Sea-thru (Akkaynak & Treibitz, CVPR 2019) · CLEAR MOT metrics (Bernardin & Stiefelhagen, 2008) ·
IDF1 (Ristani et al., 2016)
