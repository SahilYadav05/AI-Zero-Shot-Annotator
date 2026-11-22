# AI Zero Shot Annotator

Type **“one white car and two dark cars”** or speak the same instruction. The annotator looks for the objects in an image, draws a separate mask and box for each match, and exports the labels. On video, it also assigns track IDs and follows the selected objects across frames.

This BTP project uses pretrained models, so you can try a new object name without collecting training examples for it. The same workflow handles vehicles, people, household objects, animals, and fish. You can run it through a local browser interface or the command line.

## Get started

You need Git, Python **3.10–3.13**, and internet access for the first setup. The default models take about **1.9 GB** of disk space in addition to the Python environment. A CPU works. An NVIDIA GPU can help with video.

```sh
git clone https://github.com/SahilYadav05/AI-Zero-Shot-Annotator.git
cd AI-Zero-Shot-Annotator
```

### Windows PowerShell

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
.\.venv\Scripts\python.exe app.py
```

For a compatible NVIDIA installation, add `-Cuda` to the setup command. You can also double-click `run_web.bat` on subsequent runs.

### Linux or macOS

```bash
bash setup.sh
.venv/bin/python app.py
```

On Linux with a compatible NVIDIA GPU, use `bash setup.sh --cuda`. Both setup scripts create a virtual environment, install the dependencies, prepare the models in `.models/`, and run the unit tests.

### Make your first annotation

1. Open [the local app](http://127.0.0.1:7860) after the terminal shows its address.
2. In **Image**, upload a photo and type the name of something visible, such as `chair`. For a ready-made example, select the included aquarium photo and try `fish`.
3. Click **Annotate image**. Inspect the overlay and the count for each request. Download the ZIP to get the masks and labels.
4. To speak a prompt, clear the text box and use the microphone or upload a recording. Typed text takes priority.

For video, open **Video**, upload a clip, enter a prompt such as `two cars`, and click **Annotate video**. Start with the default three-second preview on CPU. The stride setting controls how many source frames to skip between processed frames.

## What can I ask for?

| Prompt | Selection |
| --- | --- |
| `chair` | All detected chairs |
| `two cars` | Up to two cars ranked by detection confidence |
| `three leftmost dogs` | Up to three dogs, starting at the left edge |
| `the largest suitcase` | The suitcase with the largest mask area |
| `one person and one white bed` | Two requests with independent counts |
| `fish with both orange and white` | Fish showing both requested colours |

Use short English object phrases. The parser supports quantities, colours, size, and position. Exclusions and free-form spatial relationships have limited support. Check the displayed interpretation, especially for compound names. Small objects, unusual lighting, and occlusions can cause missed detections, colour errors, or switched video IDs.

## Command-line examples

The examples below use `python` from the project environment. Use `.\.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on Linux and macOS. The first example works with the bundled image. For the others, substitute paths to your own media.

```sh
python voice_annotator.py demo --image demo_images/aquarium_colorful.jpg --text "fish" --offline
python voice_annotator.py demo --image "street.jpg" --audio "command.wav"
python video_annotator.py --video "traffic.mp4" --text "two cars" --duration 3 --stride 3 --max-side 640
```

Omit `--text` and `--audio` for interactive mode. Type a prompt, enter `1` to use the microphone, or enter `q` to quit. For a microphone selection error, run `python voice_annotator.py doctor` and pass the listed input index with `--mic INDEX`. If a model is missing in offline mode, run `python voice_annotator.py prepare` with internet access.

## Output files

| Run | Files to open |
| --- | --- |
| Image CLI in `outputs/<run>/` | `annotated.png` for the preview, `masks/` for individual masks, `coco.json` for COCO annotations, `image.txt` and `classes.txt` for YOLO segmentation, and `annotations.json` for the prompt and decisions |
| Video CLI in `outputs/videos/<run>/` | `annotated.mp4` for playback, `video.json` for status and tracks, `frames.jsonl` for timestamps and IDs, and `frames/`, `labels/`, and `coco.json` for annotations |
| Browser in `outputs/web/` | A preview and a downloadable ZIP for each run |

COCO run-length encoding preserves the full binary mask. YOLO labels use the largest outer contour. Each run has its own class map, so check `classes.txt` before combining runs into a training dataset.

## How it works

Faster-Whisper transcribes speech. A shared parser extracts the object name and selection rules. Grounding DINO locates candidate objects, and SAM 2.1 turns their boxes into masks. For colour requests, the pipeline checks foreground pixels, scene lighting, and CLIP scores. Video uses SAM 2.1 memory to propagate masks and periodically runs detection again to find new objects or correct drift. [Image pipeline](btp_voice/annotation.py) · [Video tracking](btp_voice/video.py) · [Prompt parser](btp_voice/prompts.py)

## Tests and optional examples

```sh
python -m unittest discover -s tests -v
python scripts/download_demos.py --images
python scripts/download_demos.py --videos
```

The unit tests exercise prompt parsing, colour rules, track assignment, and label export without loading model weights. The optional downloads add traffic, wildlife, indoor, and underwater examples to the app on its next launch. Source manifests list the suggested prompts and attribution for each asset. [Image sources](demo_images/sources.json) · [Video sources](demo_videos/sources.json)

The bundled starter photo is a JPEG export from the Roboflow 100 Aquarium dataset, originally created by Brad Dwyer and distributed under CC BY 4.0. [Original dataset](https://universe.roboflow.com/roboflow-100/aquarium-qlnqy) · [Image source mirror](https://huggingface.co/datasets/Francesco/aquarium-qlnqy) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The project also includes a development-set experiment on colour selection under underwater lighting. It measures the colour decision on 69 precomputed candidate masks. [Evaluation script](scripts/eval_white_fish.py) · [Recorded results](docs/white_fish_eval_result.json)
