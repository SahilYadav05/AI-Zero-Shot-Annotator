"""Web app (Gradio) for text/voice guided image and video annotation.

Run locally:      python app.py                 -> open http://127.0.0.1:7860
Public link:      python app.py --share         (temporary *.gradio.live URL)
Hugging Face:     python scripts/deploy_hf_space.py --space YOUR_NAME/voice-annotator

Prompt rule (same as the terminal tools): whatever you TYPE is the prompt. Leave the box empty
(or type just a number such as 1) to use the microphone recording / uploaded audio instead.
"""
from pathlib import Path
import argparse
import json
import os
import re
import threading
import time
import uuid

from btp_voice.cli_common import ROOT, HUB, WHISPER, configure_runtime

configure_runtime()

import gradio as gr  # noqa: E402

OUTPUT = ROOT / 'outputs' / 'web'
ON_SPACES = bool(os.environ.get('SPACE_ID'))
_lock = threading.Lock()
_models = {}


def load_sources(folder):
    try:
        return json.loads((ROOT / folder / 'sources.json').read_text(encoding='utf-8'))
    except Exception:
        return []


def engine(detector='tiny'):
    from btp_voice.annotation import Annotator
    key = ('annotator', detector)
    if key not in _models:
        _models[key] = Annotator(HUB, 'auto', False, detector, 'tiny')
    return _models[key]


def tracker(device):
    from btp_voice.video import SamVideoTracker
    if 'tracker' not in _models:
        _models['tracker'] = SamVideoTracker(HUB, device, False, 'tiny')
    return _models['tracker']


def speech():
    from btp_voice.speech import SpeechInput
    if 'speech' not in _models:
        _models['speech'] = SpeechInput('small.en' if not ON_SPACES else 'base.en', WHISPER)
    return _models['speech']


def resolve_prompt(text, audio):
    """Typed text wins; empty box or a bare number means 'use the voice recording'."""
    text = (text or '').strip()
    if text and not re.fullmatch(r'\d+', text):
        return text, 'text', None
    if not audio:
        raise gr.Error('Type a prompt (e.g. "white fish") or record one with the microphone.')
    transcript = speech().transcribe(audio)
    return transcript, 'voice', speech().last_result


def summary(transcript, source, queries, lines, seconds, speech_info=None):
    from btp_voice.prompts import describe
    parts = [f'**Prompt ({source}):** "{transcript}"']
    if speech_info:
        parts[0] += f'  \nWhisper confidence (avg log-prob): {speech_info.get("avg_logprob") or 0:.2f}'
    parts.append('**Understood as:**\n' + '\n'.join(f'- {line}' for line in describe(queries)))
    parts.append('**Result:**\n' + '\n'.join(f'- {line}' for line in lines))
    parts.append(f'Time: {seconds:.1f}s')
    return '\n\n'.join(parts)


def annotate_image(image_path, text, audio, detector, box_threshold, color_ratio, progress=gr.Progress()):
    from btp_voice.annotation import annotate_requests, combined_query
    from btp_voice.exports import export_result, zip_folder
    from btp_voice.prompts import parse_commands
    from dataclasses import asdict
    if not image_path:
        raise gr.Error('Upload an image or pick an example first.')
    with _lock:
        started = time.perf_counter()
        progress(0.05, desc='Understanding the prompt')
        transcript, source, speech_info = resolve_prompt(text, audio)
        try:
            queries = parse_commands(transcript)
        except ValueError as error:
            raise gr.Error(str(error))
        progress(0.2, desc='Loading models (first run only)')
        model = engine(detector)
        progress(0.4, desc='Detecting, segmenting and checking colours')
        image, instances, metrics = annotate_requests(model, image_path, queries, box_threshold=box_threshold,
                                                      color_ratio=color_ratio)
        metrics['parsed_requests'] = [asdict(q) for q in queries]
        metrics['speech'] = speech_info
        query = combined_query(queries, transcript)
        folder = OUTPUT / (time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6])
        preview = export_result(folder, image, instances, query, metrics, Path(image_path).name, queries)
        archive = zip_folder(folder)
        lines = []
        for request in metrics['requests']:
            line = f'{request["label"]}: **{request["accepted_instances"]}** found'
            if request['rejected_color']:
                line += f', {request["rejected_color"]} rejected by the colour check'
            if request['quantity_shortfall']:
                line += f' (asked for {request["requested_quantity"]})'
            lines.append(line)
        if not instances:
            lines.append('No matches - try the plain object name, or lower the detection threshold.')
        return (str(preview), summary(transcript, source, queries, lines, time.perf_counter() - started, speech_info),
                str(archive))


def annotate_video_ui(video_path, text, audio, seconds, stride, max_side, detect_every, progress=gr.Progress()):
    from btp_voice.video import annotate_video, inspect_video
    from btp_voice.exports import zip_folder
    from btp_voice.prompts import parse_commands
    if not video_path:
        raise gr.Error('Upload a video or pick an example first.')
    with _lock:
        started = time.perf_counter()
        try:
            info = inspect_video(video_path)
        except ValueError as error:
            raise gr.Error(str(error))
        transcript, source, speech_info = resolve_prompt(text, audio)
        try:
            queries = parse_commands(transcript)
        except ValueError as error:
            raise gr.Error(str(error))
        progress(0.02, desc='Loading models (first run only)')
        model = engine('tiny')
        sam = tracker(model.device)
        folder = OUTPUT / (time.strftime('%Y%m%d_%H%M%S') + '_video_' + uuid.uuid4().hex[:6])
        path, report = annotate_video(
            video_path, folder, queries, model, sam, stride=int(stride), duration=float(seconds) or None,
            max_side=int(max_side), detect_every=int(detect_every), max_tracks=12, save_masks=False,
            speech=speech_info, progress=lambda f, m: progress(min(0.98, 0.05 + 0.9 * f), desc=m))
        archive = zip_folder(folder)
        lines = [f'#{t["track_id"]} {t["label"]}: visible in {t["visible_frames"]} of {report["processed_frames"]} '
                 f'frames' for t in report['tracks']] or ['No matching objects found.']
        if report['quantity_shortfalls']:
            lines.append(f'Fewer than requested: {report["quantity_shortfalls"]}')
        lines.append(f'Source {info["width"]}x{info["height"]} @ {info["fps"]:.0f} fps; processed '
                     f'{report["processed_frames"]} frames (1 of every {int(stride)}).')
        return (str(path), summary(transcript, source, queries, lines, time.perf_counter() - started, speech_info),
                str(archive))


HELP = """
### How to prompt
Type what to annotate, or leave the box empty and record your voice. Examples:

| Prompt | Meaning |
|---|---|
| `white fish` | every white / silver fish (works under blue or green underwater light) |
| `two white fish` | the two most confident white fish |
| `orange and yellow fish` | fish that are orange **or** yellow |
| `fish with both orange and white` | each fish must show **both** colours |
| `one orange fish and two yellow fish` | separate counts per colour |
| `the largest white fish`, `three leftmost fish` | position / size selection |
| `one white car and two dark cars` | several object types at once |

**Pipeline:** Whisper (speech -> text) -> prompt parser -> Grounding DINO (boxes) -> SAM 2.1 (masks) ->
colour check (white-balanced HSV + scene-relative brightness/saturation + CLIP) -> SAM 2.1 video memory for tracking.

**Downloads** contain the annotated image/video plus COCO JSON (RLE masks), YOLO segmentation labels,
per-object PNG masks and a JSON report.

Videos on a CPU are slow (several seconds per frame). Keep *seconds to process* small, or use a GPU.
"""


def build():
    images = [(ROOT / 'demo_images' / s['file'], s['suggested_prompts'][0]) for s in load_sources('demo_images')
              if (ROOT / 'demo_images' / s['file']).exists()]
    videos = [(ROOT / 'demo_videos' / s['file'], s['suggested_prompts'][0]) for s in load_sources('demo_videos')
              if (ROOT / 'demo_videos' / s['file']).exists()]
    audio_examples = sorted(str(p) for p in (ROOT / 'demo_audio').glob('*.wav'))
    with gr.Blocks(title='Voice Guided Annotator') as demo:
        gr.Markdown('# Text / voice guided image and video annotation\n'
                    'Grounding DINO + SAM 2.1 + CLIP + Whisper. Type a prompt, **or leave it empty and use the '
                    'microphone**.')
        with gr.Tab('Image'):
            with gr.Row():
                with gr.Column():
                    image_in = gr.Image(type='filepath', label='Image', height=360)
                    text_in = gr.Textbox(label='Prompt (typed text is used first)',
                                         placeholder='e.g. white fish   |   two orange fish   |   one white car')
                    audio_in = gr.Audio(sources=['microphone', 'upload'], type='filepath',
                                        label='...or speak the prompt (used when the box is empty or holds a number)')
                    with gr.Accordion('Settings', open=False):
                        detector = gr.Radio(['tiny', 'base'], value='tiny', label='Grounding DINO size (base = more '
                                            'accurate, slower, extra download)')
                        box_threshold = gr.Slider(0.1, 0.6, value=0.25, step=0.01, label='Detection threshold')
                        color_ratio = gr.Slider(0.05, 0.6, value=0.25, step=0.01,
                                                label='Colour fraction needed (pixel test)')
                    run_image = gr.Button('Annotate image', variant='primary')
                with gr.Column():
                    image_out = gr.Image(label='Annotated', height=420)
                    image_info = gr.Markdown()
                    image_zip = gr.File(label='Annotations (COCO + YOLO + masks)')
            if images:
                gr.Examples([[str(p), t] for p, t in images], inputs=[image_in, text_in], label='Demo images')
            if audio_examples:
                gr.Examples([[a] for a in audio_examples], inputs=[audio_in], label='Demo voice prompts')
            run_image.click(annotate_image, [image_in, text_in, audio_in, detector, box_threshold, color_ratio],
                            [image_out, image_info, image_zip])
            text_in.submit(annotate_image, [image_in, text_in, audio_in, detector, box_threshold, color_ratio],
                           [image_out, image_info, image_zip])
        with gr.Tab('Video'):
            with gr.Row():
                with gr.Column():
                    video_in = gr.Video(label='Video', height=320)
                    vtext_in = gr.Textbox(label='Prompt (typed text is used first)',
                                          placeholder='e.g. white fish   |   two cars')
                    vaudio_in = gr.Audio(sources=['microphone', 'upload'], type='filepath',
                                         label='...or speak the prompt')
                    with gr.Row():
                        seconds = gr.Slider(1, 30, value=3, step=0.5, label='Seconds to process')
                        stride = gr.Slider(1, 10, value=3, step=1, label='Use every Nth frame')
                    with gr.Accordion('Settings', open=False):
                        max_side = gr.Slider(320, 1280, value=640, step=32, label='Working resolution (longest side)')
                        detect_every = gr.Slider(1, 30, value=8, step=1,
                                                 label='Re-detect every N processed frames (new objects, drift)')
                    run_video = gr.Button('Annotate video', variant='primary')
                with gr.Column():
                    video_out = gr.Video(label='Annotated video')
                    video_info = gr.Markdown()
                    video_zip = gr.File(label='Annotations (COCO with track IDs, YOLO, JSON)')
            if videos:
                gr.Examples([[str(p), t] for p, t in videos], inputs=[video_in, vtext_in], label='Demo videos')
            run_video.click(annotate_video_ui, [video_in, vtext_in, vaudio_in, seconds, stride, max_side, detect_every],
                            [video_out, video_info, video_zip])
        with gr.Tab('Help'):
            gr.Markdown(HELP)
    return demo


def main():
    parser = argparse.ArgumentParser(description='Web interface for the annotator.')
    parser.add_argument('--host', default='0.0.0.0' if ON_SPACES else '127.0.0.1')
    parser.add_argument('--port', type=int, default=int(os.environ.get('PORT', 7860)))
    parser.add_argument('--share', action='store_true', help='Create a temporary public gradio.live link.')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    build().queue(default_concurrency_limit=1).launch(server_name=args.host, server_port=args.port,
                                                     share=args.share, allowed_paths=[str(ROOT)])


if __name__ == '__main__':
    main()
