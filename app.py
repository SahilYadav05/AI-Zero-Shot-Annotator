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


def annotate_video_ui(video_path, text, audio, seconds, stride, max_side, detect_every, self_correct=True,
                      progress=gr.Progress()):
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
        settings = dict(stride=int(stride), duration=float(seconds) or None, max_side=int(max_side),
                        detect_every=int(detect_every), max_tracks=40 if self_correct else 12, save_masks=False,
                        speech=speech_info, progress=lambda f, m: progress(min(0.9, 0.05 + 0.85 * f), desc=m))
        from btp_voice.species import species_of
        if self_correct or any(species_of(q) for q in queries):      # species names need the track-level check
            from btp_voice.selfcorrect import annotate_video_corrected
            path, report = annotate_video_corrected(video_path, folder, queries, model, sam, **settings)
        else:
            path, report = annotate_video(video_path, folder, queries, model, sam, **settings)
        archive = zip_folder(folder)
        lines = [f'#{t["track_id"]} {t["label"]}: visible in {t["visible_frames"]} of {report["processed_frames"]} '
                 f'frames' for t in report['tracks']] or ['No matching objects found.']
        fixes = report.get('self_correction', {}).get('summary')
        if fixes:
            lines.append('Self-correction: ' + ', '.join(f'{k.replace("_", " ")} {v}' for k, v in fixes.items()))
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
| `clownfish`, `two yellow tangs`, `nurse shark` | a species (video tab; uses self-correction automatically) |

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
                    self_correct = gr.Checkbox(value=True, label='Self-correct (two passes: fixes missed frames, '
                                                                 'ID switches and false objects; slower)')
                    run_video = gr.Button('Annotate video', variant='primary')
                with gr.Column():
                    video_out = gr.Video(label='Annotated video')
                    video_info = gr.Markdown()
                    video_zip = gr.File(label='Annotations (COCO with track IDs, YOLO, JSON)')
            if videos:
                gr.Examples([[str(p), t] for p, t in videos], inputs=[video_in, vtext_in], label='Demo videos')
            run_video.click(annotate_video_ui, [video_in, vtext_in, vaudio_in, seconds, stride, max_side, detect_every,
                                                self_correct], [video_out, video_info, video_zip])
        with gr.Tab('Ground truth'):
            build_ground_truth_tab()
        with gr.Tab('Help'):
            gr.Markdown(HELP)
    return demo


# ====================================================================== ground-truth correction
EVAL_ROOT = ROOT / 'data' / 'eval'
STUDY_ROOT = ROOT / 'data' / 'effort_study'      # annotation-effort study clips (docs/EFFORT_STUDY.md)
GT_HELP = """Correct the pre-labels of an evaluation clip. **Every visible object of the clip's kind must be labelled
in every listed frame**, even partly hidden ones. Click an object to select it. To add a missed object (or redraw the
selected one), switch the mode to *Draw*, click inside the object (green points) and, if the mask spills over, click
on the wrong area in *Draw: remove* mode (red points), then save the drawing. Fill species and colour words in the
table (colours a person would use, comma separated) and press *Apply table*. Use *Save as verified* only when the
clip is fully checked: the evaluation script scores verified clips only."""


def _gt_view(gt, index, selected, points, pending):
    from btp_voice.labeling import frame_image, render
    frame = gt['frames'][index]
    image = frame_image(ROOT / gt['video'], frame['source_frame'], gt['size'])
    info = (f"Frame {index + 1}/{len(gt['frames'])} (source frame {frame['source_frame']}) | "
            f"{len(frame['objects'])} objects | selected: {'#' + str(selected) if selected else 'none'}")
    return render(image, gt, index, selected, pending, points), info


def _count(gt, action):
    if gt is not None and '_session' in gt:
        actions = gt['_session']['actions']
        actions[action] = actions.get(action, 0) + 1


def build_ground_truth_tab():
    from btp_voice import labeling as L
    from btp_voice.evaluation import load_groundtruth, save_groundtruth
    gr.Markdown(GT_HELP)
    gt_state, sel_state, pts_state, pend_state = gr.State(None), gr.State(None), gr.State([]), gr.State(None)
    with gr.Row():
        clip = gr.Dropdown(choices=L.list_clips(EVAL_ROOT) + L.list_clips(STUDY_ROOT), label='Clip', scale=3)
        refresh = gr.Button('Refresh list', scale=1)
        load = gr.Button('Load', variant='primary', scale=1)
    with gr.Row():
        with gr.Column(scale=3):
            canvas = gr.Image(type='pil', label='Click to select or draw', interactive=False, height=520)
            with gr.Row():
                prev_btn = gr.Button('< Previous frame')
                frame = gr.Slider(0, 1, value=0, step=1, label='Frame')
                next_btn = gr.Button('Next frame >')
            info = gr.Markdown()
        with gr.Column(scale=2):
            mode = gr.Radio(['Select', 'Draw: add', 'Draw: remove'], value='Select', label='Click mode')
            with gr.Row():
                save_new = gr.Button('Save drawing as new object')
                save_sel = gr.Button('Save drawing as selected mask')
                clear = gr.Button('Clear drawing')
            with gr.Row():
                new_id = gr.Number(label='New ID for selected', precision=0)
                scope = gr.Radio(['this frame', 'this and later frames', 'all frames'], value='this and later frames',
                                 label='Apply ID change to')
            with gr.Row():
                change = gr.Button('Change ID')
                delete_one = gr.Button('Delete object (this frame)')
                delete_all = gr.Button('Delete track (all frames)', variant='stop')
            table = gr.Dataframe(headers=['id', 'category', 'species', 'colors', 'frames'],
                                 datatype=['number', 'str', 'str', 'str', 'number'], interactive=True,
                                 label='Tracks (edit category / species / colors, then Apply table)')
            apply = gr.Button('Apply table')
            with gr.Row():
                save_draft = gr.Button('Save draft')
                save_ok = gr.Button('Save as verified', variant='primary')
            status = gr.Markdown()

    def show(gt, index, selected, points, pending, message=''):
        if gt is None:
            return None, 'Load a clip first.', None, message
        image, text = _gt_view(gt, int(index), selected, points, pending)
        return image, text, L.track_rows(gt), message

    outputs = [canvas, info, table, status]

    def do_load(path):
        if not path:
            raise gr.Error('Choose a clip.')
        gt = load_groundtruth(path)
        gt['_session'] = {'started': time.time(), 'actions': {}}      # annotation-effort study (saved with the clip)
        last = len(gt['frames']) - 1
        return (gt, None, [], None, gr.update(maximum=max(1, last), value=0),
                *show(gt, 0, None, [], None, f"Loaded {gt['name']} ({gt.get('status', 'draft')})."))

    load.click(do_load, [clip], [gt_state, sel_state, pts_state, pend_state, frame, *outputs])
    refresh.click(lambda: gr.update(choices=L.list_clips(EVAL_ROOT) + L.list_clips(STUDY_ROOT)), None, [clip])

    def go(gt, index, step):
        if gt is None:
            raise gr.Error('Load a clip first.')
        index = min(max(0, int(index) + step), len(gt['frames']) - 1)
        return (index, None, [], None, *show(gt, index, None, [], None))

    frame_outputs = [frame, sel_state, pts_state, pend_state, *outputs]
    prev_btn.click(lambda g, i: go(g, i, -1), [gt_state, frame], frame_outputs)
    next_btn.click(lambda g, i: go(g, i, 1), [gt_state, frame], frame_outputs)
    frame.release(lambda g, i: go(g, i, 0), [gt_state, frame], frame_outputs)

    def click(gt, index, selected, points, mode_value, evt: gr.SelectData):
        if gt is None:
            raise gr.Error('Load a clip first.')
        x, y = evt.index
        index = int(index)
        if mode_value == 'Select':
            selected = L.object_at(gt, index, x, y)
            return (selected, points, None, *show(gt, index, selected, points, None))
        points = points + [(x, y, mode_value == 'Draw: add')]
        _count(gt, 'draw_click')
        with _lock:
            from btp_voice.labeling import frame_image
            image = frame_image(ROOT / gt['video'], gt['frames'][index]['source_frame'], gt['size'])
            pending = engine('tiny').segment_points(image, points)
        return (selected, points, pending, *show(gt, index, selected, points, pending,
                                                 f'Drawing with {len(points)} point(s). Save it or add points.'))

    canvas.select(click, [gt_state, frame, sel_state, pts_state, mode], [sel_state, pts_state, pend_state, *outputs])

    def store(gt, index, selected, pending, as_new):
        if pending is None or not pending.any():
            raise gr.Error('Draw an object first (Draw mode, click inside it).')
        _count(gt, 'new_object' if as_new else 'redraw_mask')
        if as_new:
            tid = L.next_id(gt)
            category = gt.get('prompts', ['object'])[0].split()[-1] if gt.get('prompts') else 'object'
            L.set_mask(gt, int(index), tid, pending, category=category)
            message = f'Added object #{tid}. Set its ID with Change ID if it is an existing track.'
        else:
            if selected is None:
                raise gr.Error('Select the object whose mask to replace first.')
            tid = selected
            L.set_mask(gt, int(index), tid, pending)
            message = f'Replaced the mask of #{tid}.'
        return (gt, tid, [], None, *show(gt, index, tid, [], None, message))

    edit_outputs = [gt_state, sel_state, pts_state, pend_state, *outputs]
    save_new.click(lambda g, i, s, p: store(g, i, s, p, True), [gt_state, frame, sel_state, pend_state], edit_outputs)
    save_sel.click(lambda g, i, s, p: store(g, i, s, p, False), [gt_state, frame, sel_state, pend_state], edit_outputs)
    clear.click(lambda g, i, s: (g, s, [], None, *show(g, i, s, [], None, 'Drawing cleared.')),
                [gt_state, frame, sel_state], edit_outputs)

    def change_id(gt, index, selected, value, scope_value):
        if selected is None or value in (None, ''):
            raise gr.Error('Select an object and type the new ID.')
        where = {'this frame': 'this', 'this and later frames': 'forward', 'all frames': 'all'}[scope_value]
        _count(gt, 'change_id')
        L.relabel(gt, int(index), selected, int(value), where)
        return (gt, int(value), [], None, *show(gt, index, int(value), [], None,
                                                f'#{selected} is now #{int(value)} ({scope_value}).'))

    change.click(change_id, [gt_state, frame, sel_state, new_id, scope], edit_outputs)

    def remove(gt, index, selected, everywhere):
        if selected is None:
            raise gr.Error('Select an object first.')
        _count(gt, 'delete_track' if everywhere else 'delete_object')
        if everywhere:
            L.delete_track(gt, selected)
        else:
            L.delete_object(gt, int(index), selected)
        return (gt, None, [], None, *show(gt, index, None, [], None,
                                          f"Deleted #{selected}{' in all frames' if everywhere else ''}."))

    delete_one.click(lambda g, i, s: remove(g, i, s, False), [gt_state, frame, sel_state], edit_outputs)
    delete_all.click(lambda g, i, s: remove(g, i, s, True), [gt_state, frame, sel_state], edit_outputs)

    def apply_table(gt, index, selected, rows):
        if gt is None:
            raise gr.Error('Load a clip first.')
        problems = L.apply_track_rows(gt, rows.values.tolist() if hasattr(rows, 'values') else rows)
        _count(gt, 'table_edit')
        return (gt, selected, [], None, *show(gt, index, selected, [], None,
                                              'Table applied.' + (' ' + ' '.join(problems) if problems else '')))

    apply.click(apply_table, [gt_state, frame, sel_state, table], edit_outputs)

    def save(gt, verified):
        if gt is None:
            raise gr.Error('Load a clip first.')
        if verified:
            missing = [str(t) for t, track in gt['tracks'].items() if not track.get('category')]
            if missing:
                raise gr.Error(f'Tracks without a category: {", ".join(missing)}')
            gt['status'] = 'verified'
        session = gt.get('_session')
        if session:      # time since load (or the previous save) and the actions in between
            now = time.time()
            gt.setdefault('effort', []).append({'seconds': round(now - session['started'], 1),
                                                'actions': dict(session['actions']),
                                                'saved_as': gt.get('status', 'draft'),
                                                'at': time.strftime('%Y-%m-%d %H:%M:%S')})
            gt['_session'] = {'started': now, 'actions': {}}
        path = save_groundtruth(gt, gt['_path'])
        total = sum(e['seconds'] for e in gt.get('effort', []))
        return f"Saved {path.parent.name} as {gt.get('status', 'draft')} (time on this clip so far: {total / 60:.1f} min)."

    save_draft.click(lambda g: save(g, False), [gt_state], [status])
    save_ok.click(lambda g: save(g, True), [gt_state], [status])


def main():
    parser = argparse.ArgumentParser(description='Web interface for the annotator.')
    parser.add_argument('--host', default='0.0.0.0' if ON_SPACES else '127.0.0.1')
    parser.add_argument('--port', type=int, default=int(os.environ.get('PORT', 7860)))
    parser.add_argument('--share', action='store_true', help='Create a temporary public gradio.live link.')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # Serve only results and demo media - never the whole project (models, .venv, settings) over --share.
    served = [OUTPUT] + [ROOT / name for name in ('demo_images', 'demo_videos', 'demo_audio')]
    build().queue(default_concurrency_limit=1).launch(server_name=args.host, server_port=args.port,
                                                     share=args.share,
                                                     allowed_paths=[str(p) for p in served if p.is_dir()])


if __name__ == '__main__':
    main()
