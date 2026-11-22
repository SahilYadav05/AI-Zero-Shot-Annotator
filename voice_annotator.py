"""Image annotation from typed or spoken prompts, plus microphone tools.

Quick start:
    python voice_annotator.py demo --image demo_images/white_seabream.jpg
        -> type a prompt such as  white fish   (text, the default)
        -> or type  1             (speak the prompt with the microphone)

Other commands: doctor (check setup/microphones), prepare (download models), listen (test speech only),
video (same as video_annotator.py). Run with -h for every option.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import sys
import time
import uuid

from btp_voice.cli_common import (ROOT, HUB, WHISPER, configure_runtime, ask_prompt, review_transcript,
                                  open_file)

configure_runtime()


def add_detection_arguments(parser):
    parser.add_argument('--detector', default='tiny', help='Grounding DINO size: tiny (fast) or base (more accurate).')
    parser.add_argument('--segmenter', default='tiny', help='SAM 2.1 size: tiny, small, base or large.')
    parser.add_argument('--no-clip', action='store_true', help='Disable the CLIP colour verifier (faster, less robust).')
    parser.add_argument('--box-threshold', type=float, default=.25)
    parser.add_argument('--text-threshold', type=float, default=.20)
    parser.add_argument('--color-ratio', type=float, default=.25,
                        help='Minimum fraction of an object that must show the requested colour.')
    parser.add_argument('--nms-threshold', type=float, default=.65)
    parser.add_argument('--max-objects', type=int, default=80)


def add_speech_arguments(parser):
    parser.add_argument('--seconds', type=float, default=6., help='Microphone recording length (1-30 s).')
    parser.add_argument('--mic', type=int, help='Input device index from the doctor command.')
    parser.add_argument('--speech-model', default='small.en', help='Faster-Whisper model (base.en is lighter).')
    parser.add_argument('--vocabulary', default='', help='Extra object names to guide speech recognition.')
    parser.add_argument('--yes', action='store_true', help='Do not ask to confirm the voice transcript.')


def parser():
    from video_annotator import add_video_arguments
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument('--debug', action='store_true', help='Show full tracebacks on errors.')
    commands = result.add_subparsers(dest='command', required=True)
    commands.add_parser('doctor', help='Check packages, compute device, models and microphones.')
    prepare = commands.add_parser('prepare', help='Download every model once so later runs work offline.')
    prepare.add_argument('--speech-model', default='small.en')
    prepare.add_argument('--detector', default='tiny')
    prepare.add_argument('--segmenter', default='tiny')
    demo = commands.add_parser('demo', help='Annotate an image (typed text by default, 1 = voice).')
    demo.add_argument('--image', type=Path, required=True)
    source = demo.add_mutually_exclusive_group()
    source.add_argument('--text', help='Run this prompt once and exit (no interactive questions).')
    source.add_argument('--audio', type=Path, help='Transcribe this audio file as the prompt and exit.')
    source.add_argument('--voice', action='store_true', help='Use the microphone for every prompt.')
    demo.add_argument('--repeat', action='store_true', help=argparse.SUPPRESS)   # interactive mode always repeats
    add_speech_arguments(demo)
    add_detection_arguments(demo)
    demo.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    demo.add_argument('--offline', action='store_true', help='Never download; use only cached models.')
    demo.add_argument('--open', action='store_true', help='Open the annotated image after each result.')
    demo.add_argument('--output', type=Path, default=ROOT / 'outputs')
    legacy_video = commands.add_parser('video', help='Same as video_annotator.py.')
    add_video_arguments(legacy_video)
    listen = commands.add_parser('listen', help='Test microphone + transcription without the vision models.')
    listen.add_argument('--audio', type=Path)
    listen.add_argument('--playback', action='store_true', help='Play back the recording.')
    listen.add_argument('--offline', action='store_true')
    add_speech_arguments(listen)
    return result


def listen(args):
    from btp_voice.speech import SpeechInput, record_audio
    from btp_voice.prompts import parse_commands, describe
    speech = SpeechInput(args.speech_model, WHISPER, args.offline, args.vocabulary)
    audio = args.audio
    if audio is None:
        input('Press ENTER, then speak a command such as "two white fish": ')
        stamp = time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]
        audio = record_audio(ROOT / 'outputs' / 'recordings' / f'{stamp}.wav', args.seconds, args.mic)
    if args.playback:
        import sounddevice as sd
        import soundfile as sf
        samples, rate = sf.read(str(audio), dtype='float32')
        print('[microphone] Playing the recording...')
        sd.play(samples, rate)
        sd.wait()
    transcript = speech.transcribe(audio)
    print(f'[speech] Heard: "{transcript}"')
    for suggestion in speech.last_result.get('suggestions', []):
        print(f'[speech] Possible intended command: "{suggestion}"')
    try:
        for line in describe(parse_commands(transcript)):
            print('[parsed] ' + line)
    except ValueError as error:
        print(f'[parsed] {error}')
    print('[speech] ' + json.dumps({k: v for k, v in speech.last_result.items() if k != 'source'}))
    return 0


def doctor():
    print(f'Python {sys.version.split()[0]} at {sys.executable}')
    missing = []
    for name in ['torch', 'torchvision', 'transformers', 'faster_whisper', 'sounddevice', 'soundfile', 'PIL',
                 'numpy', 'cv2', 'scipy', 'gradio']:
        present = importlib.util.find_spec(name) is not None
        print(f'  {name:16} {"OK" if present else "MISSING"}')
        if not present and name != 'gradio':
            missing.append(name)
    if missing:
        print('Install the requirements first:  pip install -r requirements.txt')
        return 1
    import shutil
    import torch
    print(f'PyTorch {torch.__version__}; CUDA available: {torch.cuda.is_available()}'
          + (f' ({torch.cuda.get_device_name(0)})' if torch.cuda.is_available() else ''))
    from btp_voice.video import ffmpeg_exe
    exe = ffmpeg_exe()
    print(f'FFmpeg: {exe or "not found - pip install imageio-ffmpeg (videos fall back to OpenCV mp4v)"}')
    print('Models in .models/:')
    for folder in sorted(HUB.glob('*')) + sorted(WHISPER.glob('*')):
        size = sum(f.stat().st_size for f in folder.rglob('*') if f.is_file()) / 1e6
        print(f'  {folder.name:45} {size:7.0f} MB')
    try:
        import sounddevice as sd
        inputs = [(i, d) for i, d in enumerate(sd.query_devices()) if d['max_input_channels'] > 0]
        print('Microphones (use --mic INDEX if the default is wrong):')
        for index, device in inputs:
            print(f'  {index:2d}: {device["name"]}')
        if not inputs:
            print('  none found - typed prompts still work.')
    except Exception as error:
        print(f'Microphone check unavailable ({error}). Typed prompts still work.')
    return 0


def prepare(args):
    from btp_voice.annotation import Annotator
    from btp_voice.speech import whisper_path
    Annotator(HUB, device='cpu', detector=args.detector, segmenter=args.segmenter)
    whisper_path(args.speech_model, WHISPER)
    print('\nAll models are in .models/ - later runs work offline.')
    return 0


def get_prompt(args, speech_holder, first):
    """Return (transcript, speech_info) or (None, None) to quit. Text by default; a number = microphone."""
    from btp_voice.speech import SpeechInput, record_audio

    def speech():
        if speech_holder.get('engine') is None:
            speech_holder['engine'] = SpeechInput(args.speech_model, WHISPER, args.offline, args.vocabulary)
        return speech_holder['engine']

    if args.text is not None:
        return args.text, None
    if args.audio is not None:
        engine = speech()
        text = engine.transcribe(args.audio)
        print(f'[speech] Heard: "{text}"')
        return text, engine.last_result
    while True:
        if args.voice:
            answer = input('\nPress ENTER to record (q = quit) > ').strip().lower()
            kind = 'quit' if answer in ('q', 'quit', 'exit') else 'voice'
        else:
            kind, value = ask_prompt(first)
            first = False
            if kind == 'text':
                return value, None
        if kind == 'quit':
            return None, None
        engine = speech()
        stamp = time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]
        try:
            path = record_audio(args.output / 'recordings' / f'{stamp}.wav', args.seconds, args.mic)
            print('[speech] Transcribing...', flush=True)
            text = engine.transcribe(path)
        except (RuntimeError, ValueError, OSError) as error:
            print(f'[voice] {error}')
            continue
        print(f'[speech] Heard: "{text}"')
        if not args.yes:
            text = review_transcript(text, engine)
            if text is None:
                continue
        return text, engine.last_result


def demo(args):
    from dataclasses import asdict
    from btp_voice.annotation import Annotator, annotate_requests, combined_query
    from btp_voice.prompts import parse_commands, describe
    from btp_voice.exports import export_result
    if not args.image.is_file():
        raise ValueError(f'Image not found: {args.image}')
    if args.audio and not args.audio.is_file():
        raise ValueError(f'Audio not found: {args.audio}')
    for name in ['box_threshold', 'text_threshold', 'color_ratio', 'nms_threshold']:
        if not 0 <= getattr(args, name) <= 1:
            raise ValueError(f'--{name.replace("_", "-")} must be between 0 and 1.')
    if args.text is not None:
        parse_commands(args.text)          # fail fast before loading models
    print('\nTEXT / VOICE GUIDED ANNOTATOR\n'
          'prompt -> Grounding DINO boxes -> SAM 2.1 masks -> colour check (CLIP + white-balanced HSV) -> exports')
    print(f'Image: {args.image}')
    once = args.text is not None or args.audio is not None
    engine, speech_holder, first, cache = None, {}, True, {}
    while True:
        try:
            transcript, speech_info = get_prompt(args, speech_holder, first)
            first = False
            if transcript is None:
                return 0
            queries = parse_commands(transcript)
            for line in describe(queries):
                print('[prompt] ' + line)
            if engine is None:
                engine = Annotator(HUB, args.device, args.offline, args.detector, args.segmenter,
                                   clip=None if args.no_clip else 'base')
            started = time.perf_counter()
            image, instances, metrics = annotate_requests(
                engine, args.image, queries, box_threshold=args.box_threshold, text_threshold=args.text_threshold,
                color_ratio=args.color_ratio, nms_threshold=args.nms_threshold, max_objects=args.max_objects,
                cache=cache)
            metrics['parsed_requests'] = [asdict(q) for q in queries]
            metrics['speech'] = speech_info
            metrics['total_seconds'] = round(time.perf_counter() - started, 2)
            query = combined_query(queries, transcript)
            run = time.strftime('%Y%m%d_%H%M%S') + '_' + query.label.replace(' ', '_')[:60] + '_' + uuid.uuid4().hex[:4]
            preview = export_result(args.output / run, image, instances, query, metrics, args.image, queries)
            print(f'\n[DONE] {len(instances)} object(s) for "{query.label}" in {metrics["total_seconds"]:.1f}s')
            for request in metrics['requests']:
                note = f' (asked for {request["requested_quantity"]}, found fewer)' if request['quantity_shortfall'] else ''
                print(f'   {request["label"]}: {request["accepted_instances"]} accepted, '
                      f'{request["rejected_color"]} rejected by colour{note}')
            print(f'[preview] {preview.resolve()}\n[labels]  {preview.parent.resolve()}  (COCO, YOLO, masks)')
            if not instances:
                print('No matches. Try the plain object name (e.g. "fish"), or lower --box-threshold to 0.2.')
            if args.open:
                open_file(preview)
            if once:
                return 0
        except ValueError as error:
            if once:
                raise
            print(f'[retry] {error}')


def main(argv=None):
    args = parser().parse_args(argv)
    configure_runtime(getattr(args, 'offline', False))
    try:
        if args.command == 'video':
            from video_annotator import run as run_video
            return run_video(args)
        return {'doctor': lambda: doctor(), 'prepare': lambda: prepare(args), 'listen': lambda: listen(args),
                'demo': lambda: demo(args)}[args.command]()
    except KeyboardInterrupt:
        print('\nStopped.')
        return 130
    except Exception as error:
        if args.debug:
            raise
        print(f'\nERROR: {error}\nAdd --debug before the command for a full traceback.', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
