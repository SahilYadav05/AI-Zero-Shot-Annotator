"""Video annotation and tracking from typed or spoken prompts.

Quick start:
    python video_annotator.py --video demo_videos/white_seabream_underwater.mp4
        -> type a prompt such as  white fish   (text, the default)
        -> or type  1             (speak the prompt with the microphone)

Fast CPU preview:  add  --duration 3 --stride 3 --max-side 640
"""
from pathlib import Path
import argparse
import math
import sys
import time
import uuid

from btp_voice.cli_common import ROOT, HUB, configure_runtime, open_file

configure_runtime()


def add_video_arguments(result):
    from voice_annotator import add_detection_arguments, add_speech_arguments
    result.add_argument('--video', type=Path, required=True)
    source = result.add_mutually_exclusive_group()
    source.add_argument('--text', help='Run this prompt once and exit (no interactive questions).')
    source.add_argument('--audio', type=Path, help='Transcribe this audio file as the prompt and exit.')
    source.add_argument('--voice', action='store_true', help='Use the microphone for the prompt.')
    add_speech_arguments(result)
    add_detection_arguments(result)
    result.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    result.add_argument('--offline', action='store_true', help='Never download; use only cached models.')
    result.add_argument('--open', action='store_true', help='Open annotated.mp4 when finished.')
    result.add_argument('--output', type=Path, default=ROOT / 'outputs' / 'videos')
    result.add_argument('--start', type=float, default=0., help='Start time in seconds.')
    result.add_argument('--duration', type=float, help='Seconds of video to process (default: all).')
    result.add_argument('--max-frames', type=int, help='Stop after this many processed frames.')
    result.add_argument('--stride', type=int, default=1, help='Process every Nth frame (2-3 = faster on CPU).')
    result.add_argument('--max-side', type=int, default=960, help='Resize frames so the longest side is this.')
    result.add_argument('--detect-every', type=int, default=10,
                        help='Run detection (new objects + drift correction) every N processed frames.')
    result.add_argument('--max-tracks', type=int, default=20, help='Maximum object identities per run.')
    result.add_argument('--tracker', choices=['sam2', 'detect'], default='sam2',
                        help='sam2: SAM 2.1 video memory (default). detect: detection on every frame + IoU matching.')
    result.add_argument('--memory-frames', type=int, default=None,
                        help='SAM 2 memory frames per object (default 4 on CPU, 16 on GPU).')
    result.add_argument('--no-mask-files', action='store_true', help='Skip per-frame mask PNGs (RLE is kept).')
    result.add_argument('--no-frames', action='store_true', help='Skip extracted JPG frames.')


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument('--debug', action='store_true', help='Show full tracebacks on errors.')
    add_video_arguments(result)
    return result


def validate(args):
    from btp_voice.video import inspect_video
    if not args.video.is_file():
        raise ValueError(f'Video not found: {args.video}')
    if args.audio and not args.audio.is_file():
        raise ValueError(f'Audio not found: {args.audio}')
    if args.stride < 1 or args.detect_every < 1 or not 1 <= args.max_tracks <= 500 or args.max_side < 64:
        raise ValueError('--stride/--detect-every must be >= 1, --max-tracks 1..500, --max-side >= 64.')
    if not math.isfinite(args.start) or args.start < 0:
        raise ValueError('--start must be a non-negative number.')
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        raise ValueError('--duration must be positive.')
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError('--max-frames must be positive.')
    for name in ['box_threshold', 'text_threshold', 'color_ratio', 'nms_threshold']:
        if not 0 <= getattr(args, name) <= 1:
            raise ValueError(f'--{name.replace("_", "-")} must be between 0 and 1.')
    return inspect_video(args.video, args.start)


def run(args):
    from btp_voice.annotation import Annotator
    from btp_voice.video import SamVideoTracker, annotate_video
    from btp_voice.prompts import parse_commands, describe
    from voice_annotator import get_prompt
    info = validate(args)
    if args.text is not None:
        parse_commands(args.text)
    span = (args.duration or info['duration'] - args.start) / max(1, args.stride) * info['fps']
    print(f'\nVIDEO ANNOTATOR - {args.video.name}: {info["width"]}x{info["height"]}, {info["fps"]:.1f} fps, '
          f'{info["duration"]:.1f}s  (~{span:.0f} frames to process)')
    once = args.text is not None or args.audio is not None
    engine = tracker = None
    speech_holder, first = {}, True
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
                print('[video] Grounding DINO discovery -> colour check -> SAM 2.1 video memory tracking')
                engine = Annotator(HUB, args.device, args.offline, args.detector, args.segmenter,
                                   clip=None if args.no_clip else 'base')
                if args.tracker == 'sam2':
                    tracker = SamVideoTracker(HUB, engine.device, args.offline, args.segmenter, args.memory_frames)
            name = time.strftime('%Y%m%d_%H%M%S') + '_' + args.video.stem[:40] + '_' + uuid.uuid4().hex[:4]
            path, report = annotate_video(
                args.video, args.output / name, queries, engine, tracker, stride=args.stride, start=args.start,
                duration=args.duration, max_frames=args.max_frames, max_side=args.max_side,
                detect_every=args.detect_every, max_tracks=args.max_tracks, save_masks=not args.no_mask_files,
                save_frames=not args.no_frames, speech=speech_info,
                detection_options={k: getattr(args, k) for k in
                                   ['box_threshold', 'text_threshold', 'color_ratio', 'nms_threshold', 'max_objects']})
            print(f'[DONE] {report["processed_frames"]} frames, {len(report["tracks"])} tracked object(s), '
                  f'{report["elapsed_seconds"]:.0f}s')
            for track in report['tracks']:
                print(f'   #{track["track_id"]} {track["label"]}: visible in {track["visible_frames"]} frames')
            if report['quantity_shortfalls']:
                print(f'[select] Fewer objects than requested: {report["quantity_shortfalls"]}')
            if not report['tracks']:
                print('No matching objects found. Try the plain object name or --box-threshold 0.2.')
            print(f'[video] {path.resolve()}\n[annotations] {path.parent.resolve()}  (COCO, YOLO, masks, JSON)')
            if args.open:
                open_file(path)
            if once:
                return 0
            print('\nAnother prompt for the same video, or q to quit.')
        except ValueError as error:
            if once:
                raise
            print(f'[retry] {error}')


def main(argv=None):
    args = parser().parse_args(argv)
    configure_runtime(args.offline)
    try:
        return run(args)
    except KeyboardInterrupt:
        print('\nStopped.')
        return 130
    except Exception as error:
        if args.debug:
            raise
        print(f'\nERROR: {error}\nAdd --debug for a full traceback.', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
