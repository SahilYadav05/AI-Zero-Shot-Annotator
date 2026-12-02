"""Create draft ground truth for our own evaluation clips by pre-annotating them with the tool.

    python scripts/make_drafts.py                  # all clips below that have no ground truth yet
    python scripts/make_drafts.py --force koi_red_white

Each draft lands in data/eval/<clip>/groundtruth.json with status "draft". Correct it in the web app's
Ground truth tab and save it as verified; only then does scripts/evaluate.py use it.

The pre-annotation prompt is deliberately broad ("fish", not "red fish") so every object gets a pre-label.
Colour words are left empty on purpose: a person fills them in, so the colour scores are not biased
towards the tool's own colour decisions. Species names come from the clip sources and must be checked.
"""
from pathlib import Path
import argparse
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from btp_voice.cli_common import configure_runtime, HUB  # noqa: E402

configure_runtime(offline=True)

from btp_voice.evaluation import draft_from_run, save_groundtruth  # noqa: E402

# name, video, pre-annotation prompt, species (to check), prompts to evaluate later
CLIPS = [
    ('koi_red_white', 'demo_videos/koi_red_white_aquarium.mp4', 'fish', 'koi',
     ['fish', 'red fish', 'white fish', 'two fish']),
    ('koi_orange_white', 'demo_videos/koi_orange_white_pond.mp4', 'fish', 'koi',
     ['fish', 'orange fish', 'white fish']),
    ('white_seabream', 'demo_videos/white_seabream_underwater.mp4', 'fish', 'white seabream',
     ['fish', 'white fish']),
    ('yellow_school', 'demo_videos/yellow_butterflyfish_school.mp4', 'fish', 'butterflyfish',
     ['fish', 'yellow fish', 'three leftmost fish']),
    ('silver_batfish', 'demo_videos/aquarium_silver_fish.mp4', 'fish', 'batfish',
     ['fish', 'white fish', 'silver fish']),
    ('highway_cars', 'demo_videos/cars.mp4', 'car', '', ['car', 'white car', 'dark car']),
    ('zebras', 'demo_videos/zebras.mp4', 'zebra', 'plains zebra', ['zebra', 'two zebras']),
    ('hippos', 'data/eval/hippos/video.mp4', 'hippopotamus', 'common hippopotamus', ['hippopotamus']),
    ('bedroom', 'demo_videos/bedroom.mp4', 'person and bed', '', ['person', 'bed', 'one person and one white bed']),
]
SECONDS = 5.0
EVERY = 10          # label every 10th source frame: ~15 frames per 5 s clip at 30 fps


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('clips', nargs='*', help='Only these clip names.')
    parser.add_argument('--force', action='store_true', help='Overwrite existing ground truth (careful!).')
    args = parser.parse_args()
    from btp_voice.annotation import Annotator
    from btp_voice.prompts import parse_commands
    from btp_voice.video import SamVideoTracker, annotate_video
    engine = tracker = None
    for name, video, prompt, species, eval_prompts in CLIPS:
        if args.clips and name not in args.clips:
            continue
        target = ROOT / 'data' / 'eval' / name / 'groundtruth.json'
        if target.exists() and not args.force:
            print(f'[draft] {name}: ground truth exists, skipping (use --force to overwrite)')
            continue
        if not (ROOT / video).exists():
            print(f'[draft] {name}: {video} missing - run scripts/download_demos.py --videos')
            continue
        if engine is None:
            engine = Annotator(HUB, 'auto', True, 'tiny', 'tiny')
            tracker = SamVideoTracker(HUB, engine.device, True, 'tiny')
        queries = parse_commands(prompt)
        run = ROOT / 'outputs' / 'drafts' / name
        shutil.rmtree(run, ignore_errors=True)
        print(f'\n[draft] {name}: pre-annotating "{prompt}"')
        annotate_video(ROOT / video, run, queries, engine, tracker, duration=SECONDS, max_side=960,
                       max_tracks=100, save_masks=False, save_frames=False,
                       detection_options={'max_objects': 150})
        data = draft_from_run(run, name, video, queries[0].object_name, every=EVERY)
        import json
        labels = {t['track_id']: t['label'] for t in json.loads((run / 'video.json').read_text())['tracks']}
        by_label = {q.label: q.object_name for q in queries}
        for tid, track in data['tracks'].items():
            track['category'] = by_label.get(labels.get(tid), track['category'])
            track['species'] = species if track['category'] == queries[0].object_name else ''
        data.update(prompts=eval_prompts, duration=SECONDS, pre_annotation_prompt=prompt)
        save_groundtruth(data, target)
        print(f"[draft] {name}: {len(data['frames'])} frames, {len(data['tracks'])} tracks -> {target}")


if __name__ == '__main__':
    main()
