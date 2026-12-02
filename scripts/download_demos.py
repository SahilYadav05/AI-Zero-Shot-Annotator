"""Re-create the demo images and videos (they are already included in the zip).

    python scripts/download_demos.py            # everything
    python scripts/download_demos.py --images   # images only
    python scripts/download_demos.py --videos   # videos only

Sources (licences are recorded in demo_images/sources.json and demo_videos/sources.json):
  * MUOT-3M underwater tracking dataset (Hugging Face, CC BY-NC-ND 4.0, non-commercial academic use;
    clips are shared as unmodified excerpts, i.e. only cut and re-encoded).
  * Roboflow "Aquarium" dataset (Hugging Face Francesco/aquarium-qlnqy, CC BY 4.0).
  * Grounded-SAM-2 example clips (GitHub, IDEA-Research) - the clips the original project used.
"""
from pathlib import Path
import argparse
import io
import json
import shutil
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MUOT = 'AhsanBB/MUOT_3M-A_3_Million_Frame_Underwater_Object_Tracking_Dataset'
MUOT_INFO = {'dataset': 'MUOT-3M (https://huggingface.co/datasets/' + MUOT + ')', 'license': 'CC BY-NC-ND 4.0'}
AQUARIUM = 'Francesco/aquarium-qlnqy'
AQUARIUM_INFO = {'dataset': 'Roboflow Aquarium (https://huggingface.co/datasets/' + AQUARIUM + ')',
                 'license': 'CC BY 4.0', 'author': 'Roboflow / Brad Dwyer'}
GSAM = 'https://raw.githubusercontent.com/IDEA-Research/Grounded-SAM-2/main/'
GSAM_INFO = {'dataset': 'Grounded-SAM-2 example assets (https://github.com/IDEA-Research/Grounded-SAM-2)',
             'license': 'Apache-2.0 repository'}

# name, source, reference, start, duration, suggested prompts, why it is useful
VIDEOS = [
    ('white_seabream_underwater.mp4', 'muot', 'test/Video_088/Video_088.mp4', 0, 10.4,
     ['fish', 'white fish', 'one white fish'], 'Pale fish under a strong green/blue underwater colour cast.'),
    ('koi_red_white_aquarium.mp4', 'muot', 'test/Video_080/Video_080.mp4', 0, 10,
     ['red fish', 'white fish', 'two fish', 'leftmost fish'], 'Two red-and-white koi in an aquarium.'),
    ('koi_orange_white_pond.mp4', 'muot', 'test/Video_112/Video_112.mp4', 0, 10,
     ['orange fish', 'white fish', 'orange fish and red container'], 'Orange/white koi and a darker koi.'),
    ('yellow_butterflyfish_school.mp4', 'muot', 'test/Video_067/Video_067.mp4', 0, 3.5,
     ['yellow fish', 'five yellow fish', 'three leftmost fish'], 'A school of yellow fish in blue water.'),
    ('aquarium_silver_fish.mp4', 'muot', 'test/Video_043/Video_043.mp4', 0, 10,
     ['white fish', 'silver fish', 'two largest fish'], 'Silver/white batfish in a blue-lit aquarium (portrait).'),
    ('parrot_cichlids.mp4', 'muot', 'test/Video_162/Video_162.mp4', 30, 6,
     ['parrot cichlid', 'clownfish'], 'Parrot cichlids in a dark tank (species check).'),
    ('cars.mp4', 'url', GSAM + 'assets/tracking_car.mp4', 0, 6, ['red car', 'white car', 'two cars'], 'Highway traffic.'),
    ('zebras.mp4', 'url', GSAM + 'assets/zebra.mp4', 1.5, 6, ['two black and white zebras'], 'Zebras.'),
    ('bedroom.mp4', 'url', GSAM + 'notebooks/videos/bedroom.mp4', 0, 6, ['bed', 'person'],
     'Two object types with occlusion.'),
]
# Evaluation-only clips (not shown as demos): path, source, reference, start, duration
EVAL_VIDEOS = [
    ('data/eval/hippos/video.mp4', 'url', GSAM + 'assets/hippopotamus.mp4', 0, 6),
]
# name, source, reference (dataset row index / video + second), prompts, note
IMAGES = [
    ('aquarium_colorful.jpg', 'aquarium', 3, ['orange fish', 'white fish', 'yellow fish'], 'Reef tank, mixed colours.'),
    ('aquarium_silver_school_blue.jpg', 'aquarium', 19, ['white fish', 'two largest fish', 'fish'],
     'Silver fish under heavy blue light (hard white-fish case).'),
    ('aquarium_white_fish.jpg', 'aquarium', 22, ['white fish', 'fish'], 'Pale fish near rocks.'),
    ('aquarium_white_fish_rock.jpg', 'aquarium', 24, ['white fish', 'one white fish'], 'White fish and a white rock.'),
    ('aquarium_yellow_white.jpg', 'aquarium', 42, ['yellow fish', 'white fish', 'yellow and white fish'],
     'Yellow/white fish in blue water.'),
    ('aquarium_tank_many_fish.jpg', 'aquarium', 54, ['fish', 'five leftmost fish', 'three largest fish'],
     'Many fish for counting / quantity prompts.'),
    ('aquarium_school_deep_blue.jpg', 'aquarium', 56, ['fish', 'white fish'], 'Very strong blue cast.'),
    ('koi_red_white.jpg', 'muot', ('test/Video_080/Video_080.mp4', 2.0),
     ['white fish', 'red and white fish', 'leftmost fish'], 'Red-and-white koi.'),
    ('koi_orange_white.jpg', 'muot', ('test/Video_112/Video_112.mp4', 0.5), ['orange fish', 'white fish'], 'Koi pond.'),
    ('white_seabream.jpg', 'muot', ('test/Video_088/Video_088.mp4', 3.0), ['white fish'], 'Underwater, green cast.'),
    ('yellow_fish_school.jpg', 'muot', ('test/Video_067/Video_067.mp4', 0.5), ['yellow fish', 'three leftmost fish'],
     'School of yellow fish.'),
    ('highway_cars.jpg', 'url', (GSAM + 'assets/tracking_car.mp4', 1.0), ['white car', 'two cars', 'dark car'],
     'Cars on a highway.'),
]


def hub_file(path, repo=MUOT):
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo, path, repo_type='dataset', cache_dir=str(ROOT / '.cache' / 'datasets')))


def url_file(url):
    target = ROOT / '.cache' / 'urls' / url.rsplit('/', 1)[-1]
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(url, headers={'User-Agent': 'BTP-demo-downloader/1.0'})
        with urllib.request.urlopen(request, timeout=300) as response, open(target, 'wb') as out:
            shutil.copyfileobj(response, out)
    return target


def ffmpeg():
    sys.path.insert(0, str(ROOT))
    from btp_voice.video import ffmpeg_exe
    exe = ffmpeg_exe()
    if exe is None:
        raise RuntimeError('FFmpeg is required: pip install imageio-ffmpeg')
    return exe


SCALE = "scale='if(gt(iw,ih),min({0},iw),-2)':'if(gt(iw,ih),-2,min({0},ih))'"


def cut(source, destination, start, duration, max_side=960):
    subprocess.run([ffmpeg(), '-y', '-loglevel', 'error', '-ss', str(start), '-i', str(source), '-t', str(duration),
                    '-vf', SCALE.format(max_side), '-fpsmax', '30', '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                    '-crf', '22', '-movflags', '+faststart', str(destination)], check=True)


def still(source, destination, second, max_side=1280):
    subprocess.run([ffmpeg(), '-y', '-loglevel', 'error', '-ss', str(second), '-i', str(source), '-frames:v', '1',
                    '-vf', SCALE.format(max_side), '-q:v', '2', str(destination)], check=True)


def download_videos(force=False):
    folder = ROOT / 'demo_videos'
    folder.mkdir(exist_ok=True)
    sources = []
    for name, kind, ref, start, duration, prompts, note in VIDEOS:
        target = folder / name
        try:
            if force or not target.exists():
                print(f'[video] {name}')
                cut(hub_file(ref) if kind == 'muot' else url_file(ref), target, start, duration)
            info = dict(MUOT_INFO, source_file=ref) if kind == 'muot' else dict(GSAM_INFO, url=ref)
            sources.append({'file': name, **info, 'excerpt_start_s': start, 'excerpt_duration_s': duration,
                            'suggested_prompts': prompts, 'note': note})
        except Exception as error:
            print(f'[video] skipped {name}: {error}')
    try:                                       # keep website fields (showcase note, demo length) added by hand
        extra = {s['file']: {k: v for k, v in s.items() if k in ('showcase', 'demo_seconds', 'demo_stride')}
                 for s in json.loads((folder / 'sources.json').read_text(encoding='utf-8'))}
    except (OSError, ValueError):
        extra = {}
    sources = [{**s, **extra.get(s['file'], {})} for s in sources]
    order = [name for name, *_ in VIDEOS]
    sources.sort(key=lambda s: (not s.get('showcase'), order.index(s['file'])))
    (folder / 'sources.json').write_text(json.dumps(sources, indent=2), encoding='utf-8')
    for path, kind, ref, start, duration in EVAL_VIDEOS:
        target = ROOT / path
        if force or not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            print(f'[eval video] {path}')
            try:
                cut(hub_file(ref) if kind == 'muot' else url_file(ref), target, start, duration)
            except Exception as error:
                print(f'[eval video] skipped {path}: {error}')


def download_images(force=False):
    folder = ROOT / 'demo_images'
    folder.mkdir(exist_ok=True)
    rows = None
    sources = []
    for name, kind, ref, prompts, note in IMAGES:
        target = folder / name
        try:
            if force or not target.exists():
                print(f'[image] {name}')
                if kind == 'aquarium':
                    if rows is None:
                        import pyarrow.parquet as pq
                        rows = pq.read_table(hub_file('data/test-00000-of-00001-a436c40b7f9121c8.parquet',
                                                      AQUARIUM)).to_pylist()
                    from PIL import Image
                    image = Image.open(io.BytesIO(rows[ref]['image']['bytes'])).convert('RGB')
                    image.thumbnail((1280, 1280))
                    image.save(target, quality=93)
                else:
                    video, second = ref
                    still(hub_file(video) if kind == 'muot' else url_file(video), target, second)
            info = (dict(AQUARIUM_INFO, split='test', row=ref) if kind == 'aquarium' else
                    dict(MUOT_INFO, source_file=ref[0], second=ref[1]) if kind == 'muot' else
                    dict(GSAM_INFO, url=ref[0], second=ref[1]))
            sources.append({'file': name, **info, 'suggested_prompts': prompts, 'note': note})
        except Exception as error:
            print(f'[image] skipped {name}: {error}')
    (folder / 'sources.json').write_text(json.dumps(sources, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--images', action='store_true')
    parser.add_argument('--videos', action='store_true')
    parser.add_argument('--force', action='store_true', help='Re-create files that already exist.')
    args = parser.parse_args()
    both = not args.images and not args.videos
    if args.videos or both:
        download_videos(args.force)
    if args.images or both:
        download_images(args.force)
    shutil.rmtree(ROOT / '.cache', ignore_errors=True)
    print('Done.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
