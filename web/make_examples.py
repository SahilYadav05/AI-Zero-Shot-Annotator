"""Create the website's example images (web/examples/) from frames of video clips.

    .\\.venv\\Scripts\\python.exe web\\make_examples.py

Frames and prompts were chosen by running every candidate through the annotator and keeping only clear scenes whose
suggested prompts all give clean results. MUOT-3M frames (CC BY-NC-ND 4.0) are not committed; this script downloads
the source clips from Hugging Face (about 330 MB, cached in .cache/datasets) and re-creates them.
"""
import json
import shutil
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).with_name('examples')
MUOT = 'AhsanBB/MUOT_3M-A_3_Million_Frame_Underwater_Object_Tracking_Dataset'
GSAM_INFO = ('Grounded-SAM-2 example assets (https://github.com/IDEA-Research/Grounded-SAM-2)', 'Apache-2.0 repository')
MUOT_INFO = (f'MUOT-3M (https://huggingface.co/datasets/{MUOT})', 'CC BY-NC-ND 4.0')
MAX_SIDE = 1280

# (file, source, frame, prompts, note). source: a local path, or an int = MUOT test video number.
# The first prompt is the default shown on the page.
EXAMPLES = [
    ('fancy_goldfish.jpg', 484, 2191, ['one orange fish and two white fish', 'one orange fish and one blue fish', 'goldfish'],
     'Fancy goldfish: orange, white and blue.'),
    ('clownfish.jpg', 375, 388, ['clownfish', 'the largest clownfish'], 'Two clownfish, close up.'),
    ('parrot_cichlids.jpg', 162, 922, ['parrot cichlid', 'two largest fish', 'the leftmost fish'], 'Parrot cichlids in a dark tank.'),
    ('koi_pond.jpg', 127, 133, ['two orange fish and two white fish', 'two leftmost fish', 'three white fish'], 'Crowded koi pond.'),
    ('sergeant_majors.jpg', 'data/verifier_train/sergeant_net/video.mp4', 29, ['sergeant major', 'three largest fish', 'striped fish'],
     'Sergeant majors around a net.'),
    ('goldfish_tank.jpg', 364, 3819, ['goldfish', 'two orange fish', 'rightmost fish'], 'Planted goldfish tank.'),
    ('clownfish_reef.jpg', 126, 1196, ['three fish', 'clownfish'], 'Clownfish around an anemone on a reef.'),
    ('reef_tank.jpg', 346, 227, ['fish', 'two leftmost fish'], 'Reef aquarium with several species.'),
    ('stingray.jpg', 'data/species_eval/bluespotted_ribbontail_ray/video.mp4', 47, ['stingray'], 'Blue-spotted ray on a reef.'),
    ('zebras.jpg', 'demo_videos/zebras.mp4', 107, ['two zebras', 'zebra', 'the largest zebra'], 'Zebras on the savanna.'),
    ('kids_bedroom.jpg', 'demo_videos/bedroom.mp4', 0, ['child', 'the girl in the blue skirt'], 'Two children on a bed.'),
    ('highway.jpg', 'demo_images/highway_cars.jpg', None, ['three cars', 'car'], 'Highway traffic.'),
]
MUOT_LOCAL = ('data/verifier_train/', 'data/species_eval/')        # local MUOT excerpts


def source_path(source):
    if isinstance(source, int):
        from huggingface_hub import hf_hub_download
        name = f'test/Video_{source:03d}/Video_{source:03d}.mp4'
        return Path(hf_hub_download(MUOT, name, repo_type='dataset', cache_dir=str(ROOT / '.cache' / 'datasets')))
    return ROOT / source


def main():
    OUT.mkdir(exist_ok=True)
    sources = []
    for name, source, frame, prompts, note in EXAMPLES:
        is_muot = isinstance(source, int) or str(source).startswith(MUOT_LOCAL)
        dataset, license_ = MUOT_INFO if is_muot else GSAM_INFO
        try:
            if not (OUT / name).exists():
                path = source_path(source)
                if frame is None:
                    shutil.copy(path, OUT / name)
                else:
                    cap = cv2.VideoCapture(str(path))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
                    ok, image = cap.read()
                    if not ok:
                        raise RuntimeError(f'frame {frame} unreadable')
                    scale = min(1.0, MAX_SIDE / max(image.shape[:2]))
                    if scale < 1:
                        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(OUT / name), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
                print('wrote', name)
        except Exception as error:                                   # missing clip, no network, ...
            print(f'skipped {name}: {error}')
            continue
        sources.append({'file': name, 'dataset': dataset, 'license': license_,
                        'source': f'MUOT test/Video_{source:03d}' if isinstance(source, int) else source, 'frame': frame,
                        'suggested_prompts': prompts, 'note': note})
    (OUT / 'sources.json').write_text(json.dumps(sources, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
