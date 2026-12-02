"""Convert the Fraunhofer HHI Fish Tracking and Segmentation Dataset into evaluation clips.

    python scripts/import_fraunhofer.py            # expects data/benchmarks/fraunhofer/{video_a,video_b,gt_a.txt,gt_b.txt}

Source: https://cvg.hhi.fraunhofer.de/FishTracking.htm  (images from the "Datumaro" archives, box tracks from
the MOT archives' gt/gt.txt). The public files hold bounding boxes with consistent track IDs - no masks -
so these clips score detection and tracking by box IoU.
Any publication using it must cite: Palm T., Seibold C., Hilsmann A., Eisert P., Video-Based Locomotion
Analysis for Fish Health Monitoring, VISAPP 2026.

Output: data/eval/fraunhofer_<a|b>/{video.mp4, groundtruth.json}. Frames are written at half resolution
(1224x1024) and the boxes scaled to match; the annotator resizes further with --max-side anyway.
"""
from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from btp_voice.evaluation import save_groundtruth   # noqa: E402
from btp_voice.video import ffmpeg_exe              # noqa: E402

SRC = ROOT / 'data' / 'benchmarks' / 'fraunhofer'
SCALE = 0.5
FPS = 10   # not stated by the dataset; only affects playback speed of the clip


def convert(letter):
    images = sorted((SRC / f'video_{letter}' / 'datumaro' / 'images' / 'default').glob('*.*'), key=lambda p: int(p.stem))
    if not images:
        raise SystemExit(f'No images for video {letter} under {SRC}')
    index = {int(p.stem): i for i, p in enumerate(images)}
    out = ROOT / 'data' / 'eval' / f'fraunhofer_{letter}'
    out.mkdir(parents=True, exist_ok=True)
    listing = out / 'frames.txt'
    # The concat demuxer ignores the last entry's duration: list the last image once more so all frames are kept.
    listing.write_text(''.join(f"file '{p.as_posix()}'\nduration {1 / FPS}\n" for p in images)
                       + f"file '{images[-1].as_posix()}'\n", encoding='utf-8')
    subprocess.run([ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', str(listing),
                    '-vf', f'scale=iw*{SCALE}:ih*{SCALE},fps={FPS}', '-frames:v', str(len(images)), '-c:v', 'libx264', '-crf', '16', '-pix_fmt',
                    'yuv420p', str(out / 'video.mp4')], check=True)
    listing.unlink()
    frames, tracks = {}, {}
    for line in (SRC / f'gt_{letter}.txt').read_text().splitlines():
        image_id, tid, x, y, w, h = line.split(',')[:6]
        image_id, tid = int(image_id), int(tid)
        if image_id not in index:
            continue
        x, y, w, h = (float(v) * SCALE for v in (x, y, w, h))
        frames.setdefault(index[image_id], []).append({'track_id': tid, 'box': [round(x, 1), round(y, 1),
                                                                                  round(x + w, 1), round(y + h, 1)]})
        tracks[tid] = {'category': 'fish', 'species': 'Sulawesi ricefish', 'aliases': ['ricefish', 'Oryzias'],
                       'colors': []}
    from PIL import Image
    width, height = Image.open(images[0]).size
    data = {'name': f'fraunhofer_{letter}', 'video': str((out / 'video.mp4').relative_to(ROOT).as_posix()),
            'size': [round(width * SCALE), round(height * SCALE)], 'status': 'verified', 'annotation': 'boxes',
            'source': 'Fraunhofer HHI Fish Tracking and Segmentation Dataset (Palm et al., VISAPP 2026)',
            'tracks': tracks, 'prompts': ['fish'],
            'frames': [{'source_frame': i, 'objects': objs} for i, objs in sorted(frames.items())]}
    save_groundtruth(data, out / 'groundtruth.json')
    print(f'fraunhofer_{letter}: {len(images)} frames, {len(tracks)} tracks, '
          f'{sum(len(o) for o in frames.values())} boxes -> {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('videos', nargs='*', default=['a', 'b'])
    for letter in parser.parse_args().videos:
        convert(letter)


if __name__ == '__main__':
    main()
