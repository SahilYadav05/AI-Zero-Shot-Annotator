"""Species evaluation on MUOT-3M clips: is the captioned fish kept for its own species and rejected for others?

    python scripts/eval_species.py prepare     # download 4 s clips + target boxes into data/species_eval
    python scripts/eval_species.py run         # pass 1 + self-correction with the plain prompt "fish" (cached)
    python scripts/eval_species.py score       # species check, BioCLIP vs general CLIP, right vs wrong names

Each MUOT test video has a caption naming the species of one target fish and a box per frame for it. The target
track is the corrected track that overlaps the target box (IoU >= 0.5) in at least half of its labelled frames.
For each clip the species check is asked with the true species and with two other species from the set (fixed
choice, not cherry-picked). Reported: target kept for the true name (recall) and target kept for a wrong name
(false acceptance), with the same rule the annotator uses (requested species ranked first on >= 50 % of crops).
MUOT-3M is CC BY-NC-ND 4.0: clips stay local (not committed).
"""
from pathlib import Path
import argparse
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from btp_voice.cli_common import configure_runtime, HUB  # noqa: E402

configure_runtime()

OUT = ROOT / 'data' / 'species_eval'
MUOT = 'AhsanBB/MUOT_3M-A_3_Million_Frame_Underwater_Object_Tracking_Dataset'
CLIPS = [(116, 'clownfish'), (7, 'moorish idol'), (111, 'yellow tang'), (40, 'blue tang'), (236, 'lionfish'),
         (122, 'sergeant major'), (191, 'blackspot snapper'), (100, 'striated fusilier'), (44, 'grey reef shark'),
         (36, 'great barracuda'), (41, 'napoleon wrasse'), (286, 'manta ray'), (66, 'spotted eagle ray'),
         (48, 'bluespotted ribbontail ray'), (159, 'threadfin butterflyfish'), (226, 'gray angelfish'),
         (106, 'painted sweetlips'), (157, 'yellowfin goatfish'), (31, 'damselfish'), (34, 'nurse shark')]
SECONDS, MAX_SIDE = 4.0, 960


def slug(name):
    return name.replace(' ', '_')


def wrong_names(index):
    return [CLIPS[(index + 1) % len(CLIPS)][1], CLIPS[(index + 7) % len(CLIPS)][1]]


def prepare():
    import cv2
    from huggingface_hub import hf_hub_download, HfFileSystem
    from btp_voice.video import ffmpeg_exe
    fs = HfFileSystem()
    for vid, name in CLIPS:
        folder = OUT / slug(name)
        if (folder / 'gt.json').exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        src = hf_hub_download(MUOT, f'test/Video_{vid:03d}/Video_{vid:03d}.mp4', repo_type='dataset',
                              cache_dir=str(ROOT / '.cache' / 'datasets'))
        cap = cv2.VideoCapture(src)
        fps, w, h = cap.get(cv2.CAP_PROP_FPS) or 30, int(cap.get(3)), int(cap.get(4))
        cap.release()
        frames = int(round(SECONDS * fps))
        scale = min(1.0, MAX_SIDE / max(w, h))
        size = (int(round(w * scale)) // 2 * 2, int(round(h * scale)) // 2 * 2)
        subprocess.run([ffmpeg_exe(), '-y', '-loglevel', 'error', '-i', src, '-frames:v', str(frames), '-vf',
                        f'scale={size[0]}:{size[1]}', '-an', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p',
                        str(folder / 'video.mp4')], check=True)
        sx, sy = size[0] / w, size[1] / h
        boxes = []
        for line in fs.read_text(f'datasets/{MUOT}/test/Video_{vid:03d}/groundtruth.txt').splitlines()[:frames]:
            x, y, bw, bh = [float(v) for v in line.replace('\t', ',').split(',')[:4]]
            boxes.append([x * sx, y * sy, (x + bw) * sx, (y + bh) * sy] if bw > 0 and bh > 0 else None)
        caption = fs.read_text(f'datasets/{MUOT}/test/Video_{vid:03d}/captions.txt').strip()
        (folder / 'gt.json').write_text(json.dumps({'muot_video': vid, 'species': name, 'caption': caption,
                                                    'size': size, 'fps': fps, 'boxes': boxes}, indent=1))
        print(f'{name}: {frames} frames {size}')
    import shutil
    shutil.rmtree(ROOT / '.cache', ignore_errors=True)


def run():
    from btp_voice.annotation import Annotator
    from btp_voice.prompts import parse_commands
    from btp_voice.selfcorrect import annotate_video_corrected
    from btp_voice.video import SamVideoTracker
    engine = Annotator(HUB, 'auto', True, 'tiny', 'tiny')
    tracker = SamVideoTracker(HUB, engine.device, True, 'tiny')
    for _, name in CLIPS:
        folder = OUT / slug(name)
        if (folder / 'run' / 'video.json').exists() and 'self_correction' in json.loads(
                (folder / 'run' / 'video.json').read_text()):
            continue
        print(f'[species] {name}', flush=True)
        import shutil
        shutil.rmtree(folder / 'run', ignore_errors=True)        # never mix files from an interrupted run
        annotate_video_corrected(folder / 'video.mp4', folder / 'run', parse_commands('fish'), engine, tracker,
                                 stride=4, max_side=MAX_SIDE, max_tracks=25, save_masks=False, save_frames=False,
                                 detection_options={'max_objects': 100})


def _iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


def score():
    import numpy as np
    from PIL import Image
    from btp_voice.annotation import Annotator, mask_box
    from btp_voice.exports import rle_decode
    from btp_voice.selfcorrect import load_frames, _sample
    from btp_voice.species import contrast_set, species_model
    engine = Annotator(HUB, 'auto', True, 'tiny', 'tiny')
    bio = species_model(engine.device)

    def clip_probs(crops, labels):
        import torch
        text = engine.clip_processor(text=[f'a photo of a {l}.' for l in labels], return_tensors='pt',
                                     padding=True).to(engine.device)
        pix = engine.clip_processor(images=crops, return_tensors='pt').to(engine.device)
        with torch.inference_mode():
            t = engine.clip.get_text_features(**text)
            i = engine.clip.get_image_features(**pix)
        t, i = t / t.norm(dim=-1, keepdim=True), i / i.norm(dim=-1, keepdim=True)
        return (engine.clip.logit_scale.exp() * i @ t.T).softmax(-1).cpu().numpy()

    backends = {'bioclip': bio.probabilities, 'clip': clip_probs}
    results, rows = {b: {'true_kept': 0, 'wrong_kept': 0, 'wrong_total': 0, 'clips': 0} for b in backends}, []
    missed = []
    for index, (_, name) in enumerate(CLIPS):
        folder = OUT / slug(name)
        report = folder / 'run' / 'video.json'
        if not report.exists() or 'self_correction' not in report.read_text():
            continue                                           # not run yet
        gt = json.loads((folder / 'gt.json').read_text())
        frames_rows = [json.loads(l) for l in (folder / 'run' / 'frames.jsonl').read_text().splitlines()]
        sources = [r['source_frame'] for r in frames_rows]
        tracks = {}
        for r in frames_rows:
            for o in r['objects']:
                tracks.setdefault(o['track_id'], {})[r['source_frame']] = o['rle']
        # Target track: overlaps the captioned fish's box in at least half of the frames where both exist.
        best, best_share = None, 0.0
        for tid, per in tracks.items():
            hits = total = 0
            for s, rle in per.items():
                if s < len(gt['boxes']) and gt['boxes'][s]:
                    total += 1
                    hits += _iou(mask_box(rle_decode(rle)), gt['boxes'][s]) >= 0.5
            share = hits / total if total else 0
            if share > best_share:
                best, best_share = tid, share
        if best is None or best_share < 0.5:
            missed.append(name)
            continue
        frames = load_frames(folder / 'video.mp4', sources, tuple(gt['size']))
        crops = []
        for s in _sample(sorted(tracks[best]), 8):
            x1, y1, x2, y2 = mask_box(rle_decode(tracks[best][s]))
            pad = 0.2 * max(x2 - x1, y2 - y1)
            crops.append(Image.fromarray(frames[s]).crop((max(0, x1 - pad), max(0, y1 - pad), x2 + pad, y2 + pad)))
        row = {'species': name, 'target_track': best, 'target_overlap': round(best_share, 2)}
        for backend, probs_fn in backends.items():
            results[backend]['clips'] += 1
            for asked, is_true in [(name, True)] + [(w, False) for w in wrong_names(index)]:
                p = probs_fn(crops, contrast_set(asked, 'fish'))
                top1 = float(np.mean(np.argmax(p, axis=1) == 0))
                ranks = [int((row_p > row_p[0]).sum()) + 1 for row_p in p]      # 1 = requested species first
                row[f'{backend}:ranks:{"true" if is_true else "wrong:" + asked}'] = ranks
                kept = top1 >= 0.5
                row[f'{backend}:{"true" if is_true else "wrong:" + asked}'] = round(top1, 2)
                if is_true:
                    results[backend]['true_kept'] += kept
                else:
                    results[backend]['wrong_total'] += 1
                    results[backend]['wrong_kept'] += kept
        rows.append(row)
        print(row, flush=True)
    summary = {b: {'target_kept_for_true_name': f"{r['true_kept']}/{r['clips']}",
                   'target_kept_for_wrong_name': f"{r['wrong_kept']}/{r['wrong_total']}",
                   'recall': round(r['true_kept'] / max(1, r['clips']), 3),
                   'false_acceptance': round(r['wrong_kept'] / max(1, r['wrong_total']), 3)}
               for b, r in results.items()}
    summary['target_not_tracked'] = missed
    (OUT / 'results.json').write_text(json.dumps({'summary': summary, 'rows': rows}, indent=1))
    print(json.dumps(summary, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['prepare', 'run', 'score'])
    {'prepare': prepare, 'run': run, 'score': score}[parser.parse_args().command]()


if __name__ == '__main__':
    main()
