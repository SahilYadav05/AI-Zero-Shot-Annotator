"""Video annotation: Grounding DINO discovery + colour filter + SAM 2.1 video memory tracking."""
from pathlib import Path
from dataclasses import asdict, replace
import contextlib
import json
import shutil
import subprocess
import time

import numpy as np
from PIL import Image

from .annotation import annotate_requests, mask_iou, mask_box, model_path, SEGMENTERS
from .cli_common import HUB
from .exports import draw_instances, rle_encode, yolo_polygon, class_list, atomic_json


def inspect_video(path, start=0.0):
    import cv2
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f'Cannot open video: {path}')
    fps = capture.get(cv2.CAP_PROP_FPS) or 0
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, _ = capture.read()
    capture.release()
    if not ok or width < 1:
        raise ValueError(f'Video has no readable frames: {path}')
    if not fps or fps > 240:
        fps = 30.0
    duration = frames / fps if frames else 0
    if duration and start >= duration:
        raise ValueError(f'--start {start}s is beyond the video length ({duration:.2f}s).')
    return {'fps': fps, 'frames': frames, 'width': width, 'height': height, 'duration': duration}


class SamVideoTracker:
    """Streaming SAM 2.1 video predictor (transformers Sam2VideoModel)."""

    def __init__(self, cache_dir=HUB, device='cpu', offline=False, segmenter='tiny', history=None, half=None):
        import torch
        from transformers import Sam2VideoModel, Sam2VideoProcessor
        self.device = device
        # bfloat16 on NVIDIA GPUs that support it (RTX 30xx and newer): SAM 2's memory attention is the
        # bottleneck of video tracking and runs much faster in half precision. Weights stay float32.
        cuda = str(device).startswith('cuda')
        self.half = (cuda and torch.cuda.is_bf16_supported()) if half is None else (half and cuda)
        if cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        # Frames of SAM memory kept per object. Fewer = faster on CPU, more = steadier through occlusions.
        self.history = history or (16 if str(device).startswith('cuda') else 4)
        path = model_path(SEGMENTERS.get(segmenter, segmenter), cache_dir, offline)
        self.processor = Sam2VideoProcessor.from_pretrained(path)
        self.model = Sam2VideoModel.from_pretrained(path).to(device).eval()
        self.torch = torch

    def new_session(self, height, width):
        session = self.processor.init_video_session(inference_device=self.device, dtype=self.torch.float32)
        session.video_height, session.video_width = height, width
        return session

    def step(self, session, frame_idx, frame_rgb, new_ids=(), new_masks=()):
        """Optionally seed/re-seed objects with masks on this frame, then propagate. Returns {obj_id: mask}."""
        inputs = self.processor(images=Image.fromarray(frame_rgb), return_tensors='pt')
        if new_ids:
            self.processor.add_inputs_to_inference_session(
                session, frame_idx=frame_idx, obj_ids=list(new_ids),
                input_masks=[np.asarray(m, dtype=bool) for m in new_masks])
        if session.get_obj_num() == 0:
            return {}
        precision = (self.torch.autocast('cuda', dtype=self.torch.bfloat16) if self.half
                     else contextlib.nullcontext())
        with self.torch.inference_mode(), precision:
            output = self.model(inference_session=session, frame_idx=frame_idx,
                                frame=inputs.pixel_values[0].to(self.device))
        masks = self.processor.post_process_masks([output.pred_masks.float()], original_sizes=inputs.original_sizes,
                                                  binarize=True)[0]
        masks = masks[:, 0].cpu().numpy().astype(bool)
        self._prune(session, frame_idx)
        return {obj_id: masks[i] for i, obj_id in enumerate(session.obj_ids)}

    def _prune(self, session, frame_idx):
        """Bound memory: SAM 2 only attends to the last few frames and a few conditioning frames."""
        for key in [k for k in session.processed_frames if k < frame_idx]:
            del session.processed_frames[key]
        for outputs in session.output_dict_per_obj.values():
            non_cond = outputs['non_cond_frame_outputs']
            for key in sorted(non_cond)[:-self.history]:
                del non_cond[key]
            cond = outputs['cond_frame_outputs']
            for key in sorted(cond)[1:-4]:      # keep the first seed and the 4 latest corrections
                del cond[key]
        for tracked in session.frames_tracked_per_obj.values():
            for key in [k for k in tracked if k < frame_idx - self.history]:
                del tracked[key]


def _assign(previous, detections, threshold=0.3):
    """Globally optimal one-to-one matching of track masks and detection masks by IoU."""
    if not previous or not detections:
        return {}, list(range(len(detections)))
    from scipy.optimize import linear_sum_assignment
    track_ids = list(previous)
    cost = np.ones((len(track_ids), len(detections)))
    for i, tid in enumerate(track_ids):
        pbox = mask_box(previous[tid])
        for j, det in enumerate(detections):
            if pbox is None:
                continue
            b = det['box']
            if b[0] > pbox[2] or b[2] < pbox[0] or b[1] > pbox[3] or b[3] < pbox[1]:
                continue    # boxes do not overlap; skip the expensive mask IoU
            cost[i, j] = 1 - mask_iou(previous[tid], det['mask'])
    rows, cols = linear_sum_assignment(cost)
    matches = {track_ids[r]: c for r, c in zip(rows, cols) if 1 - cost[r, c] >= threshold}
    matched = set(matches.values())
    return matches, [j for j in range(len(detections)) if j not in matched]


def _overlap(a, b):
    """Fraction of the smaller mask that lies inside the other one (1.0 = one mask covers the other)."""
    area = min(a.sum(), b.sum())
    return float(np.logical_and(a, b).sum() / area) if area else 0.0


def _duplicate_tracks(masks, matched, tracks, threshold=0.8):
    """Track IDs that sit on another track's object (two IDs collapsed onto one fish). From each such pair
    the stray is the one detection did not confirm now, else the one confirmed longest ago (newer ID on ties)."""
    ids = sorted(masks)
    strays = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if a in strays or b in strays or _overlap(masks[a], masks[b]) <= threshold:
                continue
            if (a in matched) != (b in matched):
                strays.append(b if a in matched else a)
            elif a not in matched:
                last = lambda t: tracks[t].get('last_detection_source_frame', -1)
                strays.append(a if last(a) < last(b) else b)
    return strays


def ffmpeg_exe():
    """System FFmpeg, or the copy bundled with the imageio-ffmpeg pip package (handy on Windows)."""
    found = shutil.which('ffmpeg')
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _encode_h264(raw, final, fps, source=None, start=0.0, duration=None):
    """Re-encode to browser-playable H.264 (+ source audio if present). Returns the final path."""
    exe = ffmpeg_exe()
    if exe is None:
        shutil.move(raw, final)
        return final, 'opencv-mp4v (pip install imageio-ffmpeg for H.264)'
    command = [exe, '-y', '-loglevel', 'error', '-i', str(raw)]
    if source is not None:
        command += ['-ss', str(start)] + (['-t', str(duration)] if duration else []) + ['-i', str(source),
                    '-map', '0:v:0', '-map', '1:a:0?', '-c:a', 'aac', '-shortest']
    command += ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'veryfast', '-crf', '23',
                '-movflags', '+faststart', str(final)]
    try:
        subprocess.run(command, check=True, capture_output=True)
        Path(raw).unlink(missing_ok=True)
        return final, 'ffmpeg-h264'
    except (subprocess.CalledProcessError, OSError):
        shutil.move(raw, final)
        return final, 'opencv-mp4v (ffmpeg failed)'


def annotate_video(video, out_dir, queries, engine, tracker=None, stride=1, start=0.0, duration=None,
                   max_frames=None, max_side=960, detect_every=10, max_tracks=20, save_masks=True,
                   save_frames=True, detection_options=None, speech=None, progress=None):
    """Annotate a video. tracker=None uses detection on every frame + IoU tracking (no SAM 2 memory)."""
    import cv2
    started = time.perf_counter()
    out_dir = Path(out_dir)
    for sub in ['frames', 'labels', 'masks']:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    options = dict(detection_options or {})
    info = inspect_video(video, start)
    fps = info['fps']
    capture = cv2.VideoCapture(str(video))
    first = int(round(start * fps))
    capture.set(cv2.CAP_PROP_POS_FRAMES, first)
    last = info['frames'] - 1 if info['frames'] else 10 ** 9
    if duration:
        last = min(last, first + int(round(duration * fps)) - 1)
    expected = max(1, (last - first) // stride + 1)
    if max_frames:
        expected = min(expected, max_frames)
    scale = min(1.0, max_side / max(info['width'], info['height']))
    width, height = int(round(info['width'] * scale)) // 2 * 2, int(round(info['height'] * scale)) // 2 * 2
    out_fps = fps / stride
    raw_path = out_dir / 'annotated_raw.mp4'
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*'mp4v'), out_fps, (width, height))
    classes = class_list(queries)
    coco = {'info': {'description': 'Voice/text guided video annotation', 'prompt': queries[0].raw},
            'videos': [{'id': 1, 'file_name': str(Path(video).name), 'fps': out_fps}],
            'images': [], 'categories': [{'id': i + 1, 'name': n} for i, n in enumerate(classes)],
            'annotations': []}
    tracks, previous = {}, {}
    created_per_request = [0] * len(queries)
    session = tracker.new_session(height, width) if tracker else None
    status, error_text, processed, source_index = 'running', None, 0, first
    report_path = out_dir / 'video.json'
    jsonl = open(out_dir / 'frames.jsonl', 'w', encoding='utf-8')
    first_frame = last_frame = None
    cap_warned = False
    last_seen = {}
    min_track_area = max(64, int(0.0012 * width * height))

    def report():
        return {'status': status, 'error': error_text, 'video': str(video), 'prompt': queries[0].raw,
                'requests': [asdict(q) for q in queries], 'classes': classes,
                'source': info, 'working_size': [width, height], 'output_fps': out_fps, 'stride': stride,
                'start_s': start, 'duration_s': duration, 'detect_every': detect_every, 'max_tracks': max_tracks,
                'tracker': 'sam2.1-video-memory' if tracker else 'detect-every-frame',
                'processed_frames': processed, 'expected_frames': expected,
                'tracks': list(tracks.values()), 'quantity_shortfalls': {
                    q.label: q.quantity - created_per_request[i] for i, q in enumerate(queries)
                    if q.quantity and created_per_request[i] < q.quantity},
                'elapsed_seconds': round(time.perf_counter() - started, 2), 'speech': speech,
                'detection_options': options}

    try:
        while source_index <= last and (not max_frames or processed < max_frames):
            ok, bgr = capture.read()
            if not ok:
                break
            if (source_index - first) % stride:
                source_index += 1
                continue
            frame = cv2.cvtColor(cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            k = processed
            discover = tracker is None or k % detect_every == 0 or not tracks
            new_ids, new_masks = [], []
            for tid in previous:
                last_seen[tid] = k - 1
            detections = []
            if discover and tracker and session.get_obj_num():
                # Restart SAM memory without objects that left the scene (each object costs time every frame).
                dead = [tid for tid in session.obj_ids if tid not in previous
                        and k - last_seen.get(tid, k) >= detect_every]
                if dead:
                    session = tracker.new_session(height, width)
                    new_ids.extend(previous)
                    new_masks.extend(previous.values())
                    print(f'\n[track] {len(dead)} object(s) left the scene; tracking {len(previous)} live object(s).')
            if discover:
                # After the first selection, look at every candidate so tracked objects can be matched;
                # each request's quantity is still enforced through created_per_request.
                search = queries if not tracks else [replace(q, quantity=None) for q in queries]
                _, detections, _ = annotate_requests(engine, Image.fromarray(frame), search, **options)
                # For quantity requests the first frame already applied the selection rule; later frames
                # must not pick different objects, so we only match/extend within each request's remaining slots.
                by_request = {}
                for det in detections:
                    by_request.setdefault(det['request_index'], []).append(det)
                for r_index, dets in by_request.items():
                    own = {tid: previous[tid] for tid, t in tracks.items()
                           if t['request_index'] == r_index and tid in previous}
                    matches, unmatched = _assign(own, dets)
                    def reseed(tid, mask):
                        if tid in new_ids:
                            new_masks[new_ids.index(tid)] = mask
                        else:
                            new_ids.append(tid)
                            new_masks.append(mask)

                    for tid in own:
                        if tid not in matches:      # evidence for self-correction: detector did not confirm it
                            tracks[tid]['detection_misses'] = tracks[tid].get('detection_misses', 0) + 1
                    for tid, j in matches.items():
                        tracks[tid]['last_detection_score'] = round(dets[j]['score'], 4)
                        tracks[tid]['last_detection_source_frame'] = source_index
                        tracks[tid].setdefault('detection_scores', []).append(round(dets[j]['score'], 4))
                        if tracker and mask_iou(previous[tid], dets[j]['mask']) < 0.6:
                            reseed(tid, dets[j]['mask'])   # drifted: re-seed SAM with the fresh mask
                        elif not tracker:
                            previous[tid] = dets[j]['mask']
                    if tracker:
                        # Two IDs collapsed onto one object (fish crossing): the unmatched copy lost its own
                        # object. Give it back an unclaimed detection instead of opening a new ID for it.
                        orphans = _duplicate_tracks(own, set(matches), tracks)
                        claimed = [previous[tid] for tid in own if tid not in orphans]
                        # Only colour-checked detections: an unchecked "fish" can be a statue or a rock.
                        for tid in orphans:
                            free = [j for j in unmatched
                                    if all(mask_iou(dets[j]['mask'], m) < 0.3 for m in claimed)]
                            if not free:
                                break
                            j = max(free, key=lambda i: dets[i]['score'])
                            unmatched.remove(j)
                            claimed.append(dets[j]['mask'])
                            reseed(tid, dets[j]['mask'])
                            tracks[tid]['recovered_from_duplicate'] = tracks[tid].get('recovered_from_duplicate', 0) + 1
                    query = queries[r_index]
                    for j in unmatched:
                        det = dets[j]
                        if query.quantity and created_per_request[r_index] >= query.quantity:
                            break
                        if det['area'] < min_track_area and det['score'] < 0.45:
                            continue                         # tiny AND uncertain: specks/noise, not worth an identity
                        if any(mask_iou(det['mask'], m) > 0.3 for m in previous.values()):
                            continue                         # already tracked under another request
                        if len(tracks) >= max_tracks:
                            if not cap_warned:
                                print(f'[track] Reached --max-tracks {max_tracks}; new objects are ignored.')
                                cap_warned = True
                            break
                        tid = len(tracks) + 1
                        tracks[tid] = {'track_id': tid, 'request_index': r_index, 'label': query.label,
                                       'first_source_frame': source_index, 'last_visible_source_frame': source_index,
                                       'visible_frames': 0, 'last_detection_score': round(det['score'], 4),
                                       'last_detection_source_frame': source_index,
                                       'detection_scores': [round(det['score'], 4)], 'detection_misses': 0,
                                       'seed_color_check': det.get('color_check', {})}
                        created_per_request[r_index] += 1
                        if tracker:
                            new_ids.append(tid)
                            new_masks.append(det['mask'])
                        else:
                            previous[tid] = det['mask']
                if not tracker:   # tracks not re-detected this frame are invisible
                    seen = set()
                    for r_index, dets in by_request.items():
                        own = {tid: previous[tid] for tid, t in tracks.items()
                               if t['request_index'] == r_index and tid in previous}
                        seen.update(_assign(own, dets)[0])
                    previous = {tid: m for tid, m in previous.items() if tid in seen}
            current = tracker.step(session, k, frame, new_ids, new_masks) if tracker else dict(previous)
            hidden = set()
            if tracker:
                previous = {tid: m for tid, m in current.items() if m.any()}
                # Never export two IDs for one object; a stray keeps its ID and reappears once re-seeded.
                hidden = set(_duplicate_tracks(previous, set(), tracks))
            instances = []
            for tid, mask in sorted(current.items()):
                if not mask.any() or tid in hidden:
                    continue
                track = tracks[tid]
                track['visible_frames'] += 1
                track['last_visible_source_frame'] = source_index
                instances.append({'track_id': tid, 'label': track['label'], 'mask': mask, 'box': mask_box(mask),
                                  'score': None, 'area': int(mask.sum())})
            annotated = np.asarray(draw_instances(Image.fromarray(frame), instances, show_ids=True))
            writer.write(cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
            if first_frame is None:
                first_frame = annotated
            last_frame = annotated
            stem = f'frame_{source_index:06d}'
            image_id = k + 1
            if save_frames:
                Image.fromarray(frame).save(out_dir / 'frames' / f'{stem}.jpg', quality=92)
            coco['images'].append({'id': image_id, 'file_name': f'frames/{stem}.jpg', 'width': width,
                                   'height': height, 'source_frame': source_index,
                                   'timestamp_s': round(source_index / fps, 4)})
            lines, records = [], []
            for item in instances:
                class_id = classes.index(item['label'])
                x1, y1, x2, y2 = item['box']
                rle = rle_encode(item['mask'])
                coco['annotations'].append({
                    'id': len(coco['annotations']) + 1, 'image_id': image_id, 'category_id': class_id + 1,
                    'track_id': item['track_id'], 'iscrowd': 0, 'area': item['area'],
                    'bbox': [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)], 'segmentation': rle})
                polygon = yolo_polygon(item['mask'])
                if polygon:
                    lines.append(' '.join([str(class_id)] + [f'{v:.6f}' for v in polygon]))
                if save_masks:
                    Image.fromarray(item['mask'].astype(np.uint8) * 255).save(
                        out_dir / 'masks' / f'{stem}_track{item["track_id"]:03d}.png')
                records.append({'track_id': item['track_id'], 'label': item['label'], 'class_id': class_id,
                                'box': item['box'], 'area': item['area'], 'rle': rle})
            (out_dir / 'labels' / f'{stem}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
            jsonl.write(json.dumps({'frame': k, 'source_frame': source_index,
                                    'timestamp_s': round(source_index / fps, 4), 'objects': records}) + '\n')
            processed += 1
            source_index += 1
            elapsed = time.perf_counter() - started
            eta = elapsed / processed * (expected - processed)
            message = f'{processed}/{expected} frames | {len(instances)} visible | ETA {eta / 60:.1f} min'
            print(f'\r[video] {message}   ', end='', flush=True)
            if progress:
                progress(processed / expected, message)
            atomic_json(report_path, report())
        status = 'completed'
    except KeyboardInterrupt:
        status = 'interrupted'
        print('\n[video] Interrupted - saving the completed frames...')
    except Exception as error:
        status, error_text = 'failed', f'{type(error).__name__}: {error}'
        print(f'\n[video] Failed: {error_text}. Saving completed frames...')
        if processed == 0:
            raise
    finally:
        print()
        capture.release()
        writer.release()
        jsonl.close()
    (out_dir / 'classes.txt').write_text('\n'.join(classes) + '\n', encoding='utf-8')
    atomic_json(out_dir / 'coco.json', coco)
    if first_frame is not None:
        Image.fromarray(first_frame).save(out_dir / 'first_frame.jpg', quality=90)
        Image.fromarray(last_frame).save(out_dir / 'last_frame.jpg', quality=90)
    name = 'annotated.mp4' if status == 'completed' else 'annotated_partial.mp4'
    used = processed * stride / fps
    final, encoder = _encode_h264(raw_path, out_dir / name, out_fps, video, start, used)
    result = report()
    result['encoder'] = encoder
    result['output_video'] = str(final)
    atomic_json(report_path, result)
    if status == 'interrupted':
        raise KeyboardInterrupt
    return final, result
