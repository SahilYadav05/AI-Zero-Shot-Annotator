"""Drawing and dataset export (PNG masks, COCO instance segmentation, YOLO segmentation)."""
from pathlib import Path
from dataclasses import asdict, is_dataclass
import colorsys
import json
import os
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def palette(index):
    hue = (index * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def _font(size):
    for name in ('DejaVuSans-Bold.ttf', 'arialbd.ttf', 'Arial Bold.ttf', 'LiberationSans-Bold.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_instances(image, instances, show_ids=False):
    """Overlay translucent masks, outlines, boxes and labels."""
    import cv2
    base = np.asarray(image.convert('RGB')).copy()
    overlay = base.copy()
    for index, item in enumerate(instances):
        color = palette(item.get('track_id', index) if show_ids else item.get('color_index', index))
        overlay[item['mask']] = color
    blended = (0.68 * base + 0.32 * overlay).astype(np.uint8)
    thickness = max(2, round(max(base.shape[:2]) / 400))
    for index, item in enumerate(instances):
        color = palette(item.get('track_id', index) if show_ids else item.get('color_index', index))
        contours, _ = cv2.findContours(item['mask'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(blended, contours, -1, color, thickness)
    result = Image.fromarray(blended)
    draw = ImageDraw.Draw(result)
    font = _font(max(12, round(max(result.size) / 55)))
    for index, item in enumerate(instances):
        color = palette(item.get('track_id', index) if show_ids else item.get('color_index', index))
        x1, y1, x2, y2 = item['box']
        draw.rectangle([x1, y1, x2, y2], outline=color, width=max(1, thickness - 1))
        text = (f"#{item['track_id']} " if show_ids and 'track_id' in item else f'{index + 1}. ') + item['label']
        if item.get('score') is not None:
            text += f" {item['score']:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        tw, th = right - left, bottom - top
        ty = y1 - th - 6 if y1 - th - 6 >= 0 else y1 + 2
        draw.rectangle([x1, ty, x1 + tw + 8, ty + th + 6], fill=color)
        draw.text((x1 + 4, ty + 2 - top), text, fill=(0, 0, 0), font=font)
    return result


def rle_encode(mask):
    """Uncompressed COCO RLE (column-major), readable by pycocotools.mask.frPyObjects."""
    flat = np.asarray(mask, dtype=np.uint8).flatten(order='F')
    changes = np.flatnonzero(np.diff(np.concatenate([[0], flat, [0]]))) if flat.size else np.array([], int)
    counts = []
    previous = 0
    for position in changes:
        counts.append(int(position - previous))
        previous = position
    if flat.size and len(changes) and changes[-1] < flat.size:
        counts.append(int(flat.size - changes[-1]))
    elif not len(changes):
        counts = [int(flat.size)]
    return {'size': [int(mask.shape[0]), int(mask.shape[1])], 'counts': counts}


def rle_decode(rle):
    height, width = rle['size']
    flat = np.zeros(height * width, np.uint8)
    position, value = 0, 0
    for count in rle['counts']:
        flat[position:position + count] = value
        position += count
        value = 1 - value
    return flat.reshape((height, width), order='F').astype(bool)


def yolo_polygon(mask):
    """Largest external contour, normalised to 0..1 (YOLO segmentation format)."""
    import cv2
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    epsilon = 0.002 * cv2.arcLength(contour, True)
    contour = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(contour) < 3:
        return None
    height, width = mask.shape
    return [round(float(v), 6) for x, y in contour for v in (x / width, y / height)]


def class_list(queries, instances=()):
    names = []
    for query in queries or []:
        if query.label not in names:
            names.append(query.label)
    for item in instances:
        if item['label'] not in names:
            names.append(item['label'])
    return names


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    with os.fdopen(handle, 'w', encoding='utf-8') as out:
        json.dump(data, out, indent=2, default=_json_default)
    os.replace(temp, path)


def _json_default(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'Not JSON serialisable: {type(value)}')


def export_result(folder, image, instances, query, metrics, source_path=None, queries=None):
    """Write every annotation format for one image. Returns the path of annotated.png."""
    folder = Path(folder)
    (folder / 'masks').mkdir(parents=True, exist_ok=True)
    image = image.convert('RGB')
    width, height = image.size
    queries = queries or [query]
    classes = class_list(queries, instances)
    preview = folder / 'annotated.png'
    draw_instances(image, instances).save(preview)
    image.save(folder / 'image.png')
    (folder / 'classes.txt').write_text('\n'.join(classes) + '\n', encoding='utf-8')
    coco = {'info': {'description': 'Voice/text guided annotation', 'prompt': query.raw},
            'images': [{'id': 1, 'file_name': 'image.png', 'width': width, 'height': height}],
            'categories': [{'id': i + 1, 'name': name} for i, name in enumerate(classes)],
            'annotations': []}
    yolo_lines, records = [], []
    for index, item in enumerate(instances, start=1):
        class_id = classes.index(item['label'])
        mask_file = f'masks/{index:03d}_{item["label"].replace(" ", "_")}.png'
        Image.fromarray(item['mask'].astype(np.uint8) * 255).save(folder / mask_file)
        x1, y1, x2, y2 = item['box']
        coco['annotations'].append({
            'id': index, 'image_id': 1, 'category_id': class_id + 1, 'iscrowd': 0,
            'bbox': [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
            'area': int(item['area']), 'segmentation': rle_encode(item['mask']), 'score': round(item['score'], 4)})
        polygon = yolo_polygon(item['mask'])
        if polygon:
            yolo_lines.append(' '.join([str(class_id)] + [f'{v:.6f}' for v in polygon]))
        records.append({'index': index, 'label': item['label'], 'class_id': class_id, 'box': item['box'],
                        'score': item['score'], 'mask_score': item.get('mask_score'), 'area': item['area'],
                        'mask_file': mask_file, 'color_check': item.get('color_check', {})})
    atomic_json(folder / 'coco.json', coco)
    (folder / 'image.txt').write_text('\n'.join(yolo_lines) + ('\n' if yolo_lines else ''), encoding='utf-8')
    atomic_json(folder / 'annotations.json', {
        'prompt': query.raw, 'requests': [asdict(q) for q in queries], 'source_image': str(source_path or ''),
        'classes': classes, 'instances': records, 'metrics': metrics})
    return preview


def zip_folder(folder):
    folder = Path(folder)
    return Path(shutil.make_archive(str(folder), 'zip', root_dir=folder))
