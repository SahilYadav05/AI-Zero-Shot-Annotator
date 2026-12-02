"""Grounding DINO + SAM 2.1 (+ CLIP colour verification) image annotation engine.

Pipeline (same idea as LangSAM):  text -> Grounding DINO boxes -> SAM 2.1 masks
-> colour check (white-balanced HSV + CLIP zero-shot) -> quantity / position selection.
"""
from pathlib import Path
import os
import time

import numpy as np
from PIL import Image

from .cli_common import HUB
from .prompts import Query

DETECTORS = {'tiny': 'IDEA-Research/grounding-dino-tiny', 'base': 'IDEA-Research/grounding-dino-base'}
SEGMENTERS = {'tiny': 'facebook/sam2.1-hiera-tiny', 'small': 'facebook/sam2.1-hiera-small',
              'base': 'facebook/sam2.1-hiera-base-plus', 'large': 'facebook/sam2.1-hiera-large'}
CLIP_MODELS = {'base': 'laion/CLIP-ViT-B-32-laion2B-s34B-b79K', 'large': 'openai/clip-vit-large-patch14'}
WEIGHT_PATTERNS = ['*.json', '*.safetensors', '*.txt', '*.model', 'merges.txt', 'vocab.*']
IGNORE_PATTERNS = ['open_clip*', '*.pt', '*.bin', '*.h5', '*.msgpack', '*.onnx']
CLIP_PALETTE = ['red', 'orange', 'yellow', 'green', 'blue', 'purple', 'pink', 'brown', 'black', 'white', 'gray', 'silver']


def resolve_device(device='auto'):
    import torch
    if device == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        print('[device] CUDA requested but not available; using CPU.')
        return 'cpu'
    return device


def model_path(repo, cache_dir=HUB, offline=False):
    """Plain local folder with a Hub repo's config + safetensors weights. Downloads on first use.

    Files are stored as ordinary files under .models/hub/<owner>--<name>/ (no symlinks),
    so the whole project folder can be zipped and copied to another machine.
    """
    folder = Path(cache_dir) / repo.replace('/', '--')
    if (folder / 'config.json').is_file() and any(folder.glob('*.safetensors')):
        return str(folder)
    if offline or os.environ.get('HF_HUB_OFFLINE') == '1':
        raise RuntimeError(f'{repo} is not downloaded yet. Run once with internet: python voice_annotator.py prepare')
    from huggingface_hub import snapshot_download
    print(f'[models] Downloading {repo} (first run only)...', flush=True)
    snapshot_download(repo, local_dir=str(folder), allow_patterns=WEIGHT_PATTERNS, ignore_patterns=IGNORE_PATTERNS)
    if not any(folder.glob('*.safetensors')):
        raise RuntimeError(f'Download of {repo} did not include weights. Check your internet connection and retry.')
    return str(folder)


class Annotator:
    """Holds the detector, segmenter and colour verifier. Load once, reuse for many prompts."""

    def __init__(self, cache_dir=HUB, device='auto', offline=False, detector='tiny', segmenter='tiny',
                 clip='base'):
        import torch
        from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor)
        self.device = resolve_device(device)
        self.dtype = torch.float32
        self.cache_dir = Path(cache_dir)
        self.offline = offline
        self.detector_name = DETECTORS.get(detector, detector)
        self.segmenter_name = SEGMENTERS.get(segmenter, segmenter)
        started = time.perf_counter()
        print(f'[models] Loading {self.detector_name} + {self.segmenter_name} on {self.device}...', flush=True)
        path = model_path(self.detector_name, cache_dir, offline)
        self.dino_processor = AutoProcessor.from_pretrained(path)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(path).to(self.device).eval()
        path = model_path(self.segmenter_name, cache_dir, offline)
        self.sam_processor = Sam2Processor.from_pretrained(path)
        self.sam = Sam2Model.from_pretrained(path).to(self.device).eval()
        self.clip_name = None
        if clip:
            from transformers import CLIPModel, CLIPProcessor
            self.clip_name = CLIP_MODELS.get(clip, clip)
            path = model_path(self.clip_name, cache_dir, offline)
            self.clip_processor = CLIPProcessor.from_pretrained(path)
            self.clip = CLIPModel.from_pretrained(path).to(self.device).eval()
            self._clip_text_cache = {}
        torch.set_grad_enabled(False)
        print(f'[models] Ready in {time.perf_counter() - started:.1f}s', flush=True)

    # ------------------------------------------------------------------ detection
    def detect(self, image, phrases, box_threshold=.25, text_threshold=.2, noun=None):
        """Grounding DINO boxes for the phrases. Returns (boxes xyxy, scores, labels).

        With `noun`, every box must also be grounded on the noun's own tokens: "orange fish" must not
        return an orange can that only matched the word "orange".
        """
        import torch
        text = ' '.join(p.strip().rstrip('.') + '.' for p in phrases)
        inputs = self.dino_processor(images=image, text=text, return_tensors='pt').to(self.device)
        with torch.inference_mode():
            outputs = self.dino(**inputs)
        probs = outputs.logits.sigmoid()[0]                   # (queries, tokens)
        tokens = inputs.input_ids[0].tolist()
        special = set(self.dino_processor.tokenizer.all_special_ids) | set(
            self.dino_processor.tokenizer.convert_tokens_to_ids(['.']))
        text_tokens = torch.tensor([t not in special for t in tokens] + [False] * (probs.shape[1] - len(tokens)),
                                   device=probs.device)
        scores = (probs * text_tokens).max(dim=1).values
        if noun:
            noun_ids = set(self.dino_processor.tokenizer(noun, add_special_tokens=False).input_ids)
            noun_tokens = torch.tensor([t in noun_ids for t in tokens] + [False] * (probs.shape[1] - len(tokens)),
                                       device=probs.device)
            noun_scores = (probs * noun_tokens).max(dim=1).values
            keep = (scores >= box_threshold) & (noun_scores >= max(text_threshold, box_threshold * 0.8))
        else:
            keep = scores >= box_threshold
        width, height = image.size
        boxes = outputs.pred_boxes[0][keep].cpu().numpy()
        if len(boxes):
            cx, cy, w, h = boxes.T
            boxes = np.stack([(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width,
                              (cy + h / 2) * height], axis=1).clip(0, [width, height, width, height])
        else:
            boxes = np.zeros((0, 4))
        kept = scores[keep].cpu().numpy()
        return boxes, kept, [noun or text] * len(kept)

    # ------------------------------------------------------------------ segmentation
    def segment(self, image, boxes):
        import torch
        if len(boxes) == 0:
            return np.zeros((0, image.size[1], image.size[0]), bool), np.zeros(0)
        masks, scores = [], []
        for start in range(0, len(boxes), 16):   # bounded batch keeps CPU memory stable
            batch = [[float(v) for v in box] for box in boxes[start:start + 16]]
            inputs = self.sam_processor(images=image, input_boxes=[batch], return_tensors='pt').to(self.device)
            with torch.inference_mode():
                outputs = self.sam(**inputs, multimask_output=False)
            result = self.sam_processor.post_process_masks(outputs.pred_masks.cpu(), inputs['original_sizes'])[0]
            masks.append(result[:, 0].numpy() > 0)
            scores.append(outputs.iou_scores.cpu().numpy().reshape(len(batch), -1)[:, 0])
        return np.concatenate(masks), np.concatenate(scores)

    def segment_points(self, image, points):
        """One mask from click points [(x, y, positive), ...] - used to draw missed objects by hand."""
        import torch
        if not points:
            return None
        coords = [[[[float(x), float(y)] for x, y, _ in points]]]
        labels = [[[1 if positive else 0 for _, _, positive in points]]]
        inputs = self.sam_processor(images=image, input_points=coords, input_labels=labels,
                                    return_tensors='pt').to(self.device)
        single = len(points) == 1        # one click is ambiguous (part vs whole): let SAM offer 3 and pick
        with torch.inference_mode():
            outputs = self.sam(**inputs, multimask_output=single)
        result = self.sam_processor.post_process_masks(outputs.pred_masks.cpu(), inputs['original_sizes'])[0][0]
        scores = outputs.iou_scores.cpu().numpy().reshape(-1)
        return result[int(np.argmax(scores)) if single else 0].numpy() > 0

    # ------------------------------------------------------------------ CLIP colour verification
    def clip_color_probs(self, scene, mask, box, noun):
        """CLIP zero-shot colour probabilities for the raw and the white-balanced object crop."""
        import torch
        if not self.clip_name:
            return {}
        if noun not in self._clip_text_cache:
            prompts = [f'a photo of a {c} {noun}' for c in CLIP_PALETTE]
            tokens = self.clip_processor(text=prompts, return_tensors='pt', padding=True).to(self.device)
            with torch.inference_mode():
                text = self.clip.get_text_features(**tokens)
            self._clip_text_cache[noun] = text / text.norm(dim=-1, keepdim=True)
        crops = [masked_crop(scene.rgb, mask, box), masked_crop(scene.balanced, mask, box)]
        pixels = self.clip_processor(images=crops, return_tensors='pt').to(self.device)
        with torch.inference_mode():
            features = self.clip.get_image_features(**pixels)
            features = features / features.norm(dim=-1, keepdim=True)
            probs = (self.clip.logit_scale.exp() * features @ self._clip_text_cache[noun].T).softmax(-1).cpu().numpy()
        raw = {c: float(p) for c, p in zip(CLIP_PALETTE, probs[0])}
        balanced = {c: float(p) for c, p in zip(CLIP_PALETTE, probs[1])}
        return {'raw': raw, 'balanced': balanced, 'raw_rank': sorted(raw, key=raw.get, reverse=True)[:3],
                'balanced_rank': sorted(balanced, key=balanced.get, reverse=True)[:3]}


# ====================================================================== colour heuristics
def balance(rgb, return_gains=False):
    """Robust gray-world white balance (mid-tone pixels only).

    Underwater and aquarium scenes have strong blue/green casts that make white or silver fish look blue.
    Scaling each channel so mid-tones average to gray restores their neutral appearance.
    """
    pixels = rgb.reshape(-1, 3).astype(np.float32)
    luma = pixels.mean(axis=1)
    low, high = np.percentile(luma, [5, 95])
    selected = pixels[(luma >= low) & (luma <= high)]
    means = (selected if len(selected) > 100 else pixels).mean(axis=0) + 1.0
    gains = np.clip(means.mean() / means, 0.5, 6.0)
    balanced = np.clip(rgb.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    return (balanced, gains) if return_gains else balanced


gray_world = balance   # backwards-compatible name


def vivid_warm_share(rgb):
    """Share of clearly saturated red / orange / yellow pixels (OpenCV HSV: H<35 or H>=168, S and V >= 100)."""
    import cv2
    hsv = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return float(((s >= 100) & (v >= 100) & ((h < 35) | (h >= 168))).mean())


class SceneColor:
    """Per-image colour statistics shared by every candidate in that image."""

    def __init__(self, rgb, restored=None):
        """restored: an alternative corrected image (e.g. underwater.restore) used instead of the gray-world
        white balance; the cast strength is still measured on the original image."""
        import cv2
        self.rgb = rgb
        self.balanced, gains = balance(rgb, return_gains=True)
        if restored is not None:
            self.balanced = restored
        self.cast_strength = float(gains.max() / gains.min())   # >1.8: strong underwater/aquarium colour cast
        # Water absorbs red light first, so under a real underwater cast there are almost no vivid red, orange
        # or yellow pixels. If they are present the light is not tinted: the "cast" is a large blue or green
        # background (a bright aquarium backdrop), and gray-world balancing would push every fish towards
        # pink. Then the image is used as it is. (No evaluation clip or image meets this condition.)
        self.vivid_warm = vivid_warm_share(rgb)
        self.cast_overridden = restored is None and self.cast_strength > 2.0 and self.vivid_warm >= 0.03
        if self.cast_overridden:
            self.balanced, self.cast_strength = np.asarray(rgb).copy(), 1.0
        lab = cv2.cvtColor(self.balanced, cv2.COLOR_RGB2LAB).astype(np.float32)
        self.lightness = lab[..., 0]
        self.chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
        self.scene_lightness = float(np.median(self.lightness))
        self.scene_chroma = float(np.median(self.chroma))
        self.hsv_raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        self.hsv_bal = cv2.cvtColor(self.balanced, cv2.COLOR_RGB2HSV)
        self.bright_raw = max(130.0, float(np.percentile(self.hsv_raw[..., 2], 70)))
        self.bright_bal = max(130.0, float(np.percentile(self.hsv_bal[..., 2], 70)))

    def describe(self, mask):
        """Colour evidence for one object mask."""
        import cv2
        m = mask.astype(np.uint8)
        if m.sum() > 400:   # ignore boundary pixels that mostly show background
            eroded = cv2.erode(m, np.ones((5, 5), np.uint8))
            if eroded.sum() > 0.3 * m.sum():
                m = eroded
        m = m.astype(bool)
        if not m.any():
            return {'fractions': {}, 'delta_lightness': 0.0, 'chroma': 0.0, 'scene_chroma': self.scene_chroma}
        raw = _hue_fractions(self.hsv_raw[m], self.bright_raw)
        bal = _hue_fractions(self.hsv_bal[m], self.bright_bal)
        fractions = {c: round(max(raw[c], bal[c]), 4) for c in raw}
        # Clearly saturated colour patches (white-balanced), as a share of the whole object: the red of a
        # red-and-white koi, not the faint tint a cast or reflections leave on a white or gray surface.
        hsv = self.hsv_bal[m]
        vivid = hsv[(hsv[:, 1] >= 90) & (hsv[:, 2] >= 70)]
        share = len(vivid) / max(1, len(hsv))
        saturated = {c: round(v * share, 4) for c, v in _hue_fractions(vivid, 255).items()
                     if c in CHROMATIC} if len(vivid) else {}
        # Strong casts make colour correction imprecise (yellow can come out orange): neighbouring warm hues.
        # Red stays strict - otherwise every warm-tinted yellow fish in blue water also counts as red.
        warm = {'yellow': ['yellow', 'orange'], 'orange': ['orange', 'yellow', 'red'], 'red': ['red'],
                'gold': ['gold']}
        corrected = {c: round(sum(bal[n] for n in names), 4) for c, names in warm.items()} \
            if self.cast_strength > 1.8 else {}
        return {'fractions': fractions, 'balanced_fractions': {c: round(v, 4) for c, v in bal.items()},
                'saturated_fractions': saturated, 'cast_corrected': corrected, 'cast_strength': round(self.cast_strength, 2),
                'delta_lightness': round(float(self.lightness[m].mean()) - self.scene_lightness, 2),
                'lightness': round(float(self.lightness[m].mean()), 2),
                'chroma': round(float(self.chroma[m].mean()), 2), 'scene_chroma': round(self.scene_chroma, 2)}


def _hue_fractions(hsv, bright):
    """Fraction of pixels per named colour (OpenCV HSV: H 0-179, S/V 0-255)."""
    if len(hsv) == 0:
        return {c: 0.0 for c in COLOR_NAMES}
    h, s, v = hsv[:, 0].astype(np.int32), hsv[:, 1].astype(np.int32), hsv[:, 2].astype(np.int32)
    black = v < 50
    white = (~black) & (s < 70) & (v >= bright)
    gray = (~black) & (~white) & (s < 45)
    chroma = ~(black | white | gray)
    red = chroma & ((h < 8) | (h >= 168))
    brown = chroma & (h >= 5) & (h < 25) & (v < 140)
    orange = chroma & (h >= 8) & (h < 21) & ~brown
    yellow = chroma & (h >= 21) & (h < 35)
    green = chroma & (h >= 35) & (h < 85)
    blue = chroma & (h >= 85) & (h < 130)
    purple = chroma & (h >= 130) & (h < 150)
    pink = chroma & (((h >= 150) & (h < 168)) | (((h < 8) | (h >= 168)) & (s < 140) & (v > 170)))
    n = float(len(hsv))
    out = {'red': red.sum() / n, 'orange': orange.sum() / n, 'yellow': yellow.sum() / n, 'green': green.sum() / n,
           'blue': blue.sum() / n, 'purple': purple.sum() / n, 'pink': pink.sum() / n, 'brown': brown.sum() / n,
           'black': black.sum() / n, 'white': white.sum() / n, 'gray': gray.sum() / n}
    out['silver'] = out['gray'] + out['white']
    out['gold'] = out['yellow'] + out['orange']
    return {k: float(val) for k, val in out.items()}


COLOR_NAMES = ['red', 'orange', 'yellow', 'green', 'blue', 'purple', 'pink', 'brown', 'black', 'white', 'gray',
               'silver', 'gold']
NEUTRAL_LIGHT = ('white', 'silver', 'gray')


def pixel_color_fractions(rgb, mask):
    """Colour fractions of one mask (convenience wrapper used by tests)."""
    return SceneColor(rgb).describe(mask)['fractions']


def masked_crop(image, mask, box, pad=0.12):
    """Crop around the object with the background greyed out, so CLIP judges the object's colour."""
    rgb = np.asarray(image)
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    w, h = x2 - x1, y2 - y1
    x1, y1 = max(0, int(x1 - pad * w)), max(0, int(y1 - pad * h))
    x2, y2 = min(rgb.shape[1], int(x2 + pad * w) + 1), min(rgb.shape[0], int(y2 + pad * h) + 1)
    crop = rgb[y1:y2, x1:x2].astype(np.float32)
    if crop.size == 0:
        return Image.fromarray(rgb)
    keep = mask[y1:y2, x1:x2][..., None]
    crop = np.where(keep, crop, 0.35 * crop + 0.65 * 128)
    return Image.fromarray(crop.astype(np.uint8))


# ====================================================================== category check
# Grounding DINO always returns the closest-looking things, even when the named object is absent ("human" on a
# road gives cars). A CLIP check against everyday object names catches that: the requested word must rank among
# the top CATEGORY_RANK names. The vocabulary is the 80 COCO classes plus common animals, not tuned to any clip.
COMMON_OBJECTS = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
    'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'hair drier', 'toothbrush', 'fish', 'shark', 'turtle', 'crab', 'jellyfish', 'hippopotamus', 'lion', 'tiger',
    'monkey', 'deer', 'rock', 'tree', 'building', 'road']
SAME_THING = [{'person', 'human', 'people', 'man', 'woman', 'child', 'kid', 'boy', 'girl', 'diver', 'swimmer'},
              {'car', 'vehicle', 'automobile', 'taxi', 'van'}, {'hippopotamus', 'hippo'},
              {'fish', 'koi', 'goldfish', 'carp', 'seabream', 'clownfish'}, {'couch', 'sofa'},
              {'cell phone', 'phone', 'mobile phone', 'smartphone'}, {'tv', 'television', 'monitor', 'screen'}]
CATEGORY_RANK = 5
CATEGORY_CHECK = False   # experimental, off: it also rejects some real objects (see selfcorrect.DEFAULT_OPTIONS)


def category_labels(noun):
    """The requested word followed by the everyday object names that are not the same thing."""
    same = next((group for group in SAME_THING if noun in group), {noun})
    return [noun] + [c for c in COMMON_OBJECTS if c not in same and c != noun]


def category_ranks(engine, crops, noun):
    """Per crop: (rank of the requested word among everyday object names, 1 = first; CLIP's top name)."""
    import torch
    if not crops or not getattr(engine, 'clip', None):
        return []
    labels = category_labels(noun)
    cache = engine.__dict__.setdefault('_category_text', {})
    if noun not in cache:
        tokens = engine.clip_processor(text=[f'a photo of a {l}' for l in labels], return_tensors='pt',
                                       padding=True).to(engine.device)
        with torch.inference_mode():
            text = engine.clip.get_text_features(**tokens)
        cache[noun] = text / text.norm(dim=-1, keepdim=True)
    pixels = engine.clip_processor(images=crops, return_tensors='pt').to(engine.device)
    with torch.inference_mode():
        image = engine.clip.get_image_features(**pixels)
        image = image / image.norm(dim=-1, keepdim=True)
        probs = (engine.clip.logit_scale.exp() * image @ cache[noun].T).softmax(-1).cpu().numpy()
    return [(int((row > row[0]).sum()) + 1, labels[int(row.argmax())]) for row in probs]


def _clip_value(probs, color, tinted=False):
    if not probs:
        return 0.0
    if color == 'white':
        # Under water / coloured light, silver and pale fish read as "gray" or "silver" to CLIP; people call
        # them white. In neutral light gray stays gray (a dark-gray car is not a white car).
        return probs.get('white', 0) + probs.get('silver', 0) + (probs.get('gray', 0) if tinted else 0)
    if color in ('silver', 'gray'):
        return probs.get('white', 0) + probs.get('gray', 0) + probs.get('silver', 0)
    if color == 'gold':
        return probs.get('yellow', 0) + probs.get('orange', 0)
    if color == 'dark':
        return probs.get('black', 0)
    return probs.get(color, 0.0)


CHROMATIC = ('red', 'orange', 'yellow', 'green', 'blue', 'purple', 'pink', 'brown')
WATER_CAST = ('blue', 'green')     # colours of the usual underwater / aquarium cast
# Colours CLIP and people use interchangeably for the same object.
CLIP_NEIGHBOURS = {'red': ('red', 'pink', 'orange'), 'orange': ('orange', 'gold', 'yellow', 'red'),
                   'yellow': ('yellow', 'gold', 'orange'), 'gold': ('gold', 'yellow', 'orange', 'brown'),
                   'pink': ('pink', 'red', 'purple'), 'purple': ('purple', 'pink', 'blue'),
                   'brown': ('brown', 'orange', 'red', 'gold'), 'blue': ('blue', 'purple'), 'green': ('green',)}
ACCENT_MIN = 0.04                  # saturated share of the object needed for a colour accent


def _clip_tops(clip_probs, tinted, depth=1):
    """CLIP's leading colours; under a water cast the raw crop's blue/green verdict is just the water."""
    raw = [c for c in clip_probs.get('raw_rank', [])[:depth] if not (tinted and c in WATER_CAST)]
    return set(clip_probs.get('balanced_rank', [])[:depth]) | set(raw)


def _clip_contradicts(clip_probs, color, tinted):
    """CLIP's top colour is a different, clearly chromatic colour (a brown coral asked for as orange).
    Gray/black/white verdicts are not a contradiction: CLIP calls dark navy or dark red objects gray."""
    allowed = CLIP_NEIGHBOURS.get(color, (color,))
    return any(top in CHROMATIC and top not in allowed for top in _clip_tops(clip_probs, tinted))


def _is_accent(evidence, clip_probs, color, tinted):
    """A mostly white/gray/black object whose only clear colour is the requested one: a red-and-white koi
    asked for as "red fish". Needs saturated patches of that colour (not a faint tint), no stronger other
    colour, and CLIP ranking the colour (or a close neighbour) in its top two."""
    saturated, bal = evidence.get('saturated_fractions'), evidence.get('balanced_fractions')
    if not saturated or not bal or color not in CHROMATIC or (tinted and color in WATER_CAST):
        return False
    if max(saturated, key=saturated.get) != color or saturated[color] < ACCENT_MIN:
        return False
    if bal.get('white', 0) + bal.get('gray', 0) + bal.get('black', 0) < 0.5:
        return False
    if clip_probs and not _clip_tops(clip_probs, tinted, depth=2) & set(CLIP_NEIGHBOURS.get(color, (color,))):
        return False
    return True


def color_decision(query, evidence, clip_probs, ratio):
    """Decide whether one object satisfies the query's colour words. Returns (accepted, details).

    Evidence is combined so a colour cast cannot hide the colour:
      1. pixel fraction (raw or white-balanced HSV) >= ratio
      2. for white/silver/gray: the object is less saturated than the scene and brighter than it
         (scene-relative test that survives blue/green underwater light); for black: much darker
      3. CLIP zero-shot on the raw and white-balanced crops, guarded by a pixel/chroma sanity check
    """
    if not query.colors:
        return True, {}
    fractions = evidence.get('fractions', {})
    delta_l, chroma = evidence.get('delta_lightness', 0.0), evidence.get('chroma', 0.0)
    scene_c = evidence.get('scene_chroma', 0.0)
    details, verdicts = {}, []
    multi = query.color_mode == 'all' and len(query.colors) > 1
    tinted = evidence.get('cast_strength', 1.0) >= 1.25
    for color in query.colors:
        need = ratio * (0.6 if multi else 1.0)
        frac = fractions.get(color, 0.0)
        clip_value = max(_clip_value(clip_probs.get('raw', {}), color, tinted),
                         _clip_value(clip_probs.get('balanced', {}), color, tinted))
        raw_rank = clip_probs.get('raw_rank', [])
        if tinted and color in WATER_CAST and 'balanced_fractions' in evidence:
            # Under blue/green water every object looks blue/green before correction: judge the
            # cast's own colour on the white-balanced image only.
            frac = evidence['balanced_fractions'].get(color, 0.0)
            clip_value = _clip_value(clip_probs.get('balanced', {}), color, tinted)
            raw_rank = clip_probs.get('balanced_rank', [])
        reasons = []
        if frac >= need:
            # A mostly orange/red object with a few white patches is not a "white fish": for white we also
            # require low saturation overall, unless white clearly dominates (red-and-white koi).
            # A white object is also not clearly darker than its surroundings (dark car with bright windows).
            if color not in NEUTRAL_LIGHT or multi or frac >= 0.45 or (
                    chroma <= scene_c * 1.3 + 6 and (color != 'white' or delta_l >= -10)):
                reasons.append('pixels')
        if color in NEUTRAL_LIGHT and not multi:
            low_chroma = chroma <= scene_c * 1.3 + 3
            # Only under a real colour cast (water / aquarium light); in neutral light (roads, daylight)
            # white objects already show white pixels and "less saturated than the scene" is too weak.
            if tinted and low_chroma and (delta_l >= 10 or (chroma < scene_c and delta_l >= 0)
                                          or evidence.get('lightness', 0) >= 170):
                reasons.append('scene-relative')
            if clip_value >= 0.45 and chroma <= scene_c * 1.5 + 5 and (color != 'white' or delta_l >= -15):
                reasons.append('clip')
        elif color == 'black':
            if delta_l <= -25 and chroma <= scene_c * 1.3 + 3:
                reasons.append('scene-relative')
            if clip_value >= 0.4 and frac >= need * 0.3:
                reasons.append('clip')
        elif color == 'dark':
            frac = fractions.get('black', 0.0)
            if delta_l <= -12:
                reasons.append('scene-relative')
            if frac >= need:
                reasons.append('pixels')
        else:
            top = raw_rank[0] if raw_rank else None
            if (clip_value >= 0.35 or top == color) and frac >= need * 0.3:
                reasons.append('clip')
            # Pixel counts alone are not enough when CLIP clearly sees another colour: a brown coral has
            # many "orange" pixels but CLIP ranks it brown/pink/purple.
            if reasons == ['pixels'] and clip_probs and _clip_contradicts(clip_probs, color, tinted):
                reasons.remove('pixels')
            if not reasons and evidence.get('cast_corrected', {}).get(color, 0.0) >= need * 1.5:
                reasons.append('cast-corrected')
            if not reasons and not multi and _is_accent(evidence, clip_probs, color, tinted):
                reasons.append('accent')
        ok = bool(reasons)
        details[color] = {'pixel_fraction': round(frac, 3), 'clip': round(clip_value, 3), 'evidence': reasons,
                          'match': ok}
        verdicts.append(ok)
    accepted = all(verdicts) if query.color_mode == 'all' else any(verdicts)
    details['_scene'] = {'delta_lightness': delta_l, 'chroma': chroma, 'scene_chroma': scene_c}
    return accepted, details


# ====================================================================== geometry helpers
def box_iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def mask_iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def mask_box(mask):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def containment(a, b):
    """Fraction of the smaller mask that lies inside the other one."""
    smaller = min(a['area'], b['area'])
    return float(np.logical_and(a['mask'], b['mask']).sum() / smaller) if smaller else 0.0


def suppress_groups(candidates):
    """Drop 'group' masks that cover two or more separately detected objects (one box around a pair)."""
    keep = []
    for candidate in candidates:
        inside = [other for other in candidates if other is not candidate and other['area'] < 0.8 * candidate['area']
                  and np.logical_and(other['mask'], candidate['mask']).sum() >= 0.7 * other['area']]
        covered = np.zeros_like(candidate['mask'])
        for other in inside:
            covered |= other['mask']
        if len(inside) >= 2 and np.logical_and(covered, candidate['mask']).sum() >= 0.5 * candidate['area']:
            continue
        keep.append(candidate)
    return keep


def nms(boxes, scores, threshold):
    order = list(np.argsort(-scores))
    keep = []
    while order:
        i = order.pop(0)
        keep.append(i)
        order = [j for j in order if box_iou(boxes[i], boxes[j]) < threshold]
    return keep


def select(instances, query, width, height):
    """Apply a quantity / position rule to the matching instances."""
    rule = query.selection
    key = {
        'confidence': lambda d: -d['score'],
        'leftmost': lambda d: (d['box'][0] + d['box'][2]) / 2,
        'rightmost': lambda d: -(d['box'][0] + d['box'][2]) / 2,
        'topmost': lambda d: (d['box'][1] + d['box'][3]) / 2,
        'bottommost': lambda d: -(d['box'][1] + d['box'][3]) / 2,
        'largest': lambda d: -d['area'],
        'smallest': lambda d: d['area'],
        'center': lambda d: ((d['box'][0] + d['box'][2]) / 2 - width / 2) ** 2
                            + ((d['box'][1] + d['box'][3]) / 2 - height / 2) ** 2,
    }.get(rule, lambda d: -d['score'])
    ordered = sorted(instances, key=key)
    return ordered if query.quantity is None else ordered[:query.quantity]


# ====================================================================== main entry
def find_candidates(engine, image, query, cache, box_threshold=.25, text_threshold=.2, nms_threshold=.65,
                    max_objects=80):
    """Detect + segment every instance of the query's noun (cached per noun within one image)."""
    phrases = [query.object_name]
    if query.colors:
        phrases.append(' '.join(query.colors) + ' ' + query.object_name)
    key = (query.object_name, tuple(phrases), box_threshold, text_threshold)
    if key in cache:
        return cache[key]
    width, height = image.size
    boxes, scores, labels = engine.detect(image, phrases, box_threshold, text_threshold, noun=query.object_name)
    stats = {'candidate_boxes': int(len(boxes))}
    if len(boxes):
        # Drop boxes covering (almost) the whole frame - a common DINO false positive - unless nothing else.
        big = np.array([(b[2] - b[0]) * (b[3] - b[1]) > 0.92 * width * height for b in boxes])
        if big.any() and not big.all():
            boxes, scores = boxes[~big], scores[~big]
            labels = [l for l, b in zip(labels, big) if not b]
        keep = nms(boxes, scores, nms_threshold)[:max_objects]
        boxes, scores = boxes[keep], scores[keep]
        labels = [labels[i] for i in keep]
    stats['boxes_after_nms'] = int(len(boxes))
    masks, mask_scores = engine.segment(image, boxes)
    candidates = []
    min_area = max(16, int(0.00005 * width * height))
    for box, score, label, mask, mask_score in zip(boxes, scores, labels, masks, mask_scores):
        area = int(mask.sum())
        if area < min_area:
            continue
        tight = mask_box(mask) or [float(v) for v in box]
        candidates.append({'box': tight, 'detector_box': [float(v) for v in box], 'score': float(score),
                           'mask_score': float(mask_score), 'mask': mask, 'area': area,
                           'detector_label': str(label)})
    candidates = suppress_groups(candidates)
    # Remove duplicate masks of the same physical object (e.g. from noun + colour phrase).
    unique = []
    for candidate in sorted(candidates, key=lambda c: -c['score']):
        if all(mask_iou(candidate['mask'], other['mask']) < 0.8 and containment(candidate, other) < 0.85
               for other in unique):
            unique.append(candidate)
    stats['segmented_instances'] = len(unique)
    # Category check: drop objects CLIP clearly sees as something else (cars asked for as "human").
    ranks = category_ranks(engine, [masked_crop(image, c['mask'], c['box']) for c in unique],
                           query.object_name) if CATEGORY_CHECK else []
    if ranks:
        for candidate, (rank, top) in zip(unique, ranks):
            candidate['category_rank'], candidate['category_top'] = rank, top
        stats['rejected_category'] = sum(1 for c in unique if c['category_rank'] > CATEGORY_RANK)
        unique = [c for c in unique if c['category_rank'] <= CATEGORY_RANK]
    cache[key] = (unique, stats)
    return unique, stats


def annotate_requests(engine, image, queries, box_threshold=.25, text_threshold=.2, color_ratio=.25,
                      nms_threshold=.65, max_objects=80, cache=None):
    """Annotate one image for several parsed requests. Returns (PIL image, instances, metrics)."""
    started = time.perf_counter()
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    image = image.convert('RGB')
    rgb = np.asarray(image)
    scene = None
    width, height = image.size
    cache = {} if cache is None else cache
    accepted, request_metrics = [], []
    for index, query in enumerate(queries):
        candidates, stats = find_candidates(engine, image, query, cache, box_threshold, text_threshold,
                                            nms_threshold, max_objects)
        matching, rejected = [], []
        for candidate in candidates:
            if query.colors:
                scene = scene or SceneColor(rgb)
                evidence = scene.describe(candidate['mask'])
                clip_probs = engine.clip_color_probs(scene, candidate['mask'], candidate['box'], query.object_name)
                ok, details = color_decision(query, evidence, clip_probs, color_ratio)
            else:
                ok, details = True, {}
            item = dict(candidate, label=query.label, request_index=index, color_check=details)
            (matching if ok else rejected).append(item)
        chosen = select(matching, query, width, height)
        duplicates = 0
        for item in chosen:
            if any(mask_iou(item['mask'], other['mask']) > 0.85 for other in accepted):
                duplicates += 1
                continue
            accepted.append(item)
        request_metrics.append({
            'label': query.label, **stats, 'matching_instances_before_selection': len(matching),
            'rejected_color': len(rejected), 'requested_quantity': query.quantity,
            'selection_rule': query.selection,
            'quantity_shortfall': max(0, (query.quantity or 0) - len(chosen)),
            'rejected_mask_duplicates': duplicates,
            'accepted_instances': len(chosen) - duplicates,
            'rejected_examples': [{'score': round(r['score'], 3), 'box': [round(v) for v in r['box']],
                                   'color_check': r['color_check']}
                                  for r in rejected[:5]],
        })
    metrics = {'requests': request_metrics, 'accepted_instances': len(accepted),
               'elapsed_seconds': round(time.perf_counter() - started, 3), 'device': engine.device,
               'detector': engine.detector_name, 'segmenter': engine.segmenter_name,
               'color_verifier': engine.clip_name, 'box_threshold': box_threshold,
               'text_threshold': text_threshold, 'color_ratio_threshold': color_ratio,
               'nms_threshold': nms_threshold, 'image_size': [width, height]}
    return image, accepted, metrics


def combined_query(queries, transcript):
    if len(queries) == 1:
        return queries[0]
    return Query(transcript, ' + '.join(q.label for q in queries), ' + '.join(q.object_name for q in queries))
