"""Depth-aware underwater colour restoration (a simplified Sea-thru) for the colour check.

Water changes colour in two ways that grow with distance (Akkaynak & Treibitz, Sea-thru, CVPR 2019):
  * backscatter - light scattered towards the camera adds a blue/green haze, B(z) = B_inf (1 - exp(-b z));
  * attenuation - the object's own light fades, red fastest, so far objects lose more red than near ones.
A single gray-world white balance (what the colour check used so far) applies the same correction everywhere.

Here, per image:
  1. relative distance from a monocular depth model (Depth Anything V2 Small; only the ordering matters);
  2. backscatter: in each distance bin the darkest pixels (1st percentile of brightness) are nearly pure
     backscatter; B_inf and b are fitted per colour channel to those points;
  3. the direct signal D = I - B(z) is white-balanced separately in each distance bin (gray world on mid-tones),
     with the gains smoothed over distance - stronger red gain for far objects.
The result replaces the plain white-balanced image in SceneColor when restoration is enabled.
"""

import numpy as np

DEPTH_REPO = 'depth-anything/Depth-Anything-V2-Small-hf'
BINS = 10


class DepthModel:
    def __init__(self, device='cuda', cache_dir=None, offline=False):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        from .annotation import model_path
        from .cli_common import HUB
        path = model_path(DEPTH_REPO, cache_dir or HUB, offline)
        self.torch, self.device = torch, device
        self.processor = AutoImageProcessor.from_pretrained(path)
        self.model = AutoModelForDepthEstimation.from_pretrained(path).to(device).eval()

    def relative_distance(self, rgb):
        """0 = nearest, 1 = farthest (from the model's relative inverse depth)."""
        import cv2
        from PIL import Image
        inputs = self.processor(images=Image.fromarray(rgb), return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            disparity = self.model(**inputs).predicted_depth[0].float().cpu().numpy()
        disparity = cv2.resize(disparity, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        lo, hi = np.percentile(disparity, [1, 99])
        near = np.clip((disparity - lo) / max(hi - lo, 1e-6), 0, 1)
        return 1.0 - near


_MODELS = {}


def depth_model(device):
    if device not in _MODELS:
        _MODELS[device] = DepthModel(device)
    return _MODELS[device]


def _fit_backscatter(z, values):
    """Fit B(z) = a (1 - exp(-b z)) + c to (distance, darkest-pixel value) points; fall back to interpolation."""
    from scipy.optimize import curve_fit
    try:
        params, _ = curve_fit(lambda x, a, b, c: a * (1 - np.exp(-b * x)) + c, z, values,
                              p0=[max(values.max(), 1e-3), 2.0, 0.0], bounds=([0, 0.01, -0.2], [1.5, 20, 0.5]),
                              maxfev=4000)
        return lambda x: params[0] * (1 - np.exp(-params[1] * x)) + params[2]
    except (RuntimeError, ValueError):
        return lambda x: np.interp(x, z, values)


def restore(rgb, distance, strength=1.0, near_offset=0.5, attenuation=True):
    """Restored RGB (uint8) from an image and its relative distance map (0 near .. 1 far).

    near_offset: the nearest object's water path as a share of the farthest (relative depth has no scale, and
    even the nearest fish is seen through some water). 1.0 = the same correction everywhere.
    attenuation=False: remove backscatter only, then one global white balance."""
    image = rgb.astype(np.float32) / 255.0
    z = near_offset + (1.0 - near_offset) * distance.astype(np.float32)
    edges = np.quantile(z, np.linspace(0, 1, BINS + 1))
    brightness = image.sum(axis=2)
    centres, dark = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (z >= lo) & (z <= hi)
        if sel.sum() < 50:
            continue
        threshold = np.percentile(brightness[sel], 1)
        darkest = image[sel & (brightness <= threshold)]
        if len(darkest):
            centres.append(float(z[sel].mean()))
            dark.append(darkest.mean(axis=0))
    direct = image.copy()
    if len(centres) >= 3:
        centres, dark = np.array(centres), np.array(dark)
        for c in range(3):
            direct[..., c] -= strength * _fit_backscatter(centres, dark[:, c])(z)
    direct = np.clip(direct, 0, None)
    # Attenuation: how each channel's mid-tone brightness falls with distance, D_c(z) ~ J_c exp(-beta_c z).
    # One robust line per channel across all distance bins (Theil-Sen on log means), so a bin that happens to be
    # full of fish cannot bend the correction (a per-bin white balance turned yellow fish white).
    from scipy.stats import theilslopes
    gz, logs = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (z >= lo) & (z <= hi)
        pix = direct[sel]
        if len(pix) < 200:
            continue
        luma = pix.mean(axis=1)
        mid = pix[(luma >= np.percentile(luma, 5)) & (luma <= np.percentile(luma, 95))]
        gz.append(float(z[sel].mean()))
        logs.append(np.log(mid.mean(axis=0) + 1e-3))
    if len(gz) >= 3 and attenuation:
        gz, logs = np.array(gz), np.array(logs)
        slopes = np.array([theilslopes(logs[:, c], gz)[0] for c in range(3)])
        beta = np.clip(-(slopes - slopes.max()), 0, 4)     # relative fading vs the best-kept channel
        direct *= np.exp(strength * beta[None, None, :] * z[..., None])
    # One global white balance on the depth-compensated image.
    from .annotation import balance
    lo, hi = np.percentile(direct, [0.5, 99.5])
    scaled = np.clip((direct - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    return balance(scaled)


def restore_image(rgb, device='cuda', **options):
    return restore(rgb, depth_model(device).relative_distance(rgb), **options)
