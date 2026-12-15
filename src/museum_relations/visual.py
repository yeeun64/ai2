"""Canonical artwork preprocessing and explicit visual comparison features."""

from io import BytesIO
from math import floor

import numpy as np
from PIL import Image, ImageCms, ImageOps
from scipy import ndimage


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def canonical_rgb(path):
    with Image.open(path) as opened:
        opened.load()
        image = ImageOps.exif_transpose(opened)
        icc = image.info.get("icc_profile")
        if "A" in image.getbands() or "transparency" in image.info:
            raise ValueError("Transparent canonical artwork requires a documented crop/compositing rule")
        if icc:
            rgb = ImageCms.profileToProfile(image, BytesIO(icc), ImageCms.createProfile("sRGB"),
                                            outputMode="RGB")
        else:
            if image.mode not in {"1", "L", "RGB", "P", "I;16"}:
                raise ValueError(f"Canonical image color space {image.mode} requires a documented ICC profile")
            rgb = image.convert("RGB")
        return np.asarray(rgb, dtype=np.float32) / np.float32(255.0)


def full_content_tensor(rgb, size=448, padding=MEAN, *, mean=MEAN, std=STD):
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError("A nonempty H×W×3 artwork image is required")
    if not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError("Expected finite float RGB in [0,1]")
    height, width = rgb.shape[:2]
    long_side = max(height, width)
    resized_h, resized_w = [max(1, floor(side * size / long_side + 0.5))
                            for side in (height, width)]
    channels = [np.asarray(Image.fromarray(rgb[:, :, c]).resize(
        (resized_w, resized_h), Image.Resampling.BILINEAR)) for c in range(3)]
    content = np.stack(channels, axis=-1)
    top, left = (size - resized_h) // 2, (size - resized_w) // 2
    box = (left, top, left + resized_w, top + resized_h)
    padded = np.empty((size, size, 3), dtype=np.float32)
    padded[:] = np.asarray(padding, dtype=np.float32)
    padded[top:box[3], left:box[2]] = content
    return ((padded - mean) / std).transpose(2, 0, 1).copy(), content, {
        "content_bbox_xyxy": list(box), "pad_fraction": 1 - (resized_h * resized_w) / size**2,
        "original_width": width, "original_height": height,
        "interpolation": "Pillow float32 bilinear", "icc_output": "sRGB"}


def l2_normalize(vectors, dimension=768):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[1] != dimension or not np.isfinite(vectors).all():
        raise ValueError("Nonfinite or unexpected embedding shape")
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norm == 0) or not np.isfinite(norm).all():
        raise ValueError("Embeddings have a zero or nonfinite norm")
    return vectors / norm


def cie_lab(rgb):
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    transform = np.array([[.4124564, .3575761, .1804375],
                          [.2126729, .7151522, .0721750],
                          [.0193339, .1191920, .9503041]])
    xyz = (linear @ transform.T) / np.array([.95047, 1.0, 1.08883])
    fxyz = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz * (29 / 6) ** 2 / 3 + 4 / 29)
    x, y, z = np.moveaxis(fxyz, -1, 0)
    return np.stack([116 * y - 16, 500 * (x - y), 200 * (y - z)], axis=-1)


def visual_descriptors(content, edge_threshold):
    if not np.isfinite(edge_threshold) or edge_threshold < 0:
        raise ValueError("Supply a finite, prespecified Sobel edge threshold")
    if min(content.shape[:2]) < 3:
        raise ValueError("Content must cover each of the 3×3 grid cells")
    lab = cie_lab(content)
    histograms = []
    for channel, (lower, upper) in enumerate([(0, 100), (-128, 128), (-128, 128)]):
        counts = np.histogram(np.clip(lab[..., channel], lower, upper),
                              bins=16, range=(lower, upper))[0]
        histograms.append(counts / counts.sum())
    luminance = lab[..., 0] / 100
    scale = float(luminance.std())
    relative = (luminance - luminance.mean()) / scale if scale > 1e-8 else np.zeros_like(luminance)
    grid = [float(cell.mean()) for rows in np.array_split(relative, 3, axis=0)
            for cell in np.array_split(rows, 3, axis=1)]
    dx = ndimage.sobel(luminance, axis=1, mode="reflect") / 8
    dy = ndimage.sobel(luminance, axis=0, mode="reflect") / 8
    magnitude = np.hypot(dx, dy)
    active = magnitude > edge_threshold
    angles = np.mod(np.arctan2(dy, dx), np.pi)
    orientations = np.histogram(angles[active], bins=8, range=(0, np.pi))[0].astype(float)
    if active.any():
        orientations /= orientations.sum()
    positions = np.indices(magnitude.shape, dtype=float)
    gradient_center = None if magnitude.sum() <= 1e-12 else [
        float((positions[axis] * magnitude).sum() / magnitude.sum() / (length - 1))
        for axis, length in enumerate(magnitude.shape)]
    return {"lab_histograms": np.stack(histograms), "lab_mean": lab.mean(axis=(0, 1)),
            "lab_std": lab.std(axis=(0, 1)), "grid": np.array(grid), "edge_density": active.mean(),
            "orientations": orientations, "gradient_center": gradient_center}


def pair_distance(left, right):
    p, q = left["lab_histograms"], right["lab_histograms"]
    a, b = left["orientations"], right["orientations"]
    product_of_norms = np.linalg.norm(a) * np.linalg.norm(b)
    centers = [item["gradient_center"] for item in (left, right)]
    return {"lab_histogram": [float(0.5 * np.sum((p - q)**2 / (p + q + 1e-12), axis=1).mean())],
            "lab_moments": np.concatenate([np.abs(left[var] - right[var])
                                           for var in ("lab_mean", "lab_std")]).tolist(),
            "relative_luminance_grid": [float(np.abs(left["grid"] - right["grid"]).mean())],
            "edges": [float(1 - a @ b / product_of_norms) if product_of_norms else None,
                      float(abs(left["edge_density"] - right["edge_density"]))],
            "gradient_center": [float(np.linalg.norm(np.subtract(*centers)))
                                if all(center is not None for center in centers) else None]}
