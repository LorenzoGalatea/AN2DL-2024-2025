"""Shared data loading and Kaggle export for the two recovered U-Nets."""

import csv
from pathlib import Path

import numpy as np


# Indices from 058.ipynb apply only to the original course ordering.
EXCLUDED = [
    62, 79, 125, 139, 142, 147, 152, 156, 170, 210, 217, 266, 289, 299, 313, 339,
    348, 365, 412, 417, 426, 450, 461, 536, 552, 669, 675, 741, 799, 802, 808, 820,
    821, 849, 863, 890, 909, 942, 971, 1005, 1047, 1057, 1079, 1082, 1092, 1095, 1106,
    1119, 1125, 1177, 1194, 1124, 1247, 1248, 1258, 1261, 1262, 1306, 1324, 1365, 1370,
    1443, 1449, 1508, 1509, 1519, 1551, 1584, 1588, 1628, 1637, 1693, 1736, 1767, 1768,
    1782, 1804, 1813, 1816, 1834, 1839, 1889, 1925, 1942, 1975, 1979, 2000, 2002, 2086,
    2096, 2110, 2111, 2151, 2161, 2222, 2235, 2239, 2242, 2301, 2307, 2350, 2361, 2365,
    2372, 2414, 2453, 2552, 2535, 2561, 2609, 2614
]


def normalize(images):
    if images.ndim == 3:
        images = images[..., None]
    if images.shape[1:] != (64, 128, 1) or not np.isfinite(images).all():
        raise ValueError("Expected finite grayscale images of size 64 × 128")
    if images.min() < 0 or images.max() > 255:
        raise ValueError("Expected intensities in [0, 255]")
    return images.astype("float32") / 255.0


def load_data(path, variant):
    """Read the original course NPZ or an already cleaned image/mask pair."""
    if variant not in ("focal", "dilated"):
        raise ValueError("Unknown U-Net variant")
    with np.load(path, allow_pickle=False) as data:
        if "training_set" in data:
            pairs = data["training_set"]
            if pairs.shape != (2615, 2, 64, 128):
                raise ValueError("Expected the original course order and shape")
            images, masks = pairs[:, 0], pairs[:, 1]
            if variant == "focal":
                # Copiato matched the repeated outlier mask at position 79.
                keep = np.any(masks != masks[79], axis=(1, 2))
                if keep.sum() != 2505:
                    raise ValueError("Unexpected outlier count. Check dataset order.")
                images, masks = images[keep], masks[keep]
            else:
                images = np.delete(images, EXCLUDED, axis=0)
                masks = np.delete(masks, EXCLUDED, axis=0)
        else:
            images, masks = data["images"], data["masks"]
    if masks.ndim == 4 and masks.shape[-1] == 1:
        masks = masks[..., 0]
    if masks.shape != (len(images), 64, 128) or not np.isin(masks, range(5)).all():
        raise ValueError("Expected matching masks with class IDs 0–4")
    return normalize(images), masks.astype("int32")


def export_submission(model, source, destination, batch_size=32):
    """Predict in batches and write a row for each unlabeled competition image."""
    with np.load(source, allow_pickle=False) as data:
        test = data["test_set"]
    with Path(destination).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", *range(64 * 128)])
        for start in range(0, len(test), batch_size):
            batch = normalize(test[start:start + batch_size])
            masks = model(batch, training=False).numpy().argmax(axis=-1)
            for i, mask in enumerate(masks, start):
                writer.writerow([i, *mask.ravel()])
