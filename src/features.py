"""Handcrafted image descriptors for the classical (non-deep) pipeline."""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from skimage.feature import hog, local_binary_pattern

from .common import FEAT_DIR, load_split

HOG_KW = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys")
LBP_P, LBP_R, LBP_GRID = 8, 1, 4


def _hog(img):
    return hog(img, **HOG_KW).astype(np.float32)


def _lbp(img):
    """Uniform LBP codes histogrammed on a LBP_GRID x LBP_GRID spatial grid."""
    codes = local_binary_pattern(img, LBP_P, LBP_R, method="uniform")
    n_bins = LBP_P + 2
    h, w = img.shape
    ch, cw = h // LBP_GRID, w // LBP_GRID
    feats = []
    for r in range(LBP_GRID):
        for c in range(LBP_GRID):
            cell = codes[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
            hist, _ = np.histogram(cell, bins=n_bins, range=(0, n_bins))
            feats.append(hist / cell.size)
    return np.concatenate(feats).astype(np.float32)


def hog_features(imgs):
    return np.stack(Parallel(n_jobs=-1)(delayed(_hog)(im) for im in imgs))


def lbp_features(imgs):
    return np.stack(Parallel(n_jobs=-1)(delayed(_lbp)(im) for im in imgs))


def pixel_features(imgs):
    return imgs.reshape(len(imgs), -1).astype(np.float32) / 255.0


FEATURE_SETS = ("pixels", "hog", "lbp", "hog+lbp")


def get_features(name: str, split: str, size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, y) for a feature set; HOG/LBP are cached on disk."""
    imgs, y = load_split(split, size)
    if name == "pixels":
        return pixel_features(imgs), y
    if name == "hog+lbp":
        return np.hstack([get_features("hog", split, size)[0], get_features("lbp", split, size)[0]]), y
    cache = FEAT_DIR / f"{name}_{split}_{size}.npy"
    if cache.exists():
        return np.load(cache), y
    X = {"hog": hog_features, "lbp": lbp_features}[name](imgs)
    np.save(cache, X)
    return X, y
