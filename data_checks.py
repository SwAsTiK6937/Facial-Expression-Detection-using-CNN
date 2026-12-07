"""Leakage checks for train/test splits of image datasets.

The baseline in this repo oversampled minority classes by duplicating images
*before* splitting, so copies of the same image ended up in both train and test.
These helpers make that mistake detectable, and show the safe order of operations.
"""
import hashlib

import numpy as np


def image_hashes(images: np.ndarray) -> list[str]:
    """One SHA-1 per image, computed from its raw bytes (exact-duplicate detection)."""
    images = np.ascontiguousarray(images)
    return [hashlib.sha1(img.tobytes()).hexdigest() for img in images]


def overlap_fraction(train: np.ndarray, test: np.ndarray) -> float:
    """Fraction of test images that have an exact copy somewhere in the training set."""
    if len(test) == 0:
        return 0.0
    seen = set(image_hashes(train))
    return sum(h in seen for h in image_hashes(test)) / len(test)


def oversample(x: np.ndarray, y: np.ndarray, rng: np.random.Generator):
    """Duplicate minority-class samples at random until every class matches the largest one."""
    classes, counts = np.unique(y, return_counts=True)
    target = counts.max()
    idx = []
    for c, n in zip(classes, counts):
        members = np.flatnonzero(y == c)
        idx.extend(members)
        idx.extend(rng.choice(members, target - n, replace=True))
    idx = rng.permutation(np.asarray(idx))
    return x[idx], y[idx]


def split(x: np.ndarray, y: np.ndarray, test_size: float, rng: np.random.Generator):
    """Random train/test split."""
    order = rng.permutation(len(x))
    cut = int(round(len(x) * (1 - test_size)))
    tr, te = order[:cut], order[cut:]
    return x[tr], y[tr], x[te], y[te]


def leak_free_split(x, y, test_size, rng):
    """Split first, then oversample the training part only: the test set stays untouched."""
    x_tr, y_tr, x_te, y_te = split(x, y, test_size, rng)
    x_tr, y_tr = oversample(x_tr, y_tr, rng)
    return x_tr, y_tr, x_te, y_te
