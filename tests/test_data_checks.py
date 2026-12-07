import numpy as np
import pytest

from data_checks import leak_free_split, overlap_fraction, oversample, split


@pytest.fixture
def imbalanced():
    """Unique random 48x48 'images' with a heavy class imbalance, like FER2013's 'disgust'."""
    rng = np.random.default_rng(0)
    y = np.array([0] * 400 + [1] * 25)
    x = rng.integers(0, 256, size=(len(y), 48, 48, 1), dtype=np.uint8)
    return x, y


def test_overlap_fraction_detects_exact_copies():
    a = np.arange(4 * 4).reshape(4, 2, 2).astype(np.uint8)
    assert overlap_fraction(a, a[:2]) == 1.0
    assert overlap_fraction(a[:2], a[2:]) == 0.0
    assert overlap_fraction(a, a[:0]) == 0.0


def test_baseline_protocol_leaks(imbalanced):
    """Oversample-then-split (the original protocol) puts copies of test images in train."""
    x, y = imbalanced
    rng = np.random.default_rng(1)
    x_os, y_os = oversample(x, y, rng)
    x_tr, y_tr, x_te, y_te = split(x_os, y_os, 0.2, rng)
    minority_test = x_te[y_te == 1]
    assert overlap_fraction(x_tr, x_te) > 0.3
    assert overlap_fraction(x_tr, minority_test) > 0.9  # like 'disgust': nearly all leaked


def test_leak_free_split_has_no_overlap(imbalanced):
    x, y = imbalanced
    x_tr, y_tr, x_te, y_te = leak_free_split(x, y, 0.2, np.random.default_rng(2))
    assert overlap_fraction(x_tr, x_te) == 0.0
    _, counts = np.unique(y_tr, return_counts=True)
    assert counts.min() == counts.max()  # training set is balanced
    assert len(x_te) == round(len(x) * 0.2)  # test set is not oversampled
