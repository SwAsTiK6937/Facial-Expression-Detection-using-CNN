import numpy as np
import pytest

keras = pytest.importorskip("keras")

from fer_model import EMOTIONS, apply_correction, build_model


def test_build_model_shapes():
    model = build_model()
    out = model(np.zeros((2, 48, 48, 1), dtype="float32"))
    assert out.shape == (2, len(EMOTIONS))
    np.testing.assert_allclose(np.asarray(out).sum(axis=1), 1.0, rtol=1e-5)


def test_apply_correction_renormalises():
    probs = np.array([[0.5, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05]], dtype="float32")
    corr = np.array([1, 2, 1, 1, 1, 1, 1], dtype="float32")
    out = apply_correction(probs, corr)
    np.testing.assert_allclose(out.sum(axis=1), 1.0, rtol=1e-6)
    assert out[0, 1] > probs[0, 1]


def test_apply_correction_none_is_identity():
    probs = np.random.default_rng(0).dirichlet(np.ones(7), size=3).astype("float32")
    assert apply_correction(probs, None) is probs
