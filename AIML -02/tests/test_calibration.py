import numpy as np
from ml.calibrate import ece, fit_temperature


def test_ece_perfect():
    p = np.array([0.0] * 50 + [1.0] * 50); y = p.copy()
    assert ece(p, y) < 1e-6


def test_temperature_reduces_overconfidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=(2000, 1)).astype("float32")
    logits = ((2 * y - 1) * 1.0 + rng.normal(0, 2, y.shape)) * 4  # overconfident
    sig = lambda z: 1 / (1 + np.exp(-z))
    T = fit_temperature(logits.astype("float32"), y)
    assert T > 1 and ece(sig(logits / T), y) < ece(sig(logits), y)
