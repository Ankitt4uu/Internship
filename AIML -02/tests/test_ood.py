import numpy as np
from ml.ood import looks_like_xray


def test_blank_rejected():
    assert not looks_like_xray(np.zeros((64, 64)))


def test_plausible_accepted():
    rng = np.random.default_rng(1)
    assert looks_like_xray(np.clip(rng.normal(0.4, 0.15, (64, 64)), 0, 1))
