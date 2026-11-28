import numpy as np


def energy_score(logits) -> float:
    """Lower (more negative) energy = more in-distribution."""
    import torch
    return float(-torch.logsumexp(logits, dim=1).mean())


def looks_like_xray(img01: np.ndarray) -> bool:
    """Cheap sanity gate before the model: reject blank / saturated / colour-noise images."""
    return 0.03 < float(img01.std()) < 0.45 and 0.05 < float(img01.mean()) < 0.95
