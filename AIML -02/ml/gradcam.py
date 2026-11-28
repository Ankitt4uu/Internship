import numpy as np, torch
from monai.visualize import GradCAM


def make_cam(model):
    if hasattr(model, "class_layers"):
        return GradCAM(nn_module=model, target_layers="class_layers.relu")
    if hasattr(model, "_conv_head"):
        return GradCAM(nn_module=model, target_layers="_conv_head")
    # Generic fallback: last convolutional layer
    for name, module in reversed(list(model.named_modules())):
        if isinstance(module, torch.nn.Conv2d):
            return GradCAM(nn_module=model, target_layers=name)
    return GradCAM(nn_module=model, target_layers="class_layers.relu")


def heatmap(cam, x, class_idx):
    h = cam(x=x, class_idx=class_idx)[0, 0].detach().cpu().numpy()
    h = h - h.min(); return h / (h.max() + 1e-8)


def deletion_curve(model, x, hm, class_idx, steps=10):
    """Faithfulness check: mask the most-salient pixels first; a faithful map makes the
    class probability drop fast. Returns list of probabilities (length steps+1)."""
    import torch.nn.functional as F
    model.eval()
    H, W = x.shape[-2:]
    hm_t = F.interpolate(torch.tensor(hm)[None, None], size=(H, W), mode="bilinear")[0, 0]
    order = torch.argsort(hm_t.flatten(), descending=True)
    probs, xm = [], x.clone()
    flat = xm.view(1, 1, -1)
    n = flat.shape[-1]
    for s in range(steps + 1):
        with torch.no_grad():
            probs.append(float(torch.sigmoid(model(xm))[0, class_idx]))
        k = int(n * (s + 1) / steps)
        flat[..., order[:k]] = x.min()
    return probs
