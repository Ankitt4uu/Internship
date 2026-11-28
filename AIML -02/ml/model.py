import torch
from monai.networks.nets import DenseNet121, EfficientNetBN
from .common import LABELS


def build_model(arch="densenet121", pretrained=False, dropout=0.2):
    arch_lower = arch.lower()
    if "efficientnet" in arch_lower:
        # MONAI EfficientNetBN: supports 2D single channel medical images
        return EfficientNetBN(model_name="efficientnet-b0", spatial_dims=2, in_channels=1,
                              num_classes=len(LABELS), dropout_rate=dropout, pretrained=pretrained)
    return DenseNet121(spatial_dims=2, in_channels=1, out_channels=len(LABELS),
                       pretrained=pretrained, dropout_prob=dropout)


def load_model(path, device="cpu", arch="densenet121"):
    m = build_model(arch=arch)
    m.load_state_dict(torch.load(path, map_location=device))
    return m.to(device).eval()

