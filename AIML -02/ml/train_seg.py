"""3D U-Net on Medical Segmentation Decathlon Task09_Spleen (auto-download)."""
import argparse, os, torch
from monai.apps import DecathlonDataset
from monai.data import DataLoader, decollate_batch
from monai.networks.nets import UNet
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference
from monai.transforms import (Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd, ScaleIntensityRanged,
                              CropForegroundd, RandCropByPosNegLabeld, EnsureTyped, AsDiscrete)


def main(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs("models", exist_ok=True)
    os.makedirs(a.root, exist_ok=True)
    common = [LoadImaged(keys=["image", "label"]), EnsureChannelFirstd(keys=["image", "label"]),
              Orientationd(keys=["image", "label"], axcodes="RAS"),
              Spacingd(keys=["image", "label"], pixdim=(1.5, 1.5, 2.0), mode=("bilinear", "nearest")),
              ScaleIntensityRanged(keys="image", a_min=-57, a_max=164, b_min=0, b_max=1, clip=True),
              CropForegroundd(keys=["image", "label"], source_key="image")]
    train_tf = Compose(common + [RandCropByPosNegLabeld(keys=["image", "label"], label_key="label", spatial_size=(96, 96, 96),
                                                        pos=1, neg=1, num_samples=2), EnsureTyped(keys=["image", "label"])])
    val_tf = Compose(common + [EnsureTyped(keys=["image", "label"])])
    tr = DecathlonDataset(root_dir=a.root, task="Task09_Spleen", section="training", transform=train_tf, download=True, cache_rate=0.0)
    va = DecathlonDataset(root_dir=a.root, task="Task09_Spleen", section="validation", transform=val_tf, download=False, cache_rate=0.0)
    tl, vl = DataLoader(tr, batch_size=2, shuffle=True), DataLoader(va, batch_size=1)
    model = UNet(spatial_dims=3, in_channels=1, out_channels=2, channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2), num_res_units=2).to(dev)
    loss_fn, opt = DiceCELoss(to_onehot_y=True, softmax=True), torch.optim.Adam(model.parameters(), 1e-4)
    dice = DiceMetric(include_background=False, reduction="mean")
    post_p, post_l = AsDiscrete(argmax=True, to_onehot=2), AsDiscrete(to_onehot=2)
    best = 0
    for ep in range(a.epochs):
        model.train()
        for b in tl:
            x, y = b["image"].to(dev), b["label"].to(dev)
            opt.zero_grad(); l = loss_fn(model(x), y); l.backward(); opt.step()
        if (ep + 1) % 5 == 0:
            model.eval()
            with torch.no_grad():
                for b in vl:
                    x, y = b["image"].to(dev), b["label"].to(dev)
                    out = sliding_window_inference(x, (96, 96, 96), 4, model)
                    dice([post_p(i) for i in decollate_batch(out)], [post_l(i) for i in decollate_batch(y)])
            d = dice.aggregate().item(); dice.reset(); print(f"epoch {ep+1} val Dice {d:.4f}")
            if d > best:
                best = d; torch.save(model.state_dict(), "models/seg.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--root", default="data/msd"); p.add_argument("--epochs", type=int, default=100)
    main(p.parse_args())
