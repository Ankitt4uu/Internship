import argparse, os, numpy as np, pandas as pd, torch, mlflow
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from .datasets import CXRDataset, train_tf, eval_tf, patient_split
from .model import build_model
from .common import LABELS


def run(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs("models", exist_ok=True)
    df = pd.read_csv(a.csv)
    tr, va, _ = patient_split(df)
    tl = DataLoader(CXRDataset(tr, a.img_root, train_tf(), a.uncertain), batch_size=a.bs, shuffle=True, num_workers=2)
    vl = DataLoader(CXRDataset(va, a.img_root, eval_tf(), a.uncertain), batch_size=a.bs, num_workers=2)
    model = build_model(arch=a.arch, pretrained=True).to(dev)
    y = tl.dataset.y
    pos_w = torch.tensor((len(y) - y.sum(0)) / np.maximum(y.sum(0), 1), dtype=torch.float32).to(dev)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    best = 0
    with mlflow.start_run():
        mlflow.log_params(vars(a))
        for ep in range(a.epochs):
            model.train()
            for x, t in tl:
                x, t = x.to(dev), t.to(dev)
                opt.zero_grad(); l = loss_fn(model(x), t); l.backward(); opt.step()
            sched.step()
            model.eval(); logits, ys = [], []
            with torch.no_grad():
                for x, t in vl:
                    logits.append(model(x.to(dev)).cpu()); ys.append(t)
            lg, yy = torch.cat(logits).numpy(), torch.cat(ys).numpy()
            aucs = [roc_auc_score(yy[:, i], lg[:, i]) for i in range(len(LABELS)) if 0 < yy[:, i].sum() < len(yy)]
            m = float(np.mean(aucs)) if aucs else 0.0; mlflow.log_metric("val_auroc", m, step=ep)
            print(f"epoch {ep} loss {l.item():.4f} val AUROC {m:.4f}")
            if m > best:
                best = m
                torch.save(model.state_dict(), "models/cls.pt")
                np.savez("models/val_logits.npz", logits=lg, labels=yy)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True); p.add_argument("--img-root", required=True)
    p.add_argument("--arch", choices=["densenet121", "efficientnet"], default="densenet121")
    p.add_argument("--epochs", type=int, default=15); p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--uncertain", choices=["ones", "zeros"], default="ones")
    run(p.parse_args())

