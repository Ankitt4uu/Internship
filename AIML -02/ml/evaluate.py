"""Per-class AUROC + subgroup (sex / view) AUROC with calibrated probabilities."""
import argparse, json, numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from .datasets import CXRDataset, eval_tf, patient_split
from .model import load_model
from .common import LABELS


def auc(y, p):
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None


def main(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(a.csv); _, _, te = patient_split(df); te = te.reset_index(drop=True)
    ds = CXRDataset(te, a.img_root, eval_tf())
    model = load_model("models/cls.pt", dev)
    T = json.load(open("models/calibration.json"))["temperature"]
    P = []
    with torch.no_grad():
        for x, _ in DataLoader(ds, batch_size=32):
            P.append(torch.sigmoid(model(x.to(dev)) / T).cpu())
    P = torch.cat(P).numpy(); Y = ds.y
    res = {"overall": {l: auc(Y[:, i], P[:, i]) for i, l in enumerate(LABELS)}, "subgroups": {}}
    for col in [c for c in ("sex", "view") if c in te.columns]:
        for g in te[col].dropna().unique():
            m = (te[col] == g).values
            res["subgroups"][f"{col}={g}"] = {l: auc(Y[m, i], P[m, i]) for i, l in enumerate(LABELS)}
    json.dump(res, open("models/eval_metrics.json", "w"), indent=2); print(json.dumps(res, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--csv", required=True); p.add_argument("--img-root", required=True)
    main(p.parse_args())
