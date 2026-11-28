"""Temperature scaling + Expected Calibration Error + reliability diagram."""
import argparse, json, numpy as np


def ece(probs, labels, bins=10):
    probs, labels = np.asarray(probs).ravel(), np.asarray(labels).ravel()
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (probs > lo) & (probs <= hi)
        if m.any():
            e += m.mean() * abs(labels[m].mean() - probs[m].mean())
    return float(e)


def fit_temperature(logits, labels):
    import torch
    lg, y = torch.tensor(logits), torch.tensor(labels)
    T = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.LBFGS([T], lr=0.1, max_iter=200)
    bce = torch.nn.BCEWithLogitsLoss()
    def closure():
        opt.zero_grad(); l = bce(lg / T.clamp(min=1e-3), y); l.backward(); return l
    opt.step(closure)
    return float(T.clamp(min=1e-3).item())


def main(a):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = np.load(a.logits); lg, y = d["logits"], d["labels"]
    sig = lambda z: 1 / (1 + np.exp(-z))
    T = fit_temperature(lg, y)
    before, after = ece(sig(lg), y), ece(sig(lg / T), y)
    # energy-score OOD threshold: 95th percentile of in-distribution energy
    energy = -np.log(np.exp(lg).sum(1) + 1e-9)
    thr = float(np.percentile(energy, 99))
    json.dump({"temperature": T, "ood_energy_threshold": thr}, open("models/calibration.json", "w"), indent=2)
    json.dump({"ece_before": before, "ece_after": after}, open("models/calibration_metrics.json", "w"), indent=2)
    print(f"T={T:.3f}  ECE {before:.4f} -> {after:.4f}")
    fig, ax = plt.subplots(figsize=(4, 4))
    for name, p in [("before", sig(lg)), ("after", sig(lg / T))]:
        p, t = p.ravel(), y.ravel(); edges = np.linspace(0, 1, 11); xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (p > lo) & (p <= hi)
            if m.any(): xs.append(p[m].mean()); ys.append(t[m].mean())
        ax.plot(xs, ys, marker="o", label=name)
    ax.plot([0, 1], [0, 1], "k--"); ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.legend()
    fig.savefig("docs/reliability_diagram.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--logits", default="models/val_logits.npz")
    main(p.parse_args())
