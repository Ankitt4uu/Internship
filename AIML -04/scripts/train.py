"""Step 2: Fine-tune YOLO on KITTI or BDD100K with optional Weights & Biases logging."""
import argparse
import os

from ultralytics import YOLO, settings


def detect_default_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11s.pt", help="Pretrained model weights (e.g. yolo11n.pt, yolo11s.pt)")
    ap.add_argument("--data", default="kitti.yaml", help="Dataset yaml config (e.g. kitti.yaml, bdd100k.yaml)")
    ap.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    ap.add_argument("--imgsz", type=int, default=640, help="Input image size")
    ap.add_argument("--batch", type=int, default=16, help="Batch size (-1 for auto)")
    ap.add_argument("--device", default=None, help="Device to run on (e.g. 0, cpu, mps). Default: auto-detect")
    ap.add_argument("--project", default="runs/driving", help="Directory to save experiment runs")
    ap.add_argument("--name", default="yolo11s_driving", help="Name of experiment run")
    ap.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    ap.add_argument("--workers", type=int, default=4, help="DataLoader worker count")
    ap.add_argument("--wandb", action="store_true", default=False, help="Enable Weights & Biases logging")
    ap.add_argument("--resume", action="store_true", help="Resume training from last checkpoint")
    a = ap.parse_args()

    device = a.device or detect_default_device()
    print(f"Training on device: {device}")

    if a.wandb:
        try:
            import wandb
            settings.update({"wandb": True})
            print("Weights & Biases logging enabled.")
        except ImportError:
            print("wandb not installed; continuing without wandb.")
            settings.update({"wandb": False})
    else:
        settings.update({"wandb": False})

    if a.resume:
        last_ckpt = os.path.join(a.project, a.name, "weights", "last.pt")
        print(f"Resuming training from: {last_ckpt}")
        model = YOLO(last_ckpt)
        model.train(resume=True)
    else:
        print(f"Starting training: model={a.model}, dataset={a.data}, epochs={a.epochs}, imgsz={a.imgsz}")
        model = YOLO(a.model)
        results = model.train(
            data=a.data,
            epochs=a.epochs,
            imgsz=a.imgsz,
            batch=a.batch,
            device=device,
            project=a.project,
            name=a.name,
            patience=a.patience,
            workers=a.workers,
            exist_ok=True,
            plots=True
        )

    # Validate best weights and display per-class mAP
    best_weights = os.path.join(a.project, a.name, "weights", "best.pt")
    if os.path.exists(best_weights):
        print(f"\nEvaluating best model: {best_weights}")
        best_model = YOLO(best_weights)
        metrics = best_model.val(data=a.data, imgsz=a.imgsz, device=device)
        print(f"\nFinal Validation Results:")
        print(f"  mAP50:    {metrics.box.map50:.4f}")
        print(f"  mAP50-95: {metrics.box.map:.4f}")
        for i, name in best_model.names.items():
            if i < len(metrics.box.maps):
                print(f"  {name:15s} mAP50-95 = {metrics.box.maps[i]:.4f}")
