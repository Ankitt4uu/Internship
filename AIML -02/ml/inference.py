"""Shared inference pipeline used by the backend worker."""
import io, json, os, base64
import numpy as np, pydicom, torch
from PIL import Image
import matplotlib; matplotlib.use("Agg")
from matplotlib import cm
import torch.nn.functional as F
from .common import LABELS, IMG_SIZE
from .model import build_model, load_model
from .gradcam import make_cam, heatmap
from .ood import looks_like_xray, energy_score

MODEL_PATH = os.getenv("MODEL_PATH", "models/cls.pt")
CAL_PATH = os.getenv("CAL_PATH", "models/calibration.json")


class Engine:
    def __init__(self):
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.demo = not os.path.exists(MODEL_PATH)
        self.model = (build_model() if self.demo else load_model(MODEL_PATH)).to(self.dev).float().eval()
        self.cal = json.load(open(CAL_PATH)) if os.path.exists(CAL_PATH) else {"temperature": 1.0, "ood_energy_threshold": None}
        self.version = os.getenv("MODEL_VERSION", "demo-untrained" if self.demo else "cls-v1")
        self.cam = make_cam(self.model)

    @staticmethod
    def dicom_to_array(raw: bytes):
        ds = pydicom.dcmread(io.BytesIO(raw))
        a = ds.pixel_array.astype(np.float32)
        a = a * float(getattr(ds, "RescaleSlope", 1)) + float(getattr(ds, "RescaleIntercept", 0))
        if str(getattr(ds, "PhotometricInterpretation", "")) == "MONOCHROME1":
            a = a.max() - a
        if a.ndim == 3:
            a = a[a.shape[0] // 2] if a.shape[-1] > 4 else a.mean(-1)
        lo, hi = np.percentile(a, [1, 99])
        a = np.clip((a - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)
        meta = {"modality": str(getattr(ds, "Modality", "?")), "view": str(getattr(ds, "ViewPosition", "?"))}
        return a, meta

    def predict(self, raw: bytes, mc_passes=10):
        arr, meta = self.dicom_to_array(raw)
        if meta["modality"] not in ("CR", "DX", "?") or not looks_like_xray(arr):
            return {"status": "REJECTED_OOD", "reason": f"Not a plausible chest X-ray (modality={meta['modality']})", "meta": meta}
        x = F.interpolate(torch.tensor(arr, dtype=torch.float32)[None, None], size=(IMG_SIZE, IMG_SIZE), mode="bilinear").to(self.dev)
        raw_t = float(self.cal.get("temperature", 1.0))
        T = float(np.clip(raw_t, 0.5, 3.0))
        # MC-Dropout: keep dropout layers active, everything else in eval mode
        self.model.eval()
        for m in self.model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.train()
        with torch.no_grad():
            runs = torch.stack([torch.sigmoid(self.model(x) / T) for _ in range(mc_passes)])
        self.model.eval()
        mean, std = runs.mean(0)[0].cpu().numpy(), runs.std(0)[0].cpu().numpy()
        with torch.no_grad():
            logits = self.model(x)
        thr = self.cal.get("ood_energy_threshold")
        ood = thr is not None and energy_score(logits) > thr
        top = int(mean.argmax())
        hm = heatmap(self.cam, x, top)
        overlay = self._overlay(arr, hm)
        scan_png = self._scan_png(arr)
        uncertain = bool(std[top] > 0.10 or ood or abs(mean[top] - 0.5) < 0.1)
        return {"status": "OK", "model_version": self.version, "demo_mode": self.demo,
                "probs": {l: float(p) for l, p in zip(LABELS, mean)},
                "uncertainty": {l: float(s) for l, s in zip(LABELS, std)},
                "top_finding": LABELS[top], "ai_uncertain": uncertain, "ood_warning": bool(ood),
                "meta": meta, "heatmap_png_b64": overlay, "scan_png_b64": scan_png}

    @staticmethod
    def _scan_png(arr):
        buf = io.BytesIO()
        Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(buf, "PNG")
        return base64.b64encode(buf.getvalue()).decode()

    @staticmethod
    def _overlay(arr, hm, alpha=0.45):
        base = np.stack([arr] * 3, -1)
        h = np.array(Image.fromarray((hm * 255).astype(np.uint8)).resize(arr.shape[::-1], Image.BILINEAR)) / 255.0
        col = cm.jet(h)[..., :3]
        out = ((1 - alpha) * base + alpha * col * (h[..., None] > 0.2) + alpha * base * (h[..., None] <= 0.2)) 
        buf = io.BytesIO(); Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8)).save(buf, "PNG")
        return base64.b64encode(buf.getvalue()).decode()

