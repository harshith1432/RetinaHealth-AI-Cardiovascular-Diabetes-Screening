"""Fine-tuned PyTorch DR grading model (trained by train_dr_model.py).

Loaded only when models/retinal_classifier/active_model.json exists. Provides
5-class probabilities (with flip test-time augmentation, as in evaluation) and a
class activation map. Preprocessing must stay identical to train_dr_model.ben_graham.
"""

import json
import logging
import os
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

logger = logging.getLogger(__name__)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACTIVE_CONFIG = os.path.join(ROOT, "models", "retinal_classifier", "active_model.json")


def ben_graham(path: str, size: int) -> np.ndarray:
    """Crop to the fundus, resize, subtract local average colour, mask outside circle."""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img)
    mask = arr.mean(axis=2) > 10
    ys, xs = np.where(mask)
    if len(xs) > 0:
        img = img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    img = img.resize((size, size), Image.Resampling.BICUBIC)
    blur = img.filter(ImageFilter.GaussianBlur(radius=size / 30))
    a = np.asarray(img, dtype=np.float32)
    b = np.asarray(blur, dtype=np.float32)
    out = np.clip(4 * a - 4 * b + 128, 0, 255).astype(np.uint8)
    circle = Image.new("L", (size, size), 0)
    r = int(size * 0.47)
    ImageDraw.Draw(circle).ellipse((size // 2 - r, size // 2 - r, size // 2 + r, size // 2 + r), fill=255)
    out = out * (np.asarray(circle)[..., None] > 0) + 128 * (np.asarray(circle)[..., None] == 0)
    return out.astype(np.uint8)


class TorchDRModel:
    _instance = None

    @classmethod
    def get(cls) -> Optional["TorchDRModel"]:
        """Returns the shared model, or None when no fine-tuned model is configured."""
        if cls._instance is None:
            if not os.path.exists(ACTIVE_CONFIG):
                return None
            try:
                cls._instance = cls(ACTIVE_CONFIG)
            except Exception as e:  # fall back to the TF graph if torch/timm is unavailable
                logger.warning(f"Fine-tuned DR model not loaded, using TF graph: {e}")
                return None
        return cls._instance

    def __init__(self, config_path: str):
        import torch
        import timm

        with open(config_path) as f:
            cfg = json.load(f)
        self.torch = torch
        self.size = int(cfg["input_size"])
        self.arch = cfg["arch"]
        self.head = cfg.get("head", "cls")
        self.thresholds = cfg.get("thresholds") or [0.5, 1.5, 2.5, 3.5]
        # A config either names one model ("arch" + "weights") or an ensemble ("members").
        members = cfg.get("members") or [{"arch": cfg["arch"], "weights": cfg["weights"], "input_size": self.size}]
        self.models = []
        self.sizes = [int(m.get("input_size", self.size)) for m in members]
        for m in members:
            net = timm.create_model(m["arch"], pretrained=False, num_classes=1 if self.head == "reg" else 5)
            net.load_state_dict(torch.load(os.path.join(ROOT, m["weights"]), map_location="cpu"))
            net.eval()
            self.models.append(net)
        self.model = self.models[0]  # used for the attention map
        logger.info(f"Loaded fine-tuned DR model: {[m['weights'] for m in members]}")

    def _tensor(self, image_path: str, size: Optional[int] = None):
        img = ben_graham(image_path, size or self.size).astype(np.float32) / 255.0
        x = (img - 0.5) / 0.25
        return self.torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)

    def predict(self, image_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (5-class probabilities, CAM for the predicted class normalised to 0..1)."""
        torch = self.torch
        xs = {sz: self._tensor(image_path, sz) for sz in set(self.sizes)}
        x = xs[self.sizes[0]]
        with torch.no_grad():
            views = [x, x.flip(3), x.flip(2), x.flip(2).flip(3)]
            if self.head == "reg":
                score = float(torch.stack([self.model(v).squeeze() for v in views]).mean())
                cls = int(np.digitize(score, self.thresholds))
                # Soft class scores centred on the predicted grade (sums to 1; argmax == cls).
                k = np.arange(5)
                centre = cls + np.clip(score - cls, -0.49, 0.49)
                p = np.exp(-((centre - k) ** 2) / (2 * 0.6 ** 2))
                probs = p / p.sum()
                w = self.model.get_classifier().weight[0]
            else:
                probs = torch.stack([
                    net(v).softmax(1)
                    for net, sz in zip(self.models, self.sizes)
                    for v in (xs[sz], xs[sz].flip(3), xs[sz].flip(2), xs[sz].flip(2).flip(3))
                ]).mean(0).squeeze(0).numpy()
                cls = int(np.argmax(probs))
                w = self.model.get_classifier().weight[cls]  # (C,)
            feats = self.model.forward_features(x)  # (1, C, h, w)
            cam = torch.relu(torch.einsum("c,chw->hw", w, feats[0])).numpy()
        lo, hi = cam.min(), cam.max()
        cam = (cam - lo) / (hi - lo) if hi > lo else np.zeros_like(cam)
        return probs, cam
