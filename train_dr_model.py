"""Fine-tune a CNN for 5-class diabetic retinopathy grading.

- Patient-level stratified split (both eyes of a patient stay in one partition).
- Ben Graham preprocessing (local-average colour subtraction + circular crop).
- ImageNet-pretrained timm backbone, AdamW + cosine schedule, mixed precision.
- Model selected on the validation split only; test split evaluated once.
- Writes real metrics + training history to model_evaluation/retinal_model_v5.json.

Usage:
    .venv-train/Scripts/python train_dr_model.py --arch efficientnet_b3 --size 384 --epochs 30
"""

import argparse
import json
import os
import random
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import timm
from PIL import Image, ImageDraw, ImageFilter
from sklearn.metrics import (accuracy_score, auc, cohen_kappa_score, confusion_matrix,
                             precision_recall_fscore_support, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.v2 as T

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(ROOT, "dataset")
OUT_DIR = os.path.join(ROOT, "models", "retinal_classifier")
EVAL_DIR = os.path.join(ROOT, "model_evaluation")
SHORT = ["Normal", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "PDR"]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ben_graham(path, size):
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


APTOS_DIR = os.path.join(ROOT, "dataset_aptos")  # train.csv + train_images/<id_code>.png


def ahash(path):
    """8x8 average hash, used to keep near-duplicate images in the same split group."""
    g = np.asarray(Image.open(path).convert("L").resize((8, 8), Image.Resampling.BILINEAR), dtype=np.float32)
    return "".join("1" if v else "0" for v in (g > g.mean()).flatten())


def scan(use_aptos):
    paths, labels, groups, sources = [], [], [], []
    for c in range(5):
        d = os.path.join(DATASET_DIR, str(c))
        for f in sorted(os.listdir(d)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                paths.append(os.path.join(d, f))
                labels.append(c)
                groups.append("eyepacs_" + f.split("_")[0])
                sources.append("eyepacs")
    if use_aptos:
        import csv
        with open(os.path.join(APTOS_DIR, "train.csv")) as fh:
            for row in csv.DictReader(fh):
                p = os.path.join(APTOS_DIR, "train_images", row["id_code"] + ".png")
                if os.path.exists(p):
                    paths.append(p)
                    labels.append(int(row["diagnosis"]))
                    groups.append("aptos_" + ahash(p))  # APTOS has no patient ids; group exact-look duplicates
                    sources.append("aptos")
    return paths, np.array(labels), np.array(groups), np.array(sources)


def patient_split(labels, groups, seed):
    """~70/15/15 split with no patient shared between partitions."""
    idx = np.arange(len(labels))
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)  # 1/7 ~ 14.3%
    rest, test = next(sgkf.split(idx, labels, groups))
    sgkf2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    tr, va = next(sgkf2.split(rest, labels[rest], groups[rest]))
    return rest[tr], rest[va], test


class FundusDS(Dataset):
    def __init__(self, images, labels, tf):
        self.images, self.labels, self.tf = images, labels, tf

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = torch.from_numpy(self.images[i]).permute(2, 0, 1)
        return self.tf(x), int(self.labels[i])


def make_tfs(size):
    norm = T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.25, 0.25, 0.25])
    train = T.Compose([
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.RandomAffine(degrees=180, scale=(0.9, 1.1), fill=128),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.ToDtype(torch.float32, scale=True), norm,
    ])
    test = T.Compose([T.ToDtype(torch.float32, scale=True), norm])
    return train, test


@torch.no_grad()
def predict(model, images, tf, device, tta=True, head="cls"):
    """cls: (N, 5) softmax probabilities. reg: (N,) predicted continuous grade."""
    model.eval()
    out = []
    for img in images:
        x = tf(torch.from_numpy(img).permute(2, 0, 1)).unsqueeze(0).to(device)
        views = [x, x.flip(3), x.flip(2), x.flip(2).flip(3)] if tta else [x]
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            if head == "reg":
                p = torch.stack([model(v).float().squeeze(1) for v in views]).mean(0)
            else:
                p = torch.stack([model(v).float().softmax(1) for v in views]).mean(0)
        out.append(p.squeeze(0).cpu().numpy())
    return np.array(out)


DEFAULT_THRESHOLDS = [0.5, 1.5, 2.5, 3.5]


def grade_from_score(s, thr):
    return np.digitize(s, thr)


def score_to_probs(s, sigma=0.6):
    """Ranking scores per class from a continuous grade (used for one-vs-rest ROC only)."""
    k = np.arange(5)[None, :]
    p = np.exp(-((np.asarray(s)[:, None] - k) ** 2) / (2 * sigma ** 2))
    return p / p.sum(1, keepdims=True)


def tune_thresholds(s, y):
    """Coordinate search for cut points maximising accuracy on the validation split."""
    thr = list(DEFAULT_THRESHOLDS)
    for _ in range(3):
        for i in range(4):
            lo = thr[i - 1] + 0.05 if i else -0.5
            hi = thr[i + 1] - 0.05 if i < 3 else 4.5
            best = max(np.arange(lo, hi, 0.02),
                       key=lambda t: accuracy_score(y, grade_from_score(s, thr[:i] + [t] + thr[i + 1:])))
            thr[i] = float(best)
    return [round(t, 3) for t in thr]


def metrics(y, probs, pred=None):
    if pred is None:
        pred = probs.argmax(1)
    cm = confusion_matrix(y, pred, labels=range(5))
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=range(5), zero_division=0)
    spec, aucs, roc = [], [], {}
    for i in range(5):
        tp = cm[i, i]; fn = cm[i].sum() - tp; fp = cm[:, i].sum() - tp; tn = cm.sum() - tp - fn - fp
        spec.append(tn / (tn + fp) if tn + fp else 0.0)
        fpr, tpr, _ = roc_curve((y == i).astype(int), probs[:, i])
        a = auc(fpr, tpr); aucs.append(a)
        step = max(1, len(fpr) // 25)
        roc[str(i)] = {"fpr": [round(float(v), 4) for v in fpr[::step]] + [1.0],
                       "tpr": [round(float(v), 4) for v in tpr[::step]] + [1.0],
                       "auc": round(float(a), 4), "class_short": SHORT[i]}
    ref_true = (y >= 2).astype(int); ref_pred = (pred >= 2).astype(int)
    return {
        "accuracy": round(accuracy_score(y, pred) * 100, 2),
        "macro_sensitivity": round(float(np.mean(rec)) * 100, 2),
        "macro_specificity": round(float(np.mean(spec)) * 100, 2),
        "macro_precision": round(float(np.mean(prec)) * 100, 2),
        "macro_f1": round(float(np.mean(f1)) * 100, 2),
        "macro_auc_roc": round(float(np.mean(aucs)), 4),
        "quadratic_weighted_kappa": round(float(cohen_kappa_score(y, pred, weights="quadratic")), 4),
        "referable_dr_accuracy": round(accuracy_score(ref_true, ref_pred) * 100, 2),
        "confusion_matrix": cm.tolist(),
        "class_metrics": {str(i): {"class_id": i, "short": SHORT[i], "support": int(sup[i]),
                                   "sensitivity": round(rec[i] * 100, 2), "specificity": round(spec[i] * 100, 2),
                                   "precision": round(prec[i] * 100, 2), "f1_score": round(f1[i] * 100, 2),
                                   "auc_roc": round(float(aucs[i]), 4)} for i in range(5)},
        "roc_data": roc,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="efficientnet_b3")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="v5")
    ap.add_argument("--aptos", action="store_true", help="add APTOS 2019 from dataset_aptos/")
    ap.add_argument("--head", choices=["cls", "reg"], default="cls")
    args = ap.parse_args()
    seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    paths, labels, groups, sources = scan(args.aptos)
    tr, va, te = patient_split(labels, groups, 42)  # fixed split so models can be compared/ensembled
    assert not (set(groups[tr]) & set(groups[te])) and not (set(groups[va]) & set(groups[te]))
    print(f"train {len(tr)}  val {len(va)}  test {len(te)}  device {device}", flush=True)

    cache = os.path.join(ROOT, f".cache_bg_{args.size}{'_aptos' if args.aptos else ''}.npy")
    if os.path.exists(cache) and len(np.load(cache, mmap_mode="r")) == len(paths):
        images = np.load(cache)
    else:
        images = np.stack([ben_graham(p, args.size) for p in paths])
        np.save(cache, images)

    tf_train, tf_test = make_tfs(args.size)
    dl = DataLoader(FundusDS(images[tr], labels[tr], tf_train), batch_size=args.bs, shuffle=True,
                    num_workers=0, drop_last=True)

    reg = args.head == "reg"
    model = timm.create_model(args.arch, pretrained=True, num_classes=1 if reg else 5, drop_rate=0.3).to(device)
    counts = np.bincount(labels[tr], minlength=5)
    w = torch.tensor((counts.sum() / (5 * counts)) ** 0.5, dtype=torch.float32, device=device)
    crit = nn.SmoothL1Loss() if reg else nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    hist = {"epochs": [], "train_accuracy": [], "val_accuracy": [], "train_loss": [], "val_loss": []}
    best, best_path = -1.0, os.path.join(OUT_DIR, f"dr_{args.tag}.pt")
    os.makedirs(OUT_DIR, exist_ok=True)
    for ep in range(1, args.epochs + 1):
        model.train(); tl = tc = n = 0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                out = model(x)
                loss = crit(out.squeeze(1).float(), y.float()) if reg else crit(out, y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            hard = grade_from_score(out.detach().float().squeeze(1).cpu().numpy(), DEFAULT_THRESHOLDS) if reg \
                else out.argmax(1).cpu().numpy()
            tl += loss.item() * len(y); tc += (hard == y.cpu().numpy()).sum(); n += len(y)
        vp = predict(model, images[va], tf_test, device, tta=False, head=args.head)
        if reg:
            vloss = float(nn.functional.smooth_l1_loss(torch.tensor(vp), torch.tensor(labels[va]).float()))
            vacc = accuracy_score(labels[va], grade_from_score(vp, DEFAULT_THRESHOLDS))
        else:
            vloss = float(nn.functional.nll_loss(torch.log(torch.tensor(vp) + 1e-8), torch.tensor(labels[va])))
            vacc = accuracy_score(labels[va], vp.argmax(1))
        for k, v in zip(hist, [ep, tc / n, vacc, tl / n, vloss]):
            hist[k].append(round(float(v), 4))
        flag = ""
        if vacc > best:
            best = vacc; torch.save(model.state_dict(), best_path); flag = " *"
        print(f"ep {ep:2d} loss {tl/n:.3f} train_acc {tc/n:.3f} val_loss {vloss:.3f} val_acc {vacc:.3f}{flag}", flush=True)

    model.load_state_dict(torch.load(best_path, map_location=device))
    thresholds = None
    if reg:
        vs = predict(model, images[va], tf_test, device, head="reg")
        thresholds = tune_thresholds(vs, labels[va])  # tuned on validation only
        ts = predict(model, images[te], tf_test, device, head="reg")
        val_m = metrics(labels[va], score_to_probs(vs), grade_from_score(vs, thresholds))
        test_pred = grade_from_score(ts, thresholds)
        test_m = metrics(labels[te], score_to_probs(ts), test_pred)
        np.save(os.path.join(OUT_DIR, f"test_scores_{args.tag}.npy"), ts)
    else:
        val_m = metrics(labels[va], predict(model, images[va], tf_test, device))
        test_probs = predict(model, images[te], tf_test, device)
        test_pred = test_probs.argmax(1)
        test_m = metrics(labels[te], test_probs)
        np.save(os.path.join(OUT_DIR, f"test_probs_{args.tag}.npy"), test_probs)
        np.save(os.path.join(OUT_DIR, f"val_probs_{args.tag}.npy"), predict(model, images[va], tf_test, device))
    per_source = {src: round(accuracy_score(labels[te][sources[te] == src], test_pred[sources[te] == src]) * 100, 2)
                  for src in sorted(set(sources[te].tolist()))}
    hist["best_val_epoch"] = int(np.argmax(hist["val_accuracy"]) + 1)
    hist["optimizer"] = f"AdamW (max lr={args.lr}, OneCycle)"
    hist["loss_function"] = "Smooth L1 regression on grade" if reg else "Weighted Cross-Entropy (label smoothing 0.1)"

    result = {
        "model_name": f"{args.arch} DR 5-class classifier (fine-tuned)",
        "model_file": os.path.relpath(best_path, ROOT).replace("\\", "/"),
        "arch": args.arch, "input_size": args.size, "seed": args.seed,
        "head": args.head, "thresholds": thresholds,
        "evaluation_timestamp": datetime.now().isoformat(),
        "split": "patient-level stratified (no patient overlap)",
        "train_count": int(len(tr)), "val_count": int(len(va)), "test_samples_count": int(len(te)),
        "test_patients": sorted(set(groups[te].tolist())),
        "datasets": sorted(set(sources.tolist())),
        "test_accuracy_by_source": per_source,
        **test_m,
        "validation_metrics": {k: val_m[k] for k in ("accuracy", "quadratic_weighted_kappa", "referable_dr_accuracy")},
        "training_history": hist,
        "input_dimensions": f"{args.size}x{args.size}x3",
    }
    os.makedirs(EVAL_DIR, exist_ok=True)
    with open(os.path.join(EVAL_DIR, f"retinal_model_{args.tag}.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: result[k] for k in ("accuracy", "quadratic_weighted_kappa", "referable_dr_accuracy",
                                            "macro_auc_roc", "test_samples_count")}), flush=True)
    print("by source:", per_source)
    print("val:", result["validation_metrics"])


if __name__ == "__main__":
    main()
