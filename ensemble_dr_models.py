"""Average several fine-tuned DR classifiers (same fixed patient split) and evaluate.

All member models use the recipe in train_dr_model.py; the ensemble is a plain
mean of TTA softmax probabilities. Nothing is tuned on the test split.

Usage:
    .venv-train/Scripts/python ensemble_dr_models.py --tags v6_aptos_b3 v8_aptos_b3_s7 --out v9_ensemble
"""

import argparse
import json
import os
from datetime import datetime

import numpy as np
import timm
import torch
from sklearn.metrics import accuracy_score

import train_dr_model as t


_CACHES = {}


def cached_images(size, n):
    if size not in _CACHES:
        _CACHES[size] = np.load(os.path.join(t.ROOT, f".cache_bg_{size}_aptos.npy"), mmap_mode="r")
        assert len(_CACHES[size]) == n
    return _CACHES[size]


def member_probs(tag, n, idx_sets, device):
    cfg = json.load(open(os.path.join(t.EVAL_DIR, f"retinal_model_{tag}.json")))
    images = cached_images(cfg["input_size"], n)
    model = timm.create_model(cfg["arch"], pretrained=False, num_classes=5).to(device)
    model.load_state_dict(torch.load(os.path.join(t.ROOT, cfg["model_file"]), map_location=device))
    _, tf_test = t.make_tfs(cfg["input_size"])
    return cfg, [t.predict(model, images[idx], tf_test, device) for idx in idx_sets]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    paths, labels, groups, sources = t.scan(True)
    tr, va, te = t.patient_split(labels, groups, 42)

    members, vals, tests = [], [], []
    for tag in args.tags:
        cfg, (vp, tp) = member_probs(tag, len(paths), [va, te], device)
        members.append(cfg); vals.append(vp); tests.append(tp)
        print(f"{tag}: val {accuracy_score(labels[va], vp.argmax(1)):.4f}  test {accuracy_score(labels[te], tp.argmax(1)):.4f}", flush=True)

    vp, tp = np.mean(vals, 0), np.mean(tests, 0)
    val_m, test_m = t.metrics(labels[va], vp), t.metrics(labels[te], tp)
    per_source = {s: round(accuracy_score(labels[te][sources[te] == s], tp[sources[te] == s].argmax(1)) * 100, 2)
                  for s in sorted(set(sources[te].tolist()))}
    first = members[0]
    result = {
        "model_name": f"Ensemble of {len(members)} fine-tuned "
                      f"{'/'.join(sorted({m['arch'].replace('efficientnet_', 'EfficientNet-').upper().replace('EFFICIENTNET', 'EfficientNet') for m in members}))}",
        "model_file": [m["model_file"] for m in members],
        "members": [{"arch": m["arch"], "input_size": m["input_size"], "weights": m["model_file"],
                     "test_accuracy": m["accuracy"]} for m in members],
        "arch": "ensemble", "input_size": first["input_size"], "head": "cls",
        "evaluation_timestamp": datetime.now().isoformat(),
        "split": first["split"],
        "train_count": first["train_count"], "val_count": first["val_count"], "test_samples_count": int(len(te)),
        "datasets": first["datasets"],
        "test_accuracy_by_source": per_source,
        **test_m,
        "validation_metrics": {k: val_m[k] for k in ("accuracy", "quadratic_weighted_kappa", "referable_dr_accuracy")},
        "training_history": first["training_history"],  # curves of the first member
        "input_dimensions": " & ".join(f"{s}x{s}x3" for s in sorted({m["input_size"] for m in members})),
    }
    with open(os.path.join(t.EVAL_DIR, f"retinal_model_{args.out}.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: result[k] for k in ("accuracy", "quadratic_weighted_kappa", "referable_dr_accuracy",
                                            "macro_auc_roc")}))
    print("by source:", per_source, " val:", result["validation_metrics"])


if __name__ == "__main__":
    main()
