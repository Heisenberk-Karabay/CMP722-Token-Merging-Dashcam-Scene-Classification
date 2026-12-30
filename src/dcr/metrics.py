"""Per-head classification metrics; frames tagged "undefined" for a head are excluded from it."""
from typing import Dict

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .labels import CLASSES, HEADS, IGNORE


def head_metrics(y: np.ndarray, prob: np.ndarray, head: str) -> dict:
    keep = y != IGNORE
    y, pred = y[keep], prob[keep].argmax(1)
    labels = list(range(len(CLASSES[head])))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    return {
        "n": int(keep.sum()),
        "acc": float((pred == y).mean()),
        "macro_f1": float(f.mean()),
        "balanced_acc": float(r.mean()),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                          "support": int(s[i])} for i, c in enumerate(CLASSES[head])},
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
    }


def all_metrics(targets: np.ndarray, probs: Dict[str, np.ndarray]) -> dict:
    out = {h: head_metrics(targets[:, j], probs[h], h) for j, h in enumerate(HEADS)}
    out["mean_acc"] = float(np.mean([out[h]["acc"] for h in HEADS]))
    out["mean_macro_f1"] = float(np.mean([out[h]["macro_f1"] for h in HEADS]))
    return out


def summary(m: dict) -> str:
    parts = [f"{h}: acc {m[h]['acc']:.4f} F1 {m[h]['macro_f1']:.4f}" for h in HEADS]
    return " | ".join(parts) + f" | mean F1 {m['mean_macro_f1']:.4f}"
