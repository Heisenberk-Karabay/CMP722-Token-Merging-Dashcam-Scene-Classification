"""Z1/Z2: zero-shot VLM classification (single prompt and prompt ensemble) and a linear probe
on frozen VLM image features (isolates the effect of the prompts).

Usage:
    python scripts/zeroshot.py --vlm clip_b32 siglip2_b16 siglip2_so400m
Writes outputs/eval/<vlm>_{zs1,zs,probe}/r0_{metrics.json,pred.npz} (same layout as evaluate.py).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dcr.data import class_weights, load_table, make_loader  # noqa: E402
from dcr.engine import save_predictions  # noqa: E402
from dcr.labels import HEADS, IGNORE  # noqa: E402
from dcr.metrics import all_metrics, head_metrics, summary  # noqa: E402
from dcr.vlm import VLM, extract_features, zero_shot_probs  # noqa: E402


def features(vlm, df, split, root, feat_dir, workers):
    path = feat_dir / f"{vlm.name}_{split}.npz"
    if path.exists():
        z = np.load(path)
        return z["feats"], z["targets"]
    sub = df[df.split == split]
    loader = make_loader(sub, root, vlm.img_size, vlm.mean, vlm.std, False, 128, workers,
                         cache="s256" if vlm.img_size <= 256 else "s432")
    f, y = extract_features(vlm, loader, vlm.device)
    np.savez(path, feats=f, targets=y)
    return f, y


def write(out_root, tag, names, y, probs, extra=None):
    out = out_root / tag
    out.mkdir(parents=True, exist_ok=True)
    m = all_metrics(y, probs)
    m["r"] = 0
    if extra:
        m.update(extra)
    (out / "r0_metrics.json").write_text(json.dumps(m, indent=2))
    save_predictions(out / "r0_pred.npz", names, y, probs)
    print(f"[{tag}] {summary(m)}", flush=True)


def linear_probe(ftr, ytr, fva, yva, fte, df_tr, Cs=(0.01, 0.1, 1.0, 10.0)):
    """Per-head multinomial logistic regression, class weights n_c^-0.5 like the trained models;
    C chosen on val macro-F1."""
    sc = StandardScaler().fit(ftr)
    ftr, fva, fte = sc.transform(ftr), sc.transform(fva), sc.transform(fte)
    cw = class_weights(df_tr, 0.5)
    probs, chosen = {}, {}
    for j, h in enumerate(HEADS):
        k = ytr[:, j] != IGNORE
        weights = {c: float(w) for c, w in enumerate(cw[h].tolist())}
        best = None
        for C in Cs:
            clf = LogisticRegression(C=C, max_iter=2000, class_weight=weights)
            clf.fit(ftr[k], ytr[k, j])
            f1 = head_metrics(yva[:, j], clf.predict_proba(fva), h)["macro_f1"]
            if best is None or f1 > best[0]:
                best = (f1, C, clf)
        chosen[h] = {"C": best[1], "val_macro_f1": best[0]}
        probs[h] = best[2].predict_proba(fte)
    return probs, chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", nargs="+", default=["clip_b32", "siglip2_b16"])
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default="outputs/eval")
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    device = torch.device("cuda")
    out_root = Path(args.out)
    feat_dir = Path("outputs/features")
    feat_dir.mkdir(parents=True, exist_ok=True)
    df = load_table(args.root)
    names = df[df.split == "test"]["name"].tolist()

    for name in args.vlm:
        vlm = VLM(name).to(device)
        fte, yte = features(vlm, df, "test", args.root, feat_dir, args.workers)
        for ens, tag in ((False, "zs1"), (True, "zs")):
            write(out_root, f"{name}_{tag}", names, yte, zero_shot_probs(fte, vlm.text_classifiers(ens)))
        if not args.no_probe:
            ftr, ytr = features(vlm, df, "train", args.root, feat_dir, args.workers)
            fva, yva = features(vlm, df, "val", args.root, feat_dir, args.workers)
            probs, chosen = linear_probe(ftr, ytr, fva, yva, fte, df[df.split == "train"])
            write(out_root, f"{name}_probe", names, yte, probs, {"probe": chosen})
        del vlm
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
