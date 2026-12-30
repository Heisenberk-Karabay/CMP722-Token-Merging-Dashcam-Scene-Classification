"""Evaluate a trained checkpoint on the test (official val) split, sweeping the ToMe rate r.

Usage:
    python scripts/evaluate.py --run outputs/runs/deit_s --r 0 2 4 6 8 10 12 14 16
Writes outputs/eval/<run name>/r<r>_{metrics.json,pred.npz} for each r.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dcr.data import load_table, make_loader  # noqa: E402
from dcr.engine import predict, save_predictions  # noqa: E402
from dcr.metrics import all_metrics, summary  # noqa: E402
from dcr.models import load_checkpoint  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--r", type=int, nargs="+", default=[0])
    ap.add_argument("--split", default="test")
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default="outputs/eval")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--no-prop-attn", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda")
    run = Path(args.run)
    out = Path(args.out) / run.name
    out.mkdir(parents=True, exist_ok=True)

    model = load_checkpoint(run / "best.pt", device)
    df = load_table(args.root)
    df = df[df.split == args.split]
    loader = make_loader(df, args.root, model.img_size, model.mean, model.std, False, 256, args.workers)
    for r in args.r:
        if r and not model.is_vit:
            continue
        if model.is_vit:
            model.enable_tome(r, prop_attn=not args.no_prop_attn) if model.tome_info is None else model.set_r(r)
        y, probs = predict(model, loader, device)
        m = all_metrics(y, probs)
        m["r"] = r
        m["tokens_per_layer"] = model.tome_info["tokens"] if model.tome_info else None
        tag = f"r{r}" if args.split == "test" else f"{args.split}_r{r}"
        (out / f"{tag}_metrics.json").write_text(json.dumps(m, indent=2))
        save_predictions(out / f"{tag}_pred.npz", loader.dataset.names, y, probs)
        print(f"[eval] {run.name} r={r}: {summary(m)}", flush=True)


if __name__ == "__main__":
    main()
