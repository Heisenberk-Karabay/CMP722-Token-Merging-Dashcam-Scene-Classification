"""Learning-rate sweep on the validation split (short schedule on a train subset).

Usage:
    python scripts/sweep_lr.py --backbones deit_s resnet50 vit_b
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

GRID = {
    "resnet50": [3e-4, 1e-3, 3e-3],
    "deit_s": [3e-5, 1e-4, 3e-4],
    "vit_b": [3e-5, 1e-4, 3e-4],
    "vit_b_384": [3e-5, 1e-4],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=["resnet50", "deit_s", "vit_b"])
    ap.add_argument("--subset", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--out", default="outputs/sweep")
    args = ap.parse_args()
    out = Path(args.out)
    summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
    for bb in args.backbones:
        for lr in GRID[bb]:
            run = out / f"{bb}_lr{lr:g}"
            if not (run / "history.json").exists() or len(json.loads((run / "history.json").read_text())) < args.epochs:
                subprocess.run([sys.executable, "scripts/train.py", "--backbone", bb, "--lr", str(lr),
                                "--epochs", str(args.epochs), "--subset", str(args.subset),
                                "--warmup-epochs", "0.5", "--patience", "99", "--workers", "12",
                                "--batch-size", "32" if bb == "vit_b_384" else "128",
                                "--out", str(run)], check=True)
            hist = json.loads((run / "history.json").read_text())
            summary.setdefault(bb, {})[f"{lr:g}"] = max(h["val_mean_macro_f1"] for h in hist)
        summary[bb].pop("best_lr", None)
        best = max(summary[bb], key=summary[bb].get)
        summary[bb]["best_lr"] = float(best)
        print(f"[sweep] {bb}: {summary[bb]}", flush=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
