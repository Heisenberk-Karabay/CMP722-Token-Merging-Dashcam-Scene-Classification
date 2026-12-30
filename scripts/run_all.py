"""Run every experiment of the proposal in order, skipping steps whose outputs already exist.

    B0  ResNet-50                         M1  B1 + ToMe at inference (r sweep, no retraining)
    B1  DeiT-S/16, ViT-B/16 (224, 384)    M2  ViT fine-tuned with ToMe active
    Z1  CLIP ViT-B/32 zero-shot           Z2  SigLIP 2 zero-shot + linear probe

Usage:
    python scripts/run_all.py                 # everything
    python scripts/run_all.py --only train    # one stage: train | eval | zeroshot | bench
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

PY = sys.executable
R224 = [0, 2, 4, 6, 8, 10, 12, 14, 16]
R384 = [0, 8, 16, 24, 32, 40, 47]

# name: (backbone, epochs, batch size, ToMe r during training, lr source / multiplier)
EXPERIMENTS = {
    "resnet50": ("resnet50", 15, 128, 0),
    "deit_s": ("deit_s", 15, 128, 0),
    "vit_b": ("vit_b", 10, 128, 0),
    "deit_s_tome8": ("deit_s", 15, 128, 8),
    "deit_s_tome16": ("deit_s", 15, 128, 16),
    "vit_b_tome16": ("vit_b", 10, 128, 16),
    "vit_b_384": ("vit_b_384", 6, 32, 0),
    "vit_b_384_tome32": ("vit_b_384", 6, 32, 32),
}
VLMS = ["clip_b32", "siglip2_b16", "siglip2_so400m"]


def lr_for(backbone, sweep):
    if backbone == "vit_b_384":  # no separate sweep: ViT-B's best LR, sqrt-scaled to batch 32
        return sweep["vit_b"]["best_lr"] * 0.5
    return sweep[backbone]["best_lr"]


def run(cmd, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"$ {' '.join(map(str, cmd))}  > {log}", flush=True)
    with open(log, "a") as f:
        subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, check=True,
                       env={**os.environ, "PYTHONWARNINGS": "ignore", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                            "HF_HUB_DISABLE_SYMLINKS_WARNING": "1"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["train", "eval", "zeroshot", "bench"])
    ap.add_argument("--exps", nargs="+", default=list(EXPERIMENTS))
    args = ap.parse_args()
    logs = Path("outputs/logs")
    sweep = json.loads(Path("outputs/sweep/summary.json").read_text())
    alpha_file = Path("outputs/sweep/alpha.json")
    alpha = json.loads(alpha_file.read_text())["best_alpha"] if alpha_file.exists() else 0.5

    if args.only in (None, "train"):
        for name in args.exps:
            bb, ep, bs, r = EXPERIMENTS[name]
            out = Path("outputs/runs") / name
            if (out / "history.json").exists() and (out / "best.pt").exists() and \
                    (len(json.loads((out / "history.json").read_text())) >= ep or (out / "DONE").exists()):
                continue
            run([PY, "scripts/train.py", "--backbone", bb, "--epochs", ep, "--batch-size", bs,
                 "--lr", lr_for(bb, sweep), "--train-r", r, "--cw-alpha", alpha, "--workers", 12, "--out", out],
                logs / f"train_{name}.log")
            (out / "DONE").write_text("ok")

    if args.only in (None, "eval"):
        for name in args.exps:
            bb = EXPERIMENTS[name][0]
            grid = [0] if bb == "resnet50" else (R384 if bb.endswith("384") else R224)
            # val sweep: used to pick operating points without touching test; test: reported
            for split, prefix in (("val", "val_"), ("test", "")):
                todo = [r for r in grid if not (Path("outputs/eval") / name / f"{prefix}r{r}_metrics.json").exists()]
                if todo:
                    run([PY, "scripts/evaluate.py", "--run", f"outputs/runs/{name}", "--split", split,
                         "--r", *todo], logs / f"eval_{name}.log")

    if args.only in (None, "zeroshot"):
        todo = [v for v in VLMS if not (Path("outputs/eval") / f"{v}_probe" / "r0_metrics.json").exists()]
        if todo:
            run([PY, "scripts/zeroshot.py", "--vlm", *todo], logs / "zeroshot.log")

    if args.only in (None, "bench"):
        run([PY, "scripts/benchmark.py", "--models", "resnet50", "deit_s", "vit_b", "vit_b_384", *VLMS],
            logs / "bench.log")


if __name__ == "__main__":
    main()
