"""Class-weight exponent sweep (w_c ~ n_c^-alpha) on the validation split, DeiT-S, same short
schedule and best LR as the LR sweep. alpha = 0.5 is the LR-sweep run itself.

Usage:
    python scripts/sweep_alpha.py
"""
import json
import subprocess
import sys
from pathlib import Path

ALPHAS = [0.0, 0.25, 0.5, 1.0]


def main():
    out = Path("outputs/sweep")
    summary = json.loads((out / "summary.json").read_text())
    lr = summary["deit_s"]["best_lr"]
    res = {}
    for a in ALPHAS:
        run = out / (f"deit_s_lr{lr:g}" if a == 0.5 else f"deit_s_lr{lr:g}_alpha{a:g}")
        if not (run / "history.json").exists() or len(json.loads((run / "history.json").read_text())) < 3:
            subprocess.run([sys.executable, "scripts/train.py", "--backbone", "deit_s", "--lr", str(lr),
                            "--epochs", "3", "--subset", "0.3", "--warmup-epochs", "0.5", "--patience", "99",
                            "--workers", "12", "--cw-alpha", str(a), "--out", str(run)], check=True)
        hist = json.loads((run / "history.json").read_text())
        best = max(hist, key=lambda h: h["val_mean_macro_f1"])
        res[f"{a:g}"] = {k: best[k] for k in best if k.startswith("val_")}
    res["best_alpha"] = float(max((k for k in res), key=lambda k: res[k]["val_mean_macro_f1"]))
    (out / "alpha.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: (v["val_mean_macro_f1"] if isinstance(v, dict) else v) for k, v in res.items()}, indent=2))


if __name__ == "__main__":
    main()
