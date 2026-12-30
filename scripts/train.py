"""Fine-tune a multi-task driving-condition classifier (B0 / B1 / M2 in the proposal).

Examples:
    python scripts/train.py --backbone deit_s --lr 1e-4 --epochs 12 --out outputs/runs/deit_s
    python scripts/train.py --backbone deit_s --train-r 16 --out outputs/runs/deit_s_tome16  # M2
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dcr.data import class_weights, load_table, make_loader  # noqa: E402
from dcr.engine import cosine_with_warmup, param_groups, predict, save_predictions, train_one_epoch  # noqa: E402
from dcr.labels import HEADS  # noqa: E402
from dcr.metrics import all_metrics, summary  # noqa: E402
from dcr.models import build_model  # noqa: E402


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--drop-path", type=float, default=0.1)
    ap.add_argument("--cw-alpha", type=float, default=0.5, help="class weight = n_c^-alpha (0 = off)")
    ap.add_argument("--head-weights", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    ap.add_argument("--train-r", type=int, default=0, help="ToMe merge rate during training (M2)")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--subset", type=float, default=1.0, help="fraction of train used (LR sweeps)")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop each epoch early")
    return ap.parse_args(argv)


def main(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    df = load_table(args.root)
    tr, va = df[df.split == "train"], df[df.split == "val"]
    if args.subset < 1.0:
        tr = tr.sample(frac=args.subset, random_state=args.seed)

    model = build_model(args.backbone, drop_path=args.drop_path)
    if args.train_r:
        model.enable_tome(args.train_r)
    if not model.is_vit:
        model = model.to(memory_format=torch.channels_last)
    model.to(device)
    size = model.img_size
    tl = make_loader(tr, args.root, size, model.mean, model.std, True, args.batch_size, args.workers)
    # few val workers: on Windows every worker is a full process (~0.8 GB), RAM runs out otherwise
    vl = make_loader(va, args.root, size, model.mean, model.std, False, 128, min(4, args.workers))

    cw = {h: w.to(device) for h, w in class_weights(tr, args.cw_alpha).items()}
    head_w = dict(zip(HEADS, args.head_weights))
    opt = torch.optim.AdamW(param_groups(model, args.weight_decay), lr=args.lr, betas=(0.9, 0.999))
    steps_per_epoch = len(tl) if not args.max_steps else min(len(tl), args.max_steps)
    sched = cosine_with_warmup(opt, int(args.warmup_epochs * steps_per_epoch), args.epochs * steps_per_epoch)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    print(f"[train] {args.backbone} size {size} train {len(tr)} val {len(va)} "
          f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M r_train {args.train_r}", flush=True)

    best, bad, history = -1.0, 0, []
    for epoch in range(args.epochs):
        if args.max_steps:
            tl_epoch = (b for i, b in zip(range(args.max_steps), tl))
            tr_stats = train_one_epoch(model, _Sized(tl_epoch, args.max_steps), opt, sched, cw, head_w,
                                       args.smoothing, device, log_every=50)
        else:
            tr_stats = train_one_epoch(model, tl, opt, sched, cw, head_w, args.smoothing, device)
        t0 = time.time()
        y, probs = predict(model, vl, device)
        m = all_metrics(y, probs)
        rec = {"epoch": epoch + 1, **tr_stats, "val_time_s": time.time() - t0,
               "val_mean_macro_f1": m["mean_macro_f1"], "val_mean_acc": m["mean_acc"],
               **{f"val_{h}_acc": m[h]["acc"] for h in HEADS},
               **{f"val_{h}_f1": m[h]["macro_f1"] for h in HEADS}}
        history.append(rec)
        print(f"[epoch {epoch + 1}/{args.epochs}] loss {tr_stats['loss']:.4f} "
              f"{tr_stats['img_per_s']:.0f} img/s {tr_stats['time_s']:.0f}s | val {summary(m)}", flush=True)
        if m["mean_macro_f1"] > best:
            best, bad = m["mean_macro_f1"], 0
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch + 1,
                        "val": {k: v for k, v in m.items() if k in ("mean_macro_f1", "mean_acc")}},
                       out / "best.pt")
            save_predictions(out / "val_pred.npz", vl.dataset.names, y, probs)
            (out / "val_metrics.json").write_text(json.dumps(m, indent=2))
        else:
            bad += 1
        (out / "history.json").write_text(json.dumps(history, indent=2))
        if bad >= args.patience:
            print(f"[train] early stop at epoch {epoch + 1}; best val mean F1 {best:.4f}")
            break
    print(f"[train] done; best val mean macro-F1 {best:.4f}")


class _Sized:
    def __init__(self, it, n):
        self.it, self.n = it, n

    def __iter__(self):
        return iter(self.it)

    def __len__(self):
        return self.n


if __name__ == "__main__":
    main(get_args())
