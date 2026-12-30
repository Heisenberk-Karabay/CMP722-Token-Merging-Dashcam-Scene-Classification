"""Training / inference loops shared by the scripts."""
import math
import time
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from .labels import HEADS, IGNORE


def multitask_loss(out: Dict[str, torch.Tensor], y: torch.Tensor, cw: Dict[str, torch.Tensor],
                   head_w: Dict[str, float], smoothing: float):
    """Weighted sum of per-head class-weighted cross-entropies; IGNORE targets are masked.
    Each head is normalised by the summed class weights of its valid targets (the same as
    PyTorch's weighted 'mean'), but a batch with no valid target for a head contributes 0."""
    total, parts = 0.0, {}
    for j, h in enumerate(HEADS):
        t = y[:, j]
        valid = t != IGNORE
        l = F.cross_entropy(out[h].float(), t.clamp_min(0), weight=cw[h], reduction="none",
                            label_smoothing=smoothing)
        denom = (cw[h][t.clamp_min(0)] * valid).sum().clamp_min(1e-6)
        lh = (l * valid).sum() / denom
        parts[h] = lh.detach()
        total = total + head_w[h] * lh
    return total, parts


def param_groups(model, weight_decay: float):
    skip = set()
    if hasattr(model.backbone, "no_weight_decay"):
        skip = {f"backbone.{n}" for n in model.backbone.no_weight_decay()}
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or n in skip else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def cosine_with_warmup(opt, warmup_steps: int, total_steps: int, min_ratio: float = 0.01):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def train_one_epoch(model, loader, opt, sched, cw, head_w, smoothing, device, clip=1.0, log_every=100):
    model.train()
    t0, n_img, run = time.time(), 0, {h: 0.0 for h in HEADS}
    run_loss = 0.0
    for it, (x, y) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
        loss, parts = multitask_loss(out, y, cw, head_w, smoothing)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        sched.step()
        n_img += x.shape[0]
        run_loss += loss.item()
        for h in HEADS:
            run[h] += parts[h].item()
        if log_every and (it + 1) % log_every == 0:
            k = it + 1
            print(f"  it {k}/{len(loader)} loss {run_loss / k:.4f} "
                  + " ".join(f"{h} {run[h] / k:.3f}" for h in HEADS)
                  + f" lr {sched.get_last_lr()[0]:.2e} {n_img / (time.time() - t0):.0f} img/s", flush=True)
    k = max(1, len(loader))
    return {"loss": run_loss / k, **{f"loss_{h}": run[h] / k for h in HEADS},
            "img_per_s": n_img / (time.time() - t0), "time_s": time.time() - t0}


@torch.no_grad()
def predict(model, loader, device, amp: bool = True):
    """Returns (targets [N,3], {head: softmax probs [N,C]})."""
    model.eval()
    probs = {h: [] for h in HEADS}
    ys = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            out = model(x)
        for h in HEADS:
            probs[h].append(out[h].float().softmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), {h: torch.cat(v).numpy() for h, v in probs.items()}


def save_predictions(path, names, targets, probs, **extra):
    np.savez_compressed(path, names=np.array(names), targets=targets,
                        **{f"prob_{h}": p for h, p in probs.items()}, **extra)
