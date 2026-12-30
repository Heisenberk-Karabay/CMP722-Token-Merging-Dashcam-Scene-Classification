"""Qualitative figures: token-merge maps (which regions ToMe merges) and failure cases.

Usage:
    python scripts/visualize.py --run outputs/runs/vit_b --fail-run outputs/runs/vit_b
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dcr import plotstyle as ps  # noqa: E402
from dcr.data import BDDConditions, build_transform, load_table  # noqa: E402
from dcr.labels import CLASSES, HEAD_TITLES, HEADS, IGNORE  # noqa: E402
from dcr.models import load_checkpoint  # noqa: E402
from dcr.vis import denormalize, merge_map, predict_with_map  # noqa: E402

FIG = Path("report/figures")


def pick_examples(df, seed=1):
    """One test frame per salient condition, so the panel covers the label space."""
    want = [("weather", "clear", "timeofday", "daytime"), ("weather", "rainy", "timeofday", "night"),
            ("weather", "snowy", "timeofday", "daytime"), ("weather", "foggy", None, None),
            ("scene", "tunnel", None, None), ("scene", "highway", "timeofday", "dawn/dusk")]
    rows = []
    for h1, v1, h2, v2 in want:
        sub = df[df[h1] == v1]
        if h2:
            sub = sub[sub[h2] == v2]
        rows.append(sub.sample(1, random_state=seed).index[0])
    return df.loc[rows]


def fig_merge_maps(run, rs, out_name):
    """Columns: test frames; rows: the input (with the r = 0 prediction) and its merge maps."""
    device = torch.device("cuda")
    model = load_checkpoint(Path(run) / "best.pt", device)
    if model.tome_info is None:
        model.enable_tome(0)
    df = load_table()
    ex = pick_examples(df[df.split == "test"])
    ds = BDDConditions(ex, "data", model.img_size, build_transform(model.img_size, model.mean, model.std, False))
    rows = [0] + list(rs)
    fig, axes = plt.subplots(len(rows), len(ex), figsize=(ps.PAGE_W, 1.42 * len(rows) + 0.25))
    for i in range(len(ex)):
        x, y = ds[i]
        img = denormalize(x, model.mean, model.std)
        gt = "\n".join(CLASSES[h][t] for h, t in zip(HEADS, y.tolist()) if t != IGNORE)
        axes[0, i].set_title(f"true:\n{gt}", fontsize=5.5, color=ps.INK)
        for j, r in enumerate(rows):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                probs, groups = predict_with_map(model, x[None].to(device), r)
            pred = ", ".join(CLASSES[h][int(probs[h].argmax())] for h in HEADS)
            ax = axes[j, i]
            ax.imshow(merge_map(img, groups) if r > 0 and groups is not None else img)
            ax.set_xlabel(pred.replace(", ", ",\n", 1), fontsize=5, color=ps.INK2, labelpad=1.5)
            if i == 0:
                n_tok = model.tome_info["tokens"][-1]
                ax.set_ylabel("input, r=0" if r == 0 else f"r={r}\n({n_tok} tokens left)", fontsize=6)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout(w_pad=0.3, h_pad=0.2)
    ps.save(fig, FIG / out_name)


def fig_failures(run, per_head=(("weather", 3), ("scene", 3), ("timeofday", 2)), pool=20, seed=0):
    """Confident mistakes of the given run at r = 0, drawn from each head's most confident errors."""
    p = np.load(Path("outputs/eval") / Path(run).name / "r0_pred.npz")
    df = load_table().set_index("name")
    names, y = p["names"], p["targets"]
    rng = np.random.default_rng(seed)
    chosen = []
    for h, k in per_head:
        j = HEADS.index(h)
        pr = p[f"prob_{h}"]
        wrong = np.where((y[:, j] != IGNORE) & (pr.argmax(1) != y[:, j]))[0]
        top = wrong[np.argsort(-pr[wrong].max(1))][:pool]
        chosen += [(h, i) for i in sorted(rng.choice(top, size=min(k, len(top)), replace=False))]
    cols = (len(chosen) + 1) // 2
    fig, axes = plt.subplots(2, cols, figsize=(ps.PAGE_W, 2.85))
    for ax, (h, i) in zip(axes.flat, chosen):
        name = names[i]
        img = plt.imread(Path("data/cache/s256") / df.loc[name, "official_split"] / name)
        ax.imshow(img)
        pr = p[f"prob_{h}"][i]
        t, pp = CLASSES[h][y[i, HEADS.index(h)]], CLASSES[h][int(pr.argmax())]
        ax.set_title(f"{HEAD_TITLES[h]}: true {t}\npredicted {pp} ({100 * pr.max():.0f}%)", fontsize=5.5)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout(w_pad=0.3, h_pad=0.8)
    ps.save(fig, FIG / "failures")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/runs/vit_b")
    ap.add_argument("--rs", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--fail-run", default=None)
    args = ap.parse_args()
    ps.setup()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_merge_maps(args.run, args.rs, "merge_maps")
    fig_failures(args.fail_run or args.run)


if __name__ == "__main__":
    main()
