"""Turn outputs/eval + outputs/bench into the report's tables (LaTeX + Markdown) and figures.

Operating points are selected on the validation split and reported on test.

Usage:
    python scripts/analyze.py
"""
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dcr import plotstyle as ps  # noqa: E402
from dcr.labels import CLASSES, HEADS, HEAD_TITLES, IGNORE  # noqa: E402
from dcr.metrics import head_metrics  # noqa: E402

EVAL = Path(os.environ.get("DCR_EVAL", "outputs/eval"))
BENCH = Path(os.environ.get("DCR_BENCH", "outputs/bench/bench.json"))
FIG = Path(os.environ.get("DCR_FIG", "report/figures"))
TAB = Path(os.environ.get("DCR_TAB", "report/tables"))
RESULTS_MD = Path(os.environ.get("DCR_MD", "outputs/results.md"))

RUN_BACKBONE = {"resnet50": "resnet50", "deit_s": "deit_s", "vit_b": "vit_b", "vit_b_384": "vit_b_384",
                "deit_s_tome8": "deit_s", "deit_s_tome16": "deit_s", "vit_b_tome16": "vit_b",
                "vit_b_384_tome32": "vit_b_384"}
VLM_NAMES = {"clip_b32": "CLIP ViT-B/32", "siglip2_b16": "SigLIP 2 B/16",
             "siglip2_so400m": "SigLIP 2 So400m/14@384"}
BB_NAMES = {"resnet50": "ResNet-50", "deit_s": "DeiT-S/16", "vit_b": "ViT-B/16", "vit_b_384": "ViT-B/16@384"}
BB_STYLE = {"deit_s": (ps.SERIES[0], "o"), "vit_b": (ps.SERIES[1], "s"), "vit_b_384": (ps.SERIES[2], "^")}
SHORT = {"weather": "Wea.", "scene": "Scene", "timeofday": "Time"}
CPU_KEY = "cpu_ms_bs1_4t"

# BDD100K paper, Fig. 4: per-class accuracy (= recall) of a DLA-34 tagging model.
PAPER_DLA34 = {
    "weather": {"clear": 93.4, "overcast": 77.2, "snowy": 77.0, "rainy": 65.9, "partly cloudy": 53.4,
                "foggy": 0.0},
    "scene": {"city street": 86.1, "tunnel": 70.4, "highway": 67.8, "residential": 50.5,
              "parking lot": 30.6, "gas stations": 0.0},
}


# ----------------------------------------------------------------------------- loading
def metrics(run, r=0, split="test"):
    p = EVAL / run / (f"r{r}_metrics.json" if split == "test" else f"{split}_r{r}_metrics.json")
    return json.loads(p.read_text()) if p.exists() else None


def preds(run, r=0):
    p = EVAL / run / f"r{r}_pred.npz"
    return np.load(p) if p.exists() else None


def r_values(run, split="test"):
    pre = "r" if split == "test" else f"{split}_r"
    rs = []
    for p in (EVAL / run).glob(f"{pre}*_metrics.json"):
        s = p.name[len(pre):-len("_metrics.json")]
        if s.isdigit():
            rs.append(int(s))
    return sorted(rs)


def load_bench():
    if not BENCH.exists():
        return {}
    return {(b["model"], b["r"]): b for b in json.loads(BENCH.read_text())}


def cost(bench, run, r):
    key = (RUN_BACKBONE.get(run, run.rsplit("_", 1)[0]), r)
    return bench.get(key, {})


def label(run, r):
    if run in RUN_BACKBONE:
        bb = BB_NAMES[RUN_BACKBONE[run]]
        if "tome" in run:
            return f"{bb} ToMe-trained r={run.split('tome')[1]} @ r={r}"
        return bb if r == 0 else f"{bb} + ToMe r={r}"
    vlm, kind = run.rsplit("_", 1)
    return f"{VLM_NAMES[vlm]} " + {"zs1": "zero-shot (1 prompt)", "zs": "zero-shot (ensemble)",
                                   "probe": "linear probe"}[kind]


def short_label(run, r):
    """Compact LaTeX row name for the wide results table."""
    if run in RUN_BACKBONE:
        bb = BB_NAMES[RUN_BACKBONE[run]]
        if "tome" in run:
            return f"{bb}, trained with $r={run.split('tome')[1]}$"
        return bb if r == 0 else f"{bb} + ToMe $r={r}$"
    vlm, kind = run.rsplit("_", 1)
    kind = {"zs1": "zero-shot, 1 prompt", "zs": "zero-shot, ensemble", "probe": r"linear probe"}[kind]
    return f"{VLM_NAMES[vlm].replace('SigLIP 2', 'SigLIP2')} {kind}"


# ----------------------------------------------------------------------------- bootstrap
def _macro_f1(y, pred, k):
    """Macro-F1 over all k classes, an absent class scoring 0 (= sklearn, zero_division=0)."""
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    den = cm.sum(0) + cm.sum(1)
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0).mean()


def boot_scores(run, r, idx):
    """Mean macro-F1 and mean accuracy (%) of a run on each bootstrap resample of the test frames."""
    p = preds(run, r)
    y = p["targets"]
    f1, acc = np.zeros(len(idx)), np.zeros(len(idx))
    for j, h in enumerate(HEADS):
        k = len(CLASSES[h])
        yh, ph = y[:, j], p[f"prob_{h}"].argmax(1)
        for b, ii in enumerate(idx):
            yy, pp = yh[ii], ph[ii]
            keep = yy != IGNORE
            f1[b] += _macro_f1(yy[keep], pp[keep], k) / len(HEADS)
            acc[b] += (yy[keep] == pp[keep]).mean() / len(HEADS)
    return 100 * f1, 100 * acc


def bootstrap_table(md, n_boot=1000, seed=0):
    """Paired bootstrap (same resampled test frames for both models) of the key differences."""
    pairs = [("ViT-B/16 vs ResNet-50", ("vit_b", 0), ("resnet50", 0)),
             ("ViT-B/16 vs DeiT-S/16", ("vit_b", 0), ("deit_s", 0)),
             ("DeiT-S + ToMe $r=16$ vs $r=0$ (M1)", ("deit_s", 16), ("deit_s", 0)),
             ("ViT-B + ToMe $r=8$ vs $r=0$ (M1)", ("vit_b", 8), ("vit_b", 0)),
             ("ViT-B + ToMe $r=16$ vs $r=0$ (M1)", ("vit_b", 16), ("vit_b", 0)),
             ("ViT-B@384 + ToMe $r=32$ vs $r=0$ (M1)", ("vit_b_384", 32), ("vit_b_384", 0)),
             ("ViT-B@384 + ToMe $r=47$ vs $r=0$ (M1)", ("vit_b_384", 47), ("vit_b_384", 0)),
             ("DeiT-S at $r=16$: M2 vs M1", ("deit_s_tome16", 16), ("deit_s", 16)),
             ("ViT-B at $r=16$: M2 vs M1", ("vit_b_tome16", 16), ("vit_b", 16)),
             ("ViT-B@384 at $r=32$: M2 vs M1", ("vit_b_384_tome32", 32), ("vit_b_384", 32)),
             ("ViT-B@384 at $r=47$: M2 vs M1", ("vit_b_384_tome32", 47), ("vit_b_384", 47)),
             ("SigLIP2 So400m probe vs ViT-B/16", ("siglip2_so400m_probe", 0), ("vit_b", 0)),
             ("SigLIP2 B/16 zero-shot vs ViT-B/16", ("siglip2_b16_zs1", 0), ("vit_b", 0))]
    pairs = [t for t in pairs if preds(*t[1]) is not None and preds(*t[2]) is not None]
    if not pairs:
        return
    n = len(preds(*pairs[0][1])["targets"])
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    cache = {}

    def scores(m):
        if m not in cache:
            cache[m] = boot_scores(*m, idx)
        return cache[m]

    lines = [r"\begin{table}[t]", r"\centering",
             rf"\caption{{Paired bootstrap of test differences ({n_boot} resamples of the 10k test frames, "
             r"both models scored on the same resample): mean macro-F1 and mean accuracy difference "
             r"(pp) with 95\% interval. An interval that contains 0 means the difference is not significant.}",
             r"\label{tab:boot}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lrr}", r"\toprule", r"Comparison & $\Delta$ mean F1 & $\Delta$ mean acc \\",
             r"\midrule"]
    md.append(f"\n### Paired bootstrap, test ({n_boot} resamples): difference in pp, 95% interval\n\n"
              "| Comparison | d mean F1 | 95% CI | d mean acc | 95% CI |\n|---|---|---|---|---|")
    for name, a, b in pairs:
        fa, aa = scores(a)
        fb, ab = scores(b)
        df_, da = fa - fb, aa - ab
        (f_lo, f_hi), (a_lo, a_hi) = np.percentile(df_, [2.5, 97.5]), np.percentile(da, [2.5, 97.5])
        f0 = 100 * (metrics(*a)["mean_macro_f1"] - metrics(*b)["mean_macro_f1"])
        a0 = 100 * (metrics(*a)["mean_acc"] - metrics(*b)["mean_acc"])
        lines.append(f"{name} & {f0:+.1f} [{f_lo:+.1f}, {f_hi:+.1f}] & {a0:+.2f} [{a_lo:+.2f}, {a_hi:+.2f}] \\\\")
        md.append(f"| {name.replace('$', '')} | {f0:+.1f} | [{f_lo:+.1f}, {f_hi:+.1f}] | {a0:+.2f} | "
                  f"[{a_lo:+.2f}, {a_hi:+.2f}] |")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (TAB / "boot.tex").write_text("\n".join(lines))


def flip_table(md, cases=(("deit_s", 16), ("vit_b", 16), ("vit_b_384", 47))):
    """Which frames change their prediction when merging is switched on, and in which direction."""
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Test frames whose prediction changes between $r=0$ and the largest $r$ (off-the-shelf). "
             r"Conf.: mean top-class probability at $r=0$ of the frames that flip vs.\ those that do not; "
             r"$\checkmark{\rightarrow}\times$: correct at $r=0$, wrong after merging, and vice versa.}",
             r"\label{tab:flips}", r"\footnotesize", r"\setlength{\tabcolsep}{2pt}",
             r"\begin{tabular}{llrrrrr}", r"\toprule",
             r" & & & \multicolumn{2}{c}{Conf.\ at $r=0$} & & \\", r"\cmidrule(lr){4-5}",
             r"Model & Head & Flips & flip & stable & $\checkmark{\rightarrow}\times$ & $\times{\rightarrow}\checkmark$ \\",
             r"\midrule"]
    md.append("\n### Prediction flips r=0 -> r_max (test, off-the-shelf)\n\n"
              "| Model | Head | flips (%) | conf r=0 flipped | conf r=0 stable | correct->wrong | wrong->correct |\n"
              "|---|---|---|---|---|---|---|")
    for i, (run, r) in enumerate(cases):
        p0, p1 = preds(run, 0), preds(run, r)
        if p0 is None or p1 is None:
            continue
        if i:
            lines.append(r"\midrule")
        y = p0["targets"]
        for j, h in enumerate(HEADS):
            keep = y[:, j] != IGNORE
            a, b = p0[f"prob_{h}"], p1[f"prob_{h}"]
            pa, pb = a.argmax(1), b.argmax(1)
            flip, stable = (pa != pb) & keep, (pa == pb) & keep
            conf = a.max(1)
            lost = int((flip & (pa == y[:, j])).sum())
            won = int((flip & (pb == y[:, j])).sum())
            share = 100 * flip.sum() / keep.sum()
            name = f"{BB_NAMES[run]}, $r={r}$" if j == 0 else ""
            lines.append(f"{name} & {HEAD_TITLES[h]} & {share:.1f}\\% & {conf[flip].mean():.2f} & "
                         f"{conf[stable].mean():.2f} & {lost} & {won} \\\\")
            md.append(f"| {BB_NAMES[run]} r={r} | {HEAD_TITLES[h]} | {share:.1f} | {conf[flip].mean():.2f} | "
                      f"{conf[stable].mean():.2f} | {lost} | {won} |")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "flips.tex").write_text("\n".join(lines))


# ----------------------------------------------------------------------------- tables
def main_rows():
    rows = [("B0", "resnet50", 0), ("B1", "deit_s", 0), ("B1", "vit_b", 0), ("B1", "vit_b_384", 0),
            ("M1", "deit_s", 8), ("M1", "deit_s", 16), ("M1", "vit_b", 8), ("M1", "vit_b", 16),
            ("M1", "vit_b_384", 16), ("M1", "vit_b_384", 32),
            ("M2", "deit_s_tome8", 8), ("M2", "deit_s_tome16", 16), ("M2", "vit_b_tome16", 16),
            ("M2", "vit_b_384_tome32", 32)]
    for vid, vlm in (("Z1", "clip_b32"), ("Z2", "siglip2_b16"), ("Z2", "siglip2_so400m")):
        rows += [(vid, f"{vlm}_{k}", 0) for k in ("zs1", "zs", "probe")]
    return [(g, run, r) for g, run, r in rows if metrics(run, r)]


def results_frame(bench):
    recs = []
    for g, run, r in main_rows():
        m, c = metrics(run, r), cost(bench, run, r)
        rec = {"id": g, "model": label(run, r), "run": run, "r": r}
        for h in HEADS:
            rec[f"{h}_acc"], rec[f"{h}_f1"] = 100 * m[h]["acc"], 100 * m[h]["macro_f1"]
            rec[f"{h}_bacc"] = 100 * m[h]["balanced_acc"]
        rec["mean_f1"] = 100 * m["mean_macro_f1"]
        rec["gflops"] = c.get("gflops")
        rec["img_s"] = c.get("gpu_img_per_s_bs64")
        rec["gpu_ms"] = c.get("gpu_ms_bs1")
        rec["graph_ms"] = c.get("gpu_ms_bs1_graph")
        rec["cpu_ms"] = c.get(CPU_KEY)
        recs.append(rec)
    return pd.DataFrame(recs)


def fmt(v, nd=1):
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def bold_best(df, cols, groups):
    """Indices of the best value per column among trained models (B*/M*) — bolded in LaTeX."""
    best = {}
    sub = df[df["id"].isin(groups)]
    for c in cols:
        if sub[c].notna().any():
            best[c] = sub[c].idxmax()
    return best


def write_main_table(df):
    cols = [f"{h}_{k}" for h in HEADS for k in ("acc", "f1")] + ["mean_f1"]
    best = bold_best(df, cols, ["B0", "B1", "M1", "M2"])
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Test results (official BDD100K val, 10k frames). Acc and macro-F1 in \%. "
             r"Throughput: RTX~5070, batch 64, bf16. Latency: batch 1; GPU bf16, run eagerly or replayed as a "
             r"CUDA graph; CPU fp32 with 4 threads. GFLOPs counted as multiply-accumulates. "
             r"Best trained-model value per column in bold.}",
             r"\label{tab:main}", r"\setlength{\tabcolsep}{3.0pt}", r"\footnotesize",
             r"\begin{tabular}{llcccccccrrrrr}", r"\toprule",
             r" & & \multicolumn{2}{c}{Weather} & \multicolumn{2}{c}{Scene} & \multicolumn{2}{c}{Time of day} & "
             r"Mean & & GPU & \multicolumn{2}{c}{GPU ms} & CPU \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){12-13}",
             r"ID & Model & Acc & F1 & Acc & F1 & Acc & F1 & F1 & GFLOPs & img/s & eager & graph & ms \\",
             r"\midrule"]
    prev = None
    for i, row in df.iterrows():
        if prev is not None and row["id"][0] != prev[0]:
            lines.append(r"\midrule")
        prev = row["id"]
        cells = [row["id"], short_label(row["run"], row["r"])]
        for c in cols:
            s = fmt(row[c])
            cells.append(rf"\textbf{{{s}}}" if best.get(c) == i else s)
        cells += [fmt(row["gflops"], 2), fmt(row["img_s"], 0), fmt(row["gpu_ms"], 2), fmt(row["graph_ms"], 2),
                  fmt(row["cpu_ms"], 1)]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (TAB / "main.tex").write_text("\n".join(lines))


def md_table(df, cols, headers, nd=None):
    nd = nd or {}
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for _, row in df.iterrows():
        out.append("| " + " | ".join(
            str(row[c]) if isinstance(row[c], str) else fmt(row[c], nd.get(c, 1)) for c in cols) + " |")
    return "\n".join(out)


def per_class_table(run, r, md):
    m = metrics(run, r)
    lines = [r"\begin{table}[t]", r"\centering",
             rf"\caption{{Per-class test precision / recall / F1 (\%) of {label(run, r)}. "
             r"$n$: test frames.}", r"\label{tab:perclass}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{llrrrr}", r"\toprule", r"Head & Class & $n$ & P & R & F1 \\", r"\midrule"]
    md.append(f"\n### Per-class results: {label(run, r)}\n\n| Head | Class | n | P | R | F1 |\n|---|---|---|---|---|---|")
    for h in HEADS:
        for j, c in enumerate(CLASSES[h]):
            pc = m[h]["per_class"][c]
            head = HEAD_TITLES[h] if j == 0 else ""
            lines.append(f"{head} & {c} & {pc['support']} & {100 * pc['precision']:.1f} & "
                         f"{100 * pc['recall']:.1f} & {100 * pc['f1']:.1f} \\\\")
            md.append(f"| {HEAD_TITLES[h]} | {c} | {pc['support']} | {100 * pc['precision']:.1f} | "
                      f"{100 * pc['recall']:.1f} | {100 * pc['f1']:.1f} |")
        if h != HEADS[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "perclass.tex").write_text("\n".join(lines))


def paper_table(runs, md):
    """Per-class recall vs the BDD100K paper's DLA-34 tagging baseline."""
    have = [(run, r) for run, r in runs if metrics(run, r)]
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Per-class accuracy (recall, \%) against the DLA-34 tagging baseline of the BDD100K "
             r"paper~\cite{yu2020bdd100k}; ``avg'' is the mean over classes (balanced accuracy).}",
             r"\label{tab:paper}", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{ll" + "r" * (1 + len(have)) + "}", r"\toprule",
             "Head & Class & DLA-34 & " + " & ".join(BB_NAMES.get(run, run) if run in BB_NAMES else
                                                     label(run, r).split(" (")[0] for run, r in have) + r" \\",
             r"\midrule"]
    md.append("\n### Per-class recall vs BDD100K paper (DLA-34)\n\n| Head | Class | DLA-34 | "
              + " | ".join(label(run, r) for run, r in have) + " |\n|" + "---|" * (3 + len(have)))
    for h in ("weather", "scene"):
        for c in CLASSES[h] + ["avg"]:
            ours = []
            for run, r in have:
                m = metrics(run, r)[h]
                ours.append(100 * (m["balanced_acc"] if c == "avg" else m["per_class"][c]["recall"]))
            paper = np.mean(list(PAPER_DLA34[h].values())) if c == "avg" else PAPER_DLA34[h][c]
            head = HEAD_TITLES[h] if c == CLASSES[h][0] else ""
            cname = r"\textit{avg}" if c == "avg" else c
            lines.append(f"{head} & {cname} & {paper:.1f} & " + " & ".join(f"{v:.1f}" for v in ours) + r" \\")
            md.append(f"| {HEAD_TITLES[h]} | {c} | {paper:.1f} | " + " | ".join(f"{v:.1f}" for v in ours) + " |")
        if h == "weather":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "paper.tex").write_text("\n".join(lines))


def candidates(bench):
    """Every (trained run, r) with val + test metrics and a speed measurement."""
    out = []
    for run in RUN_BACKBONE:
        for r in r_values(run, "val"):
            mv, mt, c = metrics(run, r, "val"), metrics(run, r), cost(bench, run, r)
            if mv and mt and c:
                out.append({"run": run, "r": r, "val_f1": 100 * mv["mean_macro_f1"],
                            "test_f1": 100 * mt["mean_macro_f1"], "cpu_ms": c.get(CPU_KEY),
                            "gpu_ms": c["gpu_ms_bs1"], "graph_ms": c.get("gpu_ms_bs1_graph"),
                            "img_s": c["gpu_img_per_s_bs64"], "gflops": c["gflops"]})
    return pd.DataFrame(out)


def operating_points(bench, md):
    cand = candidates(bench)
    if cand.empty:
        return
    budgets = [("CPU", "cpu_ms", b) for b in (15, 20, 33, 66, 100)] + [("GPU", "graph_ms", b) for b in (1, 2)]
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Operating point per latency budget: the (model, $r$) with the best "
             r"\emph{validation} mean macro-F1 whose batch-1 latency fits the budget; test F1 reported. "
             r"Where DeiT-S/16 is selected, its lead rests on 2 validation frames and we recommend "
             r"ResNet-50 instead (see text). "
             r"CPU: fp32, 4 threads (in-vehicle proxy); 33\,ms = 30 FPS. GPU: bf16, CUDA-graph replay.}",
             r"\label{tab:oppoint}", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{lllrrr}", r"\toprule",
             r"Budget & Model & $r$ & ms & Val F1 & Test F1 \\", r"\midrule"]
    md.append("\n### Operating points (selected on val, reported on test)\n\n"
              "| Budget | Model | r | ms | Val mean F1 | Test mean F1 |\n|---|---|---|---|---|---|")
    for dev, col, b in budgets:
        ok = cand[cand[col].notna() & (cand[col] <= b)]
        if ok.empty:
            lines.append(f"{dev} $\\le$ {b}\\,ms & -- & & & & \\\\")
            continue
        best = ok.loc[ok["val_f1"].idxmax()]
        name = short_label(best["run"], 0)  # the r actually used is its own column
        lines.append(f"{dev} $\\le$ {b}\\,ms & {name} & {best['r']} & {best[col]:.1f} & "
                     f"{best['val_f1']:.1f} & {best['test_f1']:.1f} \\\\")
        md.append(f"| {dev} <= {b} ms | {name.replace('$', '')} | {best['r']} | {best[col]:.1f} | {best['val_f1']:.1f} | "
                  f"{best['test_f1']:.1f} |")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "oppoint.tex").write_text("\n".join(lines))


def split_table(md):
    stats = json.loads(Path("data/split_stats.json").read_text())
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Frames per class in our splits. Val is a session-grouped, class-stratified 10\% of the "
             r"official train split; test is the official val split. ``undefined'' frames are masked per head.}",
             r"\label{tab:data}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{llrrr}", r"\toprule", r"Head & Class & Train & Val & Test \\", r"\midrule"]
    for h in HEADS:
        for j, (c, v) in enumerate(stats["per_class"][h].items()):
            head = HEAD_TITLES[h] if j == 0 else ""
            lines.append(f"{head} & {c} & {v['train']:,} & {v['val']:,} & {v['test']:,} \\\\".replace(",", "{,}"))
        if h != HEADS[-1]:
            lines.append(r"\midrule")
    n = stats["n"]
    lines += [r"\midrule", f"Total & & {n['train']:,} & {n['val']:,} & {n['test']:,} \\\\".replace(",", "{,}"),
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "data.tex").write_text("\n".join(lines))


# ----------------------------------------------------------------------------- figures
def curve(run, bench, key, split="test", y="mean"):
    xs, ys, rs = [], [], []
    for r in r_values(run, split):
        c, m = cost(bench, run, r), metrics(run, r, split)
        if key in c and m:
            xs.append(c[key])
            ys.append(100 * (m["mean_macro_f1"] if y == "mean" else m[y]["macro_f1"]))
            rs.append(r)
    return np.array(xs), np.array(ys), rs


PROBE_MARKERS = {"clip_b32": "P", "siglip2_b16": "X", "siglip2_so400m": "h"}


def fig_tradeoff(bench, key="gpu_img_per_s_bs64", xlabel="GPU throughput (img/s, batch 64, log scale)",
                 name="tradeoff_gpu", logx=True, budget=None):
    """Accuracy vs speed. Zero-shot VLMs (<= 54 mean F1) are left out so the trained models stay
    readable; they are compared in fig_vlm. Hollow marker = r = 0 of each M1 curve."""
    panels = ["mean"] + list(HEADS)
    fig, axes = plt.subplots(1, 4, figsize=(ps.PAGE_W, 2.15), sharex=True)
    seen = set()

    def once(lab):  # legend entry only the first time a role appears
        if lab in seen:
            return None
        seen.add(lab)
        return lab

    def score(m, y):
        return 100 * (m["mean_macro_f1"] if y == "mean" else m[y]["macro_f1"])

    for ax, y in zip(axes, panels):
        for bb, (col, mk) in BB_STYLE.items():
            x, v, rs = curve(bb, bench, key, y=y)
            if len(x):
                ax.plot(x, v, color=col, marker=mk, ms=3.5, lw=1.2, label=f"{BB_NAMES[bb]} + ToMe (M1)")
                ax.plot(x[:1], v[:1], color=col, marker=mk, ms=4.5, mfc="white", mew=1.0, ls="none")
        for run in ("deit_s_tome8", "deit_s_tome16", "vit_b_tome16", "vit_b_384_tome32"):
            r = int(run.split("tome")[1])
            c, m = cost(bench, run, r), metrics(run, r)
            if key in c and m:
                col = BB_STYLE[RUN_BACKBONE[run]][0]
                ax.plot([c[key]], [score(m, y)], marker="*", ms=8, color=col, mec="white", mew=0.6, ls="none",
                        label=once("ToMe-trained (M2), at its training r"))
        c, m = cost(bench, "resnet50", 0), metrics("resnet50", 0)
        if key in c and m:
            ax.plot([c[key]], [score(m, y)], marker="D", ms=4, color=ps.INK2, ls="none", label=once("ResNet-50 (B0)"))
        for vlm, mk in PROBE_MARKERS.items():
            c, m = cost(bench, f"{vlm}_probe", 0), metrics(f"{vlm}_probe", 0)
            if key in c and m:
                ax.plot([c[key]], [score(m, y)], marker=mk, ms=4.5, color=ps.MUTED, ls="none",
                        label=once(f"{VLM_NAMES[vlm]} linear probe (Z)"))
        if budget:
            for b in budget[0]:
                ax.axvline(b, color=ps.MUTED, lw=0.8, ls=(0, (3, 2)), zorder=0,
                           label=once(budget[1]))
        if logx:
            ax.set_xscale("log")
        ax.set_title("Mean of 3 heads" if y == "mean" else HEAD_TITLES[y])
        ax.set_xlabel(xlabel if ax is axes[0] else "")
    axes[0].set_ylabel("Test macro-F1 (%)")
    h, l = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout(w_pad=0.6)
    ps.save(fig, FIG / name)


def fig_speedup(bench):
    """How the FLOP reduction of ToMe turns into wall-clock speed-up on each device."""
    series = [("gflops", "FLOPs (theoretical)", True), ("gpu_img_per_s_bs64", "GPU throughput, batch 64", False),
              (CPU_KEY, "CPU latency, batch 1", True), ("gpu_ms_bs1_graph", "GPU latency, batch 1, CUDA graph", True),
              ("gpu_ms_bs1", "GPU latency, batch 1, eager", True)]
    bbs = [bb for bb in BB_STYLE if (bb, 0) in bench]
    fig, axes = plt.subplots(1, len(bbs), figsize=(ps.PAGE_W, 2.0), squeeze=False)
    for ax, bb in zip(axes[0], bbs):
        rs = sorted(r for (m, r) in bench if m == bb)
        base = bench[(bb, 0)]
        for k, (key, lab, lower_better) in enumerate(series):
            if base.get(key) is None:
                continue
            v = [base[key] / bench[(bb, r)][key] if lower_better else bench[(bb, r)][key] / base[key] for r in rs]
            ax.plot(rs, v, color=ps.SERIES[k], marker=ps.MARKERS[k], ms=3.2, label=lab)
        ax.axhline(1, color=ps.AXIS, lw=0.8, zorder=0)
        ax.set_title(BB_NAMES[bb])
        ax.set_xlabel("merge rate r")
    axes[0, 0].set_ylabel(r"speed-up vs $r=0$ ($\times$)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(w_pad=0.8)
    ps.save(fig, FIG / "speedup")


def fig_m2_recovery(bench):
    groups = [("deit_s", ["deit_s_tome8", "deit_s_tome16"]), ("vit_b", ["vit_b_tome16"]),
              ("vit_b_384", ["vit_b_384_tome32"])]
    fig, axes = plt.subplots(1, 3, figsize=(ps.PAGE_W, 2.2))
    for ax, (bb, m2s) in zip(axes, groups):
        series = [(bb, "off-the-shelf B1 + ToMe (M1)")] + [(m, f"trained with r={m.split('tome')[1]} (M2)")
                                                           for m in m2s]
        vals = []
        for k, (run, lab) in enumerate(series):
            rs = r_values(run)
            if not rs:
                continue
            v = [100 * metrics(run, r)["mean_macro_f1"] for r in rs]
            vals += v
            ax.plot(rs, v, color=ps.SERIES[k], marker=ps.MARKERS[k], ms=3.5, label=lab)
            if k:
                tr = int(run.split("tome")[1])
                if tr in rs:
                    ax.plot([tr], [v[rs.index(tr)]], marker="*", ms=8, color=ps.SERIES[k], mec="white", mew=0.6)
        if vals:  # a common 5 pp span, so that no panel blows sub-point noise up to full height
            mid = (max(vals) + min(vals)) / 2
            half = max(2.5, (max(vals) - min(vals)) / 2 + 0.3)
            ax.set_ylim(mid - half, mid + half)
        ax.set_title(BB_NAMES[bb])
        ax.set_xlabel("merge rate r at inference")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.4), fontsize=5.5)
    axes[0].set_ylabel("Test mean macro-F1 (%)")
    fig.tight_layout(w_pad=0.8)
    ps.save(fig, FIG / "m2_recovery")


def fig_class_degradation(runs=("deit_s", "vit_b", "vit_b_384"), min_n=100):
    """Per-class F1 change as r grows. Classes with fewer than ``min_n`` test frames are left out:
    with 7-49 frames one frame moves their F1 by several points, which hides the trend."""
    runs = [r for r in runs if len(r_values(r)) > 1]
    if not runs:
        return
    fig, axes = plt.subplots(len(runs), 3, figsize=(ps.PAGE_W, 1.45 * len(runs) + 0.55), squeeze=False,
                             sharey=True)
    for i, run in enumerate(runs):
        rs = r_values(run)
        base = metrics(run, 0)
        for j, h in enumerate(HEADS):
            ax = axes[i, j]
            for k, c in enumerate(CLASSES[h]):
                n = base[h]["per_class"][c]["support"]
                if n < min_n:
                    continue
                d = [100 * (metrics(run, r)[h]["per_class"][c]["f1"] - base[h]["per_class"][c]["f1"]) for r in rs]
                ax.plot(rs, d, color=ps.SERIES[k], marker=ps.MARKERS[k], ms=3, lw=1.1, label=f"{c} (n={n})")
            ax.axhline(0, color=ps.AXIS, lw=0.8, zorder=0)
            ax.set_title(f"{BB_NAMES[run]} - {HEAD_TITLES[h]}")
            if j == 0:
                ax.set_ylabel(r"$\Delta$F1 vs r=0 (pp)")
            if i == len(runs) - 1:
                ax.set_xlabel("merge rate r (off-the-shelf)")
                ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.42), fontsize=5.5, ncol=2,
                          handlelength=1.5)
    fig.tight_layout(w_pad=0.6, h_pad=0.5)
    ps.save(fig, FIG / "class_degradation")


def norm_conf(cm):
    cm = np.asarray(cm, dtype=float)
    return cm / cm.sum(1, keepdims=True).clip(min=1)


def fig_confusions(run, r=0, name="confusion", delta_from=None):
    m = metrics(run, r)
    if not m:
        return
    base = metrics(run, delta_from) if delta_from is not None else None
    lim = 0.05  # one colour scale for all panels, because they share one colour bar
    if base is not None:
        for h in HEADS:
            d = norm_conf(m[h]["confusion"]) - norm_conf(base[h]["confusion"])
            d = d[np.asarray(m[h]["confusion"]).sum(1) >= 30]
            lim = max(lim, np.abs(d).max())
    fig, axes = plt.subplots(1, 3, figsize=(ps.PAGE_W, 2.5),
                             gridspec_kw={"width_ratios": [6, 6, 3.6], "wspace": 0.55})
    for ax, h in zip(axes, HEADS):
        cm = norm_conf(m[h]["confusion"])
        support = np.asarray(m[h]["confusion"]).sum(1)
        if base is not None:
            cm = cm - norm_conf(base[h]["confusion"])
            cm[support < 30] = np.nan  # a handful of frames: changes there are noise
            cmap = ps.DIVERGING.copy()
            cmap.set_bad(ps.AXIS)
            im = ax.imshow(100 * cm, cmap=cmap, vmin=-100 * lim, vmax=100 * lim)
            for a in np.flatnonzero(support < 30):
                ax.text((len(cm) - 1) / 2, a, "too few frames", ha="center", va="center", fontsize=5.5,
                        color=ps.INK2)
        else:
            im = ax.imshow(100 * cm, cmap=ps.BLUES, vmin=0, vmax=100)
        n = len(CLASSES[h])
        for a in range(n):
            for b in range(n):
                v = 100 * cm[a, b]
                if np.isnan(v):
                    continue
                if base is None and v < 0.5:
                    continue
                if base is not None and abs(v) < 0.5:
                    continue
                dark = (base is None and v > 55) or (base is not None and abs(v) > 0.6 * 100 * lim)
                ax.text(b, a, f"{v:+.0f}" if base is not None else f"{v:.0f}", ha="center", va="center",
                        fontsize=5.5, color="white" if dark else ps.INK)
        short = [c.replace("partly cloudy", "p. cloudy").replace("gas stations", "gas st.")
                 .replace("city street", "city").replace("residential", "resid.").replace("parking lot", "parking")
                 for c in CLASSES[h]]
        ax.set_xticks(range(n), short, rotation=45, ha="right")
        ax.set_yticks(range(n), [f"{s} ({k})" if k < 100 else s for s, k in zip(short, support)])
        ax.grid(False)
        ax.set_title(HEAD_TITLES[h])
        ax.set_xlabel("predicted")
        if h == HEADS[0]:
            ax.set_ylabel("true")
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("row-normalised change (pp)" if base is not None else "row-normalised (%)", fontsize=6)
    cb.outline.set_visible(False)
    ps.save(fig, FIG / name)


def pair_blur_table(run, r_hi, md):
    """Confusion between the fine-grained pairs the proposal predicted would blur first."""
    pairs = [("weather", "overcast", "partly cloudy"), ("weather", "partly cloudy", "clear"),
             ("weather", "overcast", "clear"), ("weather", "rainy", "overcast"),
             ("timeofday", "dawn/dusk", "night"), ("timeofday", "dawn/dusk", "daytime"),
             ("scene", "residential", "city street"), ("scene", "highway", "city street")]
    m0, m1 = metrics(run, 0), metrics(run, r_hi)
    if not (m0 and m1):
        return
    md.append(f"\n### Confusion between similar classes, {BB_NAMES[run]} r=0 -> r={r_hi} (off-the-shelf)\n\n"
              f"| Head | true -> predicted | r=0 (%) | r={r_hi} (%) | change (pp) |\n|---|---|---|---|---|")
    lines = [r"\begin{table}[t]", r"\centering",
             rf"\caption{{Share of test frames of the true class predicted as the other class, {BB_NAMES[run]} "
             rf"off-the-shelf at $r=0$ and $r={r_hi}$ (row-normalised confusion, \%).}}",
             r"\label{tab:pairs}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{llrrr}", r"\toprule",
             rf"Head & true $\rightarrow$ predicted & $r=0$ & $r={r_hi}$ & $\Delta$ \\", r"\midrule"]
    for h, a, b in pairs:
        ia, ib = CLASSES[h].index(a), CLASSES[h].index(b)
        v0 = 100 * norm_conf(m0[h]["confusion"])[ia, ib]
        v1 = 100 * norm_conf(m1[h]["confusion"])[ia, ib]
        lines.append(f"{HEAD_TITLES[h]} & {a} $\\rightarrow$ {b} & {v0:.1f} & {v1:.1f} & {v1 - v0:+.1f} \\\\")
        md.append(f"| {HEAD_TITLES[h]} | {a} -> {b} | {v0:.1f} | {v1:.1f} | {v1 - v0:+.1f} |")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / "pairs.tex").write_text("\n".join(lines))


def subset_scores(run, r, mask_fn):
    """Accuracy and macro-F1 (%) per head on the frames selected by ``mask_fn(targets)``."""
    p = preds(run, r)
    if p is None:
        return None
    y = p["targets"]
    keep = mask_fn(y)
    out = {}
    for j, h in enumerate(HEADS):
        m = head_metrics(y[keep, j], p[f"prob_{h}"][keep], h)
        out[h] = {"acc": 100 * m["acc"], "macro_f1": 100 * m["macro_f1"]}
    return out


def fig_daynight(models, md):
    tod = CLASSES["timeofday"]
    models = [m for k, m in enumerate(models) if preds(*m) is not None and m not in models[:k]]
    if not models:
        return
    # dot plot (no zero baseline needed, so differences of a few points stay visible);
    # accuracy next to macro-F1, because macro-F1 of a time-of-day subset hinges on a few rare frames
    panels = [(h, k) for h in ("weather", "scene") for k in ("acc", "macro_f1")]
    fig, axes = plt.subplots(1, 4, figsize=(ps.PAGE_W, 2.0))
    md.append("\n### Weather / scene by time of day (test): accuracy / macro-F1\n\n| Model | Head | "
              + " | ".join(tod) + " |\n|---|---|" + "---|" * len(tod))
    counts = [int((preds(*models[0])["targets"][:, 2] == i).sum()) for i in range(len(tod))]
    res = {(run, r, t): subset_scores(run, r, lambda y, t=t: y[:, 2] == tod.index(t))
           for run, r in models for t in tod}
    for run, r in models:
        for h in ("weather", "scene"):
            md.append(f"| {label(run, r)} | {HEAD_TITLES[h]} | " + " | ".join(
                f"{res[(run, r, t)][h]['acc']:.1f} / {res[(run, r, t)][h]['macro_f1']:.1f}" for t in tod) + " |")
    width = 0.6 / len(models)
    for ax, (h, key) in zip(axes, panels):
        for k, (run, r) in enumerate(models):
            vals = [res[(run, r, t)][h][key] for t in tod]
            x = np.arange(len(tod)) + (k - (len(models) - 1) / 2) * width
            ax.plot(x, vals, color=ps.SERIES[k], marker=ps.MARKERS[k], ms=4.5, ls="none", label=label(run, r))
        ax.set_xticks(range(len(tod)), [f"{t}\n(n={c})" for t, c in zip(tod, counts)], fontsize=5.5)
        ax.set_xlim(-0.6, len(tod) - 0.4)
        ax.set_title(f"{HEAD_TITLES[h]} - {'accuracy' if key == 'acc' else 'macro-F1'}")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Test score (%)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=len(models), bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(w_pad=0.6)
    ps.save(fig, FIG / "daynight")


def fig_vlm(trained_ref, md):
    kinds = [("zs1", "zero-shot, 1 prompt"), ("zs", "zero-shot, prompt ensemble"), ("probe", "linear probe")]
    vlms = [v for v in VLM_NAMES if metrics(f"{v}_zs", 0)]
    if not vlms:
        return
    ticks = {"clip_b32": "CLIP\nViT-B/32", "siglip2_b16": "SigLIP2\nB/16", "siglip2_so400m": "SigLIP2\nSo400m@384"}
    fig, axes = plt.subplots(1, 3, figsize=(ps.PAGE_W, 2.0), sharey=True)
    width = 0.8 / len(kinds)
    for ax, h in zip(axes, HEADS):
        for k, (kind, lab) in enumerate(kinds):
            vals = [100 * metrics(f"{v}_{kind}", 0)[h]["macro_f1"] if metrics(f"{v}_{kind}", 0) else 0 for v in vlms]
            x = np.arange(len(vlms)) + (k - 1) * width
            ax.bar(x, vals, width=width * 0.9, color=ps.SERIES[k], label=lab, edgecolor="white", linewidth=0.8)
        ref = metrics(*trained_ref)
        if ref:
            ax.axhline(100 * ref[h]["macro_f1"], color=ps.INK2, lw=1.0, ls="--",
                       label=f"trained {label(*trained_ref)} (B1)")
        ax.set_xticks(range(len(vlms)), [ticks[v] for v in vlms])
        ax.set_title(HEAD_TITLES[h])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Test macro-F1 (%)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(w_pad=0.6)
    ps.save(fig, FIG / "vlm")


def fig_training_curves():
    groups = [("Baselines (B0, B1)", ["resnet50", "deit_s", "vit_b", "vit_b_384"]),
              ("Trained with ToMe (M2)", ["deit_s_tome8", "deit_s_tome16", "vit_b_tome16", "vit_b_384_tome32"])]
    fig, axes = plt.subplots(1, 2, figsize=(ps.PAGE_W, 1.85), sharey=True)
    for ax, (title, runs) in zip(axes, groups):
        for k, run in enumerate(runs):
            p = Path("outputs/runs") / run / "history.json"
            if not p.exists():
                continue
            hist = json.loads(p.read_text())
            ax.plot([h["epoch"] for h in hist], [100 * h["val_mean_macro_f1"] for h in hist],
                    color=ps.SERIES[k], marker=ps.MARKERS[k], ms=3, label=label(run, 0).split(" @")[0])
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.legend(loc="lower right", fontsize=5.5)
    axes[0].set_ylabel("Val mean macro-F1 (%)")
    fig.tight_layout(w_pad=0.6)
    ps.save(fig, FIG / "training_curves")


# ----------------------------------------------------------------------------- main
def main():
    ps.setup()
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    bench = load_bench()
    md = ["# Results (auto-generated by scripts/analyze.py)\n"]

    split_table(md)
    df = results_frame(bench)
    if not df.empty:
        write_main_table(df)
        cols = ["id", "model", "weather_acc", "weather_f1", "scene_acc", "scene_f1", "timeofday_acc",
                "timeofday_f1", "mean_f1", "gflops", "img_s", "gpu_ms", "graph_ms", "cpu_ms"]
        md.append("## Main results (test = official val)\n")
        md.append(md_table(df, cols, ["ID", "Model", "Wea acc", "Wea F1", "Scene acc", "Scene F1", "Time acc",
                                      "Time F1", "Mean F1", "GFLOPs", "img/s bs64", "GPU ms bs1",
                                      "GPU ms bs1 (CUDA graph)", "CPU ms bs1"],
                           {"gflops": 2, "img_s": 0, "gpu_ms": 2, "graph_ms": 2}))
        df.to_csv(RESULTS_MD.with_suffix(".csv"), index=False)

    # best trained model at r=0, chosen on validation
    trained = [(run, 0) for run in ("resnet50", "deit_s", "vit_b", "vit_b_384") if metrics(run, 0, "val")]
    if trained:
        best = max(trained, key=lambda t: metrics(*t, "val")["mean_macro_f1"])
        per_class_table(*best, md)
        paper_table([("resnet50", 0), best] if best[0] != "resnet50" else [best], md)
        fig_confusions(*best, name="confusion")
        md.append(f"\nBest B0/B1 model on val: {label(*best)}")
        dn = [("resnet50", 0), best]
        m2 = {"deit_s": "deit_s_tome16", "vit_b": "vit_b_tome16", "vit_b_384": "vit_b_384_tome32"}.get(best[0])
        if m2:
            dn.append((m2, int(m2.split("tome")[1])))
        dn.append(("siglip2_so400m_probe", 0))
        fig_daynight(dn, md)
        fig_vlm(best, md)
    hi = {"deit_s": 16, "vit_b": 16}
    for run in ("deit_s", "vit_b"):
        if metrics(run, hi[run]):
            fig_confusions(run, hi[run], name=f"confusion_delta_{run}", delta_from=0)
    pair_blur_table("deit_s", 16, md)
    operating_points(bench, md)
    bootstrap_table(md)
    flip_table(md)
    if bench:
        fig_tradeoff(bench)
        fig_tradeoff(bench, key=CPU_KEY, xlabel="CPU latency (ms, batch 1, 4 threads, log scale)",
                     name="tradeoff_cpu", budget=((33, 100), "budget: 33 ms (30 FPS), 100 ms (10 FPS)"))
        fig_speedup(bench)
    fig_m2_recovery(bench)
    fig_class_degradation()
    fig_training_curves()
    RESULTS_MD.write_text("\n".join(md) + "\n")
    print(f"[analyze] wrote {RESULTS_MD}, {TAB}/*.tex, {FIG}/*.pdf")


if __name__ == "__main__":
    main()
