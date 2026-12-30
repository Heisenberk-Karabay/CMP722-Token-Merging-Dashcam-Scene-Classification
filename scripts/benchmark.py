"""Efficiency metrics: GFLOPs, GPU throughput (batch 64), GPU latency (batch 1; eager and
replayed as a CUDA graph), CPU latency (batch 1, fp32, limited threads as an in-vehicle proxy).
Timings use warm-up runs and report the median over repeats. Weights do not affect speed, so
models are built without them.

At batch 1 the eager forward is bound by the CPU cost of launching kernels, and ToMe adds a
few dozen small kernels per block. A fixed r keeps every shape static, so the forward can be
captured once as a CUDA graph and replayed without that launch cost.

Usage:
    python scripts/benchmark.py --models resnet50 deit_s vit_b vit_b_384 clip_b32 siglip2_b16
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dcr.models import BACKBONES, build_model  # noqa: E402
from dcr.tome import max_r  # noqa: E402
from dcr.vlm import VLM, VLMS  # noqa: E402

R_GRID = {224: [0, 2, 4, 6, 8, 10, 12, 14, 16], 384: [0, 8, 16, 24, 32, 40, 47]}


def gflops(model, size, device):
    x = torch.randn(1, 3, size, size, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / 2 / 1e9  # MACs, the convention of fvcore / the ToMe paper


def gpu_throughput(model, size, bs=64, iters=30, repeats=5):
    x = torch.randn(bs, 3, size, size, device="cuda")
    res = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(10):
            model(x)
        for _ in range(repeats):
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(iters):
                model(x)
            torch.cuda.synchronize()
            res.append(bs * iters / (time.perf_counter() - t))
    return statistics.median(res)


def gpu_latency(model, size, iters=200):
    x = torch.randn(1, 3, size, size, device="cuda")
    ts = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(30):
            model(x)
        for _ in range(iters):
            torch.cuda.synchronize()
            t = time.perf_counter()
            model(x)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)


def gpu_latency_graph(model, size, iters=200):
    x = torch.randn(1, 3, size, size, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):  # warm-up on a side stream, as capture requires
            for _ in range(5):
                model(x)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            model(x)
    for _ in range(30):
        g.replay()
    ts = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t = time.perf_counter()
        g.replay()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    del g
    return statistics.median(ts)


def cpu_latency(model, size, threads, iters=30):
    torch.set_num_threads(threads)
    x = torch.randn(1, 3, size, size)
    ts = []
    with torch.no_grad():
        for _ in range(5):
            model(x)
        for _ in range(iters):
            t = time.perf_counter()
            model(x)
            ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)


def bench(name, model, size, r, args, rec=None):
    """Measure every metric missing from ``rec`` (a new record if None)."""
    rec = rec if rec is not None else {"model": name, "img_size": size, "r": r}
    model.eval().cuda()
    if "gflops" not in rec:
        rec["gflops"] = gflops(model, size, "cuda")
        rec["final_tokens"] = (model.tome_info["tokens"][-1]
                               if getattr(model, "tome_info", None) else None)
    if "gpu_img_per_s_bs64" not in rec:
        rec["gpu_img_per_s_bs64"] = gpu_throughput(model, size)
    if "gpu_ms_bs1" not in rec:
        rec["gpu_ms_bs1"] = gpu_latency(model, size)
    if "gpu_ms_bs1_graph" not in rec:
        try:
            rec["gpu_ms_bs1_graph"] = gpu_latency_graph(model, size)
        except RuntimeError as e:  # a model with a host sync cannot be captured
            print(f"[bench] {name}: no CUDA graph ({e})", flush=True)
            rec["gpu_ms_bs1_graph"] = None
    key = f"cpu_ms_bs1_{args.cpu_threads}t"
    if not args.no_cpu and key not in rec:
        model.cpu()
        rec[key] = cpu_latency(model, size, args.cpu_threads)
        model.cuda()
    print(json.dumps(rec), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(BACKBONES) + ["clip_b32", "siglip2_b16"])
    ap.add_argument("--out", default="outputs/bench/bench.json")
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--no-cpu", action="store_true")
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    recs = json.loads(out.read_text()) if out.exists() else []
    keys = ["gflops", "gpu_img_per_s_bs64", "gpu_ms_bs1", "gpu_ms_bs1_graph"]
    if not args.no_cpu:
        keys.append(f"cpu_ms_bs1_{args.cpu_threads}t")
    have = {(r["model"], r["r"]): r for r in recs}
    done = {k for k, r in have.items() if all(m in r for m in keys)}

    def run(name, model, size, r):
        if (name, r) in have:  # fill in metrics added since the record was written
            bench(name, model, size, r, args, have[(name, r)])
        else:
            recs.append(bench(name, model, size, r, args))
        out.write_text(json.dumps(recs, indent=2))

    for name in args.models:
        if name in VLMS:
            if (name, 0) not in done:
                v = VLM(name)
                run(name, v, v.img_size, 0)
                del v
        else:
            m = build_model(name, pretrained=False)
            size = m.img_size
            grid = R_GRID[size] if m.is_vit else [0]
            if m.is_vit:
                m.enable_tome(0)
                assert max(grid) <= max_r((size // 16) ** 2 + 1, len(m.backbone.blocks))
            else:
                m = m.to(memory_format=torch.channels_last)
            for r in grid:
                if (name, r) in done:
                    continue
                if m.is_vit:
                    m.set_r(r)
                run(name, m, size, r)
            del m
        out.write_text(json.dumps(recs, indent=2))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
