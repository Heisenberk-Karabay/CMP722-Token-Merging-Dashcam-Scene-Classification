"""Gradio demo: driving-condition recognition with a token-merged ViT.

* image or video clip in; weather / scene / time of day with confidences out;
* merge-rate slider r and live frames-per-second;
* the token-merge map overlaid on the frame;
* a zero-shot VLM's answer side by side.

Usage:
    python app/demo.py                       # all trained runs found in outputs/runs
    python app/demo.py --vlm siglip2_b16 --share
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dcr.data import build_transform  # noqa: E402
from dcr.labels import CLASSES, HEAD_TITLES, HEADS  # noqa: E402
from dcr.models import load_checkpoint  # noqa: E402
from dcr.tome import max_r  # noqa: E402
from dcr.vis import denormalize, merge_map, patch_groups  # noqa: E402
from dcr.vlm import VLM, VLMS, zero_shot_probs  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RUN_TITLES = {"deit_s": "DeiT-S/16 (B1)", "vit_b": "ViT-B/16 (B1)", "vit_b_384": "ViT-B/16 @384 (B1)",
              "deit_s_tome8": "DeiT-S, trained with ToMe r=8 (M2)",
              "deit_s_tome16": "DeiT-S, trained with ToMe r=16 (M2)",
              "vit_b_tome16": "ViT-B, trained with ToMe r=16 (M2)",
              "vit_b_384_tome32": "ViT-B @384, trained with ToMe r=32 (M2)"}


class Engine:
    def __init__(self, vlm_name=None):
        self.models, self.vlm, self.vlm_name = {}, None, vlm_name
        self.graphs = {}  # (run, r) -> (CUDA graph, static input, static output)

    def model(self, run):
        if run not in self.models:
            m = load_checkpoint(ROOT / "outputs" / "runs" / run / "best.pt", DEVICE)
            if m.tome_info is None:
                m.enable_tome(0)
            tf = build_transform(m.img_size, m.mean, m.std, False)
            n_tok = (m.img_size // 16) ** 2 + 1
            self.models[run] = (m, tf, max_r(n_tok, len(m.backbone.blocks)))
            x = torch.randn(1, 3, m.img_size, m.img_size, device=DEVICE)
            with torch.no_grad(), torch.autocast(DEVICE.type, dtype=torch.bfloat16):
                for _ in range(5):
                    m(x)  # warm-up so the first timing is representative
        return self.models[run]

    def vlm_model(self):
        if self.vlm is None and self.vlm_name:
            v = VLM(self.vlm_name).to(DEVICE)
            self.vlm = (v, build_transform(v.img_size, v.mean, v.std, False), v.text_classifiers(True))
        return self.vlm

    def graph(self, run, r):
        """The batch-1 forward at merge rate r captured as a CUDA graph. At batch 1 the eager
        forward is bound by kernel-launch overhead, which ToMe raises; a fixed r keeps all shapes
        static, so the graph is captured once and replayed without that overhead."""
        if (run, r) not in self.graphs:
            m, _, _ = self.model(run)
            m.set_r(r)
            x = torch.zeros(1, 3, m.img_size, m.img_size, device=DEVICE)
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        m(x)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out = m(x)
            self.graphs[(run, r)] = (g, x, out)
        return self.graphs[(run, r)]

    @staticmethod
    def timed(fn, n=3):
        """Median wall time (ms) of n calls of fn; returns (ms, last result)."""
        ts = []
        for _ in range(n):
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            out = fn()
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        return 1e3 * statistics.median(ts), out

    @torch.no_grad()
    def run(self, run, pil, r, want_map=True, want_vlm=False):
        m, tf, rmax = self.model(run)
        r = int(min(r, rmax))
        x = tf(pil.convert("RGB"))[None].to(DEVICE)
        m.set_r(r)
        info = m.tome_info
        info["trace_source"] = False

        def eager():
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
                return m(x)

        ms_eager, out = self.timed(eager)
        res = {"ms_eager": ms_eager, "ms": ms_eager, "tokens": info["tokens"][-1], "r": r}
        if DEVICE.type == "cuda":
            g, xs, out_s = self.graph(run, r)
            xs.copy_(x)
            res["ms"], _ = self.timed(g.replay)
            out = out_s
        res["probs"] = {h: o.float().softmax(-1)[0].cpu().numpy() for h, o in out.items()}
        if want_map:
            info["trace_source"] = True
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
                m(x)
            info["trace_source"] = False
            img = denormalize(x[0], m.mean, m.std)
            res["map"] = merge_map(img, patch_groups(info["source"])) if r > 0 else img
        if want_vlm and self.vlm_model():
            v, vtf, cls = self.vlm_model()
            t = time.perf_counter()
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
                f = v.encode_image(vtf(pil.convert("RGB"))[None].to(DEVICE))
            res["vlm"] = {h: p[0] for h, p in zero_shot_probs(f.float().cpu().numpy(), cls).items()}
            res["vlm_ms"] = 1e3 * (time.perf_counter() - t)
        return res


def as_labels(probs):
    return [{c: float(p[i]) for i, c in enumerate(CLASSES[h])} for h, p in zip(HEADS, [probs[h] for h in HEADS])]


def annotate(frame_rgb, res, fps):
    """Draw predictions + FPS onto a frame (cv2, in place on a copy)."""
    out = frame_rgb.copy()
    lines = [f"{HEAD_TITLES[h]}: {CLASSES[h][int(res['probs'][h].argmax())]} "
             f"({100 * res['probs'][h].max():.0f}%)" for h in HEADS]
    lines.append(f"r={res['r']}  tokens={res['tokens']}  model {res['ms']:.1f} ms  ({fps:.0f} FPS end-to-end)")
    if "vlm" in res:
        lines.append("VLM zero-shot: " + ", ".join(CLASSES[h][int(res["vlm"][h].argmax())] for h in HEADS))
    w = max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] for s in lines)
    box = out[4:12 + 20 * len(lines), 4:20 + w]
    box[:] = (0.35 * box).astype(out.dtype)  # translucent dark panel behind the text
    y = 22
    for s in lines:
        cv2.putText(out, s, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        y += 20
    return out


def build_ui(engine, runs, examples_dir):
    images = sorted(str(p) for p in (examples_dir / "images").glob("*.jpg"))
    clips = sorted(str(p) for p in examples_dir.glob("*.mp4"))
    choices = [(RUN_TITLES.get(r, r), r) for r in runs]

    def on_image(run, img, r, use_vlm):
        if img is None:
            return [None] * 3 + [None, ""] + [None] * 3
        res = engine.run(run, img, r, want_map=True, want_vlm=use_vlm)
        _, _, rmax = engine.model(run)
        mode = "CUDA graph" if DEVICE.type == "cuda" else "eager"
        speed = (f"**{res['ms']:.2f} ms / frame** on {DEVICE.type.upper()} (batch 1, {mode}) - "
                 f"**{1e3 / res['ms']:.0f} FPS** model-only - r = {res['r']} (max {rmax}), "
                 f"{res['tokens']} tokens reach the last layer")
        if DEVICE.type == "cuda":
            speed += f"  \nSame model run eagerly (kernel-launch bound at batch 1): {res['ms_eager']:.1f} ms"
        if "vlm" in res:
            speed += f"  \nZero-shot VLM ({engine.vlm_name}): {res['vlm_ms']:.1f} ms"
        vl = as_labels(res["vlm"]) if "vlm" in res else [None] * 3
        return (*as_labels(res["probs"]), (res["map"] * 255).astype(np.uint8), speed, *vl)

    def on_video(run, path, r, stride, use_vlm):
        if not path:
            return
        cap = cv2.VideoCapture(path)
        k, fps_hist, t_last = 0, [], time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            k += 1
            if (k - 1) % int(stride):
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = engine.run(run, Image.fromarray(rgb), r, want_map=True, want_vlm=use_vlm)
            now = time.perf_counter()
            fps_hist.append(1.0 / max(1e-6, now - t_last))
            t_last = now
            fps = statistics.median(fps_hist[-15:])
            h, w = rgb.shape[:2]
            mp = cv2.resize((res["map"] * 255).astype(np.uint8), (h, h))
            yield (np.concatenate([annotate(rgb, res, fps), mp], 1),
                   f"frame {k} - model {res['ms']:.1f} ms ({1e3 / res['ms']:.0f} FPS model-only), "
                   f"{fps:.0f} FPS end-to-end incl. decode, merge map and UI")
        cap.release()

    with gr.Blocks(title="Driving conditions - ToMe ViT") as demo:
        gr.Markdown("# Fast driving-condition recognition with token-merged ViTs\n"
                    "Weather, scene and time of day from one dashcam frame (BDD100K-trained). "
                    "Move **r** to merge more tokens per layer: faster, eventually less accurate.")
        with gr.Row():
            run = gr.Dropdown(choices, value=runs[0], label="Model")
            r = gr.Slider(0, 47, value=8, step=1, label="Merge rate r (tokens merged per layer; clipped to the model's max)")
            use_vlm = gr.Checkbox(value=bool(engine.vlm_name), label=f"Compare with zero-shot VLM ({engine.vlm_name})",
                                  interactive=bool(engine.vlm_name))
        with gr.Tab("Image"):
            with gr.Row():
                with gr.Column():
                    img = gr.Image(type="pil", label="Dashcam frame")
                    if images:
                        gr.Examples(images, inputs=img)
                with gr.Column():
                    mp = gr.Image(label="Token-merge map (patches merged into one token share a colour)")
                    speed = gr.Markdown()
            with gr.Row():
                outs = [gr.Label(num_top_classes=3, label=f"{HEAD_TITLES[h]} - ViT") for h in HEADS]
            with gr.Row():
                vouts = [gr.Label(num_top_classes=3, label=f"{HEAD_TITLES[h]} - zero-shot VLM") for h in HEADS]
            ins = [run, img, r, use_vlm]
            for comp in (img, r, run, use_vlm):
                comp.change(on_image, ins, [*outs, mp, speed, *vouts])
        with gr.Tab("Video"):
            with gr.Row():
                vid = gr.Video(label="Dashcam clip")
                stride = gr.Slider(1, 10, value=2, step=1, label="Process every n-th frame")
            if clips:
                gr.Examples(clips, inputs=vid)
            go = gr.Button("Run on clip", variant="primary")
            live = gr.Image(label="Live predictions | merge map")
            stats = gr.Markdown()
            go.click(on_video, [run, vid, r, stride, use_vlm], [live, stats])
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", default="siglip2_b16", choices=[*VLMS, "none"])
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    runs = [r for r in RUN_TITLES if (ROOT / "outputs" / "runs" / r / "best.pt").exists()]
    assert runs, "no trained ViT found in outputs/runs - run scripts/run_all.py first"
    engine = Engine(None if args.vlm == "none" else args.vlm)
    demo = build_ui(engine, runs, ROOT / "app" / "examples")
    demo.queue().launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
