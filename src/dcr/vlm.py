"""Zero-shot vision-language baselines (Z1: CLIP ViT-B/32, Z2: SigLIP 2)."""
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from .labels import CLASSES, HEADS
from .prompts import PROMPTS

VLMS = {
    "clip_b32": dict(kind="open_clip", arch="ViT-B-32", tag="openai", img_size=224,
                     mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),
    "siglip2_b16": dict(kind="hf", hub="google/siglip2-base-patch16-224", img_size=224,
                        mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    "siglip2_so400m": dict(kind="hf", hub="google/siglip2-so400m-patch14-384", img_size=384,
                           mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
}


class VLM(torch.nn.Module):
    """Uniform wrapper: ``encode_image(pixels)`` and ``encode_text(list[str])``, L2-normalised."""

    def __init__(self, name: str):
        super().__init__()
        cfg = VLMS[name]
        self.name, self.cfg = name, cfg
        self.img_size, self.mean, self.std = cfg["img_size"], cfg["mean"], cfg["std"]
        if cfg["kind"] == "open_clip":
            import open_clip
            self.model, _, _ = open_clip.create_model_and_transforms(cfg["arch"], pretrained=cfg["tag"])
            self.tokenizer = open_clip.get_tokenizer(cfg["arch"])
            self.logit_scale = self.model.logit_scale.exp().item()
            self.logit_bias = 0.0
        else:
            from transformers import AutoModel, AutoTokenizer
            self.model = AutoModel.from_pretrained(cfg["hub"], torch_dtype=torch.float32)
            self.tokenizer = AutoTokenizer.from_pretrained(cfg["hub"])
            self.logit_scale = self.model.logit_scale.exp().item()
            self.logit_bias = self.model.logit_bias.item()
        self.model.eval()

    @property
    def device(self):
        return next(self.model.parameters()).device

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        if self.cfg["kind"] == "open_clip":
            f = self.model.encode_image(x)
        else:
            f = self.model.get_image_features(pixel_values=x)
            f = f.pooler_output if hasattr(f, "pooler_output") else f
        return F.normalize(f.float(), dim=-1)

    @torch.no_grad()
    def encode_text(self, texts: List[str]) -> torch.Tensor:
        if self.cfg["kind"] == "open_clip":
            f = self.model.encode_text(self.tokenizer(texts).to(self.device))
        else:  # SigLIP is trained with text padded to 64 tokens; padding matters
            tok = self.tokenizer(texts, padding="max_length", max_length=64, truncation=True,
                                 return_tensors="pt").to(self.device)
            f = self.model.get_text_features(**tok)
            f = f.pooler_output if hasattr(f, "pooler_output") else f
        return F.normalize(f.float(), dim=-1)

    def forward(self, x):  # image path only, used for speed benchmarks
        return self.encode_image(x)

    @torch.no_grad()
    def text_classifiers(self, ensemble: bool = True) -> Dict[str, torch.Tensor]:
        """Per head: [C, D] class embeddings (mean of normalised prompt embeddings)."""
        out = {}
        for h in HEADS:
            rows = []
            for c in CLASSES[h]:
                prompts = PROMPTS[h][c] if ensemble else PROMPTS[h][c][:1]
                rows.append(F.normalize(self.encode_text(prompts).mean(0), dim=-1))
            out[h] = torch.stack(rows)
        return out


@torch.no_grad()
def extract_features(vlm: VLM, loader, device) -> (np.ndarray, np.ndarray):
    feats, ys = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = vlm.encode_image(x.to(device, non_blocking=True))
        feats.append(f.float().cpu())
        ys.append(y)
    return torch.cat(feats).numpy(), torch.cat(ys).numpy()


def zero_shot_probs(feats: np.ndarray, classifiers: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
    f = torch.from_numpy(feats)
    return {h: (100.0 * f @ w.cpu().T).softmax(-1).numpy() for h, w in classifiers.items()}
