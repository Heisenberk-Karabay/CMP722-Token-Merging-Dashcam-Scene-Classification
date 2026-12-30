"""Multi-task classifier: one timm backbone, three linear heads (weather, scene, time of day)."""
from typing import Dict

import timm
import torch
import torch.nn as nn

from .labels import HEADS, num_classes
from .tome import apply_tome

# Short ids used in the proposal / report -> timm weights (ImageNet-pretrained).
BACKBONES = {
    "resnet50": dict(timm="resnet50.a1_in1k", img_size=224),
    "deit_s": dict(timm="deit_small_patch16_224.fb_in1k", img_size=224),
    "vit_b": dict(timm="vit_base_patch16_224.augreg2_in21k_ft_in1k", img_size=224),
    "vit_b_384": dict(timm="vit_base_patch16_384.augreg_in21k_ft_in1k", img_size=384),
}


class MultiTaskNet(nn.Module):
    def __init__(self, backbone: str, pretrained: bool = True, drop_path: float = 0.0,
                 head_dropout: float = 0.0):
        super().__init__()
        cfg = BACKBONES[backbone]
        self.backbone_id = backbone
        self.img_size = cfg["img_size"]
        self.backbone = timm.create_model(cfg["timm"], pretrained=pretrained, num_classes=0,
                                          drop_path_rate=drop_path)
        self.drop = nn.Dropout(head_dropout)
        d = self.backbone.num_features
        self.heads = nn.ModuleDict({h: nn.Linear(d, num_classes(h)) for h in HEADS})
        data_cfg = timm.data.resolve_data_config({}, model=self.backbone)
        self.mean, self.std = data_cfg["mean"], data_cfg["std"]

    @property
    def is_vit(self) -> bool:
        return isinstance(self.backbone, timm.models.vision_transformer.VisionTransformer)

    def enable_tome(self, r=0, trace_source: bool = False, prop_attn: bool = True):
        assert self.is_vit, "ToMe applies to ViT backbones only"
        apply_tome(self.backbone, r=r, trace_source=trace_source, prop_attn=prop_attn)
        return self

    def set_r(self, r):
        if r and not hasattr(self.backbone, "_tome_info"):
            self.enable_tome(r)
        elif hasattr(self.backbone, "_tome_info"):
            self.backbone.r = r

    @property
    def tome_info(self):
        return getattr(self.backbone, "_tome_info", None)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        f = self.drop(self.backbone(x))
        return {h: head(f) for h, head in self.heads.items()}


def build_model(backbone: str, **kw) -> MultiTaskNet:
    return MultiTaskNet(backbone, **kw)


def load_checkpoint(path, device="cpu") -> MultiTaskNet:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    model = MultiTaskNet(a["backbone"], pretrained=False)
    model.load_state_dict(ck["model"])
    if a.get("train_r", 0):
        model.enable_tome(r=0)  # merging rate is chosen at evaluation time
    return model.to(device).eval()
