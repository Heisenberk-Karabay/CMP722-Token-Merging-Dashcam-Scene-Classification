"""Token Merging (ToMe, Bolya et al., ICLR 2023) for current timm Vision Transformers.

The official implementation (github.com/facebookresearch/ToMe) patches timm 0.4.12 only.
This is a re-implementation of the same algorithm for timm >= 1.0:

* bipartite soft matching on the attention keys (mean over heads), r merges per block,
  the class token is never merged;
* merged tokens are size-weighted averages, and the token sizes are carried along;
* proportional attention: log(size) is added to the attention logits, via the fused
  ``scaled_dot_product_attention`` kernel so ToMe and the baseline use the same backend;
* optional source tracking, used to draw which image patches were merged together.

``tests/test_tome.py`` checks the matching against the official ``tome.merge`` code and
that r = 0 reproduces the unmodified model exactly.

Attribution: the matching and merging functions closely follow ``tome/merge.py`` and
``tome/utils.py`` of facebookresearch/ToMe, Copyright (c) Meta Platforms, Inc. and affiliates,
licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/). Changed here:
ported to timm >= 1.0, fused attention kernel, refactored. This file is therefore for
non-commercial use and is not covered by the MIT license. See THIRD_PARTY_NOTICES.md.
"""
import math
from typing import Callable, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from timm.models.vision_transformer import Attention, Block, VisionTransformer


def _identity(x, mode=None):
    return x


def bipartite_soft_matching(metric: torch.Tensor, r: int, class_token: bool = False,
                            distill_token: bool = False) -> Tuple[Callable, Callable]:
    """Split tokens into alternating sets A/B, merge the r most similar A tokens into B.

    metric: [B, N, C] similarity features (here: attention keys averaged over heads).
    Returns ``merge(x, mode)`` and ``unmerge(x)`` closures that apply the same assignment.
    """
    protected = int(class_token) + int(distill_token)
    t = metric.shape[1]
    r = min(r, (t - protected) // 2)
    if r <= 0:
        return _identity, _identity

    with torch.no_grad():
        metric = metric / metric.norm(dim=-1, keepdim=True)
        a, b = metric[..., ::2, :], metric[..., 1::2, :]
        scores = a @ b.transpose(-1, -2)
        if class_token:
            scores[..., 0, :] = -math.inf
        if distill_token:
            scores[..., :, 0] = -math.inf

        node_max, node_idx = scores.max(dim=-1)
        edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]
        unm_idx = edge_idx[..., r:, :]   # A tokens that stay
        src_idx = edge_idx[..., :r, :]   # A tokens merged into B
        dst_idx = node_idx[..., None].gather(dim=-2, index=src_idx)
        if class_token:
            unm_idx = unm_idx.sort(dim=1)[0]  # keep the class token at position 0

    def merge(x: torch.Tensor, mode: str = "mean") -> torch.Tensor:
        src, dst = x[..., ::2, :], x[..., 1::2, :]
        n, t1, c = src.shape
        unm = src.gather(dim=-2, index=unm_idx.expand(n, t1 - r, c))
        src = src.gather(dim=-2, index=src_idx.expand(n, r, c))
        dst = dst.scatter_reduce(-2, dst_idx.expand(n, r, c), src, reduce=mode)
        if distill_token:
            return torch.cat([unm[:, :1], dst[:, :1], unm[:, 1:], dst[:, 1:]], dim=1)
        return torch.cat([unm, dst], dim=1)

    def unmerge(x: torch.Tensor) -> torch.Tensor:
        unm_len = unm_idx.shape[1]
        unm, dst = x[..., :unm_len, :], x[..., unm_len:, :]
        n, _, c = unm.shape
        src = dst.gather(dim=-2, index=dst_idx.expand(n, r, c))
        out = torch.zeros(n, metric.shape[1], c, device=x.device, dtype=x.dtype)
        out[..., 1::2, :] = dst
        out.scatter_(dim=-2, index=(2 * unm_idx).expand(n, unm_len, c), src=unm)
        out.scatter_(dim=-2, index=(2 * src_idx).expand(n, r, c), src=src)
        return out

    return merge, unmerge


def merge_wavg(merge: Callable, x: torch.Tensor, size: Optional[torch.Tensor] = None):
    """Size-weighted average merge; returns the merged tokens and their new sizes."""
    if size is None:
        size = torch.ones_like(x[..., 0, None])
    x = merge(x * size, mode="sum")
    size = merge(size, mode="sum")
    return x / size, size


def merge_source(merge: Callable, x: torch.Tensor, source: Optional[torch.Tensor] = None):
    """Track which input tokens each current token is made of (``[B, N_cur, N_in]``)."""
    if source is None:
        n, t, _ = x.shape
        source = torch.eye(t, device=x.device)[None, ...].expand(n, t, t)
    return merge(source, mode="amax")


def parse_r(num_layers: int, r: Union[int, float, List[int], Tuple[int, float]]) -> List[int]:
    """Per-layer merge counts. An int is constant; ``(r, inflect)`` is the ToMe schedule
    (inflect < 0 merges more early, > 0 more late); a list is taken as is."""
    if isinstance(r, list):
        assert len(r) == num_layers
        return list(r)
    inflect = 0
    if isinstance(r, tuple):
        r, inflect = r
    min_val, max_val = int(r * (1.0 - inflect)), int(r * (1.0 + inflect))
    step = (max_val - min_val) / (num_layers - 1)
    return [int(min_val + step * i) for i in range(num_layers)]


class ToMeAttention(Attention):
    def forward(self, x: torch.Tensor, size: Optional[torch.Tensor] = None):
        B, N, _ = x.shape
        gate = self.gate(x).sigmoid() if getattr(self, "gate", None) is not None else None
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        bias = None
        if size is not None:  # proportional attention: a token of size s counts s times
            bias = size.log()[:, None, None, :, 0].to(q.dtype).expand(B, 1, N, N)
        x = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=self.attn_drop.p if self.training else 0.0)
        x = x.transpose(1, 2).reshape(B, N, -1)
        x = self.norm(x)
        if gate is not None:
            x = x * gate
        x = self.proj_drop(self.proj(x))
        return x, k.mean(1)


class ToMeBlock(Block):
    def forward(self, x: torch.Tensor, attn_mask=None, is_causal: bool = False) -> torch.Tensor:
        info = self._tome_info
        attn_size = info["size"] if info["prop_attn"] else None
        x_attn, metric = self.attn(self.norm1(x), attn_size)
        x = x + self.drop_path1(self.ls1(x_attn))
        r = info["r"].pop(0)
        if r > 0:
            merge, _ = bipartite_soft_matching(metric, r, info["class_token"], info["distill_token"])
            if info["trace_source"]:
                info["source"] = merge_source(merge, x, info["source"])
            x, info["size"] = merge_wavg(merge, x, info["size"])
        info["tokens"].append(x.shape[1])
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x


def _make_tome_class(base):
    class ToMeVisionTransformer(base):
        def forward_features(self, x, attn_mask=None, is_causal=False):
            self._tome_info["r"] = parse_r(len(self.blocks), self.r)
            self._tome_info["size"] = None
            self._tome_info["source"] = None
            self._tome_info["tokens"] = []
            return super().forward_features(x)

    return ToMeVisionTransformer


def apply_tome(vit: VisionTransformer, r=0, trace_source: bool = False, prop_attn: bool = True):
    """Patch a timm VisionTransformer in place. Set ``vit.r`` afterwards to change the rate."""
    assert isinstance(vit, VisionTransformer), type(vit)
    assert vit.global_pool == "token", "size-weighted pooling not implemented; use a CLS-token ViT"
    if not hasattr(vit, "_tome_info"):
        vit.__class__ = _make_tome_class(vit.__class__)
    vit.r = r
    vit._tome_info = {
        "r": [], "size": None, "source": None, "tokens": [],
        "trace_source": trace_source, "prop_attn": prop_attn,
        "class_token": vit.cls_token is not None,
        "distill_token": getattr(vit, "dist_token", None) is not None,
    }
    for m in vit.modules():
        if isinstance(m, Block):
            m.__class__ = ToMeBlock
            m._tome_info = vit._tome_info
        elif isinstance(m, Attention):
            m.__class__ = ToMeAttention
    return vit


def max_r(num_tokens: int, num_layers: int, class_token: bool = True) -> int:
    """Largest constant r with num_tokens - num_layers * r >= 1 patch token left (the ToMe
    paper's limit, e.g. 16 for 197 tokens / 12 layers); the 50% cap may clip the last layers."""
    return (num_tokens - int(class_token) - 1) // num_layers
