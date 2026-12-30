"""Token-merge maps: which image patches ToMe has merged into one token by the last layer."""
import numpy as np
import torch


def patch_groups(source: torch.Tensor) -> np.ndarray:
    """source [1, N_out, 1 + P] (from trace_source) -> [gh, gw] group id per patch."""
    s = source[0, :, 1:]
    groups = s.argmax(0).cpu().numpy()
    g = int(round(len(groups) ** 0.5))
    return groups.reshape(g, g)


def merge_map(img: np.ndarray, groups: np.ndarray, edge_color=(1.0, 1.0, 1.0)) -> np.ndarray:
    """ToMe-paper style visualisation: every merged group is painted with its mean colour and
    outlined. img is float [H, W, 3] in [0, 1] at the model's input resolution."""
    H, W, _ = img.shape
    gh, gw = groups.shape
    ph, pw = H // gh, W // gw
    up = np.kron(groups, np.ones((ph, pw), dtype=groups.dtype))
    up = up[:H, :W]
    img = img[: up.shape[0], : up.shape[1]]
    flat_ids = up.reshape(-1)
    flat = img.reshape(-1, 3)
    n = flat_ids.max() + 1
    sums = np.zeros((n, 3))
    np.add.at(sums, flat_ids, flat)
    counts = np.bincount(flat_ids, minlength=n)[:, None].clip(min=1)
    out = (sums / counts)[flat_ids].reshape(img.shape)
    edges = np.zeros(up.shape, dtype=bool)
    edges[:-1, :] |= up[:-1, :] != up[1:, :]
    edges[:, :-1] |= up[:, :-1] != up[:, 1:]
    out[edges] = edge_color
    return out


def denormalize(x: torch.Tensor, mean, std) -> np.ndarray:
    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    return (x.cpu() * s + m).clamp(0, 1).permute(1, 2, 0).numpy()


@torch.no_grad()
def predict_with_map(model, x: torch.Tensor, r: int):
    """Run a ToMe-enabled MultiTaskNet with source tracing; returns (probs per head, groups)."""
    info = model.tome_info
    prev = info["trace_source"]
    info["trace_source"] = True
    model.set_r(r)
    out = model(x)
    groups = patch_groups(info["source"]) if info["source"] is not None else None
    info["trace_source"] = prev
    return {h: o.float().softmax(-1)[0].cpu().numpy() for h, o in out.items()}, groups
