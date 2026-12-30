"""Correctness checks for the ToMe port (run: pytest tests -q).

Set TOME_OFFICIAL_MERGE=<path to facebookresearch/ToMe tome/merge.py> to also compare the
matching against the official implementation (it only depends on torch)."""
import importlib.util
import os
import sys
from pathlib import Path

import pytest
import timm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dcr import tome  # noqa: E402


@pytest.fixture(scope="module")
def vit():
    torch.manual_seed(0)
    return timm.create_model("deit_small_patch16_224", pretrained=False, num_classes=0).eval()


def test_r0_matches_unpatched(vit):
    import copy
    x = torch.randn(2, 3, 224, 224)
    ref = vit(x)
    patched = tome.apply_tome(copy.deepcopy(vit), r=0)
    torch.testing.assert_close(patched(x), ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("r", [4, 8, 16])
def test_token_counts_and_sizes(vit, r):
    import copy
    m = tome.apply_tome(copy.deepcopy(vit), r=r, trace_source=True)
    m(torch.randn(2, 3, 224, 224))
    info = m._tome_info
    expected, t = [], 197
    for _ in range(12):
        t -= min(r, (t - 1) // 2)
        expected.append(t)
    assert info["tokens"] == expected
    # every merged token's size = number of input patches it covers; sizes sum to 197
    assert torch.allclose(info["size"].sum(1), torch.full((2, 1), 197.0))
    # each input token belongs to exactly one output token
    assert torch.equal(info["source"].sum(1), torch.ones(2, 197))
    torch.testing.assert_close(info["source"].sum(-1, keepdim=True), info["size"])
    assert info["source"][:, 0, 0].eq(1).all(), "class token must stay first and unmerged"


def test_max_r():
    assert tome.max_r(197, 12) == 16  # 197 - 12*16 = 5 tokens left
    assert tome.max_r(577, 12) >= 45


@pytest.mark.skipif(not os.environ.get("TOME_OFFICIAL_MERGE"), reason="official merge.py not given")
@pytest.mark.parametrize("r", [1, 8, 50, 200])
def test_matches_official_merge(r):
    spec = importlib.util.spec_from_file_location("official_merge", os.environ["TOME_OFFICIAL_MERGE"])
    off = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(off)
    torch.manual_seed(r)
    metric, x = torch.randn(3, 197, 64), torch.randn(3, 197, 384)
    size = torch.rand(3, 197, 1) + 0.5
    m_off, u_off = off.bipartite_soft_matching(metric, r, class_token=True)
    m_our, u_our = tome.bipartite_soft_matching(metric, r, class_token=True)
    for a, b in [(off.merge_wavg(m_off, x, size), tome.merge_wavg(m_our, x, size))]:
        torch.testing.assert_close(a[0], b[0])
        torch.testing.assert_close(a[1], b[1])
    torch.testing.assert_close(off.merge_source(m_off, x), tome.merge_source(m_our, x))
    y = m_our(x)
    torch.testing.assert_close(u_off(y), u_our(y))
