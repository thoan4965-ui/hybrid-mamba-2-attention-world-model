import pytest

torch = pytest.importorskip("torch")
from torch import nn

from module import (
    Attention,
    ConditionalBlock,
    FeedForward,
    build_chunk_causal_mask,
)


def test_attention_has_no_layernorm():
    attn = Attention(16, heads=2, dim_head=8)
    assert not any(isinstance(m, nn.LayerNorm) for m in attn.modules())


def test_feedforward_has_no_layernorm():
    ff = FeedForward(16, 32)
    assert not any(isinstance(m, nn.LayerNorm) for m in ff.modules())


def test_conditional_block_has_block_norms():
    block = ConditionalBlock(16, heads=2, dim_head=8, mlp_dim=32)
    assert isinstance(block.norm1, nn.LayerNorm)
    assert isinstance(block.norm2, nn.LayerNorm)


def test_chunk_mask_blocks_cross_chunk():
    mask = build_chunk_causal_mask(6, 3)
    assert mask.shape == (6, 6)
    # nhóm 0: causal trong nhóm
    assert mask[0, 0] and mask[1, 0] and mask[2, 0]
    assert not mask[0, 1]
    # nhóm 1: không nhìn nhóm 0
    assert not mask[3, 0] and not mask[3, 2]
    assert mask[3, 3] and mask[4, 3] and mask[5, 3]
    # nhóm 1 không nhìn chéo
    assert not mask[3, 4]


def test_adaln_modulation_changes_output():
    block = ConditionalBlock(16, heads=2, dim_head=8, mlp_dim=32)
    with torch.no_grad():
        block.adaLN_modulation[-1].weight.normal_(0, 0.1)
        block.adaLN_modulation[-1].bias.normal_(0, 0.1)
    x = torch.randn(2, 3, 16)
    c1 = torch.zeros(2, 3, 16)
    c2 = torch.ones(2, 3, 16)
    y1 = block(x, c1)
    y2 = block(x, c2)
    assert (y1 - y2).abs().mean().item() > 1e-6
