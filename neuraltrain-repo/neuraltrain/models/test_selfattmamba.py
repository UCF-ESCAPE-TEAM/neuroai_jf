"""Tests for SelfAttMamba. Run: python -m pytest neuraltrain/models/test_selfattmamba.py -q"""
import pytest
import torch

from neuraltrain.models import selfattmamba as m

B, C, T, J = 2, 16, 4000, 20
SMALL = dict(stem_channels=(8, 16, 16), att_heads=4, d_model=32, n_layers=2, d_state=4,
             head_hidden=32, scan_impl="torch")


def _build(**kw):
    torch.manual_seed(0)
    return m.SelfAttMamba(**{**SMALL, **kw}).build(n_spatial_locations=C, n_outputs=J).eval()


def _wake_attention(net, std=0.2):
    """The attention blocks are the identity at init; give them non-trivial weights."""
    torch.manual_seed(1)
    with torch.no_grad():
        for layer in net.attention.layers:
            for last in (layer.proj, layer.mlp[-1]):
                last.weight.normal_(std=std)
            if layer.rel_bias is not None:
                layer.rel_bias.normal_(std=1.0)
        if net.merge.kind == "attnpool":
            net.merge.score.weight.normal_(std=1.0)
    return net


@pytest.mark.parametrize("merge", ["concat", "attnpool", "mean"])
@pytest.mark.parametrize("att_layers", [0, 2])
def test_shape_finite_not_constant(merge, att_layers):
    net = _build(merge=merge, att_layers=att_layers)
    with torch.no_grad():
        y = net(torch.randn(B, C, T) * 100)
    assert y.shape == (B, T, J)
    assert torch.isfinite(y).all()
    assert y.std(dim=1).min() > 0


def test_token_layout_and_frame_rate():
    net = _build()
    assert net.stem.downsample == 40 and net.feature_rate == 50.0
    with torch.no_grad():
        tok = net.tokens(torch.randn(B, C, 10000))
    assert tok.shape == (B, 250, C, 16)                 # one token per electrode and frame


def test_stem_never_mixes_electrodes():
    net = _build()
    x = torch.randn(1, C, T)
    x2 = x.clone()
    x2[:, 5] = torch.randn(T)                           # change electrode 5 only
    with torch.no_grad():
        d = (net.tokens(x) - net.tokens(x2)).abs().amax(dim=(0, 1, 3))    # per electrode
    assert d[5] > 0
    assert torch.equal(d[torch.arange(C) != 5], torch.zeros(C - 1))


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e5])
def test_amplitude_invariance(scale):
    net = _build()
    x = torch.randn(B, C, T)
    with torch.no_grad():
        assert torch.allclose(net(x), net(x * scale), atol=1e-4)


def test_attention_is_identity_at_init():
    net = _build()
    with torch.no_grad():
        tok = net.tokens(torch.randn(B, C, T))
        assert torch.equal(net.attention(tok), tok)


def test_attention_mixes_electrodes_once_trained():
    net = _wake_attention(_build())
    x = torch.randn(1, C, T)
    x2 = x.clone()
    x2[:, 5] = torch.randn(T)
    with torch.no_grad():
        a, b = net.attention(net.tokens(x)), net.attention(net.tokens(x2))
    assert ((a - b).abs().amax(dim=(0, 1, 3)) > 0).all()   # every electrode saw electrode 5


def test_attention_acts_within_a_frame_only():
    net = _wake_attention(_build())
    with torch.no_grad():
        tok = net.tokens(torch.randn(1, C, T))
        tok2 = tok.clone()
        tok2[:, 40] = torch.randn(C, tok.shape[-1])     # change frame 40 only
        d = (net.attention(tok) - net.attention(tok2)).abs().amax(dim=(0, 2, 3))   # per frame
    assert d[40] > 0 and d[:40].max() == 0 and d[41:].max() == 0


@pytest.mark.parametrize("shift", [1, -1, 5])
def test_circular_bias_makes_attention_rotation_equivariant(shift):
    net = _wake_attention(_build())
    x = torch.randn(B, C, T)
    with torch.no_grad():
        a = net.attention(net.tokens(x))
        b = net.attention(net.tokens(torch.roll(x, shift, dims=1)))
    assert torch.allclose(torch.roll(a, shift, dims=2), b, atol=1e-5)


def test_absolute_embedding_breaks_rotation_equivariance():
    net = _wake_attention(_build(att_abs_pos=True))
    x = torch.randn(B, C, T)
    with torch.no_grad():
        a = net.attention(net.tokens(x))
        b = net.attention(net.tokens(torch.roll(x, 1, dims=1)))
    assert not torch.allclose(torch.roll(a, 1, dims=2), b, atol=1e-3)


@pytest.mark.parametrize("merge", ["attnpool", "mean"])
def test_pooled_merge_is_rotation_invariant(merge):
    net = _wake_attention(_build(merge=merge))
    x = torch.randn(B, C, T)
    with torch.no_grad():
        assert torch.allclose(net(x), net(torch.roll(x, 3, dims=1)), atol=1e-4)


def test_concat_merge_keeps_electrode_identity():
    net = _wake_attention(_build(merge="concat"))
    x = torch.randn(B, C, T)
    with torch.no_grad():
        assert not torch.allclose(net(x), net(torch.roll(x, 3, dims=1)), atol=1e-3)


def test_attention_maps_and_electrode_weights():
    net = _wake_attention(_build(merge="attnpool"))
    x = torch.randn(B, C, T)
    maps = net.attention_maps(x)
    assert maps.shape == (2, B, 4, C, C)
    assert torch.allclose(maps.sum(-1), torch.ones(2, B, 4, C), atol=1e-5)
    w = net.electrode_weights(x)
    assert w.shape == (B, T // 40, C)
    assert torch.allclose(w.sum(-1), torch.ones(B, T // 40), atol=1e-5)
    with pytest.raises(RuntimeError):
        _build(merge="concat").electrode_weights(x)


def test_wrong_electrode_count_is_rejected():
    net = _build()
    with pytest.raises(ValueError), torch.no_grad():
        net(torch.randn(1, C - 2, T))


def test_gradients_reach_every_parameter():
    net = _wake_attention(_build(merge="attnpool")).train()
    y = net(torch.randn(B, C, T))
    y.abs().mean().backward()
    missing = [n for n, p in net.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
    assert not missing, missing


def test_dead_electrode_gives_finite_output():
    net = _build()
    x = torch.randn(B, C, T)
    x[:, 3] = 0.0
    with torch.no_grad():
        assert torch.isfinite(net(x)).all()


def test_state_dict_round_trip():
    a, b = _wake_attention(_build()), _build()
    b.load_state_dict(a.state_dict())
    x = torch.randn(1, C, T)
    with torch.no_grad():
        assert torch.equal(a(x), b(x))


@pytest.mark.parametrize("bad", [dict(merge="sum"), dict(att_rel_pos="ring")])
def test_bad_literals_are_rejected_by_the_config(bad):
    with pytest.raises(Exception):
        m.SelfAttMamba(**{**SMALL, **bad})


def test_bad_sizes_are_rejected():
    with pytest.raises(ValueError):
        _build(att_heads=3)                             # 16 not divisible by 3
    with pytest.raises(ValueError):
        _build(stem_kernels=(30, 9, 5))
    with pytest.raises(ValueError):
        _build(stem_channels=(8, 16, 20))               # not divisible by 8 groups


def test_default_size():
    net = m.SelfAttMamba(scan_impl="torch").build(n_spatial_locations=C, n_outputs=J)
    n = sum(p.numel() for p in net.parameters())
    assert 2.0e6 < n < 3.0e6, n
