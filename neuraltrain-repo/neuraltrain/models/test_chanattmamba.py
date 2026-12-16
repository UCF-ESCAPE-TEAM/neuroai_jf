"""Tests for ChanAttMamba. Run: python -m pytest neuraltrain/models/test_chanattmamba.py -q"""
import pytest
import torch

from neuraltrain.models import chanattmamba as m
from neuraltrain.models import selfattmamba as s

B, C, T, J = 2, 16, 4000, 20
SMALL = dict(stem_channels=(8, 16, 16), att_heads=4, d_model=32, n_layers=2, d_state=4,
             head_hidden=32, scan_impl="torch")


def _build(**kw):
    torch.manual_seed(0)
    return m.ChanAttMamba(**{**SMALL, **kw}).build(n_spatial_locations=C, n_outputs=J).eval()


def _wake_gate(net, std=0.5):
    """The gate is the identity at init; give its last layer non-trivial weights."""
    torch.manual_seed(1)
    last = net.gate.excite[-1] if net.gate.kind == "se" else net.gate.excite
    with torch.no_grad():
        last.weight.normal_(std=std)
    return net


@pytest.mark.parametrize("kind", ["se", "eca", "none"])
@pytest.mark.parametrize("axis", ["feature", "electrode"])
@pytest.mark.parametrize("merge", ["concat", "mean"])
def test_shape_and_finite(kind, axis, merge):
    net = _build(ca_kind=kind, ca_axis=axis, merge=merge)
    with torch.no_grad():
        y = net(torch.randn(B, C, T) * 100)
    assert y.shape == (B, T, J)
    assert torch.isfinite(y).all()


@pytest.mark.parametrize("kind", ["se", "eca"])
@pytest.mark.parametrize("axis", ["feature", "electrode"])
def test_equals_selfattmamba_without_attention_at_init(kind, axis):
    net = _build(ca_kind=kind, ca_axis=axis)
    torch.manual_seed(0)
    ref = s.SelfAttMamba(**SMALL, att_layers=0).build(n_spatial_locations=C, n_outputs=J).eval()
    missing, unexpected = ref.load_state_dict(net.state_dict(), strict=False)
    assert not missing and all(k.startswith("gate.") for k in unexpected)
    x = torch.randn(B, C, T)
    with torch.no_grad():
        assert torch.equal(net(x), ref(x))                       # every gain is exactly 1
        assert torch.equal(net.channel_gains(x), torch.ones_like(net.channel_gains(x)))


@pytest.mark.parametrize("kind", ["se", "eca"])
@pytest.mark.parametrize("axis,n_gains", [("feature", C * 16), ("electrode", C)])
def test_gains_once_trained(kind, axis, n_gains):
    net = _wake_gate(_build(ca_kind=kind, ca_axis=axis))
    x = torch.randn(B, C, T)
    g = net.channel_gains(x)
    assert g.shape == (B, n_gains)
    assert (g > 0).all() and (g < 2).all() and g.std() > 0
    assert not torch.allclose(g[0], g[1])                        # input-dependent
    with torch.no_grad():
        assert not torch.allclose(net(x), _build(ca_kind=kind, ca_axis=axis)(x), atol=1e-4)


def test_electrode_gate_only_rescales_each_electrode():
    net = _wake_gate(_build(ca_axis="electrode"))
    x = torch.randn(B, C, T)
    with torch.no_grad():
        tok = net.tokens(x)
        out = net._gate_tokens(tok)
        g = net.channel_gains(x)
    assert torch.allclose(out, tok * g[:, None, :, None])


def test_attention_and_gate_can_be_stacked():
    net = _build(att_layers=2)
    assert len(net.attention.layers) == 2 and net.gate is not None
    with torch.no_grad():
        assert net(torch.randn(B, C, T)).shape == (B, T, J)


@pytest.mark.parametrize("scale", [1e-6, 1e5])
def test_amplitude_invariance(scale):
    net = _wake_gate(_build())
    x = torch.randn(B, C, T)
    with torch.no_grad():
        assert torch.allclose(net(x), net(x * scale), atol=1e-4)


@pytest.mark.parametrize("axis", ["feature", "electrode"])
def test_gradients_reach_every_parameter(axis):
    net = _wake_gate(_build(ca_axis=axis)).train()
    net(torch.randn(B, C, T)).abs().mean().backward()
    missing = [n for n, p in net.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
    assert not missing, missing


def test_state_dict_round_trip():
    a, b = _wake_gate(_build()), _build()
    b.load_state_dict(a.state_dict())
    x = torch.randn(1, C, T)
    with torch.no_grad():
        assert torch.equal(a(x), b(x))


def test_no_gate_has_no_gains():
    with pytest.raises(RuntimeError):
        _build(ca_kind="none").channel_gains(torch.randn(1, C, T))


@pytest.mark.parametrize("bad", [dict(ca_kind="cbam"), dict(ca_axis="time")])
def test_bad_literals_are_rejected_by_the_config(bad):
    with pytest.raises(Exception):
        m.ChanAttMamba(**{**SMALL, **bad})


def test_default_size_matches_the_electrode_attention_arm():
    n = lambda net: sum(p.numel() for p in net.parameters())     # noqa: E731
    base = s.SelfAttMamba(scan_impl="torch", att_layers=0).build(C, J)
    att = s.SelfAttMamba(scan_impl="torch", att_layers=2).build(C, J)
    ca = m.ChanAttMamba(scan_impl="torch").build(C, J)
    assert n(ca) - n(base) == 37656
    assert abs((n(ca) - n(base)) - (n(att) - n(base))) < 1000
