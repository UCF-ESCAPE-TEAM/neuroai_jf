"""Tests for SelfAttMambaCond. Run: python -m pytest neuraltrain/models/test_selfattmamba_cond.py -q"""
import pytest
import torch

from neuraltrain.models import selfattmamba as base
from neuraltrain.models import selfattmamba_cond as m

B, C, T, J = 4, 16, 4000, 20
SMALL = dict(stem_channels=(8, 16, 16), att_heads=4, d_model=32, n_layers=2, d_state=4,
             head_hidden=32, scan_impl="torch", cond_dim=16, cond_hidden=32,
             n_subjects=8, bank_size=4, cond_max_clips=4)


def _build(**kw):
    torch.manual_seed(0)
    return m.SelfAttMambaCond(**{**SMALL, **kw}).build(n_spatial_locations=C, n_outputs=J)


def _wake(net, std=0.05):
    """FiLM starts at the identity; give it non-trivial weights."""
    torch.manual_seed(1)
    with torch.no_grad():
        net.user_encoder.film.weight.normal_(std=std)
    return net


def _train_step(net, x, ids):
    net.train()
    net.train_batch_transform(x, None, ids)
    return net(x)


@pytest.mark.parametrize("pos", ["tokens", "merged"])
def test_equals_selfattmamba_at_init(pos):
    net = _build(cond_position=pos).eval()
    torch.manual_seed(0)
    ref = base.SelfAttMamba(**{k: v for k, v in SMALL.items() if k in base.SelfAttMamba.model_fields}
                            ).build(n_spatial_locations=C, n_outputs=J).eval()
    ref.load_state_dict(net.state_dict(), strict=False)
    x = torch.randn(B, C, T)
    with torch.no_grad():
        assert torch.allclose(net(x), ref(x), atol=1e-6)
    # and with calibration clips: still the identity before training
    net.set_calibration(torch.randn(3, C, T))
    with torch.no_grad():
        assert torch.allclose(net(x), ref(x), atol=1e-6)


def test_bank_is_not_in_the_checkpoint_and_loads_into_base():
    net = _build()
    keys = net.state_dict().keys()
    assert not any(k.startswith("bank") for k in keys)
    other = _build()
    other.load_state_dict(net.state_dict())                      # strict


def test_bank_fills_and_a_window_never_calibrates_on_itself():
    net = _build()
    x = torch.randn(B, C, T)
    ids = torch.tensor([0, 0, 1, 99])                            # 99 is out of range
    _train_step(net, x, ids)
    assert net.bank_count.tolist()[:2] == [2, 1] and int(net.bank_count.sum()) == 3
    assert net._cond_stats["cond_clips"] == 0.0                  # bank was empty when drawn
    _train_step(net, x, ids)
    assert int(net.bank_count[0]) == 4
    for _ in range(3):
        _train_step(net, x, ids)
    assert int(net.bank_count[0]) == 10 and net.bank.shape[1] == 4   # ring buffer


def test_draw_respects_availability_and_range():
    net = _build()
    net.bank_count[0] = 2
    net.bank[0, :2] = 1.0
    ids = torch.tensor([0] * 200 + [5] * 50 + [99] * 50)
    summaries, mask = net._draw_from_bank(ids)
    k = mask.sum(1)
    assert k[:200].max() == 2 and k[:200].min() == 0             # k uniform in 0..2
    assert k[200:].max() == 0                                    # empty user, out-of-range id
    assert torch.all(summaries[:200][mask[:200]] == 1.0)         # only filled slots are used


def test_calibration_changes_the_output_once_trained_and_clears():
    net = _wake(_build()).eval()
    x = torch.randn(B, C, T)
    with torch.no_grad():
        y0 = net(x)
        net.set_calibration(torch.randn(3, C, T) * 3)
        y1 = net(x)
        net.set_calibration(torch.randn(3, C, T)[:, torch.randperm(C)])
        y2 = net(x)
        net.clear_calibration()
        y3 = net(x)
    assert not torch.allclose(y0, y1, atol=1e-4)
    assert not torch.allclose(y1, y2, atol=1e-4)                 # depends on the clips
    assert torch.equal(y0, y3)


def test_zero_clips_is_the_fallback():
    net = _wake(_build()).eval()
    x = torch.randn(B, C, T)
    with torch.no_grad():
        y0 = net(x)
        net.set_calibration(torch.zeros(0, C, T))
        assert torch.equal(net(x), y0)


def test_calibration_is_ignored_in_training_mode():
    net = _wake(_build())
    net.set_calibration(torch.randn(3, C, T))
    x = torch.randn(B, C, T)
    torch.manual_seed(3); a = _train_step(net, x, None)          # no ids -> fallback
    net.clear_calibration()
    torch.manual_seed(3); b = _train_step(net, x, None)
    assert torch.equal(a, b)


def test_set_calibration_restores_training_mode():
    net = _build().train()
    net.set_calibration(torch.randn(2, C, T))
    assert net.training


def test_gradients_reach_the_user_encoder_through_the_bank():
    net = _wake(_build())
    x = torch.randn(B, C, T)
    ids = torch.tensor([0, 0, 1, 1])
    for _ in range(4):                                           # fill the bank
        _train_step(net, x, ids)
    net.zero_grad()
    torch.manual_seed(5)
    y = _train_step(net, x, ids)
    assert net._cond_stats["cond_clips"] > 0
    y.abs().mean().backward()
    for name in ("clip.1.weight", "user.1.weight", "film.weight"):
        g = dict(net.user_encoder.named_parameters())[name].grad
        assert g is not None and g.abs().sum() > 0, name


def test_ids_are_used_for_one_forward_only():
    net = _build()
    x = torch.randn(B, C, T)
    _train_step(net, x, torch.tensor([0, 1, 2, 3]))
    before = net.bank_count.clone()
    net.train(); net(x)                                          # no hook call -> no ids
    assert torch.equal(net.bank_count, before)


def test_shapes_and_bad_config():
    net = _build(merge="attnpool").eval()
    with torch.no_grad():
        assert net(torch.randn(2, C, T)).shape == (2, T, J)
    with pytest.raises(Exception):
        m.SelfAttMambaCond(**{**SMALL, "cond_position": "head"})
    with pytest.raises(ValueError):
        _build(bank_size=0)


def test_default_size():
    net = m.SelfAttMambaCond(scan_impl="torch").build(n_spatial_locations=C, n_outputs=J)
    n = sum(p.numel() for p in net.parameters())
    extra = sum(p.numel() for p in net.user_encoder.parameters())
    assert 2.0e6 < n < 3.0e6 and extra < 0.5e6, (n, extra)
