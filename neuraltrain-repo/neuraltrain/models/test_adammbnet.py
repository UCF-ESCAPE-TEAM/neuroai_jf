"""Tests for AdaMMBNet. Run: python -m pytest neuraltrain/models/test_adammbnet.py -q"""
import pytest
import torch

from neuraltrain.models import adammbnet as m

B, C, T, J = 4, 16, 2000, 20
SMALL = dict(sub_window=200, sub_step=10, cnn_channels=(4, 6), feature_dim=12, d_state=4,
             mlp_hidden=16, scan_impl="torch", rsd_rank=4)


def _build(**kw):
    torch.manual_seed(0)
    return m.AdaMMBNet(**{**SMALL, **kw}).build(n_spatial_locations=C, n_outputs=J)


def _randomise_bn(net):
    for mod in net.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.running_mean.normal_(0, 0.3)
            mod.running_var.uniform_(0.5, 1.5)
            torch.nn.init.normal_(mod.weight, 1.0, 0.2)
            torch.nn.init.normal_(mod.bias, 0.0, 0.2)


@pytest.mark.parametrize("n_layers", [2, 1])          # AdaMMBNet / AdaMMBNet-Light
def test_shape_finite_not_constant(n_layers):
    net = _build(n_layers=n_layers).eval()
    with torch.no_grad():
        y = net(torch.randn(2, C, T) * 100)
    assert y.shape == (2, T, J) and torch.isfinite(y).all()
    assert y.std(dim=1).min() > 0


def test_paper_defaults_and_token_count():
    cfg = m.AdaMMBNet()
    assert (cfg.sub_window, cfg.sub_step, cfg.feature_dim, cfg.n_layers) == (1000, 10, 36, 2)
    net = m.AdaMMBNet(scan_impl="torch").build(C, J).eval()
    assert net.feature_rate == 200.0
    with torch.no_grad():
        f = net.features(torch.randn(1, C, 10000))
    assert f.shape == (1, 36, 1000)                    # one 36-vector per 10 samples


@pytest.mark.parametrize("align", ["causal", "center"])
@pytest.mark.parametrize("sub_window,sub_step", [(200, 10), (200, 20), (1000, 10)])
def test_shared_pass_equals_explicit_sub_windows(align, sub_window, sub_step):
    net = _build(sub_window=sub_window, sub_step=sub_step, align=align).eval()
    _randomise_bn(net)
    x = torch.randn(2, C, 1500)
    with torch.no_grad():
        shared = net.features(x, "shared")
        explicit = net.features(x, "explicit")
    assert shared.shape == explicit.shape == (2, 12, 1500 // sub_step)
    assert torch.allclose(shared, explicit, atol=1e-5), (shared - explicit).abs().max()


def test_sub_window_feature_depends_only_on_its_samples():
    net = _build().eval()                              # causal: token k sees padded samples [10k, 10k+200)
    x = torch.randn(1, C, T)
    xn = net._pad(net.norm(x))
    k = 60
    x2 = xn.clone()
    x2[..., 10 * k + 200:] += 5.0                      # after the end of sub-window k
    x2[..., : 10 * k] -= 5.0                           # before its start
    with torch.no_grad():
        f1 = net.cnn.sliding(xn, 200, 10)
        f2 = net.cnn.sliding(x2, 200, 10)
    assert torch.allclose(f1[..., k], f2[..., k], atol=1e-6)
    assert not torch.allclose(f1[..., k + 1], f2[..., k + 1], atol=1e-6)


def test_lengths_not_multiple_of_step():
    net = _build().eval()
    with torch.no_grad():
        for n in (1995, 2003, 4000):
            assert net(torch.randn(1, C, n)).shape == (1, n, J)


@pytest.mark.parametrize("scale", [1e-6, 1e5])
def test_amplitude_invariance(scale):
    net = _build().eval()
    x = torch.randn(2, C, T)
    with torch.no_grad():
        assert torch.allclose(net(x), net(x * scale), atol=1e-4)


def test_invalid_geometry_is_rejected():
    with pytest.raises(ValueError):
        _build(sub_step=15)                            # not a multiple of the CNN stride 10
    with pytest.raises(ValueError):
        _build(sub_window=203)                         # leaves a remainder in the pooling


def test_rsd_bmp_values_and_gradient():
    torch.manual_seed(0)
    basis = torch.linalg.qr(torch.randn(8, 8)).Q
    noise = lambda t: t + 1e-3 * torch.randn_like(t)   # noqa: E731
    a = noise(torch.randn(50, 3) @ basis[:, :3].T)             # rows near span(b0, b1, b2)
    same = noise(torch.randn(40, 3) @ basis[:, :3].T) * 7.0    # same subspace, other scale
    orth = noise(torch.randn(40, 3) @ basis[:, 3:6].T)         # orthogonal subspace
    assert m.rsd_bmp(a, same, rank=3)[0] < 0.05
    assert m.rsd_bmp(a, orth, rank=3)[0] > 2.9                 # 3 principal angles of 90 degrees
    assert torch.isclose(m.rsd_bmp(a, same, rank=3)[0], m.rsd_bmp(a * 100, same, rank=3)[0], atol=1e-3)
    assert m.rsd_bmp(a, orth)[0] < 1e-2                        # untruncated, n >= d: always 0
    f = torch.randn(30, 8, requires_grad=True)
    rsd, bmp = m.rsd_bmp(f, torch.randn(30, 8), rank=3)
    (rsd + bmp).backward()
    assert torch.isfinite(f.grad).all() and f.grad.abs().sum() > 0


def test_split_users_is_disjoint_by_user():
    ids = torch.tensor([3, 3, 7, 7, 9, 9, 9, 4])
    a, b = m.split_users(ids)
    assert (a ^ b).all() and a.any() and b.any()
    assert set(ids[a].tolist()).isdisjoint(ids[b].tolist())
    assert m.split_users(torch.tensor([5, 5, 5])) is None


def _train_step(net, ids):
    net.train()
    x, y = net.train_batch_transform(torch.randn(B, C, T), torch.randn(B, J, T), ids)
    return net(x), net.auxiliary_losses(y)


def test_aux_losses_weighted_and_reach_cnn_only():
    net = _build(rsd_weight=0.5, bmp_weight=0.25)
    pred, aux = _train_step(net, torch.tensor([0, 0, 1, 2]))
    assert set(aux) == {"rsd", "bmp"} and all(torch.isfinite(v) for v in aux.values())
    s = net._stats
    assert torch.isclose(aux["rsd"], torch.tensor(0.5 * s["rsd_raw"]), atol=1e-5)
    assert torch.isclose(aux["bmp"], torch.tensor(0.25 * s["bmp_raw"]), atol=1e-5)
    assert s["rsd_users_in_batch"] == 3.0
    sum(aux.values()).backward(retain_graph=True)
    assert net.cnn.stage1[0].weight.grad.abs().sum() > 0          # alignment acts on CNN features
    assert all(p.grad is None for p in net.mlp.parameters())
    pred.abs().mean().backward()
    assert all(p.grad is not None for p in net.parameters())


def test_aux_losses_single_user_no_ids_and_eval():
    net = _build()
    _, aux = _train_step(net, torch.tensor([4, 4, 4, 4]))
    assert aux["rsd"].item() == 0.0 and aux["bmp"].item() == 0.0
    _, aux = _train_step(net, None)
    assert aux["rsd"].item() == 0.0
    assert net._feats is None and net.auxiliary_losses(None) == {}
    net.eval()
    with torch.no_grad():
        net(torch.randn(1, C, T))
    assert net.auxiliary_losses(None) == {}


def test_stats_logged_next_step():
    net = _build()
    _train_step(net, torch.tensor([0, 1, 2, 3]))
    raw = net._stats["rsd_raw"]
    net.train_batch_transform(torch.randn(B, C, T), torch.randn(B, J, T), torch.arange(B))
    assert net.last_mix_stats["rsd_raw"] == raw


def test_state_dict_round_trip():
    a, b = _build().eval(), _build().eval()
    _randomise_bn(a)
    for p in b.parameters():
        torch.nn.init.normal_(p, std=0.05)
    b.load_state_dict(a.state_dict(), strict=True)
    x = torch.randn(1, C, T)
    with torch.no_grad():
        assert torch.allclose(a(x), b(x), atol=1e-6)


def test_mamba2_needs_mamba_ssm():
    try:
        import mamba_ssm  # noqa: F401
    except Exception:
        with pytest.raises(ImportError):
            _build(mamba="mamba2")
    else:
        pytest.skip("mamba_ssm is installed; the Mamba-2 path needs a GPU to run")
