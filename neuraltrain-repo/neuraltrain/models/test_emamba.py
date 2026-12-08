"""Tests for EMamba. Run: python -m pytest neuraltrain/models/test_emamba.py -q"""
import pytest
import torch

from neuraltrain.models import emamba as m

B, C, T, J = 2, 16, 10000, 20
SMALL = dict(dims=(16, 24, 32, 48), depths=(1, 1, 1, 1), d_state=4, dec_dim=32, scan_impl="torch")


def _build(**kw):
    torch.manual_seed(0)
    return m.EMamba(**{**SMALL, **kw}).build(n_spatial_locations=C, n_outputs=J).eval()


@pytest.mark.parametrize("head", ["pose", "vel"])
@pytest.mark.parametrize("layout", ["grid", "square"])
def test_shape_finite_not_constant(head, layout):
    extra = dict(image_size=(32, 32), patch_size=(4, 4)) if layout == "square" else {}
    net = _build(head=head, **extra)
    with torch.no_grad():
        y = net(torch.randn(B, C, T) * 100)
    assert y.shape == (B, T, J)
    assert torch.isfinite(y).all()
    assert y.std(dim=1).min() > 0                      # varies over time for every joint


def test_heatmap_layout_rate_and_range():
    net = _build()
    assert net.feature_rate == 50.0
    with torch.no_grad():
        img = net.image(torch.randn(B, C, T))
    assert img.shape == (B, 3, C, 250)                 # features x electrodes x frames
    assert img.min() >= 0 and img.max() <= 1
    assert torch.allclose(img.flatten(2).max(-1).values, torch.ones(B, 3))


def test_heatmap_features_match_definition():
    hm = m.FeatureHeatmap(2000.0, window_ms=100.0, hop_ms=100.0, feat_norm="zscore",
                          channel_zscore=False)       # the paper's non-overlapping windows
    x = torch.randn(1, 2, 2000)
    assert hm.n_frames(2000) == 10 and hm.pad == 0
    w = x.reshape(1, 2, 10, 200)
    ref = torch.stack([w.pow(2).mean(-1).sqrt(), w.abs().mean(-1), w.std(-1, unbiased=False)], 1)
    ref = (ref - ref.flatten(2).mean(-1)[..., None, None]) / ref.flatten(2).std(-1)[..., None, None]
    assert torch.allclose(hm(x), ref, atol=1e-4)


@pytest.mark.parametrize("features", [("rms",), ("rms", "mav", "std", "wl", "zc")])
def test_feature_sets(features):
    net = _build(features=features)
    with torch.no_grad():
        assert net.image(torch.randn(1, C, T)).shape[1] == len(features)
        assert net(torch.randn(1, C, T)).shape == (1, T, J)


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e5])
def test_amplitude_invariance(scale):
    net = _build(head="vel")
    x = torch.randn(B, C, T)
    with torch.no_grad():
        assert torch.allclose(net(x), net(x * scale), atol=1e-4)


def test_other_window_lengths():
    net = _build()
    with torch.no_grad():
        for n in (4000, 6020, 12000):
            assert net(torch.randn(1, C, n)).shape == (1, n, J)


def test_cross_scan_merge_roundtrip():
    u = torch.randn(2, 5, 3, 7)                        # (B, d, H, W), H != W
    seq = m.cross_scan(u)
    assert seq.shape == (4, 2, 21, 5)
    assert torch.equal(seq[1][:, 1], u[:, :, 1, 0])    # column-major: second token is (h=1, w=0)
    assert torch.equal(seq[2], seq[0].flip(1)) and torch.equal(seq[3], seq[1].flip(1))
    merged = m.cross_merge(seq, 3, 7)                  # identity scan -> 4 x the map
    assert torch.allclose(merged, 4 * u.permute(0, 2, 3, 1))


def test_scan_matches_closed_form():
    K, N, L, d, n = 4, 2, 6, 3, 2
    u = torch.randn(K, N, L, d)
    delta = torch.full((K, N, L, d), 0.5)
    A = -torch.ones(K, d, n)
    Bm = torch.ones(K, N, L, n)
    Cm = torch.ones(K, N, L, n)
    D = torch.zeros(K, d)
    y = m.selective_scan_torch(u, delta, A, Bm, Cm, D)
    a = torch.exp(torch.tensor(-0.5))
    h, ref = torch.zeros(K, N, d), []
    for t in range(L):                                 # h_t = a h_{t-1} + 0.5 u_t, y = n * h
        h = a * h + 0.5 * u[:, :, t]
        ref.append(n * h)
    assert torch.allclose(y, torch.stack(ref, 2), atol=1e-5)


def test_block_is_residual_and_shuffle_interleaves():
    x = torch.arange(8.0).reshape(1, 1, 1, 8)
    assert m.channel_shuffle(x).flatten().tolist() == [0, 4, 1, 5, 2, 6, 3, 7]
    blk = m.ResNetSsmBlock(16, d_state=4, scan_impl="torch").eval()
    y = blk(torch.randn(2, 4, 6, 16))
    assert y.shape == (2, 4, 6, 16)


def test_patch_merging_odd_sizes_and_single_row():
    x = torch.randn(2, 3, 7, 8)
    assert m.PatchMerging(8, 12)(x).shape == (2, 2, 4, 12)
    assert m.PatchMerging(8, 12, merge_h=False)(x[:, :1]).shape == (2, 1, 4, 12)
    net = _build()
    assert net.stage_rows == [8, 4, 2, 1]


def test_gradients_reach_every_parameter():
    net = _build().train()
    y = net(torch.randn(B, C, 2000))
    y.abs().mean().backward()
    missing = [n for n, p in net.named_parameters() if p.grad is None]
    assert not missing, missing


def test_checkpointed_scan_gives_same_gradients():
    torch.manual_seed(0)
    x = torch.randn(1, C, 2000)
    grads = []
    for ckpt in (False, True):
        net = _build(scan_checkpoint=ckpt, dropout=0.0).train()
        net(x).abs().mean().backward()
        grads.append(torch.cat([p.grad.flatten() for p in net.parameters()]))
    assert torch.allclose(grads[0], grads[1], atol=1e-6)


def test_state_dict_round_trip():
    a, b = _build(), _build()
    torch.manual_seed(1)
    for p in b.parameters():
        torch.nn.init.normal_(p, std=0.05)
    b.load_state_dict(a.state_dict(), strict=True)
    x = torch.randn(1, C, 4000)
    with torch.no_grad():
        assert torch.allclose(a(x), b(x), atol=1e-6)


def test_config_fields_cover_model_fields():
    cfg = m.EMamba()
    assert all(hasattr(cfg, k) for k in m.EMambaModel.MODEL_FIELDS)
    assert cfg.dims == (128, 256, 512, 1024) and cfg.depths == (2, 2, 2, 2)   # paper defaults


@pytest.mark.skipif(m._fast_scan is None or not torch.cuda.is_available(),
                    reason="needs mamba_ssm and CUDA")
def test_fast_scan_parity():
    torch.manual_seed(0)
    slow = m.SS2D(16, d_state=4, scan_impl="torch").cuda().eval()
    fast = m.SS2D(16, d_state=4, scan_impl="auto").cuda().eval()
    fast.load_state_dict(slow.state_dict())
    x = torch.randn(2, 4, 9, 16, device="cuda")
    with torch.no_grad():
        assert torch.allclose(slow(x), fast(x), atol=1e-4)
