"""Tests for CaEmgMambaSubj. Run: python -m pytest neuraltrain/models/test_ca_emgmamba_subj.py -q"""
import pytest
import torch

from neuraltrain.models import ca_emgmamba as base
from neuraltrain.models import ca_emgmamba_subj as m

B, C, T, J = 6, 16, 4000, 20
SMALL = dict(stem_channels=(16, 24, 32), d_model=32, n_layers=1, d_state=4, scan_impl="torch",
             n_subjects=10, subj_hidden=16)
BASE_KEYS = ("stem_channels", "d_model", "n_layers", "d_state", "scan_impl")


def _build(**kw):
    torch.manual_seed(0)
    return m.CaEmgMambaSubj(**{**SMALL, **kw}).build(n_spatial_locations=C, n_outputs=J)


def _train_step(net, ids=None, x=None):
    net.train()
    x = torch.randn(B, C, T) if x is None else x
    y = torch.randn(B, J, T)
    ids = torch.tensor([0, 0, 1, 1, 2, 2]) if ids is None else ids
    x, y = net.train_batch_transform(x, y, ids)
    pred = net(x)
    return pred, net.auxiliary_losses(y)


def test_shape_and_default_head():
    net = _build().eval()
    assert m.CaEmgMambaSubj().head == "pose"
    with torch.no_grad():
        y = net(torch.randn(2, C, T))
    assert y.shape == (2, T, J) and torch.isfinite(y).all()


def test_equals_ca_emgmamba_at_init():
    net = _build().eval()
    torch.manual_seed(0)
    ref = base.CaEmgMamba(**{k: SMALL[k] for k in BASE_KEYS}).build(C, J).eval()
    missing, unexpected = net.load_state_dict(ref.state_dict(), strict=False)
    assert not unexpected and all(k.split(".")[0] in ("task_proj", "subj_proj", "subj_clf") for k in missing)
    x = torch.randn(2, C, T)
    with torch.no_grad():
        assert torch.allclose(net(x), ref(x), atol=1e-5)      # task_proj starts as the identity


def test_aux_losses_keys_finite_and_weighted():
    net = _build(subj_weight=0.5, cov_weight=2.0, orth_weight=0.25)
    _, aux = _train_step(net)
    assert set(aux) == {"subj", "subj_cov", "subj_orth"}
    assert all(torch.isfinite(v) and v.ndim == 0 for v in aux.values())
    s = net._subj_stats
    assert torch.isclose(aux["subj_cov"], torch.tensor(2.0 * s["subj_cov_raw"]), atol=1e-5)
    assert torch.isclose(aux["subj_orth"], torch.tensor(0.25 * s["subj_orth_raw"]), atol=1e-5)
    assert s["subj_users_in_batch"] == 3.0 and 0.0 <= s["subj_acc"] <= 1.0
    assert 0.0 <= s["subj_cov_raw"] <= 1.0 and 0.0 <= s["subj_orth_raw"] <= 1.0


def test_gradients_reach_every_parameter():
    net = _build()
    pred, aux = _train_step(net)
    (pred.abs().mean() + sum(aux.values())).backward()
    missing = [n for n, p in net.named_parameters() if p.grad is None]
    assert not missing, missing
    assert net.subj_clf.weight.grad.abs().sum() > 0 and net.task_proj.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("to_encoder", [True, False])
def test_subject_ce_gradient_to_encoder_switch(to_encoder):
    net = _build(subj_grad_to_encoder=to_encoder, cov_weight=0.0, orth_weight=0.0)
    _, aux = _train_step(net)
    aux["subj"].backward()
    g = net.stem.stages[0].conv.weight.grad if hasattr(net.stem, "stages") else next(net.stem.parameters()).grad
    reached = g is not None and g.abs().sum() > 0
    assert reached == to_encoder


def test_all_weights_zero_still_touch_parameters():
    net = _build(subj_weight=0.0, cov_weight=0.0, orth_weight=0.0)
    pred, aux = _train_step(net)
    (pred.abs().mean() + sum(aux.values())).backward()
    assert all(p.grad is not None for p in net.parameters())        # DDP: no unused parameters


def test_stash_is_cleared_and_eval_has_no_aux():
    net = _build()
    _train_step(net)
    assert net._feats is None and net._subject_ids is None
    assert net.auxiliary_losses(None) == {}                          # no forward since
    net.eval()
    with torch.no_grad():
        net(torch.randn(1, C, T))
    assert net._feats is None and net.auxiliary_losses(None) == {}


def test_missing_or_out_of_range_ids():
    net = _build()
    _, aux = _train_step(net, ids=torch.tensor([0, 1, 2, 50, 99, -1]))
    assert torch.isfinite(aux["subj"]) and net._subj_stats["subj_ids_out_of_range"] == 3.0
    net.train()
    x, y = net.train_batch_transform(torch.randn(B, C, T), torch.randn(B, J, T), None)
    net(x)
    aux = net.auxiliary_losses(y)
    assert aux["subj"].item() == 0.0 and torch.isfinite(aux["subj_cov"])


def test_ids_shape_b1_and_stats_logged_next_step():
    net = _build()
    _train_step(net, ids=torch.arange(B).reshape(B, 1))
    acc = net._subj_stats["subj_acc"]
    net.train_batch_transform(torch.randn(B, C, T), torch.randn(B, J, T), torch.arange(B))
    assert net.last_mix_stats["subj_acc"] == acc


def test_cross_correlation_loss_values():
    torch.manual_seed(0)
    a = torch.randn(4096, 3)
    assert m.cross_correlation_loss(a, torch.randn(4096, 3)) < 1e-3          # independent
    assert torch.isclose(m.cross_correlation_loss(a[:, :1], a[:, :1]), torch.tensor(1.0), atol=1e-3)
    assert torch.isclose(m.cross_correlation_loss(a[:, :1], -5 * a[:, :1] + 2), torch.tensor(1.0), atol=1e-3)
    assert torch.isclose(m.cross_correlation_loss(a, 100 * a), m.cross_correlation_loss(a, a), atol=1e-4)
    assert m.cross_correlation_loss(a[:1], a[:1]) == 0                        # single row


def test_decorrelation_can_be_optimised():
    net = _build(subj_weight=0.0, cov_weight=1.0, orth_weight=1.0, subj_dropout=0.0, stem_dropout=0.0,
                 enc_dropout=0.0)
    opt = torch.optim.Adam(list(net.task_proj.parameters()) + list(net.subj_proj.parameters()), lr=1e-2)
    x = torch.randn(B, C, T)
    first = None
    for _ in range(40):
        _, aux = _train_step(net, x=x)
        loss = aux["subj_cov"] + aux["subj_orth"]
        first = loss.item() if first is None else first
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.7 * first


@pytest.mark.parametrize("scale", [1e-6, 1e5])
def test_amplitude_invariance(scale):
    net = _build().eval()
    x = torch.randn(2, C, T)
    with torch.no_grad():
        assert torch.allclose(net(x), net(x * scale), atol=1e-4)


def test_inference_state_dict_without_subject_head():
    net = _build().eval()
    sd = {k: v for k, v in net.state_dict().items() if not k.startswith(("subj_proj", "subj_clf"))}
    other = _build().eval()
    for p in other.parameters():
        torch.nn.init.normal_(p, std=0.05)
    missing, unexpected = other.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith(("subj_proj", "subj_clf")) for k in missing)
    x = torch.randn(1, C, T)
    with torch.no_grad():
        assert torch.allclose(net(x), other(x), atol=1e-6)
