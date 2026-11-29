import torch

from sakura.config import load_config
from sakura.net import build_net, count_params, sakura_loss, value_scalar


def tiny_cfg():
    cfg = load_config()
    cfg["net"].update(blocks=2, channels=16, pool_channels=8, head_channels=8, value_channels=8, groups=4, gp_blocks=[1])
    return cfg


def test_forward_shapes():
    cfg = tiny_cfg()
    net = build_net(cfg)
    x = torch.rand(2, 15, 19, 19)
    g = torch.rand(2, 14)
    out = net(x, g)
    assert out["policy"].shape == (2, 362)
    assert out["opp_policy"].shape == (2, 362)
    assert out["value"].shape == (2, 3)
    assert out["score"].shape == (2,)
    assert out["ownership"].shape == (2, 361)
    assert torch.isfinite(out["policy"]).all()
    assert value_scalar(out).shape == (2,)


def test_loss_backward():
    cfg = tiny_cfg()
    net = build_net(cfg)
    x = torch.rand(2, 15, 19, 19)
    g = torch.rand(2, 14)
    out = net(x, g)
    pol = torch.zeros(2, 362)
    pol[:, 100] = 1.0
    batch = {
        "policy": pol,
        "opp_policy": pol,
        "opp_mask": torch.tensor([1.0, 0.0]),
        "value": torch.tensor([1, 0]),
        "ownership": torch.zeros(2, 361),
        "score": torch.zeros(2),
        "weight": torch.tensor([1.0, 0.25]),
    }
    loss, parts = sakura_loss(out, batch, cfg)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in net.parameters() if p.requires_grad)


def test_score_distribution_head():
    cfg = tiny_cfg()
    cfg["net"]["score_bins"] = 21
    cfg["train"]["score_dist_weight"] = 0.02
    net = build_net(cfg)
    x = torch.rand(2, 15, 19, 19)
    g = torch.rand(2, 14)
    out = net(x, g)
    assert out["score_logits"].shape == (2, 21)
    pol = torch.zeros(2, 362)
    pol[:, 10] = 1.0
    batch = {
        "policy": pol, "opp_policy": pol, "opp_mask": torch.zeros(2),
        "value": torch.tensor([1, 0]), "ownership": torch.zeros(2, 361),
        "score": torch.tensor([12.5, -30.0]),
    }
    loss, parts = sakura_loss(out, batch, cfg)
    loss.backward()
    assert torch.isfinite(loss)
    assert "score_dist" in parts


def test_param_count():
    cfg = load_config()
    net = build_net(cfg)
    n = count_params(net)
    assert 1_000_000 < n < 2_000_000, n
