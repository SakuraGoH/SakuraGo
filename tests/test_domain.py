import numpy as np
import torch

from sakura.config import load_config
from sakura.features import encode
from sakura.go import BLACK, WHITE, Game, GoBoard
from sakura.net import build_net, load_state_compatible
from sakura.selfplay import _visit_sample, handicap_points, sample_game_settings
from sakura.sgf import to_sgf


def idx(n, x, y):
    return y * n + x


def test_single_suicide_always_illegal():
    n = 5
    stones = [idx(n, 1, 0), idx(n, 0, 1), idx(n, 2, 1), idx(n, 1, 2)]
    b = GoBoard(n, player=WHITE, multi_stone_suicide=True)
    for p in stones:
        b.black |= 1 << p
    assert b.play(idx(n, 1, 1)) is None


def test_multi_stone_suicide_toggle():
    n = 5
    black = [(0, 1), (1, 0), (2, 0), (3, 1), (2, 2), (0, 2), (1, 3)]
    white = [(1, 1), (2, 1)]
    move = idx(n, 1, 2)
    b = GoBoard(n, player=WHITE, multi_stone_suicide=False)
    for x, y in black:
        b.black |= 1 << idx(n, x, y)
    for x, y in white:
        b.white |= 1 << idx(n, x, y)
    assert b.play(move) is None
    b2 = GoBoard(n, player=WHITE, multi_stone_suicide=True)
    for x, y in black:
        b2.black |= 1 << idx(n, x, y)
    for x, y in white:
        b2.white |= 1 << idx(n, x, y)
    nb = b2.play(move)
    assert nb is not None
    assert nb.white == 0


def test_rule_globals():
    b = GoBoard(9, 13, ko_rule=2, multi_stone_suicide=True,
                scoring_rule=1, tax_rule=2, has_button=True, friendly_pass_ok=False)
    _, g = encode(b, 6.5)
    assert g.shape == (14,)
    assert g[4] == 0 and g[5] == 1
    assert g[6] == 1 and g[7] == 1
    assert g[8] == 13 / 19
    assert g[9] == 1 and g[11] == 1 and g[12] == 1 and g[13] == 0


def test_sgf_handicap():
    sgf = to_sgf(9, 9, 0.5, [40, 41, 30], [22, 58], 1, 0, 0, False,
                 False, True, 3.5, 2)
    assert "SZ[9]" in sgf
    assert "KM[0.5]" in sgf
    assert "HA[2]" in sgf and "AB[ec][eg]" in sgf
    assert ";W[" in sgf and "RE[B+3.5]" in sgf


def test_sample_settings_ranges():
    cfg = load_config()
    cfg["selfplay"]["board_sizes"] = {"13x9": 0.5, "9x13": 0.5}
    cfg["selfplay"]["handicap_prob"] = 1.0
    cfg["selfplay"]["handicap_max"] = 2
    rng = np.random.default_rng(0)
    for _ in range(20):
        gs = sample_game_settings(cfg, rng)
        assert {gs["w"], gs["h"]} == {9, 13}
        assert gs["handicap"] == 2
        assert gs["komi"] == 0.5
        assert gs["handicap_mode"] == "stones"
        assert len(gs["black_setup"]) == 2
        assert gs["ko_rule"] in (0, 1, 2)
        assert gs["scoring_rule"] in (0, 1)


def test_handicap_points_3_3_and_weak_search():
    pts = handicap_points(19, 19, 9)
    assert len(set(pts)) == 9
    assert all(p // 19 in (2, 9, 16) for p in pts)
    assert all(p % 19 in (2, 9, 16) for p in pts)
    cfg = load_config()
    cfg["selfplay"].update(handicap_prob=1.0, handicap_max=9,
                           handicap_mode="stones",
                           handicap_search_min=0.125, handicap_search_max=0.25)
    gs = sample_game_settings(cfg, np.random.default_rng(0))
    assert 2 <= gs["handicap"] <= 9
    assert len(gs["black_setup"]) == gs["handicap"]
    assert 0.125 <= gs["weak_search"] <= 0.25


def test_visit_sampling_bias_low():
    rng = np.random.default_rng(0)
    sc = {"visit_center": 350, "visit_radius": 250, "visit_decay": 2.0}
    vals = np.array([_visit_sample(sc, rng) for _ in range(5000)])
    assert vals.min() >= 100 and vals.max() <= 600
    assert vals.mean() < 350  # decay > 1 favors fewer visits
    assert (vals < 250).mean() > 0.45


def test_setup_game_and_score():
    g = Game(9, 9, komi=0.5, max_moves=162, ko_rule=1)
    g.setup(handicap_points(9, 9, 2), WHITE)
    assert g.board.player == WHITE
    assert len(g.moves) == 0
    diff, own = g.score()
    assert own.shape == (81,)
    assert abs(diff) < 200


def test_global_padding_checkpoint():
    cfg = load_config()
    cfg["net"].update(blocks=1, channels=8, pool_channels=4, head_channels=4,
                      value_channels=4, groups=4, gp_blocks=[0])
    model = build_net(cfg)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    state["scalar_fc.weight"] = torch.randn(8, 8)
    state["scalar_fc.bias"] = torch.randn(8)
    load_state_compatible(model, state)
    assert torch.allclose(model.scalar_fc.weight[:, :8], state["scalar_fc.weight"])
    assert model.scalar_fc.weight.shape == (8, 14)
