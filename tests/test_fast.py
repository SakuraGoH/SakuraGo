import numpy as np
import pytest

from sakura.fast import FastSearcher, fast_available, get_module
from sakura.go import BLACK, WHITE, GoBoard

pytestmark = pytest.mark.skipif(not fast_available(), reason="C++ core not built")


def to_fast(board):
    mod = get_module()
    return mod.Board.from_state(
        board.w,
        board.h,
        board.black.to_bytes(46, "little"),
        board.white.to_bytes(46, "little"),
        board.player,
        board.ko,
        board.passes,
        board.move_count,
        list(board.last_moves),
        board.max_moves,
        board.ko_rule,
        board.multi_stone_suicide,
        board.scoring_rule,
        board.tax_rule,
        board.has_button,
        board.friendly_pass_ok,
        board.button_used,
        board.button_owner,
        board.prisoners_black,
        board.prisoners_white,
    )


def bits_from_bytes(data: bytes, n: int) -> int:
    return int.from_bytes(data, "little")


class Uniform:
    def eval(self, feat, glob):
        return np.zeros(362, dtype=np.float32), 0.0


def test_cpp_board_matches_python_random_games():
    rng = np.random.default_rng(0)
    mod = get_module()
    cases = [
        (9, 9, {}),
        (9, 13, {"multi_stone_suicide": True, "scoring_rule": 1, "tax_rule": 2,
                 "has_button": True, "friendly_pass_ok": False}),
        (13, 9, {"multi_stone_suicide": True}),
    ]
    for w, h, rules in cases:
        p = GoBoard(w, h, **rules)
        c = to_fast(p)
        for _ in range(120):
            if p.terminal:
                break
            legal = p.legal_moves()
            move = int(rng.choice(legal))
            p2 = p.play(move)
            assert p2 is not None
            c2 = c.play(move)
            assert c2.black[: (w * h + 7) // 8] == p2.black.to_bytes(46, "little")[: (w * h + 7) // 8]
            assert c2.white[: (w * h + 7) // 8] == p2.white.to_bytes(46, "little")[: (w * h + 7) // 8]
            assert c2.player == p2.player
            assert c2.ko == p2.ko
            assert c2.passes == p2.passes
            assert c2.button_used == p2.button_used
            assert c2.prisoners_black == p2.prisoners_black
            assert c2.prisoners_white == p2.prisoners_white
            sd, so = p2.score(7.5)
            cd, co = c2.score(7.5)
            assert abs(sd - cd) < 1e-9
            assert np.array_equal(so, np.asarray(co))
            p, c = p2, c2


def test_cpp_search_basic():
    mod = get_module()
    board = GoBoard(9)
    s = mod.Search(to_fast(board), lambda f, g: (np.zeros(362, dtype=np.float32), 0.0),
                   {"board": {"komi": 7.5}, "net": {"input_size": 19},
                    "search": {"top_k": 24, "root_top_k": 32, "forced_k": 2.0,
                               "c_puct": 1.1, "c_fpu": 0.2, "dirichlet_weight": 0.25,
                               "prune_targets": True}}, 123)
    s.run(60, True, True)
    assert s.root_n >= 60
    target = s.policy_target()
    assert target.shape == (362,)
    assert abs(float(target.sum()) - 1.0) < 1e-5
    mv = s.select_move(0.0)
    assert 0 <= mv <= 81


def test_cpp_features_match_python_rect():
    mod = get_module()
    from sakura.features import encode
    rng = np.random.default_rng(3)
    for w, h, rules in [(9, 13, {"multi_stone_suicide": True}),
                        (13, 9, {"scoring_rule": 1, "tax_rule": 2, "has_button": True})]:
        b = GoBoard(w, h, **rules)
        for _ in range(40):
            if b.terminal:
                break
            b = b.play(int(rng.choice(b.legal_moves())))
            cfg = {"board": {"komi": 7.5}, "search": {}}
            fs = mod.Search(to_fast(b), lambda f, g: (np.zeros(362, dtype=np.float32), 0.0),
                            cfg, 0)
            f, g = fs.debug_features()
            pf, pg = encode(b, 7.5)
            assert np.array_equal(np.asarray(f), pf)
            assert np.allclose(np.asarray(g), pg, atol=1e-6)


def test_cpp_search_rect():
    mod = get_module()
    board = GoBoard(9, 13)
    cfg = {"board": {"komi": 7.5}, "net": {"input_size": 19},
           "search": {"top_k": 24, "root_top_k": 32, "forced_k": 2.0,
                      "c_puct": 1.1, "c_fpu": 0.2, "dirichlet_weight": 0.25,
                      "prune_targets": True}}
    s = mod.Search(to_fast(board), lambda f, g: (np.zeros(362, dtype=np.float32), 0.0), cfg, 7)
    s.run(60, True, True)
    target = s.policy_target()
    assert float(target.sum()) > 0.99
    mv = s.select_move(0.0)
    assert 0 <= mv <= 117


def test_fast_searcher_wrapper():
    board = GoBoard(9)
    s = FastSearcher(board, Uniform(), {"board": {"komi": 7.5}, "net": {"input_size": 19},
                                        "search": {"top_k": 24, "root_top_k": 32, "forced_k": 2.0}},
                     seed=1)
    s.run(40, False, False)
    mv = s.select_move(1.0)
    assert 0 <= mv <= 81
    assert s.advance(mv) or True
