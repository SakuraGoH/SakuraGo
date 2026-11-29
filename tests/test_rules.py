import numpy as np

from sakura.go import BLACK, WHITE, GoBoard, Game
from sakura.features import N_PLANES, encode


def board(n, black=(), white=(), player=BLACK):
    b = GoBoard(n)
    for p in black:
        b.black |= 1 << p
    for p in white:
        b.white |= 1 << p
    b.player = player
    return b


def idx(n, x, y):
    return y * n + x


def test_capture_single_stone():
    n = 5
    b = board(n, black=[idx(n, 1, 0), idx(n, 0, 1), idx(n, 2, 1)], white=[idx(n, 1, 1)])
    b = b.play(idx(n, 1, 2))
    assert b is not None
    assert b.white == 0
    assert b.black & (1 << idx(n, 1, 1)) == 0


def test_ko():
    n = 5
    b = board(
        n,
        black=[idx(n, 1, 0), idx(n, 0, 1), idx(n, 1, 2)],
        white=[idx(n, 1, 1), idx(n, 2, 0), idx(n, 3, 1), idx(n, 2, 2)],
    )
    b2 = b.play(idx(n, 2, 1))
    assert b2 is not None
    assert b2.white & (1 << idx(n, 1, 1)) == 0
    assert b2.ko == idx(n, 1, 1)
    # immediate recapture is illegal
    assert b2.play(idx(n, 1, 1)) is None
    assert not b2.is_legal(idx(n, 1, 1))


def test_suicide_illegal():
    n = 5
    b = board(
        n,
        black=[idx(n, 0, 1), idx(n, 1, 0), idx(n, 2, 1), idx(n, 1, 2)],
        white=[],
        player=WHITE,
    )
    assert b.play(idx(n, 1, 1)) is None


def test_capture_not_suicide():
    n = 5
    b = board(
        n,
        black=[idx(n, 0, 1), idx(n, 1, 0), idx(n, 2, 1)],
        white=[idx(n, 1, 1)],
        player=BLACK,
    )
    b2 = b.play(idx(n, 1, 2))
    assert b2 is not None
    assert b2.white == 0


def test_legal_mask_counts():
    b = GoBoard(5)
    mask = b.legal_mask()
    assert mask.bit_count() == 25
    b2 = b.play(idx(5, 2, 2))
    assert b2.legal_mask().bit_count() == 24
    assert len(b2.legal_moves()) == 25  # 24 + pass


def test_pass_and_terminal():
    b = GoBoard(5)
    b = b.play(25)
    assert b.passes == 1 and not b.terminal
    b = b.play(25)
    assert b.passes == 2 and b.terminal


def test_score_empty_and_komi():
    b = GoBoard(5)
    diff, own = b.score(7.5)
    assert diff == -7.5
    assert own.shape == (25,)
    assert np.all(own == 0)


def test_score_neutral_and_owned_region():
    n = 5
    b = board(n, black=[idx(n, 0, 0)], white=[idx(n, 4, 4)])
    diff, own = b.score(0.0)
    assert diff == 0.0
    assert own[idx(n, 0, 0)] == 1
    assert own[idx(n, 4, 4)] == -1
    # a black-only board surrounds every empty point
    b2 = board(n, black=[idx(n, 2, 2)])
    diff2, own2 = b2.score(0.0)
    assert diff2 == 25.0
    assert np.all(own2 == 1)


def test_features_shape():
    b = GoBoard(19)
    b = b.play(idx(19, 3, 3))
    f, g = encode(b)
    assert f.shape == (N_PLANES, 19, 19)
    assert f.dtype == np.uint8
    assert f[0].sum() == 19 * 19
    assert f[1].sum() == 0
    assert f[2].sum() == 1
    assert g.shape == (14,)
    assert abs(float(g[0]) - 7.5 / 15.0) < 1e-6


def test_superko_game():
    g = Game(5)
    assert g.play(12)
    assert g.board.player == WHITE
    assert not g.play(12)  # occupied
    assert g.play(25)
    assert g.board.passes == 1
