import numpy as np

from sakura.features import encode
from sakura.go import BLACK, WHITE, Game, GoBoard, SCORE_AREA, SCORE_TERRITORY, TAX_ALL
from sakura.sgf import to_sgf
from sakura.sgf_io import validate_sgf


def idx(w, x, y):
    return y * w + x


def test_rectangular_board():
    b = GoBoard(9, 13)
    assert b.area == 117
    assert b.ascii().count("\n") == 12
    b2 = b.play(idx(9, 3, 4))
    assert b2 is not None
    _, own = b2.score(7.5)
    assert own.shape == (117,)
    f, g = encode(b2, 7.5)
    assert f.shape == (15, 19, 19)
    assert g.shape == (14,)
    assert g[1] == 9 / 19 and g[8] == 13 / 19


def test_free_handicap_virtual_passes():
    g = Game(9, 9, komi=0.5, has_button=True, friendly_pass_ok=False)
    assert g.board.player == BLACK
    assert g.play(idx(9, 2, 2))
    assert g.handicap_pass()
    assert g.board.player == BLACK
    assert not g.board.button_used
    assert g.board.passes == 0
    assert g.play(idx(9, 6, 6))
    assert g.board.player == WHITE
    assert g.board.passes == 0
    diff, _ = g.score()
    sgf = to_sgf(9, 9, 0.5, g.moves, [], 0, 0, 0, False, True, False, diff, 2, True)
    assert "HA[2]" in sgf
    assert "AB" not in sgf
    assert "freeHandicap=pass" in sgf
    ok, msg = validate_sgf(sgf)
    assert ok, msg


def test_rectangular_sgf_roundtrip():
    g = Game(9, 13, komi=7.5, max_moves=234)
    for m in (idx(9, 2, 2), idx(9, 3, 3), idx(9, 4, 4)):
        assert g.play(m)
    diff, _ = g.score()
    sgf = to_sgf(9, 13, 7.5, g.moves, [], 0, 0, 0, False, False, True, diff, 0)
    assert "SZ[9:13]" in sgf
    ok, msg = validate_sgf(sgf)
    assert ok, msg


def test_button_go():
    b = GoBoard(9, 9, has_button=True, scoring_rule=SCORE_AREA)
    b1 = b.play(b.pass_move)
    assert b1.button_used
    assert b1.button_owner == BLACK
    assert b1.passes == 0
    b2 = b1.play(b1.pass_move)
    assert b2.passes == 1
    b3 = b2.play(b2.pass_move)
    assert b3.terminal
    diff, _ = b3.score(7.5)
    assert abs(diff - (-7.0)) < 1e-9


def test_friendly_pass_restriction():
    b = GoBoard(9, 9, player=BLACK, friendly_pass_ok=False)
    b.black |= 1 << idx(9, 4, 4)
    for x, y in ((3, 4), (4, 3), (4, 5)):
        b.white |= 1 << idx(9, x, y)
    assert b.play(b.pass_move) is None
    b.friendly_pass_ok = True
    assert b.play(b.pass_move) is not None


def test_territory_scoring():
    b = GoBoard(9, 9, scoring_rule=SCORE_TERRITORY)
    b.black |= 1 << idx(9, 0, 0)
    diff, _ = b.score(0.0)
    assert diff == 80.0
    b.scoring_rule = SCORE_AREA
    diff_area, _ = b.score(0.0)
    assert diff_area == 81.0


def test_prisoners_and_capture():
    b = GoBoard(5, 5)
    for x, y in ((0, 1), (1, 0), (2, 1)):
        b.black |= 1 << idx(5, x, y)
    b.white |= 1 << idx(5, 1, 1)
    nb = b.play(idx(5, 1, 2))
    assert nb is not None
    assert nb.white == 0
    assert nb.prisoners_black == 1


def test_tax_all():
    b = GoBoard(9, 9, scoring_rule=SCORE_AREA, tax_rule=TAX_ALL)
    b.black |= 1 << idx(9, 0, 0)
    diff, _ = b.score(0.0)
    # one black group is taxed 2 points; all empty points are black territory
    assert diff == 79.0
