from sakura.go import WHITE, Game
from sakura.sgf import to_sgf
from sakura.sgf_io import split_collection, validate_sgf


def test_sgf_roundtrip_replays():
    g = Game(9, 9, komi=6.5, max_moves=162, ko_rule=2, multi_stone_suicide=True)
    g.setup([22, 58], WHITE)
    for m in (40, 41, 30, 31, 49):
        assert g.play(m)
    diff, _ = g.score()
    sgf = to_sgf(9, 9, 6.5, g.moves, list(g.black_setup), 2, 0, 0, True,
                 False, True, diff, 2)
    ok, msg = validate_sgf(sgf)
    assert ok, msg
    trees = split_collection(sgf + "\n" + sgf)
    assert len(trees) == 2
    for tree in trees:
        ok, msg = validate_sgf(tree)
        assert ok, msg


def test_sgf_move_tags():
    moves = [40, 41, 30]
    meta = [
        {"bw": 52.5, "ww": 47.5, "v": 100, "n": 600, "w": 1.0, "sc": 1.5},
        {"bw": 48.0, "ww": 52.0, "v": 80, "n": 100, "w": 0.0, "sc": 1.5},
        {"bw": 50.0, "ww": 50.0, "v": 0, "n": 0, "w": 0.0, "sc": 1.5, "hp": True},
    ]
    sgf = to_sgf(9, 9, 7.5, moves, [], 0, 0, 0, False, False, True, 1.5, 0, False, meta)
    assert "RU[]" in sgf
    assert "C[BW=52.5;WW=47.5;SC=+1.5;V=100;N=600;W=1.00]" in sgf
    assert "HP=1" in sgf
