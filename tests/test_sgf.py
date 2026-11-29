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
