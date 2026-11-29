import numpy as np

from sakura.config import load_config
from sakura.selfplay import play_selfplay_game
from sakura.sgf_io import validate_sgf


class _Uniform:
    def eval(self, f, g):
        return np.zeros(362, dtype=np.float32), 0.0


def test_free_handicap_selfplay_sgf():
    cfg = load_config("configs/smoke_9x9.yaml")
    cfg["net"].update(blocks=1, channels=8, pool_channels=4, head_channels=4,
                      value_channels=4, groups=4, gp_blocks=[0])
    cfg["search"].update(fast_cpp=False, full_visits=4, quick_visits=2, full_prob=1.0,
                         top_k=12, root_top_k=16, min_pass_by_size={"9x9": 0})
    cfg["selfplay"].update(board_sizes={"9x9": 1.0}, handicap_prob=1.0,
                           handicap_max=2, handicap_mode="pass", shard_samples=1000)
    _data, stats, sgf = play_selfplay_game(_Uniform(), cfg, np.random.default_rng(0), 1)
    assert stats["handicap"] == 2
    assert "HA[2]" in sgf
    assert "AB[" not in sgf
    assert "freeHandicap=pass" in sgf
    ok, msg = validate_sgf(sgf)
    assert ok, msg
