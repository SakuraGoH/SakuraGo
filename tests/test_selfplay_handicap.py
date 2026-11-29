import numpy as np

from sakura.config import load_config
from sakura.selfplay import play_selfplay_game
from sakura.sgf_io import validate_sgf


class _Uniform:
    def eval(self, f, g):
        return np.zeros(362, dtype=np.float32), 0.0


def test_fixed_handicap_selfplay_sgf():
    cfg = load_config("configs/smoke_9x9.yaml")
    cfg["net"].update(blocks=1, channels=8, pool_channels=4, head_channels=4,
                      value_channels=4, groups=4, gp_blocks=[0])
    cfg["search"].update(fast_cpp=False, visit_center=4, visit_radius=2, visit_decay=2.0, noise_prob=0.0,
                         top_k=12, root_top_k=16, min_pass_by_size={"9x9": 0})
    cfg["selfplay"].update(board_sizes={"9x9": 1.0}, handicap_prob=1.0,
                           handicap_max=2, handicap_mode="stones",
                           handicap_search_min=0.125, handicap_search_max=0.25,
                           shard_samples=1000)
    _data, stats, sgf = play_selfplay_game(_Uniform(), cfg, np.random.default_rng(0), 1)
    assert stats["handicap"] == 2
    assert "HA[2]" in sgf
    assert "AB[" in sgf
    assert "freeHandicap=pass" not in sgf
    assert "C[BW=" in sgf
    ok, msg = validate_sgf(sgf)
    assert ok, msg
