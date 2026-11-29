import numpy as np

from sakura.config import load_config
from sakura.go import GoBoard
from sakura.mcts import Node, Search


class UniformEvaluator:
    def __init__(self, value=0.0):
        self.value = value
        self.calls = 0

    def eval(self, feat, glob):
        self.calls += 1
        n = 362
        return np.zeros(n, dtype=np.float32), self.value


def cfg5():
    cfg = load_config()
    cfg["board"]["size"] = 5
    cfg["board"]["komi"] = 7.5
    cfg["search"].update(visit_center=60, visit_radius=20, visit_decay=2.0, top_k=64, root_top_k=64)
    cfg["net"]["input_size"] = 19
    return cfg


def test_search_visits_and_target():
    cfg = cfg5()
    ev = UniformEvaluator()
    s = Search(ev, cfg, np.random.default_rng(0))
    root = Node(GoBoard(5))
    s.run(root, visits=50, add_noise=False, forced=False)
    assert root.n >= 50
    assert root.expanded
    target = s.policy_target(root)
    assert target.shape == (362,)
    assert abs(float(target.sum()) - 1.0) < 1e-5
    assert target[25] >= 0
    mv = s.select_move(root, 0.0)
    assert 0 <= mv <= 25


def test_noise_changes_priors():
    cfg = cfg5()
    ev = UniformEvaluator()
    s = Search(ev, cfg, np.random.default_rng(0))
    root = Node(GoBoard(5))
    s.run(root, visits=30, add_noise=True, forced=True)
    assert root.noise_applied
    assert abs(float(root.priors.sum()) - 1.0) < 1e-5


def test_tree_reuse():
    cfg = cfg5()
    s = Search(UniformEvaluator(), cfg, np.random.default_rng(1))
    root = Node(GoBoard(5))
    s.run(root, visits=40, add_noise=False, forced=False)
    best = int(np.argmax(root.cn))
    move = int(root.moves[best])
    child = Search.reuse_child(root, move)
    assert child is not None
    assert child.board.move_count == 1
    assert child.board.player == 1
    # continue searching on the reused subtree
    s.run(child, visits=60, add_noise=False, forced=False)
    assert child.n >= 60


def test_terminal_node():
    cfg = cfg5()
    b = GoBoard(5)
    b = b.play(25)  # one pass
    root = Node(b)
    s = Search(UniformEvaluator(), cfg, np.random.default_rng(2))
    s.run(root, visits=30, add_noise=False, forced=False)
    # pass child should be terminal
    hits = np.nonzero(root.moves == 25)[0]
    assert len(hits) == 1
    child = root.children[int(hits[0])]
    if child is not None:
        assert child.board.terminal
