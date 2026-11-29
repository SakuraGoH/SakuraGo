"""Sakura search: PUCT + FPU reduction + forced playouts + target pruning.

This is a Python implementation of the KataGo-style search core, extended with
top-K prior expansion (bounds the branching factor for cheap Python selection)
and optional RAVE-style AMAF credits (``rave_k > 0``).
"""
from __future__ import annotations

import math
from typing import Protocol

import numpy as np

from .features import encode
from .go import BLACK, POLICY_PASS, GoBoard, move_to_policy, policy_to_move


class Evaluator(Protocol):
    def eval(self, feat: np.ndarray, glob: np.ndarray) -> tuple[np.ndarray, float]: ...


def terminal_value(board: GoBoard, komi: float) -> float:
    diff, _ = board.score(komi)
    if diff == 0:
        return 0.0
    v = 1.0 if diff > 0 else -1.0
    return v if board.player == BLACK else -v


class Node:
    __slots__ = (
        "board", "prior", "n", "w", "children", "moves", "priors",
        "cn", "cw", "expanded", "terminal", "term_value", "raw_policy",
        "noise_applied",
    )

    def __init__(self, board: GoBoard, prior: float = 0.0):
        self.board = board
        self.prior = prior
        self.n = 0
        self.w = 0.0
        self.children: list[Node | None] = []
        self.moves = np.empty(0, dtype=np.int16)
        self.priors = np.empty(0, dtype=np.float32)
        self.cn = np.empty(0, dtype=np.int32)
        self.cw = np.empty(0, dtype=np.float32)
        self.expanded = False
        self.terminal = False
        self.term_value = 0.0
        self.raw_policy: np.ndarray | None = None
        self.noise_applied = False

    @property
    def q(self) -> float:
        return self.w / self.n if self.n else 0.0


class Search:
    def __init__(self, evaluator: Evaluator, cfg: dict, rng: np.random.Generator | None = None):
        self.ev = evaluator
        self.cfg = cfg
        self.s = cfg["search"]
        self.komi = float(cfg["board"]["komi"])
        self.input_size = int(cfg["net"]["input_size"])
        self.rng = rng or np.random.default_rng()

    # ------------------------------------------------------------- expansion
    def _expand(self, node: Node, is_root: bool) -> float:
        board = node.board
        if board.terminal:
            node.terminal = True
            node.expanded = True
            node.term_value = terminal_value(board, self.komi)
            return node.term_value

        feat, glob = encode(board, self.komi, self.input_size)
        logits, value = self.ev.eval(feat, glob)
        logits = np.asarray(logits, dtype=np.float32)

        legal = np.zeros(362, dtype=bool)
        mask = board.legal_mask()
        while mask:
            bit = mask & -mask
            legal[move_to_policy(bit.bit_length() - 1, board.w, board.area)] = True
            mask &= ~bit
        min_pass = int(self.s.get("min_pass_move", 0))
        pass_ok = board.can_pass() and board.move_count >= min_pass
        legal[POLICY_PASS] = pass_ok or legal[: board.area].sum() == 0

        logits = np.where(legal, logits, -1e9)
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        node.raw_policy = probs

        k = int(self.s["root_top_k"] if is_root else self.s["top_k"])
        k = max(1, min(k, int(legal.sum())))
        if k < legal.sum():
            idx = np.argpartition(-probs, k - 1)[:k]
        else:
            idx = np.nonzero(legal)[0]
        idx = idx.astype(np.int32)
        # Always make pass available once a pass has already happened.
        if board.passes >= 1 and legal[POLICY_PASS] and POLICY_PASS not in idx:
            idx[-1] = POLICY_PASS
        idx = idx[np.argsort(-probs[idx])]
        p = probs[idx].astype(np.float32)
        p /= p.sum()

        node.moves = np.array([policy_to_move(int(i), board.w, board.area) for i in idx], dtype=np.int16)
        node.priors = p
        node.cn = np.zeros(len(idx), dtype=np.int32)
        node.cw = np.zeros(len(idx), dtype=np.float32)
        node.children = [None] * len(idx)
        node.expanded = True
        node.terminal = False
        return float(value)

    def _add_noise(self, node: Node, n_legal: int) -> None:
        if node.noise_applied:
            return
        w = float(self.s["dirichlet_weight"])
        alpha = max(0.005, 0.03 * 192.0 / max(1, n_legal))
        noise = self.rng.dirichlet(np.full(len(node.priors), alpha)).astype(np.float32)
        node.priors = (1.0 - w) * node.priors + w * noise
        node.priors /= node.priors.sum()
        node.noise_applied = True

    # -------------------------------------------------------------- selection
    def _select(self, node: Node, is_root: bool, forced: bool) -> int:
        c_puct = float(self.s["c_puct"])
        c_fpu = float(self.s["c_fpu"])
        if is_root and node.noise_applied:
            c_fpu = float(self.s.get("fpu_root_noise", 0.0))
        n = node.n
        sqrt_n = math.sqrt(max(n, 1))
        fpu = node.q - c_fpu * math.sqrt(float(node.priors[node.cn > 0].sum()))

        if forced and is_root and float(self.s.get("forced_k", 0)) > 0:
            k = float(self.s["forced_k"])
            best_i = -1
            best_p = -1.0
            for i in range(len(node.priors)):
                ni = int(node.cn[i])
                if ni == 0:
                    continue
                need = math.sqrt(k * float(node.priors[i]) * max(n, 1))
                if ni < need and float(node.priors[i]) > best_p:
                    best_p = float(node.priors[i])
                    best_i = i
            if best_i >= 0:
                return best_i

        best_i = 0
        best_score = -1e30
        priors = node.priors
        cn = node.cn
        cw = node.cw
        for i in range(len(priors)):
            ni = int(cn[i])
            if ni:
                q = float(cw[i]) / ni
            else:
                q = fpu
            score = q + c_puct * float(priors[i]) * sqrt_n / (1.0 + ni)
            if score > best_score:
                best_score = score
                best_i = i
        # Tree reuse can leave a pass child from a position where passing was
        # legal; never select it when the current position forbids passing.
        if (int(node.moves[best_i]) == node.board.pass_move
                and not node.board.can_pass()):
            best_i = -1
            best_score = -1e30
            for i in range(len(priors)):
                if int(node.moves[i]) == node.board.pass_move:
                    continue
                ni = int(cn[i])
                q = float(cw[i]) / ni if ni else fpu
                score = q + c_puct * float(priors[i]) * sqrt_n / (1.0 + ni)
                if score > best_score:
                    best_score = score
                    best_i = i
            if best_i < 0:
                return 0
        return best_i

    # --------------------------------------------------------------- playout
    def _playout(self, root: Node, forced: bool) -> None:
        node = root
        path: list[tuple[Node, int]] = []
        while True:
            if node.terminal:
                v = node.term_value
                break
            if not node.expanded:
                v = self._expand(node, node is root)
                node.n = 1
                node.w = v
                break
            i = self._select(node, node is root, forced)
            child = node.children[i]
            if child is None:
                move = int(node.moves[i])
                nb = node.board.play(move)
                if nb is None:
                    raise RuntimeError(
                        f"illegal tree move {move} on {node.board.w}x{node.board.h} "
                        f"player={node.board.player} ko={node.board.ko} "
                        f"scoring={node.board.scoring_rule} tax={node.board.tax_rule} "
                        f"multi={node.board.multi_stone_suicide} button={node.board.has_button} "
                        f"friendly={node.board.friendly_pass_ok} passes={node.board.passes}\n"
                        + node.board.ascii()
                    )
                child = Node(nb, float(node.priors[i]))
                node.children[i] = child
                path.append((node, i))
                if child.board.terminal:
                    child.terminal = True
                    child.expanded = True
                    child.term_value = terminal_value(child.board, self.komi)
                    child.n = 1
                    child.w = child.term_value
                    v = child.term_value
                    break
                node = child
                continue
            path.append((node, i))
            node = child

        val = v
        for parent, idx in reversed(path):
            val = -val
            parent.cn[idx] += 1
            parent.cw[idx] += val
            parent.n += 1
            parent.w += val

    # ------------------------------------------------------------------- API
    def run(
        self,
        root: Node,
        visits: int,
        add_noise: bool = False,
        forced: bool = True,
    ) -> Node:
        if root.terminal:
            return root
        # Apply noise after the first expansion when requested.
        while root.n < visits:
            if not root.expanded:
                self._playout(root, forced)
                if add_noise and root.expanded and not root.terminal:
                    legal = root.board.legal_mask().bit_count() + 1
                    self._add_noise(root, legal)
            else:
                if add_noise and not root.noise_applied:
                    legal = root.board.legal_mask().bit_count() + 1
                    self._add_noise(root, legal)
                self._playout(root, forced)
        return root

    def evaluate_root(self, root: Node) -> Node:
        if not root.expanded and not root.terminal:
            self._playout(root, forced=False)
        return root

    def policy_target(self, root: Node, prune: bool | None = None) -> np.ndarray:
        """Return a dense [362] float32 target from root visit counts."""
        if prune is None:
            prune = bool(self.s.get("prune_targets", True))
        counts = root.cn.astype(np.float64).copy()
        if prune and len(counts):
            k = float(self.s.get("forced_k", 2.0))
            best = int(np.argmax(counts))
            total = max(root.n, 1)
            for i in range(len(counts)):
                if i == best:
                    continue
                nf = math.sqrt(max(0.0, k * float(root.priors[i]) * total))
                # Subtract only the forced excess, keep at least one natural visit.
                excess = max(0.0, counts[i] - 1.0)
                counts[i] -= min(excess, nf)
            counts[counts <= 0.5] = 0.0
        s = counts.sum()
        target = np.zeros(362, dtype=np.float32)
        if s <= 0:
            target[int(np.argmax(root.priors))] = 1.0
            return target
        for i, m in enumerate(root.moves):
            if counts[i] > 0:
                target[move_to_policy(int(m), root.board.w, root.board.area)] = float(counts[i] / s)
        return target

    def select_move(self, root: Node, temperature: float) -> int:
        counts = root.cn.astype(np.float64)
        if counts.sum() <= 0:
            probs = root.priors.astype(np.float64)
        elif temperature <= 0.02:
            return int(root.moves[int(np.argmax(counts))])
        else:
            probs = counts ** (1.0 / max(temperature, 1e-3))
        probs = np.asarray(probs, dtype=np.float64)
        probs = np.clip(probs, 0.0, None)
        total = probs.sum()
        if not np.isfinite(total) or total <= 0:
            probs = np.ones_like(probs)
            total = probs.sum()
        probs /= total
        return int(root.moves[self.rng.choice(len(probs), p=probs)])

    def sample_raw_policy(self, root: Node, temperature: float = 1.0) -> int:
        if root.raw_policy is None:
            self.evaluate_root(root)
        probs = root.raw_policy.astype(np.float64)
        if temperature != 1.0:
            probs = probs ** (1.0 / max(temperature, 1e-3))
        probs /= probs.sum()
        pid = int(self.rng.choice(len(probs), p=probs))
        return policy_to_move(pid, root.board.w, root.board.area)

    @staticmethod
    def reuse_child(root: Node, move: int) -> Node | None:
        if not root.expanded or len(root.moves) == 0:
            return None
        hits = np.nonzero(root.moves == move)[0]
        if not len(hits):
            return None
        return root.children[int(hits[0])]
