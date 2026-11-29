"""Fast bitboard Go rules for SakuraGo, with rectangular boards.

Board points are indexed ``y * w + x`` with bit ``i`` representing point ``i``.
Moves are ``0 .. w*h-1``; the pass move is ``w*h``.

Rules are configurable to mirror KataGo's rules space:
  ko: SIMPLE / POSITIONAL / SITUATIONAL
  scoring: AREA / TERRITORY
  tax: NONE / SEKI / ALL (SEKI is accepted but currently scored as NONE)
  multi-stone suicide legal? single-stone suicide is always illegal
  button go (0.5 for first pass in area scoring, does not end the game)
  friendlyPassOk (approx: if false, pass is illegal while any group is in atari)
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

BLACK = 0
WHITE = 1

KO_SIMPLE = 0
KO_POSITIONAL = 1
KO_SITUATIONAL = 2

SCORE_AREA = 0
SCORE_TERRITORY = 1

TAX_NONE = 0
TAX_SEKI = 1
TAX_ALL = 2

# The neural net always uses a 19x19 policy map plus a pass slot at 361.
POLICY_SIZE = 362
POLICY_PASS = 361


def move_to_policy(move: int, w: int, area: int) -> int:
    if move >= area:
        return POLICY_PASS
    return (move // w) * 19 + (move % w)


def policy_to_move(pid: int, w: int, area: int) -> int:
    if pid >= 361:
        return area
    return (pid // 19) * w + (pid % 19)


class Geometry:
    __slots__ = ("w", "h", "area", "full", "left", "right")

    def __init__(self, w: int, h: int):
        self.w = w
        self.h = h
        self.area = w * h
        self.full = (1 << self.area) - 1
        left = 0
        right = 0
        for y in range(h):
            left |= 1 << (y * w)
            right |= 1 << (y * w + w - 1)
        self.left = left
        self.right = right

    def neighbors(self, bits: int) -> int:
        return (
            ((bits & ~self.left) >> 1)
            | ((bits & ~self.right) << 1)
            | (bits >> self.w)
            | ((bits << self.w) & self.full)
        )


@lru_cache(maxsize=128)
def geometry(w: int, h: int) -> Geometry:
    return Geometry(w, h)


def bits_to_np(bits: int, w: int, h: int) -> np.ndarray:
    if bits == 0:
        return np.zeros((h, w), dtype=np.uint8)
    nbytes = (w * h + 7) // 8
    buf = bits.to_bytes(nbytes, "little")
    arr = np.unpackbits(np.frombuffer(buf, dtype=np.uint8), bitorder="little")[: w * h]
    return arr.reshape(h, w).copy()


class GoBoard:
    __slots__ = (
        "w", "h", "geo", "black", "white", "player", "ko", "passes",
        "move_count", "last_moves", "max_moves", "ko_rule",
        "multi_stone_suicide", "scoring_rule", "tax_rule", "has_button",
        "friendly_pass_ok", "button_used", "button_owner",
        "prisoners_black", "prisoners_white",
    )

    def __init__(self, w: int, h: int | None = None, player: int = BLACK,
                 max_moves: int | None = None, ko_rule: int = 0,
                 multi_stone_suicide: bool = False, scoring_rule: int = 0,
                 tax_rule: int = 0, has_button: bool = False,
                 friendly_pass_ok: bool = True):
        h = w if h is None else h
        if w < 2 or h < 2:
            raise ValueError("board dimensions must be >= 2")
        self.w = w
        self.h = h
        self.geo = geometry(w, h)
        self.black = 0
        self.white = 0
        self.player = player
        self.ko = -1
        self.passes = 0
        self.move_count = 0
        self.last_moves: tuple[int, ...] = ()
        self.max_moves = max_moves if max_moves is not None else 2 * w * h
        self.ko_rule = ko_rule
        self.multi_stone_suicide = multi_stone_suicide
        self.scoring_rule = scoring_rule
        self.tax_rule = tax_rule
        self.has_button = has_button
        self.friendly_pass_ok = friendly_pass_ok
        self.button_used = False
        self.button_owner = -1
        self.prisoners_black = 0
        self.prisoners_white = 0

    @property
    def n(self) -> int:
        return self.w

    @property
    def area(self) -> int:
        return self.geo.area

    @property
    def pass_move(self) -> int:
        return self.geo.area

    @property
    def terminal(self) -> bool:
        return self.passes >= 2 or self.move_count >= self.max_moves

    def own_opp(self) -> tuple[int, int]:
        if self.player == BLACK:
            return self.black, self.white
        return self.white, self.black

    def group_and_liberties(self, own: int, opp: int, start: int) -> tuple[int, int]:
        group = 1 << start
        frontier = group
        nbr = self.geo.neighbors
        while True:
            new = nbr(frontier) & own & ~group
            if not new:
                break
            group |= new
            frontier = new
        libs = nbr(group) & ~(own | opp) & self.geo.full
        return group, libs

    def _any_atari(self) -> bool:
        for stones, other in ((self.black, self.white), (self.white, self.black)):
            rem = stones
            while rem:
                s = rem & -rem
                grp, libs = self.group_and_liberties(stones, other, s.bit_length() - 1)
                if libs.bit_count() == 1:
                    return True
                rem &= ~grp
        return False

    def can_pass(self) -> bool:
        if self.friendly_pass_ok:
            return True
        if (self.black | self.white) == self.geo.full:
            return True
        if self.legal_mask() == 0:
            return True
        return not self._any_atari()

    def _copy(self) -> "GoBoard":
        b = GoBoard.__new__(GoBoard)
        b.w = self.w
        b.h = self.h
        b.geo = self.geo
        b.black = self.black
        b.white = self.white
        b.player = self.player
        b.ko = self.ko
        b.passes = self.passes
        b.move_count = self.move_count
        b.last_moves = self.last_moves
        b.max_moves = self.max_moves
        b.ko_rule = self.ko_rule
        b.multi_stone_suicide = self.multi_stone_suicide
        b.scoring_rule = self.scoring_rule
        b.tax_rule = self.tax_rule
        b.has_button = self.has_button
        b.friendly_pass_ok = self.friendly_pass_ok
        b.button_used = self.button_used
        b.button_owner = self.button_owner
        b.prisoners_black = self.prisoners_black
        b.prisoners_white = self.prisoners_white
        return b

    def play(self, move: int) -> "GoBoard | None":
        if move == self.pass_move:
            if not self.can_pass():
                return None
            b = self._copy()
            b.player = 1 - self.player
            b.ko = -1
            b.move_count += 1
            if self.has_button and self.scoring_rule == SCORE_AREA and not self.button_used:
                b.button_used = True
                b.button_owner = self.player
                b.passes = 0
            else:
                b.passes = self.passes + 1
            b.last_moves = (self.last_moves + (move,))[-8:]
            return b

        if move < 0 or move >= self.area:
            return None
        bit = 1 << move
        if (self.black | self.white) & bit:
            return None
        if move == self.ko:
            return None

        own, opp = (self.black, self.white) if self.player == BLACK else (self.white, self.black)
        captured = 0
        rem = self.geo.neighbors(bit) & opp
        own_with = own | bit
        while rem:
            s = rem & -rem
            grp, libs = self.group_and_liberties(opp, own_with, s.bit_length() - 1)
            if not libs:
                captured |= grp
            rem &= ~grp

        new_own = own | bit
        new_opp = opp & ~captured
        grp, libs = self.group_and_liberties(new_own, new_opp, move)
        self_prisoners = 0
        if not libs and not captured:
            # Single-stone suicide is always illegal; multi-stone is optional.
            if grp.bit_count() <= 1 or not self.multi_stone_suicide:
                return None
            self_prisoners = grp.bit_count()
            new_own &= ~grp

        ko = -1
        if captured and captured.bit_count() == 1 and grp == bit and libs.bit_count() == 1:
            ko = captured.bit_length() - 1

        nb = self._copy()
        if self.player == BLACK:
            nb.black, nb.white = new_own, new_opp
            nb.prisoners_black += captured.bit_count()
            nb.prisoners_white += self_prisoners
        else:
            nb.black, nb.white = new_opp, new_own
            nb.prisoners_white += captured.bit_count()
            nb.prisoners_black += self_prisoners
        nb.player = 1 - self.player
        nb.ko = ko
        nb.passes = 0
        nb.move_count += 1
        nb.last_moves = (self.last_moves + (move,))[-8:]
        return nb

    def legal_mask(self) -> int:
        empties = self.geo.full & ~(self.black | self.white)
        if self.ko >= 0:
            empties &= ~(1 << self.ko)
        safe = empties & self.geo.neighbors(empties)
        mask = safe
        unsafe = empties & ~safe
        while unsafe:
            bit = unsafe & -unsafe
            if self.play(bit.bit_length() - 1) is not None:
                mask |= bit
            unsafe &= ~bit
        return mask

    def legal_moves(self) -> list[int]:
        mask = self.legal_mask()
        out = []
        while mask:
            bit = mask & -mask
            out.append(bit.bit_length() - 1)
            mask &= ~bit
        if self.can_pass():
            out.append(self.pass_move)
        return out

    def is_legal(self, move: int) -> bool:
        if move == self.pass_move:
            return self.can_pass()
        if move < 0 or move >= self.area:
            return False
        return bool((self.legal_mask() >> move) & 1)

    def score(self, komi: float = 7.5) -> tuple[float, np.ndarray]:
        """Return score from Black's perspective and a flat ownership array."""
        b, w = self.black, self.white
        full = self.geo.full
        nbr = self.geo.neighbors
        empties = full & ~(b | w)
        terr_b = terr_w = 0
        own_regions = 0
        while empties:
            seed = empties & -empties
            region = seed
            frontier = seed
            while True:
                new = nbr(frontier) & empties & ~region
                if not new:
                    break
                region |= new
                frontier = new
            border = nbr(region) & (b | w)
            if border and not (border & b and border & w):
                if border & b:
                    terr_b += region.bit_count()
                    own_regions |= region
                else:
                    terr_w += region.bit_count()
                    own_regions |= region
            empties &= ~region

        if self.scoring_rule == SCORE_AREA:
            black_score = float(b.bit_count() + terr_b)
            white_score = float(w.bit_count() + terr_w)
        else:
            black_score = float(terr_b + self.prisoners_black)
            white_score = float(terr_w + self.prisoners_white)

        if self.tax_rule == TAX_ALL:
            tax_b = tax_w = 0
            for stones, other, owner in ((b, w, 0), (w, b, 1)):
                rem = stones
                while rem:
                    s = rem & -rem
                    grp, _ = self.group_and_liberties(stones, other, s.bit_length() - 1)
                    if owner == 0:
                        tax_b += 2
                    else:
                        tax_w += 2
                    rem &= ~grp
            black_score -= tax_b
            white_score -= tax_w

        if self.has_button and self.scoring_rule == SCORE_AREA and self.button_owner == 0:
            black_score += 0.5
        elif self.has_button and self.scoring_rule == SCORE_AREA and self.button_owner == 1:
            white_score += 0.5

        diff = black_score - white_score - float(komi)
        own = np.zeros(self.area, dtype=np.int8)
        for i in range(self.area):
            if (b >> i) & 1:
                own[i] = 1
            elif (w >> i) & 1:
                own[i] = -1
            elif (own_regions >> i) & 1:
                # Determine region owner by checking colour border is expensive;
                # recompute below via ownership pass.
                pass
        # ownership of empty territory
        empties = full & ~(b | w)
        while empties:
            seed = empties & -empties
            region = seed
            frontier = seed
            while True:
                new = nbr(frontier) & empties & ~region
                if not new:
                    break
                region |= new
                frontier = new
            border = nbr(region) & (b | w)
            if border and not (border & b and border & w):
                val = 1 if (border & b) else -1
                rem = region
                while rem:
                    bit = rem & -rem
                    own[bit.bit_length() - 1] = val
                    rem &= ~bit
            empties &= ~region
        return diff, own

    def ascii(self) -> str:
        rows = []
        for y in range(self.h):
            row = []
            for x in range(self.w):
                i = y * self.w + x
                bit = 1 << i
                if self.black & bit:
                    row.append("X")
                elif self.white & bit:
                    row.append("O")
                elif self.ko == i:
                    row.append("k")
                else:
                    row.append(".")
            rows.append("".join(row))
        return "\n".join(rows)


class Game:
    __slots__ = ("board", "komi", "positions", "moves", "w", "h", "ko_rule",
                 "scoring_rule", "tax_rule", "multi_stone_suicide", "has_button",
                 "friendly_pass_ok", "black_setup")

    def __init__(self, w: int, h: int | None = None, komi: float = 7.5,
                 max_moves: int | None = None, ko_rule: int = 0,
                 multi_stone_suicide: bool = False, scoring_rule: int = 0,
                 tax_rule: int = 0, has_button: bool = False,
                 friendly_pass_ok: bool = True):
        h = w if h is None else h
        self.w, self.h = w, h
        self.komi = komi
        self.ko_rule = ko_rule
        self.scoring_rule = scoring_rule
        self.tax_rule = tax_rule
        self.multi_stone_suicide = multi_stone_suicide
        self.has_button = has_button
        self.friendly_pass_ok = friendly_pass_ok
        self.black_setup: tuple[int, ...] = ()
        self.board = GoBoard(w, h, max_moves=max_moves, ko_rule=ko_rule,
                             multi_stone_suicide=multi_stone_suicide,
                             scoring_rule=scoring_rule, tax_rule=tax_rule,
                             has_button=has_button, friendly_pass_ok=friendly_pass_ok)
        self.positions = {self._key(self.board)}
        self.moves: list[int] = []

    def _key(self, b: GoBoard):
        if self.ko_rule == KO_SITUATIONAL:
            return (b.black, b.white, b.player)
        return (b.black, b.white)

    def setup(self, black_points: list[int], player: int = WHITE) -> None:
        b = GoBoard(self.w, self.h, player=player, max_moves=self.board.max_moves,
                    ko_rule=self.ko_rule, multi_stone_suicide=self.multi_stone_suicide,
                    scoring_rule=self.scoring_rule, tax_rule=self.tax_rule,
                    has_button=self.has_button, friendly_pass_ok=self.friendly_pass_ok)
        for p in black_points:
            b.black |= 1 << p
        self.board = b
        self.moves = []
        self.black_setup = tuple(black_points)
        self.positions = {self._key(b)}

    def handicap_pass(self) -> bool:
        """Virtual pass by White during free-handicap placement.

        It hands the turn back to Black without ending the game, without
        triggering button, and without counting toward the two-pass terminal.
        """
        if self.board.player != WHITE:
            return False
        b = self.board._copy()
        b.player = BLACK
        b.ko = -1
        b.passes = 0
        b.move_count += 1
        b.last_moves = (b.last_moves + (b.pass_move,))[-8:]
        self.board = b
        self.moves.append(b.pass_move)
        return True

    def play(self, move: int) -> bool:
        nb = self.board.play(move)
        if nb is None:
            return False
        key = self._key(nb)
        if self.ko_rule != KO_SIMPLE and move != self.board.pass_move and key in self.positions:
            return False
        self.positions.add(key)
        self.board = nb
        self.moves.append(move)
        return True

    def legal_moves(self) -> list[int]:
        out = []
        for m in self.board.legal_moves():
            nb = self.board.play(m)
            if nb is None:
                continue
            if self.ko_rule != KO_SIMPLE and m != self.board.pass_move and self._key(nb) in self.positions:
                continue
            out.append(m)
        return out

    def score(self) -> tuple[float, np.ndarray]:
        return self.board.score(self.komi)
