"""SGF export for self-play games."""
from __future__ import annotations

from .go import BLACK, WHITE

KO_NAMES = {0: "simple", 1: "positional", 2: "situational"}
SCORE_NAMES = {0: "area", 1: "territory"}
TAX_NAMES = {0: "none", 1: "seki", 2: "all"}


def _coord(move: int, w: int, area: int) -> str:
    if move >= area:
        return ""
    return chr(ord("a") + move % w) + chr(ord("a") + move // w)


def to_sgf(w: int, h: int, komi: float, moves: list[int], black_setup: list[int],
           ko_rule: int, scoring_rule: int, tax_rule: int, multi_suicide: bool,
           has_button: bool, friendly_pass_ok: bool, diff: float, handicap: int,
           free_handicap: bool = False) -> str:
    sz = str(w) if w == h else f"{w}:{h}"
    parts = [
        "(;GM[1]FF[4]CA[UTF-8]AP[SakuraGo:0.1]",
        f"SZ[{sz}]KM[{komi:g}]RU[{'Chinese' if scoring_rule == 0 else 'Japanese'}]",
        "PB[Black]PW[White]",
    ]
    if handicap:
        parts.append(f"HA[{handicap}]")
        if not free_handicap:
            parts.append("AB" + "".join(f"[{_coord(p, w, w * h)}]" for p in black_setup))
    parts.append(
        f"C[ko={KO_NAMES.get(ko_rule, 'simple')};scoring={SCORE_NAMES.get(scoring_rule, 'area')};"
        f"tax={TAX_NAMES.get(tax_rule, 'none')};multiSuicide={int(multi_suicide)};"
        f"button={int(has_button)};friendlyPass={int(friendly_pass_ok)}"
        + (f";freeHandicap=pass;placements={handicap}" if free_handicap else "")
        + "]"
    )
    color = BLACK if (free_handicap or not handicap) else WHITE
    for m in moves:
        parts.append(f";{'B' if color == BLACK else 'W'}[{_coord(m, w, w * h)}]")
        color = 1 - color
    if diff > 0:
        parts.append(f"RE[B+{diff:.1f}]")
    elif diff < 0:
        parts.append(f"RE[W+{-diff:.1f}]")
    else:
        parts.append("RE[0]")
    parts.append(")")
    return "".join(parts)
