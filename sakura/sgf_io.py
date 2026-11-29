"""Minimal SGF reader/validator for SakuraGo self-play records."""
from __future__ import annotations

import re

from .go import BLACK, WHITE, Game

_KO = {"simple": 0, "positional": 1, "situational": 2}
_SCORE = {"area": 0, "territory": 1}
_TAX = {"none": 0, "seki": 1, "all": 2}


def split_collection(text: str) -> list[str]:
    """Split a concatenated SGF collection into individual game trees."""
    out: list[str] = []
    depth = 0
    start = None
    escaped = False
    for i, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "(":
            if depth == 0:
                start = i
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                out.append(text[start : i + 1])
                start = None
    return out


def parse_sgf(text: str) -> dict:
    def one(pat: str, default=None):
        m = re.search(pat, text)
        return m.group(1) if m else default

    sz = one(r"SZ\[([0-9:]+)\]", "19")
    if ":" in sz:
        ws, hs = sz.split(":")
        w, h = int(ws), int(hs)
    else:
        w = h = int(sz)
    komi = float(one(r"KM\[([0-9.]+)\]", "7.5"))
    ha = int(one(r"HA\[(\d+)\]", "0") or 0)
    ko = _KO.get(one(r"ko=([a-z]+)", "simple"), 0)
    scoring = _SCORE.get(one(r"scoring=([a-z]+)", "area"), 0)
    tax = _TAX.get(one(r"tax=([a-z]+)", "none"), 0)
    multi = bool(int(one(r"multiSuicide=([01])", "0") or 0))
    button = bool(int(one(r"button=([01])", "0") or 0))
    friendly = bool(int(one(r"friendlyPass=([01])", "1") or 0))
    setup = []
    m = re.search(r"AB((?:\[[a-z]{2}\])+)", text)
    if m:
        for s in re.findall(r"\[([a-z]{2})\]", m.group(1)):
            setup.append((ord(s[1]) - 97) * w + (ord(s[0]) - 97))
    moves = []
    for color, coord in re.findall(r";([BW])\[([a-z]{0,2})\]", text):
        if coord == "":
            moves.append((color, w * h))
        else:
            moves.append((color, (ord(coord[1]) - 97) * w + (ord(coord[0]) - 97)))
    result = one(r"RE\[([^\]]*)\]", "")
    free_handicap = bool(re.search(r"freeHandicap=pass", text))
    return {"w": w, "h": h, "komi": komi, "handicap": ha, "setup": setup,
            "moves": moves, "ko_rule": ko, "scoring_rule": scoring,
            "tax_rule": tax, "multi_stone_suicide": multi,
            "has_button": button, "friendly_pass_ok": friendly, "result": result,
            "free_handicap": free_handicap}


def validate_sgf(text: str) -> tuple[bool, str]:
    d = parse_sgf(text)
    g = Game(
        d["w"], d["h"], komi=d["komi"], max_moves=2 * d["w"] * d["h"],
        ko_rule=d["ko_rule"], multi_stone_suicide=d["multi_stone_suicide"],
        scoring_rule=d["scoring_rule"], tax_rule=d["tax_rule"],
        has_button=d["has_button"], friendly_pass_ok=d["friendly_pass_ok"],
    )
    if d["setup"]:
        g.setup(d["setup"], WHITE)
    placements = d["handicap"] if d.get("free_handicap") else 0
    for color, move in d["moves"]:
        if placements > 0 and color == "W" and move == g.board.pass_move:
            g.board.player = WHITE
            if not g.handicap_pass():
                return False, f"bad free-handicap pass at move {len(g.moves)}"
            continue
        g.board.player = BLACK if color == "B" else WHITE
        if not g.play(move):
            return False, f"illegal {color}[{move}] at move {len(g.moves)}"
        if placements > 0 and color == "B":
            placements -= 1
    diff, _ = g.score()
    if d["result"]:
        sign = "B" if diff > 0 else ("W" if diff < 0 else "0")
        if d["result"] == "0":
            ok = abs(diff) < 1e-6
        else:
            ok = d["result"].startswith(sign + "+")
        if not ok:
            return False, f"result mismatch {d['result']} vs score {diff:.1f}"
    return True, f"ok {d['w']}x{d['h']} moves={len(d['moves'])} result={d['result']}"
