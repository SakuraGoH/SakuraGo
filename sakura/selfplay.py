"""Self-play game generation with multi-size / komi / rules / handicap."""
from __future__ import annotations

from .log import log

import multiprocessing as mp
import glob
import os
import queue
import time

import numpy as np

from .data import pack_game, writer_main
from .evaluator import RemoteEvaluator, SharedBatch, inference_server_main
from .fast import FastSearcher, fast_available
from .features import encode
from .go import BLACK, WHITE, Game
from .mcts import Node, Search
from .sgf import to_sgf
from .sgf_io import split_collection


def temperature_at(cfg: dict, move_num: int, n: int | None = None) -> float:
    s = cfg["search"]
    t0 = float(s["temperature"])
    tf = float(s["temp_final"])
    halflife = max(1.0, float(n if n is not None else s["temp_halflife"]))
    return tf + (t0 - tf) * (0.5 ** (move_num / halflife))


def _choice(rng: np.random.Generator, weights: dict) -> str:
    keys = list(weights.keys())
    p = np.array([float(weights[k]) for k in keys], dtype=np.float64)
    p /= p.sum()
    return str(rng.choice(keys, p=p))


def _parse_size(key: str) -> tuple[int, int]:
    if "x" in str(key):
        a, b = str(key).split("x")
        return int(a), int(b)
    n = int(key)
    return n, n


def handicap_points(w: int, h: int, count: int) -> list[int]:
    # Fixed free-placement classic points. On 19x19 these are 3-3 points
    # (1-indexed 3,3 / 17,3 / ...), not 4-4 star points.
    cand = [
        (2, 2), (w - 3, 2), (2, h - 3), (w - 3, h - 3),
        (2, h // 2), (w - 3, h // 2), (w // 2, 2), (w // 2, h - 3),
        (w // 2, h // 2),
    ]
    seen = []
    for x, y in cand:
        if 0 <= x < w and 0 <= y < h:
            p = y * w + x
            if p not in seen:
                seen.append(p)
    return seen[:count]


def min_pass_for(cfg: dict, w: int, h: int) -> int:
    table = cfg["search"].get("min_pass_by_size", {}) or {}
    for key in (f"{w}x{h}", str(w) if w == h else "", str(w * h)):
        if key and key in table:
            return int(table[key])
    return int(cfg["search"].get("min_pass_move", 0)) or int(0.8 * w * h)


def sample_game_settings(cfg: dict, rng: np.random.Generator) -> dict:
    sp = cfg["selfplay"]
    sizes = sp.get("board_sizes", {"9x9": 1.0})
    key = _choice(rng, sizes)
    w, h = _parse_size(key)
    w, h = max(9, w), max(9, h)  # no boards smaller than 9x9
    komi = float(sp.get("komi_mean", 7.0))
    std = float(sp.get("komi_std", 1.0))
    if rng.random() < float(sp.get("komi_extreme_prob", 0.05)):
        std = float(sp.get("komi_extreme_std", 10.0))
    komi = float(np.clip(round(float(rng.normal(komi, std)) * 2) / 2.0, 0.5, 15.5))

    ko_name = _choice(rng, sp.get("ko_rules", {"positional": 0.45, "situational": 0.45, "simple": 0.1}))
    ko_rule = {"simple": 0, "positional": 1, "situational": 2}[ko_name]
    scoring = {"area": 0, "territory": 1}[
        _choice(rng, sp.get("scoring_rules", {"area": 0.8, "territory": 0.2}))
    ]
    tax = {"none": 0, "seki": 1, "all": 2}[
        _choice(rng, sp.get("tax_rules", {"none": 0.8, "seki": 0.1, "all": 0.1}))
    ]
    multi_suicide = bool(rng.random() < float(sp.get("multi_stone_suicide_prob", 0.5)))
    has_button = bool(rng.random() < float(sp.get("button_prob", 0.5)))
    friendly = bool(rng.random() < float(sp.get("friendly_pass_prob", 0.5)))

    handicap = 0
    hprob = float(sp.get("handicap_prob", 0.0))
    hmax = int(sp.get("handicap_max", 0))
    if hmax >= 2 and rng.random() < hprob:
        handicap = int(rng.integers(2, hmax + 1))
        komi = 0.5
    handicap_mode = str(sp.get("handicap_mode", "stones")).lower()
    weak_search = 1.0
    if handicap and handicap_mode == "stones":
        lo = float(sp.get("handicap_search_min", 0.125))
        hi = float(sp.get("handicap_search_max", 0.25))
        weak_search = float(rng.uniform(min(lo, hi), max(lo, hi)))
    points = handicap_points(w, h, handicap) if handicap and handicap_mode != "pass" else []
    return {
        "w": w, "h": h,
        "komi": komi,
        "max_moves": 2 * w * h,
        "ko_rule": ko_rule,
        "scoring_rule": scoring,
        "tax_rule": tax,
        "multi_stone_suicide": multi_suicide,
        "has_button": has_button,
        "friendly_pass_ok": friendly,
        "handicap": handicap,
        "handicap_mode": handicap_mode,
        "weak_search": weak_search,
        "black_setup": points,
        "min_pass": min_pass_for(cfg, w, h),
    }


def game_cfg(cfg: dict, gs: dict) -> dict:
    g = dict(cfg)
    g["board"] = dict(
        cfg["board"], size=gs["w"], width=gs["w"], height=gs["h"],
        komi=gs["komi"], max_moves=gs["max_moves"],
    )
    g["search"] = dict(cfg["search"], min_pass_move=gs["min_pass"])
    return g


def _visit_sample(sc: dict, rng: np.random.Generator) -> int:
    center = float(sc.get("visit_center", 350))
    radius = float(sc.get("visit_radius", 250))
    decay = max(0.05, float(sc.get("visit_decay", 2.0)))
    lo = max(1, int(round(center - radius)))
    hi = max(lo, int(round(center + radius)))
    u = float(rng.random()) ** decay
    return int(round(lo + (hi - lo) * u))


def _winrates(q: float, player: int) -> tuple[float, float]:
    q = max(-1.0, min(1.0, float(q)))
    black = (q + 1.0) / 2.0 if player == BLACK else (1.0 - q) / 2.0
    return black * 100.0, (1.0 - black) * 100.0


def play_selfplay_game(ev, cfg: dict, rng: np.random.Generator, gid: int, shared=None, wid: int = 0) -> tuple[dict | None, dict, str]:
    gs = sample_game_settings(cfg, rng)
    gcfg = game_cfg(cfg, gs)
    sc = gcfg["search"]
    w, h, komi, max_moves = gs["w"], gs["h"], gs["komi"], gs["max_moves"]
    game = Game(
        w, h, komi=komi, max_moves=max_moves, ko_rule=gs["ko_rule"],
        multi_stone_suicide=gs["multi_stone_suicide"],
        scoring_rule=gs["scoring_rule"], tax_rule=gs["tax_rule"],
        has_button=gs["has_button"], friendly_pass_ok=gs["friendly_pass_ok"],
    )
    if gs["handicap"] and gs.get("handicap_mode", "stones") != "pass":
        game.setup(gs["black_setup"], WHITE)
    use_fast = bool(sc.get("fast_cpp", False)) and fast_available()
    handicap_black_left = int(gs["handicap"]) if gs.get("handicap_mode") == "pass" else 0
    if use_fast:
        searcher = FastSearcher(game.board, ev, gcfg, seed=int(rng.integers(0, 1 << 62)), shared=shared, wid=wid)
    else:
        searcher = Search(ev, gcfg, rng)
    root: Node | None = None
    samples: list[dict] = []
    move_meta: list[dict] = []
    opening = int(sc.get("opening_random_moves", 0))
    noise_prob = float(sc.get("noise_prob", 0.25))
    move_num = 0
    rejected = 0

    while not game.board.terminal:
        # Free handicap: White gives a virtual pass, Black plays consecutive
        # placement moves. The last Black move leaves White to move normally.
        if handicap_black_left > 0 and game.board.player == WHITE:
            game.handicap_pass()
            move_meta.append({"bw": 50.0, "ww": 50.0, "v": 0, "n": 0,
                              "w": 0.0, "hp": True})
            move_num += 1
            if use_fast:
                searcher = FastSearcher(game.board, ev, gcfg,
                                        seed=int(rng.integers(0, 1 << 62)),
                                        shared=shared, wid=wid)
            else:
                root = Node(game.board)
            continue
        board = game.board
        mover = board.player
        if not use_fast and (root is None or root.board is not board):
            root = Node(board)
        is_opening = move_num < opening and handicap_black_left == 0
        visits = 0
        if is_opening:
            searcher.evaluate_root(root)
            move = searcher.sample_raw_policy(root, 1.0)
            target = None
            if move == board.pass_move and move_num < gs["min_pass"]:
                options = [m for m in game.legal_moves() if m != board.pass_move]
                if options:
                    move = int(rng.choice(options))
        else:
            visits = _visit_sample(sc, rng)
            if gs["handicap"] and gs.get("handicap_mode") == "stones" and mover == BLACK:
                visits = max(1, int(round(visits * float(gs.get("weak_search", 1.0)))))
            noise = rng.random() < noise_prob
            searcher.run(root, visits, add_noise=noise, forced=noise)
            target = searcher.policy_target(root)
            move = searcher.select_move(root, temperature_at(gcfg, move_num, w))

        q = 0.0
        root_n = 0
        move_n = 0
        if not is_opening:
            if use_fast:
                q = searcher.root_value()
                root_n = searcher.root_visits()
                move_n = searcher.move_visits(move)
            else:
                q = root.q if root is not None else 0.0
                root_n = root.n if root is not None else 0
                if root is not None:
                    hit = np.nonzero(root.moves == move)[0]
                    if len(hit):
                        move_n = int(root.cn[int(hit[0])])

        if handicap_black_left > 0 and mover == BLACK and move == board.pass_move:
            options = [m for m in game.legal_moves() if m != board.pass_move]
            if options:
                move = int(rng.choice(options))
                target = None
                move_n = 0

        bw, ww = _winrates(q, mover)
        max_visits = max(1.0, float(sc.get("visit_center", 350)) + float(sc.get("visit_radius", 250)))
        weight = (visits / max_visits) if (target is not None and visits > 0) else 0.0
        move_meta.append({
            "bw": bw, "ww": ww, "v": int(move_n), "n": int(root_n),
            "w": weight, "hp": False,
        })

        if target is not None and visits > 0:
            feat, glob = encode(board, komi, int(cfg["net"]["input_size"]))
            samples.append(
                {
                    "feat": feat,
                    "glob": glob,
                    "policy": target,
                    "player": board.player,
                    "move_num": move_num,
                    "w": w,
                    "h": h,
                    "weight": weight,
                }
            )

        if handicap_black_left > 0 and mover == BLACK:
            handicap_black_left -= 1

        if not game.play(move):
            # A superko variant or a race can veto the tree's move.
            rejected += 1
            if samples and samples[-1]["move_num"] == move_num:
                samples.pop()
            played = False
            if use_fast:
                for m in game.legal_moves():
                    if game.play(m):
                        move = m
                        played = True
                        break
            else:
                for i in np.argsort(-root.cn):
                    m = int(root.moves[i])
                    if game.play(m):
                        move = m
                        played = True
                        break
            if not played:
                if not game.play(board.pass_move):
                    raise RuntimeError("no legal move at all")
                move = board.pass_move
            if use_fast:
                searcher = FastSearcher(game.board, ev, gcfg, seed=int(rng.integers(0, 1 << 62)), shared=shared, wid=wid)
            else:
                root = Node(game.board)
        else:
            if use_fast:
                if not searcher.advance(move):
                    searcher = FastSearcher(game.board, ev, gcfg, seed=int(rng.integers(0, 1 << 62)), shared=shared, wid=wid)
            else:
                child = Search.reuse_child(root, move) if sc.get("tree_reuse", True) else None
                if child is not None:
                    child.board = game.board
                    root = child
                else:
                    root = Node(game.board)

        move_num += 1

    diff, own = game.score()
    for m in move_meta:
        m["sc"] = diff
    black_won = 1.0 if diff > 0 else (-1.0 if diff < 0 else 0.0)
    own_grid = own.reshape(h, w)
    for s in samples:
        p = s["player"]
        sign = 1.0 if p == BLACK else -1.0
        v = black_won * sign
        s["value"] = 1 if v > 0 else (0 if v < 0 else 2)
        padded = np.zeros((19, 19), dtype=np.int8)
        padded[:h, :w] = (own_grid * sign).astype(np.int8)
        s["ownership"] = padded.reshape(-1)
        s["score"] = float(diff * sign)

    packed = pack_game(samples, komi)
    sgf = to_sgf(
        w, h, komi, game.moves, list(game.black_setup), gs["ko_rule"],
        gs["scoring_rule"], gs["tax_rule"], gs["multi_stone_suicide"],
        gs["has_button"], gs["friendly_pass_ok"], diff, gs["handicap"],
        gs.get("handicap_mode") == "pass", move_meta,
    )
    stats = {
        "game": gid,
        "moves": move_num,
        "samples": len(samples),
        "evals": int(getattr(ev, "evals", 0)),
        "rejected": rejected,
        "score": diff,
        "w": w,
        "h": h,
        "handicap": gs["handicap"],
        "rules": (gs["ko_rule"], gs["scoring_rule"], gs["tax_rule"]),
    }
    return packed, stats, sgf


def sgf_writer_main(sgf_q, data_dir: str, iteration: int, games_per_file: int,
                    start_part: int = 0) -> None:
    """Write concatenated SGF collections instead of thousands of tiny files."""
    out_dir = os.path.join(data_dir, "sgfs", f"it{iteration:05d}")
    os.makedirs(out_dir, exist_ok=True)
    per = int(games_per_file) if int(games_per_file) > 0 else 0
    part = int(start_part)
    count = 0
    f = None
    try:
        while True:
            item = sgf_q.get()
            if item is None:
                break
            _gid, sgf = item
            if f is None or (per and count >= per):
                if f is not None:
                    f.close()
                f = open(os.path.join(out_dir, f"part_{part:05d}.sgf"), "w", encoding="utf-8")
                part += 1
                count = 0
            f.write(sgf.rstrip() + "\n")
            f.flush()
            count += 1
    finally:
        if f is not None:
            f.close()


def _selfplay_worker(wid, game_q, sample_q, sgf_q, batch, cfg, seed, stats_q, iteration, data_dir):
    try:
        os.nice(5)
    except Exception:
        pass
    ev = RemoteEvaluator(batch, wid, 0)
    rng = np.random.default_rng(seed * 100003 + wid)
    while True:
        try:
            gid = game_q.get_nowait()
        except queue.Empty:
            break
        data, stats, sgf = play_selfplay_game(ev, cfg, rng, gid, batch, wid)
        if data is not None:
            sample_q.put(data)
        sgf_q.put((gid, sgf))
        stats_q.put(stats)


def _existing_sgf_stats(data_dir: str, iteration: int) -> tuple[int, int]:
    """Return (games already written, next part index) for this iteration."""
    pattern = os.path.join(data_dir, "sgfs", f"it{iteration:05d}", "part_*.sgf")
    files = sorted(glob.glob(pattern))
    total = 0
    max_part = -1
    for path in files:
        try:
            with open(path, "r", encoding="utf-8") as f:
                total += len(split_collection(f.read()))
        except OSError:
            continue
        stem = os.path.basename(path)[5:-4]
        try:
            max_part = max(max_part, int(stem))
        except ValueError:
            pass
    return total, max_part + 1


def run_selfplay(
    cfg: dict,
    model_path: str,
    games: int,
    iteration: int,
    workers: int | None = None,
    device: str | None = None,
    seed: int | None = None,
    verbose: bool = True,
) -> dict:
    ctx = mp.get_context("spawn")
    device = device or cfg["run"]["device"]
    seed = int(seed if seed is not None else cfg["run"]["seed"])
    data_dir = os.path.abspath(cfg["run"]["data_dir"])
    os.makedirs(data_dir, exist_ok=True)
    existing, start_part = _existing_sgf_stats(data_dir, iteration)
    remaining = max(0, int(games) - existing)
    if remaining == 0:
        return {"games": existing, "samples": 0, "shards": [], "seconds": 0.0,
                "games_per_s": 0.0}
    workers = int(workers or cfg["selfplay"]["workers"])
    workers = max(1, min(workers, remaining))
    if bool(cfg["search"].get("fast_cpp", False)):
        fast_available()

    sample_q = ctx.Queue(maxsize=max(8, workers))
    sgf_q = ctx.Queue(maxsize=max(32, workers))
    game_q = ctx.Queue()
    stats_q = ctx.Queue()
    result_q = ctx.Queue()
    stop_evt = ctx.Event()
    n_servers = max(1, min(int(cfg["selfplay"].get("nn_servers", 1)), workers))
    engine = cfg["selfplay"].get("trt_engine") or None
    engine_paths = [engine] if engine and os.path.exists(engine) else None
    if engine_paths:
        # One shared request pool; multiple C++ server processes claim slots atomically.
        batches = [SharedBatch(ctx, workers, int(cfg["net"]["planes"]),
                               int(cfg["net"]["globals"]), int(cfg["net"]["input_size"]))]
    else:
        per_server = (workers + n_servers - 1) // n_servers
        batches = []
        for _ in range(n_servers):
            n = min(per_server, workers - len(batches) * per_server)
            batches.append(SharedBatch(ctx, n, int(cfg["net"]["planes"]),
                                       int(cfg["net"]["globals"]), int(cfg["net"]["input_size"])))
    for gid in range(remaining):
        game_q.put(gid)

    servers = []
    max_batch = int(cfg["selfplay"]["max_batch"])
    for batch in batches:
        repeats = n_servers if engine_paths else 1
        for _ in range(repeats):
            servers.append(ctx.Process(
                target=inference_server_main,
                args=(
                    batch, [os.path.abspath(model_path)],
                    max(1, min(max_batch, batch.workers) // repeats) if engine_paths else min(max_batch, batch.workers),
                    float(cfg["selfplay"]["batch_timeout_ms"]) / 1000.0,
                    device, stop_evt, cfg, engine_paths,
                ),
                daemon=True,
            ))
    for s in servers:
        s.start()
    if engine_paths:
        deadline = time.time() + 180.0
        while time.time() < deadline and not all(b.engine_ready.value == 1 for b in batches):
            if not any(s.is_alive() for s in servers):
                break
            time.sleep(1.0)
        time.sleep(10.0)
    writer = ctx.Process(
        target=writer_main,
        args=(sample_q, data_dir, int(cfg["selfplay"]["shard_samples"]), iteration, result_q),
        daemon=True,
    )
    sgf_writer = ctx.Process(
        target=sgf_writer_main,
        args=(sgf_q, data_dir, iteration, int(cfg["selfplay"].get("sgf_games_per_file", 100)),
              start_part),
        daemon=True,
    )
    procs = []
    for sidx, batch in enumerate(batches):
        for wid in range(batch.workers):
            procs.append(ctx.Process(
                target=_selfplay_worker,
                args=(wid, game_q, sample_q, sgf_q, batch, cfg, seed + sidx, stats_q,
                      iteration, data_dir),
                daemon=True,
            ))

    t0 = time.time()
    writer.start()
    sgf_writer.start()
    for p in procs:
        p.start()

    total_games = total_samples = 0
    last_print = 0.0
    try:
        while any(p.is_alive() for p in procs):
            try:
                st = stats_q.get(timeout=0.5)
                total_games += 1
                total_samples += st["samples"]
            except queue.Empty:
                pass
            if verbose and time.time() - last_print > 10:
                last_print = time.time()
                log(
                    f"[selfplay it{iteration}] games {existing + total_games}/{games} "
                    f"(new {total_games}/{remaining}) "
                    f"samples {total_samples} elapsed {time.time()-t0:.0f}s",
                    flush=True,
                )
        for p in procs:
            p.join(timeout=30)
        sample_q.put(None)
        writer.join(timeout=120)
        if writer.is_alive():
            writer.terminate()
        sgf_q.put(None)
        sgf_writer.join(timeout=120)
        if sgf_writer.is_alive():
            sgf_writer.terminate()
        try:
            wres = result_q.get(timeout=10)
        except queue.Empty:
            wres = {"shards": [], "samples": 0}
    finally:
        for b in batches:
            b.stop.value = 1
        stop_evt.set()
        for s in servers:
            s.join(timeout=30)
            if s.is_alive():
                s.terminate()

    elapsed = time.time() - t0
    return {
        "games": existing + total_games,
        "samples": wres.get("samples", total_samples),
        "shards": wres.get("shards", []),
        "seconds": elapsed,
        "games_per_s": total_games / max(elapsed, 1e-6),
    }
