"""Gating: candidate network versus current best, head-to-head matches."""
from __future__ import annotations

from .log import log

import json
import math
import multiprocessing as mp
import os
import queue
import time

import numpy as np

from .evaluator import RemoteEvaluator, SharedBatch, inference_server_main
from .fast import FastSearcher, fast_available
from .go import BLACK, Game
from .mcts import Node, Search


def _parse_size(k: str) -> tuple[int, int]:
    if "x" in str(k):
        a, b = str(k).split("x")
        return int(a), int(b)
    n = int(k)
    return n, n


def _play_gate_game(ev, cfg: dict, rng: np.random.Generator, gid: int, shared=None, wid: int = 0) -> dict:
    bc = cfg["board"]
    gc = cfg["gate"]
    sizes = gc.get("board_sizes", {f"{bc['size']}x{bc['size']}": 1.0})
    keys = list(sizes.keys())
    probs = np.array([float(sizes[k]) for k in keys], dtype=np.float64)
    probs /= probs.sum()
    w, h = _parse_size(str(rng.choice(keys, p=probs)))
    komi = float(gc.get("komi", bc["komi"]))
    gcfg = dict(cfg)
    gcfg["board"] = dict(bc, size=w, width=w, height=h, komi=komi, max_moves=2 * w * h)
    gcfg["search"] = dict(cfg["search"], min_pass_move=0)
    ko = int(gc.get("ko_rule", 1))
    game = Game(w, h, komi=komi, max_moves=2 * w * h, ko_rule=ko)
    cand_black = (gid % 2 == 0)
    use_fast = bool(gcfg["search"].get("fast_cpp", False)) and fast_available()
    if use_fast:
        searcher = FastSearcher(game.board, ev, gcfg, seed=int(rng.integers(0, 1 << 62)), shared=shared, wid=wid)
    else:
        searcher = Search(ev, gcfg, rng)
    root: Node | None = None
    move_num = 0
    opening = int(gc.get("opening_moves", 0))
    visits = int(gc["visits"])

    while not game.board.terminal:
        board = game.board
        mid = 0 if (board.player == BLACK) == cand_black else 1
        if use_fast:
            searcher.set_model_id(mid)
        else:
            ev.model_id = mid
        if not use_fast and (root is None or root.board is not board):
            root = Node(board)
        if move_num < opening:
            searcher.evaluate_root(root)
            move = searcher.sample_raw_policy(root, 1.0)
        else:
            searcher.run(root, visits, add_noise=False, forced=False)
            temp = 0.5 if move_num < 10 else 0.1
            move = searcher.select_move(root, temp)

        if not game.play(move):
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
                game.play(board.pass_move)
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
                child = Search.reuse_child(root, move) if gcfg["search"].get("tree_reuse", True) else None
                if child is not None:
                    child.board = game.board
                    root = child
                else:
                    root = Node(game.board)
        move_num += 1

    diff, _ = game.score()
    black_won = diff > 0
    cand_won = (black_won == cand_black)
    return {"game": gid, "cand_won": bool(cand_won), "moves": move_num, "score": float(diff)}


def _gate_worker(wid, game_q, batch, cfg, seed, stats_q):
    try:
        os.nice(5)
    except Exception:
        pass
    ev = RemoteEvaluator(batch, wid, 0)
    rng = np.random.default_rng(seed * 99991 + wid)
    while True:
        try:
            gid = game_q.get_nowait()
        except queue.Empty:
            break
        stats_q.put(_play_gate_game(ev, cfg, rng, gid, batch, wid))


def run_gate(
    cfg: dict,
    candidate_path: str,
    best_path: str,
    games: int,
    iteration: int,
    workers: int | None = None,
    device: str | None = None,
    verbose: bool = True,
) -> dict:
    ctx = mp.get_context("spawn")
    workers = int(workers or cfg["gate"]["workers"])
    workers = max(1, min(workers, games))
    if bool(cfg["search"].get("fast_cpp", False)):
        fast_available()
    device = device or cfg["run"]["device"]
    seed = int(cfg["run"]["seed"])

    game_q = ctx.Queue()
    stats_q = ctx.Queue()
    stop_evt = ctx.Event()
    batch = SharedBatch(ctx, workers, int(cfg["net"]["planes"]), int(cfg["net"]["globals"]),
                        int(cfg["net"]["input_size"]))
    for gid in range(games):
        game_q.put(gid)

    server = ctx.Process(
        target=inference_server_main,
        args=(
            batch, [os.path.abspath(candidate_path), os.path.abspath(best_path)],
            int(cfg["selfplay"]["max_batch"]),
            float(cfg["selfplay"]["batch_timeout_ms"]) / 1000.0,
            device, stop_evt, cfg,
        ),
        daemon=True,
    )
    procs = [
        ctx.Process(
            target=_gate_worker,
            args=(w, game_q, batch, cfg, seed, stats_q),
            daemon=True,
        )
        for w in range(workers)
    ]

    t_start = time.time()
    server.start()
    for p in procs:
        p.start()

    results = []
    last_progress = t_start
    try:
        while len(results) < games and any(p.is_alive() for p in procs):
            try:
                results.append(stats_q.get(timeout=0.5))
            except queue.Empty:
                if verbose and time.time() - last_progress > 10:
                    log(f"[gate it{iteration}] {len(results)}/{games} games", flush=True)
                    last_progress = time.time()
        for p in procs:
            p.join(timeout=30)
        while True:
            try:
                results.append(stats_q.get_nowait())
            except queue.Empty:
                break
    finally:
        stop_evt.set()
        server.join(timeout=30)
        if server.is_alive():
            server.terminate()

    wins = sum(1 for r in results if r["cand_won"])
    n = len(results)
    winrate = wins / max(n, 1)
    gp = min(max(winrate, 1e-4), 1 - 1e-4)
    elo = -400.0 * math.log10(1.0 / gp - 1.0)
    promoted = winrate >= float(cfg["gate"]["win_threshold"]) and n >= games // 2
    out = {
        "iteration": iteration,
        "games": n,
        "wins": wins,
        "winrate": winrate,
        "elo": elo,
        "promoted": bool(promoted),
        "seconds": time.time() - t_start,
    }
    log_dir = os.path.abspath(cfg["run"]["log_dir"])
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "gate.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")
    if verbose:
        log(
            f"[gate it{iteration}] candidate {wins}/{n} = {winrate:.3f} "
            f"elo {elo:+.0f} promoted={promoted}",
            flush=True,
        )
    return out
