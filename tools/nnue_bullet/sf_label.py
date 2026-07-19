"""Stockfish-labeled training data for net #1 — emits bullet text directly
(`FEN | white_cp | wdl`), with a REAL terminal game outcome as the WDL.

This is the fix for the documented defect in scripts/sf_label_datagen.py: there,
`result` was derived from the per-position score, so bullet's WDL term had
nothing independent to learn (the whole reason SF-labeled nets plateaued). Here
each sampled position is stamped with the outcome of the game it came from
(win/draw/loss, white POV), which is exactly the independent signal bullet's
`wdl` blend is designed to use.

Recipe (mirrors the proven SF plumbing): book opening + a few random plies for
diversity, then Stockfish plays the game out at a fixed depth. We sample quiet,
settled, non-mate positions (the shape a static eval must judge), recording the
white-relative SF score. At game end we compute the true result and stamp every
sampled position from that game with it. Clearly-decided long games are
adjudicated by eval so they are not mislabeled as draws.

Usage:
  python tools/nnue_bullet/sf_label.py \
      --sf tools/stockfish/stockfish/stockfish-windows-x86-64-avx2.exe \
      --out data/yf_sf.txt --max-rows 2000000 --max-seconds 36000 \
      --sf-depth 10 --workers 2
"""
import argparse
import os
import queue as qmod
import random
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from ab_harness import OPENINGS, _find_legal, _insufficient_material
from sf_label_datagen import SfPlayer, _is_loud
from yourfish import (Board, announce_result, compute_zobrist, is_in_check,
                      legal_moves, make_move_v2)

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

WIN_CP = 1000      # |white cp| above which a stretch counts as "clearly winning"
ADJ_PLIES = 8      # consecutive such plies -> adjudicate decisive
CLAMP = 2000


def sf_selfplay_game(sf, rng, play_depth, max_plies=160, rand_open_plies=6):
    """Play one full Stockfish game; return (rows, wdl) where rows is a list of
    (fen, white_cp) quiet samples and wdl in {1.0, 0.5, 0.0} (white POV)."""
    board = Board()
    board.parse_fen(START_FEN)
    moves, rep, samples = [], {}, []

    opening = OPENINGS[rng.randrange(len(OPENINGS))]
    for um in opening:
        mv = _find_legal(board, um)
        if mv is None:
            break
        make_move_v2(board, mv)
        moves.append(um)
    for _ in range(rand_open_plies):
        legal = legal_moves(board)
        if not legal:
            break
        mv = legal[rng.randrange(len(legal))]
        make_move_v2(board, mv)
        moves.append(str(mv))

    sample_from = len(moves) + 2
    wdl = 0.5
    adj_run = 0
    adj_sign = 0

    while len(moves) < max_plies:
        reason = announce_result(board)
        if reason:
            if reason.startswith("Checkmate"):
                wdl = 1.0 if "White wins" in reason else 0.0
            else:
                wdl = 0.5
            return samples, wdl
        if _insufficient_material(board):
            return samples, 0.5
        h = compute_zobrist(board)
        if rep.get(h, 0) >= 3 or board.halfmove_clock >= 100:
            return samples, 0.5

        fen_before = board.to_fen()
        stm = board.side
        um, cp = sf.play_and_score(moves, play_depth)
        if um is None:
            break
        mv = _find_legal(board, um)
        if mv is None:
            break

        if cp is not None:
            cp_white = max(-CLAMP, min(CLAMP, cp)) * stm
            # quiet, settled, non-mate sample
            if (len(moves) >= sample_from and not is_in_check(board, stm)
                    and not _is_loud(mv) and "," not in fen_before):
                samples.append((fen_before, cp_white))
            # eval-based adjudication of clearly-decided long games
            sign = 1 if cp_white >= WIN_CP else (-1 if cp_white <= -WIN_CP else 0)
            if sign != 0 and sign == adj_sign:
                adj_run += 1
            else:
                adj_run = 1 if sign != 0 else 0
                adj_sign = sign
            if adj_run >= ADJ_PLIES:
                return samples, (1.0 if adj_sign > 0 else 0.0)

        make_move_v2(board, mv)
        moves.append(um)
        h = compute_zobrist(board)
        rep[h] = rep.get(h, 0) + 1

    return samples, wdl


def worker(wid, sf_exe, play_depth, out_q, stop, rand_open_plies):
    rng = random.Random(20260719 + wid * 7919)
    try:
        sf = SfPlayer(sf_exe)
    except Exception as e:  # noqa: BLE001
        print(f"[sflabel] worker {wid} start failed: {e!r}", flush=True)
        return
    try:
        while not stop.is_set():
            try:
                rows, wdl = sf_selfplay_game(sf, rng, play_depth,
                                             rand_open_plies=rand_open_plies)
            except Exception as e:  # noqa: BLE001
                print(f"[sflabel] w{wid} game err: {e!r}", flush=True)
                try:
                    sf.quit()
                except Exception:
                    pass
                sf = SfPlayer(sf_exe)
                continue
            for fen, white_cp in rows:
                if stop.is_set():
                    break
                out_q.put(f"{fen} | {white_cp} | {wdl}\n")
    finally:
        try:
            sf.quit()
        except Exception:
            pass


def generate(sf_exe, out, max_rows, max_seconds, sf_depth, workers, append,
             rand_open_plies, log=print):
    t0 = time.time()
    out_q: "qmod.Queue[str]" = qmod.Queue(maxsize=100_000)
    stop = threading.Event()
    threads = [threading.Thread(target=worker,
                                args=(k, sf_exe, sf_depth, out_q, stop, rand_open_plies),
                                daemon=True) for k in range(workers)]
    for t in threads:
        t.start()
    mode = "a" if append and os.path.exists(out) else "w"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    written = w1 = d = l0 = 0
    with open(out, mode, encoding="utf-8", newline="") as f:
        while written < max_rows and time.time() - t0 < max_seconds:
            try:
                line = out_q.get(timeout=2.0)
            except qmod.Empty:
                if not any(t.is_alive() for t in threads):
                    break
                continue
            f.write(line)
            written += 1
            tail = line.rsplit("|", 1)[1].strip()
            if tail == "1.0":
                w1 += 1
            elif tail == "0.0":
                l0 += 1
            else:
                d += 1
            if written % 10000 == 0:
                rate = written / max(1.0, time.time() - t0)
                log(f"[sflabel] {written}/{max_rows} ({rate:.0f}/s) "
                    f"W/D/L={w1}/{d}/{l0}")
    stop.set()
    for t in threads:
        t.join(timeout=10)
    log(f"[sflabel] done: {written} rows in {time.time()-t0:.0f}s  "
        f"(W/D/L = {w1}/{d}/{l0})")
    return written


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", default=os.environ.get("SF_EXE"),
                    help="Stockfish exe (or SF_EXE env)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-rows", type=int, default=1_000_000)
    ap.add_argument("--max-seconds", type=float, default=36_000)
    ap.add_argument("--sf-depth", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--rand-open-plies", type=int, default=6)
    a = ap.parse_args()
    if not a.sf or not os.path.exists(a.sf):
        sys.exit("--sf (or SF_EXE) must point at a Stockfish binary")
    generate(a.sf, a.out, a.max_rows, a.max_seconds, a.sf_depth, a.workers,
             a.append, a.rand_open_plies)
