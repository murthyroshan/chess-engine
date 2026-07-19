"""Search-distribution training data: YourFish self-plays with its DEPLOYED net,
we sample the quiet positions it actually reaches, and label them with Stockfish.

Why this beats SF-self-play data (sf_label.py): the net is only ever *called* on
qsearch leaves, which are quiet — so the leaf-quality gap isn't quiet-vs-tactical,
it's WHOSE quiet positions. SF self-play reaches 3600-level positions; YourFish on
Lichess faces ~1900-level ones. Training on the positions YourFish actually
reaches (the deployment distribution) + Stockfish labels targets that gap
directly. Using the deployed net for self-play makes this a self-improvement loop.

Row format = bullet text `FEN | white_cp | wdl`:
  white_cp = Stockfish depth-D eval of the position (white-relative)
  wdl      = the game's true outcome (white POV), 1.0 / 0.5 / 0.0

Quiet/settled filter (in-check + best-move-loud) applies, matching what the net
sees at qsearch leaves. Clearly-decided long games are adjudicated by eval.

Usage:
  python tools/nnue_bullet/sf_ydist_datagen.py \
      --yf engine/target/release/yourfish.exe --net yf_sf5M_s284.nnue \
      --sf <stockfish> --out data/yf_ydist.txt \
      --max-rows 1000000 --max-seconds 18000 --yf-movetime 80 --sf-depth 10 --workers 2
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

from ab_harness import OPENINGS, UciEngine, _find_legal, _insufficient_material
from yourfish import (Board, announce_result, compute_zobrist, is_in_check,
                      legal_moves, make_move_v2, EMPTY)

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
CLAMP = 2000
WIN_CP = 1000     # |white cp| stretch that adjudicates a decided game
ADJ_PLIES = 8


def parse_score(info):
    """stm-relative cp from an `info ... score ...` line; mate -> +/-CLAMP."""
    if not info or " score " not in info:
        return None
    t = info.split()
    try:
        i = t.index("score")
    except ValueError:
        return None
    kind, val = t[i + 1], int(t[i + 2])
    if kind == "cp":
        return max(-CLAMP, min(CLAMP, val))
    if kind == "mate":
        return CLAMP if val > 0 else -CLAMP
    return None


def _is_loud(mv):
    return mv.captured != EMPTY or mv.is_en_passant or mv.promotion != EMPTY


def make_sf(sf_exe):
    sf = UciEngine(f'"{sf_exe}"', "SF")
    sf._send("setoption name Threads value 1")
    sf._send("setoption name Hash value 48")
    sf._send("isready")
    sf._wait("readyok", 10)
    return sf


def yf_selfplay_game(yf, sf, rng, yf_movetime, sf_depth, max_plies, rand_open_plies):
    """One YourFish self-play game; return (rows, wdl). rows = (fen, white_cp)."""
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
    adj_run, adj_sign = 0, 0

    while len(moves) < max_plies:
        reason = announce_result(board)
        if reason:
            if reason.startswith("Checkmate"):
                return samples, (1.0 if "White wins" in reason else 0.0)
            return samples, 0.5
        if _insufficient_material(board):
            return samples, 0.5
        h = compute_zobrist(board)
        if rep.get(h, 0) >= 3 or board.halfmove_clock >= 100:
            return samples, 0.5

        fen_before = board.to_fen()
        stm = board.side
        # YourFish (deployed net) picks the move -> defines the distribution
        um = yf.bestmove(moves, movetime=yf_movetime, timeout=30)
        if um is None:
            break
        mv = _find_legal(board, um)
        if mv is None:
            break

        # Sample this position if quiet/settled (what the net sees at leaves),
        # and label it with Stockfish.
        if (len(moves) >= sample_from and not is_in_check(board, stm)
                and not _is_loud(mv) and "," not in fen_before):
            sf.bestmove([], start_fen=fen_before, depth=sf_depth, timeout=30)
            cp = parse_score(sf.last_info)
            if cp is not None:
                white_cp = max(-CLAMP, min(CLAMP, cp)) * stm
                samples.append((fen_before, white_cp))
                sign = 1 if white_cp >= WIN_CP else (-1 if white_cp <= -WIN_CP else 0)
                if sign != 0 and sign == adj_sign:
                    adj_run += 1
                else:
                    adj_run, adj_sign = (1 if sign != 0 else 0), sign
                if adj_run >= ADJ_PLIES:
                    return samples, (1.0 if adj_sign > 0 else 0.0)

        make_move_v2(board, mv)
        moves.append(um)
        h = compute_zobrist(board)
        rep[h] = rep.get(h, 0) + 1

    return samples, wdl


def worker(wid, yf_exe, net, sf_exe, yf_movetime, sf_depth, rand_open, out_q, stop):
    rng = random.Random(20260719 + wid * 7919)
    yf_cmd = f'"{yf_exe}"' + (f' --nnue {net}' if net else "")
    try:
        yf = UciEngine(yf_cmd, "YF")
        sf = make_sf(sf_exe)
    except Exception as e:  # noqa: BLE001
        print(f"[ydist] worker {wid} start failed: {e!r}", flush=True)
        return
    try:
        while not stop.is_set():
            try:
                rows, wdl = yf_selfplay_game(yf, sf, rng, yf_movetime, sf_depth,
                                             max_plies=160, rand_open_plies=rand_open)
            except Exception as e:  # noqa: BLE001
                print(f"[ydist] w{wid} game err: {e!r}", flush=True)
                for eng in (yf, sf):
                    try:
                        eng.quit()
                    except Exception:
                        pass
                yf = UciEngine(yf_cmd, "YF")
                sf = make_sf(sf_exe)
                continue
            for fen, white_cp in rows:
                if stop.is_set():
                    break
                out_q.put(f"{fen} | {white_cp} | {wdl}\n")
    finally:
        for eng in (yf, sf):
            try:
                eng.quit()
            except Exception:
                pass


def generate(yf_exe, net, sf_exe, out, max_rows, max_seconds, yf_movetime, sf_depth,
             workers, rand_open, append, log=print):
    t0 = time.time()
    out_q: "qmod.Queue[str]" = qmod.Queue(maxsize=100_000)
    stop = threading.Event()
    threads = [threading.Thread(target=worker,
                                args=(k, yf_exe, net, sf_exe, yf_movetime, sf_depth,
                                      rand_open, out_q, stop), daemon=True)
               for k in range(workers)]
    for t in threads:
        t.start()
    mode = "a" if append and os.path.exists(out) else "w"
    d = os.path.dirname(os.path.abspath(out))
    if d:
        os.makedirs(d, exist_ok=True)
    written = w1 = dr = l0 = 0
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
            w1 += tail == "1.0"; l0 += tail == "0.0"; dr += tail == "0.5"
            if written % 10000 == 0:
                rate = written / max(1.0, time.time() - t0)
                log(f"[ydist] {written}/{max_rows} ({rate:.0f}/s) W/D/L={w1}/{dr}/{l0}")
    stop.set()
    for t in threads:
        t.join(timeout=10)
    log(f"[ydist] done: {written} rows in {time.time()-t0:.0f}s (W/D/L={w1}/{dr}/{l0})")
    return written


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--yf", required=True, help="YourFish exe")
    ap.add_argument("--net", default="", help="NNUE net to self-play with (deployed net)")
    ap.add_argument("--sf", default=os.environ.get("SF_EXE"), help="Stockfish exe (labels)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-rows", type=int, default=1_000_000)
    ap.add_argument("--max-seconds", type=float, default=18_000)
    ap.add_argument("--yf-movetime", type=int, default=80, help="YourFish think ms/move")
    ap.add_argument("--sf-depth", type=int, default=10, help="Stockfish label depth")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--rand-open-plies", type=int, default=6)
    ap.add_argument("--append", action="store_true")
    a = ap.parse_args()
    if not a.sf or not os.path.exists(a.sf):
        sys.exit("--sf (or SF_EXE) must point at a Stockfish binary")
    if not os.path.exists(a.yf):
        sys.exit(f"--yf not found: {a.yf}")
    generate(a.yf, a.net, a.sf, a.out, a.max_rows, a.max_seconds, a.yf_movetime,
             a.sf_depth, a.workers, a.rand_open_plies, a.append)
