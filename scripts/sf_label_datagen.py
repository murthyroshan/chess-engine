"""Game-trajectory training rows: engine self-play + Stockfish labels.

Bank v3 rationale: the lichess analysis DB is a material-equal bubble
(94% of quiet rows within 2 pawns; queen-class imbalance 0.15%), so a net
trained there is material-blind and loses every game. Real game
trajectories visit material swings, king attacks and conversions — this
stage generates positions by ENGINE SELF-PLAY (fast movetime, varied
openings) and labels each with STOCKFISH at fixed depth: teacher-quality
labels on game-shaped coverage, the standard NNUE recipe.

Row format matches the trainer: fen,score,result
  score  = stm-relative cp (SF UCI cp IS stm-relative), clamped +/-2000
  result = clamp(cp_white/600, -1, 1)
Mate announcements are SKIPPED (search facts — the bank-v1 lesson), as
are in-check positions and the first 8 plies of each game.

Usage:
  python scripts/sf_label_datagen.py --sf <stockfish-exe> --out rows.csv \
      --max-rows 50000 --max-seconds 3000 [--sf-depth 12] [--workers 2]
"""
import argparse
import os
import queue as qmod
import random
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from ab_harness import OPENINGS, UciEngine, _find_legal, _insufficient_material
from yourfish import (Board, announce_result, compute_zobrist, is_in_check,
                      legal_moves, make_move_v2)

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
ENGINE = os.path.join(REPO, "engine", "target", "release",
                      "yourfish.exe" if os.name == "nt" else "yourfish")


class SfLabeler(UciEngine):
    """Persistent Stockfish; returns stm-relative cp or None (mate/fail)."""

    def __init__(self, sf_exe):
        super().__init__(f'"{sf_exe}"', "SF")
        self._send("setoption name Threads value 1")
        self._send("setoption name Hash value 64")
        self._send("isready")
        self._wait("readyok", 10)

    def label(self, fen, depth):
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except qmod.Empty:
                break
        self._send(f"position fen {fen}")
        self._send(f"go depth {depth}")
        last = None
        end = time.time() + 20
        while time.time() < end:
            try:
                line = self._q.get(timeout=0.25)
            except qmod.Empty:
                if self.proc.poll() is not None:
                    return None
                continue
            if line.startswith("info") and " score cp " in line:
                try:
                    last = int(line.split(" score cp ")[1].split()[0])
                except (ValueError, IndexError):
                    pass
            elif line.startswith("info") and " score mate " in line:
                last = None  # mate = search fact, not a static-eval label
            elif line.startswith("bestmove"):
                return last
        return None


def selfplay_positions(eng, rng, movetime_ms=60, max_plies=140, skip_plies=8):
    """One self-play game; yields (fen, side) for quiet sampled positions."""
    board = Board()
    board.parse_fen(START_FEN)
    moves = []
    rep = {}
    opening = OPENINGS[rng.randrange(len(OPENINGS))]
    for um in opening:
        mv = _find_legal(board, um)
        if mv is None:
            break
        make_move_v2(board, mv)
        moves.append(um)
        h = compute_zobrist(board)
        rep[h] = rep.get(h, 0) + 1
    out = []
    eng.new_game()
    while len(moves) < max_plies:
        if announce_result(board) or _insufficient_material(board):
            break
        h = compute_zobrist(board)
        if rep.get(h, 0) >= 3:
            break
        um = eng.bestmove(moves, movetime=movetime_ms)
        if um is None:
            break
        mv = _find_legal(board, um)
        if mv is None:
            break
        make_move_v2(board, mv)
        moves.append(um)
        h = compute_zobrist(board)
        rep[h] = rep.get(h, 0) + 1
        if len(moves) <= skip_plies:
            continue
        if is_in_check(board, board.side):
            continue
        out.append((board.to_fen(), board.side))
    return out


def worker(wid, sf_exe, sf_depth, rows_q, stop):
    rng = random.Random(20260708 + wid * 7919)
    try:
        eng = UciEngine(f'"{ENGINE}"', f"gen{wid}")
        sf = SfLabeler(sf_exe)
    except Exception as e:  # noqa: BLE001
        print(f"[sfgen] worker {wid} start failed: {e!r}", flush=True)
        return
    try:
        while not stop.is_set():
            try:
                positions = selfplay_positions(eng, rng)
            except Exception as e:  # noqa: BLE001
                print(f"[sfgen] w{wid} selfplay err: {e!r}", flush=True)
                try:
                    eng.quit()
                except Exception:
                    pass
                eng = UciEngine(f'"{ENGINE}"', f"gen{wid}")
                continue
            for fen, side in positions:
                if stop.is_set():
                    break
                try:
                    cp_stm = sf.label(fen, sf_depth)
                except Exception as e:  # noqa: BLE001
                    print(f"[sfgen] w{wid} label err: {e!r}", flush=True)
                    try:
                        sf.quit()
                    except Exception:
                        pass
                    sf = SfLabeler(sf_exe)
                    continue
                if cp_stm is None:
                    continue
                score = max(-2000, min(2000, cp_stm))
                cp_white = score * side
                result = max(-1.0, min(1.0, cp_white / 600.0))
                if "," in fen:
                    continue
                rows_q.put(f"{fen},{score},{round(result, 3)}\n")
    finally:
        eng.quit()
        sf.quit()


def generate(sf_exe, out, max_rows, max_seconds, sf_depth=12, workers=2,
             append=False, log=print):
    t0 = time.time()
    rows_q: "qmod.Queue[str]" = qmod.Queue()
    stop = threading.Event()
    threads = [threading.Thread(target=worker,
                                args=(k, sf_exe, sf_depth, rows_q, stop),
                                daemon=True)
               for k in range(workers)]
    for t in threads:
        t.start()
    mode = "a" if append and os.path.exists(out) else "w"
    written = 0
    with open(out, mode, encoding="utf-8", newline="") as f:
        if mode == "w":
            f.write("fen,score,result\n")
        while written < max_rows and time.time() - t0 < max_seconds:
            try:
                f.write(rows_q.get(timeout=2.0))
                written += 1
            except qmod.Empty:
                if not any(t.is_alive() for t in threads):
                    break
                continue
            if written % 5000 == 0:
                rate = written / max(1.0, time.time() - t0)
                log(f"[sfgen] {written}/{max_rows} rows "
                    f"({rate:.0f}/s, {time.time()-t0:.0f}s)")
    stop.set()
    for t in threads:
        t.join(timeout=10)
    log(f"[sfgen] done: {written} rows in {time.time()-t0:.0f}s")
    return written


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", default=os.environ.get("SF_EXE"),
                    help="Stockfish executable (or SF_EXE env)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-rows", type=int, default=50_000)
    ap.add_argument("--max-seconds", type=float, default=3000)
    ap.add_argument("--sf-depth", type=int, default=12)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--append", action="store_true")
    a = ap.parse_args()
    if not a.sf or not os.path.exists(a.sf):
        sys.exit("--sf (or SF_EXE) must point at a Stockfish binary")
    generate(a.sf, a.out, a.max_rows, a.max_seconds, a.sf_depth, a.workers,
             a.append)
