"""Game-trajectory training rows: STOCKFISH self-play + Stockfish labels.

Bank v4 rationale (supersedes v3): the v3 generator self-played with OUR
engine at 60ms, which is so weak it produced mostly-DECIDED positions
(measured: avg |material| 875cp, 42% queen-class, only 17% within a pawn).
A net trained there learns to count material but never learns the
near-balanced middlegames where games are actually decided, so it plateaus
(~148cp RMSE) and loses. The lichess-eval-DB half has the OPPOSITE flaw —
94% within two pawns, material-blind. Neither has a realistic shape.

This generator plays with STOCKFISH instead: a book opening + a few random
plies for diversity, then SF plays out at a fixed depth. Measured shape:
~66% within a pawn with a natural ~1/3 imbalance tail (avg ~300cp) — exactly
the distribution a competent eval must cover.

The SF search that PICKS each move also reports that position's score, so we
label for free (no second pass): teacher-quality eval on the exact FEN.

Row format matches the trainer: fen,score,result
  score  = stm-relative cp (SF UCI cp IS stm-relative), clamped +/-2000
  result = clamp(cp_white/600, -1, 1)   (side = +1 white, -1 black)
Mate scores are SKIPPED (search facts — the bank-v1 lesson), as are in-check
positions, positions whose best move is a capture/promotion (loud/tactical),
and the random-opening plies.

Usage:
  python scripts/sf_label_datagen.py --sf <stockfish-exe> --out rows.csv \
      --max-rows 50000 --max-seconds 3000 [--sf-depth 10] [--workers 2]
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
from yourfish import (EMPTY, Board, announce_result, compute_zobrist,
                      is_in_check, legal_moves, make_move_v2)

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


class SfPlayer(UciEngine):
    """Persistent Stockfish that plays a move AND returns its score.

    play_and_score(moves, depth) -> (bestmove_uci, cp_stm), where cp_stm is
    SF's depth-`depth` evaluation of the position to move (stm-relative), or
    (bestmove, None) on a mate score (skipped as a search fact) / failure.
    """

    def __init__(self, sf_exe, threads=1, hash_mb=64):
        super().__init__(f'"{sf_exe}"', "SF")
        self._send(f"setoption name Threads value {threads}")
        self._send(f"setoption name Hash value {hash_mb}")
        self._send("isready")
        self._wait("readyok", 10)

    def play_and_score(self, moves_uci, depth):
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except qmod.Empty:
                break
        pos = "position startpos"
        if moves_uci:
            pos += " moves " + " ".join(moves_uci)
        self._send(pos)
        self._send(f"go depth {depth}")
        cp, mate = None, False
        end = time.time() + 30
        while time.time() < end:
            try:
                line = self._q.get(timeout=0.25)
            except qmod.Empty:
                if self.proc.poll() is not None:
                    return None, None
                continue
            if line.startswith("info") and " score " in line:
                if " score cp " in line:
                    try:
                        cp = int(line.split(" score cp ")[1].split()[0])
                        mate = False
                    except (ValueError, IndexError):
                        pass
                elif " score mate " in line:
                    mate = True  # mate = search fact, not a static-eval label
            elif line.startswith("bestmove"):
                parts = line.split()
                um = parts[1] if len(parts) > 1 else None
                return um, (None if mate else cp)
        return None, None


def _is_loud(mv):
    """Capture / en-passant / promotion -> the position is tactical, not a
    quiet static-eval sample."""
    return mv.captured != EMPTY or mv.is_en_passant or mv.promotion != EMPTY


def sf_selfplay(sf, rng, play_depth, max_plies=140, rand_open_plies=6):
    """One Stockfish self-play game (book opening + random plies, then SF plays
    out); yields (fen, side, cp_stm) for quiet, settled sampled positions."""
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
    # A few uniformly-random plies: SF is deterministic at fixed depth, so this
    # is the ONLY entropy source (every game unique) AND it seeds the natural
    # material / king-safety imbalances the balanced banks never had.
    for _ in range(rand_open_plies):
        legal = legal_moves(board)
        if not legal:
            break
        mv = legal[rng.randrange(len(legal))]
        make_move_v2(board, mv)
        moves.append(str(mv))
    sample_from = len(moves) + 2   # let SF settle the random opening first
    out = []
    while len(moves) < max_plies:
        if announce_result(board) or _insufficient_material(board):
            break
        h = compute_zobrist(board)
        if rep.get(h, 0) >= 3:
            break
        fen_before = board.to_fen()
        stm = board.side
        um, cp = sf.play_and_score(moves, play_depth)
        if um is None:
            break
        mv = _find_legal(board, um)
        if mv is None:
            break
        # Sample the exact position SF just evaluated, if it is a quiet,
        # settled, non-mate position (the shape NNUE evaluates).
        if (len(moves) >= sample_from and cp is not None
                and not is_in_check(board, stm) and not _is_loud(mv)
                and "," not in fen_before):
            out.append((fen_before, stm, cp))
        make_move_v2(board, mv)
        moves.append(um)
        h = compute_zobrist(board)
        rep[h] = rep.get(h, 0) + 1
    return out


def worker(wid, sf_exe, play_depth, rows_q, stop, rand_open_plies=6):
    rng = random.Random(20260709 + wid * 7919)
    try:
        sf = SfPlayer(sf_exe)
    except Exception as e:  # noqa: BLE001
        print(f"[sfgen] worker {wid} start failed: {e!r}", flush=True)
        return
    try:
        while not stop.is_set():
            try:
                positions = sf_selfplay(sf, rng, play_depth,
                                        rand_open_plies=rand_open_plies)
            except Exception as e:  # noqa: BLE001
                print(f"[sfgen] w{wid} selfplay err: {e!r}", flush=True)
                try:
                    sf.quit()
                except Exception:
                    pass
                sf = SfPlayer(sf_exe)
                continue
            for fen, side, cp in positions:
                if stop.is_set():
                    break
                score = max(-2000, min(2000, cp))
                cp_white = score * side
                # KNOWN DEFECT (2026-07-13), left in place deliberately: this
                # `result` is derived from `score`, so it is NOT a game outcome.
                # The trainer's target folds it in as 0.4*result*stm_sign*600,
                # which collapses to  0.6*cp + 0.4*clip(cp, +/-600)  — both terms
                # are the same stockfish number. The WDL sigmoid loss therefore
                # has nothing independent to learn from, and has not had since we
                # switched to SF labels. Emitting the TRUE outcome instead was
                # measured (bank B, same games and scores, real win/draw/loss):
                # it made the net WORSE, 0.340 -> 0.290 corr-vs-SF, because a
                # +1/0/-1 label is high-variance and 200k rows cannot average it
                # out. Not worth fixing unless NNUE is revived at much larger
                # scale. See tools/nnue_gate.py for why NNUE is shelved at all.
                result = max(-1.0, min(1.0, cp_white / 600.0))
                rows_q.put(f"{fen},{score},{round(result, 3)}\n")
    finally:
        try:
            sf.quit()
        except Exception:
            pass


def generate(sf_exe, out, max_rows, max_seconds, sf_depth=10, workers=2,
             append=False, log=print, rand_open_plies=6):
    t0 = time.time()
    rows_q: "qmod.Queue[str]" = qmod.Queue()
    stop = threading.Event()
    threads = [threading.Thread(target=worker,
                                args=(k, sf_exe, sf_depth, rows_q, stop,
                                      rand_open_plies),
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
    ap.add_argument("--sf-depth", type=int, default=10,
                    help="SF search depth: plays the move AND labels it")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--rand-open-plies", type=int,
                    default=int(os.environ.get("SFGEN_RAND_OPEN", "6")),
                    help="random plies after the book opening (diversity)")
    a = ap.parse_args()
    if not a.sf or not os.path.exists(a.sf):
        sys.exit("--sf (or SF_EXE) must point at a Stockfish binary")
    generate(a.sf, a.out, a.max_rows, a.max_seconds, a.sf_depth, a.workers,
             a.append, rand_open_plies=a.rand_open_plies)
