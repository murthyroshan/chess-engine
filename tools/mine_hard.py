"""E2 hard-example mining: make the net train on its own failures.

Plays NNUE-vs-handcrafted games (alternating colors), harvests every position
from games the NNUE side LOST, labels each with the handcrafted engine's
fixed-depth SEARCH score (stm-relative, the training-label convention), and
writes base_csv + mined rows to out_csv for retraining.

Usage:
  python mine_hard.py --nnue weights_rs2.bin [--games 60] [--movetime 200]
                      [--label-depth 6] [--base-csv training_data_rs.csv]
                      [--out training_data_e2.csv] [--max-label 8000]
"""
# Moved into tools/ (repo reorg 2026-07-10): run from anywhere - the repo
# root is put on sys.path and made the cwd so root-relative imports and
# data paths (oracles/, book.txt, ...) keep working unchanged.
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.join(_ROOT, 'tools')):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
_os.chdir(_ROOT)
import argparse
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ab_harness import UciEngine, find_engine_exe
from yourfish import (Board, announce_result, compute_zobrist, legal_moves,
                      make_move_v2, parse_human_move)

STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


class ScoringEngine(UciEngine):
    """UciEngine + fixed-depth search that returns (bestmove, stm_score_cp)."""

    def search_score(self, fen, depth, timeout=60.0):
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except Exception:
                break
        self._send(f"position fen {fen}")
        self._send(f"go depth {depth}")
        score = None
        end = time.time() + timeout
        while time.time() < end:
            try:
                line = self._q.get(timeout=0.25)
            except Exception:
                if self.proc.poll() is not None:
                    return None, None
                continue
            if line.startswith("info ") and " score cp " in line:
                try:
                    score = int(line.split(" score cp ")[1].split()[0])
                except (ValueError, IndexError):
                    pass
            elif line.startswith("info ") and " score mate " in line:
                try:
                    m = int(line.split(" score mate ")[1].split()[0])
                    score = 2000 if m > 0 else -2000  # clamp mate to label range
                except (ValueError, IndexError):
                    pass
            elif line.startswith("bestmove"):
                parts = line.split()
                mv = parts[1] if len(parts) > 1 and parts[1] != "0000" else None
                return mv, score
        return None, score


def play_one_game(nnue, hand, nnue_is_white, movetime):
    """Returns (fens_in_order, result_white_relative). fens exclude book-less
    startpos duplicates only in the sense that every pre-move position is kept."""
    board = Board()
    board.parse_fen(STARTPOS)
    moves = []
    fens = []
    seen = {}
    nnue.new_game()
    hand.new_game()
    for _ply in range(300):
        term = announce_result(board)
        if term:
            if "White" in term:
                return fens, 1
            if "Black" in term:
                return fens, -1
            return fens, 0
        key = compute_zobrist(board)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] >= 3:
            return fens, 0  # threefold
        fens.append(board.to_fen())
        white_to_move = board.side == 1
        eng = nnue if (white_to_move == nnue_is_white) else hand
        uci = eng.bestmove(moves, movetime=movetime)
        if uci is None:
            # engine died/timeout: adjudicate as loss for the mover
            return fens, -1 if white_to_move else 1
        mv = parse_human_move(uci, board)
        if mv is None:
            return fens, -1 if white_to_move else 1  # illegal = loss
        make_move_v2(board, mv)
        moves.append(uci)
    return fens, 0  # 300-ply cap: draw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nnue", required=True)
    ap.add_argument("--games", type=int, default=60)
    ap.add_argument("--movetime", type=int, default=200)
    ap.add_argument("--label-depth", type=int, default=6)
    ap.add_argument("--base-csv", default="training_data_rs.csv")
    ap.add_argument("--out", default="training_data_e2.csv")
    ap.add_argument("--max-label", type=int, default=8000)
    args = ap.parse_args()

    # Validate every input UP FRONT: the game+label loop runs for hours, and a
    # missing file must fail now, not after the work is done (or worse, mine
    # handcrafted-vs-handcrafted games as "NNUE losses" on a bad weights path).
    engine_exe = find_engine_exe()
    if engine_exe is None:
        sys.exit("[mine] Rust engine not built (engine/target*/release/"
                 "yourfish.exe missing; set YOURFISH_EXE to override)")
    if not os.path.exists(args.nnue):
        sys.exit(f"[mine] NNUE weights not found: {args.nnue}")
    if not os.path.exists(args.base_csv):
        sys.exit(f"[mine] base csv not found: {args.base_csv} (pass --base-csv)")

    nnue = ScoringEngine(f'"{engine_exe}" --nnue "{args.nnue}"', "nnue")
    hand = ScoringEngine(f'"{engine_exe}"', "hand")

    mined = []  # (fen, result_white_relative)
    w = l = d = 0
    t0 = time.time()
    for g in range(args.games):
        nnue_is_white = (g % 2 == 0)
        fens, result = play_one_game(nnue, hand, nnue_is_white, args.movetime)
        nnue_score = result if nnue_is_white else -result
        if nnue_score > 0:
            w += 1
        elif nnue_score < 0:
            l += 1
            mined.extend((f, result) for f in fens)  # harvest LOST games only
        else:
            d += 1
        print(f"  game {g+1}/{args.games}: nnue {'W' if nnue_score>0 else 'L' if nnue_score<0 else 'D'}"
              f"  (running {w}-{l}-{d}, mined {len(mined)} pos)", flush=True)

    if len(mined) > args.max_label:
        step = len(mined) / args.max_label
        mined = [mined[int(i * step)] for i in range(args.max_label)]
    print(f"[mine] labeling {len(mined)} positions at depth {args.label_depth}", flush=True)

    rows = []
    for i, (fen, result) in enumerate(mined):
        _mv, score = hand.search_score(fen, args.label_depth)
        if score is None:
            continue
        rows.append((fen, max(-2000, min(2000, score)), result))
        if (i + 1) % 500 == 0:
            print(f"  labeled {i+1}/{len(mined)}", flush=True)

    nnue.quit()
    hand.quit()

    shutil.copyfile(args.base_csv, args.out)
    with open(args.out, "a", encoding="utf-8", newline="") as f:
        for fen, score, result in rows:
            f.write(f"{fen},{score},{result}\n")
    print(f"[mine] done: NNUE {w}-{l}-{d}; {len(rows)} hard rows appended -> {args.out} "
          f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
