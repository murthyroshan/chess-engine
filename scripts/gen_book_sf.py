"""Generate a principled opening book with Stockfish as the reference.

BFS from the start position: at each position, ask Stockfish (MultiPV) for
its strongest moves at a solid depth, keep those within a small centipawn
margin of the best, and expand the resulting positions. The moves are
world-class theory; the book file is our own simple format (no polyglot
parser, no external file, no licensing), read by the engine behind OwnBook:

  <four-field-fen>|<uci1> <uci2> ...

Usage:
  python scripts/gen_book_sf.py --sf <stockfish> --out book.txt \
      --depth 16 --multipv 3 --margin 40 --max-ply 12 --max-entries 500
"""
import argparse
import collections
import os
import queue as qmod
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from ab_harness import UciEngine, _find_legal
from yourfish import Board, make_move_v2

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
MATE = 30000


class SfBook(UciEngine):
    def top_moves(self, fen, depth, multipv):
        """Deepest MultiPV lines: list of (score_cp_stm, first_uci)."""
        self._send(f"setoption name MultiPV value {multipv}")
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except qmod.Empty:
                break
        self._send(f"position fen {fen}")
        self._send(f"go depth {depth}")
        best = {}   # multipv index -> (depth, score, move)
        end = time.time() + 30
        while time.time() < end:
            try:
                line = self._q.get(timeout=0.25)
            except qmod.Empty:
                if self.proc.poll() is not None:
                    break
                continue
            if line.startswith("bestmove"):
                break
            if not line.startswith("info ") or " multipv " not in line:
                continue
            toks = line.split()
            try:
                d = int(toks[toks.index("depth") + 1])
                mpv = int(toks[toks.index("multipv") + 1])
                si = toks.index("score")
                kind, val = toks[si + 1], int(toks[si + 2])
                score = val if kind == "cp" else (MATE - abs(val)) * (1 if val > 0 else -1)
                mv = toks[toks.index("pv") + 1]
            except (ValueError, IndexError):
                continue
            prev = best.get(mpv)
            if prev is None or d >= prev[0]:
                best[mpv] = (d, score, mv)
        out = [(s, m) for (_, s, m) in best.values()]
        out.sort(key=lambda x: -x[0])
        return out


def child_fen(fen, uci):
    b = Board()
    b.parse_fen(fen)
    mv = _find_legal(b, uci)
    if mv is None:
        return None
    make_move_v2(b, mv)
    return b.to_fen()


def key4(fen):
    return " ".join(fen.split()[:4])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", default=os.environ.get("SF_EXE"))
    ap.add_argument("--out", default=os.path.join(REPO, "book.txt"))
    ap.add_argument("--depth", type=int, default=16)
    ap.add_argument("--multipv", type=int, default=3)
    ap.add_argument("--margin", type=int, default=40)
    ap.add_argument("--max-ply", type=int, default=12)
    ap.add_argument("--max-entries", type=int, default=500)
    a = ap.parse_args()
    if not a.sf or not os.path.exists(a.sf):
        sys.exit("--sf (or SF_EXE) must point at a Stockfish binary")

    eng = SfBook(f'"{a.sf}"', "SF")
    eng._send("setoption name Threads value 2")
    eng._send("setoption name Hash value 256")
    eng._send("isready")
    eng._wait("readyok", 10)

    book = {}
    seen = set()
    dq = collections.deque([(START_FEN, 0)])
    seen.add(key4(START_FEN))
    t0 = time.time()
    try:
        while dq and len(book) < a.max_entries:
            fen, ply = dq.popleft()
            if ply >= a.max_ply:
                continue
            tops = eng.top_moves(fen, a.depth, a.multipv)
            if not tops:
                continue
            bestsc = tops[0][0]
            kept = [m for (s, m) in tops if bestsc - s <= a.margin and s > -MATE + 1]
            if not kept:
                continue
            book[key4(fen)] = kept
            if len(book) % 25 == 0:
                print(f"[book] {len(book)}/{a.max_entries} entries, "
                      f"queue {len(dq)}, {time.time()-t0:.0f}s", flush=True)
            for mv in kept:
                cf = child_fen(fen, mv)
                if cf and key4(cf) not in seen:
                    seen.add(key4(cf))
                    dq.append((cf, ply + 1))
    finally:
        eng.quit()

    with open(a.out, "w", encoding="utf-8", newline="") as f:
        f.write(f"# Stockfish-generated opening book (depth {a.depth}, "
                f"MultiPV {a.multipv}, margin {a.margin}cp, max ply "
                f"{a.max_ply}). {len(book)} positions.\n")
        for k in sorted(book):
            f.write(f"{k}|{' '.join(book[k])}\n")
    print(f"[book] DONE {len(book)} positions -> {a.out} "
          f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
