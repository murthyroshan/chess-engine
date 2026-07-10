"""
analysis_bench.py -- Analysis-QUALITY benchmark for YourFish.

Where `ab_harness.py` measures *playing strength* (Elo, via self-play), this
measures how good YourFish's post-game **analysis** is -- the "ground truth" it
produces for each position, which every move classification and accuracy number
depends on. It has two independent modes:

  calibrate   Fit the win%% curve to YOUR engine's eval scale.
              Reads (fen, score, result) triples (default: training_data.csv),
              fits win%% = 100 / (1 + e^(-k*cp)) by minimising log-loss, and
              compares the fitted k against the Lichess constant the server
              currently hard-codes (0.00368208 in server._win_pct). No external
              dependency -- runs today off self-play data.

  agree       Grade YourFish's analysis against a stronger reference engine
              (Stockfish, over UCI). For each position it compares YourFish's
              analyse_position() best move + eval to Stockfish's, reporting:
                * top-1 / top-3 best-move agreement
                * mean/median eval error |yf_cp - sf_cp| (White POV, capped)
                * winner-sign agreement
              This is the analysis analog of A/B self-play: a single number you
              can tune ground-truth depth / eval / calibration against.

Typical uses
------------
  # Calibration curve from self-play data (no Stockfish needed):
  python analysis_bench.py calibrate

  # Best-move / eval agreement vs Stockfish (auto-detected under tools/):
  python analysis_bench.py agree --positions 80 --ref-depth 22

  # Point at a specific Stockfish and grade at the server's real analysis budget:
  python analysis_bench.py agree --stockfish tools/stockfish/.../stockfish.exe \
      --yf-depth 14 --yf-time 4.0 --positions 60

Notes
-----
* YourFish is graded through the SAME analyse_position() the server's analysis
  worker calls, so this measures the real pipeline, not a UCI wrapper.
* Stockfish scores are relative to the side to move; we fold them to White POV
  (like analyse_position's score) before comparing.
* `--ref-depth` is a knob: 22 is the sweet spot (strong + fast); raising it past
  ~24 refines a reference already far stronger than YourFish -- diminishing
  returns when grading a weaker engine.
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

import os
import re
import sys
import csv
import glob
import math
import time
import queue
import random
import argparse
import threading
import subprocess

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from yourfish import (
    Board, legal_moves, is_in_check, analyse_position, SearchState,
)

LICHESS_K = 0.00368208          # server._win_pct's hard-coded constant
CP_CAP = 1000.0                 # eval domain cap (matches server._win_pct)


# ===========================================================================
# win% curve fitting (calibrate mode)
# ===========================================================================

def win_pct(cp, k):
    """win% (0..100) for a White-POV centipawn eval under logistic constant k.
    Identical shape to server._win_pct when k = LICHESS_K."""
    c = max(-CP_CAP, min(CP_CAP, float(cp)))
    return 100.0 / (1.0 + math.exp(-k * c))


def _log_loss(pairs, k):
    """Mean binary log-loss of win_pct(cp,k)/100 against target win-prob."""
    eps = 1e-9
    tot = 0.0
    for cp, target in pairs:
        p = win_pct(cp, k) / 100.0
        p = min(1.0 - eps, max(eps, p))
        tot += -(target * math.log(p) + (1.0 - target) * math.log(1.0 - p))
    return tot / len(pairs) if pairs else float("inf")


def fit_k(pairs, lo=1e-4, hi=1.2e-2):
    """Fit the logistic constant k by log-loss minimisation over (cp, target)
    pairs, where target is the realised win-probability in [0,1] (loss=0,
    draw=0.5, win=1). Coarse grid then local refine -- no scipy dependency."""
    best_k, best_l = lo, float("inf")
    # coarse sweep
    steps = 240
    for i in range(steps + 1):
        k = lo + (hi - lo) * i / steps
        l = _log_loss(pairs, k)
        if l < best_l:
            best_l, best_k = l, k
    # local refine around the best grid point
    span = (hi - lo) / steps
    for _ in range(40):
        span *= 0.5
        for k in (best_k - span, best_k + span):
            if k <= 0:
                continue
            l = _log_loss(pairs, k)
            if l < best_l:
                best_l, best_k = l, k
    return best_k, best_l


def load_calibration_pairs(path):
    """Read (fen, score, result) rows -> [(cp_stm, winprob_stm)].

    In this data both `score` and `result` are from the SIDE-TO-MOVE's point of
    view (verified: folding to a single POV makes the curve monotonic), so we can
    fit directly without flipping -- the logistic constant k is POV-independent.
    result encoding: 1 win / 0 draw / -1 loss (for the side to move).
    """
    pairs = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                cp = float(row["score"])
                res = int(row["result"])
            except (KeyError, ValueError, TypeError):
                continue
            target = {1: 1.0, 0: 0.5, -1: 0.0}.get(res)
            if target is None:
                continue
            pairs.append((cp, target))
    return pairs


def calibration_table(pairs, ks, bucket=100):
    """Realised win% vs predicted win% per centipawn bucket, for each k in `ks`.
    Returns list of (bucket_center, n, actual_pct, {k: predicted_pct})."""
    from collections import defaultdict
    buckets = defaultdict(list)
    for cp, target in pairs:
        c = max(-CP_CAP, min(CP_CAP, cp))
        b = round(c / bucket) * bucket
        buckets[b].append(target)
    rows = []
    for b in sorted(buckets):
        vals = buckets[b]
        actual = 100.0 * sum(vals) / len(vals)
        preds = {k: win_pct(b, k) for k in ks}
        rows.append((b, len(vals), actual, preds))
    return rows


def run_calibrate(args):
    path = args.data
    if not os.path.exists(path):
        print(f"[calibrate] no data file: {path}", file=sys.stderr)
        return 1
    pairs = load_calibration_pairs(path)
    if not pairs:
        print(f"[calibrate] no usable (score,result) rows in {path}", file=sys.stderr)
        return 1
    if args.max_rows and len(pairs) > args.max_rows:
        random.seed(args.seed)
        pairs = random.sample(pairs, args.max_rows)

    fitted_k, fitted_loss = fit_k(pairs)
    lich_loss = _log_loss(pairs, LICHESS_K)

    print("\n" + "=" * 66)
    print(f"  CALIBRATION  ({len(pairs)} positions from {os.path.basename(path)})")
    print("=" * 66)
    print(f"  Lichess constant k = {LICHESS_K:.6f}   log-loss {lich_loss:.4f}")
    print(f"  Fitted   constant k = {fitted_k:.6f}   log-loss {fitted_loss:.4f}")
    improve = (lich_loss - fitted_loss) / lich_loss * 100 if lich_loss else 0.0
    print(f"  Log-loss improvement: {improve:+.1f}%")
    # Interpret: what win% each curve assigns at a few evals
    print("\n  eval(cp)   actual   Lichess-pred   fitted-pred")
    for b, n, actual, preds in calibration_table(pairs, [LICHESS_K, fitted_k], bucket=200):
        if n < 30:
            continue
        print(f"   {b:+6d}    {actual:5.1f}%     {preds[LICHESS_K]:5.1f}%        "
              f"{preds[fitted_k]:5.1f}%   (n={n})")
    print("=" * 66)
    print(f"  -> To apply: set k in server._win_pct from {LICHESS_K:.6f} "
          f"to ~{fitted_k:.6f}")
    print("=" * 66 + "\n")
    return 0


# ===========================================================================
# Stockfish oracle (agree mode)
# ===========================================================================

def find_stockfish():
    """Locate a Stockfish binary: env var, then tools/, then PATH-ish names."""
    env = os.environ.get("STOCKFISH")
    if env and os.path.exists(env):
        return env
    for pat in ("tools/**/stockfish*.exe", "tools/**/stockfish*",
                "stockfish*.exe", "stockfish"):
        hits = [h for h in glob.glob(os.path.join(_HERE, pat), recursive=True)
                if os.path.isfile(h)]
        if hits:
            return hits[0]
    return None


class Stockfish:
    """Minimal UCI driver for Stockfish with FEN + MultiPV eval extraction."""

    def __init__(self, path, hash_mb=256, threads=4, multipv=3):
        self.multipv = multipv
        self.proc = subprocess.Popen(
            [path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1, cwd=_HERE,
        )
        self._q = queue.Queue()
        threading.Thread(target=self._reader, daemon=True).start()
        self._send("uci"); self._wait("uciok", 15)
        self._send(f"setoption name Hash value {hash_mb}")
        self._send(f"setoption name Threads value {threads}")
        self._send(f"setoption name MultiPV value {multipv}")
        self._send("isready"); self._wait("readyok", 15)

    def _reader(self):
        try:
            for line in self.proc.stdout:
                self._q.put(line.strip())
        except Exception:
            pass

    def _send(self, s):
        self.proc.stdin.write(s + "\n"); self.proc.stdin.flush()

    def _wait(self, token, timeout):
        end = time.time() + timeout
        while time.time() < end:
            try:
                line = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            if line == token or line.startswith(token):
                return
        raise TimeoutError(f"stockfish never sent '{token}'")

    def analyse(self, fen, depth, timeout=60.0):
        """Return (best_moves_white_povlist, best_cp_white). Sends the FEN, runs
        `go depth`, and reads the final `info` line per MultiPV index.

        best_moves is the ordered list of first-PV moves (top-1..top-N, UCI),
        best_cp_white is the score of the #1 line, folded to White POV.
        """
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        black_to_move = (fen.split(" ")[1] == "b") if len(fen.split(" ")) > 1 else False
        self._send(f"position fen {fen}")
        self._send(f"go depth {depth}")
        # Track the last-seen (score, first_move) per multipv index.
        pv_info = {}
        end = time.time() + timeout
        while time.time() < end:
            try:
                line = self._q.get(timeout=0.25)
            except queue.Empty:
                if self.proc.poll() is not None:
                    break
                continue
            if line.startswith("bestmove"):
                break
            if not line.startswith("info ") or " pv " not in line:
                continue
            info = _parse_info(line)
            if info is None:
                continue
            idx, cp_stm, first = info
            cp_white = cp_stm if not black_to_move else -cp_stm
            pv_info[idx] = (cp_white, first)
        if not pv_info:
            return [], None
        ordered = [pv_info[i] for i in sorted(pv_info)]
        best_moves = [m for _, m in ordered]
        best_cp_white = ordered[0][0]
        return best_moves, best_cp_white

    def quit(self):
        try:
            self._send("quit"); self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


_MATE_CP = 100000


def _parse_info(line):
    """Parse a Stockfish `info ... multipv M ... score cp/mate V ... pv m1 ...`
    line -> (multipv_index, score_cp_side_to_move, first_move_uci) or None."""
    toks = line.split()
    try:
        idx = int(toks[toks.index("multipv") + 1]) if "multipv" in toks else 1
        si = toks.index("score")
        kind, val = toks[si + 1], int(toks[si + 2])
        if kind == "mate":
            cp = (_MATE_CP - abs(val)) * (1 if val > 0 else -1)
        else:
            cp = val
        pv_i = toks.index("pv")
        first = toks[pv_i + 1]
    except (ValueError, IndexError):
        return None
    return idx, cp, first


# ===========================================================================
# YourFish analysis wrapper
# ===========================================================================

def yourfish_analyse(fen, max_depth, time_limit):
    """YourFish's own analysis for `fen`: (best_uci, best_cp_white) via the same
    analyse_position() the server's analysis worker uses. None if no move."""
    b = Board(); b.parse_fen(fen)
    res = analyse_position(b, max_depth=max_depth, time_limit=time_limit,
                           state=SearchState())
    if not res:
        return None, None
    return str(res[0]["move"]), res[0]["score"]


# ===========================================================================
# position sampling
# ===========================================================================

def sample_positions(path, n, seed, min_pieces=3):
    """Sample up to n distinct, non-terminal FENs from a (fen,...) CSV."""
    seen = set(); fens = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            fen = (row.get("fen") or "").strip()
            if not fen or fen in seen:
                continue
            seen.add(fen)
            fens.append(fen)
    random.seed(seed)
    random.shuffle(fens)
    out = []
    for fen in fens:
        try:
            b = Board(); b.parse_fen(fen)
        except Exception:
            continue
        if not legal_moves(b):
            continue                       # skip mate/stalemate positions
        out.append(fen)
        if len(out) >= n:
            break
    return out


# ===========================================================================
# agreement metrics
# ===========================================================================

def eval_error(yf_cp, sf_cp):
    """|yf - sf| with both clamped to the win% domain (mates don't dominate)."""
    a = max(-CP_CAP, min(CP_CAP, yf_cp))
    b = max(-CP_CAP, min(CP_CAP, sf_cp))
    return abs(a - b)


def winner_sign(cp, deadband=50):
    """-1 / 0 / +1 for who's better, with a deadband treated as 'equal'."""
    if cp > deadband:
        return 1
    if cp < -deadband:
        return -1
    return 0


def run_agree(args):
    sf_path = args.stockfish or find_stockfish()
    if not sf_path:
        print("[agree] no Stockfish binary found (set --stockfish or $STOCKFISH, "
              "or put it under tools/).", file=sys.stderr)
        return 2
    if not os.path.exists(args.data):
        print(f"[agree] no position source: {args.data}", file=sys.stderr)
        return 1

    fens = sample_positions(args.data, args.positions, args.seed)
    if not fens:
        print("[agree] no usable positions sampled.", file=sys.stderr)
        return 1

    print(f"[agree] {len(fens)} positions | YourFish depth={args.yf_depth} "
          f"time={args.yf_time}s | Stockfish depth={args.ref_depth} "
          f"(hash={args.hash}MB threads={args.threads} multipv={args.multipv})")
    print(f"[agree] stockfish: {sf_path}")

    sf = Stockfish(sf_path, hash_mb=args.hash, threads=args.threads,
                   multipv=args.multipv)
    top1 = top3 = sign_agree = 0
    errs = []
    graded = 0
    t0 = time.time()
    try:
        for i, fen in enumerate(fens, 1):
            yf_move, yf_cp = yourfish_analyse(fen, args.yf_depth, args.yf_time)
            if yf_move is None:
                continue
            sf_moves, sf_cp = sf.analyse(fen, args.ref_depth)
            if not sf_moves or sf_cp is None:
                continue
            graded += 1
            is_t1 = (yf_move == sf_moves[0])
            is_t3 = (yf_move in sf_moves[:3])
            top1 += is_t1; top3 += is_t3
            err = eval_error(yf_cp, sf_cp); errs.append(err)
            if winner_sign(yf_cp) == winner_sign(sf_cp):
                sign_agree += 1
            if args.verbose:
                tag = "T1" if is_t1 else ("T3" if is_t3 else "--")
                print(f"  {i:3d}/{len(fens)} {tag}  yf={yf_move} sf={sf_moves[0]} "
                      f"| yf_cp={yf_cp:+5.0f} sf_cp={sf_cp:+5.0f} d={err:.0f}")
    finally:
        sf.quit()

    if not graded:
        print("[agree] graded 0 positions.", file=sys.stderr)
        return 1
    errs.sort()
    mean_err = sum(errs) / len(errs)
    med_err = errs[len(errs) // 2]
    print("\n" + "=" * 60)
    print(f"  ANALYSIS AGREEMENT vs Stockfish (depth {args.ref_depth})")
    print("=" * 60)
    print(f"  Positions graded : {graded}")
    print(f"  Top-1 best move  : {100.0*top1/graded:5.1f}%  ({top1}/{graded})")
    print(f"  Top-3 best move  : {100.0*top3/graded:5.1f}%  ({top3}/{graded})")
    print(f"  Winner-sign agree: {100.0*sign_agree/graded:5.1f}%  ({sign_agree}/{graded})")
    print(f"  Eval error (cp)  : mean {mean_err:5.1f}   median {med_err:5.1f}")
    print("=" * 60)
    print(f"[agree] done in {time.time()-t0:.1f}s")
    return 0


# ===========================================================================
# CLI
# ===========================================================================

def main():
    p = argparse.ArgumentParser(description="YourFish analysis-quality benchmark")
    sub = p.add_subparsers(dest="mode", required=True)

    c = sub.add_parser("calibrate", help="fit the win%% curve from self-play data")
    c.add_argument("--data", default=os.path.join(_HERE, "training_data.csv"))
    c.add_argument("--max-rows", type=int, default=40000,
                   help="cap rows used for the fit (0 = all)")
    c.add_argument("--seed", type=int, default=1)
    c.set_defaults(func=run_calibrate)

    a = sub.add_parser("agree", help="best-move/eval agreement vs Stockfish")
    a.add_argument("--stockfish", default=None, help="path to stockfish (auto-detect if omitted)")
    a.add_argument("--data", default=os.path.join(_HERE, "training_data.csv"),
                   help="CSV with a 'fen' column to sample positions from")
    a.add_argument("--positions", type=int, default=80)
    a.add_argument("--ref-depth", type=int, default=22)
    a.add_argument("--yf-depth", type=int, default=12)
    a.add_argument("--yf-time", type=float, default=1.0)
    a.add_argument("--multipv", type=int, default=3)
    a.add_argument("--hash", type=int, default=256)
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--verbose", action="store_true")
    a.set_defaults(func=run_agree)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main() or 0)
