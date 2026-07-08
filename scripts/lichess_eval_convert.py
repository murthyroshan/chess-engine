"""Lichess evaluations database -> YourFish training CSV (Stockfish teacher).

Streams lichess_db_eval.jsonl.zst (CC0, ~395M positions evaluated by deep
Stockfish) and converts to the trainer's `fen,score,result` format:
  score  = side-to-move-relative centipawns, clamped to +/-2000
  result = score-derived pseudo-result (White POV, clamp(cp_white/600, -1, 1))
           so the trainer's 0.6*score + 0.4*result*stm*600 target stays ~= the
           teacher's evaluation (there is no game outcome for these positions)

Filters (the E-series lessons + the bank-v1 lesson):
  - deepest eval only, and only if depth >= --min-depth (teacher quality)
  - QUIET only: skip positions in check and positions whose PV starts with a
    capture/promotion (search-resolved tactics poison a static evaluator)
  - NO mate rows and no |cp| > 1000: bank v1 kept mates as +/-2000 clamps
    (21% of all rows!) and training plateaued at ~600cp val RMSE chasing
    unlearnable search-only facts

Streaming means a run that wants N rows downloads only the archive prefix
that yields N rows — never the whole file. --skip resumes deeper into the
archive across chained runs.

Usage:
  python scripts/lichess_eval_convert.py --out teacher.csv --max-rows 200000
  python scripts/lichess_eval_convert.py --local sample.jsonl --out t.csv
"""
import argparse
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from yourfish import EMPTY, Board, is_in_check, parse_human_move  # noqa: E402

URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"


def best_eval(evals):
    """Deepest evaluation entry, its first PV."""
    if not evals:
        return None
    e = max(evals, key=lambda x: x.get("depth", 0))
    pvs = e.get("pvs") or []
    if not pvs:
        return None
    return e.get("depth", 0), pvs[0]


def convert_line(line, min_depth):
    """One JSONL line -> (fen6, score_stm, result_white) or None (filtered)."""
    try:
        d = json.loads(line)
    except json.JSONDecodeError:
        return None
    fen = (d.get("fen") or "").strip()
    got = best_eval(d.get("evals"))
    if not fen or not got:
        return None
    depth, pv = got
    if depth < min_depth:
        return None
    if "cp" in pv:
        cp_white = int(pv["cp"])
    else:
        # Mate scores (21% of the DB!) are search facts, not static-eval
        # facts: a quiet-looking position that is mate-in-12 teaches a
        # static evaluator nothing but noise. Measured: keeping them as
        # +/-2000 clamps stalled training at ~600cp val RMSE.
        return None
    if abs(cp_white) > 1000:
        return None  # hopeless positions add little; extreme labels distort
    parts = fen.split()
    if len(parts) < 4:
        return None
    fen6 = " ".join(parts[:4]) + " 0 1"
    board = Board()
    try:
        board.parse_fen(fen6)
    except Exception:  # noqa: BLE001 - malformed exports exist; skip them
        return None
    # Quiet filter 1: side to move in check = tactics in progress.
    if is_in_check(board, board.side):
        return None
    # Quiet filter 2: teacher's best move is a capture/promotion.
    first = (pv.get("line") or "").split()
    if first:
        mv = parse_human_move(first[0], board)
        if mv is None:
            return None  # PV/board disagreement: distrust the row
        if mv.captured != EMPTY or mv.promotion != EMPTY:
            return None
    stm = 1 if parts[1] == "w" else -1
    score_stm = max(-2000, min(2000, cp_white * stm))
    result_white = max(-1.0, min(1.0, cp_white / 600.0))
    return fen6, score_stm, round(result_white, 3)


def open_stream(local=None):
    if local:
        if local.endswith(".zst"):
            import zstandard
            fh = open(local, "rb")
            return io.TextIOWrapper(
                zstandard.ZstdDecompressor(max_window_size=2 ** 31)
                .stream_reader(fh), encoding="utf-8")
        return open(local, encoding="utf-8")
    import requests
    import zstandard
    r = requests.get(URL, stream=True, timeout=60)
    r.raise_for_status()
    r.raw.decode_content = False
    return io.TextIOWrapper(
        zstandard.ZstdDecompressor(max_window_size=2 ** 31)
        .stream_reader(r.raw), encoding="utf-8")


def convert(out, max_rows, skip=0, min_depth=20, local=None, append=False,
            max_seconds=0, log=print):
    """Stream + convert. Returns (rows_written, lines_consumed_total)."""
    import time
    t0 = time.time()
    mode = "a" if append and os.path.exists(out) else "w"
    written = 0
    consumed = 0
    with open_stream(local) as stream, open(out, mode, encoding="utf-8",
                                            newline="") as f:
        if mode == "w":
            f.write("fen,score,result\n")
        for line in stream:
            consumed += 1
            if consumed <= skip:
                continue
            row = convert_line(line, min_depth)
            if row is None:
                continue
            fen6, score, result = row
            if "," in fen6:
                continue  # FEN with a comma would corrupt the CSV
            f.write(f"{fen6},{score},{result}\n")
            written += 1
            if written % 20000 == 0:
                log(f"[convert] {written}/{max_rows} rows "
                    f"({consumed} lines in, {time.time()-t0:.0f}s)")
            if written >= max_rows:
                break
            if max_seconds and time.time() - t0 > max_seconds:
                log("[convert] time budget hit")
                break
    log(f"[convert] done: {written} rows from {consumed} lines "
        f"({time.time()-t0:.0f}s)")
    return written, consumed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-rows", type=int, default=200_000)
    ap.add_argument("--skip", type=int, default=0,
                    help="archive lines to skip (resume offset)")
    ap.add_argument("--min-depth", type=int, default=20)
    ap.add_argument("--local", default=None,
                    help="read a local .jsonl/.jsonl.zst instead of the URL")
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=0)
    a = ap.parse_args()
    convert(a.out, a.max_rows, a.skip, a.min_depth, a.local, a.append,
            a.max_seconds)
