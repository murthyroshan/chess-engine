"""Stockfish-guided weakness hunt: find the positions where YourFish's CHOSEN
move throws away the most centipawns vs Stockfish's best, then cluster them so
the underlying eval/search cause is visible.

For each position P (mover to move):
  E_best = SF's eval of P at depth D          (mover-relative cp)
  m_yf   = YourFish's move at movetime T
  if m_yf == m_sf: loss 0 (agreement)
  else: SF evaluates P after m_yf -> S_opp (opponent-rel); mover-rel = -S_opp,
        so loss = E_best - (-S_opp) = E_best + S_opp    (>= 0, the cp thrown away)

Aggregates + the worst blunders (for eyeballing the pattern). Blunders are
tagged by phase / material / in-check so failures cluster.

Usage:
  python tools/sf_weakness_hunt.py --sf <stockfish.exe> --engine <yourfish.exe> \
      --positions scratchpad_holdout.txt --count 400 --sf-depth 12 --yf-movetime 150
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from ab_harness import UciEngine
from yourfish import Board, is_in_check

CLAMP = 3000
PVAL = {"p": 100, "n": 320, "b": 330, "r": 500, "q": 900}


def parse_score(info):
    """mover-relative cp from an `info ... score cp/mate ...` line; mate -> +/-CLAMP."""
    if not info or " score " not in info:
        return None
    toks = info.split()
    try:
        i = toks.index("score")
    except ValueError:
        return None
    kind = toks[i + 1]
    val = int(toks[i + 2])
    if kind == "cp":
        return max(-CLAMP, min(CLAMP, val))
    if kind == "mate":
        return CLAMP if val > 0 else -CLAMP
    return None


def board_facts(fen):
    """(phase, mover_material_edge, in_check) — light tags for clustering."""
    board_part = fen.split()[0]
    nonpawn = sum(PVAL[c.lower()] for c in board_part
                  if c.lower() in ("n", "b", "r", "q"))
    phase = "opening/mid" if nonpawn > 24 else ("middle" if nonpawn > 12 else "endgame")
    # material edge from the mover's POV
    wm = sum(PVAL[c.lower()] for c in board_part if c in "PNBRQ" and c.lower() in PVAL)
    bm = sum(PVAL[c.lower()] for c in board_part if c in "pnbrq" and c.lower() in PVAL)
    white_to_move = fen.split()[1] == "w"
    edge = (wm - bm) if white_to_move else (bm - wm)
    tag_edge = "up" if edge >= 150 else ("down" if edge <= -150 else "even")
    try:
        b = Board.from_fen(fen) if hasattr(Board, "from_fen") else None
    except Exception:
        b = None
    chk = False
    if b is not None:
        try:
            chk = is_in_check(b, b.side)
        except Exception:
            chk = False
    return phase, tag_edge, chk


def load_fens(path, count):
    allf = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.lower().startswith("fen"):
                continue
            # accept "fen | ... " or "fen,..." or bare fen
            fen = line.split("|")[0].split(",")[0].strip() if ("|" in line or "," in line) else line
            if len(fen.split()) >= 2:
                allf.append(fen)
    if len(allf) <= count:
        return allf
    # even stride across the whole file (consecutive rows are same-game, so a
    # prefix would be highly correlated)
    step = len(allf) / count
    return [allf[int(i * step)] for i in range(count)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--positions", required=True)
    ap.add_argument("--count", type=int, default=400)
    ap.add_argument("--sf-depth", type=int, default=12)
    ap.add_argument("--yf-movetime", type=int, default=150)
    ap.add_argument("--blunder-cp", type=int, default=100, help="loss above this = blunder")
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()

    fens = load_fens(a.positions, a.count)
    print(f"[hunt] {len(fens)} positions | SF depth {a.sf_depth} | YF {a.yf_movetime}ms")

    sf = UciEngine(f'"{a.sf}"', "SF")
    sf._send("setoption name Threads value 1"); sf._send("setoption name Hash value 64")
    sf._send("isready"); sf._wait("readyok", 10)
    yf = UciEngine(f'"{a.engine}"', "YF")

    rows = []
    for i, fen in enumerate(fens):
        m_sf = sf.bestmove([], depth=a.sf_depth, start_fen=fen, timeout=30)
        e_best = parse_score(sf.last_info)
        if m_sf is None or e_best is None:
            continue
        m_yf = yf.bestmove([], movetime=a.yf_movetime, start_fen=fen, timeout=30)
        if m_yf is None:
            continue
        if m_yf == m_sf:
            loss = 0
        else:
            sf.bestmove([m_yf], depth=a.sf_depth, start_fen=fen, timeout=30)
            s_opp = parse_score(sf.last_info)
            if s_opp is None:
                continue
            loss = max(0, e_best + s_opp)
        phase, edge, chk = board_facts(fen)
        rows.append(dict(fen=fen, yf=m_yf, sf=m_sf, loss=loss, e_best=e_best,
                         phase=phase, edge=edge, chk=chk))
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(fens)} scanned")

    sf.quit(); yf.quit()

    if not rows:
        print("no rows scored"); return
    n = len(rows)
    agree = sum(1 for r in rows if r["loss"] == 0)
    blunders = [r for r in rows if r["loss"] >= a.blunder_cp]
    losses = sorted(r["loss"] for r in rows)
    mean_loss = sum(losses) / n
    median = losses[n // 2]

    print("\n==================== SUMMARY ====================")
    print(f"positions        : {n}")
    print(f"move agreement   : {agree} ({100*agree/n:.1f}%)")
    print(f"mean cp lost/move: {mean_loss:.1f}")
    print(f"median cp lost   : {median}")
    print(f"blunders (>= {a.blunder_cp}cp): {len(blunders)} ({100*len(blunders)/n:.1f}%)")

    def bucket(key):
        d = {}
        for r in rows:
            d.setdefault(r[key], []).append(r["loss"])
        return {k: (len(v), sum(v) / len(v)) for k, v in d.items()}

    for key in ("phase", "edge", "chk"):
        print(f"\n mean cp lost by {key}:")
        for k, (cnt, avg) in sorted(bucket(key).items(), key=lambda x: -x[1][1]):
            print(f"   {str(k):12} n={cnt:4}  mean_loss={avg:6.1f}")

    print(f"\n==== worst {a.top} blunders (cp thrown away) ====")
    for r in sorted(rows, key=lambda r: -r["loss"])[:a.top]:
        print(f"  loss {r['loss']:5}  yf {r['yf']:6} sf {r['sf']:6} "
              f"[{r['phase']},{r['edge']},{'chk' if r['chk'] else '---'}]  {r['fen']}")


if __name__ == "__main__":
    main()
