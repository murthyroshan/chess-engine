"""Tablebase integration: <=7 pieces is SOLVED, so the engine never sees it.

This sits directly in the move path (play_game asks the tablebase BEFORE the
engine), so its failure modes matter more than its successes: every one must
fall through to the engine rather than cost us a move. The positions below are
the real endgames we threw away before this existed.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)

import lichess_bot as lb  # noqa: E402

_fail = 0


def check(name, cond):
    global _fail
    if cond:
        print(f"  PASS: {name}")
    else:
        _fail += 1
        print(f"  FAIL: {name}")


# The RatKing game: a won R-vs-pawn ending we STALEMATED because the king
# walked away from the pawn. The tablebase says every king move here wins.
TB_FEN = "8/8/8/4p3/4k3/2Rp3P/2pK4/8 b - - 0 66"
# The bfiedler game: rook vs pawn, lost to three bad king moves.
TB_FEN2 = "8/8/8/8/8/6k1/5p2/5K1R w - - 0 80"

_calls = []


def _ok(url):
    _calls.append(url)
    return {"moves": [{"uci": "e4f3", "san": "Kf3", "category": "win"}]}


def _boom(url):
    raise RuntimeError("network down")


print("-- piece_count --")
check("startpos has 32 pieces", lb.piece_count(lb.STARTPOS_FEN) == 32)
check("7-piece endgame counted right", lb.piece_count(TB_FEN) == 7)
check("4-piece endgame counted right", lb.piece_count(TB_FEN2) == 4)

print("\n-- tablebase gating --")
check("answers a 7-piece endgame", lb.tablebase_move(TB_FEN, session=_ok) == "e4f3")
check("NOT queried in the middlegame",
      lb.tablebase_move(lb.STARTPOS_FEN, session=_ok) is None and len(_calls) == 1)

print("\n-- every failure falls through to the engine --")
check("network failure -> None", lb.tablebase_move(TB_FEN, session=_boom) is None)
check("empty answer -> None",
      lb.tablebase_move(TB_FEN, session=lambda u: {"moves": []}) is None)
check("junk answer -> None",
      lb.tablebase_move(TB_FEN, session=lambda u: {"nope": 1}) is None)
check("move without uci -> None",
      lb.tablebase_move(TB_FEN, session=lambda u: {"moves": [{"san": "Kf3"}]}) is None)

# Live check (skipped offline): the real API must still answer these two.
print("\n-- live lichess tablebase (skipped if offline) --")
try:
    live1 = lb.tablebase_move(TB_FEN)
    live2 = lb.tablebase_move(TB_FEN2)
    check("live: RatKing position returns a winning king move",
          live1 in ("e4f3", "e4d4", "e4f4", "e4d5", "e4e3", "e4d3"))
    check("live: bfiedler R-vs-P returns a move", bool(live2))
except Exception as e:  # noqa: BLE001
    print(f"  SKIP: offline ({e!r})")

print(f"\n=== Results: {'all passed' if _fail == 0 else str(_fail) + ' FAILED'} ===")
sys.exit(1 if _fail else 0)
