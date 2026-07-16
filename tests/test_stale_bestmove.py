"""Regression for the stale-bestmove race in ab_harness.UciEngine.

A `go` that outruns the caller's timeout is abandoned (bestmove() returns None)
but the engine is still searching and still OWES exactly one bestmove. The old
code drained the queue by emptiness before each search, which is a timing race:
a stale bestmove landing just after the drain is taken as the answer to the NEXT
position, and the engine then lags one ply for the rest of the game. The fix
counts owed bestmoves (_pending) and flushes by count.

This matters most for lichess_bot, whose UciEngineClient wraps this same class
with a tight timeout (movetime + 4s), so it is the caller that actually trips
the race in the wild.

We reproduce it directly: force a timeout on a startpos search, then query a
mate-in-1 from a DIFFERENT fen. A leaked startpos move is illegal there, so the
assertion discriminates a real flush from a lucky one.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.chdir(_ROOT)
from ab_harness import UciEngine, find_engine_exe

fails = 0
def check(name, cond):
    global fails
    print(f"  {'PASS' if cond else 'FAIL'}: {name}")
    if not cond:
        fails += 1


MATE_FEN = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"   # Ra8# = a1a8

exe = find_engine_exe()
if not exe:
    print("SKIP: engine not built (no yourfish.exe) -- build it to run this test")
    sys.exit(0)

print("== stale-bestmove race ==")
e = UciEngine(f"{exe} uci", "t")

# 1) Give up after 0.1s on a 1500ms search: the engine is still searching, so
#    it owes one bestmove that we never read.
m1 = e.bestmove([], movetime=1500, timeout=0.1)
check("timed-out search returns None", m1 is None)
check("timed-out search leaves exactly one owed bestmove", e._pending == 1)

# 2) The next query is a mate-in-1 from a fen. A leaked startpos move (e2e4 or
#    similar) is illegal here; only a real flush can return the mate.
m2 = e.bestmove([], movetime=500, timeout=5.0, start_fen=MATE_FEN)
print(f"  (mate query -> {m2!r}, pending={e._pending}, info={e.last_info!r})")
check("stale move flushed; mate-in-1 found after a timed-out search", m2 == "a1a8")
check("no bestmove owed after a clean answer", e._pending == 0)
check("score reported as mate 1", "mate 1" in e.last_info)

# 3) The flush is a no-op when nothing is owed: back-to-back clean searches must
#    not eat each other's bestmove.
m3 = e.bestmove([], movetime=200, timeout=10.0, start_fen=MATE_FEN)
check("clean search after a clean search still answers", m3 == "a1a8")
check("no bestmove owed after back-to-back clean searches", e._pending == 0)

e.quit()

print(f"\n=== Results: {'ALL PASS' if fails == 0 else str(fails)+' FAILED'} ===")
sys.exit(1 if fails else 0)
