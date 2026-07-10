"""Unit tests for the server-side analysis taxonomy (pure functions only).

These cover win%/accuracy math, the chess.com-style move classifier, the
estimated rating, and phase bucketing. They do NOT run the engine, so they are
fast and safe to run alongside other work.

Run:  python test_server_analysis.py
"""
# Moved into tests/ (repo reorg 2026-07-10): run from anywhere - the repo
# root is put on sys.path and made the cwd so root-relative imports and
# data paths (oracles/, book.txt, ...) keep working unchanged.
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.join(_ROOT, 'tools')):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
_os.chdir(_ROOT)
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              errors="replace", line_buffering=True)

import server as s

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        print(f"  PASS: {name}"); PASS += 1
    else:
        print(f"  FAIL: {name}  {detail}"); FAIL += 1


print("=== Server analysis taxonomy tests ===\n")

# ---- win% ----
print("-- _win_pct --")
check("equal position = 50%", abs(s._win_pct(0) - 50.0) < 1e-6, s._win_pct(0))
check("white better > 50%", s._win_pct(200) > 60.0, s._win_pct(200))
check("black better < 50%", s._win_pct(-200) < 40.0, s._win_pct(-200))
check("monotonic", s._win_pct(300) > s._win_pct(0) > s._win_pct(-300))
check("capped at +/-1000cp", abs(s._win_pct(5000) - s._win_pct(1000)) < 1e-9)

# ---- per-move + game accuracy ----
print("-- accuracy --")
check("best move ~100%", abs(s._move_accuracy(0.0) - 100.0) < 0.05, s._move_accuracy(0.0))
check("bigger drop = lower acc", s._move_accuracy(0) > s._move_accuracy(10) > s._move_accuracy(40))
check("huge drop floors at 0", s._move_accuracy(1000.0) == 0.0)
check("no moves -> 100%", s._calc_accuracy([]) == 100.0)
check("all-best -> ~100%", s._calc_accuracy([0, 0, 0]) == 100.0)
check("mixed in (0,100)", 0 < s._calc_accuracy([0, 50]) < 100)

# ---- classification ----
print("-- _classify --")
# args: played_is_best, drop, before_wp, after_wp, second_gap, is_sacrifice, is_book
check("book overrides all", s._classify(True, 0, 90, 90, 0, True, True) == "Book")
check("top move = Best", s._classify(True, 0, 60, 60, 0, False, False) == "Best")
check("top sac = Brilliant", s._classify(True, 0, 70, 70, 0, True, False) == "Brilliant")
check("near-best + only-move = Great", s._classify(False, 1.0, 60, 59, 15.0, False, False) == "Great")
check("near-best ordinary = Excellent", s._classify(False, 1.0, 60, 59, 0.0, False, False) == "Excellent")
check("small drop = Good", s._classify(False, 4.0, 55, 51, 0, False, False) == "Good")
check("moderate = Inaccuracy", s._classify(False, 8.0, 55, 47, 0, False, False) == "Inaccuracy")
check("winning-then-slipped = Miss", s._classify(False, 15.0, 80, 50, 0, False, False) == "Miss")
check("equal-then-worse = Mistake", s._classify(False, 15.0, 50, 35, 0, False, False) == "Mistake")
check("collapse = Blunder", s._classify(False, 40.0, 50, 10, 0, False, False) == "Blunder")
# only-move: best move where every alternative collapses (>=30 gap) -> Great
check("best + only-move = Great", s._classify(True, 0, 70, 70, 35.0, False, False) == "Great")
check("best + modest gap = Best", s._classify(True, 0, 70, 70, 20.0, False, False) == "Best")
check("best + only-move + sac = Brilliant",
      s._classify(True, 0, 70, 70, 35.0, True, False) == "Brilliant")

# ---- turning points ----
print("-- _select_turning_points --")
check("empty -> []", s._select_turning_points([]) == [])
check("below threshold dropped", s._select_turning_points([(0, 5.0), (1, 8.0)]) == [])
check("picks significant in play order",
      s._select_turning_points([(0, 40.0), (3, 20.0), (5, 2.0)]) == [0, 3])
check("limit caps count",
      s._select_turning_points([(0, 20.0), (1, 30.0), (2, 40.0), (3, 50.0)], limit=2) == [2, 3])
check("custom min_drop",
      s._select_turning_points([(0, 12.0), (1, 25.0)], min_drop=20.0) == [1])

# ---- sacrifice detection (uses the real board + SEE) ----
print("-- _detect_sacrifice --")
# Qxd5: queen grabs a pawn defended by the e6 pawn -> SEE loses material -> sac.
SAC_CAP = "4k3/8/4p3/3p4/8/8/8/3QK3 w - - 0 1"
check("losing capture = sacrifice", s._detect_sacrifice(SAC_CAP, "d1d5", 60.0) is True)
# Same idea but pawn is undefended -> a free grab, not a sacrifice.
FREE_CAP = "4k3/8/8/3p4/8/8/8/3QK3 w - - 0 1"
check("winning capture = not sacrifice", s._detect_sacrifice(FREE_CAP, "d1d5", 60.0) is False)
# Nd4: a knight planted on a square attacked by enemy pawns, undefended -> sac.
SAC_QUIET = "4k3/8/8/2p1p3/8/5N2/8/4K3 w - - 0 1"
check("quiet piece offer = sacrifice", s._detect_sacrifice(SAC_QUIET, "f3d4", 60.0) is True)
check("sac but losing afterwards = not brilliant",
      s._detect_sacrifice(SAC_QUIET, "f3d4", 40.0) is False)

# ---- estimated rating ----
print("-- _est_rating --")
check("None -> None", s._est_rating(None) is None)
check("clamped >= 100", s._est_rating(0) == 100)
check("clamped <= 3000", s._est_rating(100) <= 3000)
check("monotonic", s._est_rating(85) > s._est_rating(65) > s._est_rating(45))

# ---- phase bucketing ----
print("-- _phase_of --")
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
check("early = opening", s._phase_of(START, 2) == "opening")
check("low material = endgame", s._phase_of("4k3/8/8/8/8/8/4P3/3QK3 w - - 0 30", 30) == "endgame")
mid = "r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 30"
check("full board, late = middlegame", s._phase_of(mid, 30) == "middlegame")

print()
print(f"=== Results: {PASS} passed, {FAIL} failed ===")
if FAIL:
    sys.exit(1)
