"""Unit tests for the Lens (Phase 9) and Lichess-bot (Phase 11) pure helpers.

These cover the offline, deterministic logic — FEN assembly from a recognised
piece grid, challenge acceptance, time allocation, and rebuilding a board from a
UCI move stream. They do not touch the screen, the network, or run long
searches, so they are fast and parallel-safe.

Run:  python test_lens_lichess.py
"""
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              errors="replace", line_buffering=True)

import lens
import lichess_bot as lb
from yourfish import Board, legal_moves

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        print(f"  PASS: {name}"); PASS += 1
    else:
        print(f"  FAIL: {name}  {detail}"); FAIL += 1


print("=== Lens + Lichess bot tests ===\n")

# ---- Lens: grid -> FEN ----
print("-- lens.grid_to_placement / grid_to_fen --")
START_GRID = [
    list("rnbqkbnr"),
    list("pppppppp"),
    list("........"),
    list("........"),
    list("........"),
    list("........"),
    list("PPPPPPPP"),
    list("RNBQKBNR"),
]
check("start grid placement",
      lens.grid_to_placement(START_GRID) == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR")
check("empty grid -> all eights",
      lens.grid_to_placement([["."] * 8 for _ in range(8)]) == "8/8/8/8/8/8/8/8")
check("None means empty",
      lens.grid_to_placement([[None] * 8 for _ in range(8)]) == "8/8/8/8/8/8/8/8")

cfg = lens.LensConfig(castling="KQkq")
check("full start FEN", lens.grid_to_fen(START_GRID, cfg) == lens.STARTPOS_FEN)
check("default config side/clock",
      lens.grid_to_fen([["."] * 8 for _ in range(8)]).endswith(" w - - 0 1"))

# orientation: a lone king top-left flips to bottom-right
K_TL = [["K"] + ["."] * 7] + [["."] * 8 for _ in range(7)]
check("not flipped: king on a8", lens.grid_to_placement(K_TL) == "K7/8/8/8/8/8/8/8")
check("flipped: rotated 180", lens.grid_to_placement(K_TL, flipped=True) == "8/8/8/8/8/8/8/7K")

# validation
def raises(fn):
    try:
        fn(); return False
    except Exception:
        return True

check("bad grid size raises", raises(lambda: lens.grid_to_placement([["."] * 8] * 7)))
check("bad cell value raises", raises(lambda: lens.grid_to_placement(
    [["X"] + ["."] * 7] + [["."] * 8 for _ in range(7)])))
check("bad side_to_move raises",
      raises(lambda: lens.grid_to_fen(START_GRID, lens.LensConfig(side_to_move="x"))))

# every Lens FEN must be engine-parseable
b = Board(); b.parse_fen(lens.grid_to_fen(START_GRID, cfg))
check("lens FEN parses in engine", b.side == 1)

# ---- Lichess: challenge acceptance ----
print("-- lichess_bot.should_accept_challenge --")
def challenge(variant="standard", rated=False, tc_type="clock", limit=300):
    c = {"variant": {"key": variant}, "rated": rated}
    if tc_type is not None:
        c["timeControl"] = {"type": tc_type, "limit": limit, "increment": 0}
    return c

check("standard casual clock accepted", lb.should_accept_challenge(challenge()) is True)
check("rated rejected by default", lb.should_accept_challenge(challenge(rated=True)) is False)
check("rated accepted when allowed",
      lb.should_accept_challenge(challenge(rated=True), lb.BotConfig(accept_rated=True)) is True)
check("unknown variant rejected", lb.should_accept_challenge(challenge(variant="chess960")) is False)
check("correspondence (no clock) rejected",
      lb.should_accept_challenge(challenge(tc_type="unlimited")) is False)
check("too-fast rejected", lb.should_accept_challenge(challenge(limit=10)) is False)
check("too-slow rejected", lb.should_accept_challenge(challenge(limit=99999)) is False)
check("malformed payload rejected", lb.should_accept_challenge({}) is False)

# ---- Lichess: time allocation ----
print("-- lichess_bot.clock_to_movetime --")
check("mid clock budgets ~1/30",
      lb.clock_to_movetime(60000, 60000, 0, 0, "w") == 1800)
check("uses our own clock, not opponent's",
      lb.clock_to_movetime(60000, 1000, 0, 0, "w")
      != lb.clock_to_movetime(1000, 60000, 0, 0, "w"))
check("low time clamps to min",
      lb.clock_to_movetime(100, 100, 0, 0, "w") == lb.BotConfig().min_movetime_ms)
check("huge clock clamps to max",
      lb.clock_to_movetime(6000000, 6000000, 0, 0, "w") == lb.BotConfig().max_movetime_ms)
check("increment increases budget",
      lb.clock_to_movetime(60000, 60000, 5000, 5000, "w")
      > lb.clock_to_movetime(60000, 60000, 0, 0, "w"))
check("bad side raises", raises(lambda: lb.clock_to_movetime(1, 1, 0, 0, "x")))

# ---- Lichess: rebuild board from UCI stream ----
print("-- lichess_bot.moves_to_board --")
empty_board = lb.moves_to_board("")
check("empty stream = startpos, white to move", empty_board.side == 1)
two_ply = lb.moves_to_board("e2e4 e7e5")
check("two plies -> white to move again", two_ply.side == 1)
check("board still has legal moves", len(legal_moves(two_ply)) > 0)
check("illegal move in stream raises", raises(lambda: lb.moves_to_board("e2e5")))

# ---- Lichess: colour detection ----
print("-- lichess_bot.my_side --")
check("we are white when ids match", lb.my_side("fish", "fish") == "w")
check("we are black otherwise", lb.my_side("someone", "fish") == "b")

print()
print(f"=== Results: {PASS} passed, {FAIL} failed ===")
if FAIL:
    sys.exit(1)
