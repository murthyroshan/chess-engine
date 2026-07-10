"""Automated tests for YourFish chess engine.

Run directly:  python test_yourfish.py
Exits non-zero if any check fails.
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

# Force UTF-8 so the board symbols print cleanly on every platform.
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8',
                              errors='replace', line_buffering=True)

import threading

from yourfish import (
    Board, Move, SearchState, EMPTY, wP, wN, wB, wR, wQ, wK,
    bP, bN, bB, bR, bQ, bK,
    make_move, unmake_move, legal_moves, is_in_check,
    evaluate, search, parse_human_move, static_exchange_eval,
    sq, rank_of, file_of, square_name, square_from_name,
    TimeManager,
)

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        print(f"  PASS: {name}")
        PASS += 1
    else:
        print(f"  FAIL: {name}  {detail}")
        FAIL += 1


START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

print("=== YourFish Test Suite ===\n")

# ----------------------------------------------------------------
print("-- Board / FEN --")
b = Board()
b.parse_fen(START_FEN)
check("FEN round-trip", b.to_fen() == START_FEN, b.to_fen())
check("Side to move: White", b.side == 1)
check("Castling all true", all(b.castling))
check("EP square None", b.ep_square is None)
b.display()

# ----------------------------------------------------------------
print("-- Square helpers --")
check("sq(1,4) = e1", square_name(sq(1, 4)) == "e1")
check("sq(8,4) = e8", square_name(sq(8, 4)) == "e8")
check("square_from_name e4", square_from_name("e4") == sq(4, 4))

# ----------------------------------------------------------------
print("-- Move generation --")
b2 = Board()
b2.parse_fen(START_FEN)
moves = legal_moves(b2)
check("20 legal moves at start", len(moves) == 20, str(len(moves)))

# ----------------------------------------------------------------
print("-- make/unmake symmetry --")
fen_before = b2.to_fen()
for mv in moves:
    make_move(b2, mv)
    unmake_move(b2, mv)
    if b2.to_fen() != fen_before:
        check(f"unmake {mv}", False, b2.to_fen())
        break
else:
    check("make/unmake all start moves", True)

# ----------------------------------------------------------------
print("-- is_in_check --")
b3 = Board()
b3.parse_fen(START_FEN)
check("White not in check at start", not is_in_check(b3, 1))
check("Black not in check at start", not is_in_check(b3, -1))

# ----------------------------------------------------------------
print("-- En passant --")
b4 = Board()
b4.parse_fen("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3")
check("EP square set", b4.ep_square == square_from_name("d6"))
ep_moves = [m for m in legal_moves(b4) if m.is_en_passant]
check("EP capture available", len(ep_moves) >= 1, str(len(ep_moves)))
if ep_moves:
    fen_ep = b4.to_fen()
    make_move(b4, ep_moves[0])
    unmake_move(b4, ep_moves[0])
    check("EP make/unmake symmetric", b4.to_fen() == fen_ep)

# ----------------------------------------------------------------
print("-- Castling generation --")
b5 = Board()
b5.parse_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
castle_moves = [m for m in legal_moves(b5) if m.is_castling]
check("White has 2 castling moves", len(castle_moves) == 2, str(castle_moves))
fen5 = b5.to_fen()
for cm in castle_moves:
    make_move(b5, cm)
    unmake_move(b5, cm)
    check(f"Castle make/unmake {cm}", b5.to_fen() == fen5)

# ----------------------------------------------------------------
print("-- Checkmate detection --")
# Scholar's mate
b6 = Board()
b6.parse_fen(START_FEN)
for mv_str in ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "a7a6", "h5f7"]:
    mv = parse_human_move(mv_str, b6)
    assert mv is not None, f"Scholar mate move not found: {mv_str}"
    make_move(b6, mv)
lm6 = legal_moves(b6)
check("Checkmate: 0 legal moves", len(lm6) == 0, str(len(lm6)))
check("Checkmate: king in check", is_in_check(b6, b6.side))

# ----------------------------------------------------------------
print("-- Stalemate detection --")
b7 = Board()
b7.parse_fen("k7/8/1Q6/8/8/8/8/K7 b - - 0 1")
lm7 = legal_moves(b7)
check("Stalemate: 0 legal moves", len(lm7) == 0, str(len(lm7)))
check("Stalemate: not in check", not is_in_check(b7, b7.side))

# ----------------------------------------------------------------
print("-- is_in_check: no king on board --")
b_nk = Board()
b_nk.parse_fen("8/8/8/8/8/8/8/8 w - - 0 1")
check("No king is not in check", not is_in_check(b_nk, 1))

# ----------------------------------------------------------------
print("-- Static Exchange Evaluation (SEE) --")
def see_of(fen, uci):
    bb = Board(); bb.parse_fen(fen)
    mv = parse_human_move(uci, bb)
    return static_exchange_eval(bb, mv) if mv else None
# Free pawn capture (undefended) -> +pawn
check("SEE free pawn = 100", see_of("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5") == 100,
      str(see_of("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5")))
# Queen takes a pawn defended by a pawn -> heavy loss
check("SEE Qxp (defended) < 0", see_of("4k3/8/4p3/3p4/8/8/8/3QK3 w - - 0 1", "d1d5") < 0,
      str(see_of("4k3/8/4p3/3p4/8/8/8/3QK3 w - - 0 1", "d1d5")))
# Rook takes an undefended knight -> +knight
check("SEE Rxn (undefended) = 320", see_of("4k3/8/8/3n4/8/8/8/3RK3 w - - 0 1", "d1d5") == 320,
      str(see_of("4k3/8/8/3n4/8/8/8/3RK3 w - - 0 1", "d1d5")))
# SEE must restore the board exactly (no side effects)
_b = Board(); _b.parse_fen("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1"); _fen0 = _b.to_fen()
_mv = parse_human_move("e4d5", _b); static_exchange_eval(_b, _mv)
check("SEE leaves board unchanged", _b.to_fen() == _fen0, _b.to_fen())

# ----------------------------------------------------------------
print("-- Search depth 3 (with SearchState) --")
b8 = Board()
b8.parse_fen(START_FEN)
mv_e4 = parse_human_move("e2e4", b8)
make_move(b8, mv_e4)
state = SearchState()
best3 = search(b8, 3, state=state)
check("Depth-3 search returns a move", best3 is not None, str(best3))
if best3:
    fen8 = b8.to_fen()
    make_move(b8, best3)
    unmake_move(b8, best3)
    check("Depth-3 move make/unmake ok", b8.to_fen() == fen8)

# ----------------------------------------------------------------
print("-- Search depth 4 (with SearchState) --")
b9 = Board()
b9.parse_fen(START_FEN)
mv_e4 = parse_human_move("e2e4", b9)
make_move(b9, mv_e4)
state2 = SearchState()
best4 = search(b9, 4, state=state2)
check("Depth-4 search returns a move", best4 is not None, str(best4))

# ----------------------------------------------------------------
print("-- SearchState isolation --")
s1 = SearchState()
s2 = SearchState()
check("Separate SearchState instances", s1 is not s2)
check("Independent TT dicts", s1.tt is not s2.tt)
b10 = Board()
b10.parse_fen(START_FEN)
mv_d4 = parse_human_move("d2d4", b10)
make_move(b10, mv_d4)
m1 = search(b10, 3, state=s1)
m2 = search(b10, 3, state=s2)
check("Both states produce a move", m1 is not None and m2 is not None)

# ----------------------------------------------------------------
print("-- Time-out never yields an illegal/null move (regression: bestmove 0000) --")
# An already-expired time budget must still produce a legal move, not None
# (None -> "bestmove 0000" -> instant forfeit). Covers the depth-1 interruption.
b11 = Board()
# Non-book middlegame position so the opening-book shortcut can't bypass search.
b11.parse_fen("r3k2r/pppq1ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPPQ1PPP/R3K2R w KQkq - 0 8")
_ev = threading.Event()
_ev.set()  # force should_stop() True immediately
tm_expired = TimeManager(0.0, _ev)
mv_to = search(b11, 5, tm=tm_expired, state=SearchState())
check("Expired time budget still returns a move", mv_to is not None, str(mv_to))
if mv_to is not None:
    legal = legal_moves(b11)
    check("Returned move under time pressure is legal",
          any(m.from_sq == mv_to.from_sq and m.to_sq == mv_to.to_sq
              and m.promotion == mv_to.promotion for m in legal), str(mv_to))

# ----------------------------------------------------------------
print()
print(f"=== Results: {PASS} passed, {FAIL} failed ===")
if FAIL:
    sys.exit(1)
