"""Tests for pgn_import — pure SAN/PGN/FEN parsing (no engine search, fast).

Run:  python test_pgn_import.py   (or via pytest)
Covers: pawn/piece/capture moves, check/mate glyphs, castling (both sides),
promotion, SetUp/FEN-start games, FEN paste, and error handling.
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
from pgn_import import parse_pgn, positions_from_fen, PGNError, START_FEN

_passed = 0
_failed = 0


def check(name, cond, detail=""):
    global _passed, _failed
    if cond:
        _passed += 1
        print(f"  PASS  {name}")
    else:
        _failed += 1
        print(f"  FAIL  {name}  {detail}")


# --- Scholar's mate: pawn/piece moves, a capture, and a '#' mate glyph --------
SCHOLAR = "1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7#"
g = parse_pgn(SCHOLAR)
check("scholar move count", len(g["positions"]) == 8,
      f"got {len(g['positions'])}")
check("scholar ply0 is start", g["positions"][0]["fen_after"].split()[0]
      == START_FEN.split()[0])
_expect = "r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4"
check("scholar final FEN", g["positions"][-1]["fen_after"] == _expect,
      f"got {g['positions'][-1]['fen_after']!r}")
check("scholar san preserved", g["positions"][-1]["san"] == "Qxf7#")


# --- Castling both sides, from a SetUp/FEN start ------------------------------
CASTLE = ('[SetUp "1"]\n[FEN "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"]\n\n'
          '1. O-O O-O-O *')
gc = parse_pgn(CASTLE)
_expect_c = "2kr3r/8/8/8/8/8/8/R4RK1 w - - 2 2"
check("castle both sides final FEN", gc["positions"][-1]["fen_after"] == _expect_c,
      f"got {gc['positions'][-1]['fen_after']!r}")
check("castle used SetUp FEN header", gc["headers"].get("FEN", "").startswith("r3k2r"))


# --- Promotion + check from a SetUp start -------------------------------------
PROMO = ('[SetUp "1"]\n[FEN "8/P7/8/8/8/8/8/k6K w - - 0 1"]\n\n1. a8=Q+ *')
gp = parse_pgn(PROMO)
check("promotion parsed", gp["positions"][-1]["fen_after"].split()[0].startswith("Q"),
      f"got {gp['positions'][-1]['fen_after']!r}")
check("promotion count", len(gp["positions"]) == 2)


# --- Comments, NAGs, variations, move numbers are stripped --------------------
NOISY = ('1. e4 {best by test} e5 $1 2. Nf3 (2. Bc4 Bc5) Nc6 '
         '3. Bb5 a6 1/2-1/2')
gn = parse_pgn(NOISY)
check("noisy strips to mainline (6 moves)", len(gn["positions"]) == 7,
      f"got {len(gn['positions'])}")
check("noisy result parsed", gn["result"] == "1/2-1/2", f"got {gn['result']!r}")


# --- Headers extracted --------------------------------------------------------
TAGGED = ('[Event "Test"]\n[White "Alice"]\n[Black "Bob"]\n[Result "1-0"]\n\n'
          '1. e4 e5 2. Qh5 Nc6 3. Qxe5+ 1-0')
gt = parse_pgn(TAGGED)
check("headers White", gt["headers"].get("White") == "Alice")
check("headers Result", gt["headers"].get("Result") == "1-0")


# --- FEN paste ----------------------------------------------------------------
FEN = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
gf = positions_from_fen(FEN)
check("fen paste single position", len(gf["positions"]) == 1)
check("fen paste round-trip", gf["positions"][0]["fen_after"] == FEN,
      f"got {gf['positions'][0]['fen_after']!r}")


# --- Errors -------------------------------------------------------------------
try:
    parse_pgn("1. e4 e5 2. Ke2xyz")
    check("illegal SAN raises", False, "no error raised")
except PGNError:
    check("illegal SAN raises", True)

try:
    parse_pgn("1. e4 e4")   # second e4 illegal for Black
    check("illegal-for-position raises", False, "no error raised")
except PGNError:
    check("illegal-for-position raises", True)


# --- Multi-game PGN: only the FIRST game is parsed (review-bug fix) -----------
MULTI = ('[Event "G1"]\n[White "A"]\n[Result "1-0"]\n\n1. e4 e5 2. Qh5 Nc6 '
         '3. Bc4 Nf6 4. Qxf7# 1-0\n\n'
         '[Event "G2"]\n[White "C"]\n[Result "0-1"]\n\n1. d4 d5 2. c4 e6 0-1')
gm = parse_pgn(MULTI)
check("multi-game parses first game only (7 plies)", len(gm["positions"]) == 8,
      f"got {len(gm['positions'])}")
check("multi-game keeps first game's headers", gm["headers"].get("Event") == "G1",
      f"got {gm['headers'].get('Event')!r}")
check("multi-game first game's result", gm["result"] == "1-0", f"got {gm['result']!r}")
# A bare two-game stream with no headers on the 2nd would previously crash; ensure
# the first game still parses cleanly when games are separated only by blank lines.
MULTI2 = "1. e4 e5 1-0\n\n1. d4 Nf6 0-1"
gm2 = parse_pgn(MULTI2)
check("multi-game (headerless) first game", len(gm2["positions"]) == 3,
      f"got {len(gm2['positions'])}")


# --- SAN annotation glyphs (!/?) are stripped from stored san ----------------
ANNOT = "1. e4! e5?! 2. Nf3!? Nc6?? 3. Bb5"
ga = parse_pgn(ANNOT)
sans = [p["san"] for p in ga["positions"][1:]]
check("annotation glyphs stripped", sans == ["e4", "e5", "Nf3", "Nc6", "Bb5"],
      f"got {sans}")
check("check/mate glyphs preserved",
      parse_pgn("1. e4 e5 2. Qh5 Nc6 3. Qxe5+")["positions"][-1]["san"] == "Qxe5+")


# --- Precomputed move fields present (server reuse, no re-resolution) ---------
gpre = parse_pgn("1. e4 e5 2. Nf3")
p1 = gpre["positions"][1]
check("position has from_sq/to_sq/captured",
      all(k in p1 for k in ("from_sq", "to_sq", "captured")))
check("ply0 move fields are None", gpre["positions"][0]["from_sq"] is None)
# capture move records the captured piece constant (non-zero)
gcap = parse_pgn("1. e4 d5 2. exd5")
check("capture records a captured piece", gcap["positions"][-1]["captured"] != 0,
      f"got {gcap['positions'][-1]['captured']!r}")


print(f"\n=== Results: {_passed} passed, {_failed} failed ===")
if _failed:
    raise SystemExit(1)
