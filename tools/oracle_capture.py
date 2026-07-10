"""Oracle capture for the Rust port of YourFish.

Produces language-agnostic fixtures the Rust engine must reproduce exactly
(perft node counts, handcrafted-eval term breakdowns, HalfKP feature indices)
plus descriptive search fixtures (best move / score at fixed depth) used as
functional regression checks.

Run in two passes so we never contend with a live A/B benchmark:
    python oracle_capture.py light   # eval + NNUE features — instant, ~0 CPU
    python oracle_capture.py heavy   # perft + tactics — CPU-heavy, run when idle

NNUE weights are intentionally NOT loaded, so evaluate() exercises the
handcrafted path (the eval we port first). Output -> oracles/*.json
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
import argparse
import contextlib
import io
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import yourfish as yf

random.seed(0)  # opening-book choice is the only nondeterminism in search()

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "oracles")
os.makedirs(OUT_DIR, exist_ok=True)

STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

# (name, fen, canonical_perft_by_depth, depth_to_verify_in_python)
# Canonical values are the published perft numbers (chessprogramming.org);
# the Rust port must reproduce the FULL ladder. Python verifies up to the cap
# (deeper is too slow in pure Python; the canonical dict is the real target).
PERFT_POSITIONS = [
    ("startpos", STARTPOS,
     {1: 20, 2: 400, 3: 8902, 4: 197281, 5: 4865609, 6: 119060324}, 4),
    ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
     {1: 48, 2: 2039, 3: 97862, 4: 4085603, 5: 193690690}, 3),
    ("position3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
     {1: 14, 2: 191, 3: 2812, 4: 43238, 5: 674624, 6: 11030083}, 4),
    ("position4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
     {1: 6, 2: 264, 3: 9467, 4: 422333, 5: 15833292}, 3),
    ("position5", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
     {1: 44, 2: 1486, 3: 62379, 4: 2103487, 5: 89941194}, 3),
    ("position6", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
     {1: 46, 2: 2079, 3: 89890, 4: 3894594}, 3),
]

# Positions spanning opening / tactical / endgame / king-safety regressions.
EVAL_POSITIONS = [
    ("startpos", STARTPOS),
    ("after_e4", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"),
    ("italian", "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 0 4"),
    ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
    ("midgame_p6", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10"),
    ("kq_v_k", "8/8/8/4k3/8/8/4KQ2/8 w - - 0 1"),
    ("kp_v_k", "8/8/8/4k3/8/8/4P3/4K3 w - - 0 1"),
    ("ocb_endgame", "8/2k5/3b4/8/8/3B4/5K2/8 w - - 0 1"),
    ("rook_endgame", "8/8/8/3k4/8/8/3K4/3R4 w - - 0 1"),
]

# Non-book positions where search should find a concrete move; captured
# descriptively (best move + score at fixed depth), used as functional checks.
TACTICS_POSITIONS = [
    ("mate_in_1_backrank", "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", 4),
    ("italian_kingwalk_regression", "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 0 4", 6),
    ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 6),
    ("win_a_piece", "rnbqkb1r/pppp1ppp/5n2/4p3/2B1P3/8/PPPP1PPP/RNBQK1NR w KQkq - 0 1", 6),
    ("kq_v_k_drive", "8/8/8/4k3/8/8/4KQ2/8 w - - 0 1", 6),
]


def make_board(fen):
    b = yf.Board()
    if fen != STARTPOS:
        b.parse_fen(fen)
    return b


def perft_divide(board, depth):
    """Return {root_move: nodes} at `depth`; total is the sum."""
    out = {}
    for m in yf.legal_moves(board):
        yf.make_move(board, m)
        out[str(m)] = _perft(board, depth - 1)
        yf.unmake_move(board, m)
    return out


def _perft(board, depth):
    if depth <= 0:
        return 1
    total = 0
    for m in yf.legal_moves(board):
        yf.make_move(board, m)
        total += _perft(board, depth - 1)
        yf.unmake_move(board, m)
    return total


def eval_components(board):
    mb = board.mailbox
    material = sum(yf.PIECE_VALUES[mb[s]] for s in range(20, 100)
                   if mb[s] not in (yf.OFF_BOARD, yf.EMPTY))
    pawn_score, wf, bf = yf.analyze_pawns(board)
    return {
        "evaluate": yf.evaluate(board),
        "material": material,
        "phase": yf.get_game_phase(board),
        "king_safety": yf.evaluate_king_safety(board, wf, bf),
        "rooks": yf.evaluate_rooks(board, wf, bf),
        "bishops": yf.evaluate_bishops(board),
        "mobility": yf.evaluate_mobility(board),
        "pawns": pawn_score,
        "side": board.side,
    }


def nnue_feats(board):
    return {
        "white": sorted(yf.get_active_features(board, 1)),
        "black": sorted(yf.get_active_features(board, -1)),
    }


def search_fixture(board, depth):
    state = yf.SearchState()
    with contextlib.redirect_stdout(io.StringIO()):
        bm = yf.search(board, depth, None, state)
    raw = state.last_score
    return {
        "depth": depth,
        "best_move": str(bm),
        "score_stm": raw,
        "score_white": raw if board.side == 1 else -raw,
        "side": board.side,
    }


def capture_light():
    print("[oracle] light pass: eval components + NNUE features")
    evals, feats = {}, {}
    for name, fen in EVAL_POSITIONS:
        b = make_board(fen)
        evals[name] = {"fen": b.to_fen(), **eval_components(b)}
        feats[name] = {"fen": b.to_fen(), **nnue_feats(b)}
        print(f"  {name:20s} eval={evals[name]['evaluate']:+6d}  "
              f"phase={evals[name]['phase']:2d}  "
              f"feats(w/b)={len(feats[name]['white'])}/{len(feats[name]['black'])}")
    _dump("oracles_eval.json", {
        "note": "Handcrafted evaluate() and term breakdown, engine-native sign "
                "(White-positive; a -50 stm penalty is folded into evaluate()). "
                "Rust port must reproduce 'evaluate' exactly per FEN.",
        "positions": evals,
    })
    _dump("oracles_nnue_features.json", {
        "note": "HalfKP active feature indices per perspective (ks*640+ps*10+pt, "
                "kings excluded). Oracle for the NNUE inference port (phase D).",
        "positions": feats,
    })


def capture_heavy():
    print("[oracle] heavy pass: perft + tactics (CPU-bound)")
    perft = {}
    for name, fen, canonical, cap in PERFT_POSITIONS:
        b = make_board(fen)
        t0 = time.time()
        divide = perft_divide(b, cap)
        total = sum(divide.values())
        dt = time.time() - t0
        expected = canonical.get(cap)
        ok = (expected == total)
        perft[name] = {
            "fen": b.to_fen(),
            "canonical": {str(k): v for k, v in canonical.items()},
            "python_verified_depth": cap,
            "python_total_at_depth": total,
            "matches_canonical": ok,
            "divide": divide,
            "seconds": round(dt, 2),
        }
        flag = "OK" if ok else f"MISMATCH exp={expected}"
        print(f"  {name:12s} d{cap} = {total:>9,d}  [{flag}]  ({dt:.1f}s)")
    _dump("oracles_perft.json", {
        "note": "Perft divide + canonical ladder. Rust movegen must match the "
                "full canonical dict; 'divide' pinpoints which root move diverges.",
        "positions": perft,
    })

    tactics = {}
    for name, fen, depth in TACTICS_POSITIONS:
        b = make_board(fen)
        t0 = time.time()
        fx = search_fixture(b, depth)
        fx["fen"] = b.to_fen()
        fx["seconds"] = round(time.time() - t0, 2)
        tactics[name] = fx
        print(f"  {name:28s} d{depth} -> {fx['best_move']:6s} "
              f"score_white={fx['score_white']:+d}  ({fx['seconds']}s)")
    _dump("oracles_tactics.json", {
        "note": "Descriptive search fixtures (fixed depth, no time limit, "
                "random.seed(0)). Functional check: Rust search should find the "
                "same move/mate; exact score match not required if ordering differs.",
        "positions": tactics,
    })


def _dump(fname, obj):
    path = os.path.join(OUT_DIR, fname)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    print(f"    -> wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["light", "heavy", "all"])
    args = ap.parse_args()
    if yf._nnue_weights is not None:
        sys.exit("REFUSING: NNUE weights are loaded; oracle needs handcrafted eval.")
    if args.mode in ("light", "all"):
        capture_light()
    if args.mode in ("heavy", "all"):
        capture_heavy()


if __name__ == "__main__":
    main()
