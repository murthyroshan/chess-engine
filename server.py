"""
YourFish Flask Web Server — Phase 7B (Bug-fixed)

Changes from the original:
  FIX-1  Live clock projection for BOTH sides (not just engine-thinking).
  FIX-2  Game-id epoch stamp stops stale engine threads landing moves on a
         new game.
  FIX-3  state_version counter lets the frontend discard out-of-order polls.
  FIX-4  Review/Explore navigation is blocked while the game is live (guard
         is now server-side; frontend mirrors it).
  FIX-5  Single analysis trigger path — _analysis_triggered prevents every
         exit point double-firing the worker.
  FIX-6  SearchState instances are per-purpose: live game gets its own,
         analysis worker gets its own — no shared mutable TT/killers/history.
  FIX-7  Accuracy formula uses the real Lichess formula without the
         arbitrary 0.16 fudge factor.
  FIX-8  analyse_position() keeps the TT warm across multi-PV passes so the
         "ground truth" is meaningfully deeper within the same time budget.
"""

import os
import sys
import time
import uuid
import threading
import webbrowser
import json
import math
import queue
from concurrent.futures import ThreadPoolExecutor
from flask import Flask, jsonify, request, send_from_directory, Response, stream_with_context
from flask_cors import CORS

_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)

from yourfish import (
    Board, Move, SearchState,
    make_move_v2, unmake_move_v2, legal_moves, is_in_check,
    search, parse_human_move, announce_result,
    sq, rank_of, file_of, square_name, square_from_name,
    wP, wN, wB, wR, wQ, wK,
    bP, bN, bB, bR, bQ, bK,
    EMPTY, OFF_BOARD, PIECE_SYMBOLS,
    TimeManager, compute_zobrist,
    is_square_attacked,
    analyse_position,
    static_exchange_eval,
)

# ---------------------------------------------------------------------------
# Thread-local flag so the analysis worker can strip the contempt bias from
# evaluate() without affecting the live-game search thread.
# ---------------------------------------------------------------------------
_analysis_thread_active = threading.local()

import yourfish as _yf

_orig_evaluate = _yf.evaluate

def _unbiased_evaluate(board, quiescence=False):
    score = _orig_evaluate(board, quiescence=quiescence)
    if getattr(_analysis_thread_active, "active", False) and board.side == -1:
        score += 50          # remove the 50 cp contempt that biases analysis
    return score

_yf.evaluate = _unbiased_evaluate
evaluate = _unbiased_evaluate

# Import/analysis of external games (PGN paste, .pgn upload, text-based PDF, FEN).
from pgn_import import (
    parse_pgn, extract_pgn_text_from_pdf,
    PGNError, START_FEN as _START_FEN,
)


def _display_eval(board) -> int:
    """Contempt-neutral, White-POV eval used for the eval bar / graph history.
    Strips the 50 cp side-to-move contempt so the curve doesn't zig-zag by 50 cp
    every ply (which also produced spurious blunder markers on the graph)."""
    score = _orig_evaluate(board)
    if board.side == -1:
        score += 50
    return score

# ---------------------------------------------------------------------------
app = Flask(__name__, static_folder="static", static_url_path="/static")
CORS(app)

FILES = "abcdefgh"
_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Global game state
# ---------------------------------------------------------------------------
game: dict = {}

# ---------------------------------------------------------------------------
# FIX-2: per-game epoch id — copied into the game dict on every init_game()
# and read by run_engine_search / run_ai_draw_response to detect stale threads.
# ---------------------------------------------------------------------------
_current_game_id: str = ""

# ---------------------------------------------------------------------------
# FIX-1: think-start bookkeeping (set at the very top of run_engine_search,
# BEFORE the lock, so the live-clock estimate accounts for lock-wait time).
# ---------------------------------------------------------------------------
_engine_think_start: float = 0.0
_engine_clock_at_start: float = 0.0

# ---------------------------------------------------------------------------
# Move-classification taxonomy (chess.com-style), best -> worst.
# ---------------------------------------------------------------------------
_CLASS_KEYS = ["brilliant", "great", "best", "excellent", "good", "book",
               "inaccuracy", "mistake", "miss", "blunder"]

def _empty_stats() -> dict:
    return {k: 0 for k in _CLASS_KEYS}

def _empty_phases() -> dict:
    return {"opening": None, "middlegame": None, "endgame": None}

# ---------------------------------------------------------------------------
# Analysis state (survives new_game so the Review tab keeps showing results)
# ---------------------------------------------------------------------------
_analysis: dict = {
    "status": "idle",
    "progress": 0,
    "total": 0,
    "current_move": "",
    "white_accuracy": None,
    "black_accuracy": None,
    "white_rating": None,
    "black_rating": None,
    "white_phases": _empty_phases(),
    "black_phases": _empty_phases(),
    "white_stats": _empty_stats(),
    "black_stats": _empty_stats(),
    "opening_name": None,
    "critical_moment": None,
    "turning_points": [],
    "moves": [],
}
_analysis_lock = threading.Lock()
_analysis_executor = ThreadPoolExecutor(max_workers=1)
_sse_queue: queue.Queue = queue.Queue(maxsize=200)

# ---------------------------------------------------------------------------
# Analysis search depth/time — shared by the post-game worker AND the live
# incremental pre-compute, so cached scores are directly comparable.
# ---------------------------------------------------------------------------
ANALYSIS_MAX_DEPTH = 14
ANALYSIS_TIME_LIMIT = 4.0

# Interactive analysis-board search (engine best-move on demand). Snappier than
# the post-game review so the back-and-forth stays responsive; always run with a
# throwaway SearchState so it never shares state with the live game/analysis.
INTERACTIVE_MAX_DEPTH = 12
INTERACTIVE_TIME_LIMIT = 1.5

# ---------------------------------------------------------------------------
# Live incremental analysis pre-compute.
#   While it is the human's turn the engine sits idle, so we use that time to
#   deep-search the positions reached so far and cache the result keyed by FEN.
#   When the game ends the post-game report reuses the cache instead of
#   re-searching every position, so it appears almost instantly.
#
#   Gameplay never lags, by design:
#     * the worker only searches while the engine is NOT searching (_engine_busy),
#     * the engine's own search is bounded by wall-clock time, so even a brief
#       CPU overlap makes it search shallower for that move — never slower.
#     * results from a previous game are discarded via the generation id.
# ---------------------------------------------------------------------------
_engine_busy = threading.Event()
_postgame_busy = threading.Event()   # set while the post-game report is generating
_precomp_lock = threading.Lock()
_precomp: dict = {}            # fen -> {"score","best_uci","best_san","pv_line"}
_precomp_gen: str = ""         # current game id; stale-game results are dropped
_precomp_queue: "queue.Queue" = queue.Queue()

# ---------------------------------------------------------------------------
# Opening book (server-side, for analysis opening detection)
# ---------------------------------------------------------------------------
OPENING_BOOK = {
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR": "Open Game",
    "rnbqkbnr/pp1ppppp/2p5/8/4P3/8/PPPP1PPP/RNBQKBNR": "Caro-Kann Defense",
    "rnbqkbnr/pp2pppp/3p4/2p5/4P3/8/PPPP1PPP/RNBQKBNR": "Sicilian Defense",
    "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR": "French Defense",
    "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR": "Queen's Pawn Game",
    "rnbqkbnr/ppp1pppp/8/3p4/3P4/8/PPP1PPPP/RNBQKBNR": "Queen's Gambit",
    "rnbqkb1r/pppp1ppp/5n2/4p3/2B1P3/8/PPPP1PPP/RNBQK1NR": "Italian Game",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4PP2/8/PPPP2PP/RNBQKBNR": "King's Gambit",
    "rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/8/PPP2PPP/RNBQKBNR": "French Defense, Exchange",
    "rnbqk2r/pppp1ppp/5n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R": "Giuoco Piano",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR": "King's Pawn Opening",
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR": "Sicilian Defense",
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R": "King's Knight Opening",
    "rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R": "Four Knights Game",
    "rnbqkbnr/ppp1pppp/8/3p4/2PP4/8/PP2PPPP/RNBQKBNR": "Queen's Gambit Accepted",
    "rnbqkbnr/ppp1pppp/8/3p4/3P4/2N5/PPP1PPPP/R1BQKBNR": "Queen's Gambit, Chigorin",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R": "Italian Game, Classical",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R": "Open Game, Two Knights",
    "rnbqkbnr/pp2pppp/2p5/3p4/3PP3/8/PPP2PPP/RNBQKBNR": "Caro-Kann, Advance",
    "rnbqkbnr/pppp1ppp/8/4p3/3PP3/8/PPP2PPP/RNBQKBNR": "Center Game",
    "rnbqkbnr/pppppp1p/6p1/8/4P3/8/PPPP1PPP/RNBQKBNR": "Modern Defense",
    "rnbqkbnr/ppp1pppp/3p4/8/4P3/8/PPPP1PPP/RNBQKBNR": "Pirc Defense",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR": "Starting Position",
    "rnbqkbnr/pppppppp/8/8/3P4/3B4/PPP1PPPP/RNBQK1NR": "London System",
    "rnbqkbnr/ppp1pppp/8/3p4/3P4/5N2/PPP1PPPP/RNBQKB1R": "Zukertort Opening",
    "rnbqkb1r/ppp1pppp/5n2/3p4/3P4/5N2/PPP1PPPP/RNBQKB1R": "Reti Opening",
    "rnbqkbnr/pp1ppppp/8/2p5/2P5/8/PP1PPPPP/RNBQKBNR": "English Opening",
    "rnbqkb1r/pppp1ppp/5n2/4p3/4P3/3P4/PPP2PPP/RNBQKBNR": "King's Indian Attack",
    "rnbqkbnr/pp3ppp/4p3/2pp4/3PP3/2N5/PPP2PPP/R1BQKBNR": "Sicilian, Classical",
    "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R": "Sicilian, Kan",
}

# ---------------------------------------------------------------------------
# Piece value thresholds for sacrifice detection in analysis
# ---------------------------------------------------------------------------
_PIECE_VALUE_CP = {wN: 300, wB: 300, wR: 500, wQ: 900,
                   bN: 300, bB: 300, bR: 500, bQ: 900}


# ===========================================================================
# Helper: board utilities
# ===========================================================================

def is_insufficient_material(board: Board) -> bool:
    pieces = []
    mb = board.mailbox
    for s in range(20, 100):
        p = mb[s]
        if p != EMPTY and p != OFF_BOARD:
            pieces.append((p, s))
    if len(pieces) > 4:
        return False
    if len(pieces) == 2:
        return True
    if len(pieces) == 3:
        non_king = next((p for p, _ in pieces if abs(p) != wK), None)
        if non_king is not None and abs(non_king) in (wB, wN):
            return True
    if len(pieces) == 4:
        # Only K+B vs K+B with same-coloured bishops is a dead draw here.
        # K+N vs K+N is NOT insufficient material under FIDE rules — a checkmate
        # is possible (it just cannot be forced), so it is intentionally omitted.
        w_bishops, b_bishops = [], []
        for p, s in pieces:
            if p == wB: w_bishops.append(s)
            elif p == bB: b_bishops.append(s)
        if len(w_bishops) == 1 and len(b_bishops) == 1:
            w_light = (rank_of(w_bishops[0]) + file_of(w_bishops[0])) % 2 == 0
            b_light = (rank_of(b_bishops[0]) + file_of(b_bishops[0])) % 2 == 0
            if w_light == b_light:
                return True
    return False


def ai_should_offer_draw(cp, move_number, ai_side, last_offer_move) -> bool:
    if move_number - last_offer_move < 10:
        return False
    human_score = cp * (-ai_side)
    if human_score > 150 and move_number > 30:
        return True
    if abs(cp) < 15 and move_number > 40:
        return True
    return False


def ai_should_accept_draw(cp, move_number, ai_side) -> bool:
    human_score = cp * (-ai_side)
    if human_score > 100 and move_number > 30:
        return True
    if abs(cp) < 20 and move_number > 50:
        return True
    return False


def to_san(board: Board, move: Move) -> str:
    if move.is_castling:
        return "O-O" if file_of(move.to_sq) == 6 else "O-O-O"
    piece = board.mailbox[move.from_sq]
    is_pawn = piece in (wP, bP)
    if is_pawn:
        if move.captured != 0 or move.is_en_passant:
            san = FILES[file_of(move.from_sq)] + "x" + square_name(move.to_sq)
        else:
            san = square_name(move.to_sq)
        if move.promotion:
            san += "=" + PIECE_SYMBOLS.get(move.promotion, "").upper()
    else:
        piece_char = PIECE_SYMBOLS.get(piece, "").upper()
        others = [m for m in legal_moves(board)
                  if m.to_sq == move.to_sq and m.from_sq != move.from_sq
                  and board.mailbox[m.from_sq] == piece]
        disambig = ""
        if others:
            if all(file_of(m.from_sq) != file_of(move.from_sq) for m in others):
                disambig = FILES[file_of(move.from_sq)]
            elif all(rank_of(m.from_sq) != rank_of(move.from_sq) for m in others):
                disambig = str(rank_of(move.from_sq))
            else:
                disambig = FILES[file_of(move.from_sq)] + str(rank_of(move.from_sq))
        cap = "x" if move.captured != 0 else ""
        san = piece_char + disambig + cap + square_name(move.to_sq)
    make_move_v2(board, move)
    opp_in_check = is_in_check(board, board.side)
    opp_has_moves = len(legal_moves(board)) > 0
    unmake_move_v2(board, move)
    if opp_in_check:
        san += "#" if not opp_has_moves else "+"
    return san


def board_to_grid(board: Board) -> list:
    grid = []
    for rank in range(8, 0, -1):
        row = []
        for f in range(8):
            row.append(PIECE_SYMBOLS.get(board.mailbox[sq(rank, f)], "."))
        grid.append(row)
    return grid


def all_legal_moves_map(board: Board) -> dict:
    result: dict = {}
    for m in legal_moves(board):
        key = square_name(m.from_sq)
        to = square_name(m.to_sq)
        if m.promotion:
            to += PIECE_SYMBOLS.get(m.promotion, "").lower()
        result.setdefault(key, []).append(to)
    return result


def king_square(board: Board, color: int):
    king = wK if color == 1 else bK
    for s in range(20, 100):
        if board.mailbox[s] == king:
            return square_name(s)
    return None


# ===========================================================================
# Clock helpers
# ===========================================================================

def _live_remaining_ms(game_dict: dict) -> tuple:
    """
    FIX-1: Return (white_ms, black_ms) with the active side's clock
    continuously decremented from last_move_time, not just frozen at the
    stored value. This is the core fix for the "timer freezes during your
    turn" bug.
    """
    w = game_dict["white_time_ms"]
    b = game_dict["black_time_ms"]
    if game_dict["game_over"] or game_dict["last_move_time"] is None:
        return w, b
    elapsed = time.time() * 1000 - game_dict["last_move_time"]
    if game_dict["turn"] == "w":
        w = max(0, w - elapsed)
    else:
        b = max(0, b - elapsed)
    return w, b


def check_flagging(game_dict: dict) -> None:
    """Set game_over if the active side has run out of time."""
    if game_dict["game_over"] or game_dict["last_move_time"] is None:
        return
    w_ms, b_ms = _live_remaining_ms(game_dict)
    if game_dict["turn"] == "w" and w_ms <= 0:
        game_dict["white_time_ms"] = 0
        game_dict["game_over"] = True
        game_dict["result"] = "Black wins"
        game_dict["reason"] = "on time"
    elif game_dict["turn"] == "b" and b_ms <= 0:
        game_dict["black_time_ms"] = 0
        game_dict["game_over"] = True
        game_dict["result"] = "White wins"
        game_dict["reason"] = "on time"


# ===========================================================================
# build_state
# ===========================================================================

def build_state(game_dict: dict) -> dict:
    board = game_dict["board"]
    check_flagging(game_dict)

    in_chk = is_in_check(board, board.side) if not game_dict["game_over"] else False
    k_sq = king_square(board, board.side) if in_chk else None

    result_str = game_dict["result"]
    reason_str = game_dict["reason"]

    if not game_dict["game_over"]:
        terminal = announce_result(board)
        if terminal:
            game_dict["game_over"] = True
            if "White wins" in terminal:
                game_dict["result"] = "White wins"
                game_dict["reason"] = "by checkmate"
            elif "Black wins" in terminal:
                game_dict["result"] = "Black wins"
                game_dict["reason"] = "by checkmate"
            elif "Stalemate" in terminal:
                game_dict["result"] = "Draw"
                game_dict["reason"] = "by stalemate"
            else:
                game_dict["result"] = "Draw"
                game_dict["reason"] = "by 50-move rule"
            result_str = game_dict["result"]
            reason_str = game_dict["reason"]
            game_dict["engine_thinking"] = False
            if not game_dict.get("_analysis_triggered", False):
                game_dict["_analysis_triggered"] = True
                _trigger_analysis(list(game_dict.get("position_history", [])))

    last_move_repr = None
    if game_dict["history_log"]:
        lm = game_dict["history_log"][-1]["move"]
        last_move_repr = {"from": square_name(lm.from_sq), "to": square_name(lm.to_sq)}

    ai_declined_draw = game_dict.get("ai_declined_draw", False)
    if ai_declined_draw:
        game_dict["ai_declined_draw"] = False

    # FIX-1: always return live clock values for both sides
    w_ms, b_ms = _live_remaining_ms(game_dict)

    return {
        "board": board_to_grid(board),
        "fen": board.to_fen(),
        "side": board.side,
        "turn": game_dict["turn"],
        "human_side": game_dict["human_side"],
        "status": "over" if game_dict["game_over"] else "playing",
        "result": result_str,
        "reason": reason_str,
        "last_move": last_move_repr,
        "in_check": in_chk,
        "king_sq": k_sq,
        "legal_moves": all_legal_moves_map(board),
        "history": game_dict["move_history"],
        "captured_by_white": game_dict["captured_by_white"],
        "captured_by_black": game_dict["captured_by_black"],
        "eval_history": game_dict["eval_history"],
        "current_eval": game_dict["eval_history"][-1]["cp"] if game_dict["eval_history"] else 0,
        # FIX-1: live-decremented values
        "white_time_ms": int(w_ms),
        "black_time_ms": int(b_ms),
        "increment_ms": game_dict["increment_ms"],
        "last_move_time": game_dict["last_move_time"],
        "game_over": game_dict["game_over"],
        "engine_thinking": game_dict.get("engine_thinking", False),
        "draw_claimable": game_dict.get("draw_claimable", False),
        "draw_offer": game_dict.get("draw_offer", {"pending": False, "offered_by": None}),
        "ai_declined_draw": ai_declined_draw,
        "engine_depth": game_dict.get("engine_depth", 5),
        # FIX-3: monotonic version counter so the frontend can discard stale polls
        "state_version": game_dict.get("state_version", 0),
    }


# ===========================================================================
# Engine search thread
# ===========================================================================

def run_engine_search():
    """Run the engine search asynchronously. FIX-2: captures game_id at start."""
    global game, _engine_think_start, _engine_clock_at_start

    # Record think start BEFORE acquiring the lock (FIX-1 / FIX-2)
    _engine_think_start = time.time()

    with _lock:
        if not game.get("engine_thinking") or game["game_over"]:
            return

        # FIX-2: snapshot the game id this thread was started for
        my_game_id = game.get("game_id", "")

        board_copy = game["board"].copy()
        engine_clock = game["black_time_ms"] if game["human_side"] == 1 else game["white_time_ms"]
        _engine_clock_at_start = engine_clock
        depth = game.get("engine_depth", 5)
        base_time = engine_clock / 30.0 + game["increment_ms"]
        depth_multiplier = {3: 0.5, 5: 1.0, 7: 2.5}.get(depth, 1.0)
        allocated_time = max(0.2, min((base_time / 1000.0) * depth_multiplier, 8.0))

        # FIX-6: live game gets its OWN SearchState (never shared with analysis)
        search_state = game.get("_search_state")
        if search_state is None:
            search_state = SearchState()
            game["_search_state"] = search_state

    stop_event = threading.Event()
    tm = TimeManager(allocated_time, stop_event)
    # Tell the incremental analyzer to back off the CPU while we search.
    _engine_busy.set()
    try:
        eng_move = search(board_copy, depth, tm, state=search_state)
    finally:
        _engine_busy.clear()

    with _lock:
        # FIX-2: bail if game was replaced while we were searching
        if game.get("game_id", "") != my_game_id:
            return
        if not game.get("engine_thinking") or game["game_over"]:
            return

        game["engine_thinking"] = False

        if not eng_move:
            return

        current_time = time.time() * 1000

        # Decrement engine clock
        if game["last_move_time"] is not None:
            elapsed = current_time - game["last_move_time"]
            if game["human_side"] == 1:
                game["black_time_ms"] = max(0, game["black_time_ms"] - elapsed)
                if game["black_time_ms"] <= 0:
                    game["game_over"] = True
                    game["result"] = "White wins"
                    game["reason"] = "on time"
                else:
                    game["black_time_ms"] += game["increment_ms"]
            else:
                game["white_time_ms"] = max(0, game["white_time_ms"] - elapsed)
                if game["white_time_ms"] <= 0:
                    game["game_over"] = True
                    game["result"] = "Black wins"
                    game["reason"] = "on time"
                else:
                    game["white_time_ms"] += game["increment_ms"]

        game["last_move_time"] = current_time
        game["state_version"] = game.get("state_version", 0) + 1  # FIX-3

        if game["game_over"]:
            return

        board = game["board"]
        san = to_san(board, eng_move)
        captured_char = PIECE_SYMBOLS.get(eng_move.captured) if eng_move.captured != 0 else None
        if captured_char:
            if board.side == 1:
                game["captured_by_white"].append(captured_char)
            else:
                game["captured_by_black"].append(captured_char)

        move_number_idx = len(game["move_history"]) + 1
        engine_side_label = "b" if game["human_side"] == 1 else "w"
        fen_before_eng = board.to_fen()
        eval_before_eng = game.get("_last_eval", 0)

        make_move_v2(board, eng_move)

        pos_hash = compute_zobrist(board)
        game["position_counts"][pos_hash] = game["position_counts"].get(pos_hash, 0) + 1
        occ = game["position_counts"][pos_hash]
        if occ >= 3:
            game["draw_claimable"] = True
        if occ >= 5:
            game["game_over"] = True; game["result"] = "Draw"; game["reason"] = "fivefold repetition"
        if board.halfmove_clock >= 150:
            game["game_over"] = True; game["result"] = "Draw"; game["reason"] = "75-move rule"
        if is_insufficient_material(board):
            game["game_over"] = True; game["result"] = "Draw"; game["reason"] = "insufficient material"

        game["move_history"].append(san)
        game["history_log"].append({"move": eng_move, "san": san, "captured": captured_char})
        game["turn"] = "w" if board.side == 1 else "b"

        eval_cp = _display_eval(board)
        game["eval_history"].append({"move_number": len(game["move_history"]),
                                      "side": engine_side_label, "cp": eval_cp, "move": str(eng_move)})
        game["position_history"].append({
            "move_number": move_number_idx,
            "side": engine_side_label,
            "move_uci": str(eng_move),
            "move_san": san,
            "fen_before": fen_before_eng,
            "fen_after": board.to_fen(),
            "eval_before": eval_before_eng,
            "eval_after": eval_cp,
            "classification": None,
            "best_move_uci": None, "best_move_san": None,
            "best_move_eval": None, "engine_line": None, "cp_loss": None,
        })
        game["_last_eval"] = eval_cp

        # Pre-compute analysis for the position the human now faces (the engine
        # is idle during the human's turn) and for the engine's own move.
        _enqueue_precomp(fen_before_eng)
        _enqueue_precomp(board.to_fen())

        terminal = announce_result(board)
        if terminal:
            game["game_over"] = True
            if "White wins" in terminal: game["result"] = "White wins"; game["reason"] = "by checkmate"
            elif "Black wins" in terminal: game["result"] = "Black wins"; game["reason"] = "by checkmate"
            elif "Stalemate" in terminal: game["result"] = "Draw"; game["reason"] = "by stalemate"
            else: game["result"] = "Draw"; game["reason"] = "by 50-move rule"

        if not game["game_over"]:
            mn = len(game["move_history"])
            ai_side = -game["human_side"]
            ec = "w" if game["human_side"] == -1 else "b"
            if ai_should_offer_draw(eval_cp, mn, ai_side, game.get("last_draw_offer_move", -100)):
                game["draw_offer"] = {"pending": True, "offered_by": ec}
                game["last_draw_offer_move"] = mn

        if game["game_over"] and not game.get("_analysis_triggered", False):
            game["_analysis_triggered"] = True
            _trigger_analysis(list(game["position_history"]))


# ===========================================================================
# init_game
# ===========================================================================

def init_game(color="white", time_limit_ms=300000, increment_ms=3000, engine_depth=5):
    global game, _current_game_id

    b = Board()
    b.parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    human_side = 1 if color == "white" else -1
    initial_eval = _display_eval(b)

    # FIX-2: generate a fresh epoch id for this game
    new_game_id = uuid.uuid4().hex
    _current_game_id = new_game_id

    # Start a fresh pre-compute generation so cached results from the previous
    # game are discarded and never leak into this one's analysis.
    _reset_precomp(new_game_id)

    game = {
        "game_id": new_game_id,                    # FIX-2
        "state_version": 0,                         # FIX-3
        "board": b,
        "turn": "w",
        "human_side": human_side,
        "move_history": [],
        "position_history": [],
        "_last_eval": initial_eval,
        "captured_by_white": [],
        "captured_by_black": [],
        "eval_history": [{"move_number": 0, "side": "w", "cp": initial_eval, "move": None}],
        "white_time_ms": time_limit_ms,
        "black_time_ms": time_limit_ms,
        "increment_ms": increment_ms,
        "last_move_time": None,
        "game_over": False,
        "result": None,
        "reason": None,
        "history_log": [],
        "engine_thinking": False,
        "engine_depth": engine_depth,
        "_analysis_triggered": False,
        "position_counts": {compute_zobrist(b): 1},
        "draw_claimable": False,
        "draw_offer": {"pending": False, "offered_by": None},
        "ai_declined_draw": False,
        "last_draw_offer_move": -100,
        # FIX-6: each game gets its own SearchState (fresh TT)
        "_search_state": SearchState(),
    }

    if human_side == -1:
        game["engine_thinking"] = True
        game["last_move_time"] = time.time() * 1000
        threading.Thread(target=run_engine_search, daemon=True).start()


# ===========================================================================
# Import an external game (PGN / PDF) as a finished game for review
# ===========================================================================

_RESULT_LABEL = {"1-0": "White wins", "0-1": "Black wins",
                 "1/2-1/2": "Draw", "*": "Unknown"}


def load_imported_game(parsed: dict) -> dict:
    """Install a parsed external game (from pgn_import) as the current, finished
    game so the EXISTING review/explore/analysis UI works on it unchanged.

    Replays the mainline from the (possibly custom) start FEN to reconstruct
    every field the live pipeline produces — move_history, history_log,
    eval_history, captured lists, position_counts and the position_history
    entries the analysis worker consumes — then triggers the async review.

    Returns the freshly-installed game dict. Raises PGNError if the game has no
    moves (nothing to review) or an entry fails to replay.
    """
    global game, _current_game_id

    positions = parsed.get("positions", [])
    headers = parsed.get("headers", {})
    result_raw = parsed.get("result", "*")
    moves = [p for p in positions if p.get("ply", 0) != 0]
    if not moves:
        raise PGNError("No moves found to review.")

    start_fen = headers.get("FEN", _START_FEN)
    b = Board()
    b.parse_fen(start_fen)                       # validated by pgn_import already
    initial_eval = _display_eval(b)

    new_game_id = uuid.uuid4().hex
    _current_game_id = new_game_id
    _reset_precomp(new_game_id)

    move_history: list = []
    history_log: list = []
    position_history: list = []
    captured_by_white: list = []
    captured_by_black: list = []
    eval_history = [{"move_number": 0,
                     "side": "w" if b.side == 1 else "b",
                     "cp": initial_eval, "move": None}]
    position_counts = {compute_zobrist(b): 1}
    last_eval = initial_eval

    for p in moves:
        uci = p["uci"]
        san = p.get("san") or uci
        side_moved = p["side_moved"]
        side_label = "w" if side_moved == 1 else "b"
        cap_int = p.get("captured") or 0
        captured_char = PIECE_SYMBOLS.get(cap_int) if cap_int else None
        if captured_char:
            (captured_by_white if side_moved == 1 else captured_by_black).append(captured_char)

        # pgn_import already resolved the move and produced fen_after, so we build
        # from that directly instead of re-scanning legal moves per ply.
        fen_after = p["fen_after"]
        ba = Board(); ba.parse_fen(fen_after)
        eval_after = _display_eval(ba)
        mv = Move(p["from_sq"], p["to_sq"], 0)     # from/to only, for last-move display

        move_history.append(san)
        history_log.append({"move": mv, "san": san, "captured": captured_char})
        eval_history.append({"move_number": len(move_history),
                             "side": side_label, "cp": eval_after, "move": uci})
        position_history.append({
            "move_number": p["ply"],
            "side": side_label,
            "move_uci": uci,
            "move_san": san,
            "fen_before": p["fen_before"],
            "fen_after": fen_after,
            "eval_before": last_eval,
            "eval_after": eval_after,
            "classification": None,
            "best_move_uci": None, "best_move_san": None,
            "best_move_eval": None, "engine_line": None, "cp_loss": None,
        })
        z = compute_zobrist(ba)
        position_counts[z] = position_counts.get(z, 0) + 1
        last_eval = eval_after

    # Advance the stored board to the final position (after the last move).
    b.parse_fen(moves[-1]["fen_after"])

    result_label = _RESULT_LABEL.get(result_raw, "Unknown")
    white = headers.get("White", "White")
    black = headers.get("Black", "Black")

    game = {
        "game_id": new_game_id,
        "state_version": 0,
        "board": b,
        "turn": "w" if b.side == 1 else "b",
        "human_side": 1,
        "move_history": move_history,
        "position_history": position_history,
        "_last_eval": last_eval,
        "captured_by_white": captured_by_white,
        "captured_by_black": captured_by_black,
        "eval_history": eval_history,
        "white_time_ms": 0,
        "black_time_ms": 0,
        "increment_ms": 0,
        "last_move_time": None,
        "game_over": True,
        "result": result_label,
        "reason": f"imported ({white} vs {black})",
        "history_log": history_log,
        "engine_thinking": False,
        "engine_depth": 5,
        "_analysis_triggered": True,       # we trigger the review explicitly below
        "position_counts": position_counts,
        "draw_claimable": False,
        "draw_offer": {"pending": False, "offered_by": None},
        "ai_declined_draw": False,
        "last_draw_offer_move": -100,
        "_search_state": SearchState(),
        "imported": True,
        "import_headers": headers,
    }

    _trigger_analysis(list(position_history))
    return game


# ===========================================================================
# Routes
# ===========================================================================

@app.route("/")
def serve_index():
    return send_from_directory("static", "index.html")


@app.route("/api/state", methods=["GET"])
@app.route("/state", methods=["GET"])
def get_state_route():
    with _lock:
        return jsonify(build_state(game))


@app.route("/api/move", methods=["POST"])
@app.route("/move", methods=["POST"])
def make_move_route():
    global game
    with _lock:
        if game["game_over"]:
            return jsonify({"error": "Game is already over."}), 400
        if game.get("engine_thinking"):
            return jsonify({"error": "Engine is thinking."}), 400

        data = request.get_json() or {}
        from_sq_str = data.get("from", "")
        to_sq_str   = data.get("to", "")
        promo       = data.get("promotion", "")
        move_str    = from_sq_str + to_sq_str + (promo if promo else "")

        board = game["board"]
        if board.side != game["human_side"]:
            return jsonify({"error": "Not your turn."}), 400

        move = parse_human_move(move_str, board)
        if move is None:
            return jsonify({"error": f"Illegal move: {move_str}"}), 400

        current_time = time.time() * 1000

        # Decrement human clock
        if game["last_move_time"] is not None:
            elapsed = current_time - game["last_move_time"]
            if game["human_side"] == 1:
                game["white_time_ms"] = max(0, game["white_time_ms"] - elapsed)
                if game["white_time_ms"] <= 0:
                    game["white_time_ms"] = 0
                    game["game_over"] = True
                    game["result"] = "Black wins"
                    game["reason"] = "on time"
                else:
                    game["white_time_ms"] += game["increment_ms"]
            else:
                game["black_time_ms"] = max(0, game["black_time_ms"] - elapsed)
                if game["black_time_ms"] <= 0:
                    game["black_time_ms"] = 0
                    game["game_over"] = True
                    game["result"] = "White wins"
                    game["reason"] = "on time"
                else:
                    game["black_time_ms"] += game["increment_ms"]

        game["last_move_time"] = current_time
        game["state_version"] = game.get("state_version", 0) + 1  # FIX-3

        if game["game_over"]:
            return jsonify(build_state(game))

        san = to_san(board, move)
        captured_char = PIECE_SYMBOLS.get(move.captured) if move.captured != 0 else None
        if captured_char:
            if board.side == 1:
                game["captured_by_white"].append(captured_char)
            else:
                game["captured_by_black"].append(captured_char)

        fen_before_human = board.to_fen()
        eval_before_human = game.get("_last_eval", 0)
        human_side_label = "w" if game["human_side"] == 1 else "b"
        move_number_h = len(game["move_history"]) + 1

        make_move_v2(board, move)

        pos_hash = compute_zobrist(board)
        game["position_counts"][pos_hash] = game["position_counts"].get(pos_hash, 0) + 1
        occ = game["position_counts"][pos_hash]
        if occ >= 3:
            game["draw_claimable"] = True
        if occ >= 5:
            game["game_over"] = True; game["result"] = "Draw"; game["reason"] = "fivefold repetition"
        if board.halfmove_clock >= 150:
            game["game_over"] = True; game["result"] = "Draw"; game["reason"] = "75-move rule"
        if is_insufficient_material(board):
            game["game_over"] = True; game["result"] = "Draw"; game["reason"] = "insufficient material"

        game["move_history"].append(san)
        game["history_log"].append({"move": move, "san": san, "captured": captured_char})
        game["turn"] = "w" if board.side == 1 else "b"

        eval_cp = _display_eval(board)
        game["eval_history"].append({"move_number": len(game["move_history"]),
                                      "side": human_side_label, "cp": eval_cp, "move": str(move)})
        game["position_history"].append({
            "move_number": move_number_h,
            "side": human_side_label,
            "move_uci": str(move),
            "move_san": san,
            "fen_before": fen_before_human,
            "fen_after": board.to_fen(),
            "eval_before": eval_before_human,
            "eval_after": eval_cp,
            "classification": None,
            "best_move_uci": None, "best_move_san": None,
            "best_move_eval": None, "engine_line": None, "cp_loss": None,
        })
        game["_last_eval"] = eval_cp

        # Queue the human's just-played position for background pre-analysis.
        _enqueue_precomp(fen_before_human)

        terminal = announce_result(board)
        if terminal:
            game["game_over"] = True
            if "White wins" in terminal: game["result"] = "White wins"; game["reason"] = "by checkmate"
            elif "Black wins" in terminal: game["result"] = "Black wins"; game["reason"] = "by checkmate"
            elif "Stalemate" in terminal: game["result"] = "Draw"; game["reason"] = "by stalemate"
            else: game["result"] = "Draw"; game["reason"] = "by 50-move rule"
            game["_analysis_triggered"] = True
            _trigger_analysis(list(game["position_history"]))
            return jsonify(build_state(game))

        game["engine_thinking"] = True
        threading.Thread(target=run_engine_search, daemon=True).start()
        return jsonify(build_state(game))


@app.route("/api/new", methods=["POST"])
@app.route("/new_game", methods=["POST"])
def new_game_route():
    import random as _rng
    data = request.get_json() or {}
    color_req = data.get("color", "white")
    if color_req not in ("white", "black", "random"):
        color_req = "white"
    color = _rng.choice(["white", "black"]) if color_req == "random" else color_req

    time_limit_ms = data.get("time_limit_ms", 300000)
    increment_ms  = data.get("increment_ms", 3000)
    engine_depth  = max(1, min(10, int(data.get("engine_depth", 5))))

    with _lock:
        init_game(color, time_limit_ms, increment_ms, engine_depth)
        human_side_val = game["human_side"]
        state = build_state(game)

    state["color"] = color
    state["human_side"] = human_side_val
    return jsonify(state)


@app.route("/api/undo", methods=["POST"])
@app.route("/undo", methods=["POST"])
def undo_route():
    global game
    with _lock:
        if game.get("engine_thinking"):
            return jsonify({"error": "Cannot undo while the engine is thinking."}), 400
        if len(game["history_log"]) < 2:
            return jsonify({"error": "Cannot undo: not enough moves."}), 400

        for _ in range(2):
            entry = game["history_log"].pop()
            mv = entry["move"]
            cap = entry["captured"]
            unmake_move_v2(game["board"], mv)
            if cap:
                if game["board"].side == 1:
                    if game["captured_by_white"]: game["captured_by_white"].pop()
                else:
                    if game["captured_by_black"]: game["captured_by_black"].pop()
            game["move_history"].pop()
            if game["position_history"]: game["position_history"].pop()
            if game["eval_history"]: game["eval_history"].pop()

        if game["eval_history"]:
            game["_last_eval"] = game["eval_history"][-1]["cp"]

        temp = Board()
        temp.parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        game["position_counts"] = {compute_zobrist(temp): 1}
        for entry in game["history_log"]:
            make_move_v2(temp, entry["move"])
            h = compute_zobrist(temp)
            game["position_counts"][h] = game["position_counts"].get(h, 0) + 1
        game["draw_claimable"] = any(v >= 3 for v in game["position_counts"].values())

        game["last_move_time"] = None
        game["turn"] = "w" if game["board"].side == 1 else "b"
        game["engine_thinking"] = False
        game["_analysis_triggered"] = False
        game["game_over"] = False
        game["result"] = None
        game["reason"] = None
        # Clear any pending/declined draw offer so it can't survive the takeback.
        game["draw_offer"] = {"pending": False, "offered_by": None}
        game["ai_declined_draw"] = False
        game["state_version"] = game.get("state_version", 0) + 1  # FIX-3

        with _analysis_lock:
            _analysis["status"] = "idle"
            _analysis["progress"] = 0
            _analysis["total"] = 0
            _analysis["moves"] = []
            _analysis["white_accuracy"] = None
            _analysis["black_accuracy"] = None
            _analysis["white_rating"] = None
            _analysis["black_rating"] = None
            _analysis["white_phases"] = _empty_phases()
            _analysis["black_phases"] = _empty_phases()
            _analysis["white_stats"] = _empty_stats()
            _analysis["black_stats"] = _empty_stats()
            _analysis["critical_moment"] = None
            _analysis["turning_points"] = []
            _analysis["opening_name"] = None

        return jsonify(build_state(game))


@app.route("/api/resign", methods=["POST"])
@app.route("/resign", methods=["POST"])
def resign_route():
    global game
    with _lock:
        if game["game_over"]:
            return jsonify({"error": "Game is already over."}), 400
        game["game_over"] = True
        # A search thread may be mid-move; it bails on game_over, but clear the
        # flag here so the UI never gets stuck showing "engine thinking".
        game["engine_thinking"] = False
        game["draw_offer"] = {"pending": False, "offered_by": None}
        if game["human_side"] == 1:
            game["result"] = "Black wins"; game["reason"] = "by resignation"
        else:
            game["result"] = "White wins"; game["reason"] = "by resignation"
        game["_analysis_triggered"] = True
        _trigger_analysis(list(game["position_history"]))
        return jsonify(build_state(game))


def run_ai_draw_response():
    """FIX-2: captures game_id so a stale draw-response can't affect a new game."""
    global game
    time.sleep(1.0)

    with _lock:
        # FIX-2: check epoch
        my_game_id = game.get("game_id", "")

    time.sleep(0.0)   # yield

    with _lock:
        if game.get("game_id", "") != my_game_id:
            return
        if not game["draw_offer"]["pending"] or game["game_over"]:
            return
        mn = len(game["move_history"])
        cp = _display_eval(game["board"])
        ai_side = -game["human_side"]
        if ai_should_accept_draw(cp, mn, ai_side):
            game["game_over"] = True
            game["result"] = "Draw"
            game["reason"] = "draw by agreement"
            game["draw_offer"] = {"pending": False, "offered_by": None}
        else:
            game["draw_offer"] = {"pending": False, "offered_by": None}
            game["ai_declined_draw"] = True


@app.route("/api/offer_draw", methods=["POST"])
def offer_draw_route():
    with _lock:
        if game["game_over"]: return jsonify({"error": "Game over."}), 400
        if game["draw_offer"]["pending"]: return jsonify({"error": "Already pending."}), 400
        game["draw_offer"] = {"pending": True, "offered_by": "w" if game["human_side"] == 1 else "b"}
        threading.Thread(target=run_ai_draw_response, daemon=True).start()
        return jsonify(build_state(game))


@app.route("/api/accept_draw", methods=["POST"])
def accept_draw_route():
    with _lock:
        if not game["draw_offer"]["pending"]: return jsonify({"error": "No offer pending."}), 400
        game["game_over"] = True; game["result"] = "Draw"; game["reason"] = "draw by agreement"
        game["draw_offer"] = {"pending": False, "offered_by": None}
        return jsonify(build_state(game))


@app.route("/api/decline_draw", methods=["POST"])
def decline_draw_route():
    with _lock:
        game["draw_offer"] = {"pending": False, "offered_by": None}
        return jsonify(build_state(game))


@app.route("/api/claim_draw", methods=["POST"])
def claim_draw_route():
    with _lock:
        if not game.get("draw_claimable"): return jsonify({"error": "Not claimable."}), 400
        game["game_over"] = True; game["result"] = "Draw"; game["reason"] = "threefold repetition"
        return jsonify(build_state(game))


@app.route("/api/set_depth", methods=["POST"])
def set_depth_route():
    data = request.get_json() or {}
    try:
        depth = max(1, min(10, int(data.get("depth", 5))))
    except (TypeError, ValueError):
        return jsonify({"error": "depth must be an integer"}), 400
    with _lock:
        game["engine_depth"] = depth
    return jsonify({"depth": depth})


@app.route("/api/eval_history", methods=["GET"])
def eval_history_route():
    with _lock:
        return jsonify(game.get("eval_history", []))


# ===========================================================================
# Navigate (read-only review — FIX-4: blocked while game is live)
# ===========================================================================

@app.route("/api/navigate", methods=["POST"])
def navigate_route():
    data = request.get_json() or {}
    move_index = data.get("move_index")
    if move_index is None:
        return jsonify({"error": "move_index is required"}), 400

    with _lock:
        # FIX-4: block review navigation while a game is in progress
        if not game["game_over"]:
            return jsonify({"error": "Game still in progress. Finish the game to review."}), 400
        history = list(game["position_history"])

    if not isinstance(move_index, int) or move_index < 0 or move_index >= len(history):
        return jsonify({"error": f"move_index {move_index} out of range (0-{len(history)-1})"}), 400

    pos = history[move_index]
    try:
        temp = Board(); temp.parse_fen(pos["fen_after"])
        board_grid = board_to_grid(temp)
    except Exception as e:
        return jsonify({"error": f"Failed to parse FEN: {e}"}), 500

    with _analysis_lock:
        analysis_entry = dict(_analysis["moves"][move_index]) if move_index < len(_analysis["moves"]) else pos

    return jsonify({"board": board_grid, "fen": pos["fen_after"],
                    "move_index": move_index, "analysis": analysis_entry})


@app.route("/api/opening_name", methods=["GET"])
def opening_name_route():
    with _analysis_lock:
        return jsonify({"opening": _analysis["opening_name"]})


# ===========================================================================
# Explore mode (FIX-4: also blocked while game is live, checked in start_explore)
# ===========================================================================

_explore_board = None
_explore_board_lock = threading.Lock()


@app.route("/api/review/start_explore", methods=["POST"])
def start_explore_route():
    global _explore_board
    data = request.get_json() or {}
    move_index = data.get("move_index")
    if move_index is None:
        return jsonify({"error": "move_index is required"}), 400

    with _lock:
        # FIX-4: block while live
        if not game["game_over"]:
            return jsonify({"error": "Game still in progress."}), 400
        history = list(game["position_history"])

    if not isinstance(move_index, int) or move_index < 0 or move_index >= len(history):
        return jsonify({"error": f"move_index {move_index} out of range"}), 400

    fen = history[move_index]["fen_after"]
    try:
        b = Board(); b.parse_fen(fen)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    with _explore_board_lock:
        _explore_board = b

    return jsonify({"board": board_to_grid(b), "fen": fen,
                    "move_index": move_index, "legal_moves": all_legal_moves_map(b)})


@app.route("/api/review/explore_move", methods=["POST"])
def explore_move_route():
    global _explore_board
    data = request.get_json() or {}
    move_str = data.get("from","") + data.get("to","") + (data.get("promotion","") or "")

    with _explore_board_lock:
        if _explore_board is None:
            return jsonify({"error": "No explore session active."}), 400
        move_obj = parse_human_move(move_str, _explore_board)
        if move_obj is None:
            return jsonify({"error": f"Illegal move: {move_str}"}), 400
        make_move_v2(_explore_board, move_obj)
        new_fen = _explore_board.to_fen()
        grid    = board_to_grid(_explore_board)
        legal   = all_legal_moves_map(_explore_board)
        try:
            # Quick eval — use a throwaway state so it never shares with live/analysis
            ev = _analyse_multipv(_explore_board, 8, 0.5, SearchState(), lines=1)
            quick_eval = ev[0]["score"] if ev else 0
        except Exception:
            quick_eval = evaluate(_explore_board)

    return jsonify({"board": grid, "fen": new_fen, "legal_moves": legal, "quick_eval": quick_eval})


@app.route("/api/review/exit_explore", methods=["POST"])
def exit_explore_route():
    global _explore_board
    with _explore_board_lock:
        _explore_board = None
    return jsonify({"status": "ok"})


# ===========================================================================
# Analysis board — set up an arbitrary position and play against the engine's
# best move ("engine best-move <-> my counter"). Reuses the explore session so
# the board state is shared with /api/review/explore_move.
# ===========================================================================

@app.route("/api/setup", methods=["POST"])
def setup_route():
    """Start an analysis-board session from an arbitrary FEN. Generalises the
    explore session, which previously only started from a finished-game move."""
    global _explore_board
    data = request.get_json(silent=True) or {}
    fen = (data.get("fen") or "").strip()
    if not fen:
        return jsonify({"error": "No FEN provided."}), 400
    try:
        b = Board(); b.parse_fen(fen)
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"Invalid FEN: {e}"}), 400
    with _explore_board_lock:
        _explore_board = b
    return jsonify({"fen": b.to_fen(), "board": board_to_grid(b),
                    "side": b.side, "legal_moves": all_legal_moves_map(b)})


def _terminal_payload(board):
    """Grid + reason when the current position has no legal moves."""
    reason = "checkmate" if is_in_check(board, board.side) else "stalemate"
    return {"game_over": True, "reason": reason, "fen": board.to_fen(),
            "board": board_to_grid(board), "legal_moves": {}}


@app.route("/api/analysis/best_move", methods=["POST"])
def analysis_best_move_route():
    """Engine's best move for the current analysis-board position: one search
    with a throwaway SearchState (never shares with the live game/analysis).

    Body (all optional):
      fen   — set/replace the analysis board first (skip a separate /api/setup)
      play  — when true, also play the move on the shared board and return the
              new position (enables the engine-move <-> my-counter loop)
    Returns best_uci/best_san, eval (White POV cp), win_pct and the PV.
    """
    global _explore_board
    data = request.get_json(silent=True) or {}
    play = bool(data.get("play"))
    fen = (data.get("fen") or "").strip()

    with _explore_board_lock:
        if fen:
            try:
                nb = Board(); nb.parse_fen(fen)
            except Exception as e:  # noqa: BLE001
                return jsonify({"error": f"Invalid FEN: {e}"}), 400
            _explore_board = nb
        if _explore_board is None:
            return jsonify({"error": "No position set. Call /api/setup first."}), 400

        board = _explore_board
        if not legal_moves(board):
            return jsonify(_terminal_payload(board))

        try:
            results = _analyse_multipv(board, INTERACTIVE_MAX_DEPTH,
                                       INTERACTIVE_TIME_LIMIT,
                                       SearchState(), lines=1)
        except Exception as e:  # noqa: BLE001
            return jsonify({"error": f"Search failed: {e}"}), 500
        if not results:
            return jsonify({"error": "No move found."}), 500

        best = results[0]
        best_move = best["move"]
        best_uci = str(best_move)
        score = best["score"]                 # White POV centipawns

        base_fen = board.to_fen()
        tmp = Board(); tmp.parse_fen(base_fen)
        try:
            best_san = to_san(tmp, best_move)
        except Exception:
            best_san = best_uci

        pv_board = Board(); pv_board.parse_fen(base_fen)
        pv_parts = []
        for pv_move in best.get("pv", [])[:6]:
            try:
                pv_parts.append(to_san(pv_board, pv_move))
            except Exception:
                break
            make_move_v2(pv_board, pv_move)
        pv_line = " ".join(pv_parts) if pv_parts else best_san

        resp = {"best_uci": best_uci, "best_san": best_san,
                "eval": score, "win_pct": round(_win_pct(score), 1),
                "pv": pv_line, "played": False, "fen": base_fen}

        if play:
            make_move_v2(board, best_move)
            over = not legal_moves(board)
            resp.update({
                "played": True, "fen": board.to_fen(),
                "board": board_to_grid(board),
                "legal_moves": {} if over else all_legal_moves_map(board),
                "move": {"from": square_name(best_move.from_sq),
                         "to": square_name(best_move.to_sq)},
                "game_over": over,
                "reason": (("checkmate" if is_in_check(board, board.side)
                            else "stalemate") if over else None),
            })
        return jsonify(resp)


# ===========================================================================
# Analysis
# ===========================================================================

def _win_pct(cp_white: float) -> float:
    """Convert a centipawn eval (White's POV) to a 0..100 win-percentage,
    using Lichess' winning-chances curve. Evals are capped at +-1000cp."""
    cp = max(-1000.0, min(1000.0, float(cp_white)))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * cp)) - 1.0)


def _move_accuracy(win_pct_drop: float) -> float:
    """Per-move accuracy from the drop in win-% caused by the move.
    This is the real Lichess formula — its input is a win-% delta (0..100),
    NOT a raw centipawn loss (the previous bug, which collapsed accuracy)."""
    acc = 103.1668 * math.exp(-0.04354 * win_pct_drop) - 3.1669
    return max(0.0, min(100.0, acc))


def _calc_accuracy(win_pct_drops: list) -> float:
    """Game accuracy = mean of the per-move accuracies (each derived from that
    move's win-% drop). Empty -> 100.0 (no moves to penalise)."""
    if not win_pct_drops:
        return 100.0
    accs = [_move_accuracy(d) for d in win_pct_drops]
    return round(sum(accs) / len(accs), 1)


def _est_rating(acc):
    """Rough performance-rating estimate from a player's game accuracy.
    Tuned so ~68% -> ~1050 and ~38% -> ~100, matching chess.com's ballpark."""
    if acc is None:
        return None
    return int(max(100, min(3000, round((acc - 40.0) * 38.0))))


def _phase_of(fen: str, move_number: int) -> str:
    """Bucket a position into opening / middlegame / endgame for phase ratings."""
    placement = fen.split(" ")[0]
    heavy = sum(1 for ch in placement if ch in "nbrqNBRQ")   # non-king, non-pawn
    if heavy <= 6:
        return "endgame"
    if move_number <= 16:        # first 8 full moves
        return "opening"
    return "middlegame"


def _select_turning_points(move_drops, limit: int = 3, min_drop: float = 15.0) -> list:
    """Pick the moves that most changed the game's direction.

    move_drops - list of (move_index, win%_drop) for every analysed move.
    A turning point is a move that lost at least `min_drop` win%; the `limit`
    biggest such drops are returned, in play order, for eval-graph markers.
    """
    significant = [(i, d) for (i, d) in move_drops if d is not None and d >= min_drop]
    significant.sort(key=lambda t: t[1], reverse=True)
    return sorted(i for i, _ in significant[:limit])


def _detect_sacrifice(fen_before: str, played_uci: str, wp_after: float) -> bool:
    """True if the played move is a *real* material sacrifice that keeps the
    moving side well-placed (win% >= 50 afterwards). Sharper than the old
    pawn-defender-only test — it now recognises two kinds of sac:

      - a capture that loses material in the exchange sequence (SEE < 0), e.g.
        an exchange sac RxN where the rook is lost for a knight; and
      - a quiet move of a >= minor piece onto a square where the opponent can
        win it (attacked by an enemy pawn, or attacked and undefended).

    Pure given the FEN — used by the analysis worker and covered by tests.
    """
    if wp_after < 50.0:
        return False
    try:
        b = Board(); b.parse_fen(fen_before)
        mv = parse_human_move(played_uci, b)
        if mv is None:
            return False
        piece = b.mailbox[mv.from_sq]
        if _PIECE_VALUE_CP.get(piece, 0) < 300:
            return False                       # only >= minor pieces count
        if mv.captured != EMPTY:
            # A capture is a sac only if the exchange sequence loses material.
            return static_exchange_eval(b, mv) < 0
        # Quiet move: did we plant a valuable piece where it can be won?
        own = b.side                           # 1=white, -1=black (mover)
        enemy = -own
        make_move_v2(b, mv)
        try:
            to = mv.to_sq
            enemy_pawn = bP if enemy == -1 else wP
            pdirs = (-9, -11) if enemy == -1 else (9, 11)
            pawn_attacks = any(b.mailbox[to + d] == enemy_pawn for d in pdirs)
            enemy_attacks = is_square_attacked(b, to, enemy)
            own_defends = is_square_attacked(b, to, own)
        finally:
            unmake_move_v2(b, mv)
        if pawn_attacks:
            return True                        # given up for (at most) a pawn
        return enemy_attacks and not own_defends
    except Exception:
        return False


def _classify(played_is_best: bool, drop: float, before_wp: float, after_wp: float,
              second_gap: float, is_sacrifice: bool, is_book: bool) -> str:
    """chess.com-style classification driven by win-% drop (0..100).

    drop        - win% lost by the move (for the side that moved)
    before_wp   - win% of the best line (mover's POV) before the move
    after_wp    - win% actually reached (mover's POV) after the move
    second_gap  - how much better the best move is than the 2nd-best (mover POV)
    is_sacrifice/is_book - special-case flags
    """
    if is_book:
        return "Book"
    if played_is_best:
        if is_sacrifice and after_wp >= 50.0:
            return "Brilliant"
        # Only-move: the best move is the *sole* move that holds — every
        # alternative collapses by >= 30 win%. Finding it is "Great".
        if second_gap >= 30.0:
            return "Great"
        return "Best"
    if drop <= 2.0:
        # Nearly as good as the top move. If it was the only strong option
        # (everything else much worse), that's a "Great" find.
        return "Great" if second_gap >= 10.0 else "Excellent"
    if drop <= 5.0:
        return "Good"
    if drop <= 10.0:
        return "Inaccuracy"
    # A sizable error. If the player was clearly winning and merely let some of
    # the advantage slip (without collapsing into a lost position) it's a "Miss"
    # (a missed conversion), otherwise a Mistake/Blunder by magnitude.
    if before_wp >= 65.0 and after_wp >= 35.0:
        return "Miss"
    if drop <= 20.0:
        return "Mistake"
    return "Blunder"


# ---------------------------------------------------------------------------
# Analysis engine bridge (B1 "real engine" review): ground truth comes from
# the RUST engine over UCI when its binary is built (+436 Elo over the
# in-process Python engine), with a transparent fallback to Python
# analyse_position. Multi-PV mirrors analyse_position's exclusion loop via
# the engine's `go ... excludemoves` extension. YF_ANALYSIS_ENGINE=python
# forces the old path; =rust fails loud if the binary is missing.
# ---------------------------------------------------------------------------
_ANALYSIS_ENGINE_MODE = os.environ.get("YF_ANALYSIS_ENGINE", "auto")
_rust_analyst = None          # _UciAnalyst | None (untried) | False (unavailable)
_rust_analyst_lock = threading.Lock()


class _UciAnalyst:
    """One persistent Rust engine process for all analysis (its TT stays warm
    across positions). Callers serialise on _rust_analyst_lock — analysis
    arrives from several threads (post-game worker, live precompute,
    interactive endpoints) and UCI is a single conversation."""

    def __init__(self, exe):
        from ab_harness import UciEngine
        self._eng = UciEngine(f'"{exe}"', name="analysis")
        self._eng.new_game()

    def analyse_fen(self, fen, movetime_ms, excluded=()):
        """-> (bestmove_uci_or_None, stm_score_cp, [pv_uci, ...]), or None if
        the engine process died. bestmove None means the engine answered
        `bestmove 0000` (no legal move — mate/stalemate)."""
        eng = self._eng
        while not eng._q.empty():
            try:
                eng._q.get_nowait()
            except Exception:  # noqa: BLE001
                break
        eng._send(f"position fen {fen}")
        go = f"go movetime {int(movetime_ms)}"
        if excluded:
            go += " excludemoves " + " ".join(excluded)
        eng._send(go)
        score, pv = None, []
        end = time.time() + movetime_ms / 1000.0 + 10.0
        while time.time() < end:
            try:
                line = eng._q.get(timeout=0.25)
            except queue.Empty:
                if eng.proc.poll() is not None:
                    return None
                continue
            if line.startswith("info ") and " score " in line:
                toks = line.split()
                try:
                    si = toks.index("score")
                    if toks[si + 1] == "cp":
                        score = int(toks[si + 2])
                    elif toks[si + 1] == "mate":
                        m = int(toks[si + 2])
                        plies = max(1, 2 * abs(m) - 1)
                        score = (1000000 - plies) * (1 if m > 0 else -1)
                    if "pv" in toks:
                        pv = toks[toks.index("pv") + 1:]
                except (ValueError, IndexError):
                    pass
            elif line.startswith("bestmove"):
                parts = line.split()
                mv = parts[1] if len(parts) > 1 and parts[1] != "0000" else None
                return mv, score, pv
        return None

    def quit(self):
        self._eng.quit()


def _get_rust_analyst():
    global _rust_analyst
    if _ANALYSIS_ENGINE_MODE == "python" or _rust_analyst is False:
        return None
    if _rust_analyst is not None:
        return _rust_analyst
    with _rust_analyst_lock:
        if _rust_analyst is None:
            try:
                from ab_harness import find_engine_exe
                exe = os.environ.get("YF_ANALYSIS_EXE") or find_engine_exe()
                if not exe:
                    raise RuntimeError("Rust engine binary not built")
                _rust_analyst = _UciAnalyst(exe)
                print(f"[Analysis] ground truth: Rust engine ({exe})")
            except Exception as e:  # noqa: BLE001
                if _ANALYSIS_ENGINE_MODE == "rust":
                    raise
                print(f"[Analysis] Rust engine unavailable ({e}); "
                      f"using in-process Python engine")
                _rust_analyst = False
                return None
    return _rust_analyst or None


def _analyse_multipv(board, max_depth, time_limit, state, lines=3):
    """Drop-in for analyse_position — identical return shape
    [{move, score (White POV), pv}] — searched by the Rust engine when
    available. An engine crash heals itself (respawn on next call) and this
    call falls back to the Python engine, so review never breaks."""
    global _rust_analyst
    analyst = _get_rust_analyst()
    if analyst is None:
        return analyse_position(board, max_depth=max_depth,
                                time_limit=time_limit, state=state)
    fen = board.to_fen()
    stm_white = board.side == 1
    per_pass_ms = max(60, int(time_limit * 1000 / max(1, lines)))
    results, excluded = [], []
    try:
        with _rust_analyst_lock:
            for _ in range(lines):
                out = analyst.analyse_fen(fen, per_pass_ms, excluded)
                if out is None:
                    raise RuntimeError("analysis engine died mid-search")
                mv_uci, score_stm, pv_ucis = out
                # mv repeating despite exclusion = engine build without the
                # excludemoves extension: keep line 1, skip the rest.
                if mv_uci is None or mv_uci in excluded:
                    break
                pb = Board(); pb.parse_fen(fen)
                mv = parse_human_move(mv_uci, pb)
                if mv is None:
                    break  # engine/referee disagree: trust the referee
                pv_moves = []
                pvb = Board(); pvb.parse_fen(fen)
                for u in (pv_ucis or [mv_uci])[:8]:
                    m = parse_human_move(u, pvb)
                    if m is None:
                        break
                    pv_moves.append(m)
                    make_move_v2(pvb, m)
                if not pv_moves or str(pv_moves[0]) != mv_uci:
                    pv_moves = [mv]
                score = score_stm if score_stm is not None else 0
                results.append({"move": mv,
                                "score": score if stm_white else -score,
                                "pv": pv_moves})
                excluded.append(mv_uci)
    except Exception as e:  # noqa: BLE001 - engine crash: heal + fall back
        try:
            if _rust_analyst not in (None, False):
                _rust_analyst.quit()
        except Exception:  # noqa: BLE001
            pass
        _rust_analyst = None
        print(f"[Analysis] Rust engine error ({e}); Python fallback for this position")
        return analyse_position(board, max_depth=max_depth,
                                time_limit=time_limit, state=state)
    return results


def _analyze_one(fen: str, state) -> dict:
    """Deep-search a single position and return its score (White POV), best
    move (uci + san) and principal variation. Shared by the live pre-compute
    and the post-game worker so both produce identical, comparable results."""
    b = Board(); b.parse_fen(fen)
    results = _analyse_multipv(b, ANALYSIS_MAX_DEPTH, ANALYSIS_TIME_LIMIT, state)
    if results:
        best = results[0]
        best_uci = str(best["move"])
        b2 = Board(); b2.parse_fen(fen)
        try:
            best_san = to_san(b2, best["move"])
        except Exception:
            best_san = best_uci
        try:
            pv_board = Board(); pv_board.parse_fen(fen)
            pv_parts = []
            for pv_move in best["pv"][:5]:
                pv_parts.append(to_san(pv_board, pv_move))
                make_move_v2(pv_board, pv_move)
            pv_line = " ".join(pv_parts)
        except Exception:
            pv_line = best_uci
        # Second-best line (multi-PV). Surfaced in the report as "also good".
        second_score = second_uci = second_san = second_pv_line = None
        if len(results) > 1:
            second = results[1]
            second_score = second["score"]
            second_uci = str(second["move"])
            b3 = Board(); b3.parse_fen(fen)
            try:
                second_san = to_san(b3, second["move"])
            except Exception:
                second_san = second_uci
            try:
                pv_board2 = Board(); pv_board2.parse_fen(fen)
                pv_parts2 = []
                for pv_move in second["pv"][:5]:
                    pv_parts2.append(to_san(pv_board2, pv_move))
                    make_move_v2(pv_board2, pv_move)
                second_pv_line = " ".join(pv_parts2)
            except Exception:
                second_pv_line = second_uci
        return {"score": best["score"], "best_uci": best_uci,
                "best_san": best_san, "pv_line": pv_line,
                "second_score": second_score, "second_uci": second_uci,
                "second_san": second_san, "second_pv_line": second_pv_line}
    # No legal move: checkmate (huge loss for side to move) or stalemate (0).
    score = (-1000000 if is_in_check(b, b.side) else 0) * (1 if b.side == 1 else -1)
    return {"score": score, "best_uci": None, "best_san": None,
            "pv_line": None, "second_score": None, "second_uci": None,
            "second_san": None, "second_pv_line": None}


def _reset_precomp(gen: str) -> None:
    """Start a fresh pre-compute generation (called on new game)."""
    global _precomp_gen
    with _precomp_lock:
        _precomp_gen = gen
        _precomp.clear()


def _enqueue_precomp(fen: str) -> None:
    """Queue a position for background deep-search during the human's turn."""
    if fen:
        _precomp_queue.put((_precomp_gen, fen))


def _incremental_worker() -> None:
    """Background thread: deep-search queued positions while the engine is idle,
    caching results by FEN for an instant post-game report."""
    incr_state = SearchState()
    # Strip the contempt bias exactly like the post-game analysis (thread-local).
    _analysis_thread_active.active = True
    while True:
        try:
            gen, fen = _precomp_queue.get()
        except Exception:
            continue
        if gen != _precomp_gen:
            continue                      # stale game — drop it
        with _precomp_lock:
            if fen in _precomp:
                continue                  # already cached
        # Yield the CPU while the engine is searching OR the post-game report is
        # generating, so neither gameplay nor the report is slowed by precompute.
        while (_engine_busy.is_set() or _postgame_busy.is_set()) and gen == _precomp_gen:
            time.sleep(0.05)
        if gen != _precomp_gen:
            continue
        try:
            res = _analyze_one(fen, incr_state)
        except Exception as e:
            print(f"  [Precompute] error: {e}")
            continue
        with _precomp_lock:
            if gen == _precomp_gen:
                _precomp[fen] = res


threading.Thread(target=_incremental_worker, daemon=True).start()


def _run_analysis_worker(positions: list) -> None:
    """Isolated SearchState, real (win%-based) accuracy, warm TT, and reuse of
    the live incremental pre-compute cache so the report is near-instant."""
    _ANALYSIS_MAX_DEPTH = ANALYSIS_MAX_DEPTH
    _ANALYSIS_TIME_LIMIT = ANALYSIS_TIME_LIMIT

    global _analysis
    total = len(positions)
    with _precomp_lock:
        uncached = sum(1 for p in positions if p.get("fen_before") not in _precomp)
    estimated_secs = max(1, uncached) * _ANALYSIS_TIME_LIMIT
    print(f"  [Analysis] {total} positions ({uncached} to search), ~{estimated_secs:.0f}s "
          f"(depth={_ANALYSIS_MAX_DEPTH}, {_ANALYSIS_TIME_LIMIT}s each)")

    _analysis_thread_active.active = True
    _postgame_busy.set()   # pause the incremental precompute while we run

    # FIX-6: one SearchState for the ENTIRE analysis run; never shared with
    # the live game thread. The TT stays warm across all positions and all
    # multi-PV passes within each position (FIX-8).
    analysis_state = SearchState()

    try:
        with _analysis_lock:
            _analysis["status"] = "running"
            _analysis["progress"] = 0
            _analysis["total"] = total
            _analysis["moves"] = [dict(p) for p in positions]
            _analysis["white_stats"] = _empty_stats()
            _analysis["black_stats"] = _empty_stats()
            _analysis["white_phases"] = _empty_phases()
            _analysis["black_phases"] = _empty_phases()
            _analysis["white_rating"] = None
            _analysis["black_rating"] = None
            _analysis["critical_moment"] = None
            _analysis["turning_points"] = []
            _analysis["opening_name"] = None
            _analysis["white_accuracy"] = None
            _analysis["black_accuracy"] = None

        white_drops, black_drops = [], []   # per-move win-% drops (for accuracy)
        white_phase_drops = {"opening": [], "middlegame": [], "endgame": []}
        black_phase_drops = {"opening": [], "middlegame": [], "endgame": []}
        max_swing, critical_idx = 0, None
        turning_drops = []          # (move_index, win%_drop) for turning points
        brilliant_count = 0
        _BRILLIANT_CAP = 2

        search_scores, second_scores, best_ucis, best_sans, pv_lines = [], [], [], [], []
        second_ucis, second_sans, second_pv_lines = [], [], []

        # ---- PASS 1: search every position (reuse the live pre-compute cache) ----
        for idx, pos in enumerate(_analysis["moves"]):
            try:
                if pos.get("move_number", 99) <= 15:
                    fp = pos["fen_before"].split(" ")[0]
                    if fp in OPENING_BOOK:
                        with _analysis_lock:
                            _analysis["opening_name"] = OPENING_BOOK[fp]

                fen_b = pos["fen_before"]
                with _precomp_lock:
                    cached = _precomp.get(fen_b)
                r = cached if cached is not None else _analyze_one(fen_b, analysis_state)
                search_scores.append(r["score"]); best_ucis.append(r["best_uci"])
                best_sans.append(r["best_san"]); pv_lines.append(r["pv_line"])
                second_scores.append(r.get("second_score"))
                second_ucis.append(r.get("second_uci"))
                second_sans.append(r.get("second_san"))
                second_pv_lines.append(r.get("second_pv_line"))
            except Exception as e:
                print(f"  [Analysis] Error pos {idx}: {e}")
                search_scores.append(None); best_ucis.append(None)
                best_sans.append(None); pv_lines.append(None); second_scores.append(None)
                second_ucis.append(None); second_sans.append(None); second_pv_lines.append(None)

            try:
                _sse_queue.put_nowait(json.dumps({
                    "progress": idx + 1, "total": total,
                    "current_move": pos.get("move_san", ""),
                    "estimated_total_secs": estimated_secs,
                }))
            except queue.Full:
                pass

        # Search final position (cache-aware)
        try:
            final_fen = _analysis["moves"][-1]["fen_after"]
            b_final = Board(); b_final.parse_fen(final_fen)
            mvs = legal_moves(b_final)
            if not mvs:
                fs = (-1000000 if is_in_check(b_final, b_final.side) else 0)
            else:
                with _precomp_lock:
                    cached = _precomp.get(final_fen)
                fs = (cached if cached is not None
                      else _analyze_one(final_fen, analysis_state))["score"]
            search_scores.append(fs)
        except Exception as e:
            print(f"  [Analysis] Error final pos: {e}")
            search_scores.append(0)

        # ---- PASS 2: classify ----
        raw_cp_losses = []
        for idx, pos in enumerate(_analysis["moves"]):
            best_score = search_scores[idx]
            next_score = search_scores[idx + 1]
            best_uci   = best_ucis[idx]
            best_san   = best_sans[idx]
            pv_line    = pv_lines[idx]

            if best_score is None or next_score is None:
                raw_cp_losses.append(None); continue

            side = pos["side"]
            played_uci    = pos["move_uci"]
            played_is_best = (best_uci == played_uci)

            if played_is_best:
                cp_loss = 0
            else:
                cp_loss = max(0, (best_score - next_score) if side == "w" else (next_score - best_score))
                cp_loss = min(cp_loss, 1000)

            # Win% from the moving side's POV (scores are White POV; flip for Black).
            second_score = second_scores[idx]
            if side == "w":
                wp_before = _win_pct(best_score); wp_after = _win_pct(next_score)
                wp_second = _win_pct(second_score) if second_score is not None else wp_before
            else:
                wp_before = _win_pct(-best_score); wp_after = _win_pct(-next_score)
                wp_second = _win_pct(-second_score) if second_score is not None else wp_before
            drop = 0.0 if played_is_best else max(0.0, wp_before - wp_after)
            second_gap = max(0.0, wp_before - wp_second)

            # Opening-book move? (free — excluded from accuracy)
            is_book = (pos.get("move_number", 99) <= 12
                       and pos["fen_before"].split(" ")[0] in OPENING_BOOK)

            # Sacrifice detection for Brilliant: a >=minor piece offered to a
            # square defended by an enemy pawn, position still good afterwards.
            is_sacrifice = False
            if played_is_best and drop <= 2.0 and not is_book and brilliant_count < _BRILLIANT_CAP:
                is_sacrifice = _detect_sacrifice(pos["fen_before"], played_uci, wp_after)

            clf = _classify(played_is_best, drop, wp_before, wp_after,
                            second_gap, is_sacrifice, is_book)
            if clf == "Brilliant":
                brilliant_count += 1
                if brilliant_count > _BRILLIANT_CAP:
                    clf = "Best"

            swing = abs(next_score - best_score)
            if swing > max_swing:
                max_swing = swing; critical_idx = idx
            turning_drops.append((idx, drop))

            # Accuracy & phase ratings (book moves excluded — they're "free").
            phase = _phase_of(pos["fen_before"], pos.get("move_number", 1))
            if not is_book:
                if side == "w":
                    white_drops.append(drop); white_phase_drops[phase].append(drop)
                else:
                    black_drops.append(drop); black_phase_drops[phase].append(drop)

            raw_cp_losses.append((idx, cp_loss, side))

            with _analysis_lock:
                _analysis["moves"][idx]["classification"] = clf
                _analysis["moves"][idx]["best_move_uci"]  = best_uci
                _analysis["moves"][idx]["best_move_san"]  = best_san
                _analysis["moves"][idx]["best_move_eval"] = best_score
                _analysis["moves"][idx]["engine_line"]    = pv_line
                _analysis["moves"][idx]["second_move_uci"]  = second_ucis[idx]
                _analysis["moves"][idx]["second_move_san"]  = second_sans[idx]
                _analysis["moves"][idx]["second_move_eval"] = second_scores[idx]
                _analysis["moves"][idx]["second_line"]      = second_pv_lines[idx]
                _analysis["moves"][idx]["cp_loss"]        = cp_loss
                _analysis["moves"][idx]["phase"]          = phase
                key = clf.lower()
                if side == "w":
                    if key in _analysis["white_stats"]: _analysis["white_stats"][key] += 1
                else:
                    if key in _analysis["black_stats"]: _analysis["black_stats"][key] += 1
                _analysis["progress"] = idx + 1
                _analysis["current_move"] = pos.get("move_san","")
                _analysis["white_accuracy"] = _calc_accuracy(white_drops)
                _analysis["black_accuracy"] = _calc_accuracy(black_drops)
                _analysis["critical_moment"] = critical_idx

        # ---- Per-phase accuracy + estimated game rating per side ----
        with _analysis_lock:
            _analysis["white_phases"] = {
                ph: (_calc_accuracy(d) if d else None) for ph, d in white_phase_drops.items()}
            _analysis["black_phases"] = {
                ph: (_calc_accuracy(d) if d else None) for ph, d in black_phase_drops.items()}
            _analysis["white_rating"] = _est_rating(_analysis["white_accuracy"])
            _analysis["black_rating"] = _est_rating(_analysis["black_accuracy"])

        # ---- PASS 3: quality_score percentile ----
        valid_flat = [e[1] for e in raw_cp_losses if e is not None]
        if valid_flat:
            sorted_cp = sorted(valid_flat)
            n = len(sorted_cp)
            with _analysis_lock:
                for entry in raw_cp_losses:
                    if entry is None: continue
                    mi, cv, _ = entry
                    rank = sum(1 for v in sorted_cp if v <= cv)
                    _analysis["moves"][mi]["quality_score"] = round(
                        max(0.0, min(100.0, 100.0 * (1.0 - rank / n))), 1)

        with _analysis_lock:
            _analysis["status"] = "complete"
            _analysis["critical_moment"] = critical_idx
            _analysis["turning_points"] = _select_turning_points(turning_drops)

        try: _sse_queue.put_nowait("__done__")
        except queue.Full: pass

    except Exception as e:
        print(f"  [Analysis] Fatal: {e}")
        with _analysis_lock: _analysis["status"] = "complete"
        try: _sse_queue.put_nowait("__done__")
        except queue.Full: pass
    finally:
        _analysis_thread_active.active = False
        _postgame_busy.clear()


def _trigger_analysis(positions: list) -> None:
    if not positions:
        return
    _analysis_executor.submit(_run_analysis_worker, positions)


@app.route("/api/analyse_game", methods=["POST"])
def analyse_game_route():
    with _lock:
        if not game["game_over"]:
            return jsonify({"error": "Game not over yet."}), 400
        positions = list(game["position_history"])
    _trigger_analysis(positions)
    return jsonify({"status": "started", "total": len(positions)})


# ===========================================================================
# Import external games for analysis (PGN paste / .pgn upload / PDF / FEN)
# ===========================================================================

def _import_response(parsed: dict) -> dict:
    """Install a parsed game and build the JSON payload for the frontend:
    the fresh game state plus a light summary (headers + move count)."""
    with _lock:
        load_imported_game(parsed)
        state = build_state(game)
        headers = game.get("import_headers", {})
        total = len(game["position_history"])
    return {"status": "started", "total": total,
            "headers": headers, "state": state}


def _pgn_text_from_request():
    """Pull PGN text from either a JSON {"pgn": "..."} body or an uploaded
    file field (name 'file' or 'pgn'). Returns the text or None."""
    if request.is_json:
        data = request.get_json(silent=True) or {}
        txt = data.get("pgn")
        if txt:
            return txt
    for field in ("file", "pgn"):
        f = request.files.get(field)
        if f is not None:
            return f.read().decode("utf-8", errors="replace")
    # form-encoded fallback
    return request.form.get("pgn")


@app.route("/api/import/pgn", methods=["POST"])
def import_pgn_route():
    text = _pgn_text_from_request()
    if not text or not text.strip():
        return jsonify({"error": "No PGN provided."}), 400
    try:
        parsed = parse_pgn(text)
    except PGNError as e:
        return jsonify({"error": f"Could not parse PGN: {e}"}), 400
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"Unexpected error parsing PGN: {e}"}), 400
    try:
        return jsonify(_import_response(parsed))
    except PGNError as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/import/pdf", methods=["POST"])
def import_pdf_route():
    f = request.files.get("file") or request.files.get("pdf")
    if f is None:
        return jsonify({"error": "No PDF file uploaded."}), 400
    data = f.read()
    try:
        text = extract_pgn_text_from_pdf(data)
    except RuntimeError as e:
        # Scanned/imageless PDF, or no PDF library — friendly message.
        return jsonify({"error": str(e)}), 422
    try:
        parsed = parse_pgn(text)
    except PGNError as e:
        return jsonify({"error": f"Extracted text isn't a readable PGN: {e}"}), 400
    try:
        return jsonify(_import_response(parsed))
    except PGNError as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/import/fen", methods=["POST"])
def import_fen_route():
    """Jump to a single position from a FEN. Sets up a finished 0-move game so
    the board is shown and the Analysis Board / interactive endpoints can pick
    it up (there are no moves to review, so no analysis is triggered)."""
    data = request.get_json(silent=True) or {}
    fen = (data.get("fen") or "").strip()
    if not fen:
        return jsonify({"error": "No FEN provided."}), 400
    try:
        b = Board(); b.parse_fen(fen)
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"Invalid FEN: {e}"}), 400

    global game, _current_game_id
    with _lock:
        new_game_id = uuid.uuid4().hex
        _current_game_id = new_game_id
        _reset_precomp(new_game_id)
        init_eval = _display_eval(b)
        game = {
            "game_id": new_game_id, "state_version": 0, "board": b,
            "turn": "w" if b.side == 1 else "b", "human_side": b.side,
            "move_history": [], "position_history": [], "_last_eval": init_eval,
            "captured_by_white": [], "captured_by_black": [],
            "eval_history": [{"move_number": 0, "side": "w" if b.side == 1 else "b",
                              "cp": init_eval, "move": None}],
            "white_time_ms": 0, "black_time_ms": 0, "increment_ms": 0,
            "last_move_time": None, "game_over": True,
            "result": "Setup position", "reason": "imported FEN",
            "history_log": [], "engine_thinking": False, "engine_depth": 5,
            "_analysis_triggered": True, "position_counts": {compute_zobrist(b): 1},
            "draw_claimable": False,
            "draw_offer": {"pending": False, "offered_by": None},
            "ai_declined_draw": False, "last_draw_offer_move": -100,
            "_search_state": SearchState(), "imported": True, "import_headers": {"FEN": fen},
        }
        state = build_state(game)
    return jsonify({"status": "ok", "fen": b.to_fen(),
                    "board": board_to_grid(b),
                    "legal_moves": all_legal_moves_map(b), "state": state})


# ---------------------------------------------------------------------------
# Lens (Phase 9): read a chessboard from the user's screen. The server runs on
# the user's own machine, so IT does the capture; the browser only drives it.
# Calibration profile is shared with lens_cli.py (same file names).
# ---------------------------------------------------------------------------
_LENS_NPZ = os.path.join(_DIR, "lens_profile_default.npz")
_LENS_META = os.path.join(_DIR, "lens_profile_default.json")
_lens_clf = None  # cached classifier; replaced on calibrate


def _lens_bbox():
    try:
        with open(_LENS_META, encoding="utf-8") as f:
            bbox = json.load(f).get("bbox")
        return [int(v) for v in bbox] if bbox else None
    except Exception:  # noqa: BLE001 - missing/corrupt meta just means "unset"
        return None


def _lens_image(data):
    """Image to scan: an uploaded screenshot (tests / saved captures) or the
    live screen at the remembered/explicit bbox."""
    import lens
    img_b64 = (data or {}).get("image_b64")
    if img_b64:
        import base64
        import io
        from PIL import Image
        return Image.open(io.BytesIO(base64.b64decode(img_b64)))
    bbox = (data or {}).get("bbox") or _lens_bbox()
    if not bbox:
        raise ValueError("No capture region set — use 'Pick region' first.")
    return lens.capture_region(bbox)


@app.route("/api/lens/status", methods=["GET"])
def lens_status_route():
    return jsonify({"calibrated": os.path.exists(_LENS_NPZ), "bbox": _lens_bbox()})


@app.route("/api/lens/pick", methods=["POST"])
def lens_pick_route():
    import subprocess
    try:
        p = subprocess.run(
            [sys.executable, os.path.join(_DIR, "tools", "lens_cli.py"), "pick"],
            capture_output=True, text=True, timeout=180, cwd=_DIR)
    except subprocess.TimeoutExpired:
        return jsonify({"error": "Region picker timed out."}), 408
    if p.returncode != 0:
        msg = (p.stderr or "").strip().splitlines()
        return jsonify({"error": msg[-1] if msg else "Picker cancelled."}), 400
    try:
        bbox = json.loads(p.stdout.strip())["bbox"]
    except Exception:  # noqa: BLE001
        return jsonify({"error": "Picker returned nothing (cancelled?)."}), 400
    with open(_LENS_META, "w", encoding="utf-8") as f:
        json.dump({"bbox": bbox}, f)
    return jsonify({"status": "ok", "bbox": bbox})


@app.route("/api/lens/calibrate", methods=["POST"])
def lens_calibrate_route():
    global _lens_clf
    import lens
    data = request.get_json(silent=True) or {}
    try:
        cells = lens.locate_board(_lens_image(data))
        clf = lens.TemplateClassifier().fit_startpos(cells)
    except (ValueError, OSError, NotImplementedError) as e:
        return jsonify({"error": str(e)}), 422
    clf.save(_LENS_NPZ)
    _lens_clf = clf
    return jsonify({"status": "ok", "bbox": _lens_bbox()})


@app.route("/api/lens/scan", methods=["POST"])
def lens_scan_route():
    global _lens_clf
    import lens
    data = request.get_json(silent=True) or {}
    if _lens_clf is None:
        if not os.path.exists(_LENS_NPZ):
            return jsonify({"error": "Lens is not calibrated — show a starting "
                                     "position in the region and calibrate first."}), 409
        _lens_clf = lens.TemplateClassifier.load(_LENS_NPZ)
    try:
        cells = lens.locate_board(_lens_image(data))
        grid = lens.classify_cells(cells, _lens_clf)
        cfg = lens.LensConfig(
            side_to_move=data.get("side") or "w",
            flipped=bool(data.get("flipped")),
            castling=(data.get("castling") or "-").strip() or "-",
            en_passant=(data.get("ep") or "-").strip() or "-")
        fen = lens.grid_to_fen(grid, cfg)
    except (ValueError, OSError, NotImplementedError) as e:
        return jsonify({"error": str(e)}), 422
    placement = fen.split()[0]
    if placement.count("K") != 1 or placement.count("k") != 1:
        return jsonify({"error": "Recognition failed (didn't find exactly one "
                                 "king per side) — recalibrate or re-pick the "
                                 "region and try again."}), 422
    try:
        b = Board()
        b.parse_fen(fen)
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"Recognised grid isn't a valid position: {e}"}), 422
    return jsonify({"status": "ok", "fen": fen})


@app.route("/api/analysis_progress", methods=["GET"])
def analysis_progress_route():
    def generate():
        while not _sse_queue.empty():
            try: _sse_queue.get_nowait()
            except queue.Empty: break
        while True:
            try:
                msg = _sse_queue.get(timeout=30)
                if msg == "__done__":
                    yield 'data: {"done": true}\n\n'; break
                yield f"data: {msg}\n\n"
            except queue.Empty:
                yield "data: {}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/api/analysis_report", methods=["GET"])
def analysis_report_route():
    with _analysis_lock:
        moves_out = [{k: v for k, v in m.items() if k != "_board"}
                     for m in _analysis["moves"]]
        return jsonify({
            "status":          _analysis["status"],
            "progress":        _analysis["progress"],
            "total":           _analysis["total"],
            "white_accuracy":  _analysis["white_accuracy"],
            "black_accuracy":  _analysis["black_accuracy"],
            "white_rating":    _analysis.get("white_rating"),
            "black_rating":    _analysis.get("black_rating"),
            "white_phases":    _analysis.get("white_phases", _empty_phases()),
            "black_phases":    _analysis.get("black_phases", _empty_phases()),
            "white_stats":     _analysis["white_stats"],
            "black_stats":     _analysis["black_stats"],
            "opening_name":    _analysis["opening_name"],
            "critical_moment": _analysis["critical_moment"],
            "turning_points":  _analysis.get("turning_points", []),
            "moves":           moves_out,
        })


# ===========================================================================
# Startup
# ===========================================================================

init_game("white", 300000, 3000)

_nnue_arg = None
for _i, _arg in enumerate(sys.argv[1:], 1):
    if _arg == "--nnue" and _i < len(sys.argv):
        _nnue_arg = sys.argv[_i + 1] if _i + 1 < len(sys.argv) else None
        break

if _nnue_arg and os.path.exists(_nnue_arg):
    try:
        from yourfish import load_nnue
        load_nnue(_nnue_arg)
        print(f"  [NNUE] Loaded weights from {_nnue_arg}")
    except Exception as e:
        print(f"  [NNUE] Failed: {e}")
else:
    print("  [Eval] Using handcrafted evaluation. Pass --nnue weights.npy to enable NNUE.")


def main():
    host, port = "127.0.0.1", 8765
    print(f"\n  YourFish — open http://{host}:{port}\n  Ctrl+C to stop.\n")
    threading.Thread(target=lambda: (time.sleep(0.5), webbrowser.open(f"http://{host}:{port}")),
                     daemon=True).start()
    app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()