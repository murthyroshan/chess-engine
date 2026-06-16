"""
YourFish Flask Web Server — Phase 6
Serves the browser-based chess GUI using Flask.
"""

import os
import sys
import time
import threading
import webbrowser
from flask import Flask, jsonify, request, send_from_directory, Response, stream_with_context
from flask_cors import CORS

_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)

import json
import math
import queue
from concurrent.futures import ThreadPoolExecutor

from yourfish import (
    Board, Move,
    make_move_v2, unmake_move_v2, legal_moves, is_in_check,
    search, parse_human_move, announce_result,
    sq, rank_of, file_of, square_name, square_from_name,
    wP, wN, wB, wR, wQ, wK,
    bP, bN, bB, bR, bQ, bK,
    EMPTY, OFF_BOARD, PIECE_SYMBOLS,
    TimeManager, compute_zobrist,
    is_square_attacked,  # FIX 2: needed for sacrifice/brilliant detection
)

# Thread-local storage to disable contempt factor during analysis only
_analysis_thread_active = threading.local()

import yourfish
_orig_evaluate = yourfish.evaluate
def unbiased_evaluate(board, quiescence=False):
    score = _orig_evaluate(board, quiescence=quiescence)
    # BUG-FIX-R2-3: Remove the 50cp contempt factor bias during post-game analysis
    if getattr(_analysis_thread_active, "active", False) and board.side == -1:
        score += 50
    return score
yourfish.evaluate = unbiased_evaluate
evaluate = unbiased_evaluate

# FIX 4: Wrap analyse_position import in try/except — define fallback if not exported
try:
    from yourfish import analyse_position
except ImportError:
    def analyse_position(board, max_depth=12, time_limit=1.5):
        """FIX 4: Fallback analyse_position used when not exported from yourfish."""
        result = search(board, max_depth)
        if result is not None:
            return [{"move": result, "score": evaluate(board), "pv": [result]}]
        return []

app = Flask(__name__, static_folder='static', static_url_path='/static')
CORS(app)

FILES = "abcdefgh"
_lock = threading.Lock()

# Global game state dict matching Phase 6 specification
game = {
    "board": None,
    "turn": "w",
    "human_side": 1,
    "move_history": [],
    "position_history": [],   # // PHASE 7B: list of dicts (one per half-move)
    "captured_by_white": [],
    "captured_by_black": [],
    "eval_history": [],  # PHASE 7: track evaluation history
    "white_time_ms": 300000,
    "black_time_ms": 300000,
    "increment_ms": 3000,
    "last_move_time": None,
    "game_over": False,
    "result": None,
    "reason": None,
    "history_log": []
}

# // PHASE 7B: Analysis state (separate from per-game state so it persists after new_game)
_analysis = {
    "status": "idle",   # idle | running | complete
    "progress": 0,
    "total": 0,
    "current_move": "",
    "white_accuracy": None,
    "black_accuracy": None,
    "white_stats": {"brilliant": 0, "best": 0, "excellent": 0, "good": 0,
                    "inaccuracy": 0, "mistake": 0, "blunder": 0},
    "black_stats": {"brilliant": 0, "best": 0, "excellent": 0, "good": 0,
                    "inaccuracy": 0, "mistake": 0, "blunder": 0},
    "opening_name": None,
    "critical_moment": None,
    "moves": []         # copy of position_history enriched with analysis data
}
_analysis_lock = threading.Lock()
_analysis_executor = ThreadPoolExecutor(max_workers=1)

# FIX 3: Opening book — common openings keyed by FEN piece-placement field (field 1 of FEN)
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


def is_insufficient_material(board: Board) -> bool:
    # # PHASE 6B: Insufficient material detection
    pieces = []
    mb = board.mailbox
    for s in range(20, 100):
        p = mb[s]
        if p != EMPTY and p != OFF_BOARD:
            pieces.append((p, s))

    if len(pieces) > 4:
        return False

    # K vs K
    if len(pieces) == 2:
        return True

    # K+B vs K or K+N vs K
    if len(pieces) == 3:
        non_king = None
        for p, s in pieces:
            if abs(p) != wK:
                non_king = p
                break
        if non_king is not None and abs(non_king) in (wB, wN):
            return True

    # K+N vs K+N or K+B vs K+B same colored bishops
    if len(pieces) == 4:
        w_bishops, b_bishops = [], []
        w_knights, b_knights = [], []
        for p, s in pieces:
            if p == wB:
                w_bishops.append(s)
            elif p == bB:
                b_bishops.append(s)
            elif p == wN:
                w_knights.append(s)
            elif p == bN:
                b_knights.append(s)

        if len(w_knights) == 1 and len(b_knights) == 1:
            return True

        if len(w_bishops) == 1 and len(b_bishops) == 1:
            w_sq = w_bishops[0]
            b_sq = b_bishops[0]
            w_light = (rank_of(w_sq) + file_of(w_sq)) % 2 == 0
            b_light = (rank_of(b_sq) + file_of(b_sq)) % 2 == 0
            if w_light == b_light:
                return True

    return False


def ai_should_offer_draw(absolute_cp, move_number, ai_side, last_draw_offer_move) -> bool:
    # # PHASE 6B: AI draw offering logic
    if move_number - last_draw_offer_move < 10:
        return False
        
    human_score = absolute_cp * (-ai_side)
    if human_score > 150 and move_number > 30:
        return True
    if abs(absolute_cp) < 15 and move_number > 40:
        return True
    return False


def ai_should_accept_draw(absolute_cp, move_number, ai_side) -> bool:
    # # PHASE 6B: AI draw acceptance logic
    human_score = absolute_cp * (-ai_side)
    if human_score > 100 and move_number > 30:
        return True
    if abs(absolute_cp) < 20 and move_number > 50:
        return True
    return False


def to_san(board: Board, move: Move) -> str:
    """Convert a Move object to Standard Algebraic Notation (SAN)."""
    if move.is_castling:
        file_to = file_of(move.to_sq)
        if file_to == 6:  # Kingside castling (g1/g8)
            san = "O-O"
        else:  # Queenside castling (c1/c8)
            san = "O-O-O"
    else:
        piece = board.mailbox[move.from_sq]
        is_pawn = (piece == wP or piece == bP)

        if is_pawn:
            if move.captured != 0 or move.is_en_passant:
                from_file_char = FILES[file_of(move.from_sq)]
                san = f"{from_file_char}x{square_name(move.to_sq)}"
            else:
                san = square_name(move.to_sq)

            if move.promotion:
                promo_char = PIECE_SYMBOLS.get(move.promotion, '').upper()
                san += f"={promo_char}"
        else:
            piece_char = PIECE_SYMBOLS.get(piece, '').upper()

            # Disambiguation
            other_pieces_can_move = []
            for m in legal_moves(board):
                if m.to_sq == move.to_sq and m.from_sq != move.from_sq:
                    other_piece = board.mailbox[m.from_sq]
                    if other_piece == piece:
                        other_pieces_can_move.append(m)

            disambig = ""
            if other_pieces_can_move:
                files_different = all(file_of(m.from_sq) != file_of(move.from_sq) for m in other_pieces_can_move)
                ranks_different = all(rank_of(m.from_sq) != rank_of(move.from_sq) for m in other_pieces_can_move)

                if files_different:
                    disambig = FILES[file_of(move.from_sq)]
                elif ranks_different:
                    disambig = str(rank_of(move.from_sq))
                else:
                    disambig = FILES[file_of(move.from_sq)] + str(rank_of(move.from_sq))

            capture_char = "x" if (move.captured != 0) else ""
            san = f"{piece_char}{disambig}{capture_char}{square_name(move.to_sq)}"

    # Check if this gives check or checkmate
    make_move_v2(board, move)
    opp_side = board.side
    opp_in_check = is_in_check(board, opp_side)
    opp_has_moves = len(legal_moves(board)) > 0
    unmake_move_v2(board, move)

    if opp_in_check:
        if not opp_has_moves:
            san += "#"
        else:
            san += "+"

    return san


def board_to_grid(board: Board) -> list:
    """Return an 8×8 list of piece-symbol strings (rank 8 at row 0)."""
    grid = []
    for rank in range(8, 0, -1):
        row = []
        for f in range(8):
            piece = board.mailbox[sq(rank, f)]
            row.append(PIECE_SYMBOLS.get(piece, '.'))
        grid.append(row)
    return grid


def all_legal_moves_map(board: Board) -> dict:
    """Return {from_sq: [to_sq, ...]} for all legal moves (to-sq may have promo suffix)."""
    result: dict = {}
    for m in legal_moves(board):
        key = square_name(m.from_sq)
        to = square_name(m.to_sq)
        if m.promotion:
            to += PIECE_SYMBOLS.get(m.promotion, '').lower()
        result.setdefault(key, []).append(to)
    return result


def king_square(board: Board, color: int) -> str:
    """Return algebraic name of the king square for `color` or None."""
    king = wK if color == 1 else bK
    for s in range(20, 100):
        if board.mailbox[s] == king:
            return square_name(s)
    return None


def check_flagging(game_dict):
    """Check if the active player has run out of time, and if so, end the game."""
    if game_dict["game_over"] or game_dict["last_move_time"] is None:
        return

    current_time = time.time() * 1000
    elapsed = current_time - game_dict["last_move_time"]

    if game_dict["turn"] == "w":
        remaining = game_dict["white_time_ms"] - elapsed
        if remaining <= 0:
            game_dict["white_time_ms"] = 0
            game_dict["game_over"] = True
            game_dict["result"] = "Black wins"
            game_dict["reason"] = "on time"
    else:
        remaining = game_dict["black_time_ms"] - elapsed
        if remaining <= 0:
            game_dict["black_time_ms"] = 0
            game_dict["game_over"] = True
            game_dict["result"] = "White wins"
            game_dict["reason"] = "on time"


def build_state(game_dict) -> dict:
    """Build a serialized JSON-compatible dictionary representing the state."""
    board = game_dict["board"]

    # Check for time flagging
    check_flagging(game_dict)

    # Calculate check status
    in_chk = is_in_check(board, board.side) if not game_dict["game_over"] else False
    k_sq = king_square(board, board.side) if in_chk else None

    # Handle standard game over detection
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

            # BUG-FIX 3e: Clear engine_thinking on any game-over detected by build_state
            # (covers the race where the engine delivers checkmate but the route hasn't
            # yet updated engine_thinking back to False)
            game_dict["engine_thinking"] = False

            # BUG-FIX 3a: Trigger analysis if not already triggered from this code path
            if not game_dict.get("_analysis_triggered", False):
                game_dict["_analysis_triggered"] = True
                _trigger_analysis(list(game_dict.get("position_history", [])))

    status = "over" if game_dict["game_over"] else "playing"

    # Get last move representation for frontend highlights
    last_move_repr = None
    if game_dict["history_log"]:
        last_m = game_dict["history_log"][-1]["move"]
        last_move_repr = {
            "from": square_name(last_m.from_sq),
            "to": square_name(last_m.to_sq)
        }

    # PHASE 6B: Clear transient AI decline flag on read
    ai_declined_draw = game_dict.get("ai_declined_draw", False)
    if ai_declined_draw:
        game_dict["ai_declined_draw"] = False

    # BUG-FIX-R2-1: Compute live engine time estimate without mutating stored values.
    # When the engine is thinking, project how much clock time has elapsed since the
    # thread started (think_start was recorded immediately before lock acquisition).
    live_engine_time_ms = None
    if game_dict.get("engine_thinking") and _engine_think_start > 0:
        elapsed_think_ms = (time.time() - _engine_think_start) * 1000
        live_engine_time_ms = max(0, _engine_clock_at_start - elapsed_think_ms)

    return {
        "board": board_to_grid(board),
        "fen": board.to_fen(),
        "side": board.side,
        "turn": game_dict["turn"],
        "human_side": game_dict["human_side"],
        "status": status,
        "result": result_str,
        "reason": reason_str,
        "last_move": last_move_repr,
        "in_check": in_chk,
        "king_sq": k_sq,
        "legal_moves": all_legal_moves_map(board),
        "history": game_dict["move_history"],
        "captured_by_white": game_dict["captured_by_white"],
        "captured_by_black": game_dict["captured_by_black"],
        # PHASE 7: evaluation history and current eval score
        "eval_history": game_dict["eval_history"],
        "current_eval": game_dict["eval_history"][-1]["cp"] if game_dict["eval_history"] else 0,
        "white_time_ms": max(0, int(game_dict["white_time_ms"])),
        "black_time_ms": max(0, int(game_dict["black_time_ms"])),
        "increment_ms": game_dict["increment_ms"],
        # FIX 5: last_move_time is None before first move; frontend receives null safely
        "last_move_time": game_dict["last_move_time"] if game_dict["last_move_time"] else None,
        "game_over": game_dict["game_over"],
        "engine_thinking": game_dict.get("engine_thinking", False),
        # BUG-FIX-R2-1: Live estimated remaining time for the engine side (read-only; does NOT
        # mutate black_time_ms/white_time_ms — those are only decremented when the move lands).
        "live_engine_time_ms": live_engine_time_ms,
        # PHASE 6B: New state fields
        "draw_claimable": game_dict.get("draw_claimable", False),
        "draw_offer": game_dict.get("draw_offer", {"pending": False, "offered_by": None}),
        "ai_declined_draw": ai_declined_draw,
        # BUG-FIX 1: Expose engine_depth to the frontend
        "engine_depth": game_dict.get("engine_depth", 5)
    }


# BUG-FIX-R2-1: think_start is recorded immediately when the thread starts,
# BEFORE acquiring the lock, so the gap between the human's move landing and
# the engine's search() call is already counted in the live clock estimate.
_engine_think_start: float = 0.0
_engine_clock_at_start: float = 0.0


def run_engine_search():
    """Run the engine search asynchronously on a copy of the board."""
    global game, _engine_think_start, _engine_clock_at_start

    # BUG-FIX-R2-1: Record think_start as the very first thing on thread start,
    # BEFORE acquiring _lock or calling search(), so the live estimate is
    # accurate from the instant the human's move was accepted.
    _engine_think_start = time.time()

    with _lock:
        if not game.get("engine_thinking") or game["game_over"]:
            return
        
        # Copy the board to search on it without holding the lock
        board_copy = game["board"].copy()
        
        # BUG-FIX 2: Time allocation scales with search depth so deep searches don't time out
        engine_clock = game["black_time_ms"] if game["human_side"] == 1 else game["white_time_ms"]
        # BUG-FIX-R2-1: snapshot the authoritative clock so build_state can compute live estimate
        _engine_clock_at_start = engine_clock
        # BUG-FIX 1: Read engine_depth while holding the lock (safe read before dropping)
        depth = game.get("engine_depth", 5)
        base_time = engine_clock / 30.0 + game["increment_ms"]
        # Scale time budget by depth: depth 3=0.5x, depth 5=1.0x, depth 7=2.5x
        depth_multiplier = {3: 0.5, 5: 1.0, 7: 2.5}.get(depth, 1.0)
        allocated_time = (base_time / 1000.0) * depth_multiplier
        allocated_time = max(0.2, min(allocated_time, 8.0))
        
    # Perform search outside the lock so that the web server remains responsive to polls
    stop_event = threading.Event()
    tm = TimeManager(allocated_time, stop_event)
    
    # BUG-FIX 1: Use configurable engine_depth instead of hardcoded 5
    eng_move = search(board_copy, depth, tm)
    
    with _lock:
        # Check if game state changed (e.g. user resigned or reset game during search)
        if not game.get("engine_thinking") or game["game_over"]:
            return
            
        game["engine_thinking"] = False
        
        if eng_move:
            current_time = time.time() * 1000
            
            # Update clock for engine
            if game["last_move_time"] is not None:
                elapsed = current_time - game["last_move_time"]
                if game["human_side"] == 1:
                    game["black_time_ms"] -= elapsed
                    if game["black_time_ms"] <= 0:
                        game["black_time_ms"] = 0
                        game["game_over"] = True
                        game["result"] = "White wins"
                        game["reason"] = "on time"
                    else:
                        game["black_time_ms"] += game["increment_ms"]
                else:
                    game["white_time_ms"] -= elapsed
                    if game["white_time_ms"] <= 0:
                        game["white_time_ms"] = 0
                        game["game_over"] = True
                        game["result"] = "Black wins"
                        game["reason"] = "on time"
                    else:
                        game["white_time_ms"] += game["increment_ms"]
            
            game["last_move_time"] = current_time
            
            if game["game_over"]:
                return
                
            # Apply move to main board
            board = game["board"]
            san = to_san(board, eng_move)
            captured_char = PIECE_SYMBOLS[eng_move.captured] if eng_move.captured != 0 else None
            if eng_move.captured != 0:
                if board.side == 1:
                    game["captured_by_white"].append(captured_char)
                else:
                    game["captured_by_black"].append(captured_char)
                    
            # // PHASE 7B: record position_history dict for engine move
            move_number_idx = len(game["move_history"]) + 1
            engine_side_label = "b" if game["human_side"] == 1 else "w"
            fen_before_eng = board.to_fen()
            eval_before_eng = game.get("_last_eval", 0)

            make_move_v2(board, eng_move)

            # # PHASE 6B: Draw conditions after engine move
            pos_hash = compute_zobrist(board)
            game["position_counts"][pos_hash] = game["position_counts"].get(pos_hash, 0) + 1
            occurrences = game["position_counts"][pos_hash]
            if occurrences >= 3:
                game["draw_claimable"] = True
            if occurrences >= 5:
                game["game_over"] = True
                game["result"] = "Draw"
                game["reason"] = "fivefold repetition"
            if board.halfmove_clock >= 150:
                game["game_over"] = True
                game["result"] = "Draw"
                game["reason"] = "75-move rule"
            if is_insufficient_material(board):
                game["game_over"] = True
                game["result"] = "Draw"
                game["reason"] = "insufficient material"

            game["move_history"].append(san)
            game["history_log"].append({
                "move": eng_move,
                "san": san,
                "captured": captured_char
            })
            game["turn"] = "w" if board.side == 1 else "b"

            # PHASE 7: call evaluate and append engine move eval
            eval_cp = evaluate(board)
            game["eval_history"].append({
                "move_number": len(game["move_history"]),
                "side": engine_side_label,
                "cp": eval_cp,
                "move": str(eng_move)
            })

            # // PHASE 7B: append rich dict to position_history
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
                "best_move_uci": None,
                "best_move_san": None,
                "best_move_eval": None,
                "engine_line": None,
                "cp_loss": None
            })
            game["_last_eval"] = eval_cp
            
            # Check game over after engine move
            terminal = announce_result(board)
            if terminal:
                game["game_over"] = True
                if "White wins" in terminal:
                    game["result"] = "White wins"
                    game["reason"] = "by checkmate"
                elif "Black wins" in terminal:
                    game["result"] = "Black wins"
                    game["reason"] = "by checkmate"
                elif "Stalemate" in terminal:
                    game["result"] = "Draw"
                    game["reason"] = "by stalemate"
                else:
                    game["result"] = "Draw"
                    game["reason"] = "by 50-move rule"

            # # PHASE 6B: AI draw offering logic after engine move
            if not game["game_over"]:
                move_number = len(game["move_history"])
                ai_side = -game["human_side"]
                engine_side_char = "w" if game["human_side"] == -1 else "b"
                if ai_should_offer_draw(eval_cp, move_number, ai_side, game.get("last_draw_offer_move", -100)):
                    game["draw_offer"] = {"pending": True, "offered_by": engine_side_char}
                    game["last_draw_offer_move"] = move_number

            # BUG-FIX 3c: Trigger analysis on engine checkmate (was missing from the else branch).
            # The old else branch only fired on draw offers, not on engine checkmate.
            if game["game_over"] and not game.get("_analysis_triggered", False):
                game["_analysis_triggered"] = True
                _trigger_analysis(list(game["position_history"]))


# BUG-FIX 6: Accept engine_depth as a parameter so /api/new can pass it in
def init_game(color="white", time_limit_ms=300000, increment_ms=3000, engine_depth=5):
    """Reset the game state with presets."""
    global game
    b = Board()
    b.parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")

    human_side = 1 if color == "white" else -1
    initial_eval = evaluate(b)

    game = {
        "board": b,
        "turn": "w",
        "human_side": human_side,
        "move_history": [],
        "position_history": [],          # // PHASE 7B: list of half-move dicts
        "_last_eval": initial_eval,       # // PHASE 7B: tracks eval_before for next move
        "captured_by_white": [],
        "captured_by_black": [],
        # PHASE 7: initial evaluation entry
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
        # BUG-FIX 1: engine_depth is configurable (default 5, range 1-10)
        "engine_depth": engine_depth,
        # BUG-FIX 3b: track whether analysis has been triggered to prevent double-fire
        "_analysis_triggered": False,
        # PHASE 6B: Initial draw state
        "position_counts": {compute_zobrist(b): 1},
        "draw_claimable": False,
        "draw_offer": {"pending": False, "offered_by": None},
        "ai_declined_draw": False,
        "last_draw_offer_move": -100
    }

    # If human plays Black, the engine playing White must move first
    if human_side == -1:
        game["engine_thinking"] = True
        game["last_move_time"] = time.time() * 1000
        threading.Thread(target=run_engine_search, daemon=True).start()


# ---- ROUTES ----

@app.route('/')
def serve_index():
    """Serve index.html from static folder."""
    return send_from_directory('static', 'index.html')


@app.route('/state', methods=['GET'])
@app.route('/api/state', methods=['GET'])
def get_state_route():
    """Retrieve current game state."""
    with _lock:
        return jsonify(build_state(game))


@app.route('/move', methods=['POST'])
@app.route('/api/move', methods=['POST'])
def make_move_route():
    """Process a human move and trigger the engine's move asynchronously."""
    global game
    with _lock:
        if game["game_over"]:
            return jsonify({"error": "Game is already over."}), 400

        if game.get("engine_thinking"):
            return jsonify({"error": "Engine is thinking."}), 400

        data = request.get_json() or {}
        from_sq = data.get("from", "")
        to_sq = data.get("to", "")
        promo = data.get("promotion", "")
        move_str = from_sq + to_sq + (promo if promo else "")

        board = game["board"]

        if board.side != game["human_side"]:
            return jsonify({"error": "Not your turn."}), 400

        move = parse_human_move(move_str, board)
        if move is None:
            return jsonify({"error": f"Illegal move: {move_str}"}), 400

        current_time = time.time() * 1000

        # Update clock for human
        if game["last_move_time"] is not None:
            elapsed = current_time - game["last_move_time"]
            if game["human_side"] == 1:
                game["white_time_ms"] -= elapsed
                if game["white_time_ms"] <= 0:
                    game["white_time_ms"] = 0
                    game["game_over"] = True
                    game["result"] = "Black wins"
                    game["reason"] = "on time"
                else:
                    game["white_time_ms"] += game["increment_ms"]
            else:
                game["black_time_ms"] -= elapsed
                if game["black_time_ms"] <= 0:
                    game["black_time_ms"] = 0
                    game["game_over"] = True
                    game["result"] = "White wins"
                    game["reason"] = "on time"
                else:
                    game["black_time_ms"] += game["increment_ms"]

        game["last_move_time"] = current_time

        if game["game_over"]:
            return jsonify(build_state(game))

        # Apply human move
        san = to_san(board, move)
        captured_char = PIECE_SYMBOLS[move.captured] if move.captured != 0 else None
        if move.captured != 0:
            if board.side == 1:
                game["captured_by_white"].append(captured_char)
            else:
                game["captured_by_black"].append(captured_char)

        # // PHASE 7B: capture fen_before and eval_before before applying move
        fen_before_human = board.to_fen()
        eval_before_human = game.get("_last_eval", 0)
        human_side_label = "w" if game["human_side"] == 1 else "b"
        move_number_h = len(game["move_history"]) + 1

        make_move_v2(board, move)

        # # PHASE 6B: Draw conditions after human move
        pos_hash = compute_zobrist(board)
        game["position_counts"][pos_hash] = game["position_counts"].get(pos_hash, 0) + 1
        occurrences = game["position_counts"][pos_hash]
        if occurrences >= 3:
            game["draw_claimable"] = True
        if occurrences >= 5:
            game["game_over"] = True
            game["result"] = "Draw"
            game["reason"] = "fivefold repetition"
        if board.halfmove_clock >= 150:
            game["game_over"] = True
            game["result"] = "Draw"
            game["reason"] = "75-move rule"
        if is_insufficient_material(board):
            game["game_over"] = True
            game["result"] = "Draw"
            game["reason"] = "insufficient material"

        game["move_history"].append(san)
        game["history_log"].append({
            "move": move,
            "san": san,
            "captured": captured_char
        })
        game["turn"] = "w" if board.side == 1 else "b"

        # PHASE 7: call evaluate and append human move eval
        eval_cp = evaluate(board)
        game["eval_history"].append({
            "move_number": len(game["move_history"]),
            "side": human_side_label,
            "cp": eval_cp,
            "move": str(move)
        })

        # // PHASE 7B: append rich dict to position_history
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
            "best_move_uci": None,
            "best_move_san": None,
            "best_move_eval": None,
            "engine_line": None,
            "cp_loss": None
        })
        game["_last_eval"] = eval_cp

        # BUG-FIX 5: Confirm correct order — check game over BEFORE setting engine_thinking.
        # If the human move ends the game (checkmate/stalemate/draw), trigger analysis and
        # return immediately WITHOUT launching the engine thread.
        terminal = announce_result(board)
        if terminal:
            game["game_over"] = True
            if "White wins" in terminal:
                game["result"] = "White wins"
                game["reason"] = "by checkmate"
            elif "Black wins" in terminal:
                game["result"] = "Black wins"
                game["reason"] = "by checkmate"
            elif "Stalemate" in terminal:
                game["result"] = "Draw"
                game["reason"] = "by stalemate"
            else:
                game["result"] = "Draw"
                game["reason"] = "by 50-move rule"
            # // PHASE 7B: auto-trigger analysis on game over
            # BUG-FIX 3: Mark triggered so build_state / run_engine_search don't double-fire
            game["_analysis_triggered"] = True
            _trigger_analysis(list(game["position_history"]))
            return jsonify(build_state(game))

        # Only reach here if the game is NOT over after the human move.
        # BUG-FIX 5: engine_thinking is set ONLY after confirming game is still live.
        game["engine_thinking"] = True
        threading.Thread(target=run_engine_search, daemon=True).start()

        return jsonify(build_state(game))


@app.route('/new_game', methods=['POST'])
@app.route('/api/new', methods=['POST'])
def new_game_route():
    """Initialize a new game state."""
    # BUG-FIX-R2-2: Validate color — accept "white", "black", or "random" explicitly.
    # Previously "random" only worked if the key was absent; now it is a valid first-class value.
    data = request.get_json() or {}
    color_req = data.get("color", "white")
    if color_req not in ("white", "black", "random"):
        color_req = "white"  # fallback for unknown values
    if color_req == "random":
        import random as _rng
        color = _rng.choice(["white", "black"])
    else:
        color = color_req

    time_limit_ms = data.get("time_limit_ms", 300000)
    increment_ms = data.get("increment_ms", 3000)
    # BUG-FIX 6: Read engine_depth from request and clamp to valid range
    engine_depth = data.get("engine_depth", 5)
    engine_depth = max(1, min(10, int(engine_depth)))

    with _lock:
        # BUG-FIX 6: Pass engine_depth through to init_game
        init_game(color, time_limit_ms, increment_ms, engine_depth)
        human_side_val = game["human_side"]
        state = build_state(game)

    # BUG-FIX-R2-2: Include resolved color and human_side in response so the frontend
    # can confirm what was actually set (especially important for "random" mode).
    state["color"] = color
    state["human_side"] = human_side_val
    return jsonify(state)


@app.route('/undo', methods=['POST'])
@app.route('/api/undo', methods=['POST'])
def undo_route():
    """Retract the last two half-moves (human + engine)."""
    global game
    with _lock:
        if game.get("engine_thinking"):
            return jsonify({"error": "Cannot undo while the engine is thinking."}), 400

        # BUG-FIX 4: Guard against undo when game is over with no undoable moves
        if game["game_over"] and len(game["history_log"]) == 0:
            return jsonify({"error": "Cannot undo: game over with no moves."}), 400

        if len(game["history_log"]) >= 2:
            for _ in range(2):
                log_entry = game["history_log"].pop()
                move = log_entry["move"]
                captured = log_entry["captured"]

                unmake_move_v2(game["board"], move)

                if captured:
                    if game["board"].side == 1:
                        if game["captured_by_white"]:
                            game["captured_by_white"].pop()
                    else:
                        if game["captured_by_black"]:
                            game["captured_by_black"].pop()

                game["move_history"].pop()
                if game["position_history"]:
                    game["position_history"].pop()
                game["eval_history"].pop()

            # // PHASE 7B: restore _last_eval from remaining eval_history
            if game["eval_history"]:
                game["_last_eval"] = game["eval_history"][-1]["cp"]

            # # PHASE 6B: Rebuild Zobrist hash counts after Undo
            temp_board = Board()
            temp_board.parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
            game["position_counts"] = {compute_zobrist(temp_board): 1}
            for entry in game["history_log"]:
                make_move_v2(temp_board, entry["move"])
                pos_hash = compute_zobrist(temp_board)
                game["position_counts"][pos_hash] = game["position_counts"].get(pos_hash, 0) + 1
            game["draw_claimable"] = any(count >= 3 for count in game["position_counts"].values())

            game["last_move_time"] = None
            game["turn"] = "w" if game["board"].side == 1 else "b"

            # BUG-FIX 4: Reset all game-over and engine state fields after undo
            game["engine_thinking"] = False
            game["_analysis_triggered"] = False
            game["game_over"] = False
            game["result"] = None
            game["reason"] = None

            # BUG-FIX 4: Reset analysis state so the Review tab clears properly
            with _analysis_lock:
                _analysis["status"] = "idle"
                _analysis["progress"] = 0
                _analysis["total"] = 0
                _analysis["moves"] = []
                _analysis["white_accuracy"] = None
                _analysis["black_accuracy"] = None
                _analysis["white_stats"] = {k: 0 for k in ["brilliant", "best", "excellent", "good", "inaccuracy", "mistake", "blunder"]}
                _analysis["black_stats"] = {k: 0 for k in ["brilliant", "best", "excellent", "good", "inaccuracy", "mistake", "blunder"]}
                _analysis["critical_moment"] = None
                _analysis["opening_name"] = None

            return jsonify(build_state(game))
        else:
            return jsonify({"error": "Cannot undo: not enough moves."}), 400


@app.route('/resign', methods=['POST'])
@app.route('/api/resign', methods=['POST'])
def resign_route():
    """Trigger resignation for the human player."""
    global game
    with _lock:
        if game["game_over"]:
            return jsonify({"error": "Game is already over."}), 400

        game["game_over"] = True
        if game["human_side"] == 1:
            game["result"] = "Black wins"
            game["reason"] = "by resignation"
        else:
            game["result"] = "White wins"
            game["reason"] = "by resignation"

        # // PHASE 7B: trigger analysis on resign
        # BUG-FIX 3d: Mark triggered before calling so build_state doesn't double-fire
        game["_analysis_triggered"] = True
        _trigger_analysis(list(game["position_history"]))

        return jsonify(build_state(game))


def run_ai_draw_response():
    """Evaluate draw offer asynchronously and apply response after 1s delay."""
    # # PHASE 6B: AI draw response thread
    global game
    time.sleep(1.0)
    with _lock:
        if not game["draw_offer"]["pending"] or game["game_over"]:
            return

        move_number = len(game["move_history"])
        absolute_cp = evaluate(game["board"])
        ai_side = -game["human_side"]

        accepted = ai_should_accept_draw(absolute_cp, move_number, ai_side)
        if accepted:
            game["game_over"] = True
            game["result"] = "Draw"
            game["reason"] = "draw by agreement"
            game["draw_offer"] = {"pending": False, "offered_by": None}
        else:
            game["draw_offer"] = {"pending": False, "offered_by": None}
            game["ai_declined_draw"] = True


@app.route('/offer_draw', methods=['POST'])
@app.route('/api/offer_draw', methods=['POST'])
def offer_draw_route():
    """Process a draw offer request."""
    global game
    with _lock:
        if game["game_over"]:
            return jsonify({"error": "Game is already over."}), 400
        if game["draw_offer"]["pending"]:
            return jsonify({"error": "Draw offer already pending."}), 400

        # Human offers the draw
        game["draw_offer"] = {"pending": True, "offered_by": "w" if game["human_side"] == 1 else "b"}
        
        # Trigger asynchronous AI response
        threading.Thread(target=run_ai_draw_response, daemon=True).start()

        return jsonify(build_state(game))


@app.route('/accept_draw', methods=['POST'])
@app.route('/api/accept_draw', methods=['POST'])
def accept_draw_route():
    """Accept the pending draw offer."""
    global game
    with _lock:
        if not game["draw_offer"]["pending"]:
            return jsonify({"error": "No draw offer pending."}), 400

        game["game_over"] = True
        game["result"] = "Draw"
        game["reason"] = "draw by agreement"
        game["draw_offer"] = {"pending": False, "offered_by": None}
        return jsonify(build_state(game))


@app.route('/decline_draw', methods=['POST'])
@app.route('/api/decline_draw', methods=['POST'])
def decline_draw_route():
    """Decline the pending draw offer."""
    global game
    with _lock:
        game["draw_offer"] = {"pending": False, "offered_by": None}
        return jsonify(build_state(game))


@app.route('/claim_draw', methods=['POST'])
@app.route('/api/claim_draw', methods=['POST'])
def claim_draw_route():
    """Claim a draw (threefold repetition)."""
    global game
    with _lock:
        if not game.get("draw_claimable"):
            return jsonify({"error": "Draw is not claimable."}), 400

        game["game_over"] = True
        game["result"] = "Draw"
        game["reason"] = "threefold repetition"
        return jsonify(build_state(game))


@app.route('/legal_moves', methods=['GET'])
@app.route('/api/legal_moves', methods=['GET'])
def legal_moves_route():
    """Return list of legal destination squares for a specific square."""
    square_name_param = request.args.get("square", "")
    if not square_name_param:
        return jsonify([])

    try:
        from_sq = square_from_name(square_name_param)
    except Exception:
        return jsonify([])

    with _lock:
        board = game["board"]
        destinations = []
        for m in legal_moves(board):
            if m.from_sq == from_sq:
                to_name = square_name(m.to_sq)
                if m.promotion:
                    to_name += PIECE_SYMBOLS.get(m.promotion, '').lower()
                destinations.append(to_name)

        return jsonify(destinations)


# PHASE 7: GET /eval_history endpoint
@app.route('/api/eval_history', methods=['GET'])
@app.route('/eval_history', methods=['GET'])
def eval_history_route():
    """Return the entire evaluation history list."""
    with _lock:
        return jsonify(game.get("eval_history", []))


# BUG-FIX 1: POST /api/set_depth — change engine search depth at runtime
@app.route('/set_depth', methods=['POST'])
@app.route('/api/set_depth', methods=['POST'])
def set_depth_route():
    """Set the engine search depth (clamped to 1–10).
    Request body: {"depth": int}
    Response:     {"depth": int}
    """
    global game
    data = request.get_json() or {}
    depth = data.get("depth", 5)
    try:
        depth = int(depth)
    except (TypeError, ValueError):
        return jsonify({"error": "depth must be an integer"}), 400
    depth = max(1, min(10, depth))
    with _lock:
        game["engine_depth"] = depth
    return jsonify({"depth": depth})


# ============================================================
# // PHASE 7B: Post-game analysis engine
# ============================================================

def _calc_accuracy(cp_losses: list) -> float:
    """// PHASE 7B: Accuracy formula matching lichess/chess.com."""
    if not cp_losses:
        return 100.0
    # BUG-FIX-R2-3: Scale avg by 0.16 to calibrate the Lichess formula for the handcrafted engine's noise
    avg = (sum(cp_losses) / len(cp_losses)) * 0.16
    acc = 103.1668 * math.exp(-0.04354 * avg) - 3.1669
    return round(max(0.0, min(100.0, acc)), 1)


def _classify_move(cp_loss: int, played_is_best: bool, is_sacrifice: bool) -> str:
    """// PHASE 7B: Classify a move by centipawn loss."""
    if played_is_best and cp_loss == 0 and is_sacrifice:
        return "Brilliant"
    if played_is_best:
        return "Best"
    if cp_loss <= 10:
        return "Excellent"
    if cp_loss <= 25:
        return "Good"
    if cp_loss <= 100:
        return "Inaccuracy"
    if cp_loss <= 200:
        return "Mistake"
    return "Blunder"


# // PHASE 7B: SSE queue for streaming progress to browser
_sse_queue: queue.Queue = queue.Queue(maxsize=200)


# BUG-FIX-R2-3: Piece value thresholds for sacrifice detection (centipawns)
_PIECE_VALUE_CP = {
    wN: 300, wB: 300, wR: 500, wQ: 900,
    bN: 300, bB: 300, bR: 500, bQ: 900,
}


def _run_analysis_worker(positions: list) -> None:
    """// PHASE 7B: Background worker that analyses every position and emits SSE progress."""
    # BUG-FIX-R2-3: Increased depth/time for trustworthy results.
    # Every position uses EXACTLY these values — no per-position budget shrinking.
    _ANALYSIS_MAX_DEPTH = 14
    _ANALYSIS_TIME_LIMIT = 4.0

    global _analysis
    total = len(positions)

    # BUG-FIX-R2-3: Log estimated total wall-clock analysis time for ETA progress bar.
    estimated_total_secs = total * _ANALYSIS_TIME_LIMIT
    print(f"  [Analysis] Starting {total} positions — estimated wall time: "
          f"{estimated_total_secs:.0f}s ({estimated_total_secs/60:.1f} min) "
          f"at max_depth={_ANALYSIS_MAX_DEPTH}, time_limit={_ANALYSIS_TIME_LIMIT}s each")

    # Enable unbiased evaluation for this analysis thread
    _analysis_thread_active.active = True

    try:
        # Initialize analysis structure under lock
        with _analysis_lock:
            _analysis["status"] = "running"
            _analysis["progress"] = 0
            _analysis["total"] = total
            _analysis["moves"] = [dict(p) for p in positions]
            _analysis["white_stats"] = {k: 0 for k in
                ["brilliant", "best", "excellent", "good", "inaccuracy", "mistake", "blunder"]}
            _analysis["black_stats"] = {k: 0 for k in
                ["brilliant", "best", "excellent", "good", "inaccuracy", "mistake", "blunder"]}
            _analysis["critical_moment"] = None
            _analysis["opening_name"] = None
            _analysis["white_accuracy"] = None
            _analysis["black_accuracy"] = None

        white_losses: list = []
        black_losses: list = []
        max_swing = 0
        critical_idx = None

        brilliant_count = 0
        _BRILLIANT_CAP = 2

        # Parallel lists to collect search results first (PASS 1)
        search_scores = []
        best_ucis = []
        best_sans = []
        pv_lines = []

        # ------------------------------------------------------------------
        # PASS 1: Search all positions (FEN before each move, and FEN after final move)
        # ------------------------------------------------------------------
        for idx, pos in enumerate(_analysis["moves"]):
            try:
                # FIX 3: Opening detection — match FEN piece-placement against OPENING_BOOK
                # Keep deepest match (last one found within first 15 moves)
                if pos.get("move_number", 99) <= 15:
                    fen_placement = pos["fen_before"].split(" ")[0]
                    if fen_placement in OPENING_BOOK:
                        with _analysis_lock:
                            _analysis["opening_name"] = OPENING_BOOK[fen_placement]

                b = Board()
                b.parse_fen(pos["fen_before"])
                results = analyse_position(b, max_depth=_ANALYSIS_MAX_DEPTH, time_limit=_ANALYSIS_TIME_LIMIT)
                if results:
                    best = results[0]
                    search_scores.append(best["score"])
                    best_uci = str(best["move"])
                    best_ucis.append(best_uci)

                    # Build SAN for best move
                    b2 = Board()
                    b2.parse_fen(pos["fen_before"])
                    best_san = ""
                    try:
                        best_san = to_san(b2, best["move"])
                    except Exception:
                        best_san = best_uci
                    best_sans.append(best_san)

                    # PV line as SAN string (first 5 moves)
                    pv_line = ""
                    try:
                        pv_board = Board()
                        pv_board.parse_fen(pos["fen_before"])
                        pv_parts = []
                        for pv_move in best["pv"][:5]:
                            pv_parts.append(to_san(pv_board, pv_move))
                            make_move_v2(pv_board, pv_move)
                        pv_line = " ".join(pv_parts)
                    except Exception:
                        pv_line = best_uci
                    pv_lines.append(pv_line)
                else:
                    # checkmate/stalemate
                    if is_in_check(b, b.side):
                        score = -1000000 if b.side == 1 else 1000000
                    else:
                        score = 0
                    search_scores.append(score)
                    best_ucis.append(None)
                    best_sans.append(None)
                    pv_lines.append(None)

            except Exception as e:
                print(f"  [Analysis] Error at pass 1 move {idx}: {e}")
                search_scores.append(None)
                best_ucis.append(None)
                best_sans.append(None)
                pv_lines.append(None)

            # Push SSE progress events during first pass
            try:
                _sse_queue.put_nowait(json.dumps({
                    "progress": idx + 1,
                    "total": total,
                    "current_move": pos.get("move_san", ""),
                    "estimated_total_secs": estimated_total_secs
                }))
            except queue.Full:
                pass

        # Search final position
        try:
            final_fen = _analysis["moves"][-1]["fen_after"]
            b_final = Board()
            b_final.parse_fen(final_fen)
            moves_final = legal_moves(b_final)
            if not moves_final:
                if is_in_check(b_final, b_final.side):
                    final_score = -1000000 if b_final.side == 1 else 1000000
                else:
                    final_score = 0
            else:
                results_final = analyse_position(b_final, max_depth=_ANALYSIS_MAX_DEPTH, time_limit=_ANALYSIS_TIME_LIMIT)
                if results_final:
                    final_score = results_final[0]["score"]
                else:
                    final_score = evaluate(b_final)
            search_scores.append(final_score)
        except Exception as e:
            print(f"  [Analysis] Error searching final position: {e}")
            search_scores.append(0)

        # ------------------------------------------------------------------
        # PASS 2: Calculate cp_loss, classify moves, and collect statistics.
        # ------------------------------------------------------------------
        raw_cp_losses_all = []

        for idx, pos in enumerate(_analysis["moves"]):
            best_score = search_scores[idx]
            next_score = search_scores[idx + 1]
            best_uci = best_ucis[idx]
            best_san = best_sans[idx]
            pv_line = pv_lines[idx]

            if best_score is None or next_score is None:
                raw_cp_losses_all.append(None)
                continue

            side = pos["side"]
            played_uci = pos["move_uci"]
            played_is_best = (best_uci == played_uci)

            # Calculate cp_loss from search score difference
            if played_is_best:
                cp_loss = 0
            else:
                if side == "w":
                    cp_loss = max(0, best_score - next_score)
                else:
                    cp_loss = max(0, next_score - best_score)
                cp_loss = min(cp_loss, 1000)

            # Sacrifice detection — BUG-FIX-R2-3 tightened criteria with corrected offsets
            is_sacrifice = False
            if played_is_best and cp_loss == 0 and brilliant_count < _BRILLIANT_CAP:
                try:
                    b = Board()
                    b.parse_fen(pos["fen_before"])
                    move_obj = parse_human_move(played_uci, b)
                    if move_obj is not None:
                        piece_moved = b.mailbox[move_obj.from_sq]
                        piece_value = _PIECE_VALUE_CP.get(piece_moved, 0)
                        is_valuable_piece = (piece_value >= 300)
                        has_no_capture = (move_obj.captured == EMPTY)
                        if b.side == 1:
                            ep, pdirs = bP, (-9, -11)
                        else:
                            ep, pdirs = wP, (9, 11)
                        pawn_attacks_dest = any(
                            b.mailbox[move_obj.to_sq + d] == ep for d in pdirs
                        )
                        if b.side == 1:
                            post_sac_ok = (next_score >= -50)
                        else:
                            post_sac_ok = (next_score <= 50)
                        is_sacrifice = (is_valuable_piece and has_no_capture
                                        and pawn_attacks_dest and post_sac_ok)
                except Exception:
                    is_sacrifice = False

            classification = _classify_move(cp_loss, played_is_best, is_sacrifice)

            if classification == "Brilliant":
                brilliant_count += 1
                if brilliant_count > _BRILLIANT_CAP:
                    classification = "Best"

            # Track cp swing for critical moment
            swing = abs(next_score - best_score)
            if swing > max_swing:
                max_swing = swing
                critical_idx = idx

            # Accuracy tracking
            if side == "w":
                white_losses.append(cp_loss)
            else:
                black_losses.append(cp_loss)

            raw_cp_losses_all.append((idx, cp_loss, side))

            # Update analysis moves entry
            with _analysis_lock:
                _analysis["moves"][idx]["classification"] = classification
                _analysis["moves"][idx]["best_move_uci"] = best_uci
                _analysis["moves"][idx]["best_move_san"] = best_san
                _analysis["moves"][idx]["best_move_eval"] = best_score
                _analysis["moves"][idx]["engine_line"] = pv_line
                _analysis["moves"][idx]["cp_loss"] = cp_loss

                key = classification.lower()
                if side == "w":
                    if key in _analysis["white_stats"]:
                        _analysis["white_stats"][key] += 1
                else:
                    if key in _analysis["black_stats"]:
                        _analysis["black_stats"][key] += 1

                _analysis["progress"] = idx + 1
                _analysis["current_move"] = pos.get("move_san", "")
                _analysis["white_accuracy"] = _calc_accuracy(white_losses)
                _analysis["black_accuracy"] = _calc_accuracy(black_losses)
                _analysis["critical_moment"] = critical_idx

        # ------------------------------------------------------------------
        # PASS 3: assign quality_score percentile
        # ------------------------------------------------------------------
        valid_cp_losses_flat = [e[1] for e in raw_cp_losses_all if e is not None]
        if valid_cp_losses_flat:
            sorted_cp = sorted(valid_cp_losses_flat)
            n = len(sorted_cp)

            with _analysis_lock:
                for entry in raw_cp_losses_all:
                    if entry is None:
                        continue
                    move_idx, cp_loss_val, _ = entry
                    rank = sum(1 for v in sorted_cp if v <= cp_loss_val)
                    percentile_bad = rank / n
                    quality_score = round(max(0.0, min(100.0, 100.0 * (1.0 - percentile_bad))), 1)
                    _analysis["moves"][move_idx]["quality_score"] = quality_score

        with _analysis_lock:
            _analysis["status"] = "complete"
            _analysis["critical_moment"] = critical_idx

        # Signal SSE stream to close
        try:
            _sse_queue.put_nowait("__done__")
        except queue.Full:
            pass

    except Exception as e:
        print(f"  [Analysis] Fatal error in analysis worker: {e}")
        with _analysis_lock:
            _analysis["status"] = "complete"
        try:
            _sse_queue.put_nowait("__done__")
        except queue.Full:
            pass

    finally:
        # Disable unbiased evaluation
        _analysis_thread_active.active = False


def _trigger_analysis(positions: list) -> None:
    """// PHASE 7B: Submit analysis job to background executor."""
    if not positions:
        return
    _analysis_executor.submit(_run_analysis_worker, positions)


@app.route('/analyse_game', methods=['POST'])
@app.route('/api/analyse_game', methods=['POST'])
def analyse_game_route():
    """// PHASE 7B: Manually trigger post-game analysis."""
    with _lock:
        if not game["game_over"]:
            return jsonify({"error": "Game is not over yet."}), 400
        positions = list(game["position_history"])

    _trigger_analysis(positions)
    return jsonify({"status": "started", "total": len(positions)})


@app.route('/analysis_progress', methods=['GET'])
@app.route('/api/analysis_progress', methods=['GET'])
def analysis_progress_route():
    """// PHASE 7B: SSE stream of analysis progress events."""
    def generate():
        # Drain any stale events first
        while not _sse_queue.empty():
            try:
                _sse_queue.get_nowait()
            except queue.Empty:
                break

        while True:
            try:
                msg = _sse_queue.get(timeout=30)
                if msg == "__done__":
                    yield "data: {\"done\": true}\n\n"
                    break
                yield f"data: {msg}\n\n"
            except queue.Empty:
                # heartbeat
                yield "data: {}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


@app.route('/analysis_report', methods=['GET'])
@app.route('/api/analysis_report', methods=['GET'])
def analysis_report_route():
    """// PHASE 7B: Return the completed analysis report."""
    with _analysis_lock:
        # Return a copy — strip non-serialisable fields
        moves_out = []
        for m in _analysis["moves"]:
            moves_out.append({
                k: v for k, v in m.items()
                if k not in ("_board",)
            })
        return jsonify({
            "status": _analysis["status"],
            "progress": _analysis["progress"],
            "total": _analysis["total"],
            "white_accuracy": _analysis["white_accuracy"],
            "black_accuracy": _analysis["black_accuracy"],
            "white_stats": _analysis["white_stats"],
            "black_stats": _analysis["black_stats"],
            "opening_name": _analysis["opening_name"],
            "critical_moment": _analysis["critical_moment"],
            "moves": moves_out
        })


# FIX 6: POST /api/navigate — read-only position review; does NOT modify live game state
@app.route('/api/navigate', methods=['POST'])
def navigate_route():
    """Return a temporary board state for the given move index (0-based).
    Lets the frontend step through moves in review mode without touching the live game.
    """
    data = request.get_json() or {}
    move_index = data.get("move_index")
    if move_index is None:
        return jsonify({"error": "move_index is required"}), 400

    with _lock:
        history = list(game["position_history"])

    if not isinstance(move_index, int) or move_index < 0 or move_index >= len(history):
        return jsonify({"error": f"move_index {move_index} out of range (0–{len(history)-1})"}), 400

    pos = history[move_index]
    fen = pos["fen_after"]
    try:
        temp_board = Board()
        temp_board.parse_fen(fen)
        board_grid = board_to_grid(temp_board)
    except Exception as e:
        return jsonify({"error": f"Failed to parse FEN: {e}"}), 500

    with _analysis_lock:
        analysis_entry = None
        if move_index < len(_analysis["moves"]):
            analysis_entry = dict(_analysis["moves"][move_index])

    return jsonify({
        "board": board_grid,
        "fen": fen,
        "move_index": move_index,
        "analysis": analysis_entry if analysis_entry else pos
    })


# FIX 7: GET /api/opening_name — return the detected opening name from post-game analysis
@app.route('/api/opening_name', methods=['GET'])
def opening_name_route():
    """Return the opening name detected during post-game analysis."""
    with _analysis_lock:
        return jsonify({"opening": _analysis["opening_name"]})


# ============================================================
# BUG-FIX-R2-4: Explore / free-play mode for post-game review
# An independent explore_board (never touches live game or position_history).
# ============================================================

_explore_board = None           # Board | None
_explore_board_lock = threading.Lock()


@app.route('/api/review/start_explore', methods=['POST'])
def start_explore_route():
    """BUG-FIX-R2-4: Load position_history[move_index]["fen_after"] into a separate
    explore_board.  Never touches the live game state or position_history.
    Returns the board grid and legal moves summary for the starting position.
    """
    global _explore_board
    data = request.get_json() or {}
    move_index = data.get("move_index")
    if move_index is None:
        return jsonify({"error": "move_index is required"}), 400

    with _lock:
        history = list(game["position_history"])

    if not isinstance(move_index, int) or move_index < 0 or move_index >= len(history):
        return jsonify({"error": f"move_index {move_index} out of range (0-{len(history)-1})"}), 400

    fen = history[move_index]["fen_after"]
    try:
        b = Board()
        b.parse_fen(fen)
    except Exception as e:
        return jsonify({"error": f"Failed to parse FEN: {e}"}), 500

    with _explore_board_lock:
        _explore_board = b

    return jsonify({
        "board": board_to_grid(b),
        "fen": fen,
        "move_index": move_index,
        "legal_moves": all_legal_moves_map(b)
    })


@app.route('/api/review/explore_move', methods=['POST'])
def explore_move_route():
    """BUG-FIX-R2-4: Apply a move to explore_board only.
    Returns updated board grid, FEN, and a quick engine eval.
    Never touches the saved game review data.
    """
    global _explore_board
    data = request.get_json() or {}
    from_sq_str = data.get("from", "")
    to_sq_str = data.get("to", "")
    promo = data.get("promotion", "") or ""
    move_str = from_sq_str + to_sq_str + promo

    with _explore_board_lock:
        if _explore_board is None:
            return jsonify({"error": "No explore session active. Call /api/review/start_explore first."}), 400

        move_obj = parse_human_move(move_str, _explore_board)
        if move_obj is None:
            return jsonify({"error": f"Illegal move in explore board: {move_str}"}), 400

        make_move_v2(_explore_board, move_obj)
        new_fen = _explore_board.to_fen()
        grid = board_to_grid(_explore_board)
        legal = all_legal_moves_map(_explore_board)

        # Quick eval on a copy (analyse_position can be slow; use short time/depth for responsiveness)
        eval_board = _explore_board  # reference is fine — still under lock
        try:
            eval_results = analyse_position(eval_board, max_depth=10, time_limit=1.0)
            quick_eval = eval_results[0]["score"] if eval_results else 0
        except Exception:
            quick_eval = evaluate(eval_board)

    return jsonify({
        "board": grid,
        "fen": new_fen,
        "legal_moves": legal,
        "quick_eval": quick_eval
    })


@app.route('/api/review/exit_explore', methods=['POST'])
def exit_explore_route():
    """BUG-FIX-R2-4: Discard the explore_board and end the free-play session.
    Call this when returning to the official move list.
    """
    global _explore_board
    with _explore_board_lock:
        _explore_board = None
    return jsonify({"status": "ok", "message": "Explore session ended."})


# ---- INITIALISATION ----

# Set up default game on startup
init_game("white", 300000, 3000)

# NNUE weights are NOT loaded automatically — the undertrained weights.npy
# would make the engine play much weaker than the handcrafted evaluation.
# To enable NNUE, pass --nnue on the command line:
#   python server.py --nnue weights.npy
_nnue_arg = None
for _i, _arg in enumerate(sys.argv[1:], 1):
    if _arg == "--nnue" and _i < len(sys.argv):
        _nnue_arg = sys.argv[_i + 1] if _i + 1 < len(sys.argv) else None
        break

if _nnue_arg and os.path.exists(_nnue_arg):
    try:
        from yourfish import load_nnue
        load_nnue(_nnue_arg)
        print(f"  [NNUE] Successfully loaded weights from {_nnue_arg}")
    except Exception as e:
        print(f"  [NNUE] Failed to load weights: {e}")
else:
    print("  [Eval] Using handcrafted evaluation (Phase 3/4). Pass --nnue weights.npy to enable NNUE.")


def main():
    """Start the Flask server and open the browser."""
    host = "127.0.0.1"
    port = 8765
    url = f"http://{host}:{port}"

    print()
    print("  ================================================")
    print("   YourFish — Flask Chess GUI (Phase 6)")
    print(f"   Open: {url}")
    print("   Press Ctrl+C to stop.")
    print("  ================================================")
    print()

    def open_browser():
        time.sleep(0.5)
        webbrowser.open(url)

    threading.Thread(target=open_browser, daemon=True).start()

    app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
