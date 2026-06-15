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
    search, parse_human_move, announce_result, evaluate,
    sq, rank_of, file_of, square_name, square_from_name,
    wP, wN, wB, wR, wQ, wK,
    bP, bN, bB, bR, bQ, bK,
    EMPTY, OFF_BOARD, PIECE_SYMBOLS,
    TimeManager, compute_zobrist,
    analyse_position  # // PHASE 7B
)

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
        "last_move_time": game_dict["last_move_time"],
        "game_over": game_dict["game_over"],
        "engine_thinking": game_dict.get("engine_thinking", False),
        # PHASE 6B: New state fields
        "draw_claimable": game_dict.get("draw_claimable", False),
        "draw_offer": game_dict.get("draw_offer", {"pending": False, "offered_by": None}),
        "ai_declined_draw": ai_declined_draw
    }


def run_engine_search():
    """Run the engine search asynchronously on a copy of the board."""
    global game

    with _lock:
        if not game.get("engine_thinking") or game["game_over"]:
            return
        
        # Copy the board to search on it without holding the lock
        board_copy = game["board"].copy()
        
        # Calculate time limit based on the engine's clock
        engine_clock = game["black_time_ms"] if game["human_side"] == 1 else game["white_time_ms"]
        allocated_time = (engine_clock / 30.0 + game["increment_ms"]) / 1000.0
        allocated_time = max(0.1, min(allocated_time, 1.5))
        
    # Perform search outside the lock so that the web server remains responsive to polls
    stop_event = threading.Event()
    tm = TimeManager(allocated_time, stop_event)
    
    # Run search up to depth 5 for much stronger play (rather than hard capping at depth 3)
    eng_move = search(board_copy, 5, tm)
    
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
            else:
                # // PHASE 7B: auto-trigger analysis on game over
                _trigger_analysis(list(game["position_history"]))


def init_game(color="white", time_limit_ms=300000, increment_ms=3000):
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

        # Check for game over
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
            _trigger_analysis(list(game["position_history"]))
            return jsonify(build_state(game))

        # Trigger engine response asynchronously
        game["engine_thinking"] = True
        threading.Thread(target=run_engine_search, daemon=True).start()

        return jsonify(build_state(game))


@app.route('/new_game', methods=['POST'])
@app.route('/api/new', methods=['POST'])
def new_game_route():
    """Initialize a new game state."""
    data = request.get_json() or {}
    color = data.get("color", "white")
    if color == "random":
        import random as r
        color = r.choice(["white", "black"])

    time_limit_ms = data.get("time_limit_ms", 300000)
    increment_ms = data.get("increment_ms", 3000)

    with _lock:
        init_game(color, time_limit_ms, increment_ms)
        return jsonify(build_state(game))


@app.route('/undo', methods=['POST'])
@app.route('/api/undo', methods=['POST'])
def undo_route():
    """Retract the last two half-moves (human + engine)."""
    global game
    with _lock:
        if game.get("engine_thinking"):
            return jsonify({"error": "Cannot undo while the engine is thinking."}), 400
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

            if game["game_over"]:
                game["game_over"] = False
                game["result"] = None
                game["reason"] = None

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


# ============================================================
# // PHASE 7B: Post-game analysis engine
# ============================================================

def _calc_accuracy(cp_losses: list) -> float:
    """// PHASE 7B: Accuracy formula matching lichess/chess.com."""
    if not cp_losses:
        return 100.0
    avg = sum(cp_losses) / len(cp_losses)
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


def _run_analysis_worker(positions: list) -> None:
    """// PHASE 7B: Background worker that analyses every position and emits SSE progress."""
    global _analysis
    total = len(positions)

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

    for idx, pos in enumerate(_analysis["moves"]):
        try:
            b = Board()
            b.parse_fen(pos["fen_before"])

            results = analyse_position(b, max_depth=12, time_limit=1.5)

            if not results:
                continue

            best = results[0]
            best_uci = str(best["move"])
            best_score = best["score"]   # always from White's perspective

            # Build SAN for best move
            b2 = Board()
            b2.parse_fen(pos["fen_before"])
            best_san = ""
            try:
                best_san = to_san(b2, best["move"])
            except Exception:
                best_san = best_uci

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

            # cp_loss: how much worse played move was vs best, always non-negative
            # best_score and eval_after_played are both White-perspective centipawns
            side = pos["side"]
            eval_after_played = pos["eval_after"]
            if side == "w":
                # White wants higher eval; loss = best - actual (floored at 0)
                cp_loss = max(0, best_score - eval_after_played)
            else:
                # Black wants lower White eval; best for Black = lowest best_score
                # loss = actual_white_eval - best_white_eval (floored at 0)
                cp_loss = max(0, eval_after_played - best_score)

            played_is_best = (best_uci == pos["move_uci"])

            # Detect sacrifice: played move captured nothing but improved position
            is_sacrifice = (pos["move_uci"] and
                            len(pos["move_uci"]) == 4 and
                            played_is_best and cp_loss == 0)

            classification = _classify_move(cp_loss, played_is_best, is_sacrifice)

            # Track cp swing for critical moment
            swing = abs(eval_after_played - pos["eval_before"])
            if swing > max_swing:
                max_swing = swing
                critical_idx = idx

            # Accuracy tracking
            if side == "w":
                white_losses.append(cp_loss)
            else:
                black_losses.append(cp_loss)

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

        except Exception as e:
            print(f"  [Analysis] Error at move {idx}: {e}")

        # Push SSE event
        try:
            _sse_queue.put_nowait(json.dumps({
                "progress": idx + 1,
                "total": total,
                "current_move": pos.get("move_san", "")
            }))
        except queue.Full:
            pass

    with _analysis_lock:
        _analysis["status"] = "complete"
        _analysis["critical_moment"] = critical_idx

    # Signal SSE stream to close
    try:
        _sse_queue.put_nowait("__done__")
    except queue.Full:
        pass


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
