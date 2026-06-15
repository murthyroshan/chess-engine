"""
YourFish Web Server
Serves the browser-based chess GUI using only Python's standard library.
No Flask, no external packages.
"""

import sys
import os
import io
import json
import threading
import webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse
from typing import Optional

# Ensure YourFish engine is importable from the same directory
_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)

from yourfish import (
    Board, Move,
    make_move, unmake_move, legal_moves, is_in_check,
    search, parse_human_move, announce_result, evaluate,
    sq, rank_of, file_of, square_name, square_from_name,
    wP, wN, wB, wR, wQ, wK,
    bP, bN, bB, bR, bQ, bK,
    EMPTY, OFF_BOARD, PIECE_SYMBOLS,
)

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
ENGINE_DEPTH = 3
HOST = "127.0.0.1"
PORT = 8765

# ---------------------------------------------------------------
# Game State (one active game, mutex-protected)
# ---------------------------------------------------------------
_lock = threading.Lock()

def _fresh_game(human_side: int = 1) -> dict:
    """Create a fresh game state dict with the given human side (1=White, -1=Black)."""
    b = Board()
    b.parse_fen(START_FEN)
    # CHANGED: initialize eval_history with starting position evaluation
    initial_eval = evaluate(b) * b.side
    return {
        "board": b, 
        "history": [], 
        "last_move": None, 
        "human_side": human_side,
        "force_result": None,
        "eval_history": [{"move_number": 0, "side": "w", "cp": initial_eval, "move": None}]
    }

_game = _fresh_game()


# ---------------------------------------------------------------
# State serialisation helpers
# ---------------------------------------------------------------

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
        to  = square_name(m.to_sq)
        if m.promotion:
            to += PIECE_SYMBOLS.get(m.promotion, '').lower()
        result.setdefault(key, []).append(to)
    return result


def king_square(board: Board, color: int) -> Optional[str]:
    """Return algebraic name of the king square for `color`, or None."""
    king = wK if color == 1 else bK
    for s in range(20, 100):
        if board.mailbox[s] == king:
            return square_name(s)
    return None


def build_state(game: dict) -> dict:
    """Serialise the full game state for the frontend."""
    board   = game["board"]
    result  = game.get("force_result") or announce_result(board)
    in_chk  = is_in_check(board, board.side)
    k_sq    = king_square(board, board.side) if in_chk else None
    return {
        "board":         board_to_grid(board),
        "fen":           board.to_fen(),
        "side":          board.side,
        "human_side":    game["human_side"],
        "status":        "over" if result else "playing",
        "result":        result,
        "last_move":     game["last_move"],
        "in_check":      in_chk,
        "king_sq":       k_sq,
        "legal_moves":   all_legal_moves_map(board),
        "history":       game["history"],
        "move_number":   board.fullmove_number,
        "halfmove_clock":board.halfmove_clock,
        "eval_history":  game.get("eval_history", []),
        "current_eval":  game.get("eval_history", [{"cp": 0}])[-1]["cp"]
    }


# ---------------------------------------------------------------
# HTTP Request Handler
# ---------------------------------------------------------------

class ChessHandler(BaseHTTPRequestHandler):
    """Handles all HTTP traffic for the YourFish GUI."""

    # ---- Utility ----
    def log_message(self, fmt, *args):
        """Suppress noisy access log."""
        pass

    def _cors(self):
        """Emit CORS headers."""
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def send_json(self, data: dict, status: int = 200):
        """Send a JSON response body."""
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def send_html(self, path: str):
        """Send a static HTML file."""
        try:
            with open(path, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except FileNotFoundError:
            self.send_response(404)
            self.end_headers()

    def read_body(self) -> dict:
        """Read and JSON-decode the request body."""
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}

    # ---- OPTIONS (CORS preflight) ----
    def do_OPTIONS(self):
        """Handle CORS preflight requests."""
        self.send_response(200)
        self._cors()
        self.end_headers()

    # ---- GET ----
    def do_GET(self):
        """Serve the HTML page or the /api/state endpoint."""
        path = urlparse(self.path).path

        if path in ("/", "/index.html"):
            self.send_html(os.path.join(_DIR, "static", "index.html"))

        elif path == "/api/state":
            with _lock:
                self.send_json(build_state(_game))

        elif path == "/api/eval":
            with _lock:
                board = _game["board"]
                # calculate static evaluation relative to White
                score = evaluate(board) * board.side
                # Add sign to string for clarity
                sign = "+" if score > 0 else ""
                self.send_json({"eval": f"{sign}{score}"})

        # CHANGED: New endpoint for eval_history
        elif path == "/api/eval_history":
            with _lock:
                self.send_json(_game.get("eval_history", []))

        else:
            self.send_response(404)
            self.end_headers()

    # ---- POST ----
    def do_POST(self):
        """Handle /api/new and /api/move."""
        path = urlparse(self.path).path

        # ---- New game ----
        if path == "/api/new":
            import random as _rand
            data  = self.read_body()
            color = data.get("color", "white").lower()
            if color == "random":
                color = _rand.choice(["white", "black"])
            human_side = 1 if color == "white" else -1

            with _lock:
                global _game
                _game = _fresh_game(human_side)
                self.send_json({**build_state(_game), "chosen_color": color})
            return

        # ---- Human move ----
        if path == "/api/move":
            data     = self.read_body()
            from_sq  = data.get("from", "")
            to_sq    = data.get("to", "")
            promo    = data.get("promotion", "")
            move_str = from_sq + to_sq + promo

            with _lock:
                board = _game["board"]

                if board.side != _game["human_side"]:
                    self.send_json({"error": "Not your turn."}, 400)
                    return

                if announce_result(board):
                    self.send_json({"error": "Game is already over."}, 400)
                    return

                move = parse_human_move(move_str, board)
                if move is None:
                    self.send_json({"error": f"Illegal move: {move_str}"}, 400)
                    return

                # Apply human move
                make_move(board, move)
                _game["history"].append(str(move))
                _game["last_move"] = {"from": from_sq, "to": to_sq}
                
                # CHANGED: Evaluate and append to history
                eval_cp = evaluate(board) * board.side
                _game["eval_history"].append({
                    "move_number": len(_game["history"]),
                    "side": "w" if board.side == -1 else "b", # the side that just moved
                    "cp": eval_cp,
                    "move": str(move)
                })

                self.send_json(build_state(_game))
            return
            
        # ---- Engine move ----
        if path == "/api/engine_move":
            with _lock:
                board = _game["board"]
                
                if board.side == _game["human_side"]:
                    self.send_json({"error": "Not engine's turn."}, 400)
                    return
                    
                if announce_result(board):
                    self.send_json({"error": "Game is already over."}, 400)
                    return
                    
                # Engine move (blocks until done)
                eng_move = search(board, ENGINE_DEPTH)
                eng_move_str = None
                if eng_move:
                    make_move(board, eng_move)
                    eng_move_str = str(eng_move)
                    _game["history"].append(eng_move_str)
                    _game["last_move"] = {
                        "from": square_name(eng_move.from_sq),
                        "to":   square_name(eng_move.to_sq),
                    }
                    
                    # CHANGED: Evaluate and append to history
                    eval_cp = evaluate(board) * board.side
                    _game.setdefault("eval_history", []).append({
                        "move_number": len(_game["history"]),
                        "side": "w" if board.side == -1 else "b",
                        "cp": eval_cp,
                        "move": eng_move_str
                    })

                self.send_json({**build_state(_game), "engine_move": eng_move_str})
            return

        # ---- Resign ----
        if path == "/api/resign":
            with _lock:
                h_side = _game["human_side"]
                winner = "Black" if h_side == 1 else "White"
                _game["force_result"] = f"{winner} wins (Human resigned)"
                self.send_json(build_state(_game))
            return

        # ---- Draw ----
        if path == "/api/draw":
            with _lock:
                _game["force_result"] = "Draw by agreement"
                self.send_json(build_state(_game))
            return

        self.send_response(404)
        self.end_headers()


# ---------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------

def main():
    """Start the YourFish web server and open the browser."""
    url = f"http://{HOST}:{PORT}"
    server = ThreadingHTTPServer((HOST, PORT), ChessHandler)

    print()
    print("  ================================================")
    print("   YourFish — Browser Chess GUI")
    print(f"   Open: {url}")
    print("   Press Ctrl+C to stop.")
    print("  ================================================")
    print()

    # Open browser after a short delay
    def _open():
        import time; time.sleep(0.4)
        webbrowser.open(url)
    threading.Thread(target=_open, daemon=True).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Server stopped. Goodbye!")


if __name__ == "__main__":
    main()
