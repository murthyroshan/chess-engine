"""
YourFish — A chess engine written from scratch in pure Python.
No external chess libraries. Only the Python standard library.
"""

import sys
import io
import time
import threading
import random
from typing import List, Optional, Tuple, Dict
from collections import namedtuple
try:
    import numpy as np
    _NUMPY_AVAILABLE = True
except ImportError:
    _NUMPY_AVAILABLE = False

# Force UTF-8 output on Windows (cmd/PowerShell default to cp1252)
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8',
                                      errors='replace', line_buffering=True)
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8',
                                      errors='replace', line_buffering=True)
    except AttributeError:
        pass  # Already wrapped or not a real stream

# ============================================================
# === BOARD ===
# ============================================================

# Piece constants: positive = White, negative = Black, 0 = empty
EMPTY = 0
wP, wN, wB, wR, wQ, wK = 1, 2, 3, 4, 5, 6
bP, bN, bB, bR, bQ, bK = -1, -2, -3, -4, -5, -6

# Sentinel for off-board squares in the 10x12 mailbox
OFF_BOARD = 99

# 10x12 mailbox layout:
#   Rows 0-1    : padding (off-board)
#   Rows 2-9    : ranks 8..1  (rank 8 = row index 2, rank 1 = row index 9)
#   Rows 10-11  : padding (off-board)
#   Cols 0      : padding (off-board)
#   Cols 1-8    : files a..h
#   Col 9       : padding (off-board)
#
#  Square index = row * 10 + col

def sq(rank: int, file: int) -> int:
    """Convert 1-based rank and 0-based file to mailbox square index."""
    return (10 - rank) * 10 + file + 1   # rank 8 -> row 2, rank 1 -> row 9

def rank_of(square: int) -> int:
    """Return the 1-based rank of a mailbox square."""
    return 10 - (square // 10)

def file_of(square: int) -> int:
    """Return the 0-based file (0=a … 7=h) of a mailbox square."""
    return (square % 10) - 1

def square_name(square: int) -> str:
    """Return algebraic name of a square, e.g. 'e4'."""
    return "abcdefgh"[file_of(square)] + str(rank_of(square))

def square_from_name(name: str) -> int:
    """Parse algebraic square name like 'e4' to mailbox index."""
    file_idx = ord(name[0]) - ord('a')
    rank_num  = int(name[1])
    return sq(rank_num, file_idx)

# Build the initial mailbox board (120 cells).
# Cells outside the 8x8 grid are OFF_BOARD.
def _build_initial_board() -> List[int]:
    """Build the 10x12 mailbox with standard starting position."""
    board = [OFF_BOARD] * 120

    # Mark the 8x8 playable region as empty first
    for r in range(1, 9):
        for f in range(0, 8):
            board[sq(r, f)] = EMPTY

    # White pieces (rank 1)
    back_rank = [wR, wN, wB, wQ, wK, wB, wN, wR]
    for f in range(8):
        board[sq(1, f)] = back_rank[f]
        board[sq(2, f)] = wP

    # Black pieces (rank 8)
    back_rank_b = [bR, bN, bB, bQ, bK, bB, bN, bR]
    for f in range(8):
        board[sq(8, f)] = back_rank_b[f]
        board[sq(7, f)] = bP

    return board

PIECE_SYMBOLS = {
    wP: 'P', wN: 'N', wB: 'B', wR: 'R', wQ: 'Q', wK: 'K',
    bP: 'p', bN: 'n', bB: 'b', bR: 'r', bQ: 'q', bK: 'k',
    EMPTY: '.',
}

FEN_PIECE_MAP = {
    'P': wP, 'N': wN, 'B': wB, 'R': wR, 'Q': wQ, 'K': wK,
    'p': bP, 'n': bN, 'b': bB, 'r': bR, 'q': bQ, 'k': bK,
}


class Board:
    """10x12 mailbox board with full chess state."""

    def __init__(self):
        """Initialize an empty board with default starting position."""
        self.mailbox: List[int] = _build_initial_board()
        self.side: int = 1          # 1 = White, -1 = Black
        # Castling rights: [wK_side, wQ_side, bK_side, bQ_side]
        self.castling: List[bool] = [True, True, True, True]
        self.ep_square: Optional[int] = None   # en passant target square
        self.halfmove_clock: int = 0
        self.fullmove_number: int = 1

    # ------------------------------------------------------------------
    def parse_fen(self, fen: str) -> None:
        """Parse a FEN string and load it into this board."""
        parts = fen.strip().split()
        if len(parts) < 4:
            raise ValueError(f"Invalid FEN (too few fields): {fen}")

        piece_part, side_part, castle_part, ep_part = parts[0], parts[1], parts[2], parts[3]
        halfmove = int(parts[4]) if len(parts) > 4 else 0
        fullmove = int(parts[5]) if len(parts) > 5 else 1

        # Reset mailbox to empty/off-board
        self.mailbox = [OFF_BOARD] * 120
        for r in range(1, 9):
            for f in range(0, 8):
                self.mailbox[sq(r, f)] = EMPTY

        # Parse piece placement (FEN ranks run 8..1 top-to-bottom)
        rank = 8
        file_idx = 0
        for ch in piece_part:
            if ch == '/':
                rank -= 1
                file_idx = 0
            elif ch.isdigit():
                file_idx += int(ch)
            else:
                self.mailbox[sq(rank, file_idx)] = FEN_PIECE_MAP[ch]
                file_idx += 1

        self.side = 1 if side_part == 'w' else -1

        self.castling = [
            'K' in castle_part,
            'Q' in castle_part,
            'k' in castle_part,
            'q' in castle_part,
        ]

        self.ep_square = None if ep_part == '-' else square_from_name(ep_part)
        self.halfmove_clock = halfmove
        self.fullmove_number = fullmove

    # ------------------------------------------------------------------
    def to_fen(self) -> str:
        """Serialize the current board state to a FEN string."""
        rows = []
        for rank in range(8, 0, -1):
            row_str = ""
            empty_count = 0
            for file_idx in range(8):
                piece = self.mailbox[sq(rank, file_idx)]
                if piece == EMPTY:
                    empty_count += 1
                else:
                    if empty_count:
                        row_str += str(empty_count)
                        empty_count = 0
                    row_str += PIECE_SYMBOLS[piece]
            if empty_count:
                row_str += str(empty_count)
            rows.append(row_str)

        piece_part = "/".join(rows)
        side_part  = 'w' if self.side == 1 else 'b'

        castle_str = ""
        flags = ['K', 'Q', 'k', 'q']
        for i, flag in enumerate(flags):
            if self.castling[i]:
                castle_str += flag
        castle_part = castle_str if castle_str else '-'

        ep_part = square_name(self.ep_square) if self.ep_square is not None else '-'

        return (f"{piece_part} {side_part} {castle_part} {ep_part} "
                f"{self.halfmove_clock} {self.fullmove_number}")

    # ------------------------------------------------------------------
    def display(self) -> None:
        """Print the board to terminal with rank/file labels and Unicode pieces."""
        UNICODE = {
            wP: '\u2659', wN: '\u2658', wB: '\u2657', wR: '\u2656',
            wQ: '\u2655', wK: '\u2654',
            bP: '\u265f', bN: '\u265e', bB: '\u265d', bR: '\u265c',
            bQ: '\u265b', bK: '\u265a',
            EMPTY: '\u00b7',
        }
        ASCII_ALT = {
            wP: 'P', wN: 'N', wB: 'B', wR: 'R', wQ: 'Q', wK: 'K',
            bP: 'p', bN: 'n', bB: 'b', bR: 'r', bQ: 'q', bK: 'k',
            EMPTY: '.',
        }
        use_ascii = False
        try:
            '\u2659'.encode(sys.stdout.encoding or 'utf-8')
        except (UnicodeEncodeError, LookupError):
            use_ascii = True

        sym = ASCII_ALT if use_ascii else UNICODE
        top    = '+------------------+' if use_ascii else '  \u250c\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2510'
        bottom = '+------------------+' if use_ascii else '  \u2514\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2518'
        sep    = '|' if use_ascii else '\u2502'
        print()
        print(top)
        for rank in range(8, 0, -1):
            row_chars = []
            for file_idx in range(8):
                piece = self.mailbox[sq(rank, file_idx)]
                row_chars.append(sym.get(piece, '?'))
            print(f"{rank} {sep} {' '.join(row_chars)} {sep}")
        print(bottom)
        print("    a b c d e f g h")
        print()

    # ------------------------------------------------------------------
    def copy(self) -> 'Board':
        """Return a deep copy of this board."""
        b = Board.__new__(Board)
        b.mailbox          = self.mailbox[:]
        b.side             = self.side
        b.castling         = self.castling[:]
        b.ep_square        = self.ep_square
        b.halfmove_clock   = self.halfmove_clock
        b.fullmove_number  = self.fullmove_number
        return b


# ============================================================
# === MOVES ===
# ============================================================

class Move:
    """Represents a single chess move with all state needed for unmake."""

    __slots__ = (
        'from_sq', 'to_sq', 'piece', 'captured',
        'promotion', 'is_castling', 'is_en_passant',
        # Saved state for unmake
        '_prev_castling', '_prev_ep', '_prev_halfmove',
        # NNUE accumulator snapshot (set by make_move_v2)
        '_accum_mailbox_snap',
    )

    def __init__(self, from_sq: int, to_sq: int, piece: int,
                 captured: int = EMPTY, promotion: int = EMPTY,
                 is_castling: bool = False, is_en_passant: bool = False):
        """Create a move object."""
        self.from_sq       = from_sq
        self.to_sq         = to_sq
        self.piece         = piece
        self.captured      = captured
        self.promotion     = promotion
        self.is_castling   = is_castling
        self.is_en_passant = is_en_passant
        # These are filled in by make_move
        self._prev_castling: Optional[List[bool]] = None
        self._prev_ep: Optional[int] = None
        self._prev_halfmove: int = 0
        # Filled in by make_move_v2 for NNUE accumulator undo
        self._accum_mailbox_snap: Optional[List[int]] = None

    def __repr__(self) -> str:
        """Return human-readable move string."""
        promo = PIECE_SYMBOLS.get(self.promotion, '') if self.promotion else ''
        return square_name(self.from_sq) + square_name(self.to_sq) + promo.lower()


def make_move(board: Board, move: Move) -> None:
    """Apply a move to the board, saving undo state inside the move."""
    # Save state needed for unmake
    move._prev_castling  = board.castling[:]
    move._prev_ep        = board.ep_square
    move._prev_halfmove  = board.halfmove_clock

    piece    = move.piece
    from_s   = move.from_sq
    to_s     = move.to_sq
    captured = move.captured

    # Update halfmove clock
    if abs(piece) == abs(wP) or captured != EMPTY:
        board.halfmove_clock = 0
    else:
        board.halfmove_clock += 1

    # Clear en passant square
    board.ep_square = None

    if move.is_castling:
        # Move king
        board.mailbox[to_s]   = piece
        board.mailbox[from_s] = EMPTY
        # Move rook
        if piece == wK:
            if to_s > from_s:  # kingside
                rook_from = sq(1, 7)
                rook_to   = sq(1, 5)
            else:              # queenside
                rook_from = sq(1, 0)
                rook_to   = sq(1, 3)
            board.mailbox[rook_to]   = wR
            board.mailbox[rook_from] = EMPTY
        else:  # bK
            if to_s > from_s:
                rook_from = sq(8, 7)
                rook_to   = sq(8, 5)
            else:
                rook_from = sq(8, 0)
                rook_to   = sq(8, 3)
            board.mailbox[rook_to]   = bR
            board.mailbox[rook_from] = EMPTY
        # Revoke all castling rights for this side
        if piece == wK:
            board.castling[0] = False
            board.castling[1] = False
        else:
            board.castling[2] = False
            board.castling[3] = False

    elif move.is_en_passant:
        board.mailbox[to_s]   = piece
        board.mailbox[from_s] = EMPTY
        # Remove the captured pawn (it's on same rank as from_sq, same file as to_sq)
        cap_sq = sq(rank_of(from_s), file_of(to_s))
        board.mailbox[cap_sq] = EMPTY

    else:
        # Normal move / promotion / capture
        dest_piece = move.promotion if move.promotion != EMPTY else piece
        board.mailbox[to_s]   = dest_piece
        board.mailbox[from_s] = EMPTY

        # Set en passant square for double pawn push
        if abs(piece) == abs(wP) and abs(rank_of(to_s) - rank_of(from_s)) == 2:
            ep_rank = (rank_of(from_s) + rank_of(to_s)) // 2
            board.ep_square = sq(ep_rank, file_of(from_s))

        # Update castling rights if king or rook moved / captured
        _update_castling_rights(board, from_s, to_s, piece, captured)

    # Switch side
    if board.side == -1:
        board.fullmove_number += 1
    board.side = -board.side


def _update_castling_rights(board: Board, from_s: int, to_s: int,
                             piece: int, captured: int) -> None:
    """Revoke castling rights based on piece movement or rook captures."""
    # King moves
    if piece == wK:
        board.castling[0] = False
        board.castling[1] = False
    elif piece == bK:
        board.castling[2] = False
        board.castling[3] = False
    # White rook moves
    if from_s == sq(1, 7): board.castling[0] = False
    if from_s == sq(1, 0): board.castling[1] = False
    # Black rook moves
    if from_s == sq(8, 7): board.castling[2] = False
    if from_s == sq(8, 0): board.castling[3] = False
    # Rook captured on its starting square
    if to_s == sq(1, 7): board.castling[0] = False
    if to_s == sq(1, 0): board.castling[1] = False
    if to_s == sq(8, 7): board.castling[2] = False
    if to_s == sq(8, 0): board.castling[3] = False


def unmake_move(board: Board, move: Move) -> None:
    """Restore board state to before the given move was made."""
    # Restore saved state
    board.castling       = move._prev_castling[:]
    board.ep_square      = move._prev_ep
    board.halfmove_clock = move._prev_halfmove

    # Restore side (undo the switch)
    board.side = -board.side
    if board.side == -1:
        board.fullmove_number -= 1

    piece  = move.piece
    from_s = move.from_sq
    to_s   = move.to_sq

    if move.is_castling:
        board.mailbox[from_s] = piece
        board.mailbox[to_s]   = EMPTY
        if piece == wK:
            if to_s > from_s:  # kingside
                board.mailbox[sq(1, 7)] = wR
                board.mailbox[sq(1, 5)] = EMPTY
            else:
                board.mailbox[sq(1, 0)] = wR
                board.mailbox[sq(1, 3)] = EMPTY
        else:
            if to_s > from_s:
                board.mailbox[sq(8, 7)] = bR
                board.mailbox[sq(8, 5)] = EMPTY
            else:
                board.mailbox[sq(8, 0)] = bR
                board.mailbox[sq(8, 3)] = EMPTY

    elif move.is_en_passant:
        board.mailbox[from_s] = piece
        board.mailbox[to_s]   = EMPTY
        cap_sq = sq(rank_of(from_s), file_of(to_s))
        board.mailbox[cap_sq] = -piece  # restore captured pawn

    else:
        board.mailbox[from_s] = piece
        board.mailbox[to_s]   = move.captured


# ------------------------------------------------------------------
# Direction vectors for sliding pieces
BISHOP_DIRS = (-11, -9, 9, 11)
ROOK_DIRS   = (-10, -1, 1, 10)
QUEEN_DIRS  = (-11, -10, -9, -1, 1, 9, 10, 11)
KNIGHT_DIRS = (-21, -19, -12, -8, 8, 12, 19, 21)
KING_DIRS   = (-11, -10, -9, -1, 1, 9, 10, 11)


def generate_moves(board: Board) -> List[Move]:
    """Generate all pseudo-legal moves for the side to move."""
    moves: List[Move] = []
    side  = board.side
    mb    = board.mailbox

    for square in range(20, 100):
        piece = mb[square]
        if piece == OFF_BOARD or piece == EMPTY:
            continue
        if (piece > 0) != (side > 0):
            continue  # Not our piece

        abs_piece = abs(piece)

        if abs_piece == abs(wP):
            _gen_pawn_moves(board, square, piece, moves)
        elif abs_piece == abs(wN):
            _gen_knight_moves(board, square, piece, moves)
        elif abs_piece == abs(wB):
            _gen_sliding_moves(board, square, piece, BISHOP_DIRS, moves)
        elif abs_piece == abs(wR):
            _gen_sliding_moves(board, square, piece, ROOK_DIRS, moves)
        elif abs_piece == abs(wQ):
            _gen_sliding_moves(board, square, piece, QUEEN_DIRS, moves)
        elif abs_piece == abs(wK):
            _gen_king_moves(board, square, piece, moves)

    return moves


def _gen_pawn_moves(board: Board, square: int, piece: int,
                    moves: List[Move]) -> None:
    """Generate all pawn moves from a given square."""
    mb        = board.mailbox
    direction = 10 if piece == bP else -10   # mailbox: rank 8=row2, rank 1=row9
    # So white pawns move toward lower indices (higher ranks), direction = -10
    # Black pawns move toward higher indices (lower ranks), direction = +10
    direction = -10 if piece == wP else 10

    start_rank    = 2 if piece == wP else 7
    promote_rank  = 8 if piece == wP else 1
    capture_dirs  = [direction - 1, direction + 1]

    rank = rank_of(square)

    # Single push
    target = square + direction
    if mb[target] == EMPTY:
        if rank_of(target) == promote_rank:
            for promo in ([wQ, wR, wB, wN] if piece == wP else [bQ, bR, bB, bN]):
                moves.append(Move(square, target, piece, promotion=promo))
        else:
            moves.append(Move(square, target, piece))

        # Double push from starting rank
        if rank == start_rank:
            target2 = square + 2 * direction
            if mb[target2] == EMPTY:
                moves.append(Move(square, target2, piece))

    # Captures
    for cap_dir in capture_dirs:
        cap_sq = square + cap_dir
        dest   = mb[cap_sq]
        if dest == OFF_BOARD:
            continue

        if dest != EMPTY and (dest > 0) != (piece > 0):
            # Normal capture
            if rank_of(cap_sq) == promote_rank:
                for promo in ([wQ, wR, wB, wN] if piece == wP else [bQ, bR, bB, bN]):
                    moves.append(Move(square, cap_sq, piece, captured=dest, promotion=promo))
            else:
                moves.append(Move(square, cap_sq, piece, captured=dest))

        elif cap_sq == board.ep_square:
            moves.append(Move(square, cap_sq, piece, captured=(-piece),
                              is_en_passant=True))


def _gen_knight_moves(board: Board, square: int, piece: int,
                      moves: List[Move]) -> None:
    """Generate all knight moves from a given square."""
    mb = board.mailbox
    for d in KNIGHT_DIRS:
        target = square + d
        dest   = mb[target]
        if dest == OFF_BOARD:
            continue
        if dest == EMPTY:
            moves.append(Move(square, target, piece))
        elif (dest > 0) != (piece > 0):
            moves.append(Move(square, target, piece, captured=dest))


def _gen_sliding_moves(board: Board, square: int, piece: int,
                       directions: tuple, moves: List[Move]) -> None:
    """Generate all sliding piece moves in given directions."""
    mb = board.mailbox
    for d in directions:
        target = square + d
        while True:
            dest = mb[target]
            if dest == OFF_BOARD:
                break
            if dest == EMPTY:
                moves.append(Move(square, target, piece))
                target += d
            elif (dest > 0) != (piece > 0):
                moves.append(Move(square, target, piece, captured=dest))
                break
            else:
                break  # blocked by own piece


def _gen_king_moves(board: Board, square: int, piece: int,
                    moves: List[Move]) -> None:
    """Generate all king moves including castling."""
    mb = board.mailbox
    for d in KING_DIRS:
        target = square + d
        dest   = mb[target]
        if dest == OFF_BOARD:
            continue
        if dest == EMPTY:
            moves.append(Move(square, target, piece))
        elif (dest > 0) != (piece > 0):
            moves.append(Move(square, target, piece, captured=dest))

    # Castling
    if piece == wK and square == sq(1, 4):
        # White kingside
        if (board.castling[0] and
                mb[sq(1, 5)] == EMPTY and mb[sq(1, 6)] == EMPTY and
                not is_square_attacked(board, sq(1, 4), -1) and
                not is_square_attacked(board, sq(1, 5), -1) and
                not is_square_attacked(board, sq(1, 6), -1)):
            moves.append(Move(sq(1, 4), sq(1, 6), piece, is_castling=True))
        # White queenside
        if (board.castling[1] and
                mb[sq(1, 3)] == EMPTY and mb[sq(1, 2)] == EMPTY and
                mb[sq(1, 1)] == EMPTY and
                not is_square_attacked(board, sq(1, 4), -1) and
                not is_square_attacked(board, sq(1, 3), -1) and
                not is_square_attacked(board, sq(1, 2), -1)):
            moves.append(Move(sq(1, 4), sq(1, 2), piece, is_castling=True))

    elif piece == bK and square == sq(8, 4):
        # Black kingside
        if (board.castling[2] and
                mb[sq(8, 5)] == EMPTY and mb[sq(8, 6)] == EMPTY and
                not is_square_attacked(board, sq(8, 4), 1) and
                not is_square_attacked(board, sq(8, 5), 1) and
                not is_square_attacked(board, sq(8, 6), 1)):
            moves.append(Move(sq(8, 4), sq(8, 6), piece, is_castling=True))
        # Black queenside
        if (board.castling[3] and
                mb[sq(8, 3)] == EMPTY and mb[sq(8, 2)] == EMPTY and
                mb[sq(8, 1)] == EMPTY and
                not is_square_attacked(board, sq(8, 4), 1) and
                not is_square_attacked(board, sq(8, 3), 1) and
                not is_square_attacked(board, sq(8, 2), 1)):
            moves.append(Move(sq(8, 4), sq(8, 2), piece, is_castling=True))


def is_square_attacked(board: Board, square: int, by_side: int) -> bool:
    """Return True if `square` is attacked by `by_side` (1=White, -1=Black)."""
    mb = board.mailbox

    # Check pawn attacks (from the perspective of by_side)
    pawn = wP if by_side == 1 else bP
    pawn_attack_dirs = (9, 11) if by_side == 1 else (-9, -11)
    for d in pawn_attack_dirs:
        attacker_sq = square + d
        if mb[attacker_sq] == pawn:
            return True

    # Knight attacks
    knight = wN if by_side == 1 else bN
    for d in KNIGHT_DIRS:
        attacker_sq = square + d
        if mb[attacker_sq] == knight:
            return True

    # Bishop / Queen diagonal
    bishop = wB if by_side == 1 else bB
    queen  = wQ if by_side == 1 else bQ
    for d in BISHOP_DIRS:
        target = square + d
        while True:
            dest = mb[target]
            if dest == OFF_BOARD or (dest != EMPTY and dest != bishop and dest != queen):
                break
            if dest == bishop or dest == queen:
                return True
            target += d

    # Rook / Queen straight
    rook = wR if by_side == 1 else bR
    for d in ROOK_DIRS:
        target = square + d
        while True:
            dest = mb[target]
            if dest == OFF_BOARD or (dest != EMPTY and dest != rook and dest != queen):
                break
            if dest == rook or dest == queen:
                return True
            target += d

    # King attacks
    king = wK if by_side == 1 else bK
    for d in KING_DIRS:
        if mb[square + d] == king:
            return True

    return False


def is_in_check(board: Board, color: int) -> bool:
    """Return True if the king of `color` (1=White, -1=Black) is in check."""
    king_piece = wK if color == 1 else bK
    mb = board.mailbox
    king_sq = None
    for s in range(20, 100):
        if mb[s] == king_piece:
            king_sq = s
            break
    if king_sq is None:
        return True   # King missing — treat as in check (shouldn't happen)
    return is_square_attacked(board, king_sq, -color)


def legal_moves(board: Board) -> List[Move]:
    """Return all fully legal moves for the side to move."""
    pseudo = generate_moves(board)
    legal  = []
    side   = board.side
    for move in pseudo:
        make_move(board, move)
        if not is_in_check(board, side):
            legal.append(move)
        unmake_move(board, move)
    return legal


# ============================================================
# === EVAL V2 ===
# ============================================================

PIECE_VALUES = {
    wP:  100, wN:  320, wB:  330, wR:  500, wQ:  900, wK:  20000,
    bP: -100, bN: -320, bB: -330, bR: -500, bQ: -900, bK: -20000,
    EMPTY: 0, OFF_BOARD: 0
}

# Piece-square tables (from White's perspective, rank 8 = index 0)
_MG_PAWN = [
     0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
     5,  5, 10, 25, 25, 10,  5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-20,-20, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
]
_EG_PAWN = [
     0,  0,  0,  0,  0,  0,  0,  0,
    80, 80, 80, 80, 80, 80, 80, 80,
    50, 50, 50, 50, 50, 50, 50, 50,
    30, 30, 30, 30, 30, 30, 30, 30,
    20, 20, 20, 20, 20, 20, 20, 20,
    10, 10, 10, 10, 10, 10, 10, 10,
     0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,
]

_MG_KNIGHT = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
]
_EG_KNIGHT = _MG_KNIGHT[:]

_MG_BISHOP = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
]
_EG_BISHOP = _MG_BISHOP[:]

_MG_ROOK = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10, 10, 10, 10, 10,  5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     0,  0,  0,  5,  5,  0,  0,  0,
]
_EG_ROOK = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10, 10, 10, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,
]

_MG_QUEEN = [
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
     -5,  0,  5,  5,  5,  5,  0, -5,
      0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20,
]
_EG_QUEEN = _MG_QUEEN[:]

_MG_KING = [
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20,
]
_EG_KING = [
    -50,-40,-30,-20,-20,-30,-40,-50,
    -30,-20,-10,  0,  0,-10,-20,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-30,  0,  0,  0,  0,-30,-30,
    -50,-30,-30,-30,-30,-30,-30,-50,
]

def _pst_index(square: int, color: int) -> int:
    r = rank_of(square) - 1
    f = file_of(square)
    if color == 1:
        return (7 - r) * 8 + f
    else:
        return r * 8 + f

def analyze_pawns(board: Board) -> Tuple[int, List[int], List[int]]:
    """Evaluate pawn structure, returning (score, w_files, b_files)."""
    score = 0
    mb = board.mailbox
    white_pawns, black_pawns = [], []
    w_file_counts = [0] * 8
    b_file_counts = [0] * 8
    
    for s in range(20, 100):
        p = mb[s]
        if p == wP:
            white_pawns.append(s)
            w_file_counts[file_of(s)] += 1
        elif p == bP:
            black_pawns.append(s)
            b_file_counts[file_of(s)] += 1
            
    PASSED_BONUS = [0, 0, 0, 10, 20, 40, 70, 120, 0]
            
    for s in white_pawns:
        f = file_of(s)
        r = rank_of(s)
        if w_file_counts[f] > 1: score -= 10
        iso = True
        if f > 0 and w_file_counts[f-1] > 0: iso = False
        if f < 7 and w_file_counts[f+1] > 0: iso = False
        if iso: score -= 15
            
        passed = True
        for b_sq in black_pawns:
            if abs(file_of(b_sq) - f) <= 1 and rank_of(b_sq) > r:
                passed = False
                break
        if passed:
            score += PASSED_BONUS[r]
            
        if not iso and not passed:
            backward = True
            for w_sq in white_pawns:
                if abs(file_of(w_sq) - f) == 1 and rank_of(w_sq) <= r:
                    backward = False
                    break
            if backward:
                attacked = False
                for b_sq in black_pawns:
                    if rank_of(b_sq) == r + 2 and abs(file_of(b_sq) - f) == 1:
                        attacked = True
                        break
                if attacked:
                    score -= 10

    for s in black_pawns:
        f = file_of(s)
        r = rank_of(s)
        if b_file_counts[f] > 1: score += 10
        iso = True
        if f > 0 and b_file_counts[f-1] > 0: iso = False
        if f < 7 and b_file_counts[f+1] > 0: iso = False
        if iso: score += 15
            
        passed = True
        for w_sq in white_pawns:
            if abs(file_of(w_sq) - f) <= 1 and rank_of(w_sq) < r:
                passed = False
                break
        if passed:
            score -= PASSED_BONUS[9 - r]
            
        if not iso and not passed:
            backward = True
            for b_sq in black_pawns:
                if abs(file_of(b_sq) - f) == 1 and rank_of(b_sq) >= r:
                    backward = False
                    break
            if backward:
                attacked = False
                for w_sq in white_pawns:
                    if rank_of(w_sq) == r - 2 and abs(file_of(w_sq) - f) == 1:
                        attacked = True
                        break
                if attacked:
                    score += 10
                    
    return score, w_file_counts, b_file_counts

def evaluate_king_safety(board: Board, w_file_counts: List[int], b_file_counts: List[int]) -> int:
    score = 0
    mb = board.mailbox
    wK_sq = bK_sq = None
    for s in range(20, 100):
        if mb[s] == wK: wK_sq = s
        elif mb[s] == bK: bK_sq = s
        
    if wK_sq:
        f, r = file_of(wK_sq), rank_of(wK_sq)
        shield = 0
        for df in (-1, 0, 1):
            if 0 <= f + df <= 7:
                for dr in (1, 2):
                    if 1 <= r + dr <= 8 and mb[sq(r + dr, f + df)] == wP:
                        shield += 10
        score += shield
        for df in (-1, 0, 1):
            if 0 <= f + df <= 7 and w_file_counts[f+df] == 0:
                score -= 15
                if b_file_counts[f+df] == 0:
                    score -= 10
                    
    if bK_sq:
        f, r = file_of(bK_sq), rank_of(bK_sq)
        shield = 0
        for df in (-1, 0, 1):
            if 0 <= f + df <= 7:
                for dr in (-1, -2):
                    if 1 <= r + dr <= 8 and mb[sq(r + dr, f + df)] == bP:
                        shield += 10
        score -= shield
        for df in (-1, 0, 1):
            if 0 <= f + df <= 7 and b_file_counts[f+df] == 0:
                score += 15
                if w_file_counts[f+df] == 0:
                    score += 10
    return score

def evaluate_rooks(board: Board, w_file_counts: List[int], b_file_counts: List[int]) -> int:
    score = 0
    mb = board.mailbox
    for s in range(20, 100):
        p = mb[s]
        if p == wR:
            f = file_of(s)
            if w_file_counts[f] == 0:
                score += 20
                if b_file_counts[f] == 0: score += 15
            if rank_of(s) == 7: score += 20
        elif p == bR:
            f = file_of(s)
            if b_file_counts[f] == 0:
                score -= 20
                if w_file_counts[f] == 0: score -= 15
            if rank_of(s) == 2: score -= 20
    return score

def evaluate_bishops(board: Board) -> int:
    score = 0
    mb = board.mailbox
    w_b = b_b = 0
    for s in range(20, 100):
        p = mb[s]
        if p == wB: w_b += 1
        elif p == bB: b_b += 1
    if w_b >= 2: score += 50
    if b_b >= 2: score -= 50
    return score

def evaluate_mobility(board: Board) -> int:
    score = 0
    orig_side = board.side
    
    board.side = 1
    for m in generate_moves(board):
        if abs(m.piece) in (wN, wB, wR, wQ): score += 2
            
    board.side = -1
    for m in generate_moves(board):
        if abs(m.piece) in (wN, wB, wR, wQ): score -= 2
            
    board.side = orig_side
    return score

def get_game_phase(board: Board) -> int:
    phase = 0
    mb = board.mailbox
    for s in range(20, 100):
        p = abs(mb[s])
        if p == wN or p == wB: phase += 1
        elif p == wR: phase += 2
        elif p == wQ: phase += 4
    return min(phase, 24)

def _evaluate_components(board: Board, quiescence: bool = False) -> dict:
    comps = {
        'mg_mat': 0, 'eg_mat': 0, 'mg_pst': 0, 'eg_pst': 0,
        'pawns': 0, 'king_safety': 0, 'rooks': 0, 'bishops': 0,
        'mobility': 0, 'tempo': 0
    }
    
    mb = board.mailbox
    for s in range(20, 100):
        p = mb[s]
        if p == OFF_BOARD or p == EMPTY: continue
        color = 1 if p > 0 else -1
        mat = PIECE_VALUES[p]
        comps['mg_mat'] += mat
        comps['eg_mat'] += mat
        
        idx = _pst_index(s, color)
        abs_p = abs(p)
        if abs_p == wP:
            comps['mg_pst'] += _MG_PAWN[idx] * color
            comps['eg_pst'] += _EG_PAWN[idx] * color
        elif abs_p == wN:
            comps['mg_pst'] += _MG_KNIGHT[idx] * color
            comps['eg_pst'] += _EG_KNIGHT[idx] * color
        elif abs_p == wB:
            comps['mg_pst'] += _MG_BISHOP[idx] * color
            comps['eg_pst'] += _EG_BISHOP[idx] * color
        elif abs_p == wR:
            comps['mg_pst'] += _MG_ROOK[idx] * color
            comps['eg_pst'] += _EG_ROOK[idx] * color
        elif abs_p == wQ:
            comps['mg_pst'] += _MG_QUEEN[idx] * color
            comps['eg_pst'] += _EG_QUEEN[idx] * color
        elif abs_p == wK:
            comps['mg_pst'] += _MG_KING[idx] * color
            comps['eg_pst'] += _EG_KING[idx] * color
            
    pawn_score, w_files, b_files = analyze_pawns(board)
    comps['pawns'] = pawn_score
    comps['king_safety'] = evaluate_king_safety(board, w_files, b_files)
    comps['rooks'] = evaluate_rooks(board, w_files, b_files)
    comps['bishops'] = evaluate_bishops(board)
    comps['mobility'] = evaluate_mobility(board) if not quiescence else 0
    comps['tempo'] = 15 if board.side == 1 else -15
    return comps

def evaluate(board: Board, quiescence: bool = False) -> int:
    """Comprehensive evaluation returning score from White's perspective (cp).

    If NNUE weights are loaded (via --nnue flag or load_nnue()), delegates to
    nnue_evaluate() using the current global accumulator.  Otherwise falls back
    to the Phase 3 handcrafted evaluation automatically with no error.
    """
    # --- NNUE path ---
    if _nnue_weights is not None and _nnue_accum is not None:
        score = nnue_evaluate(_nnue_accum, board.side, _nnue_weights)
        # # PHASE 6B: Contempt factor (adds 50cp from Black's perspective)
        if board.side == -1:
            score -= 50
        return score

    # --- Handcrafted fallback (Phase 3 eval) ---
    comps = _evaluate_components(board, quiescence)
    phase = get_game_phase(board)

    mg_score = (comps['mg_mat'] + comps['mg_pst'] + comps['king_safety'] +
                comps['pawns'] + comps['rooks'] + comps['bishops'] +
                comps['mobility'] + comps['tempo'])

    eg_score = (comps['eg_mat'] + comps['eg_pst'] +
                comps['pawns'] + comps['rooks'] + comps['bishops'] +
                comps['mobility'] + comps['tempo'])

    score = (mg_score * phase + eg_score * (24 - phase)) // 24
    
    # # PHASE 6B: Contempt factor (adds 50cp from Black's perspective)
    if board.side == -1:
        score -= 50
        
    return score

def print_eval_breakdown(board: Board) -> None:
    """Debug utility to print each component of the evaluation."""
    comps = _evaluate_components(board)
    phase = get_game_phase(board)
    
    print("\n=== EVALUATION BREAKDOWN ===")
    print(f"Game Phase: {phase}/24")
    print(f"{'Component':<20} | {'MG Score':<10} | {'EG Score':<10}")
    print("-" * 47)
    
    def print_comp(name, mg, eg=None):
        print(f"{name:<20} | {mg:>+10} | {eg if eg is not None else mg:>+10}")
        
    print_comp("Material", comps['mg_mat'], comps['eg_mat'])
    print_comp("PST", comps['mg_pst'], comps['eg_pst'])
    print_comp("Pawn Structure", comps['pawns'])
    print_comp("King Safety", comps['king_safety'], 0)
    print_comp("Rooks", comps['rooks'])
    print_comp("Bishop Pair", comps['bishops'])
    print_comp("Mobility", comps['mobility'])
    print_comp("Tempo", comps['tempo'])
    print("-" * 47)
    
    mg_total = sum([comps['mg_mat'], comps['mg_pst'], comps['king_safety'], 
                    comps['pawns'], comps['rooks'], comps['bishops'], 
                    comps['mobility'], comps['tempo']])
    eg_total = sum([comps['eg_mat'], comps['eg_pst'], comps['pawns'], 
                    comps['rooks'], comps['bishops'], comps['mobility'], 
                    comps['tempo']])
    
    print(f"{'Total':<20} | {mg_total:>+10} | {eg_total:>+10}")
    print(f"Final Interpolated Score: {evaluate(board):+d} cp")
    print("============================\n")


# ============================================================
# === NNUE ===
# (HalfKP-style NNUE evaluation — only dependency: numpy)
# Architecture:
#   Input:    40960 features (64 king sq × 64 piece sq × 10 piece types)
#   Hidden 1: 256 neurons per perspective, concatenated → 512
#   Hidden 2: 32 neurons
#   Output:   1 neuron (centipawn score)
#   Activation: Clipped ReLU — clamp [0, 127]
# ============================================================

# ------------------------------------------------------------------
# NNUE constants
# ------------------------------------------------------------------

NNUE_INPUT_SIZE    = 40960   # 64 * 64 * 10
NNUE_HIDDEN1_SIZE  = 256     # per perspective; 512 after concat
NNUE_HIDDEN2_SIZE  = 32
NNUE_OUTPUT_SIZE   = 1

# Piece-type index for NNUE features (0-9, kings excluded)
# Positive pieces: wP=0, wN=1, wB=2, wR=3, wQ=4
# Negative pieces: bP=5, bN=6, bB=7, bR=8, bQ=9
_NNUE_PIECE_IDX = {
    wP: 0, wN: 1, wB: 2, wR: 3, wQ: 4,
    bP: 5, bN: 6, bB: 7, bR: 8, bQ: 9,
}

# Output scaling: network outputs are in [0, 127] neighbourhood;
# multiply by this factor to land in centipawn range.
NNUE_SCALE = 600.0 / 127.0


def _mailbox_to_64(sq_10x12: int) -> int:
    """Convert 10x12 mailbox index to 0-based 0..63 board index."""
    r = rank_of(sq_10x12) - 1   # 0-based rank (0=rank1 .. 7=rank8)
    f = file_of(sq_10x12)        # 0-based file (0=a .. 7=h)
    return r * 8 + f


def _flip_sq64(sq64: int) -> int:
    """Flip a 0-based board index vertically (rank flip for Black perspective)."""
    return sq64 ^ 56   # XOR 56 flips the rank bits (same as 63 - sq64 reordered)


def _nnue_feature_index(king_sq64: int, piece_sq64: int, piece_type_idx: int) -> int:
    """Return the flat NNUE feature index for a king-piece-type triple."""
    return king_sq64 * 640 + piece_sq64 * 10 + piece_type_idx


def get_active_features(board: 'Board', perspective: int) -> List[int]:
    """Return list of active NNUE feature indices for the given perspective.

    perspective: 1 = White, -1 = Black.
    For Black's perspective we flip both king square and piece squares vertically
    so Black always 'sees' the board from its own viewpoint.
    """
    mb = board.mailbox

    # Locate the friendly king
    friendly_king = wK if perspective == 1 else bK
    king_mbox = None
    for s in range(20, 100):
        if mb[s] == friendly_king:
            king_mbox = s
            break
    if king_mbox is None:
        return []   # Shouldn't happen in a valid position

    king_sq64 = _mailbox_to_64(king_mbox)
    if perspective == -1:
        king_sq64 = _flip_sq64(king_sq64)

    features: List[int] = []
    for s in range(20, 100):
        p = mb[s]
        if p == EMPTY or p == OFF_BOARD:
            continue
        if abs(p) == abs(wK):   # Kings are not features
            continue
        pt_idx = _NNUE_PIECE_IDX.get(p)
        if pt_idx is None:
            continue
        piece_sq64 = _mailbox_to_64(s)
        if perspective == -1:
            piece_sq64 = _flip_sq64(piece_sq64)
        features.append(_nnue_feature_index(king_sq64, piece_sq64, pt_idx))

    return features


# ------------------------------------------------------------------
# NNUEWeights — holds all weight tensors
# ------------------------------------------------------------------

class NNUEWeights:
    """Container for all NNUE weight tensors.

    Shapes:
        W1   : (NNUE_INPUT_SIZE, NNUE_HIDDEN1_SIZE)  input → hidden1 (per perspective)
        b1   : (NNUE_HIDDEN1_SIZE,)
        W2   : (NNUE_HIDDEN1_SIZE * 2, NNUE_HIDDEN2_SIZE)  hidden1 concat → hidden2
        b2   : (NNUE_HIDDEN2_SIZE,)
        Wout : (NNUE_HIDDEN2_SIZE, NNUE_OUTPUT_SIZE)
        bout : (NNUE_OUTPUT_SIZE,)
    """

    def __init__(self, random_init: bool = True):
        """Initialise weights. If random_init=True, use small normal noise (std=0.01)."""
        if not _NUMPY_AVAILABLE:
            raise RuntimeError("numpy is required for NNUE — install it with: pip install numpy")

        rng = np.random.default_rng(42)
        std = 0.01

        if random_init:
            self.W1   = rng.standard_normal((NNUE_INPUT_SIZE,  NNUE_HIDDEN1_SIZE)).astype(np.float32) * std
            self.b1   = rng.standard_normal((NNUE_HIDDEN1_SIZE,)).astype(np.float32) * std
            self.W2   = rng.standard_normal((NNUE_HIDDEN1_SIZE * 2, NNUE_HIDDEN2_SIZE)).astype(np.float32) * std
            self.b2   = rng.standard_normal((NNUE_HIDDEN2_SIZE,)).astype(np.float32) * std
            self.Wout = rng.standard_normal((NNUE_HIDDEN2_SIZE, NNUE_OUTPUT_SIZE)).astype(np.float32) * std
            self.bout = np.zeros((NNUE_OUTPUT_SIZE,), dtype=np.float32)
        else:
            self.W1   = np.zeros((NNUE_INPUT_SIZE,  NNUE_HIDDEN1_SIZE), dtype=np.float32)
            self.b1   = np.zeros((NNUE_HIDDEN1_SIZE,), dtype=np.float32)
            self.W2   = np.zeros((NNUE_HIDDEN1_SIZE * 2, NNUE_HIDDEN2_SIZE), dtype=np.float32)
            self.b2   = np.zeros((NNUE_HIDDEN2_SIZE,), dtype=np.float32)
            self.Wout = np.zeros((NNUE_HIDDEN2_SIZE, NNUE_OUTPUT_SIZE), dtype=np.float32)
            self.bout = np.zeros((NNUE_OUTPUT_SIZE,), dtype=np.float32)

    # ------------------------------------------------------------------
    def save_weights(self, path: str) -> None:
        """Save all weight tensors to a single .npy file (as a dict object array)."""
        np.save(path, {
            'W1':   self.W1,
            'b1':   self.b1,
            'W2':   self.W2,
            'b2':   self.b2,
            'Wout': self.Wout,
            'bout': self.bout,
        })
        print(f"[NNUE] Weights saved to {path}")

    # ------------------------------------------------------------------
    def load_weights(self, path: str) -> None:
        """Load all weight tensors from a .npy file."""
        data = np.load(path, allow_pickle=True).item()
        self.W1   = data['W1'].astype(np.float32)
        self.b1   = data['b1'].astype(np.float32)
        self.W2   = data['W2'].astype(np.float32)
        self.b2   = data['b2'].astype(np.float32)
        self.Wout = data['Wout'].astype(np.float32)
        self.bout = data['bout'].astype(np.float32)
        print(f"[NNUE] Weights loaded from {path}")

    # ------------------------------------------------------------------
    def quantize_weights(self) -> Dict[str, 'np.ndarray']:
        """Return int16 versions of all weight tensors for faster inference.

        Scaling: multiply float32 by 127 and round, clamp to int16 range.
        The returned dict can be stored separately; the engine always uses
        float32 internally to avoid dtype complexity.
        """
        scale = 127.0
        return {
            'W1':   np.clip(np.round(self.W1   * scale), -32768, 32767).astype(np.int16),
            'b1':   np.clip(np.round(self.b1   * scale), -32768, 32767).astype(np.int16),
            'W2':   np.clip(np.round(self.W2   * scale), -32768, 32767).astype(np.int16),
            'b2':   np.clip(np.round(self.b2   * scale), -32768, 32767).astype(np.int16),
            'Wout': np.clip(np.round(self.Wout * scale), -32768, 32767).astype(np.int16),
            'bout': np.clip(np.round(self.bout * scale), -32768, 32767).astype(np.int16),
        }


# ------------------------------------------------------------------
# Accumulator — stores first-hidden-layer activations with undo stack
# ------------------------------------------------------------------

class Accumulator:
    """Stores the first hidden-layer activations for both perspectives.

    white_acc and black_acc are numpy float32 arrays of shape (NNUE_HIDDEN1_SIZE,).
    They are the *pre-ReLU* linear accumulator values (bias + feature sum);
    the clipped ReLU is applied lazily in nnue_evaluate().

    A stack of (white_acc_copy, black_acc_copy) is maintained so that
    unmake_move can restore the previous state in O(1) without recomputation.
    """

    def __init__(self):
        """Create an uninitialised accumulator."""
        if not _NUMPY_AVAILABLE:
            raise RuntimeError("numpy is required for NNUE")
        self.white_acc: 'np.ndarray' = np.zeros(NNUE_HIDDEN1_SIZE, dtype=np.float32)
        self.black_acc: 'np.ndarray' = np.zeros(NNUE_HIDDEN1_SIZE, dtype=np.float32)
        self._stack: List[Tuple['np.ndarray', 'np.ndarray']] = []

    # ------------------------------------------------------------------
    def refresh(self, board: 'Board', weights: NNUEWeights) -> None:
        """Full recompute of both accumulator halves from scratch."""
        self.white_acc = weights.b1.copy()
        self.black_acc = weights.b1.copy()

        w_feats = get_active_features(board, 1)
        b_feats = get_active_features(board, -1)

        if w_feats:
            self.white_acc += weights.W1[w_feats].sum(axis=0)
        if b_feats:
            self.black_acc += weights.W1[b_feats].sum(axis=0)

    # ------------------------------------------------------------------
    def push(self) -> None:
        """Save current accumulator state onto the undo stack."""
        self._stack.append((self.white_acc.copy(), self.black_acc.copy()))

    # ------------------------------------------------------------------
    def pop(self) -> None:
        """Restore previous accumulator state from the undo stack."""
        if self._stack:
            self.white_acc, self.black_acc = self._stack.pop()

    # ------------------------------------------------------------------
    def update(
        self,
        added_white:   List[int],
        removed_white: List[int],
        added_black:   List[int],
        removed_black: List[int],
        weights: NNUEWeights,
    ) -> None:
        """Incrementally update both accumulator halves.

        Only the columns corresponding to changed features are touched —
        no full recompute from scratch.
        """
        if added_white:
            self.white_acc += weights.W1[added_white].sum(axis=0)
        if removed_white:
            self.white_acc -= weights.W1[removed_white].sum(axis=0)
        if added_black:
            self.black_acc += weights.W1[added_black].sum(axis=0)
        if removed_black:
            self.black_acc -= weights.W1[removed_black].sum(axis=0)


# ------------------------------------------------------------------
# Forward pass
# ------------------------------------------------------------------

def _clipped_relu(x: 'np.ndarray') -> 'np.ndarray':
    """Clipped ReLU: clamp values to [0, 127]."""
    return np.clip(x, 0.0, 127.0)


def nnue_evaluate(accumulator: Accumulator, side_to_move: int,
                  weights: NNUEWeights) -> int:
    """Full NNUE forward pass returning a centipawn score (White positive).

    The side-to-move's accumulator half is placed first in the concatenation
    so the network always 'sees' the active side's perspective first.
    """
    if side_to_move == 1:  # White to move
        concat = np.concatenate([accumulator.white_acc, accumulator.black_acc])
    else:                  # Black to move
        concat = np.concatenate([accumulator.black_acc, accumulator.white_acc])

    h0 = _clipped_relu(concat)                           # (512,)
    h1 = _clipped_relu(h0 @ weights.W2 + weights.b2)    # (32,)
    out = h1 @ weights.Wout + weights.bout               # (1,)

    # Scale to centipawns and convert to Python int
    cp = int(round(float(out[0]) * NNUE_SCALE))

    # Return from White's perspective
    return cp if side_to_move == 1 else -cp


# ------------------------------------------------------------------
# Global NNUE singletons (None = NNUE not active)
# ------------------------------------------------------------------

_nnue_weights: Optional[NNUEWeights]  = None
_nnue_accum:   Optional[Accumulator]  = None


def _get_move_features(
    board_before_move: 'Board',
    move: Move,
) -> Tuple[List[int], List[int], List[int], List[int]]:
    """Compute which NNUE feature indices were added/removed by a move.

    Returns: (added_white, removed_white, added_black, removed_black)

    Strategy: recompute features before and after the move on a lightweight
    incremental basis.  For most moves only 1-2 features change per perspective.
    For king moves or complex moves (castling, promotion, en passant) we signal
    a full refresh by returning 'None' lists.

    In practice we always return full before/after lists and let numpy handle
    the set difference efficiently — this is simpler and still much faster than
    a full accumulator refresh for typical moves.
    """
    # We compute features on the board BEFORE the move was applied,
    # then again on the board AFTER.  The caller (patched make_move_v2)
    # has already pushed the accumulator, then applied the move,
    # so we have access to board in the post-move state.
    # Therefore this helper is called AFTER the board is updated;
    # we re-derive pre/post feature lists from the current board state
    # by calling get_active_features on the post-move board (added)
    # and the pre-move snapshot is unavailable — so we always do a
    # full refresh instead of an incremental update when the king moves.
    #
    # For non-king moves: removed = pre-move set \ post-move set,
    #                     added   = post-move set \ pre-move set.
    # But computing pre-move features requires calling get_active_features
    # on a board copy, which is cheap enough.
    pass   # See _accum_apply_move below


def _accum_apply_move(board_after: 'Board', move: Move,
                      board_before_mailbox: List[int]) -> None:
    """Update the global accumulator for the move that was just applied.

    board_after:          the Board in its post-move state.
    board_before_mailbox: a snapshot of board.mailbox taken before make_move.
    """
    global _nnue_accum, _nnue_weights
    if _nnue_accum is None or _nnue_weights is None:
        return

    # If the friendly king moved we must do a full refresh because
    # ALL features change (king square is part of every index).
    moved_piece = move.piece
    if abs(moved_piece) == abs(wK):
        _nnue_accum.refresh(board_after, _nnue_weights)
        return

    # Build a temporary board-like object that uses the saved mailbox
    # to compute pre-move features without copying the whole Board object.
    class _TmpBoard:
        def __init__(self, mb):
            self.mailbox = mb

    tmp_before = _TmpBoard(board_before_mailbox)

    pre_w  = get_active_features(tmp_before, 1)   # type: ignore[arg-type]
    pre_b  = get_active_features(tmp_before, -1)  # type: ignore[arg-type]
    post_w = get_active_features(board_after, 1)
    post_b = get_active_features(board_after, -1)

    pre_w_set  = set(pre_w)
    pre_b_set  = set(pre_b)
    post_w_set = set(post_w)
    post_b_set = set(post_b)

    added_w   = list(post_w_set - pre_w_set)
    removed_w = list(pre_w_set  - post_w_set)
    added_b   = list(post_b_set - pre_b_set)
    removed_b = list(pre_b_set  - post_b_set)

    _nnue_accum.update(added_w, removed_w, added_b, removed_b, _nnue_weights)


# ------------------------------------------------------------------
# NNUE public helpers
# ------------------------------------------------------------------

def load_nnue(path: str) -> None:
    """Load NNUE weights from path and activate NNUE evaluation."""
    global _nnue_weights, _nnue_accum
    if not _NUMPY_AVAILABLE:
        print("[NNUE] numpy not available — NNUE disabled.", file=sys.stderr)
        return
    _nnue_weights = NNUEWeights(random_init=False)
    _nnue_weights.load_weights(path)
    _nnue_accum = Accumulator()


def init_nnue_for_board(board: 'Board') -> None:
    """Refresh the accumulator from scratch for the current board position."""
    global _nnue_accum, _nnue_weights
    if _nnue_accum is not None and _nnue_weights is not None:
        _nnue_accum.refresh(board, _nnue_weights)



# ============================================================
# === SEARCH ===
# ============================================================

# Large sentinel values for mate scores
INF = 1_000_000

def minimax(board: Board, depth: int, maximizing: bool,
            alpha: int = -INF, beta: int = INF) -> int:
    """Alpha-beta minimax search; returns centipawn score (positive = White better)."""
    if depth == 0:
        return evaluate(board)

    moves = legal_moves(board)

    if not moves:
        if is_in_check(board, board.side):
            # Checkmate — losing for the side to move
            return -INF + 1 if maximizing else INF - 1
        else:
            return 0  # Stalemate

    if maximizing:
        best = -INF
        for move in moves:
            make_move(board, move)
            score = minimax(board, depth - 1, False, alpha, beta)
            unmake_move(board, move)
            if score > best:
                best = score
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best
    else:
        best = INF
        for move in moves:
            make_move(board, move)
            score = minimax(board, depth - 1, True, alpha, beta)
            unmake_move(board, move)
            if score < best:
                best = score
            if best < beta:
                beta = best
            if beta <= alpha:
                break
        return best


def search(board: Board, max_depth: int, tm: Optional['TimeManager'] = None) -> Optional[Move]:
    """Search for the best move using iterative deepening (V2 engine)."""
    return iterative_deepening(board, max_depth, tm)


# ============================================================
# === SEARCH V2 ===
# (Alpha-beta + iterative deepening + transposition table +
#  move ordering + quiescence search + killer moves)
# ============================================================
import random as _random

# ------------------------------------------------------------------
# Zobrist hashing
# ------------------------------------------------------------------

# Map piece constants to indices 0-11
_PIECE_TO_ZOB_IDX = {
    wP: 0, wN: 1, wB: 2, wR: 3, wQ: 4, wK: 5,
    bP: 6, bN: 7, bB: 8, bR: 9, bQ: 10, bK: 11,
}

_rng = _random.Random(20240101)          # fixed seed → reproducible keys

def _r64() -> int:
    """Return a random unsigned 64-bit integer."""
    return _rng.getrandbits(64)

# ZOB_PIECES[piece_idx][square_index 0-119] — only 20-99 are ever used
ZOB_PIECES: List[List[int]] = [[_r64() for _ in range(120)] for _ in range(12)]
ZOB_SIDE:   int             = _r64()   # XOR in when it's Black's turn
ZOB_CASTLE: List[int]       = [_r64() for _ in range(4)]   # wK wQ bK bQ
ZOB_EP:     List[int]       = [_r64() for _ in range(8)]   # indexed by file 0-7


def compute_zobrist(board: Board) -> int:
    """Compute the full Zobrist hash from scratch (used after parse_fen)."""
    key = 0
    mb  = board.mailbox
    for s in range(20, 100):
        p = mb[s]
        if p != EMPTY and p != OFF_BOARD:
            idx = _PIECE_TO_ZOB_IDX.get(p)
            if idx is not None:
                key ^= ZOB_PIECES[idx][s]
    if board.side == -1:
        key ^= ZOB_SIDE
    for i, flag in enumerate(board.castling):
        if flag:
            key ^= ZOB_CASTLE[i]
    if board.ep_square is not None:
        key ^= ZOB_EP[file_of(board.ep_square)]
    return key


def _zob_piece(piece: int, square: int) -> int:
    """Return Zobrist key contribution for a piece on a square."""
    idx = _PIECE_TO_ZOB_IDX.get(piece)
    return ZOB_PIECES[idx][square] if idx is not None else 0


# ------------------------------------------------------------------
# Augment Board with an incremental Zobrist key.
# We monkey-patch the key onto the Board instance after parse_fen.
# make_move / unmake_move update it incrementally.
# ------------------------------------------------------------------

_orig_make_move   = make_move
_orig_unmake_move = unmake_move
_orig_parse_fen   = Board.parse_fen


def _patched_parse_fen(self: Board, fen: str) -> None:
    """Parse FEN and recompute the Zobrist key from scratch."""
    _orig_parse_fen(self, fen)
    self.zobrist_key: int = compute_zobrist(self)

Board.parse_fen = _patched_parse_fen   # type: ignore


def _init_zobrist(board: Board) -> None:
    """Ensure board has a zobrist_key (call after __init__ if needed)."""
    if not hasattr(board, 'zobrist_key'):
        board.zobrist_key = compute_zobrist(board)


def make_move_v2(board: Board, move: Move) -> None:
    """make_move with incremental Zobrist update + NNUE accumulator push."""
    # --- NNUE: push accumulator and snapshot mailbox BEFORE applying move ---
    if _nnue_accum is not None:
        _nnue_accum.push()
        move._accum_mailbox_snap = board.mailbox[:]   # type: ignore[attr-defined]
    else:
        move._accum_mailbox_snap = None               # type: ignore[attr-defined]

    _init_zobrist(board)
    key = board.zobrist_key

    # Remove side-to-move contribution (will be re-added after flip)
    if board.side == -1:
        key ^= ZOB_SIDE

    # Remove castling contribution before the move changes rights
    for i, flag in enumerate(board.castling):
        if flag:
            key ^= ZOB_CASTLE[i]

    # Remove ep contribution
    if board.ep_square is not None:
        key ^= ZOB_EP[file_of(board.ep_square)]

    # Remove pieces that will move/disappear
    key ^= _zob_piece(move.piece, move.from_sq)
    if move.captured and not move.is_en_passant:
        key ^= _zob_piece(move.captured, move.to_sq)

    # Apply the move to board state
    _orig_make_move(board, move)

    # Add pieces in new positions
    if move.is_castling:
        if move.piece == wK:
            if move.to_sq > move.from_sq:   # kingside
                key ^= _zob_piece(wK, sq(1, 6))
                key ^= _zob_piece(wR, sq(1, 5))
            else:
                key ^= _zob_piece(wK, sq(1, 2))
                key ^= _zob_piece(wR, sq(1, 3))
        else:
            if move.to_sq > move.from_sq:
                key ^= _zob_piece(bK, sq(8, 6))
                key ^= _zob_piece(bR, sq(8, 5))
            else:
                key ^= _zob_piece(bK, sq(8, 2))
                key ^= _zob_piece(bR, sq(8, 3))
    elif move.is_en_passant:
        cap_sq = sq(rank_of(move.from_sq), file_of(move.to_sq))
        key ^= _zob_piece(move.captured, cap_sq)
        key ^= _zob_piece(move.piece, move.to_sq)
    else:
        placed = move.promotion if move.promotion != EMPTY else move.piece
        key ^= _zob_piece(placed, move.to_sq)

    # Re-add castling rights after move
    for i, flag in enumerate(board.castling):
        if flag:
            key ^= ZOB_CASTLE[i]

    # Re-add ep
    if board.ep_square is not None:
        key ^= ZOB_EP[file_of(board.ep_square)]

    # Re-add side (now the other side)
    if board.side == -1:
        key ^= ZOB_SIDE

    board.zobrist_key = key

    # --- NNUE accumulator update ---
    # _accum_mailbox_snapshot was stored on the move object by the patched
    # make_move_v2 (set just before the underlying move was applied).
    snap = getattr(move, '_accum_mailbox_snap', None)
    if snap is not None and _nnue_weights is not None:
        _accum_apply_move(board, move, snap)


def unmake_move_v2(board: Board, move: Move) -> None:
    """unmake_move with incremental Zobrist update (recompute from scratch)."""
    # --- NNUE accumulator restore (must happen before board state is rolled back) ---
    if _nnue_accum is not None:
        _nnue_accum.pop()

    _orig_unmake_move(board, move)
    # Recompute from scratch after unmake — cheaper to be correct than clever
    board.zobrist_key = compute_zobrist(board)


# ------------------------------------------------------------------
# Transposition Table
# ------------------------------------------------------------------

TT_EXACT       = 0
TT_LOWER_BOUND = 1   # alpha-cutoff (fail-low): score is a lower bound
TT_UPPER_BOUND = 2   # beta-cutoff  (fail-high): score is an upper bound

# TT entry: (depth, score, flag, best_move_or_None)
_transposition_table: dict = {}
TT_MAX_ENTRIES = 1 << 20   # ~1M entries; clear when exceeded


def tt_lookup(key: int, depth: int, alpha: int, beta: int):
    """Look up TT entry; return (score, best_move) or (None, None) on miss."""
    entry = _transposition_table.get(key)
    if entry is None:
        return None, None
    tt_depth, tt_score, tt_flag, tt_move = entry
    if tt_depth >= depth:
        if tt_flag == TT_EXACT:
            return tt_score, tt_move
        if tt_flag == TT_LOWER_BOUND and tt_score >= beta:
            return tt_score, tt_move
        if tt_flag == TT_UPPER_BOUND and tt_score <= alpha:
            return tt_score, tt_move
    return None, tt_move   # score unusable but move hint is still valuable


def tt_store(key: int, depth: int, score: int, flag: int, move) -> None:
    """Store a result in the transposition table."""
    global _transposition_table
    if len(_transposition_table) >= TT_MAX_ENTRIES:
        _transposition_table = {}   # simple age-out: flush on overflow
    _transposition_table[key] = (depth, score, flag, move)


# ------------------------------------------------------------------
# MVV-LVA table  (Most Valuable Victim — Least Valuable Attacker)
# ------------------------------------------------------------------

_MVV_LVA_VALUE = {
    abs(wP): 1, abs(wN): 2, abs(wB): 3,
    abs(wR): 4, abs(wQ): 5, abs(wK): 6,
}

def mvv_lva(move: Move) -> int:
    """Return MVV-LVA score (higher = search first)."""
    victim   = _MVV_LVA_VALUE.get(abs(move.captured), 0)
    attacker = _MVV_LVA_VALUE.get(abs(move.piece), 1)
    return victim * 10 - attacker


# ------------------------------------------------------------------
# Killer moves  [ply][slot 0 or 1]
# ------------------------------------------------------------------

MAX_KILLERS_PLY = 64
_killers: List[List[Optional[Move]]] = [[None, None] for _ in range(MAX_KILLERS_PLY)]

# ------------------------------------------------------------------
# History Heuristic table [piece][to_sq]
# ------------------------------------------------------------------
_history_table: List[List[int]] = [[0]*120 for _ in range(13)]

def _store_killer(move: Move, ply: int) -> None:
    """Store a quiet move that caused a beta cutoff as a killer."""
    if ply >= MAX_KILLERS_PLY:
        return
    if _killers[ply][0] is None or str(_killers[ply][0]) != str(move):
        _killers[ply][1] = _killers[ply][0]
        _killers[ply][0] = move


def _is_killer(move: Move, ply: int) -> bool:
    """Return True if move matches either killer at this ply."""
    if ply >= MAX_KILLERS_PLY:
        return False
    return any(k is not None and str(k) == str(move) for k in _killers[ply])


# ------------------------------------------------------------------
# Move ordering
# ------------------------------------------------------------------

def order_moves(moves: List[Move], tt_move: Optional[Move],
                ply: int) -> List[Move]:
    """Order moves: TT move first, then captures (MVV-LVA), then killers, then quiet."""
    tt_key = str(tt_move) if tt_move else None

    tt_list:      List[Move] = []
    capture_list: List[Move] = []
    killer_list:  List[Move] = []
    quiet_list:   List[Move] = []

    for m in moves:
        key = str(m)
        if tt_key and key == tt_key:
            tt_list.append(m)
        elif m.captured != EMPTY or m.promotion != EMPTY:
            capture_list.append(m)
        elif _is_killer(m, ply):
            killer_list.append(m)
        else:
            quiet_list.append(m)

    capture_list.sort(key=mvv_lva, reverse=True)
    quiet_list.sort(key=lambda m: _history_table[abs(m.piece)][m.to_sq], reverse=True)
    
    # Randomize root quiet moves if history table is empty to ensure opening variety
    if ply == 0 and not any(_history_table[abs(m.piece)][m.to_sq] for m in quiet_list):
        random.shuffle(quiet_list)
        
    return tt_list + capture_list + killer_list + quiet_list


# ------------------------------------------------------------------
# Null Move
# ------------------------------------------------------------------

def make_null_move_v2(board: Board) -> Tuple[Optional[int], int]:
    """Make a null move (pass turn). Returns (old_ep, old_key)."""
    _init_zobrist(board)
    old_ep = board.ep_square
    old_key = board.zobrist_key

    # Update Zobrist
    if board.side == -1:
        board.zobrist_key ^= ZOB_SIDE
    if old_ep is not None:
        board.zobrist_key ^= ZOB_EP[file_of(old_ep)]
    
    board.side = -board.side
    if board.side == -1:
        board.zobrist_key ^= ZOB_SIDE
        
    board.ep_square = None
    return old_ep, old_key

def unmake_null_move_v2(board: Board, old_ep: Optional[int], old_key: int) -> None:
    board.side = -board.side
    board.ep_square = old_ep
    board.zobrist_key = old_key



# ------------------------------------------------------------------
# Node counter (shared across one search() call)
# ------------------------------------------------------------------

_nodes_searched: int = 0


# ------------------------------------------------------------------
# Quiescence search
# ------------------------------------------------------------------

def quiescence(board: Board, alpha: int, beta: int) -> int:
    """Search captures only to avoid horizon-effect mis-evaluations."""
    global _nodes_searched
    _nodes_searched += 1
    _init_zobrist(board)

    stand_pat = evaluate(board, quiescence=True) * board.side
    if stand_pat >= beta:
        return beta
    if stand_pat > alpha:
        alpha = stand_pat

    # Generate captures only
    pseudo = generate_moves(board)
    captures = [m for m in pseudo if m.captured != EMPTY or m.promotion != EMPTY]
    captures.sort(key=mvv_lva, reverse=True)
    
    side = board.side
    for move in captures:
        # Delta pruning
        captured_val = 0
        if move.captured != EMPTY:
            captured_val = abs(PIECE_VALUES.get(move.captured, 0))
        elif move.promotion != EMPTY:
            captured_val = 900
            
        if stand_pat + captured_val + 200 < alpha:
            continue

        make_move_v2(board, move)
        if is_in_check(board, side):
            unmake_move_v2(board, move)
            continue
        score = -quiescence(board, -beta, -alpha)
        unmake_move_v2(board, move)
        if score >= beta:
            return beta
        if score > alpha:
            alpha = score
    return alpha


# ------------------------------------------------------------------
# Alpha-beta search (negamax formulation)
# ------------------------------------------------------------------

def alphabeta(board: Board, depth: int, alpha: int, beta: int,
              ply: int = 0, allow_null: bool = True, tm: Optional['TimeManager'] = None) -> int:
    """Negamax alpha-beta with TT, move ordering, killers, quiescence, and advanced heuristics."""
    global _nodes_searched
    _nodes_searched += 1
    
    if tm is not None and (_nodes_searched & 2047) == 0:
        if tm.should_stop():
            return 0
            
    _init_zobrist(board)

    key = board.zobrist_key
    tt_score, tt_move = tt_lookup(key, depth, alpha, beta)
    if tt_score is not None:
        return tt_score

    if depth <= 0:
        return quiescence(board, alpha, beta)

    in_check = is_in_check(board, board.side)
    if in_check:
        depth += 1

    static_eval = evaluate(board) * board.side

    # --- Null Move Pruning ---
    if depth >= 3 and allow_null and not in_check:
        has_piece = False
        for r in range(1, 9):
            for f in range(8):
                p = board.mailbox[sq(r, f)]
                if p != EMPTY and p != OFF_BOARD and (p * board.side) > 0:
                    if abs(p) != abs(wP) and abs(p) != abs(wK):
                        has_piece = True
                        break
            if has_piece:
                break
                
        if has_piece:
            old_ep, old_key = make_null_move_v2(board)
            null_score = -alphabeta(board, depth - 1 - 2, -beta, -beta + 1, ply + 1, False, tm)
            unmake_null_move_v2(board, old_ep, old_key)
            if tm and tm.should_stop():
                return 0
            if null_score >= beta:
                return beta

    # --- Futility Pruning ---
    futility = False
    if depth <= 2 and not in_check:
        margin = 100 if depth == 1 else 300
        if static_eval + margin < alpha:
            futility = True

    pseudo = generate_moves(board)
    side   = board.side
    legal_found = False
    best_move_so_far: Optional[Move] = None
    original_alpha = alpha

    ordered = order_moves(pseudo, tt_move, ply)
    moves_searched = 0

    for move in ordered:
        is_quiet = (move.captured == EMPTY and move.promotion == EMPTY)
        
        if futility and is_quiet and not is_in_check(board, side):
            continue

        make_move_v2(board, move)
        if is_in_check(board, side):
            unmake_move_v2(board, move)
            continue
            
        legal_found = True
        moves_searched += 1

        # --- Late Move Reductions (LMR) ---
        reduction = 0
        if depth >= 3 and moves_searched >= 4 and is_quiet and not in_check:
            reduction = 1
            if moves_searched >= 8:
                reduction = 2

        if reduction > 0:
            score = -alphabeta(board, depth - 1 - reduction, -beta, -alpha, ply + 1, True, tm)
            if score > alpha:
                score = -alphabeta(board, depth - 1, -beta, -alpha, ply + 1, True, tm)
        else:
            score = -alphabeta(board, depth - 1, -beta, -alpha, ply + 1, True, tm)
            
        unmake_move_v2(board, move)

        if tm and tm.should_stop():
            return 0

        if score > alpha:
            alpha = score
            best_move_so_far = move
            
        if alpha >= beta:
            if is_quiet:
                _store_killer(move, ply)
                _history_table[abs(move.piece)][move.to_sq] += depth * depth
            tt_store(key, depth, beta, TT_LOWER_BOUND, move)
            return beta

    if not legal_found:
        if in_check:
            return -(INF - ply)
        return 0

    flag = TT_EXACT if alpha > original_alpha else TT_UPPER_BOUND
    tt_store(key, depth, alpha, flag, best_move_so_far)
    return alpha


# ------------------------------------------------------------------
# Iterative deepening
# ------------------------------------------------------------------

def iterative_deepening(board: Board, max_depth: int, tm: Optional['TimeManager'] = None) -> Optional[Move]:
    """Search from depth 1 up to max_depth; return best move found."""
    global _nodes_searched, _killers

    # Check opening book
    fen_piece_part = board.to_fen().split()[0]
    if fen_piece_part in OPENING_BOOK:
        moves_list = OPENING_BOOK[fen_piece_part]
        book_move_str = random.choice(moves_list)
        for m in legal_moves(board):
            if str(m) == book_move_str:
                print(f"  --- book move: {book_move_str} ---")
                return m

    # Reset per-search state
    _nodes_searched = 0
    _killers = [[None, None] for _ in range(MAX_KILLERS_PLY)]
    _init_zobrist(board)

    side = board.side
    best_move: Optional[Move] = None
    prev_score = 0

    for depth in range(1, max_depth + 1):
        if tm and tm.should_stop():
            break
            
        depth_nodes_start = _nodes_searched
        t0 = time.time()

        if depth >= 3:
            alpha = prev_score - 50
            beta  = prev_score + 50
        else:
            alpha = -INF
            beta  = INF

        while True:
            orig_alpha = alpha
            orig_beta  = beta
            pseudo  = generate_moves(board)
            ordered = order_moves(pseudo, best_move, 0)

            depth_best: Optional[Move] = None
            score = -INF
            
            for move in ordered:
                make_move_v2(board, move)
                if is_in_check(board, side):
                    unmake_move_v2(board, move)
                    continue
                
                val = -alphabeta(board, depth - 1, -beta, -alpha, 1, True, tm)
                unmake_move_v2(board, move)
                
                if tm and tm.should_stop():
                    break
                    
                if val > score:
                    score = val
                    depth_best = move
                    if score > alpha:
                        alpha = score

            if tm and tm.should_stop():
                break

            # Aspiration window bounds check
            if score <= orig_alpha and orig_alpha > -INF:
                alpha = -INF
                continue
            elif score >= orig_beta and orig_beta < INF:
                beta = INF
                continue
            
            if depth_best is not None:
                best_move = depth_best
                prev_score = score
            break

        if tm and tm.should_stop():
            break

        dt    = time.time() - t0
        nodes = _nodes_searched - depth_nodes_start
        nps   = int(nodes / dt) if dt > 0 else 0
        score_display = prev_score if side == 1 else -prev_score
        print(f"  depth {depth:2d} | move {str(best_move):6s} | "
              f"score {score_display:+6d}cp | "
              f"nodes {nodes:>8,d} | {dt:.2f}s | {nps:,} n/s")

    total_nodes = _nodes_searched
    print(f"  --- total nodes: {total_nodes:,} ---")
    return best_move


# // PHASE 7B: Post-game analysis helpers

def get_pv(board: Board, max_len: int = 8) -> list:
    """Reconstruct the principal variation from the TT for the current position."""
    global _transposition_table
    pv = []
    visited_keys = set()
    b = board.copy()
    _init_zobrist(b)

    for _ in range(max_len):
        key = b.zobrist_key
        if key in visited_keys:
            break
        visited_keys.add(key)
        entry = _transposition_table.get(key)
        if entry is None:
            break
        _, _, flag, tt_move = entry
        if tt_move is None:
            break
        # Validate move is still legal
        legal = legal_moves(b)
        matched = None
        for m in legal:
            if (m.from_sq == tt_move.from_sq and m.to_sq == tt_move.to_sq and
                    m.promotion == tt_move.promotion):
                matched = m
                break
        if matched is None:
            break
        pv.append(matched)
        make_move_v2(b, matched)
    return pv


def analyse_position(board: Board, max_depth: int = 16, time_limit: float = 2.0) -> list:
    """
    // PHASE 7B: Run a multi-pv analysis of the given position.
    Returns a list of up to 3 dicts, each with:
      {'move': Move, 'score': int, 'pv': [Move, ...]}
    Uses iterative exclusion — search once, record best, exclude it, repeat.
    """
    global _nodes_searched, _killers, _transposition_table, _history_table

    results = []
    excluded: list = []

    for _ in range(3):
        # Save and clear TT + killers for a fresh search
        _nodes_searched = 0
        _killers = [[None, None] for _ in range(MAX_KILLERS_PLY)]
        _history_table = [[0] * 120 for _ in range(13)]
        _transposition_table.clear()

        stop_ev = threading.Event()
        tm = TimeManager(time_limit / 3, stop_ev)

        best_move = None
        best_score = -INF
        _init_zobrist(board)
        prev_score = 0

        side = board.side

        for depth in range(1, max_depth + 1):
            if tm.should_stop():
                break

            if depth >= 3:
                alpha = prev_score - 50
                beta  = prev_score + 50
            else:
                alpha = -INF
                beta  = INF

            while True:
                orig_alpha = alpha
                orig_beta  = beta
                pseudo  = generate_moves(board)
                ordered = order_moves(pseudo, best_move, 0)

                depth_best: Optional[Move] = None
                score = -INF

                for move in ordered:
                    # Skip excluded moves (already found as best)
                    if any(move.from_sq == e.from_sq and move.to_sq == e.to_sq
                           and move.promotion == e.promotion for e in excluded):
                        continue

                    make_move_v2(board, move)
                    if is_in_check(board, side):
                        unmake_move_v2(board, move)
                        continue

                    val = -alphabeta(board, depth - 1, -beta, -alpha, 1, True, tm)
                    unmake_move_v2(board, move)

                    if tm.should_stop():
                        break

                    if val > score:
                        score = val
                        depth_best = move
                        if score > alpha:
                            alpha = score

                if tm.should_stop():
                    break

                if score <= orig_alpha and orig_alpha > -INF:
                    alpha = -INF
                    continue
                elif score >= orig_beta and orig_beta < INF:
                    beta = INF
                    continue

                if depth_best is not None:
                    best_move  = depth_best
                    best_score = score
                    prev_score = score
                break

        if best_move is None:
            break

        # Collect PV starting from this best move
        make_move_v2(board, best_move)
        pv_tail = get_pv(board, 5)
        unmake_move_v2(board, best_move)

        # Score from White's perspective
        score_white = best_score if side == 1 else -best_score

        results.append({
            "move": best_move,
            "score": score_white,
            "pv": [best_move] + pv_tail
        })
        excluded.append(best_move)

    return results


# ============================================================
# === GAME LOOP ===
# ============================================================

ENGINE_DEPTH = 5   # Default engine search depth (iterative deepening max depth)


def parse_human_move(move_str: str, board: Board) -> Optional[Move]:
    """Parse a human move in 'e2e4' or 'e7e8q' format and validate it."""
    move_str = move_str.strip().lower()
    if len(move_str) not in (4, 5):
        return None
    try:
        from_s = square_from_name(move_str[0:2])
        to_s   = square_from_name(move_str[2:4])
    except (ValueError, IndexError):
        return None

    promo_piece = EMPTY
    if len(move_str) == 5:
        promo_map = {'q': wQ, 'r': wR, 'b': wB, 'n': wN}
        p = promo_map.get(move_str[4])
        if p is None:
            return None
        promo_piece = p if board.side == 1 else -p

    # Match against legal moves
    for move in legal_moves(board):
        if move.from_sq == from_s and move.to_sq == to_s:
            if promo_piece == EMPTY or move.promotion == promo_piece:
                return move

    return None


def announce_result(board: Board) -> Optional[str]:
    """Check for terminal game states and return result string or None."""
    moves = legal_moves(board)
    if not moves:
        if is_in_check(board, board.side):
            winner = "Black" if board.side == 1 else "White"
            return f"Checkmate! {winner} wins! 🎉"
        else:
            return "Stalemate! It's a draw! 🤝"
    if board.halfmove_clock >= 100:
        return "Draw by 50-move rule! 🤝"
    return None


# ------------------------------------------------------------------
# Opening Book
# ------------------------------------------------------------------

OPENING_BOOK = {
    # Starting position
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR": ["e2e4", "d2d4", "g1f3", "c2c4"],
    # e4
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR": ["e7e5", "c7c5", "e7e6", "c7c6"],
    # d4
    "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR": ["d7d5", "g8f6", "e7e6"],
    # Nf3
    "rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R": ["d7d5", "g8f6", "c7c5"],
}

# ------------------------------------------------------------------
# Time Management
# ------------------------------------------------------------------

class TimeManager:
    def __init__(self, time_limit: float, stop_event: threading.Event):
        self.start_time = time.time()
        self.time_limit = time_limit
        self.stop_event = stop_event
        
    def should_stop(self) -> bool:
        if self.stop_event.is_set():
            return True
        if self.time_limit > 0 and (time.time() - self.start_time) >= self.time_limit:
            return True
        return False

# ------------------------------------------------------------------
# UCI Protocol
# ------------------------------------------------------------------

def uci_loop() -> None:
    """Implement the Universal Chess Interface (UCI) protocol."""
    board = Board()
    board.parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    
    search_thread = None
    stop_event = threading.Event()
    
    def search_worker(tm: TimeManager, max_depth: int):
        move = search(board, max_depth, tm)
        if move:
            print(f"bestmove {move}", flush=True)
        else:
            print("bestmove 0000", flush=True)

    while True:
        try:
            line = sys.stdin.readline()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            break
            
        line = line.strip()
        if not line:
            continue
            
        tokens = line.split()
        cmd = tokens[0]
        
        if cmd == "uci":
            print("id name YourFish 1.0", flush=True)
            print("id author You", flush=True)
            print("uciok", flush=True)
        elif cmd == "isready":
            print("readyok", flush=True)
        elif cmd == "ucinewgame":
            pass # TT could be cleared here
        elif cmd == "position":
            if len(tokens) > 1:
                moves_idx = 1
                if tokens[1] == "startpos":
                    board.parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
                    moves_idx = 2
                elif tokens[1] == "fen":
                    fen = " ".join(tokens[2:8])
                    board.parse_fen(fen)
                    moves_idx = 8
                    
                if len(tokens) > moves_idx and tokens[moves_idx] == "moves":
                    for m_str in tokens[moves_idx + 1:]:
                        for legal in legal_moves(board):
                            if str(legal) == m_str:
                                make_move(board, legal)
                                break
        elif cmd == "go":
            if search_thread and search_thread.is_alive():
                continue
                
            stop_event.clear()
            wtime = btime = winc = binc = 0
            movetime = 0
            depth = 64
            
            i = 1
            while i < len(tokens):
                if tokens[i] == "wtime": wtime = int(tokens[i+1]); i+=2
                elif tokens[i] == "btime": btime = int(tokens[i+1]); i+=2
                elif tokens[i] == "winc": winc = int(tokens[i+1]); i+=2
                elif tokens[i] == "binc": binc = int(tokens[i+1]); i+=2
                elif tokens[i] == "movetime": movetime = int(tokens[i+1]); i+=2
                elif tokens[i] == "depth": depth = int(tokens[i+1]); i+=2
                else: i+=1
                
            time_limit = 0.0
            if movetime > 0:
                time_limit = movetime / 1000.0
            else:
                if board.side == 1 and wtime > 0:
                    time_limit = (wtime / 30.0 + winc) / 1000.0
                elif board.side == -1 and btime > 0:
                    time_limit = (btime / 30.0 + binc) / 1000.0
                    
            if time_limit > 0:
                time_limit -= 0.05
                if time_limit < 0.01:
                    time_limit = 0.01
                    
            tm = TimeManager(time_limit, stop_event)
            search_thread = threading.Thread(target=search_worker, args=(tm, depth))
            search_thread.start()
            
        elif cmd == "stop":
            stop_event.set()
            if search_thread:
                search_thread.join()
        elif cmd == "quit":
            stop_event.set()
            if search_thread:
                search_thread.join()
            break


def print_banner() -> None:
    """Print the YourFish welcome banner."""
    print()
    print("=" * 48)
    print("   YourFish Chess Engine — Pure Python")
    print("   You play White | Engine plays Black")
    print("   Moves: e2e4  | Promotions: e7e8q")
    print("   Commands: 'quit'  'fen'")
    print("=" * 48)
    print()


def main() -> None:
    """Main terminal game loop: human (White) vs YourFish (Black).

    Optional CLI flags:
        --nnue <weights.npy>   Load NNUE weights and use neural network evaluation.
    """
    # --- Parse CLI flags ---
    args = sys.argv[1:]
    nnue_path: Optional[str] = None
    filtered_args: List[str] = []
    i = 0
    while i < len(args):
        if args[i] == "--nnue" and i + 1 < len(args):
            nnue_path = args[i + 1]
            i += 2
        else:
            filtered_args.append(args[i])
            i += 1

    print_banner()

    # --- Load NNUE weights if requested ---
    if nnue_path is not None:
        if not _NUMPY_AVAILABLE:
            print("  [NNUE] WARNING: numpy not installed — falling back to handcrafted eval.")
        else:
            try:
                load_nnue(nnue_path)
                print(f"  [NNUE] Neural network evaluation ACTIVE ({nnue_path})")
            except Exception as exc:
                print(f"  [NNUE] Failed to load weights: {exc}")
                print("  [NNUE] Falling back to handcrafted evaluation.")
    else:
        print("  [Eval] Using handcrafted evaluation (no --nnue flag).")

    board = Board()
    # Start from standard position
    board.parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")

    # Initialise NNUE accumulator for the starting position
    init_nnue_for_board(board)

    while True:
        board.display()
        side_name = "White" if board.side == 1 else "Black"
        print(f"  Move {board.fullmove_number} — {side_name} to move")
        print(f"  FEN: {board.to_fen()}")
        print()

        # Check terminal conditions before this side moves
        result = announce_result(board)
        if result:
            print(f"\n  *** {result} ***\n")
            break

        if board.side == 1:
            # ---- Human turn (White) ----
            while True:
                try:
                    raw = input("  Your move: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\n  Goodbye!")
                    sys.exit(0)

                if raw.lower() in ('quit', 'exit', 'q'):
                    print("  Goodbye!")
                    sys.exit(0)
                if raw.lower() == 'fen':
                    print(f"  FEN: {board.to_fen()}")
                    continue

                move = parse_human_move(raw, board)
                if move is None:
                    print("  ✗ Illegal move — try again (format: e2e4)")
                    continue
                # Use make_move_v2 so the NNUE accumulator stays updated
                make_move_v2(board, move)
                print(f"  ✓ You played: {move}")
                break

        else:
            # ---- Engine turn (Black) ----
            nnue_active = _nnue_weights is not None
            eval_tag = "NNUE" if nnue_active else "HCE"
            print(f"  🤖 YourFish is thinking (depth {ENGINE_DEPTH}, eval={eval_tag})…")
            t0   = time.time()
            move = search(board, ENGINE_DEPTH)
            dt   = time.time() - t0

            if move is None:
                # Should have been caught by announce_result above
                break

            make_move_v2(board, move)
            print(f"  🤖 Engine played: {move}  ({dt:.2f}s)")

    print("  Thanks for playing YourFish! ♟")


if __name__ == "__main__":
    _cli_args = sys.argv[1:]
    if _cli_args and _cli_args[0] == "uci":
        uci_loop()
    else:
        main()
