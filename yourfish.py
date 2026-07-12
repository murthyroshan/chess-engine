"""
YourFish — A chess engine written from scratch in pure Python.
No external chess libraries. Only the Python standard library.

Key change from the original:
  SearchState class replaces module-level mutable globals for the transposition
  table, killer-move table, history-heuristic table and node counter.  Every
  search entry point (search / iterative_deepening / analyse_position) accepts
  an optional `state` parameter.  Two independent callers — e.g. the live game
  thread and the background analysis thread — each hold their own SearchState
  and never share one, eliminating the shared-mutable-state race condition that
  was the root cause of intermittent crashes and search-quality cross-contamination.
"""

import sys
import io
import time
import threading
import random
from typing import List, Optional, Tuple, Dict
try:
    import numpy as np
    _NUMPY_AVAILABLE = True
except ImportError:
    _NUMPY_AVAILABLE = False

def _configure_utf8_stdout() -> None:
    """Wrap stdout/stderr as UTF-8 for clean Unicode board output.

    Called from the program entry points (main / uci_loop) only — never at
    import time, so importing this module has no side effects on the host's
    streams (which previously broke test runners that capture stdout).
    """
    if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
        try:
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace', line_buffering=True)
            sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace', line_buffering=True)
        except AttributeError:
            pass

# ============================================================
# BOARD
# ============================================================

EMPTY = 0
wP, wN, wB, wR, wQ, wK = 1, 2, 3, 4, 5, 6
bP, bN, bB, bR, bQ, bK = -1, -2, -3, -4, -5, -6
OFF_BOARD = 99

def sq(rank: int, file: int) -> int:
    return (10 - rank) * 10 + file + 1

def rank_of(square: int) -> int:
    return 10 - (square // 10)

def file_of(square: int) -> int:
    return (square % 10) - 1

def square_name(square: int) -> str:
    return "abcdefgh"[file_of(square)] + str(rank_of(square))

def square_from_name(name: str) -> int:
    return sq(int(name[1]), ord(name[0]) - ord('a'))

def _build_initial_board() -> List[int]:
    board = [OFF_BOARD] * 120
    for r in range(1, 9):
        for f in range(8):
            board[sq(r, f)] = EMPTY
    for f, p in enumerate([wR,wN,wB,wQ,wK,wB,wN,wR]):
        board[sq(1, f)] = p; board[sq(2, f)] = wP
    for f, p in enumerate([bR,bN,bB,bQ,bK,bB,bN,bR]):
        board[sq(8, f)] = p; board[sq(7, f)] = bP
    return board

PIECE_SYMBOLS = {
    wP:'P',wN:'N',wB:'B',wR:'R',wQ:'Q',wK:'K',
    bP:'p',bN:'n',bB:'b',bR:'r',bQ:'q',bK:'k',EMPTY:'.',
}
FEN_PIECE_MAP = {v:k for k,v in PIECE_SYMBOLS.items() if k != EMPTY}
FEN_PIECE_MAP.pop('.', None)


class Board:
    def __init__(self):
        self.mailbox: List[int] = _build_initial_board()
        self.side: int = 1
        self.castling: List[bool] = [True, True, True, True]
        self.ep_square: Optional[int] = None
        self.halfmove_clock: int = 0
        self.fullmove_number: int = 1

    def parse_fen(self, fen: str) -> None:
        parts = fen.strip().split()
        if len(parts) < 4:
            raise ValueError(f"Invalid FEN: {fen}")
        piece_part, side_part, castle_part, ep_part = parts[0],parts[1],parts[2],parts[3]
        halfmove = int(parts[4]) if len(parts) > 4 else 0
        fullmove = int(parts[5]) if len(parts) > 5 else 1
        self.mailbox = [OFF_BOARD] * 120
        for r in range(1,9):
            for f in range(8): self.mailbox[sq(r,f)] = EMPTY
        rank = 8; file_idx = 0
        for ch in piece_part:
            if ch == '/': rank -= 1; file_idx = 0
            elif ch.isdigit(): file_idx += int(ch)
            else: self.mailbox[sq(rank,file_idx)] = FEN_PIECE_MAP[ch]; file_idx += 1
        self.side = 1 if side_part == 'w' else -1
        self.castling = ['K' in castle_part,'Q' in castle_part,'k' in castle_part,'q' in castle_part]
        self.ep_square = None if ep_part == '-' else square_from_name(ep_part)
        self.halfmove_clock = halfmove
        self.fullmove_number = fullmove

    def to_fen(self) -> str:
        rows = []
        for rank in range(8,0,-1):
            row_str = ""; empty_count = 0
            for f in range(8):
                p = self.mailbox[sq(rank,f)]
                if p == EMPTY: empty_count += 1
                else:
                    if empty_count: row_str += str(empty_count); empty_count = 0
                    row_str += PIECE_SYMBOLS[p]
            if empty_count: row_str += str(empty_count)
            rows.append(row_str)
        castle_str = "".join(f for i,f in enumerate(['K','Q','k','q']) if self.castling[i]) or '-'
        ep_part = square_name(self.ep_square) if self.ep_square is not None else '-'
        return f"{'/'.join(rows)} {'w' if self.side==1 else 'b'} {castle_str} {ep_part} {self.halfmove_clock} {self.fullmove_number}"

    def display(self) -> None:
        SYM = {wP:'\u2659',wN:'\u2658',wB:'\u2657',wR:'\u2656',wQ:'\u2655',wK:'\u2654',
               bP:'\u265f',bN:'\u265e',bB:'\u265d',bR:'\u265c',bQ:'\u265b',bK:'\u265a',EMPTY:'\u00b7'}
        print()
        print('  \u250c'+'\u2500'*17+'\u2510')
        for rank in range(8,0,-1):
            row = [SYM.get(self.mailbox[sq(rank,f)],'?') for f in range(8)]
            print(f"{rank} \u2502 {' '.join(row)} \u2502")
        print('  \u2514'+'\u2500'*17+'\u2518')
        print("    a b c d e f g h\n")

    def copy(self) -> 'Board':
        b = Board.__new__(Board)
        b.mailbox = self.mailbox[:]
        b.side = self.side
        b.castling = self.castling[:]
        b.ep_square = self.ep_square
        b.halfmove_clock = self.halfmove_clock
        b.fullmove_number = self.fullmove_number
        return b


# ============================================================
# MOVES
# ============================================================

class Move:
    __slots__ = ('from_sq','to_sq','piece','captured','promotion','is_castling',
                 'is_en_passant','_prev_castling','_prev_ep','_prev_halfmove')
    def __init__(self, from_sq,to_sq,piece,captured=EMPTY,promotion=EMPTY,
                 is_castling=False,is_en_passant=False):
        self.from_sq=from_sq; self.to_sq=to_sq; self.piece=piece
        self.captured=captured; self.promotion=promotion
        self.is_castling=is_castling; self.is_en_passant=is_en_passant
        self._prev_castling=None; self._prev_ep=None; self._prev_halfmove=0
    def __repr__(self):
        promo=PIECE_SYMBOLS.get(self.promotion,'') if self.promotion else ''
        return square_name(self.from_sq)+square_name(self.to_sq)+promo.lower()


def make_move(board: Board, move: Move) -> None:
    move._prev_castling=board.castling[:]
    move._prev_ep=board.ep_square
    move._prev_halfmove=board.halfmove_clock
    piece=move.piece; from_s=move.from_sq; to_s=move.to_sq; captured=move.captured
    if abs(piece)==abs(wP) or captured!=EMPTY: board.halfmove_clock=0
    else: board.halfmove_clock+=1
    board.ep_square=None
    if move.is_castling:
        board.mailbox[to_s]=piece; board.mailbox[from_s]=EMPTY
        if piece==wK:
            if to_s>from_s: board.mailbox[sq(1,5)]=wR; board.mailbox[sq(1,7)]=EMPTY
            else:            board.mailbox[sq(1,3)]=wR; board.mailbox[sq(1,0)]=EMPTY
            board.castling[0]=False; board.castling[1]=False
        else:
            if to_s>from_s: board.mailbox[sq(8,5)]=bR; board.mailbox[sq(8,7)]=EMPTY
            else:            board.mailbox[sq(8,3)]=bR; board.mailbox[sq(8,0)]=EMPTY
            board.castling[2]=False; board.castling[3]=False
    elif move.is_en_passant:
        board.mailbox[to_s]=piece; board.mailbox[from_s]=EMPTY
        board.mailbox[sq(rank_of(from_s),file_of(to_s))]=EMPTY
    else:
        dest_piece=move.promotion if move.promotion!=EMPTY else piece
        board.mailbox[to_s]=dest_piece; board.mailbox[from_s]=EMPTY
        if abs(piece)==abs(wP) and abs(rank_of(to_s)-rank_of(from_s))==2:
            board.ep_square=sq((rank_of(from_s)+rank_of(to_s))//2,file_of(from_s))
        _update_castling_rights(board,from_s,to_s,piece,captured)
    if board.side==-1: board.fullmove_number+=1
    board.side=-board.side


def _update_castling_rights(board,from_s,to_s,piece,captured):
    if piece==wK: board.castling[0]=False; board.castling[1]=False
    elif piece==bK: board.castling[2]=False; board.castling[3]=False
    if from_s==sq(1,7): board.castling[0]=False
    if from_s==sq(1,0): board.castling[1]=False
    if from_s==sq(8,7): board.castling[2]=False
    if from_s==sq(8,0): board.castling[3]=False
    if to_s==sq(1,7): board.castling[0]=False
    if to_s==sq(1,0): board.castling[1]=False
    if to_s==sq(8,7): board.castling[2]=False
    if to_s==sq(8,0): board.castling[3]=False


def unmake_move(board: Board, move: Move) -> None:
    board.castling=move._prev_castling[:]
    board.ep_square=move._prev_ep
    board.halfmove_clock=move._prev_halfmove
    board.side=-board.side
    if board.side==-1: board.fullmove_number-=1
    piece=move.piece; from_s=move.from_sq; to_s=move.to_sq
    if move.is_castling:
        board.mailbox[from_s]=piece; board.mailbox[to_s]=EMPTY
        if piece==wK:
            if to_s>from_s: board.mailbox[sq(1,7)]=wR; board.mailbox[sq(1,5)]=EMPTY
            else:            board.mailbox[sq(1,0)]=wR; board.mailbox[sq(1,3)]=EMPTY
        else:
            if to_s>from_s: board.mailbox[sq(8,7)]=bR; board.mailbox[sq(8,5)]=EMPTY
            else:            board.mailbox[sq(8,0)]=bR; board.mailbox[sq(8,3)]=EMPTY
    elif move.is_en_passant:
        board.mailbox[from_s]=piece; board.mailbox[to_s]=EMPTY
        board.mailbox[sq(rank_of(from_s),file_of(to_s))]=-piece
    else:
        board.mailbox[from_s]=piece; board.mailbox[to_s]=move.captured


BISHOP_DIRS=(-11,-9,9,11)
ROOK_DIRS=(-10,-1,1,10)
QUEEN_DIRS=(-11,-10,-9,-1,1,9,10,11)
KNIGHT_DIRS=(-21,-19,-12,-8,8,12,19,21)
KING_DIRS=(-11,-10,-9,-1,1,9,10,11)


def generate_moves(board: Board) -> List[Move]:
    moves: List[Move]=[]
    side=board.side; mb=board.mailbox
    for square in range(20,100):
        piece=mb[square]
        if piece==OFF_BOARD or piece==EMPTY: continue
        if (piece>0)!=(side>0): continue
        ap=abs(piece)
        if ap==abs(wP): _gen_pawn_moves(board,square,piece,moves)
        elif ap==abs(wN): _gen_knight_moves(board,square,piece,moves)
        elif ap==abs(wB): _gen_sliding_moves(board,square,piece,BISHOP_DIRS,moves)
        elif ap==abs(wR): _gen_sliding_moves(board,square,piece,ROOK_DIRS,moves)
        elif ap==abs(wQ): _gen_sliding_moves(board,square,piece,QUEEN_DIRS,moves)
        elif ap==abs(wK): _gen_king_moves(board,square,piece,moves)
    return moves


def _gen_pawn_moves(board,square,piece,moves):
    mb=board.mailbox
    direction=-10 if piece==wP else 10
    start_rank=2 if piece==wP else 7
    promote_rank=8 if piece==wP else 1
    cap_dirs=[direction-1,direction+1]
    rank=rank_of(square)
    target=square+direction
    if mb[target]==EMPTY:
        if rank_of(target)==promote_rank:
            for promo in ([wQ,wR,wB,wN] if piece==wP else [bQ,bR,bB,bN]):
                moves.append(Move(square,target,piece,promotion=promo))
        else:
            moves.append(Move(square,target,piece))
            if rank==start_rank:
                t2=square+2*direction
                if mb[t2]==EMPTY: moves.append(Move(square,t2,piece))
    for cap_dir in cap_dirs:
        cap_sq=square+cap_dir; dest=mb[cap_sq]
        if dest==OFF_BOARD: continue
        if dest!=EMPTY and (dest>0)!=(piece>0):
            if rank_of(cap_sq)==promote_rank:
                for promo in ([wQ,wR,wB,wN] if piece==wP else [bQ,bR,bB,bN]):
                    moves.append(Move(square,cap_sq,piece,captured=dest,promotion=promo))
            else: moves.append(Move(square,cap_sq,piece,captured=dest))
        elif cap_sq==board.ep_square:
            moves.append(Move(square,cap_sq,piece,captured=(-piece),is_en_passant=True))


def _gen_knight_moves(board,square,piece,moves):
    mb=board.mailbox
    for d in KNIGHT_DIRS:
        target=square+d; dest=mb[target]
        if dest==OFF_BOARD: continue
        if dest==EMPTY: moves.append(Move(square,target,piece))
        elif (dest>0)!=(piece>0): moves.append(Move(square,target,piece,captured=dest))


def _gen_sliding_moves(board,square,piece,directions,moves):
    mb=board.mailbox
    for d in directions:
        target=square+d
        while True:
            dest=mb[target]
            if dest==OFF_BOARD: break
            if dest==EMPTY: moves.append(Move(square,target,piece)); target+=d
            elif (dest>0)!=(piece>0): moves.append(Move(square,target,piece,captured=dest)); break
            else: break


def _gen_king_moves(board,square,piece,moves):
    mb=board.mailbox
    for d in KING_DIRS:
        target=square+d; dest=mb[target]
        if dest==OFF_BOARD: continue
        if dest==EMPTY: moves.append(Move(square,target,piece))
        elif (dest>0)!=(piece>0): moves.append(Move(square,target,piece,captured=dest))
    if piece==wK and square==sq(1,4):
        if (board.castling[0] and mb[sq(1,5)]==EMPTY and mb[sq(1,6)]==EMPTY and
            not is_square_attacked(board,sq(1,4),-1) and not is_square_attacked(board,sq(1,5),-1) and not is_square_attacked(board,sq(1,6),-1)):
            moves.append(Move(sq(1,4),sq(1,6),piece,is_castling=True))
        if (board.castling[1] and mb[sq(1,3)]==EMPTY and mb[sq(1,2)]==EMPTY and mb[sq(1,1)]==EMPTY and
            not is_square_attacked(board,sq(1,4),-1) and not is_square_attacked(board,sq(1,3),-1) and not is_square_attacked(board,sq(1,2),-1)):
            moves.append(Move(sq(1,4),sq(1,2),piece,is_castling=True))
    elif piece==bK and square==sq(8,4):
        if (board.castling[2] and mb[sq(8,5)]==EMPTY and mb[sq(8,6)]==EMPTY and
            not is_square_attacked(board,sq(8,4),1) and not is_square_attacked(board,sq(8,5),1) and not is_square_attacked(board,sq(8,6),1)):
            moves.append(Move(sq(8,4),sq(8,6),piece,is_castling=True))
        if (board.castling[3] and mb[sq(8,3)]==EMPTY and mb[sq(8,2)]==EMPTY and mb[sq(8,1)]==EMPTY and
            not is_square_attacked(board,sq(8,4),1) and not is_square_attacked(board,sq(8,3),1) and not is_square_attacked(board,sq(8,2),1)):
            moves.append(Move(sq(8,4),sq(8,2),piece,is_castling=True))


def is_square_attacked(board: Board, square: int, by_side: int) -> bool:
    mb=board.mailbox
    pawn=wP if by_side==1 else bP
    for d in ((9,11) if by_side==1 else (-9,-11)):
        if mb[square+d]==pawn: return True
    knight=wN if by_side==1 else bN
    for d in KNIGHT_DIRS:
        if mb[square+d]==knight: return True
    bishop=wB if by_side==1 else bB; queen=wQ if by_side==1 else bQ
    for d in BISHOP_DIRS:
        target=square+d
        while True:
            dest=mb[target]
            if dest==OFF_BOARD or (dest!=EMPTY and dest!=bishop and dest!=queen): break
            if dest==bishop or dest==queen: return True
            target+=d
    rook=wR if by_side==1 else bR
    for d in ROOK_DIRS:
        target=square+d
        while True:
            dest=mb[target]
            if dest==OFF_BOARD or (dest!=EMPTY and dest!=rook and dest!=queen): break
            if dest==rook or dest==queen: return True
            target+=d
    king=wK if by_side==1 else bK
    for d in KING_DIRS:
        if mb[square+d]==king: return True
    return False


def is_in_check(board: Board, color: int) -> bool:
    king_piece=wK if color==1 else bK
    for s in range(20,100):
        if board.mailbox[s]==king_piece:
            return is_square_attacked(board,s,-color)
    return False  # no king on the board is not "in check"


def legal_moves(board: Board) -> List[Move]:
    pseudo=generate_moves(board); legal=[]; side=board.side
    for move in pseudo:
        make_move(board,move)
        if not is_in_check(board,side): legal.append(move)
        unmake_move(board,move)
    return legal


# ============================================================
# EVALUATION
# ============================================================

PIECE_VALUES = {
    wP:100,wN:320,wB:330,wR:500,wQ:900,wK:20000,
    bP:-100,bN:-320,bB:-330,bR:-500,bQ:-900,bK:-20000,
    EMPTY:0,OFF_BOARD:0
}

_MG_PAWN=[0,0,0,0,0,0,0,0,50,50,50,50,50,50,50,50,10,10,20,30,30,20,10,10,5,5,10,25,25,10,5,5,0,0,0,20,20,0,0,0,5,-5,-10,0,0,-10,-5,5,5,10,10,-20,-20,10,10,5,0,0,0,0,0,0,0,0]
_EG_PAWN=[0,0,0,0,0,0,0,0,80,80,80,80,80,80,80,80,50,50,50,50,50,50,50,50,30,30,30,30,30,30,30,30,20,20,20,20,20,20,20,20,10,10,10,10,10,10,10,10,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
_MG_KNIGHT=[-50,-40,-30,-30,-30,-30,-40,-50,-40,-20,0,0,0,0,-20,-40,-30,0,10,15,15,10,0,-30,-30,5,15,20,20,15,5,-30,-30,0,15,20,20,15,0,-30,-30,5,10,15,15,10,5,-30,-40,-20,0,5,5,0,-20,-40,-50,-40,-30,-30,-30,-30,-40,-50]
_EG_KNIGHT=_MG_KNIGHT[:]
_MG_BISHOP=[-20,-10,-10,-10,-10,-10,-10,-20,-10,0,0,0,0,0,0,-10,-10,0,5,10,10,5,0,-10,-10,5,5,10,10,5,5,-10,-10,0,10,10,10,10,0,-10,-10,10,10,10,10,10,10,-10,-10,5,0,0,0,0,5,-10,-20,-10,-10,-10,-10,-10,-10,-20]
_EG_BISHOP=_MG_BISHOP[:]
_MG_ROOK=[0,0,0,0,0,0,0,0,5,10,10,10,10,10,10,5,-5,0,0,0,0,0,0,-5,-5,0,0,0,0,0,0,-5,-5,0,0,0,0,0,0,-5,-5,0,0,0,0,0,0,-5,-5,0,0,0,0,0,0,-5,0,0,0,5,5,0,0,0]
_EG_ROOK=[0]*64
_MG_QUEEN=[-20,-10,-10,-5,-5,-10,-10,-20,-10,0,0,0,0,0,0,-10,-10,0,5,5,5,5,0,-10,-5,0,5,5,5,5,0,-5,0,0,5,5,5,5,0,-5,-10,5,5,5,5,5,0,-10,-10,0,5,0,0,0,0,-10,-20,-10,-10,-5,-5,-10,-10,-20]
_EG_QUEEN=_MG_QUEEN[:]
_MG_KING=[-30,-40,-40,-50,-50,-40,-40,-30,-30,-40,-40,-50,-50,-40,-40,-30,-30,-40,-40,-50,-50,-40,-40,-30,-30,-40,-40,-50,-50,-40,-40,-30,-20,-30,-30,-40,-40,-30,-30,-20,-10,-20,-20,-20,-20,-20,-20,-10,20,20,0,0,0,0,20,20,20,30,10,0,0,10,30,20]
_EG_KING=[-50,-40,-30,-20,-20,-30,-40,-50,-30,-20,-10,0,0,-10,-20,-30,-30,-10,20,30,30,20,-10,-30,-30,-10,30,40,40,30,-10,-30,-30,-10,30,40,40,30,-10,-30,-30,-10,20,30,30,20,-10,-30,-30,-30,0,0,0,0,-30,-30,-50,-30,-30,-30,-30,-30,-30,-50]

def _pst_index(square,color):
    r=rank_of(square)-1; f=file_of(square)
    return (7-r)*8+f if color==1 else r*8+f

def analyze_pawns(board):
    score=0; mb=board.mailbox
    wp=[]; bp=[]; wf=[0]*8; bf=[0]*8
    for s in range(20,100):
        p=mb[s]
        if p==wP: wp.append(s); wf[file_of(s)]+=1
        elif p==bP: bp.append(s); bf[file_of(s)]+=1
    PB=[0,0,0,10,20,40,70,120,0]
    for s in wp:
        f=file_of(s); r=rank_of(s)
        if wf[f]>1: score-=10
        iso=not((f>0 and wf[f-1]>0)or(f<7 and wf[f+1]>0))
        if iso: score-=15
        if all(abs(file_of(b)-f)>1 or rank_of(b)<=r for b in bp): score+=PB[r]
    for s in bp:
        f=file_of(s); r=rank_of(s)
        if bf[f]>1: score+=10
        iso=not((f>0 and bf[f-1]>0)or(f<7 and bf[f+1]>0))
        if iso: score+=15
        if all(abs(file_of(w)-f)>1 or rank_of(w)>=r for w in wp): score-=PB[9-r]
    return score,wf,bf

def evaluate_king_safety(board,wf,bf):
    score=0; mb=board.mailbox; wK_sq=bK_sq=None
    for s in range(20,100):
        if mb[s]==wK: wK_sq=s
        elif mb[s]==bK: bK_sq=s
    if wK_sq:
        f,r=file_of(wK_sq),rank_of(wK_sq)
        score+=sum(10 for df in(-1,0,1) for dr in(1,2) if 0<=f+df<=7 and 1<=r+dr<=8 and mb[sq(r+dr,f+df)]==wP)
        score-=sum(15+(10 if bf[f+df]==0 else 0) for df in(-1,0,1) if 0<=f+df<=7 and wf[f+df]==0)
    if bK_sq:
        f,r=file_of(bK_sq),rank_of(bK_sq)
        score-=sum(10 for df in(-1,0,1) for dr in(-1,-2) if 0<=f+df<=7 and 1<=r+dr<=8 and mb[sq(r+dr,f+df)]==bP)
        score+=sum(15+(10 if wf[f+df]==0 else 0) for df in(-1,0,1) if 0<=f+df<=7 and bf[f+df]==0)
    return score

def evaluate_rooks(board,wf,bf):
    score=0; mb=board.mailbox
    for s in range(20,100):
        p=mb[s]
        if p==wR:
            f=file_of(s)
            if wf[f]==0: score+=20+(15 if bf[f]==0 else 0)
            if rank_of(s)==7: score+=20
        elif p==bR:
            f=file_of(s)
            if bf[f]==0: score-=20+(15 if wf[f]==0 else 0)
            if rank_of(s)==2: score-=20
    return score

def evaluate_bishops(board):
    mb=board.mailbox; wb=sum(1 for s in range(20,100) if mb[s]==wB); bb=sum(1 for s in range(20,100) if mb[s]==bB)
    return (50 if wb>=2 else 0)-(50 if bb>=2 else 0)

def evaluate_mobility(board):
    score=0; orig=board.side
    board.side=1
    for m in generate_moves(board):
        if abs(m.piece) in (wN,wB,wR,wQ): score+=2
    board.side=-1
    for m in generate_moves(board):
        if abs(m.piece) in (wN,wB,wR,wQ): score-=2
    board.side=orig; return score

def get_game_phase(board):
    phase=0; mb=board.mailbox
    for s in range(20,100):
        p=abs(mb[s])
        if p in(wN,wB): phase+=1
        elif p==wR: phase+=2
        elif p==wQ: phase+=4
    return min(phase,24)

# Drive the losing king toward the edges/corners (mate-net for K+major vs K).
# Indexed by (rank-1)*8 + file, so 0=a1 .. 63=h8; symmetric, peaks in the corners.
_PUSH_TO_EDGE=[
 100, 90, 80, 70, 70, 80, 90,100,
  90, 70, 60, 50, 50, 60, 70, 90,
  80, 60, 40, 30, 30, 40, 60, 80,
  70, 50, 30, 20, 20, 30, 50, 70,
  70, 50, 30, 20, 20, 30, 50, 70,
  80, 60, 40, 30, 30, 40, 60, 80,
  90, 70, 60, 50, 50, 60, 70, 90,
 100, 90, 80, 70, 70, 80, 90,100,
]
# Reward bringing the strong king close to the weak king (index = Chebyshev distance).
_PUSH_CLOSE=[0,90,70,50,35,20,10,0]

def evaluate_endgame(board):
    """Endgame-specific knowledge applied only in low-material positions.

    Returns one of:
      None                         -> dead draw, evaluate() should return 0
      (eg_adjust, scale_num, scale_den) -> add eg_adjust to the (endgame) score
                                            and scale the running score by num/den.
    Handles: insufficient-material draws, lone-king mate-driving (KQK/KRK/...),
    and opposite-coloured-bishop draw scaling.
    """
    mb=board.mailbox
    wk=bk=0
    wn=wb=wr=wq=wp=0; bn=bb=br=bq=bp=0
    wbsq=bbsq=-1
    for s in range(20,100):
        p=mb[s]
        if p==EMPTY or p==OFF_BOARD: continue
        if   p==wK: wk=s
        elif p==bK: bk=s
        elif p==wP: wp+=1
        elif p==wN: wn+=1
        elif p==wB: wb+=1; wbsq=s
        elif p==wR: wr+=1
        elif p==wQ: wq+=1
        elif p==bP: bp+=1
        elif p==bN: bn+=1
        elif p==bB: bb+=1; bbsq=s
        elif p==bR: br+=1
        elif p==bQ: bq+=1
    w_minor=wn+wb; b_minor=bn+bb
    w_major=wr+wq; b_major=br+bq
    # ---- Insufficient material: dead draws ----
    if wp==0 and bp==0 and w_major==0 and b_major==0:
        # K vs K, KN/KB vs K, KN vs KN, KB vs KB, KNN vs K -> cannot force mate
        if w_minor<=1 and b_minor<=1: return None
        if (wn==2 and w_minor==2 and b_minor==0) or (bn==2 and b_minor==2 and w_minor==0):
            return None
    # ---- Lone-king mate-driving (only the bare-king side has no pawns/pieces) ----
    def _mopup(strong_k,weak_k):
        wf=file_of(weak_k); wr_=rank_of(weak_k)-1
        sf=file_of(strong_k); sr=rank_of(strong_k)-1
        kd=max(abs(sf-wf),abs(sr-wr_))
        return _PUSH_TO_EDGE[wr_*8+wf]+_PUSH_CLOSE[kd]
    strong_white=(w_major>=1 or w_minor>=2)
    strong_black=(b_major>=1 or b_minor>=2)
    if bp==0 and b_minor==0 and b_major==0 and strong_white:
        return (_mopup(wk,bk),1,1)      # White mates a bare Black king
    if wp==0 and w_minor==0 and w_major==0 and strong_black:
        return (-_mopup(bk,wk),1,1)     # Black mates a bare White king
    # ---- Opposite-coloured bishops: strong drawing tendency, halve the score ----
    if (wb==1 and bb==1 and wn==0 and bn==0 and w_major==0 and b_major==0
            and wbsq>=0 and bbsq>=0):
        light_w=(file_of(wbsq)+rank_of(wbsq))&1
        light_b=(file_of(bbsq)+rank_of(bbsq))&1
        if light_w!=light_b: return (0,1,2)
    return (0,1,1)

def evaluate(board: Board, quiescence: bool=False) -> int:
    if _nnue_weights is not None:
        # Build the accumulator from the board on demand. This is stateless and
        # therefore thread-safe: two concurrent searches (e.g. the live game and
        # the analysis worker) can never corrupt a shared accumulator. The
        # weights themselves are read-only and safe to share.
        acc=Accumulator(); acc.refresh(board,_nnue_weights)
        score=nnue_evaluate(acc,board.side,_nnue_weights)
        if board.side==-1: score-=50
        return score
    mb=board.mailbox; mg_mat=0; eg_mat=0; mg_pst=0; eg_pst=0
    for s in range(20,100):
        p=mb[s]
        if p==OFF_BOARD or p==EMPTY: continue
        color=1 if p>0 else -1; mat=PIECE_VALUES[p]
        mg_mat+=mat; eg_mat+=mat
        idx=_pst_index(s,color); ap=abs(p)
        if ap==wP:   mg_pst+=_MG_PAWN[idx]*color;   eg_pst+=_EG_PAWN[idx]*color
        elif ap==wN: mg_pst+=_MG_KNIGHT[idx]*color; eg_pst+=_EG_KNIGHT[idx]*color
        elif ap==wB: mg_pst+=_MG_BISHOP[idx]*color; eg_pst+=_EG_BISHOP[idx]*color
        elif ap==wR: mg_pst+=_MG_ROOK[idx]*color;   eg_pst+=_EG_ROOK[idx]*color
        elif ap==wQ: mg_pst+=_MG_QUEEN[idx]*color;  eg_pst+=_EG_QUEEN[idx]*color
        elif ap==wK: mg_pst+=_MG_KING[idx]*color;   eg_pst+=_EG_KING[idx]*color
    pawn_score,wf,bf=analyze_pawns(board)
    ks=evaluate_king_safety(board,wf,bf)
    rooks=evaluate_rooks(board,wf,bf)
    bishops=evaluate_bishops(board)
    mobility=evaluate_mobility(board) if not quiescence else 0
    tempo=15 if board.side==1 else -15
    phase=get_game_phase(board)
    mg=(mg_mat+mg_pst+ks+pawn_score+rooks+bishops+mobility+tempo)
    eg=(eg_mat+eg_pst+pawn_score+rooks+bishops+mobility+tempo)
    score=(mg*phase+eg*(24-phase))//24
    if phase<=6:
        res=evaluate_endgame(board)
        if res is None: return 0  # dead draw (insufficient material)
        eg_adj,sn,sd=res
        score=(score*sn)//sd + eg_adj*(24-phase)//24
    if board.side==-1: score-=50
    return score


# ============================================================
# NNUE
# ============================================================

NNUE_INPUT_SIZE=40960; NNUE_HIDDEN1_SIZE=256; NNUE_HIDDEN2_SIZE=32; NNUE_OUTPUT_SIZE=1
NNUE_SCALE=600.0/127.0
_NNUE_PIECE_IDX={wP:0,wN:1,wB:2,wR:3,wQ:4,bP:5,bN:6,bB:7,bR:8,bQ:9}

def _mailbox_to_64(s): r=rank_of(s)-1; f=file_of(s); return r*8+f
def _flip_sq64(s): return s^56
def _nnue_feature_index(ks,ps,pt): return ks*640+ps*10+pt

def get_active_features(board,perspective):
    mb=board.mailbox
    fk=wK if perspective==1 else bK
    km=next((s for s in range(20,100) if mb[s]==fk),None)
    if km is None: return []
    ks=_mailbox_to_64(km)
    if perspective==-1: ks=_flip_sq64(ks)
    feats=[]
    for s in range(20,100):
        p=mb[s]
        if p==EMPTY or p==OFF_BOARD or abs(p)==abs(wK): continue
        pt=_NNUE_PIECE_IDX.get(p)
        if pt is None: continue
        ps=_mailbox_to_64(s)
        if perspective==-1: ps=_flip_sq64(ps)
        feats.append(_nnue_feature_index(ks,ps,pt))
    return feats


class NNUEWeights:
    def __init__(self,random_init=True):
        if not _NUMPY_AVAILABLE: raise RuntimeError("numpy required for NNUE")
        rng=np.random.default_rng(42); std=0.01
        if random_init:
            self.W1=rng.standard_normal((NNUE_INPUT_SIZE,NNUE_HIDDEN1_SIZE)).astype(np.float32)*std
            self.b1=rng.standard_normal((NNUE_HIDDEN1_SIZE,)).astype(np.float32)*std
            self.W2=rng.standard_normal((NNUE_HIDDEN1_SIZE*2,NNUE_HIDDEN2_SIZE)).astype(np.float32)*std
            self.b2=rng.standard_normal((NNUE_HIDDEN2_SIZE,)).astype(np.float32)*std
            self.Wout=rng.standard_normal((NNUE_HIDDEN2_SIZE,NNUE_OUTPUT_SIZE)).astype(np.float32)*std
            self.bout=np.zeros((NNUE_OUTPUT_SIZE,),dtype=np.float32)
        else:
            self.W1=np.zeros((NNUE_INPUT_SIZE,NNUE_HIDDEN1_SIZE),dtype=np.float32)
            self.b1=np.zeros((NNUE_HIDDEN1_SIZE,),dtype=np.float32)
            self.W2=np.zeros((NNUE_HIDDEN1_SIZE*2,NNUE_HIDDEN2_SIZE),dtype=np.float32)
            self.b2=np.zeros((NNUE_HIDDEN2_SIZE,),dtype=np.float32)
            self.Wout=np.zeros((NNUE_HIDDEN2_SIZE,NNUE_OUTPUT_SIZE),dtype=np.float32)
            self.bout=np.zeros((NNUE_OUTPUT_SIZE,),dtype=np.float32)
    def save_weights(self,path):
        np.save(path,{'W1':self.W1,'b1':self.b1,'W2':self.W2,'b2':self.b2,'Wout':self.Wout,'bout':self.bout})
        print(f"[NNUE] Weights saved to {path}")
    def load_weights(self,path):
        data=np.load(path,allow_pickle=True).item()
        for k in ('W1','b1','W2','b2','Wout','bout'):
            setattr(self,k,data[k].astype(np.float32))
        print(f"[NNUE] Weights loaded from {path}")


class Accumulator:
    def __init__(self):
        if not _NUMPY_AVAILABLE: raise RuntimeError("numpy required")
        self.white_acc=np.zeros(NNUE_HIDDEN1_SIZE,dtype=np.float32)
        self.black_acc=np.zeros(NNUE_HIDDEN1_SIZE,dtype=np.float32)
        self._stack=[]
    def refresh(self,board,weights):
        self.white_acc=weights.b1.copy(); self.black_acc=weights.b1.copy()
        wf=get_active_features(board,1); bf=get_active_features(board,-1)
        if wf: self.white_acc+=weights.W1[wf].sum(axis=0)
        if bf: self.black_acc+=weights.W1[bf].sum(axis=0)
    def push(self): self._stack.append((self.white_acc.copy(),self.black_acc.copy()))
    def pop(self):
        if self._stack: self.white_acc,self.black_acc=self._stack.pop()
    def update(self,aw,rw,ab,rb,weights):
        if aw: self.white_acc+=weights.W1[aw].sum(axis=0)
        if rw: self.white_acc-=weights.W1[rw].sum(axis=0)
        if ab: self.black_acc+=weights.W1[ab].sum(axis=0)
        if rb: self.black_acc-=weights.W1[rb].sum(axis=0)


def _clipped_relu(x): return np.clip(x,0.0,127.0)

def nnue_evaluate(accumulator,side_to_move,weights):
    if side_to_move==1: concat=np.concatenate([accumulator.white_acc,accumulator.black_acc])
    else: concat=np.concatenate([accumulator.black_acc,accumulator.white_acc])
    h0=_clipped_relu(concat)
    h1=_clipped_relu(h0@weights.W2+weights.b2)
    out=h1@weights.Wout+weights.bout
    cp=int(round(float(out[0])*NNUE_SCALE))
    # Standard NNUE convention: the concat is stm-perspective-first, so the net
    # output is STM-RELATIVE (positive = good for the side to move). evaluate()
    # must return a WHITE-RELATIVE score (search does evaluate()*board.side), so
    # convert stm-relative -> white-relative here. This REQUIRES that training
    # labels are stm-relative too (see nnue_train._play_game / train target); if
    # the labels are white-relative this flip inverts every black-to-move node.
    return cp if side_to_move==1 else -cp

_nnue_weights: Optional[NNUEWeights]=None

def load_nnue(path):
    global _nnue_weights
    if not _NUMPY_AVAILABLE: print("[NNUE] numpy not available",file=sys.stderr); return
    _nnue_weights=NNUEWeights(random_init=False); _nnue_weights.load_weights(path)


# ============================================================
# ZOBRIST
# ============================================================

_PIECE_TO_ZOB_IDX={wP:0,wN:1,wB:2,wR:3,wQ:4,wK:5,bP:6,bN:7,bB:8,bR:9,bQ:10,bK:11}
_rng_z=random.Random(20240101)
def _r64(): return _rng_z.getrandbits(64)
ZOB_PIECES=[[_r64() for _ in range(120)] for _ in range(12)]
ZOB_SIDE=_r64()
ZOB_CASTLE=[_r64() for _ in range(4)]
ZOB_EP=[_r64() for _ in range(8)]

def compute_zobrist(board):
    key=0; mb=board.mailbox
    for s in range(20,100):
        p=mb[s]
        if p!=EMPTY and p!=OFF_BOARD:
            idx=_PIECE_TO_ZOB_IDX.get(p)
            if idx is not None: key^=ZOB_PIECES[idx][s]
    if board.side==-1: key^=ZOB_SIDE
    for i,flag in enumerate(board.castling):
        if flag: key^=ZOB_CASTLE[i]
    if board.ep_square is not None: key^=ZOB_EP[file_of(board.ep_square)]
    return key

def _zob_piece(piece,square):
    idx=_PIECE_TO_ZOB_IDX.get(piece)
    return ZOB_PIECES[idx][square] if idx is not None else 0

_orig_make_move=make_move
_orig_unmake_move=unmake_move
_orig_parse_fen=Board.parse_fen

def _patched_parse_fen(self,fen):
    _orig_parse_fen(self,fen)
    self.zobrist_key=compute_zobrist(self)
Board.parse_fen=_patched_parse_fen

def _init_zobrist(board):
    if not hasattr(board,'zobrist_key'):
        board.zobrist_key=compute_zobrist(board)

def make_move_v2(board,move):
    _init_zobrist(board); key=board.zobrist_key
    if board.side==-1: key^=ZOB_SIDE
    for i,flag in enumerate(board.castling):
        if flag: key^=ZOB_CASTLE[i]
    if board.ep_square is not None: key^=ZOB_EP[file_of(board.ep_square)]
    key^=_zob_piece(move.piece,move.from_sq)
    if move.captured and not move.is_en_passant: key^=_zob_piece(move.captured,move.to_sq)
    _orig_make_move(board,move)
    if move.is_castling:
        if move.piece==wK:
            if move.to_sq>move.from_sq: key^=_zob_piece(wK,sq(1,6)); key^=_zob_piece(wR,sq(1,5))
            else: key^=_zob_piece(wK,sq(1,2)); key^=_zob_piece(wR,sq(1,3))
        else:
            if move.to_sq>move.from_sq: key^=_zob_piece(bK,sq(8,6)); key^=_zob_piece(bR,sq(8,5))
            else: key^=_zob_piece(bK,sq(8,2)); key^=_zob_piece(bR,sq(8,3))
    elif move.is_en_passant:
        cap_sq=sq(rank_of(move.from_sq),file_of(move.to_sq))
        key^=_zob_piece(move.captured,cap_sq); key^=_zob_piece(move.piece,move.to_sq)
    else:
        placed=move.promotion if move.promotion!=EMPTY else move.piece
        key^=_zob_piece(placed,move.to_sq)
    for i,flag in enumerate(board.castling):
        if flag: key^=ZOB_CASTLE[i]
    if board.ep_square is not None: key^=ZOB_EP[file_of(board.ep_square)]
    if board.side==-1: key^=ZOB_SIDE
    board.zobrist_key=key

def unmake_move_v2(board,move):
    _orig_unmake_move(board,move)
    board.zobrist_key=compute_zobrist(board)


# ============================================================
# SEARCH STATE  (FIX-6: replaces module-level mutable globals)
# ============================================================

TT_EXACT=0; TT_LOWER_BOUND=1; TT_UPPER_BOUND=2
TT_MAX_ENTRIES=1<<20
MAX_KILLERS_PLY=64
INF=1_000_000


class SearchState:
    """
    All mutable per-search data, packaged so two callers (e.g. live game vs.
    background analysis) can each hold an independent instance and never
    accidentally share transposition-table / killer / history state.

    Usage:
      - Create ONE instance per game (or per analysis run) and pass it to
        every call to search() / iterative_deepening() / analyse_position()
        within that session.
      - Never share a single instance across threads that run concurrently.
      - The TT is kept warm across successive searches within the same session
        (good for game play and for multi-PV analysis passes).
      - Call reset_killers_and_history() at the start of each fresh top-level
        search call to clear search-order state without flushing the TT.
    """
    __slots__=('tt','killers','history_table','nodes_searched','last_score')

    def __init__(self):
        self.tt: dict={}
        self.killers: List=[[None,None] for _ in range(MAX_KILLERS_PLY)]
        self.history_table: List=[[0]*120 for _ in range(13)]
        self.nodes_searched: int=0
        # Root score (side-to-move relative) of the most recent search. Inert for
        # play; used by NNUE data-gen to label positions with the *search* score
        # (depth-N knowledge) instead of the static eval.
        self.last_score: int=0

    def reset_killers_and_history(self):
        self.killers=[[None,None] for _ in range(MAX_KILLERS_PLY)]
        self.history_table=[[0]*120 for _ in range(13)]
        self.nodes_searched=0


def tt_lookup(state,key,depth,alpha,beta):
    entry=state.tt.get(key)
    if entry is None: return None,None
    td,ts,tf,tm=entry
    if td>=depth:
        if tf==TT_EXACT: return ts,tm
        if tf==TT_LOWER_BOUND and ts>=beta: return ts,tm
        if tf==TT_UPPER_BOUND and ts<=alpha: return ts,tm
    return None,tm

def tt_store(state,key,depth,score,flag,move):
    tt=state.tt
    # Bounded table: evict a single (oldest-inserted) entry when full instead of
    # flushing the entire table, so accumulated search results are preserved.
    if len(tt)>=TT_MAX_ENTRIES and key not in tt:
        tt.pop(next(iter(tt)))
    tt[key]=(depth,score,flag,move)

_MVV_LVA_VALUE={abs(wP):1,abs(wN):2,abs(wB):3,abs(wR):4,abs(wQ):5,abs(wK):6}

def mvv_lva(move):
    return _MVV_LVA_VALUE.get(abs(move.captured),0)*10-_MVV_LVA_VALUE.get(abs(move.piece),1)

def _move_key(move):
    # Identity tuple equivalent to str(move) but without building a string in
    # the hot path. (from, to, promotion) uniquely identifies a move.
    return (move.from_sq,move.to_sq,move.promotion)

def _store_killer(state,move,ply):
    if ply>=MAX_KILLERS_PLY: return
    if state.killers[ply][0] is None or _move_key(state.killers[ply][0])!=_move_key(move):
        state.killers[ply][1]=state.killers[ply][0]; state.killers[ply][0]=move

def _is_killer(state,move,ply):
    if ply>=MAX_KILLERS_PLY: return False
    mk=_move_key(move)
    return any(k is not None and _move_key(k)==mk for k in state.killers[ply])

def order_moves(state,moves,tt_move,ply):
    tt_key=_move_key(tt_move) if tt_move else None
    tl=[]; cl=[]; kl=[]; ql=[]
    for m in moves:
        key=_move_key(m)
        if tt_key and key==tt_key: tl.append(m)
        elif m.captured!=EMPTY or m.promotion!=EMPTY: cl.append(m)
        elif _is_killer(state,m,ply): kl.append(m)
        else: ql.append(m)
    cl.sort(key=mvv_lva,reverse=True)
    ql.sort(key=lambda m:state.history_table[abs(m.piece)][m.to_sq],reverse=True)
    if ply==0 and not any(state.history_table[abs(m.piece)][m.to_sq] for m in ql):
        random.shuffle(ql)
    return tl+cl+kl+ql

def make_null_move_v2(board):
    _init_zobrist(board); old_ep=board.ep_square; old_key=board.zobrist_key
    if board.side==-1: board.zobrist_key^=ZOB_SIDE
    if old_ep is not None: board.zobrist_key^=ZOB_EP[file_of(old_ep)]
    board.side=-board.side
    if board.side==-1: board.zobrist_key^=ZOB_SIDE
    board.ep_square=None
    return old_ep,old_key

def unmake_null_move_v2(board,old_ep,old_key):
    board.side=-board.side; board.ep_square=old_ep; board.zobrist_key=old_key


# ============================================================
# STATIC EXCHANGE EVALUATION (SEE)
# ============================================================

_SEE_VAL={abs(wP):100,abs(wN):320,abs(wB):330,abs(wR):500,abs(wQ):900,abs(wK):20000}

def _least_valuable_attacker(mb,sq,side):
    """Lowest-value `side` piece attacking `sq` given current occupancy in `mb`.
    Returns (from_square, piece) or (None, None). X-ray attackers are revealed
    naturally because the caller removes captured pieces from `mb` between calls."""
    # Pawns are always the cheapest attacker — return immediately if present.
    if side==1:
        if mb[sq+9]==wP: return sq+9,wP
        if mb[sq+11]==wP: return sq+11,wP
    else:
        if mb[sq-9]==bP: return sq-9,bP
        if mb[sq-11]==bP: return sq-11,bP
    kn=wN if side==1 else bN
    for d in KNIGHT_DIRS:
        if mb[sq+d]==kn: return sq+d,kn
    best_from=None; best_val=1<<30; best_pc=None
    bish=wB if side==1 else bB; qn=wQ if side==1 else bQ
    for d in BISHOP_DIRS:
        t=sq+d
        while True:
            v=mb[t]
            if v==OFF_BOARD: break
            if v!=EMPTY:
                if v==bish or v==qn:
                    val=_SEE_VAL[abs(v)]
                    if val<best_val: best_val=val; best_from=t; best_pc=v
                break
            t+=d
    rk=wR if side==1 else bR
    for d in ROOK_DIRS:
        t=sq+d
        while True:
            v=mb[t]
            if v==OFF_BOARD: break
            if v!=EMPTY:
                if v==rk or v==qn:
                    val=_SEE_VAL[abs(v)]
                    if val<best_val: best_val=val; best_from=t; best_pc=v
                break
            t+=d
    if best_from is not None: return best_from,best_pc
    kg=wK if side==1 else bK
    for d in KING_DIRS:
        if mb[sq+d]==kg: return sq+d,kg
    return None,None

def _see_recurse(mb,sq,side):
    frm,pc=_least_valuable_attacker(mb,sq,side)
    if frm is None: return 0
    captured=mb[sq]
    capval=_SEE_VAL.get(abs(captured),0)
    mb[sq]=pc; mb[frm]=EMPTY
    gain=capval-_see_recurse(mb,sq,-side)
    mb[frm]=pc; mb[sq]=captured       # restore
    return gain if gain>0 else 0      # side need not recapture into a loss

def static_exchange_eval(board,move):
    """Centipawn result of the capture sequence on move.to_sq. Positive = the
    capture wins material, negative = it loses material. En-passant and
    promotions are not modelled (returns 0 = neutral)."""
    if move.is_en_passant or move.promotion!=EMPTY or move.captured==EMPTY:
        return 0
    mb=board.mailbox
    frm=move.from_sq; to=move.to_sq; captured=move.captured; moving=move.piece
    capval=_SEE_VAL.get(abs(captured),0)
    side=1 if moving>0 else -1
    mb[to]=moving; mb[frm]=EMPTY
    score=capval-_see_recurse(mb,to,-side)
    mb[to]=captured; mb[frm]=moving   # restore
    return score


def quiescence(state,board,alpha,beta):
    state.nodes_searched+=1; _init_zobrist(board)
    stand_pat=evaluate(board,quiescence=True)*board.side
    if stand_pat>=beta: return beta
    if stand_pat>alpha: alpha=stand_pat
    pseudo=generate_moves(board)
    captures=[m for m in pseudo if m.captured!=EMPTY or m.promotion!=EMPTY]
    captures.sort(key=mvv_lva,reverse=True)
    side=board.side
    for move in captures:
        # SEE pruning: skip captures that lose material in the exchange sequence.
        if move.captured!=EMPTY and move.promotion==EMPTY and not move.is_en_passant:
            if static_exchange_eval(board,move)<0: continue
        cv=abs(PIECE_VALUES.get(move.captured,0)) if move.captured!=EMPTY else 900
        if stand_pat+cv+200<alpha: continue
        make_move_v2(board,move)
        if is_in_check(board,side): unmake_move_v2(board,move); continue
        score=-quiescence(state,board,-beta,-alpha)
        unmake_move_v2(board,move)
        if score>=beta: return beta
        if score>alpha: alpha=score
    return alpha


def alphabeta(state,board,depth,alpha,beta,ply=0,allow_null=True,tm=None):
    state.nodes_searched+=1
    if tm is not None and (state.nodes_searched&2047)==0 and tm.should_stop(): return 0
    _init_zobrist(board)
    key=board.zobrist_key
    tt_score,tt_move=tt_lookup(state,key,depth,alpha,beta)
    if tt_score is not None: return tt_score
    if depth<=0: return quiescence(state,board,alpha,beta)
    in_check=is_in_check(board,board.side)
    if in_check: depth+=1
    static_eval=evaluate(board)*board.side
    if depth>=3 and allow_null and not in_check:
        has_piece=any(board.mailbox[sq(r,f)]!=EMPTY and board.mailbox[sq(r,f)]!=OFF_BOARD
                      and (board.mailbox[sq(r,f)]*board.side)>0
                      and abs(board.mailbox[sq(r,f)]) not in(abs(wP),abs(wK))
                      for r in range(1,9) for f in range(8))
        if has_piece:
            old_ep,old_key=make_null_move_v2(board)
            null_score=-alphabeta(state,board,depth-1-2,-beta,-beta+1,ply+1,False,tm)
            unmake_null_move_v2(board,old_ep,old_key)
            if tm and tm.should_stop(): return 0
            if null_score>=beta: return beta
    futility=depth<=2 and not in_check and static_eval+(100 if depth==1 else 300)<alpha
    pseudo=generate_moves(board); side=board.side
    legal_found=False; quiet_futility_pruned=False; best_move_so_far=None; original_alpha=alpha
    ordered=order_moves(state,pseudo,tt_move,ply); moves_searched=0
    for move in ordered:
        is_quiet=move.captured==EMPTY and move.promotion==EMPTY
        if futility and is_quiet and not is_in_check(board,side):
            quiet_futility_pruned=True; continue
        make_move_v2(board,move)
        if is_in_check(board,side): unmake_move_v2(board,move); continue
        legal_found=True; moves_searched+=1
        reduction=0
        if depth>=3 and moves_searched>=4 and is_quiet and not in_check:
            reduction=1+(1 if moves_searched>=8 else 0)
        if reduction>0:
            score=-alphabeta(state,board,depth-1-reduction,-beta,-alpha,ply+1,True,tm)
            if score>alpha: score=-alphabeta(state,board,depth-1,-beta,-alpha,ply+1,True,tm)
        else:
            score=-alphabeta(state,board,depth-1,-beta,-alpha,ply+1,True,tm)
        unmake_move_v2(board,move)
        if tm and tm.should_stop(): return 0
        if score>alpha: alpha=score; best_move_so_far=move
        if alpha>=beta:
            if is_quiet:
                _store_killer(state,move,ply)
                state.history_table[abs(move.piece)][move.to_sq]+=depth*depth
            tt_store(state,key,depth,beta,TT_LOWER_BOUND,move); return beta
    if not legal_found:
        # All-quiet node fully skipped by futility is NOT stalemate: fail low
        # instead of returning the draw score (2026-07-12 review fix, mirrors
        # the same bug in the Rust port's alphabeta).
        if quiet_futility_pruned and not in_check: return alpha
        return -(INF-ply) if in_check else 0
    tt_store(state,key,depth,alpha,TT_EXACT if alpha>original_alpha else TT_UPPER_BOUND,best_move_so_far)
    return alpha


OPENING_BOOK={
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR":["e2e4","d2d4","g1f3","c2c4"],
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR":["e7e5","c7c5","e7e6","c7c6"],
    "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR":["d7d5","g8f6","e7e6"],
    "rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R":["d7d5","g8f6","c7c5"],
}


def iterative_deepening(board,max_depth,tm=None,state=None):
    if state is None: state=SearchState()
    fen_part=board.to_fen().split()[0]
    if fen_part in OPENING_BOOK:
        book_str=random.choice(OPENING_BOOK[fen_part])
        for m in legal_moves(board):
            if str(m)==book_str: print(f"  --- book: {book_str} ---"); return m
    state.reset_killers_and_history(); _init_zobrist(board)
    side=board.side; best_move=None; prev_score=0
    for depth in range(1,max_depth+1):
        if tm and tm.should_stop(): break
        t0=time.time()
        alpha=-INF if depth<3 else prev_score-50
        beta=INF if depth<3 else prev_score+50
        while True:
            orig_a=alpha; orig_b=beta
            pseudo=generate_moves(board); ordered=order_moves(state,pseudo,best_move,0)
            depth_best=None; score=-INF
            for move in ordered:
                make_move_v2(board,move)
                if is_in_check(board,side): unmake_move_v2(board,move); continue
                val=-alphabeta(state,board,depth-1,-beta,-alpha,1,True,tm)
                unmake_move_v2(board,move)
                # Record the just-completed move BEFORE honoring a time-out, so an
                # interrupted depth (especially depth 1's first move) never leaves
                # us with no move to play (which would emit an illegal "bestmove 0000").
                if val>score: score=val; depth_best=move
                if score>alpha: alpha=score
                if tm and tm.should_stop(): break
            if tm and tm.should_stop(): break
            if score<=orig_a and orig_a>-INF: alpha=-INF; continue
            if score>=orig_b and orig_b<INF: beta=INF; continue
            if depth_best: best_move=depth_best; prev_score=score
            break
        if tm and tm.should_stop(): break
        dt=time.time()-t0; nodes=state.nodes_searched
        nps=int(nodes/dt) if dt>0 else 0
        print(f"  depth {depth:2d} | {str(best_move):6s} | score {(prev_score if side==1 else -prev_score):+6d}cp | {nodes:>8,d} nodes | {dt:.2f}s | {nps:,} n/s")
    print(f"  --- total nodes: {state.nodes_searched:,} ---")
    state.last_score=prev_score  # inert for play; read by NNUE data-gen for search-score labels
    if best_move is None:
        lm=legal_moves(board)
        if lm: best_move=lm[0]
    return best_move


def search(board,max_depth,tm=None,state=None):
    return iterative_deepening(board,max_depth,tm,state)


def get_pv(state,board,max_len=8):
    pv=[]; visited=set(); b=board.copy(); _init_zobrist(b)
    for _ in range(max_len):
        key=b.zobrist_key
        if key in visited: break
        visited.add(key); entry=state.tt.get(key)
        if entry is None: break
        _,_,_,tt_move=entry
        if tt_move is None: break
        matched=next((m for m in legal_moves(b) if m.from_sq==tt_move.from_sq and m.to_sq==tt_move.to_sq and m.promotion==tt_move.promotion),None)
        if matched is None: break
        pv.append(matched); make_move_v2(b,matched)
    return pv


def analyse_position(board,max_depth=16,time_limit=2.0,state=None):
    """Multi-PV analysis. `state` should be a dedicated SearchState for this
    analysis run; keeps TT warm across the 3 passes (FIX-8)."""
    if state is None: state=SearchState()
    results=[]; excluded=[]
    for _ in range(3):
        # Reset killers/history but NOT the TT (keeps it warm: FIX-8)
        state.reset_killers_and_history()
        stop_ev=threading.Event(); tm=TimeManager(time_limit/3,stop_ev)
        best_move=None; best_score=-INF; _init_zobrist(board); prev_score=0
        side=board.side
        for depth in range(1,max_depth+1):
            if tm.should_stop(): break
            alpha=-INF if depth<3 else prev_score-50
            beta=INF if depth<3 else prev_score+50
            while True:
                orig_a=alpha; orig_b=beta
                pseudo=generate_moves(board); ordered=order_moves(state,pseudo,best_move,0)
                depth_best=None; score=-INF
                for move in ordered:
                    if any(move.from_sq==e.from_sq and move.to_sq==e.to_sq and move.promotion==e.promotion for e in excluded): continue
                    make_move_v2(board,move)
                    if is_in_check(board,side): unmake_move_v2(board,move); continue
                    val=-alphabeta(state,board,depth-1,-beta,-alpha,1,True,tm)
                    unmake_move_v2(board,move)
                    if tm.should_stop(): break
                    if val>score: score=val; depth_best=move
                    if score>alpha: alpha=score
                if tm.should_stop(): break
                if score<=orig_a and orig_a>-INF: alpha=-INF; continue
                if score>=orig_b and orig_b<INF: beta=INF; continue
                if depth_best: best_move=depth_best; best_score=score; prev_score=score
                break
        if best_move is None: break
        make_move_v2(board,best_move); pv_tail=get_pv(state,board,5); unmake_move_v2(board,best_move)
        score_white=best_score if side==1 else -best_score
        results.append({"move":best_move,"score":score_white,"pv":[best_move]+pv_tail})
        excluded.append(best_move)
    return results


# ============================================================
# GAME LOOP
# ============================================================

ENGINE_DEPTH=5

def parse_human_move(move_str,board):
    move_str=move_str.strip().lower()
    if len(move_str) not in (4,5): return None
    try: from_s=square_from_name(move_str[0:2]); to_s=square_from_name(move_str[2:4])
    except: return None
    promo=EMPTY
    if len(move_str)==5:
        pm={'q':wQ,'r':wR,'b':wB,'n':wN}
        p=pm.get(move_str[4])
        if p is None: return None
        promo=p if board.side==1 else -p
    return next((m for m in legal_moves(board) if m.from_sq==from_s and m.to_sq==to_s and (promo==EMPTY or m.promotion==promo)),None)

def announce_result(board):
    mvs=legal_moves(board)
    if not mvs:
        if is_in_check(board,board.side):
            return f"Checkmate! {'Black' if board.side==1 else 'White'} wins!"
        return "Stalemate! Draw!"
    if board.halfmove_clock>=100: return "Draw by 50-move rule!"
    return None


class TimeManager:
    def __init__(self,time_limit,stop_event):
        self.start_time=time.time(); self.time_limit=time_limit; self.stop_event=stop_event
    def should_stop(self):
        if self.stop_event.is_set(): return True
        if self.time_limit>0 and (time.time()-self.start_time)>=self.time_limit: return True
        return False


def uci_loop():
    _configure_utf8_stdout()
    # Honor --nnue in UCI mode too (dispatch routes "uci" straight here, bypassing
    # main()'s flag parsing — without this the network would be silently ignored).
    _args=sys.argv[1:]; _i=0
    while _i<len(_args):
        if _args[_i]=="--nnue" and _i+1<len(_args):
            try: load_nnue(_args[_i+1])
            except Exception as _e: print(f"info string NNUE load failed: {_e}",flush=True)
            _i+=2
        else: _i+=1
    board=Board()
    board.parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    state=SearchState(); search_thread=None; stop_event=threading.Event()
    def search_worker(tm,max_depth):
        move=search(board,max_depth,tm,state=state)
        print(f"bestmove {move}" if move else "bestmove 0000",flush=True)
    while True:
        try: line=sys.stdin.readline()
        except: break
        if not line: break
        line=line.strip()
        if not line: continue
        tokens=line.split(); cmd=tokens[0]
        if cmd=="uci": print("id name YourFish 1.0\nid author You\nuciok",flush=True)
        elif cmd=="isready": print("readyok",flush=True)
        elif cmd=="ucinewgame": state=SearchState()
        elif cmd=="position":
            if len(tokens)>1:
                mi=1
                if tokens[1]=="startpos": board.parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"); mi=2
                elif tokens[1]=="fen": board.parse_fen(" ".join(tokens[2:8])); mi=8
                if len(tokens)>mi and tokens[mi]=="moves":
                    for ms in tokens[mi+1:]:
                        for lm in legal_moves(board):
                            if str(lm)==ms: make_move_v2(board,lm); break
        elif cmd=="go":
            if search_thread and search_thread.is_alive(): continue
            stop_event.clear(); wtime=btime=winc=binc=movetime=0; depth=64
            i=1
            while i<len(tokens):
                if tokens[i]=="wtime": wtime=int(tokens[i+1]); i+=2
                elif tokens[i]=="btime": btime=int(tokens[i+1]); i+=2
                elif tokens[i]=="winc": winc=int(tokens[i+1]); i+=2
                elif tokens[i]=="binc": binc=int(tokens[i+1]); i+=2
                elif tokens[i]=="movetime": movetime=int(tokens[i+1]); i+=2
                elif tokens[i]=="depth": depth=int(tokens[i+1]); i+=2
                else: i+=1
            if movetime>0: tl=movetime/1000.0
            elif board.side==1 and wtime>0: tl=(wtime/30.0+winc)/1000.0
            elif board.side==-1 and btime>0: tl=(btime/30.0+binc)/1000.0
            else: tl=0.0
            if tl>0: tl=max(0.01,tl-0.05)
            tm=TimeManager(tl,stop_event)
            search_thread=threading.Thread(target=search_worker,args=(tm,depth)); search_thread.start()
        elif cmd=="stop": stop_event.set(); search_thread and search_thread.join()
        elif cmd=="quit": stop_event.set(); search_thread and search_thread.join(); break


def main():
    _configure_utf8_stdout()
    args=sys.argv[1:]; nnue_path=None; i=0
    while i<len(args):
        if args[i]=="--nnue" and i+1<len(args): nnue_path=args[i+1]; i+=2
        else: i+=1
    print("\n"+"="*48+"\n   YourFish Chess Engine\n"+"="*48+"\n")
    if nnue_path:
        try: load_nnue(nnue_path); print(f"  [NNUE] Active: {nnue_path}")
        except Exception as e: print(f"  [NNUE] Failed: {e}")
    else: print("  [Eval] Handcrafted evaluation (no --nnue flag)")
    board=Board()
    board.parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    state=SearchState()
    while True:
        board.display()
        print(f"  Move {board.fullmove_number} — {'White' if board.side==1 else 'Black'} to move")
        result=announce_result(board)
        if result: print(f"\n  *** {result} ***\n"); break
        if board.side==1:
            while True:
                try: raw=input("  Your move: ").strip()
                except: sys.exit(0)
                if raw.lower() in('quit','q'): sys.exit(0)
                if raw.lower()=='fen': print(f"  {board.to_fen()}"); continue
                move=parse_human_move(raw,board)
                if move is None: print("  Illegal — try again (e.g. e2e4)"); continue
                make_move_v2(board,move); print(f"  You: {move}"); break
        else:
            print(f"  Engine thinking (depth {ENGINE_DEPTH})...")
            t0=time.time(); move=search(board,ENGINE_DEPTH,state=state)
            if move is None: break
            make_move_v2(board,move); print(f"  Engine: {move} ({time.time()-t0:.2f}s)")
    print("  Thanks for playing!")


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="uci": uci_loop()
    else: main()