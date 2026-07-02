"""PGN / SAN import — turn a chess game (PGN text, a .pgn file, or a text-based
PDF) into an ordered list of positions the analysis pipeline can consume.

Pure and import-safe: no IO or threads at import. PDF reading is lazy and
optional — the module works fully for PGN/FEN input even if no PDF library is
installed; the PDF helper is only touched when a caller passes PDF bytes.

Public API
----------
parse_pgn(text)              -> dict  {headers, positions, result}
extract_pgn_text_from_pdf(b) -> str   (lazy pypdf/fitz; raises if neither present)
positions_from_fen(fen)      -> dict  (single-position game, for FEN paste)

`positions` is a list of dicts shaped to match the server's position_history
entries so the existing review pipeline can analyse an imported game:
    {"ply", "san", "uci", "fen_before", "fen_after", "side_moved",
     "from_sq", "to_sq", "captured"}
`san` is display SAN (check/mate kept, !/? annotations dropped); from_sq/to_sq/
captured are the resolved move so the server needn't re-scan legal moves. The
first entry (ply 0) is the start position with the move fields = None.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

from yourfish import (
    Board, Move, EMPTY,
    legal_moves, make_move_v2,
    square_from_name, file_of, rank_of,
)

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

# SAN piece letter -> internal piece-type magnitude (abs of the piece constant):
# P=1, N=2, B=3, R=4, Q=5, K=6.
_PIECE_TYPE = {"": 1, "P": 1, "N": 2, "B": 3, "R": 4, "Q": 5, "K": 6}
_PROMO_TYPE = {"N": 2, "B": 3, "R": 4, "Q": 5}

# One SAN move (castling handled separately). Groups:
#   1 piece  2 dis-file  3 dis-rank  4 capture  5 dest  6 promotion
_SAN_RE = re.compile(r"([PNBRQK]?)([a-h]?)([1-8]?)(x?)([a-h][1-8])(=?[NBRQ])?")

_RESULTS = {"1-0", "0-1", "1/2-1/2", "*"}


class PGNError(ValueError):
    """Raised when movetext cannot be parsed into a legal game."""


# ---------------------------------------------------------------------------
# SAN -> Move
# ---------------------------------------------------------------------------

def _match_san(board: Board, token: str) -> Move:
    """Resolve a single SAN token against the legal moves of `board`.

    Returns the unique matching Move, or raises PGNError if the token is
    unparseable, illegal in this position, or ambiguous.
    """
    t = token.strip().rstrip("+#!?")           # drop check/mate/annotation glyphs
    t = t.replace("0", "O")                    # accept 0-0 / 0-0-0 for castling

    if t in ("O-O", "O-O-O"):
        want_king_file = 6 if t == "O-O" else 2   # g-file vs c-file (0-indexed)
        for mv in legal_moves(board):
            if mv.is_castling and file_of(mv.to_sq) == want_king_file:
                return mv
        raise PGNError(f"Illegal castling: {token}")

    m = _SAN_RE.fullmatch(t)
    if not m:
        raise PGNError(f"Unparseable SAN: {token!r}")
    letter, dis_file, dis_rank, _cap, dest, promo = m.groups()

    ptype = _PIECE_TYPE[letter]
    dest_sq = square_from_name(dest)
    promo_type = _PROMO_TYPE[promo[-1]] if promo else None

    candidates: List[Move] = []
    for mv in legal_moves(board):
        if abs(mv.piece) != ptype:
            continue
        if mv.to_sq != dest_sq:
            continue
        if promo_type is not None:
            if mv.promotion == EMPTY or abs(mv.promotion) != promo_type:
                continue
        elif mv.promotion != EMPTY:
            continue                            # SAN gave no '=X' but move promotes
        if dis_file and file_of(mv.from_sq) != (ord(dis_file) - 97):
            continue
        if dis_rank and rank_of(mv.from_sq) != int(dis_rank):
            continue
        candidates.append(mv)

    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise PGNError(f"Illegal move for position: {token!r}")
    raise PGNError(f"Ambiguous move (needs disambiguation): {token!r}")


# ---------------------------------------------------------------------------
# PGN text -> structured game
# ---------------------------------------------------------------------------

def _parse_headers(text: str) -> Dict[str, str]:
    return {m.group(1): m.group(2)
            for m in re.finditer(r'\[(\w+)\s+"([^"]*)"\]', text)}


def _split_games(text: str) -> List[str]:
    """Split a possibly multi-game PGN into individual game blocks.

    A new game begins when a header tag-pair line appears *after* movetext has
    been seen in the current game (the standard PGN game boundary). Returns the
    games in order; a single-game or headerless PGN yields one block.
    """
    games: List[str] = []
    cur: List[str] = []
    seen_moves = False
    # A movetext line ending in a result token also terminates a game (handles
    # headerless multi-game streams). End-anchored so it won't match a result
    # string sitting inside a {comment}.
    result_end = re.compile(r"(?:1-0|0-1|1/2-1/2|\*)\s*$")

    def flush():
        if cur and "\n".join(cur).strip():
            games.append("\n".join(cur))
        cur.clear()

    for line in text.splitlines():
        s = line.strip()
        is_header = s.startswith("[") and s.endswith("]")
        if is_header and seen_moves:
            flush(); seen_moves = False
            cur.append(line)
            continue
        if s and not is_header:
            seen_moves = True
        cur.append(line)
        if seen_moves and not is_header and result_end.search(s):
            flush(); seen_moves = False
    flush()
    return [g for g in games if g.strip()] or [text]


def _clean_san(token: str) -> str:
    """SAN for display: keep check/mate (+/#), drop annotation glyphs (!/?)."""
    return token.strip().rstrip("!?")


def _tokenize_movetext(text: str) -> List[str]:
    """Strip PGN decoration and return a flat list of SAN move tokens."""
    body = re.sub(r"\[[^\]]*\]", " ", text)     # remove header tag-pairs
    body = re.sub(r"\{[^}]*\}", " ", body)      # remove {comments}
    body = re.sub(r";[^\n]*", " ", body)        # remove ; line comments
    # remove (variations), innermost-first, until none remain
    while True:
        new = re.sub(r"\([^()]*\)", " ", body)
        if new == body:
            break
        body = new
    body = re.sub(r"\$\d+", " ", body)          # remove $NAG glyphs
    body = re.sub(r"\d+\.(\.\.)?", " ", body)   # remove move numbers "12." / "12..."
    return [tok for tok in body.split() if tok and tok not in _RESULTS]


def parse_pgn(text: str) -> Dict:
    """Parse the first game in a PGN string into headers + positions.

    Only the mainline is followed (variations/comments are stripped). If a
    [FEN "..."] header is present the game starts from that position. For a
    multi-game PGN, only the FIRST game is parsed.
    """
    text = _split_games(text)[0]
    headers = _parse_headers(text)
    board = Board()
    start_fen = headers.get("FEN", START_FEN)
    try:
        board.parse_fen(start_fen)
    except Exception as exc:  # noqa: BLE001 - surface a clean import error
        raise PGNError(f"Bad start FEN in PGN header: {exc}") from exc

    positions: List[Dict] = [{
        "ply": 0, "san": None, "uci": None,
        "fen_before": None, "fen_after": board.to_fen(),
        "side_moved": None,
        "from_sq": None, "to_sq": None, "captured": None,
    }]

    tokens = _tokenize_movetext(text)
    for i, tok in enumerate(tokens):
        fen_before = board.to_fen()
        side_moved = board.side
        mv = _match_san(board, tok)
        make_move_v2(board, mv)
        positions.append({
            "ply": i + 1,
            "san": _clean_san(tok),
            "uci": repr(mv),
            "fen_before": fen_before,
            "fen_after": board.to_fen(),
            "side_moved": side_moved,
            # Precomputed move data so the server needn't re-resolve the SAN.
            "from_sq": mv.from_sq,
            "to_sq": mv.to_sq,
            "captured": mv.captured,
        })

    result = headers.get("Result")
    if result is None:
        m = re.search(r"(1-0|0-1|1/2-1/2|\*)\s*$", text.strip())
        result = m.group(1) if m else "*"

    return {"headers": headers, "positions": positions, "result": result}


def positions_from_fen(fen: str) -> Dict:
    """Wrap a single FEN as a one-position 'game' for the analysis pipeline."""
    board = Board()
    board.parse_fen(fen)                         # raises ValueError on bad FEN
    return {
        "headers": {"FEN": fen, "SetUp": "1"},
        "positions": [{
            "ply": 0, "san": None, "uci": None,
            "fen_before": None, "fen_after": board.to_fen(),
            "side_moved": None,
            "from_sq": None, "to_sq": None, "captured": None,
        }],
        "result": "*",
    }


# ---------------------------------------------------------------------------
# PDF -> PGN text (lazy, optional)
# ---------------------------------------------------------------------------

def extract_pgn_text_from_pdf(data: bytes) -> str:
    """Extract selectable text from a PDF's pages (for PDFs whose moves are real
    text, not a scanned image). Tries pypdf then PyMuPDF (fitz).

    Raises RuntimeError if neither library is installed, or if the PDF yields no
    extractable text (likely a scanned image — that needs the vision pipeline).
    """
    from io import BytesIO

    text: Optional[str] = None
    errors = []
    try:
        import pypdf  # type: ignore
        reader = pypdf.PdfReader(BytesIO(data))
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"pypdf: {exc}")

    if not (text and text.strip()):
        try:
            import fitz  # type: ignore  (PyMuPDF)
            doc = fitz.open(stream=data, filetype="pdf")
            text = "\n".join(page.get_text() for page in doc)
            doc.close()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"fitz: {exc}")

    if not (text and text.strip()):
        raise RuntimeError(
            "Could not extract text from PDF. It may be a scanned image "
            "(needs OCR, not yet supported). Details: " + "; ".join(errors)
        )
    return text
