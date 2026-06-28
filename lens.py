"""YourFish Lens — screen-capture board analysis (Phase 9, Track B / B3).

GOAL
----
Point the Lens at any chessboard on your screen (a website, a PDF, a video) and
get a YourFish analysis of the position: capture the region, recognise the
pieces, assemble a FEN, then hand that FEN to the same engine the rest of the
app uses.

This module is the **scaffolding + interface** for that pipeline. It is
deliberately split into a chain of small, independently-testable stages so the
heavy / optional parts (screen grab, vision model) can be plugged in later
without touching the rest:

    capture_region(bbox)            -> image            (optional dep: mss/PIL)
        |
    locate_board(image)            -> 8x8 cell images   (optional dep: opencv)
        |
    classify_cells(cells, model)   -> 8x8 piece grid     (Phase 10 CNN, or
        |                                                 template matching)
    grid_to_fen(grid, ...)         -> FEN  <-- PURE, fully tested here
        |
    analyze_fen(fen)               -> engine analysis    (reuses yourfish)

Only `grid_to_fen` and the small validation/orientation helpers are pure and
implemented now; the capture/vision stages raise a clear, actionable error
until their optional dependency (or the Phase 10 CNN) is wired in. Nothing in
this module touches the network, the filesystem, or global state at import time
(SKILL.md rule 3), so it is safe to import from tests and the server.

PARALLEL-SAFE: no CPU-heavy training happens here — that is Phase 10 (B4), which
must be serialised like Track A. The Lens only *consumes* a trained classifier.
"""

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence


# Standard starting position — also the fallback metadata for a captured board
# (a static image carries no side-to-move / castling / clock information).
STARTPOS_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

# The 12 piece glyphs in FEN notation; everything else means "empty".
_PIECE_CHARS = set("PNBRQKpnbrqk")


@dataclass
class LensConfig:
    """How to interpret a captured board.

    A screenshot has no game state, so the user (or a heuristic) supplies the
    side to move and whether the board is shown from Black's side. Castling /
    en-passant / clocks default to "unknown but legal-looking" so the FEN is
    still parseable by the engine.
    """
    side_to_move: str = "w"          # "w" or "b"
    flipped: bool = False            # True if the board is drawn Black-at-bottom
    castling: str = "-"              # conservative default: no castling rights
    en_passant: str = "-"
    halfmove_clock: int = 0
    fullmove_number: int = 1


def normalize_grid(grid: Sequence[Sequence[Optional[str]]],
                   flipped: bool = False) -> List[List[str]]:
    """Validate and orient an 8x8 recognised-piece grid.

    Input rows are ordered top-of-screen first. Each cell is a FEN piece glyph
    (e.g. 'P', 'n') or any falsy/empty marker (None, '', '.', ' ') for an empty
    square. Returns a fresh 8x8 grid of single chars, rank 8 first (FEN order).

    `flipped=True` means the capture was from Black's perspective, so the grid
    is rotated 180° to put rank 8 at the top and the a-file on the left.
    """
    rows = [list(r) for r in grid]
    if len(rows) != 8 or any(len(r) != 8 for r in rows):
        raise ValueError("grid must be 8x8")

    def cell(c: Optional[str]) -> str:
        if c is None:
            return "."
        c = str(c)
        if c in _PIECE_CHARS:
            return c
        if c in ("", ".", " ", "-"):
            return "."
        raise ValueError(f"unrecognised cell value: {c!r}")

    clean = [[cell(c) for c in r] for r in rows]
    if flipped:
        # Rotate 180°: reverse row order and each row.
        clean = [list(reversed(r)) for r in reversed(clean)]
    return clean


def grid_to_placement(grid: Sequence[Sequence[Optional[str]]],
                      flipped: bool = False) -> str:
    """8x8 piece grid -> FEN piece-placement field (the part before the space).

    Pure and total: run-length-encodes empty squares per rank exactly as FEN
    requires. `grid` is top-row-first; `flipped` rotates a Black-perspective
    capture into standard orientation first.
    """
    clean = normalize_grid(grid, flipped=flipped)
    ranks = []
    for row in clean:
        out = []
        empties = 0
        for c in row:
            if c == ".":
                empties += 1
                continue
            if empties:
                out.append(str(empties)); empties = 0
            out.append(c)
        if empties:
            out.append(str(empties))
        ranks.append("".join(out))
    return "/".join(ranks)


def grid_to_fen(grid: Sequence[Sequence[Optional[str]]],
                config: Optional[LensConfig] = None) -> str:
    """Assemble a full, engine-parseable FEN from a recognised piece grid.

    This is the heart of the Lens and is fully unit-tested. The vision stages
    only need to produce the 8x8 grid; this turns it into something
    `Board.parse_fen` / `analyze_fen` accept.
    """
    cfg = config or LensConfig()
    if cfg.side_to_move not in ("w", "b"):
        raise ValueError("side_to_move must be 'w' or 'b'")
    placement = grid_to_placement(grid, flipped=cfg.flipped)
    return (f"{placement} {cfg.side_to_move} {cfg.castling or '-'} "
            f"{cfg.en_passant or '-'} {int(cfg.halfmove_clock)} "
            f"{int(cfg.fullmove_number)}")


# ---------------------------------------------------------------------------
# Vision stages — interfaces only for now. Each raises a clear error until its
# optional dependency or the Phase 10 CNN classifier is supplied. Keeping them
# here (rather than scattered) makes the wiring obvious when B4 lands.
# ---------------------------------------------------------------------------

def capture_region(bbox) -> "object":
    """Grab a screen region as an image. bbox = (left, top, width, height).

    Deferred: needs an optional screen-capture backend (e.g. `mss`). Wiring it
    here keeps the import side-effect-free; the dependency is loaded lazily.
    """
    try:
        import mss  # noqa: F401  (optional, lazy)
    except ImportError as e:
        raise NotImplementedError(
            "capture_region needs the optional 'mss' package "
            "(pip install mss). Until then, pass an image in directly."
        ) from e
    raise NotImplementedError("Lens screen capture wiring is Phase 9 follow-up work.")


def locate_board(image) -> List[List[object]]:
    """Find the board in an image and slice it into 64 cell images (8x8).

    Deferred: board localisation/perspective-correction needs an optional CV
    backend (e.g. OpenCV). Returns cells top-row-first for `classify_cells`.
    """
    raise NotImplementedError(
        "locate_board needs the optional vision backend (OpenCV) — Phase 9 follow-up."
    )


def classify_cells(cells, classifier: Callable[[object], Optional[str]]
                   ) -> List[List[Optional[str]]]:
    """Map each cell image to a FEN glyph (or None for empty) via `classifier`.

    `classifier` is pluggable: a Phase 10 CNN, template matching, or a stub in
    tests. This stage itself is pure given the classifier, so it is easy to test
    with a fake classifier.
    """
    if classifier is None:
        raise ValueError("classify_cells requires a classifier callable")
    return [[classifier(cell) for cell in row] for row in cells]


def analyze_fen(fen: str, max_depth: int = 12, time_limit: float = 2.0):
    """Bridge a captured FEN to YourFish's analysis (reuses the real engine).

    Returns the multi-PV results list from `analyse_position` (same shape the
    server's review pipeline consumes), so the Lens and the in-app review share
    one source of truth.
    """
    from yourfish import Board, SearchState, analyse_position
    board = Board()
    board.parse_fen(fen)
    return analyse_position(board, max_depth=max_depth,
                            time_limit=time_limit, state=SearchState())
