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

    capture_region(bbox)            -> image            (Pillow ImageGrab / mss)
        |
    locate_board(image)            -> 8x8 cell images   (numpy checker search)
        |
    classify_cells(cells, model)   -> 8x8 piece grid     (TemplateClassifier —
        |                                                 calibrate ONCE on a
        |                                                 starting position;
        |                                                 Phase 10 CNN optional)
    grid_to_fen(grid, ...)         -> FEN  <-- PURE, fully tested here
        |
    analyze_fen(fen)               -> engine analysis    (reuses yourfish)

All stages are implemented. The vision stages need only numpy (+ Pillow for
the actual screen grab) — no OpenCV, no CNN: screenshots are axis-aligned, so
the board is found by checker-pattern search and pieces are recognised by
template matching against cells harvested from one capture of the starting
position (`calibrate`), which makes the Lens theme-agnostic. `scan` runs the
whole chain. Dependencies are imported lazily; nothing in this module touches
the network, the filesystem, or global state at import time (SKILL.md rule 3),
so it is safe to import from tests and the server.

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
# Vision stages — implemented with numpy (+ Pillow for the screen grab); no
# OpenCV and no CNN. Screenshots are axis-aligned and undistorted, so board
# location is a colour/checker-pattern search, and piece recognition is
# template matching against cells harvested from ONE capture of the starting
# position (which shows all 12 piece kinds and both square colours). All
# imports stay lazy so `import lens` keeps zero hard dependencies.
# ---------------------------------------------------------------------------

def _np():
    try:
        import numpy as np
        return np
    except ImportError as e:  # pragma: no cover - numpy is a project dep
        raise NotImplementedError(
            "Lens vision needs numpy (pip install numpy)") from e


def _to_rgb_array(image):
    """PIL Image or HxWx(3+) array -> float32 HxWx3 RGB array."""
    np = _np()
    if hasattr(image, "convert"):  # PIL image
        image = image.convert("RGB")
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("image must be HxWx3 (RGB) or a PIL image")
    return arr[..., :3]


def capture_region(bbox) -> "object":
    """Grab a screen region. bbox = (left, top, width, height) -> RGB array.

    Backends, in order: Pillow's ImageGrab (native on Windows), then mss.
    Loaded lazily so importing this module needs neither.
    """
    left, top, w, h = (int(v) for v in bbox)
    try:
        from PIL import ImageGrab
        return _to_rgb_array(ImageGrab.grab(bbox=(left, top, left + w, top + h)))
    except ImportError:
        pass
    try:
        import mss
        with mss.mss() as sct:
            shot = sct.grab({"left": left, "top": top, "width": w, "height": h})
            np = _np()
            arr = np.asarray(shot, dtype=np.float32)  # BGRA
            return arr[..., [2, 1, 0]]
    except ImportError as e:
        raise NotImplementedError(
            "capture_region needs Pillow (pip install pillow) or mss "
            "(pip install mss)") from e


def _largest_run(flags):
    """(start, length) of the longest True run in a 1-D boolean sequence."""
    best = (0, 0)
    start = None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            if i - start > best[1]:
                best = (start, i - start)
            start = None
    return best


def _checker_score(arr, top, left, size, color_a, color_b):
    """How chessboard-like is the square at (top,left,size)? 0..1.

    Samples a small patch just inside each of the 64 cell corners (corners
    stay background even when a piece occupies the cell) and checks that the
    nearer of the two candidate colours alternates like a checkerboard.
    """
    np = _np()
    cell = size / 8.0
    k = max(2, int(cell * 0.15))
    votes = 0
    for r in range(8):
        for c in range(8):
            y = top + int(r * cell) + 2
            x = left + int(c * cell) + 2
            patch = arr[y:y + k, x:x + k].reshape(-1, 3)
            if patch.size == 0:
                continue
            mean = patch.mean(axis=0)
            nearer_a = np.abs(mean - color_a).sum() < np.abs(mean - color_b).sum()
            votes += 1 if nearer_a == ((r + c) % 2 == 0) else -1
    return abs(votes) / 64.0  # either colour may be the "light" one


def _board_bbox(arr):
    """(top, left, size) of the most chessboard-like square region.

    Quantises colours, then for each pair of frequent colours builds a mask
    and finds its densest rectangular region on an 8x8-PIXEL BLOCK grid —
    regional density, not raw row/column projections, because piece glyphs
    punch holes in the mask big enough to split a projection (a pawn rank
    removes ~2/3 of its rows' mask) but never dominate a whole block row.
    Each candidate square is then scored for checker alternation; the best
    pair wins. Handles boards embedded in a larger screenshot (page
    background is frequent but never checker-alternating).
    """
    np = _np()
    h, w = arr.shape[:2]
    q = (arr // 24).astype(np.int64)
    keys = (q[..., 0] * 10000 + q[..., 1] * 100 + q[..., 2]).reshape(-1)
    vals, counts = np.unique(keys, return_counts=True)
    order = np.argsort(-counts)
    top_colors = [int(vals[i]) for i in order[:6] if counts[i] >= 0.015 * keys.size]
    if len(top_colors) < 2:
        raise ValueError("Lens: could not find two dominant board colours")

    # Measured mean colour per candidate bucket, and per-pixel distance maps.
    # Masks are built by COLOUR DISTANCE, not exact bucket membership: real
    # screenshots have anti-aliasing/noise that splits a flat colour across
    # quantisation boundaries (240±3 straddles the 240 bucket edge), which
    # would shred an exact-match mask.
    flat = arr.reshape(-1, 3)
    color_of = {k: flat[keys == k].mean(axis=0) for k in top_colors}
    dist_of = {k: np.abs(arr - color_of[k]).sum(axis=2) for k in top_colors}

    B = 8  # block side in pixels
    hb, wb = h // B, w // B
    if hb < 8 or wb < 8:
        raise ValueError("Lens: capture too small to hold a board")

    best = None  # (score, top, left, size)
    for i in range(len(top_colors)):
        for j in range(i + 1, len(top_colors)):
            ki, kj = top_colors[i], top_colors[j]
            mask = (dist_of[ki] < 60) | (dist_of[kj] < 60)
            blocks = mask[:hb * B, :wb * B].reshape(hb, B, wb, B).mean(axis=(1, 3))
            bbox = _largest_component_bbox(blocks >= 0.4)
            if bbox is None:
                continue
            br0, brl, bc0, bcl = bbox
            # Pixel-precise edges inside the (padded) block bbox: board edge
            # rows keep >=~1/3 of their pixels board-coloured even through a
            # fully occupied rank (pieces sit centred on their squares).
            py0 = max(0, br0 * B - B)
            py1 = min(h, (br0 + brl) * B + B)
            px0 = max(0, bc0 * B - B)
            px1 = min(w, (bc0 + bcl) * B + B)
            rr0, rrl = _largest_run(mask[py0:py1, px0:px1].mean(axis=1) >= 0.3)
            if rrl < 32:
                continue
            cc0, ccl = _largest_run(
                mask[py0 + rr0:py0 + rr0 + rrl, px0:px1].mean(axis=0) >= 0.3)
            size = min(rrl, ccl)
            if size < 64 or max(rrl, ccl) > size * 1.25:
                continue
            top = py0 + rr0 + (rrl - size) // 2
            left = px0 + cc0 + (ccl - size) // 2
            score = _checker_score(arr, top, left, size,
                                   color_of[ki], color_of[kj])
            if best is None or score > best[0]:
                best = (score, top, left, size)
    if best is None or best[0] < 0.75:
        raise ValueError("Lens: no chessboard-like region found in the capture")
    return best[1], best[2], best[3]


def _largest_component_bbox(grid):
    """Bounding box (r0, height, c0, width) of the largest 8-connected True
    component in a small 2-D boolean grid, or None. A board with pieces is a
    connected ring-and-lattice of board-coloured blocks (piece glyphs punch
    interior holes but square edges always survive), so its component's bbox
    IS the board — where row/column projections get shredded by those holes.
    """
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    seen = [[False] * cols for _ in range(rows)]
    best = None
    best_count = 0
    for sr in range(rows):
        for sc in range(cols):
            if not grid[sr][sc] or seen[sr][sc]:
                continue
            stack = [(sr, sc)]
            seen[sr][sc] = True
            count = 0
            r_min = r_max = sr
            c_min = c_max = sc
            while stack:
                r, c = stack.pop()
                count += 1
                r_min = min(r_min, r); r_max = max(r_max, r)
                c_min = min(c_min, c); c_max = max(c_max, c)
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        rr, cc = r + dr, c + dc
                        if (0 <= rr < rows and 0 <= cc < cols
                                and grid[rr][cc] and not seen[rr][cc]):
                            seen[rr][cc] = True
                            stack.append((rr, cc))
            if count > best_count:
                best_count = count
                best = (r_min, r_max - r_min + 1, c_min, c_max - c_min + 1)
    if best is None or best[1] < 4 or best[3] < 4:
        return None
    return best


def locate_board(image, assume_board: bool = False) -> List[List[object]]:
    """Find the board in an image and slice it into 64 cell images (8x8).

    Returns cells top-row-first (each a HxWx3 numpy array) for
    `classify_cells`. `assume_board=True` skips detection when the image IS
    the board crop already (e.g. a tightly-dragged capture region).
    """
    arr = _to_rgb_array(image)
    if assume_board:
        top, left, size = 0, 0, min(arr.shape[:2])
    else:
        top, left, size = _board_bbox(arr)
    cell = size / 8.0
    cells = []
    for r in range(8):
        row = []
        for c in range(8):
            y0, y1 = top + int(round(r * cell)), top + int(round((r + 1) * cell))
            x0, x1 = left + int(round(c * cell)), left + int(round((c + 1) * cell))
            row.append(arr[y0:y1, x0:x1])
        cells.append(row)
    return cells


_STARTPOS_ROWS = ("rnbqkbnr", "pppppppp", None, None, None, None,
                  "PPPPPPPP", "RNBQKBNR")
_FEATURE_SIZE = 24


class TemplateClassifier:
    """Theme-agnostic piece classifier, calibrated on ONE starting position.

    The starting position shows every piece kind in both colours plus both
    empty-square colours, so its 64 cells ARE the template set. Each cell is
    reduced to a small grayscale patch with the square's own background
    colour (estimated from the cell corners) subtracted — a queen harvested
    on a light square therefore still matches a queen on a dark square.
    Empty squares match the near-zero empty templates, so no separate
    "is it empty" threshold is needed.

    Calibrate with White at the BOTTOM of the screen (a flipped board would
    swap the harvested K/Q and colours); classifying flipped captures later
    is fine — pass LensConfig(flipped=True) to grid_to_fen as usual.
    """

    def __init__(self):
        self._templates = []  # list[(glyph_or_None, FEATxFEAT float array)]

    @staticmethod
    def _feature(cell):
        np = _np()
        gray = _to_rgb_array(cell).mean(axis=2)
        h, w = gray.shape
        if h < 8 or w < 8:
            raise ValueError("cell image too small to classify")
        # Area-average pooling to FEATxFEAT (scale-robust; nearest-neighbour
        # sampling made templates from one board size brittle on another).
        yb = np.linspace(0, h, _FEATURE_SIZE + 1).astype(int)
        xb = np.linspace(0, w, _FEATURE_SIZE + 1).astype(int)
        f = np.add.reduceat(np.add.reduceat(gray, yb[:-1], axis=0), xb[:-1], axis=1)
        cnt = np.outer(np.maximum(np.diff(yb), 1), np.maximum(np.diff(xb), 1))
        f = f / cnt
        k = max(1, _FEATURE_SIZE // 6)
        corners = np.concatenate([f[:k, :k].ravel(), f[:k, -k:].ravel(),
                                  f[-k:, :k].ravel(), f[-k:, -k:].ravel()])
        return f - np.median(corners)

    def fit_startpos(self, cells) -> "TemplateClassifier":
        """Harvest templates from an 8x8 cell grid of the STARTING position."""
        np = _np()
        if len(cells) != 8 or any(len(r) != 8 for r in cells):
            raise ValueError("fit_startpos needs an 8x8 cell grid")
        self._templates = []
        for r, glyphs in enumerate(_STARTPOS_ROWS):
            for c in range(8):
                glyph = glyphs[c] if glyphs else None
                self._templates.append((glyph, self._feature(cells[r][c])))
        # Guard: calibrating on a FLIPPED board would silently swap the piece
        # colours (and K/Q). White pieces are brighter than black in any
        # usable theme, so the bottom rows' background-subtracted features
        # must be brighter overall than the top rows'.
        black_side = np.mean([t.mean() for _, t in self._templates[:16]])
        white_side = np.mean([t.mean() for _, t in self._templates[48:]])
        if white_side <= black_side:
            self._templates = []
            raise ValueError(
                "Lens: this looks like a FLIPPED starting position. Calibrate "
                "with White at the bottom; scan flipped boards later with "
                "LensConfig(flipped=True) instead.")
        return self

    def __call__(self, cell) -> Optional[str]:
        if not self._templates:
            raise ValueError("classifier not calibrated — call fit_startpos first")
        f = self._feature(cell)
        best_glyph, best_dist = None, None
        for glyph, tmpl in self._templates:
            d = float(((f - tmpl) ** 2).mean())
            if best_dist is None or d < best_dist:
                best_glyph, best_dist = glyph, d
        return best_glyph

    def save(self, path) -> None:
        np = _np()
        np.savez(path,
                 glyphs=np.array([g or "" for g, _ in self._templates]),
                 feats=np.stack([t for _, t in self._templates]))

    @classmethod
    def load(cls, path) -> "TemplateClassifier":
        np = _np()
        data = np.load(path, allow_pickle=False)
        self = cls()
        self._templates = [(g if g else None, f) for g, f in
                           zip(data["glyphs"].tolist(), data["feats"])]
        return self


def calibrate(bbox, assume_board: bool = False) -> TemplateClassifier:
    """Capture a STARTING position at `bbox` and return a fitted classifier."""
    cells = locate_board(capture_region(bbox), assume_board=assume_board)
    return TemplateClassifier().fit_startpos(cells)


def scan(bbox, classifier, config: Optional[LensConfig] = None,
         assume_board: bool = False, max_depth: int = 12,
         time_limit: float = 2.0):
    """The whole pipeline: capture -> locate -> classify -> FEN -> analysis.

    Returns (fen, analysis). `classifier` must already be calibrated (use
    `calibrate` once while the board shows the starting position)."""
    cells = locate_board(capture_region(bbox), assume_board=assume_board)
    grid = classify_cells(cells, classifier)
    fen = grid_to_fen(grid, config)
    return fen, analyze_fen(fen, max_depth=max_depth, time_limit=time_limit)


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
