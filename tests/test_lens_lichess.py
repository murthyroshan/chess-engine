"""Unit tests for the Lens (Phase 9) and Lichess-bot (Phase 11) pure helpers.

These cover the offline, deterministic logic — FEN assembly from a recognised
piece grid, challenge acceptance, time allocation, and rebuilding a board from a
UCI move stream. They do not touch the screen, the network, or run long
searches, so they are fast and parallel-safe.

Run:  python test_lens_lichess.py
"""
# Moved into tests/ (repo reorg 2026-07-10): run from anywhere - the repo
# root is put on sys.path and made the cwd so root-relative imports and
# data paths (oracles/, book.txt, ...) keep working unchanged.
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.join(_ROOT, 'tools')):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
_os.chdir(_ROOT)
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              errors="replace", line_buffering=True)

import lens
import lichess_bot as lb
from yourfish import Board, legal_moves

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        print(f"  PASS: {name}"); PASS += 1
    else:
        print(f"  FAIL: {name}  {detail}"); FAIL += 1


print("=== Lens + Lichess bot tests ===\n")

# ---- Lens: grid -> FEN ----
print("-- lens.grid_to_placement / grid_to_fen --")
START_GRID = [
    list("rnbqkbnr"),
    list("pppppppp"),
    list("........"),
    list("........"),
    list("........"),
    list("........"),
    list("PPPPPPPP"),
    list("RNBQKBNR"),
]
check("start grid placement",
      lens.grid_to_placement(START_GRID) == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR")
check("empty grid -> all eights",
      lens.grid_to_placement([["."] * 8 for _ in range(8)]) == "8/8/8/8/8/8/8/8")
check("None means empty",
      lens.grid_to_placement([[None] * 8 for _ in range(8)]) == "8/8/8/8/8/8/8/8")

cfg = lens.LensConfig(castling="KQkq")
check("full start FEN", lens.grid_to_fen(START_GRID, cfg) == lens.STARTPOS_FEN)
check("default config side/clock",
      lens.grid_to_fen([["."] * 8 for _ in range(8)]).endswith(" w - - 0 1"))

# orientation: a lone king top-left flips to bottom-right
K_TL = [["K"] + ["."] * 7] + [["."] * 8 for _ in range(7)]
check("not flipped: king on a8", lens.grid_to_placement(K_TL) == "K7/8/8/8/8/8/8/8")
check("flipped: rotated 180", lens.grid_to_placement(K_TL, flipped=True) == "8/8/8/8/8/8/8/7K")

# validation
def raises(fn):
    try:
        fn(); return False
    except Exception:
        return True

check("bad grid size raises", raises(lambda: lens.grid_to_placement([["."] * 8] * 7)))
check("bad cell value raises", raises(lambda: lens.grid_to_placement(
    [["X"] + ["."] * 7] + [["."] * 8 for _ in range(7)])))
check("bad side_to_move raises",
      raises(lambda: lens.grid_to_fen(START_GRID, lens.LensConfig(side_to_move="x"))))

# every Lens FEN must be engine-parseable
b = Board(); b.parse_fen(lens.grid_to_fen(START_GRID, cfg))
check("lens FEN parses in engine", b.side == 1)

# ---- Lens vision: synthetic screenshot -> locate -> calibrate -> classify ----
print("-- lens vision pipeline (synthetic boards) --")
try:
    import numpy as np  # noqa: F401
    from PIL import Image, ImageDraw
    _VISION_DEPS = True
except ImportError:
    _VISION_DEPS = False
    print("  SKIP: vision tests need numpy + Pillow")

if _VISION_DEPS:
    LIGHT, DARK = (240, 217, 181), (181, 136, 99)   # lichess default colours
    WHITE_P, BLACK_P = (248, 248, 248), (40, 40, 40)
    SQ = 40

    def _draw_piece(d, x0, y0, glyph):
        """Deterministic, distinct shape per piece type; brightness per side."""
        fill = WHITE_P if glyph.isupper() else BLACK_P
        line = BLACK_P if glyph.isupper() else WHITE_P
        cx, cy, r = x0 + SQ // 2, y0 + SQ // 2, SQ // 3
        t = glyph.lower()
        if t == "p":
            d.ellipse([cx - r // 2, cy - r // 2, cx + r // 2, cy + r // 2],
                      fill=fill, outline=line)
        elif t == "n":
            d.polygon([(cx, cy - r), (cx + r, cy + r), (cx - r, cy + r)],
                      fill=fill, outline=line)
        elif t == "b":
            d.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)],
                      fill=fill, outline=line)
        elif t == "r":
            d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=line)
        elif t == "q":
            k = max(2, r // 3)  # proportional, like real (SVG-scaled) pieces
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=line)
            d.rectangle([cx - k, cy - k, cx + k, cy + k], fill=line)
        else:  # k
            k = max(2, r // 3)
            d.rectangle([cx - r, cy - k, cx + r, cy + k], fill=fill, outline=line)
            d.rectangle([cx - k, cy - r, cx + k, cy + r], fill=fill, outline=line)

    def render_screenshot(placement, margin=60, flipped=False):
        """Fake screenshot: a board somewhere on a grey 'page'."""
        grid = []
        for row in placement.split("/"):
            cells = []
            for ch in row:
                cells.extend(["."] * int(ch) if ch.isdigit() else [ch])
            grid.append(cells)
        if flipped:
            grid = [list(reversed(r)) for r in reversed(grid)]
        size = SQ * 8
        img = Image.new("RGB", (size + 2 * margin, size + margin + 30), (90, 95, 100))
        d = ImageDraw.Draw(img)
        for r in range(8):
            for c in range(8):
                x0, y0 = margin + c * SQ, margin + r * SQ
                d.rectangle([x0, y0, x0 + SQ - 1, y0 + SQ - 1],
                            fill=LIGHT if (r + c) % 2 == 0 else DARK)
                if grid[r][c] != ".":
                    _draw_piece(d, x0, y0, grid[r][c])
        return img

    START_PLACEMENT = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
    cells = lens.locate_board(render_screenshot(START_PLACEMENT))
    check("locate_board slices 8x8", len(cells) == 8 and all(len(r) == 8 for r in cells))
    check("located cells are square-sized",
          abs(cells[0][0].shape[0] - SQ) <= 2 and abs(cells[0][0].shape[1] - SQ) <= 2)

    clf = lens.TemplateClassifier().fit_startpos(cells)
    check("startpos classifies back to itself",
          lens.grid_to_placement(lens.classify_cells(cells, clf)) == START_PLACEMENT)

    KIWI = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R"
    kiwi_cells = lens.locate_board(render_screenshot(KIWI))
    check("kiwipete recovered exactly (pieces on both square colours)",
          lens.grid_to_placement(lens.classify_cells(kiwi_cells, clf)) == KIWI)

    flip_cells = lens.locate_board(render_screenshot(KIWI, flipped=True))
    check("flipped capture recovered via flipped=True",
          lens.grid_to_placement(lens.classify_cells(flip_cells, clf),
                                 flipped=True) == KIWI)

    empty_cells = lens.locate_board(render_screenshot("8/8/8/8/8/8/8/8"))
    check("empty board -> all empty",
          lens.grid_to_placement(lens.classify_cells(empty_cells, clf)) == "8/8/8/8/8/8/8/8")

    tight = lens.locate_board(render_screenshot(KIWI, margin=0), assume_board=True)
    check("assume_board=True skips detection on a tight crop",
          lens.grid_to_placement(lens.classify_cells(tight, clf)) == KIWI)

    import os as _os
    import tempfile as _tempfile
    _tmp = _os.path.join(_tempfile.gettempdir(), "lens_templates_test.npz")
    clf.save(_tmp)
    clf2 = lens.TemplateClassifier.load(_tmp)
    check("classifier survives save/load round-trip",
          lens.grid_to_placement(lens.classify_cells(kiwi_cells, clf2)) == KIWI)
    _os.remove(_tmp)

    check("uncalibrated classifier raises",
          raises(lambda: lens.classify_cells(kiwi_cells, lens.TemplateClassifier())))
    check("no board in a blank image raises",
          raises(lambda: lens.locate_board(Image.new("RGB", (300, 300), (90, 95, 100)))))

    # a captured FEN must parse in the engine end-to-end
    _fen = lens.grid_to_fen(lens.classify_cells(kiwi_cells, clf),
                            lens.LensConfig(castling="KQkq"))
    _b = Board(); _b.parse_fen(_fen)
    check("vision-built FEN parses in engine", _b.side == 1)

    # ---- edge cases -------------------------------------------------------
    print("-- lens vision edge cases --")

    def render_screenshot2(placement, margin=60, flipped=False, sq=SQ,
                           light=LIGHT, dark=DARK, highlight=None,
                           coords=False, noise=0, seed=7):
        """Renderer with the knobs real screenshots have: theme colours,
        square size, last-move highlight overlay, coordinate labels, noise."""
        grid = []
        for row in placement.split("/"):
            cells_ = []
            for ch in row:
                cells_.extend(["."] * int(ch) if ch.isdigit() else [ch])
            grid.append(cells_)
        if flipped:
            grid = [list(reversed(r)) for r in reversed(grid)]
        size = sq * 8
        img = Image.new("RGB", (size + 2 * margin, size + margin + 30), (90, 95, 100))
        d = ImageDraw.Draw(img)
        global SQ
        old_sq, SQ = SQ, sq   # _draw_piece reads the module-level SQ
        try:
            for r in range(8):
                for c in range(8):
                    x0, y0 = margin + c * sq, margin + r * sq
                    fill = light if (r + c) % 2 == 0 else dark
                    if highlight and (r, c) in highlight:  # lichess-style tint
                        fill = tuple(int(0.6 * f + 0.4 * g)
                                     for f, g in zip(fill, (205, 210, 106)))
                    d.rectangle([x0, y0, x0 + sq - 1, y0 + sq - 1], fill=fill)
                    if coords and (r == 7 or c == 0):  # in-square labels
                        d.rectangle([x0 + sq - 7, y0 + sq - 9, x0 + sq - 3,
                                     y0 + sq - 3], fill=(120, 90, 60))
                    if grid[r][c] != ".":
                        _draw_piece(d, x0, y0, grid[r][c])
        finally:
            SQ = old_sq
        if noise:
            a = np.asarray(img, dtype=np.int16)
            rng = np.random.default_rng(seed)
            a = np.clip(a + rng.integers(-noise, noise + 1, a.shape), 0, 255)
            img = Image.fromarray(a.astype("uint8"))
        return img

    # pixel noise / anti-aliasing (splits flat colours across quantisation
    # boundaries: 240±3 lands in two different //24 buckets)
    noisy_clf = lens.TemplateClassifier().fit_startpos(
        lens.locate_board(render_screenshot2(START_PLACEMENT, noise=3)))
    check("noisy capture: kiwipete recovered",
          lens.grid_to_placement(lens.classify_cells(
              lens.locate_board(render_screenshot2(KIWI, noise=3, seed=11)),
              noisy_clf)) == KIWI)

    # a different theme (lichess blue) with its own calibration
    BLUE_L, BLUE_D = (222, 227, 230), (140, 162, 173)
    blue_clf = lens.TemplateClassifier().fit_startpos(
        lens.locate_board(render_screenshot2(START_PLACEMENT, light=BLUE_L, dark=BLUE_D)))
    check("blue theme: kiwipete recovered",
          lens.grid_to_placement(lens.classify_cells(
              lens.locate_board(render_screenshot2(KIWI, light=BLUE_L, dark=BLUE_D)),
              blue_clf)) == KIWI)

    # square size not a multiple of 8 (fractional cell slicing)
    odd_clf = lens.TemplateClassifier().fit_startpos(
        lens.locate_board(render_screenshot2(START_PLACEMENT, sq=37)))
    check("37px squares: kiwipete recovered",
          lens.grid_to_placement(lens.classify_cells(
              lens.locate_board(render_screenshot2(KIWI, sq=37)), odd_clf)) == KIWI)

    # cross-scale: calibrated at 40px, classify a 26px board
    check("cross-scale (40px templates, 26px board): kiwipete recovered",
          lens.grid_to_placement(lens.classify_cells(
              lens.locate_board(render_screenshot2(KIWI, sq=26)), clf)) == KIWI)

    # board flush against the capture edge (no margin to pad into)
    check("board at image edge: kiwipete recovered",
          lens.grid_to_placement(lens.classify_cells(
              lens.locate_board(render_screenshot2(KIWI, margin=0)), clf)) == KIWI)

    # last-move highlight tint on one occupied + one empty square
    hi_cells = lens.locate_board(render_screenshot2(KIWI, highlight={(3, 3), (4, 4)}))
    check("last-move highlight: kiwipete recovered",
          lens.grid_to_placement(lens.classify_cells(hi_cells, clf)) == KIWI)

    # in-square coordinate labels on the a-file / 1st rank
    check("coordinate labels: kiwipete recovered",
          lens.grid_to_placement(lens.classify_cells(
              lens.locate_board(render_screenshot2(KIWI, coords=True)), clf)) == KIWI)

    # calibrating on a flipped board must raise, not silently swap colours
    flipped_start = lens.locate_board(render_screenshot2(START_PLACEMENT, flipped=True))
    check("flipped calibration raises",
          raises(lambda: lens.TemplateClassifier().fit_startpos(flipped_start)))

# ---- Lichess: challenge acceptance ----
print("-- lichess_bot.should_accept_challenge --")
def challenge(variant="standard", rated=False, tc_type="clock", limit=300, inc=0):
    c = {"variant": {"key": variant}, "rated": rated}
    if tc_type is not None:
        c["timeControl"] = {"type": tc_type, "limit": limit, "increment": inc}
    return c

check("standard casual clock accepted", lb.should_accept_challenge(challenge()) is True)
check("rated rejected by default", lb.should_accept_challenge(challenge(rated=True)) is False)
check("rated accepted when allowed",
      lb.should_accept_challenge(challenge(rated=True), lb.BotConfig(accept_rated=True)) is True)
check("unknown variant rejected", lb.should_accept_challenge(challenge(variant="chess960")) is False)
check("correspondence (no clock) rejected",
      lb.should_accept_challenge(challenge(tc_type="unlimited")) is False)
check("too-fast rejected", lb.should_accept_challenge(challenge(limit=10)) is False)
check("too-slow rejected", lb.should_accept_challenge(challenge(limit=99999)) is False)
check("malformed payload rejected", lb.should_accept_challenge({}) is False)
# No bullet: Lichess bullet = estimated duration (initial + 40*inc) < 180s.
# We decline all bullet (our anti-flag clock makes us under-think and get
# outplayed there); blitz and slower are accepted.
check("bullet 1+0 declined", lb.should_accept_challenge(challenge(limit=60, inc=0)) is False)
check("bullet 1+1 declined", lb.should_accept_challenge(challenge(limit=60, inc=1)) is False)
check("bullet 2+1 declined (est 160 < 180)",
      lb.should_accept_challenge(challenge(limit=120, inc=1)) is False)
check("bullet 30+2 declined (est 110 < 180)",
      lb.should_accept_challenge(challenge(limit=30, inc=2)) is False)
check("blitz 3+0 accepted (est 180, the bullet/blitz boundary)",
      lb.should_accept_challenge(challenge(limit=180, inc=0)) is True)
check("blitz 3+2 accepted", lb.should_accept_challenge(challenge(limit=180, inc=2)) is True)
check("blitz 5+3 accepted", lb.should_accept_challenge(challenge(limit=300, inc=3)) is True)

# ---- Lichess: time allocation ----
print("-- lichess_bot.clock_to_movetime --")
check("mid clock budgets ~1/30",
      lb.clock_to_movetime(60000, 60000, 0, 0, "w") == 1800)
check("uses our own clock, not opponent's",
      lb.clock_to_movetime(60000, 1000, 0, 0, "w")
      != lb.clock_to_movetime(1000, 60000, 0, 0, "w"))
check("low time clamps to min",
      lb.clock_to_movetime(100, 100, 0, 0, "w") == lb.BotConfig().min_movetime_ms)
check("huge clock clamps to max",
      lb.clock_to_movetime(6000000, 6000000, 0, 0, "w") == lb.BotConfig().max_movetime_ms)
check("increment increases budget",
      lb.clock_to_movetime(60000, 60000, 5000, 5000, "w")
      > lb.clock_to_movetime(60000, 60000, 0, 0, "w"))
check("bad side raises", raises(lambda: lb.clock_to_movetime(1, 1, 0, 0, "x")))
# panic tiers: depth is sacrificed for clock survival (2026-07-07 flag-losses)
check("panic <=3s: near-instant move",
      lb.clock_to_movetime(2000, 60000, 3000, 3000, "w") <= 400)
check("panic <=12s: sub-second move",
      300 <= lb.clock_to_movetime(9000, 60000, 3000, 3000, "w") <= 800)
check("conserve <=30s: paced under the increment",
      lb.clock_to_movetime(25000, 60000, 3000, 3000, "w") <= 3000)
check("conserve <=30s with no increment stays lean",
      lb.clock_to_movetime(25000, 0, 0, 0, "w") <= 2000)

# ---- Lichess: rebuild board from UCI stream ----
print("-- lichess_bot.moves_to_board --")
empty_board = lb.moves_to_board("")
check("empty stream = startpos, white to move", empty_board.side == 1)
two_ply = lb.moves_to_board("e2e4 e7e5")
check("two plies -> white to move again", two_ply.side == 1)
check("board still has legal moves", len(legal_moves(two_ply)) > 0)
check("illegal move in stream raises", raises(lambda: lb.moves_to_board("e2e5")))

# ---- Lichess: colour detection ----
print("-- lichess_bot.my_side --")
check("we are white when ids match", lb.my_side("fish", "fish") == "w")
check("we are black otherwise", lb.my_side("someone", "fish") == "b")

print()
print(f"=== Results: {PASS} passed, {FAIL} failed ===")
if FAIL:
    sys.exit(1)
