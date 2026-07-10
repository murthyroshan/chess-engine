"""Tests for the server-side Lens wiring (Phase 9).

Exercises /api/lens/status, /api/lens/calibrate and /api/lens/scan through the
Flask test client using synthetic screenshots sent as image_b64 (the same
upload path a saved-screenshot scan uses), so no live screen is touched. The
picker route is only checked for its no-crash error path (it needs a display).

Run:  python test_server_lens.py     (PYTHONIOENCODING=utf-8 on Windows)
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
import base64
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import server

_passed = 0
_failed = 0


def check(name, cond, detail=""):
    global _passed, _failed
    if cond:
        _passed += 1
        print(f"  PASS  {name}")
    else:
        _failed += 1
        print(f"  FAIL  {name}  {detail}")


# --- synthetic screenshot renderer (same style as test_lens_lichess.py) -----
from PIL import Image, ImageDraw

LIGHT, DARK = (240, 217, 181), (181, 136, 99)
WHITE_P, BLACK_P = (248, 248, 248), (40, 40, 40)
SQ = 40


def _draw_piece(d, x0, y0, glyph):
    fill = WHITE_P if glyph.isupper() else BLACK_P
    line = BLACK_P if glyph.isupper() else WHITE_P
    cx, cy, r = x0 + SQ // 2, y0 + SQ // 2, SQ // 3
    t = glyph.lower()
    if t == "p":
        d.ellipse([cx - r // 2, cy - r // 2, cx + r // 2, cy + r // 2], fill=fill, outline=line)
    elif t == "n":
        d.polygon([(cx, cy - r), (cx + r, cy + r), (cx - r, cy + r)], fill=fill, outline=line)
    elif t == "b":
        d.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=fill, outline=line)
    elif t == "r":
        d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=line)
    elif t == "q":
        k = max(2, r // 3)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=line)
        d.rectangle([cx - k, cy - k, cx + k, cy + k], fill=line)
    else:
        k = max(2, r // 3)
        d.rectangle([cx - r, cy - k, cx + r, cy + k], fill=fill, outline=line)
        d.rectangle([cx - k, cy - r, cx + k, cy + r], fill=fill, outline=line)


def shot_b64(placement):
    grid = []
    for row in placement.split("/"):
        cells = []
        for ch in row:
            cells.extend(["."] * int(ch) if ch.isdigit() else [ch])
        grid.append(cells)
    img = Image.new("RGB", (SQ * 8 + 120, SQ * 8 + 90), (90, 95, 100))
    d = ImageDraw.Draw(img)
    for r in range(8):
        for c in range(8):
            x0, y0 = 60 + c * SQ, 60 + r * SQ
            d.rectangle([x0, y0, x0 + SQ - 1, y0 + SQ - 1],
                        fill=LIGHT if (r + c) % 2 == 0 else DARK)
            if grid[r][c] != ".":
                _draw_piece(d, x0, y0, grid[r][c])
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
KIWI = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R"

# Isolate this run from any real user calibration on the machine.
server._LENS_NPZ = server._LENS_NPZ.replace("default", "servertest")
server._LENS_META = server._LENS_META.replace("default", "servertest")
server._lens_clf = None
for p in (server._LENS_NPZ, server._LENS_META):
    if os.path.exists(p):
        os.remove(p)

client = server.app.test_client()

print("-- /api/lens/status --")
r = client.get("/api/lens/status")
check("status 200", r.status_code == 200, f"got {r.status_code}")
body = r.get_json()
check("uncalibrated + no bbox initially",
      body == {"calibrated": False, "bbox": None}, f"got {body}")

print("-- /api/lens/scan before calibration --")
r = client.post("/api/lens/scan", json={"image_b64": shot_b64(KIWI)})
check("scan without calibration is 409", r.status_code == 409, f"got {r.status_code}")

print("-- /api/lens/calibrate --")
r = client.post("/api/lens/calibrate", json={"image_b64": shot_b64(START)})
check("calibrate 200", r.status_code == 200, f"got {r.get_json()}")
check("profile file written", os.path.exists(server._LENS_NPZ))
check("status now calibrated", client.get("/api/lens/status").get_json()["calibrated"] is True)

print("-- /api/lens/calibrate error paths --")
r = client.post("/api/lens/calibrate", json={})
check("calibrate with no image/region is 422", r.status_code == 422, f"got {r.status_code}")
blank = Image.new("RGB", (300, 300), (90, 95, 100))
buf = io.BytesIO(); blank.save(buf, format="PNG")
r = client.post("/api/lens/calibrate",
                json={"image_b64": base64.b64encode(buf.getvalue()).decode("ascii")})
check("calibrate on boardless image is 422", r.status_code == 422, f"got {r.status_code}")

print("-- /api/lens/scan --")
r = client.post("/api/lens/scan",
                json={"image_b64": shot_b64(KIWI), "side": "w", "castling": "KQkq"})
check("scan 200", r.status_code == 200, f"got {r.get_json()}")
fen = (r.get_json() or {}).get("fen", "")
check("scan recovers kiwipete exactly", fen.split(" ")[0] == KIWI, f"got {fen}")
check("scan honours side/castling", fen.endswith(" w KQkq - 0 1"), f"got {fen}")

r = client.post("/api/lens/scan", json={"image_b64": shot_b64(KIWI), "side": "b"})
check("side b in FEN", " b " in (r.get_json() or {}).get("fen", ""))

print("-- scanned FEN loads into the analysis flow (/api/setup) --")
r = client.post("/api/setup", json={"fen": fen})
check("setup accepts lens FEN", r.status_code == 200 and not (r.get_json() or {}).get("error"),
      f"got {r.status_code} {r.get_json()}")

print("-- /api/lens/scan garbage rejected --")
r = client.post("/api/lens/scan", json={"image_b64": "notbase64!!!"})
check("bad image is 4xx not 500", 400 <= r.status_code < 500, f"got {r.status_code}")

# cleanup the isolated test profile
server._lens_clf = None
for p in (server._LENS_NPZ, server._LENS_META):
    if os.path.exists(p):
        os.remove(p)

print(f"\n=== Results: {_passed} passed, {_failed} failed ===")
sys.exit(1 if _failed else 0)
