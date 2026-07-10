"""Verify the bot handles NON-blitz formats (rapid/classical) correctly -- we
had only ever exercised blitz. Three layers:
  1) acceptance matrix across bullet/blitz/rapid/classical/correspondence
  2) time allocation on BIG clocks (the real format-specific logic) -- must be
     safe (never spend more than we have, never exceed the movetime clamp)
  3) end-to-end: play one real move in a rapid (10+0) and classical (30+0) game
"""
import json
import os
import re
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, 'tools')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.chdir(_ROOT)
import lichess_bot as lb
from ab_harness import find_engine_exe

fails = 0
def check(name, cond):
    global fails
    print(f"  {'PASS' if cond else 'FAIL'}: {name}")
    if not cond:
        fails += 1


def lichess_speed(initial, inc):
    est = initial + 40 * inc
    if est < 30: return "ultrabullet"
    if est < 180: return "bullet"
    if est < 480: return "blitz"
    if est < 1500: return "rapid"
    return "classical"


# ---- 1) acceptance matrix -------------------------------------------------
print("== acceptance matrix (accept_rated=True, like the marathon) ==")
cfg = lb.BotConfig(accept_rated=True)
def chal(initial, inc, variant="standard", tc_type="clock", rated=True):
    c = {"variant": {"key": variant}, "rated": rated}
    if tc_type is not None:
        c["timeControl"] = {"type": tc_type, "limit": initial, "increment": inc}
    return c

CASES = [
    (60, 0, False),   # 1+0 bullet
    (120, 1, False),  # 2+1 bullet
    (180, 0, True),   # 3+0 blitz
    (300, 3, True),   # 5+3 blitz
    (600, 0, True),   # 10+0 rapid
    (900, 10, True),  # 15+10 rapid
    (1800, 0, True),  # 30+0 classical
    (3600, 0, True),  # 60+0 classical (at the max_initial boundary)
    (3600, 30, True), # 60+30 classical (initial at boundary, accepted)
    (5400, 0, False), # 90+0 -> initial > 3600 -> rejected
]
for initial, inc, want in CASES:
    got = lb.should_accept_challenge(chal(initial, inc), cfg)
    spd = lichess_speed(initial, inc)
    check(f"{initial//60}+{inc:<2} ({spd:11s}) -> accept={got}  (want {want})",
          got is want)
check("correspondence (no clock) rejected",
      lb.should_accept_challenge(chal(0, 0, tc_type="unlimited"), cfg) is False)


# ---- 2) time allocation on big clocks -------------------------------------
print("\n== time allocation across formats (must never exceed remaining*0.5 "
      "or the movetime clamp) ==")
mcfg = lb.BotConfig(max_movetime_ms=4000, move_overhead_ms=500)  # marathon cfg
def tm(rem_ms, inc_ms):
    return lb.clock_to_movetime(rem_ms, rem_ms, inc_ms, inc_ms, "w", mcfg)

SCEN = [
    ("blitz 5+3 start",      300_000,   3_000),
    ("rapid 10+0 start",     600_000,       0),
    ("rapid 15+10 start",    900_000,  10_000),
    ("classical 30+0 start", 1_800_000,     0),
    ("classical 60+0 start", 3_600_000,     0),
    ("rapid, 20s left",       20_000,       0),
    ("rapid, 8s left",         8_000,       0),
    ("rapid, 2s left",         2_000,       0),
]
for label, rem, inc in SCEN:
    mt = tm(rem, inc)
    safe = (0 < mt <= mcfg.max_movetime_ms) and (mt <= rem * 0.5 + 1)
    check(f"{label:22s} rem={rem/1000:>6.0f}s -> think={mt/1000:5.2f}s  "
          f"(<=clamp {mcfg.max_movetime_ms/1000}s, <=half clock)", safe)


# ---- 3) end-to-end: a real move in rapid and classical --------------------
print("\n== end-to-end: post one legal move in rapid & classical ==")
class FakeResp:
    def __init__(self, lines=None, json_data=None, status=200):
        self._lines = lines or []; self._json = json_data
        self.status_code = status; self.text = ""
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def iter_lines(self):
        for ln in self._lines:
            yield ln if isinstance(ln, bytes) else ln.encode()
    def json(self): return self._json or {}

class FakeSession:
    def __init__(self, account_id, game_lines):
        self.account_id = account_id; self.game_lines = game_lines
        self.headers = {}; self.posts = []
    def get(self, url, stream=False, timeout=None):
        if url.endswith("/api/account"): return FakeResp(json_data={"id": self.account_id})
        if "/api/bot/game/stream/" in url: return FakeResp(lines=self.game_lines)
        return FakeResp(json_data={})
    def post(self, url, **kw):
        self.posts.append(url); self.last = kw
        return FakeResp(status=200)

def nd(o): return json.dumps(o)
def moves(s): return [u for u in s.posts if "/move/" in u]

RUST = find_engine_exe()
print(f"  engine: {RUST}")
for label, wt, bt, winc in [("rapid 10+0", 600_000, 600_000, 0),
                            ("classical 30+0", 1_800_000, 1_800_000, 0)]:
    game = [
        nd({"type": "gameFull", "id": "G", "white": {"id": "yfbot"},
            "black": {"id": "opp"}, "initialFen": "startpos",
            "state": {"type": "gameState", "moves": "", "wtime": wt, "btime": bt,
                      "winc": winc, "binc": winc, "status": "started"}}),
        nd({"type": "gameState", "moves": "", "status": "resign"}),
    ]
    s = FakeSession("yfbot", game)
    # tiny movetime clamp so the test is fast; the clock LOGIC is what we verify
    cfg2 = lb.BotConfig(min_movetime_ms=50, max_movetime_ms=300, engine_cmd=RUST)
    bot = lb.LichessBot("tok", cfg2, session=s); bot._log = lambda *a, **k: None
    bot.bot_id = "yfbot"
    bot.play_game("G")
    mp = moves(s)
    ok = len(mp) == 1 and bool(re.match(r"^[a-h][1-8][a-h][1-8][qrbn]?$",
                                        mp[0].split("/move/")[-1]))
    check(f"{label}: posted exactly one legal move", ok)

print(f"\n=== Results: {'ALL PASS' if fails == 0 else str(fails)+' FAILED'} ===")
sys.exit(1 if fails else 0)
