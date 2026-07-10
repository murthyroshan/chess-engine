"""Offline tests for the LichessBot streaming/decision flow.

No token, no network: a FakeSession feeds canned NDJSON streams and records the
POSTs the bot makes, so we can assert it accepts/declines the right challenges,
plays a legal move only on its turn (both colours), honours a from-position FEN,
upgrades the account, and reports move errors — all deterministically.

The pure helpers (should_accept_challenge, clock_to_movetime, moves_to_board,
my_side) are covered in test_lens_lichess.py; this file covers the HTTP layer.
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
import io
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lichess_bot as lb

_fail = 0
def check(name, cond):
    global _fail
    print(f"  {'PASS' if cond else 'FAIL'}: {name}")
    if not cond:
        _fail += 1


class FakeResp:
    def __init__(self, lines=None, json_data=None, status=200, text=""):
        self._lines = lines or []
        self._json = json_data
        self.status_code = status
        self.text = text
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def iter_lines(self):
        for ln in self._lines:
            yield ln if isinstance(ln, (bytes, bytearray)) else ln.encode()
    def json(self): return self._json if self._json is not None else {}


class FakeSession:
    """Requests-style stand-in. `get` routes by URL; `post` records + returns a
    configurable status so we can exercise the move-rejected path."""
    def __init__(self, account_id="yfbot", event_lines=None, game_lines=None, post_status=200):
        self.account_id = account_id
        self.event_lines = event_lines or []
        self.game_lines = game_lines or []
        self.post_status = post_status
        self.headers = {}
        self.posts = []
    def get(self, url, stream=False, timeout=None):
        if url.endswith("/api/account"):
            return FakeResp(json_data={"id": self.account_id})
        if "/api/stream/event" in url:
            return FakeResp(lines=self.event_lines)
        if "/api/bot/game/stream/" in url:
            return FakeResp(lines=self.game_lines)
        return FakeResp(json_data={})
    def post(self, url, **kwargs):
        self.posts.append(url)
        self.last_post_kwargs = kwargs
        return FakeResp(status=self.post_status, text="err" if self.post_status >= 400 else "")


def nd(obj):  # one NDJSON line
    return json.dumps(obj)

def move_posts(sess):
    return [u for u in sess.posts if "/move/" in u]

def silence(bot):  # keep test output clean
    bot._log = lambda *a, **k: None

FAST = lb.BotConfig(min_movetime_ms=50, max_movetime_ms=60)  # ~1 shallow search/move


# ---------------------------------------------------------------- upgrade ---
print("-- upgrade_account --")
s = FakeSession()
bot = lb.LichessBot("tok", session=s); silence(bot)
ok = bot.upgrade_account()
check("upgrade posts to the upgrade endpoint",
      any(u.endswith("/api/bot/account/upgrade") for u in s.posts))
check("upgrade returns True on 200", ok is True)
s2 = FakeSession(post_status=400)
bot2 = lb.LichessBot("tok", session=s2); silence(bot2)
check("upgrade returns False on error", bot2.upgrade_account() is False)


# ------------------------------------------------------ challenge routing ---
print("-- run(): accept/decline challenges --")
accept_ev = nd({"type": "challenge", "challenge": {
    "id": "GOOD1", "variant": {"key": "standard"}, "rated": False,
    "timeControl": {"type": "clock", "limit": 300, "increment": 0}}})
decline_ev = nd({"type": "challenge", "challenge": {
    "id": "BAD1", "variant": {"key": "chess960"}, "rated": False,
    "timeControl": {"type": "clock", "limit": 300, "increment": 0}}})
s = FakeSession(event_lines=[accept_ev, decline_ev])
bot = lb.LichessBot("tok", session=s); silence(bot)
bot.run(reconnect=False)
check("accepts a standard casual challenge",
      any(u.endswith("/api/challenge/GOOD1/accept") for u in s.posts))
check("declines a chess960 challenge",
      any(u.endswith("/api/challenge/BAD1/decline") for u in s.posts))
check("sets bot_id from /api/account", bot.bot_id == "yfbot")


# ---------------------------------------------------- create_challenge -----
print("-- create_challenge (bot-vs-bot) --")
s = FakeSession()
bot = lb.LichessBot("tok", session=s); silence(bot)
ok = bot.create_challenge("maia1", clock_limit=300, clock_increment=3, rated=False)
check("posts to /api/challenge/<username>", any(u.endswith("/api/challenge/maia1") for u in s.posts))
check("sends clock + rated in the form data",
      s.last_post_kwargs.get("data", {}).get("clock.limit") == 300 and
      s.last_post_kwargs.get("data", {}).get("rated") == "false")
check("returns True on success", ok is True)


# ---------------------------------------------------- gameStart dispatch ---
print("-- run(): gameStart spawns a game worker --")
s = FakeSession(event_lines=[nd({"type": "gameStart", "game": {"id": "G123"}})])
bot = lb.LichessBot("tok", session=s); silence(bot)
started = []
bot._start_game = lambda gid: started.append(gid)   # avoid real thread in test
bot.run(reconnect=False)
check("gameStart routes to _start_game with the id", started == ["G123"])


# --------------------------------------------------- play_game: our turn ---
print("-- play_game: plays a legal move on our turn (White) --")
game = [
    nd({"type": "gameFull", "id": "Gw", "white": {"id": "yfbot"}, "black": {"id": "opp"},
        "initialFen": "startpos",
        "state": {"type": "gameState", "moves": "", "wtime": 60000, "btime": 60000,
                  "winc": 0, "binc": 0, "status": "started"}}),
    nd({"type": "gameState", "moves": "", "wtime": 60000, "btime": 60000,
        "winc": 0, "binc": 0, "status": "resign"}),   # terminal -> stop after 1 move
]
s = FakeSession(account_id="yfbot", game_lines=game)
bot = lb.LichessBot("tok", FAST, session=s); silence(bot); bot.bot_id = "yfbot"
bot.play_game("Gw")
mp = move_posts(s)
check("posted exactly one move as White", len(mp) == 1)
_uci = mp[0].split("/move/")[-1] if mp else ""
check("move URL is well-formed UCI", bool(re.match(r"^[a-h][1-8][a-h][1-8][qrbn]?$", _uci)))


print("-- play_game: our turn as Black --")
game = [
    nd({"type": "gameFull", "id": "Gb", "white": {"id": "opp"}, "black": {"id": "yfbot"},
        "initialFen": "startpos",
        "state": {"type": "gameState", "moves": "e2e4", "wtime": 60000, "btime": 60000,
                  "winc": 0, "binc": 0, "status": "started"}}),
    nd({"type": "gameState", "moves": "e2e4", "status": "mate"}),
]
s = FakeSession(account_id="yfbot", game_lines=game)
bot = lb.LichessBot("tok", FAST, session=s); silence(bot); bot.bot_id = "yfbot"
bot.play_game("Gb")
check("posted exactly one move as Black (after 1.e4)", len(move_posts(s)) == 1)


# ----------------------------------------------- play_game: not our turn ---
print("-- play_game: silent when it is not our turn --")
game = [
    nd({"type": "gameFull", "id": "Gx", "white": {"id": "opp"}, "black": {"id": "yfbot"},
        "initialFen": "startpos",
        "state": {"type": "gameState", "moves": "", "wtime": 60000, "btime": 60000,
                  "winc": 0, "binc": 0, "status": "started"}}),  # White(opp) to move
    nd({"type": "gameState", "moves": "", "status": "aborted"}),
]
s = FakeSession(account_id="yfbot", game_lines=game)
bot = lb.LichessBot("tok", FAST, session=s); silence(bot); bot.bot_id = "yfbot"
bot.play_game("Gx")
check("no move posted when it is the opponent's turn", len(move_posts(s)) == 0)


# ------------------------------------------------- play_game: initialFen ---
print("-- play_game: honours a from-position initialFen --")
# White to move, we are White, custom start FEN (K+Q vs K) -> must still find a move
fen = "8/8/8/4k3/8/8/4KQ2/8 w - - 0 1"
game = [
    nd({"type": "gameFull", "id": "Gf", "white": {"id": "yfbot"}, "black": {"id": "opp"},
        "initialFen": fen,
        "state": {"type": "gameState", "moves": "", "wtime": 60000, "btime": 60000,
                  "winc": 0, "binc": 0, "status": "started"}}),
    nd({"type": "gameState", "moves": "", "status": "resign"}),
]
s = FakeSession(account_id="yfbot", game_lines=game)
bot = lb.LichessBot("tok", FAST, session=s); silence(bot); bot.bot_id = "yfbot"
bot.play_game("Gf")
check("plays a move from a custom initialFen position", len(move_posts(s)) == 1)


# ------------------------------------------------- send_move error path ----
print("-- send_move: reports a rejected move without raising --")
s = FakeSession(post_status=400)
bot = lb.LichessBot("tok", session=s)
logged = []
bot._log = lambda m: logged.append(m)
bot.send_move("Gm", "e2e4")
check("rejected move is logged (not raised)",
      any("rejected" in m for m in logged) and any("/move/e2e4" in u for u in s.posts))


# ------------------------------------------- external engine (M8 bridge) ---
print("-- play_game: external UCI engine (Rust) --")
from ab_harness import find_engine_exe
_RUST_EXE = find_engine_exe()   # probes target/ AND target_dev/ builds
if _RUST_EXE:
    game = [
        nd({"type": "gameFull", "id": "Gr", "white": {"id": "yfbot"}, "black": {"id": "opp"},
            "initialFen": "startpos",
            "state": {"type": "gameState", "moves": "", "wtime": 60000, "btime": 60000,
                      "winc": 0, "binc": 0, "status": "started"}}),
        nd({"type": "gameState", "moves": "", "status": "resign"}),
    ]
    s = FakeSession(account_id="yfbot", game_lines=game)
    rust_cfg = lb.BotConfig(min_movetime_ms=50, max_movetime_ms=60, engine_cmd=_RUST_EXE)
    bot = lb.LichessBot("tok", rust_cfg, session=s); silence(bot); bot.bot_id = "yfbot"
    bot.play_game("Gr")
    mp = move_posts(s)
    check("external engine posted exactly one move", len(mp) == 1)
    _uci = mp[0].split("/move/")[-1] if mp else ""
    check("external engine move is well-formed UCI",
          bool(re.match(r"^[a-h][1-8][a-h][1-8][qrbn]?$", _uci)))
    _cl = lb.UciEngineClient(_RUST_EXE)   # spawn/handshake works standalone
    check("engine handshake works standalone", _cl._proc.poll() is None)
    _cl.quit()
    check("engine subprocess exits on quit", _cl._proc.poll() is not None)
else:
    print("  SKIP: Rust engine not built (engine/target*/release/yourfish.exe)")


# ------------------------------------------------------- chat commands -----
print("-- chat_command_reply (pure) --")
bot = lb.LichessBot("tok", session=FakeSession()); silence(bot)
check("!help lists the commands", "!eval" in (bot.chat_command_reply("!help") or ""))
_r = bot.chat_command_reply("!engine") or ""
check("!engine describes the engine", "Rust" in _r)
check("!engine has no repo link", "github" not in _r.lower() and "http" not in _r.lower())
class _FakeCl:
    def last_eval(self): return "+0.42 for me (depth 12)"
check("!eval relays the engine's last eval",
      bot.chat_command_reply("!eval", _FakeCl()) == "+0.42 for me (depth 12)")
check("!eval degrades gracefully without an engine",
      "ask again" in (bot.chat_command_reply("!eval") or "").lower())
check("case/whitespace tolerant", bot.chat_command_reply("  !HELP ") is not None)
check("non-commands stay silent", bot.chat_command_reply("nice move!") is None)

print("-- UciEngineClient.last_eval parsing --")
class _DummyEng: pass
_cl = lb.UciEngineClient.__new__(lb.UciEngineClient)
_cl._eng = _DummyEng()
_cl._eng.last_info = "info depth 14 seldepth 20 score cp 35 nodes 9000 pv e2e4"
check("parses a cp score", _cl.last_eval() == "+0.35 for me (depth 14)")
_cl._eng.last_info = "info depth 22 score mate 3 pv f7f8q"
check("parses a mate score", "mate in 3 for me" in (_cl.last_eval() or ""))
_cl._eng.last_info = "info depth 22 score mate -2 pv e8f8"
check("parses a mate-against score", "against me" in (_cl.last_eval() or ""))
_cl._eng.last_info = ""
check("None when no info line was captured", _cl.last_eval() is None)

print("-- kibitz_line (spectator commentary, pure) --")
st = {}
check("first cp result is silent (no baseline yet)",
      lb.kibitz_line(st, "cp", 20, 12, True) is None)
check("small change stays silent", lb.kibitz_line(st, "cp", 80, 12, True) is None)
_m = lb.kibitz_line(st, "cp", 260, 14, True)
check(">=150cp swing produces a line", _m is not None and "+0.80" in _m and "+2.60" in _m)
st2 = {}
lb.kibitz_line(st2, "cp", 100, 10, False)          # we are Black: stm +100 = White -1.00
_m2 = lb.kibitz_line(st2, "cp", 300, 10, False)    # stm +300 = White -3.00 -> swing 2.00
check("black POV flips the reported sign", _m2 is not None and "-1.00" in _m2 and "-3.00" in _m2)
st3 = {}
check("mate found announces once",
      lb.kibitz_line(st3, "mate", 4, 20, True) == "Found it — mate in 4. 🐟")
check("mate not re-announced", lb.kibitz_line(st3, "mate", 3, 20, True) is None)
check("mate AGAINST us stays classy-silent",
      lb.kibitz_line({}, "mate", -3, 20, True) is None)

print("-- play_game: chatLine handling --")
game = [
    nd({"type": "gameFull", "id": "Gc", "white": {"id": "opp"}, "black": {"id": "yfbot"},
        "initialFen": "startpos",
        "state": {"type": "gameState", "moves": "", "wtime": 60000, "btime": 60000,
                  "winc": 0, "binc": 0, "status": "started"}}),  # opp to move -> we stay silent
    nd({"type": "chatLine", "username": "Opp", "text": "!engine", "room": "player"}),
    nd({"type": "chatLine", "username": "YFBot", "text": "!help", "room": "player"}),  # ourselves
    nd({"type": "chatLine", "username": "Opp", "text": "gl hf", "room": "player"}),    # not a command
    nd({"type": "gameState", "moves": "", "status": "aborted"}),
]
s = FakeSession(account_id="yfbot", game_lines=game)
chat_texts = []
_orig_post = s.post
def _rec_post(url, **kw):
    if url.endswith("/chat"):
        chat_texts.append(kw.get("data", {}).get("text", ""))
    return _orig_post(url, **kw)
s.post = _rec_post
bot = lb.LichessBot("tok", FAST, session=s); silence(bot); bot.bot_id = "yfbot"
bot.play_game("Gc")
check("greets on gameFull", any(t.startswith("Hi! YourFish") for t in chat_texts))
check("answers the opponent's !engine", any("Rust" in t for t in chat_texts))
check("ignores our own !help message", not any(t.startswith("Commands:") for t in chat_texts))
check("stays silent on plain chatter", not any("gl hf" in t for t in chat_texts))
check("says gg when the game ends", any("Good game" in t for t in chat_texts))
check("no repo link in any chat message",
      all("github" not in t.lower() and "http" not in t.lower() for t in chat_texts))
check("chatLine never triggers a move", len(move_posts(s)) == 0)


print(f"\n=== Results: {'all passed' if _fail == 0 else str(_fail) + ' FAILED'} ===")
sys.exit(1 if _fail else 0)
