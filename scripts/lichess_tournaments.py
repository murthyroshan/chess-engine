"""Tournament watcher: auto-join bot arenas that suit YourFish.

Polls the arena schedules of the teams we belong to, and joins any tournament
that matches our profile. Tournament games then arrive on the bot's normal
event stream, so lichess_bot plays them with no changes.

WHAT IT JOINS (all must hold):
  - standard chess, arena (team battles are arenas too)
  - estimated duration (initial + 40*inc) >= MIN_EST_S: NO BULLET. Our time
    manager and search need real seconds; in 1+0 we get slaughtered.
  - starts within JOIN_WINDOW_S, or is already running with >= MIN_LEFT_S left
  - not already joined

WHY A WATCHER: lichess pairs you continuously inside an arena for its whole
duration, so joining once is enough - the bot then plays back-to-back games
until the clock runs out. We deliberately do NOT run the challenge marathon
at the same time (one game at a time on this hardware).

Env:
  YOURFISH_TOURNEY_MIN_EST_S   default 240  (>= ~3+1; bullet excluded)
  YOURFISH_TOURNEY_MAX_INIT_S  default 900  (skip absurdly long TCs)
  YOURFISH_TOURNEY_POLL_S      default 300
Run detached; logs to stdout.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKEN = open(os.path.join(REPO, "lichess_token.txt"), encoding="utf-8").read().strip()
TEAMS = ("lichess-bots", "bot-battle-players", "bots-arena-tournaments")
MIN_EST_S = int(os.environ.get("YOURFISH_TOURNEY_MIN_EST_S", "240"))
MAX_INIT_S = int(os.environ.get("YOURFISH_TOURNEY_MAX_INIT_S", "900"))
JOIN_WINDOW_S = 600          # join up to 10 min before the start
MIN_LEFT_S = 600             # or mid-tournament if >=10 min remain
POLL_S = int(os.environ.get("YOURFISH_TOURNEY_POLL_S", "300"))
TG_TOKEN = os.environ.get("TG_TOKEN", "")
TG_CHAT = os.environ.get("TG_CHAT", "")

H = {"Authorization": f"Bearer {TOKEN}"}
joined = set()


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def tg(text):
    if not TG_TOKEN or not TG_CHAT:
        return
    try:
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
            data=json.dumps({"chat_id": TG_CHAT, "text": text}).encode(),
            headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=20)
    except Exception as e:  # noqa: BLE001
        log(f"telegram failed: {e!r}")


def team_arenas(team):
    """Recent + upcoming arenas of a team (ndjson)."""
    try:
        req = urllib.request.Request(
            f"https://lichess.org/api/team/{team}/arena?max=30",
            headers={**H, "Accept": "application/x-ndjson"})
        raw = urllib.request.urlopen(req, timeout=25).read().decode().strip()
        return [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
    except Exception as e:  # noqa: BLE001
        log(f"{team}: arena fetch failed ({e!r})")
        return []


def suitable(t):
    """Do we want this tournament? Returns (ok, reason)."""
    # `variant` comes back as an object ({"key": "standard", ...}) on the arena
    # list endpoint but as a bare string elsewhere - handle both.
    var = t.get("variant") or "standard"
    if isinstance(var, dict):
        var = var.get("key", "standard")
    if var != "standard":
        return False, f"variant {var}"
    clock = t.get("clock") or {}
    init = int(clock.get("limit") or 0)
    inc = int(clock.get("increment") or 0)
    est = init + 40 * inc
    if est < MIN_EST_S:
        return False, f"too fast ({init}+{inc}, est {est}s)"
    if init > MAX_INIT_S:
        return False, f"too slow ({init}+{inc})"
    now = time.time()
    starts = (t.get("startsAt") or 0) / 1000.0
    status = t.get("status")          # 10 created, 20 started, 30 finished
    if status == 30:
        return False, "finished"
    if status == 20:
        finishes = starts + (t.get("minutes") or 0) * 60
        if finishes - now < MIN_LEFT_S:
            return False, "ending soon"
        return True, f"running, {int((finishes-now)/60)} min left"
    if starts - now > JOIN_WINDOW_S:
        return False, f"starts in {int((starts-now)/60)} min"
    return True, f"starts in {max(0, int((starts-now)/60))} min"


def join(t):
    tid = t["id"]
    data = {}
    if t.get("teamBattle") or t.get("teamMember"):
        # Team battles need the team we are representing.
        tb = t.get("teamBattle") or {}
        teams = tb.get("teams") or []
        mine = [x for x in TEAMS if x in teams]
        if mine:
            data["team"] = mine[0]
    body = urllib.parse.urlencode(data).encode() if data else b""
    req = urllib.request.Request(f"https://lichess.org/api/tournament/{tid}/join",
                                 data=body, headers=H, method="POST")
    try:
        r = urllib.request.urlopen(req, timeout=20)
        ok = r.status == 200
    except urllib.error.HTTPError as e:
        log(f"join {tid} FAILED {e.code}: {e.read().decode()[:120]}")
        return False
    except Exception as e:  # noqa: BLE001
        log(f"join {tid} error: {e!r}")
        return False
    if ok:
        joined.add(tid)
        clock = t.get("clock") or {}
        msg = (f"joined arena '{t.get('fullName', tid)}' "
               f"({clock.get('limit', 0)//60}+{clock.get('increment', 0)}, "
               f"{t.get('minutes', '?')} min) - lichess.org/tournament/{tid}")
        log(msg)
        tg("YourFish: " + msg)
    return ok


def main():
    log(f"tournament watcher up: teams={','.join(TEAMS)} "
        f"min_est={MIN_EST_S}s max_init={MAX_INIT_S}s poll={POLL_S}s")
    while True:
        seen = 0
        for team in TEAMS:
            for t in team_arenas(team):
                tid = t.get("id")
                if not tid or tid in joined:
                    continue
                seen += 1
                ok, why = suitable(t)
                if ok:
                    clock = t.get("clock") or {}
                    log(f"candidate: {t.get('fullName', tid)[:44]} "
                        f"({clock.get('limit', 0)//60}+{clock.get('increment', 0)}) "
                        f"- {why}")
                    join(t)
        if seen == 0:
            log("no new arenas in team schedules")
        time.sleep(POLL_S)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
