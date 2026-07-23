"""Lichess marathon v8 — 30 LOW / 40 MEDIUM / 30 HIGH, 2 boards, polite.

Measured on this machine (i3-1115G4, 2C/4T): 2 concurrent engines lose
only ~18% nps (fine); 3 lose 37% + swap risk -> MAX_PAR stays 2, engine
Hash trimmed to 128MB each via YOURFISH_HASH_MB (set by the launcher).

Politeness (the yesterday lesson): 60s between challenge attempts,
20-min backoff when WE get 429, 30-min per-opponent retry cooldown,
strict no-repeat since 2026-07-07 07:00 UTC. Games in progress are never
interrupted; incoming challenges are accepted while capacity remains.

Tier progress counts games vs the band's rating range since TODAY 07:00
UTC (lichess's own history is the source of truth, so restarts can't
corrupt the ladder). Daily stop: 100 games in the trailing 24h.
"""
import datetime
import json
import os
import sys
import threading
import time

REPO = r"C:\Users\tolet\Documents\antigravity\jolly-franklin"
sys.path.insert(0, REPO)
os.chdir(REPO)
import requests

import lichess_bot as lb

START = datetime.datetime.now()
FAILSAFE_HOURS = 14
MAX_GAMES_24H = 100
CHALLENGE_CADENCE_S = int(os.environ.get("YOURFISH_CHALLENGE_GAP_S", "240"))
OPP_COOLDOWN_S = 5400   # 90 min: rotate through the whole pool before repeating
                        # a bot (avoids re-hitting daily-capped opponents)
NOREPEAT_EPOCH_MS = int(datetime.datetime(2026, 7, 7, 7, 0,
                        tzinfo=datetime.timezone.utc).timestamp() * 1000)


_LAUNCH_EPOCH_MS = int(time.time() * 1000)

# Revenge matches (user 2026-07-23): alternate one normal challenge with one
# against somebody who has beaten us and has not been beaten since. Both are
# rebuilt from lichess history on every refresh, so they are always accurate
# and there is no local state to drift.
#   REVENGE  {opponent name: unix seconds of their most recent win over us}
#   POOL_ALL {lowercase name: (name, blitz rating)} — every online bot, NOT
#            band-filtered, because revenge ignores the band.
REVENGE = {}
POOL_ALL = {}
#   POOL_PERFS {lowercase name: {"bullet"/"blitz"/"rapid"/"classical": rating}}
POOL_PERFS = {}


def _ladder_epoch_ms():
    """Tier quotas count games played SINCE THIS LAUNCH (fresh session start).

    History: the epoch was a HARDCODED date (2026-07-08 02:00) despite claiming
    'today', so after four days the counters read 60/60 and 40/40, and the
    marathon declared DAY TARGET REACHED and retired a healthy bot mid-morning
    (2026-07-12; review finding #6). A rolling 24h window fixed the staleness,
    but still carried last night's games into today's quota (med opened at
    22/60). User wants each session to start from zero, so the epoch is the
    process launch. MAX_GAMES_24H (100) still guards the true 24h volume, so
    restarting cannot spam lichess.
    """
    return _LAUNCH_EPOCH_MS

# Ladder (2026-07-11 midday, user): MEDIUM ONLY. The HIGH experiment (2000-
# 2400) went 0-1-1 in an hour - SEE's +72 is vs our old self, not vs 2200s.
# Outgoing capped at 2000 again; LOW stays as the dry-band fallback.
# 2026-07-12 (user): nothing below 1500 - sub-1500 games teach us nothing
# and barely move the rating. FLOOR applies to the pool, the low band and
# the dry-band fallback alike.
# 2026-07-12 eve (user): "if no-one accepts go for a bit lower ones" - the
# 1700-2200 band went dry at peak (daily-cap + silent decliners). Two-stage
# fallback: 2 declines -> 1500, 5 declines -> HARD_FLOOR. Only the *fallback*
# reaches down there; the primary band is still 1700+.
FLOOR = 1500        # user 2026-07-19 (5th): lower for acceptance, 1500-2000
HARD_FLOOR = 1500   # user 2026-07-19: floor is 1500
# 2026-07-21 (user): ceiling 2100 -> 2200. The yfT80 net shipped (+203 Elo over
# the old champion) and the old 2050-2100 wall broke immediately: 5-0 post-deploy
# including MATES vs frostwolf-r (2062) and Boosted_Maia_1900 (2092) in blitz.
# The 2100 cap now under-matches us, so raise both the outgoing band and the
# incoming cap to 2200.
# 2026-07-23 (user): ceiling 2200 -> 2500. A 52-game sweep scored 83.9% vs
# 1800-1999 and 84.4% vs 2000-2199 — FLAT across 400 rating points, i.e. the
# whole band is below our level and tells us nothing about where we are weak.
# Only 2 of 52 games were above 2200, so the six losses we had to diagnose from
# were a random tail rather than a signal. Raising the cap is both a rating
# lever and a MEASUREMENT fix: you cannot study losses you never play.
# 2026-07-23 LATER (user): 2500 -> 2300. The first four games at the raised cap
# were all vs 2333-2377 and went 2W-2L, but the losses taught us nothing: one
# was bullet (1+3) where we are structurally weakest, and both were one-sided
# rather than close. A 2400 opponent does not produce an INFORMATIVE loss, just
# a beating. 2200-2300 is the band where we are competitive enough that a loss
# points at something specific.
# 2026-07-23 (user): "enemy rating should be less than 2300" — PRO_HI is an
# INCLUSIVE bound everywhere it is used (pool filter `blitz <= PRO_HI`, incoming
# gate `crating > PRO_HI`), so 2300 itself would still have been played. 2299
# makes it strictly under 2300.
LOW_HI, MED_HI, PRO_HI = 1800, 2200, 2299
# 2026-07-12 (user): band widened to 1700-2200. The old 2000 ceiling was set
# when we were 0-4-1 against 2000+; since then the soundness bundle (+161) and
# the contempt fix landed, and today we have mated a 2000, a 1952 and a 1924.
# The cap was also starving the pool at peak hours (popular bots hit lichess's
# 100-games-per-day bot cap). LOW stays as the automatic fallback when the
# band is dry.
# 2026-07-12 (user): warm-up dropped - we're 8-0 and mating 1900s, the
# confidence games have served their purpose. Straight to 1700-2200; the
# 1500-1700 band survives only as the automatic dry-band fallback.
# 2026-07-23 (user): HIGH gets a real quota. It was 0, which made the
# `high_n < HIGH_NEED` branch dead code — the tier could never be chosen, so
# raising PRO_HI would only have widened the pool and the INCOMING cap while
# outgoing challenges stayed capped at MED_HI. That is why just 2 of 52 games
# were above 2200, and both were incoming. HIGH is tried first now but is
# self-limiting: the branch also requires a fresh 2200+ bot to be online, and
# falls through to MEDIUM the moment none is, so a thin top band cannot stall
# the session.
LOW_NEED, MED_NEED, HIGH_NEED = 0, 40, 40

# Outgoing-challenge time-control rotation: the bot now SENDS rapid and
# classical too, not just blitz. Weighted toward blitz (most games per hour);
# classical is rare (30+0 runs 30-60 min and ties up a board). Incoming
# rapid/classical were already accepted. (clock_limit_s, increment_s, label)
TIME_CONTROLS = [
    (300, 3, "blitz"),       # 5+3
    (180, 2, "blitz"),       # 3+2
    (300, 3, "blitz"),       # 5+3
    (600, 0, "rapid"),       # 10+0
    (900, 10, "rapid"),      # 15+10
    (300, 3, "blitz"),       # 5+3
    (1800, 0, "classical"),  # 30+0
]


def fetch_history():
    """(faced opponents, games last 24h, low/med/high since ladder epoch,
    last_faced {opponent_id: unix seconds of most recent game}).

    Also refreshes REVENGE (opponents who have beaten us and not been beaten
    since) from the SAME response — no extra API call.

    2026-07-23: this had been failing SILENTLY. The request carried no
    Authorization header, and unauthenticated access to this endpoint now
    returns an error; `requests` does not raise on 4xx, so the error body was
    parsed as if it were game data and yielded zero games. The except branch
    never fired, so nothing was ever logged. Symptom in the log: faced=0
    despite 274 games of history (earlier runs read faced=114..120).

    That silently disabled three safety mechanisms at once — the 100-games-per
    -24h cap, the 90-minute per-opponent cooldown, and the tier quota counts.
    Hence both the token and the explicit status check below.
    """
    global REVENGE
    played, total24, low, med, high = set(), 0, 0, 0, 0
    faced_at = {}
    last_loss, last_win = {}, {}
    day_ago_ms = int((time.time() - 86400) * 1000)
    try:
        r = requests.get("https://lichess.org/api/games/user/yourfishbot",
                         params={"max": 250, "since": NOREPEAT_EPOCH_MS,
                                 "moves": "false"},
                         headers={"Accept": "application/x-ndjson",
                                  "Authorization": f"Bearer {token}"}, timeout=25)
        r.raise_for_status()   # never parse an error body as if it were games
        for line in r.iter_lines():
            if not line:
                continue
            g = json.loads(line)
            players = g.get("players") or {}
            white = ((players.get("white") or {}).get("user") or {}).get("name", "")
            opp_side = "black" if white.lower() == "yourfishbot" else "white"
            opp = (players.get(opp_side) or {})
            name = ((opp.get("user") or {}).get("name")) or ""
            if name:
                played.add(name)
                end_s = (g.get("lastMoveAt") or g.get("createdAt", 0)) / 1000.0
                k = name.lower()
                faced_at[k] = max(faced_at.get(k, 0), end_s)
                # Revenge bookkeeping: an opponent counts as UNAVENGED while
                # their last win over us is more recent than our last win over
                # them. Deriving it from history each refresh means no state
                # file to corrupt and no way to "forget" a loss.
                winner = g.get("winner")          # 'white'|'black', absent = draw
                us = "white" if opp_side == "black" else "black"
                if winner == us:
                    last_win[name] = max(last_win.get(name, 0), end_s)
                elif winner:
                    last_loss[name] = max(last_loss.get(name, 0), end_s)
            created = g.get("createdAt", 0)
            if created >= day_ago_ms:
                total24 += 1
            if created >= _ladder_epoch_ms():
                oppr = opp.get("rating") or 0
                if oppr < LOW_HI:
                    low += 1
                elif oppr < MED_HI:
                    med += 1
                else:
                    high += 1
        REVENGE = {n: t for n, t in last_loss.items() if t > last_win.get(n, 0)}
        if REVENGE:
            print(f"[marathon] revenge list: {len(REVENGE)} unavenged "
                  f"opponent(s)", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[marathon] history fetch failed: {e!r}", flush=True)
    return played, total24, low, med, high, faced_at


def fetch_pool():
    """Online bots inside the band, plus POOL_ALL = every online bot.

    POOL_ALL exists for revenge picks: our oldest unavenged opponent
    (DavidsGuterBot, 1319) sits far below FLOOR, so a band-filtered pool could
    never reach them. Revenge ignores the FLOOR for that reason, but not the
    ceiling.

    POOL_PERFS holds each bot's per-speed ratings so the ceiling can be checked
    against the speed we are actually about to play, not just blitz.
    """
    global POOL_ALL, POOL_PERFS
    out = []
    allbots = {}
    allperfs = {}
    try:
        r = requests.get("https://lichess.org/api/bot/online?nb=300", stream=True,
                         timeout=20)
        for line in r.iter_lines():
            if not line:
                continue
            d = json.loads(line)
            name = d.get("username") or (d.get("id") or "")
            perfs = d.get("perfs") or {}
            blitz = (perfs.get("blitz") or {}).get("rating") or 0
            # Pool reaches down to HARD_FLOOR so the dry-band fallback has
            # somebody to call; band selection still starts at 1700.
            if name and name.lower() != "yourfishbot":
                allbots[name.lower()] = (name, blitz)
                # Per-speed ratings, because the band is checked against BLITZ
                # while the TC rotation may then pick rapid or classical. On
                # 2026-07-23 that put us against cutecassia -- blitz 2284, under
                # the 2299 cap, so admitted -- at 15+10 rapid, where they are
                # 2485. The cap was enforced on a rating we did not play at.
                allperfs[name.lower()] = {
                    k: (perfs.get(k) or {}).get("rating") or 0
                    for k in ("bullet", "blitz", "rapid", "classical")}
                if HARD_FLOOR <= blitz <= PRO_HI:
                    out.append((name, blitz))
    except Exception as e:  # noqa: BLE001
        print(f"[marathon] pool fetch failed: {e!r}", flush=True)
    if allbots:
        POOL_ALL = allbots
        POOL_PERFS = allperfs
    return out


token = open(os.path.join(REPO, "lichess_token.txt"), encoding="utf-8").read().strip()
# ONE game at a time (2026-07-10): playing 2 rated blitz games concurrently on
# this 2C/4T box split the engine's CPU exactly when precision mattered — we
# lost BOTH (RedwoodBot rematch + DeMen100ns) in the same window. Quality over
# throughput; supply is fine now that casual-mixing works.
MAX_PAR = 1

# --- persistent per-opponent cooldown state (survives restarts) --------------
# The 90-min rotation used to be outgoing-only AND in-memory: restarts wiped
# last_try, and INCOMING challenges (e.g. RedwoodBot re-matching us) bypassed
# the cooldown entirely. Fixed 2026-07-10: last_try/last_faced persist to
# marathon_state.json, and should_accept_challenge is wrapped so incoming
# challengers we faced within OPP_COOLDOWN_S are declined too.
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "marathon_state.json")


def _load_marathon_state():
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            d = json.load(f)
        return dict(d.get("last_try") or {}), dict(d.get("last_faced") or {})
    except Exception:
        return {}, {}


def _save_marathon_state():
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump({"last_try": last_try, "last_faced": last_faced}, f)
    except Exception:
        pass


last_try, last_faced = _load_marathon_state()

_orig_accept = lb.should_accept_challenge


def _cooldown_accept(challenge, cfg=None):
    """Incoming challenges honour the SAME rating band we hunt in, plus the
    per-opponent rotation cooldown.

    2026-07-12 (user): an old rule accepted any rated challenge from an 1800+
    peer "cooldown bypassed" - written during the challenge drought, when any
    rated game was welcome. It let neryba (2328) in during a LOW warm-up
    session, against the ladder the user asked for. Incoming is now capped at
    PRO_HI like outgoing: we choose our opponents, they don't choose us.
    """
    try:
        challenger = challenge.get("challenger") or {}
        cid = (challenger.get("id") or "").lower()
        crating = challenger.get("rating") or 0
        if cid and crating > PRO_HI:
            print(f"[marathon] declining incoming {cid} ({crating}): above our "
                  f"band (cap {PRO_HI})", flush=True)
            return False
        if cid:
            since = time.time() - last_faced.get(cid, 0)
            if since < OPP_COOLDOWN_S:
                print(f"[marathon] declining incoming {cid}: faced them "
                      f"{since / 60:.0f}min ago (rotation cooldown "
                      f"{OPP_COOLDOWN_S // 60}min)", flush=True)
                return False
    except Exception:
        pass
    ok = _orig_accept(challenge, cfg)
    if ok:
        try:
            cid = ((challenge.get("challenger") or {}).get("id") or "").lower()
            if cid:
                last_faced[cid] = time.time()
                _save_marathon_state()
        except Exception:
            pass
    return ok


lb.should_accept_challenge = _cooldown_accept

cfg = lb.BotConfig(engine_cmd=os.path.join("engine", "target", "release",
                                           "yourfish.exe") + " --nnue yf_sf5M_s284.nnue",
                   accept_rated=True, max_movetime_ms=4000,
                   max_concurrent_games=MAX_PAR, move_overhead_ms=500)
bot = lb.LichessBot(token, cfg)
threading.Thread(target=bot.run, daemon=True).start()
time.sleep(6)

played, total24, low_n, med_n, high_n, _lf = fetch_history()
for _k, _v in _lf.items():
    last_faced[_k] = max(last_faced.get(_k, 0), _v)
_save_marathon_state()
pool = fetch_pool()
print(f"[marathon] v8 resume: 24h={total24} low={low_n}/{LOW_NEED} "
      f"med={med_n}/{MED_NEED} high={high_n}/{HIGH_NEED} "
      f"faced={len(played)} pool={len(pool)}", flush=True)
consec_fail = 0
last_tier = None
last_fetch = time.time()
prev_active = set()
challenge_n = 0

# --- acceptance-biased challenging: prefer bots that actually accept us -------
import json as _json

ACCEPT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "accept_scores.json")


def _load_accept():
    try:
        with open(ACCEPT_FILE, encoding="utf-8") as f:
            return _json.load(f)
    except Exception:
        return {}


def _save_accept(d):
    try:
        with open(ACCEPT_FILE, "w", encoding="utf-8") as f:
            _json.dump(d, f)
    except Exception:
        pass


accept_score = _load_accept()
for _n in ("maia1", "maia5", "maia9"):      # known reliable auto-accepters (seed)
    accept_score.setdefault(_n, 6)


def _akey(p):
    return -accept_score.get(p[0].lower(), 0)


while True:
    now = datetime.datetime.now()
    if (now - START).total_seconds() > FAILSAFE_HOURS * 3600 and not bot._active:
        print("[marathon] failsafe reached", flush=True)
        break
    active = set(bot._active)
    if prev_active - active:          # a game just finished: refresh the truth
        played, total24, low_n, med_n, high_n, _lf = fetch_history()
        for _k, _v in _lf.items():
            last_faced[_k] = max(last_faced.get(_k, 0), _v)
        _save_marathon_state()
        print(f"[marathon] ladder: 24h={total24} low={low_n}/{LOW_NEED} "
              f"med={med_n}/{MED_NEED} high={high_n}/{HIGH_NEED} "
              f"({len(active)} running)", flush=True)
    prev_active = active
    if len(active) >= MAX_PAR:
        time.sleep(8)
        continue
    done_all = (low_n >= LOW_NEED and med_n >= MED_NEED and high_n >= HIGH_NEED)
    if (total24 >= MAX_GAMES_24H or done_all) and not active:
        print(f"[marathon] DAY TARGET REACHED 24h={total24} "
              f"low={low_n} med={med_n} high={high_n}", flush=True)
        break
    if total24 >= MAX_GAMES_24H:
        time.sleep(8)
        continue

    def fresh(band_lo, band_hi):
        # 2026-07-10: the strict never-repeat (`played`) exhausted the pool
        # (52 of ~61 online bots faced -> FILL games vs 971s). The 90-min
        # cooldown IS the rotation now: variety guaranteed, permanent
        # exclusion retired. (Moved above tier pick 2026-07-11 so HIGH can
        # be chosen by actual availability, not just quota.)
        now_ = time.time()
        return [p for p in pool
                if band_lo <= p[1] < band_hi
                and now_ - last_try.get(p[0], 0) > OPP_COOLDOWN_S
                and now_ - last_faced.get(p[0].lower(), 0) > OPP_COOLDOWN_S]

    # 2026-07-11 (user): mainly MEDIUM, but take HIGH (2000-2400) whenever a
    # fresh candidate is actually online; LOW only as fallback. Scarcity +
    # the 90-min cooldown keep HIGH from crowding out the medium diet.
    # 2026-07-12 (user): WARM-UP FIRST - the session opens on LOW (10 games,
    # "for confidence"), then switches to MEDIUM for the rest.
    if high_n < HIGH_NEED and fresh(MED_HI, PRO_HI + 1):
        tier, lo, hi = "HIGH", MED_HI, PRO_HI + 1
    elif low_n < LOW_NEED:
        tier, lo, hi = "LOW", FLOOR, LOW_HI
    elif med_n < MED_NEED:
        tier, lo, hi = "MEDIUM", LOW_HI, MED_HI
    else:
        time.sleep(15)
        continue
    if tier != last_tier:
        print(f"[marathon] TIER {tier} ({lo}-{hi}) low={low_n}/{LOW_NEED} "
              f"med={med_n}/{MED_NEED} high={high_n}/{HIGH_NEED}", flush=True)
        last_tier = tier
    if consec_fail >= 20:
        print("[marathon] 20 straight failures - cooling off 15 min", flush=True)
        time.sleep(900)
        consec_fail = 0
        pool = fetch_pool()
        last_fetch = time.time()
        continue

    mid = (lo + min(hi, PRO_HI)) / 2
    # 2026-07-12 (user): responsive fallback. The band-dry FILL below only fires
    # once EVERY bot in the band is on cooldown, which takes ~10 declines. After
    # 3 straight declines, widen down to FLOOR right away so a quiet band never
    # stalls the session - the games are still 1500+, just not all 1700+.
    if consec_fail >= 5:
        band_lo = HARD_FLOOR
    elif consec_fail >= 2:
        band_lo = FLOOR
    else:
        band_lo = lo
    if consec_fail in (2, 5):
        print(f"[marathon] {consec_fail} declines in a row - widening down "
              f"to {band_lo}", flush=True)
    # Prefer bots that actually accept us (learned + maia seed), then rating fit.
    cands = sorted(fresh(band_lo, hi), key=lambda p: (_akey(p), abs(p[1] - mid)))

    # --- Revenge alternation (user 2026-07-23) ----------------------------
    # Every SECOND challenge goes to somebody who has beaten us and has not
    # been beaten since, oldest grudge first (DavidsGuterBot, 2026-07-04, is
    # the first). If nobody on the list is online and off cooldown this
    # silently falls through to the normal pick, so it can never stall the
    # session -- and an unaccepted challenge just rotates on as usual.
    #
    # 2026-07-23 FIX: revenge originally ignored the rating band on the theory
    # that "revenge is about who beat us, not their rating". That was wrong --
    # it challenged styx_reckless (3007), 700 points above the cap the user had
    # just set, because they beat us on 2026-07-08. The band is a hard limit,
    # not a preference; an unavenged opponent who has since climbed out of our
    # range simply stays unavenged. Only the FLOOR is still ignored, so an old
    # grudge below 1500 (DavidsGuterBot, 1319) is still reachable.
    revenge_pick = None
    if challenge_n % 2 == 1 and REVENGE:
        now_r = time.time()
        avail = []
        for name, lost_at in REVENGE.items():
            ent = POOL_ALL.get(name.lower())
            if not ent:
                continue                       # not online right now
            if ent[1] > PRO_HI:
                continue                       # above the band: never, not even for revenge
            if now_r - last_try.get(ent[0], 0) <= OPP_COOLDOWN_S:
                continue                       # challenged them too recently
            if now_r - last_faced.get(name.lower(), 0) <= OPP_COOLDOWN_S:
                continue                       # played them too recently
            avail.append((lost_at, ent))
        if avail:
            avail.sort(key=lambda x: x[0])     # oldest unavenged grudge first
            revenge_pick = avail[0][1]
            print(f"[marathon] REVENGE pick: {revenge_pick[0]} "
                  f"({revenge_pick[1]}) - beat us "
                  f"{(time.time() - avail[0][0]) / 86400:.1f}d ago", flush=True)
            cands = [revenge_pick] + [c for c in cands if c[0] != revenge_pick[0]]
    # 2026-07-11 (user): exploration picks - bots we have never faced or
    # challenged try first, so the pool keeps widening instead of cycling the
    # same proven accepters every cooldown lap.
    # 2026-07-12 (user): "even try new bots, not the same ones every day" -
    # flipped from 1-in-3 to 2-of-3 exploration; every 3rd challenge still
    # goes to a proven accepter so game flow never dries up on decliners.
    # `revenge_pick is None` guard: exploration promotes never-faced bots to the
    # front, and a revenge target is BY DEFINITION already faced, so without
    # this the revenge pick would be displaced on every exploration turn and
    # the alternation would never actually fire.
    if revenge_pick is None and challenge_n % 3 != 2 and cands:
        never = [p for p in cands
                 if p[0].lower() not in accept_score
                 and p[0].lower() not in last_faced]
        if never:
            print(f"[marathon] exploration pick: {never[0][0]} ({never[0][1]})",
                  flush=True)
            cands = never + [p for p in cands if p not in never]
    fill = False
    if not cands:                     # band dry -> FILL from anyone eligible
        cands = sorted(fresh(HARD_FLOOR, hi), key=lambda p: (_akey(p), -p[1]))
        fill = bool(cands)
    if not cands:
        if time.time() - last_fetch > 180:
            pool = fetch_pool()
            last_fetch = time.time()
        else:
            time.sleep(45)
        continue
    name, rating = cands[0]
    if fill:
        print(f"[marathon] FILL game (tier {tier} dry): {name} ({rating})",
              flush=True)
    last_try[name] = time.time()
    _save_marathon_state()
    tc_lim, tc_inc, tc_label = TIME_CONTROLS[challenge_n % len(TIME_CONTROLS)]
    # Supply fix (2026-07-10): most bots DECLINE our rated challenges at the
    # rating gap, and the reliable auto-accepters are daily-capped. So send
    # mostly CASUAL (accepted far more often) with ~1-in-3 rated so our real
    # rating still moves when a reliable bot is available/uncapped.
    # 2026-07-10 (user): rapid/classical go RATED always (build real ratings
    # there); blitz keeps the accept-friendly 1-in-3 rated mix.
    # 2026-07-12 (user): "try going for rated - most matches I see are casual".
    # Everything RATED by default; a bot that has repeatedly declined us
    # (accept_score <= -2) gets a casual offer instead, since casual is what
    # the accept-shy ones actually take (the 2026-07-10 supply fix).
    rated = tc_label != "blitz" or accept_score.get(name.lower(), 0) > -2
    # The band was checked against BLITZ, but the TC rotation may have just
    # picked rapid or classical, where this opponent can be far stronger.
    # 2026-07-23: cutecassia passed at blitz 2284 (under the 2299 cap) and we
    # then challenged them at 15+10 rapid, where they are 2485. Re-check the
    # ceiling against the speed we are ACTUALLY about to play, and skip rather
    # than play someone the user has excluded. Unknown rating (0) is allowed
    # through: absent data is not evidence of being over the cap.
    _tc_rating = (POOL_PERFS.get(name.lower(), {}) or {}).get(tc_label, 0)
    if _tc_rating > PRO_HI:
        print(f"[marathon] skip {name}: {tc_label} rating {_tc_rating} > "
              f"cap {PRO_HI} (blitz {rating} was under it)", flush=True)
        last_try[name] = time.time()
        time.sleep(2)
        continue
    challenge_n += 1
    print(f"[marathon] challenge {name} ({rating}) @ {tc_lim // 60}+{tc_inc} "
          f"[{tc_label}] {'RATED' if rated else 'casual'}", flush=True)
    try:
        ok = bot.create_challenge(name, clock_limit=tc_lim, clock_increment=tc_inc,
                                  rated=rated)
    except Exception as e:  # noqa: BLE001 - network blips must not kill the loop
        # (2026-07-10: a transient DNS failure raised ConnectionError here and
        # took the whole marathon down; treat as challenge-failed and back off)
        print(f"[marathon] challenge error: {e!r} - backing off 120s", flush=True)
        time.sleep(120)
        ok = False
    if not ok:
        status = getattr(bot, "last_challenge_status", 0)
        if status == 429:
            # Escalating penalty windows observed two days running: probe
            # only hourly so we look maximally polite while it ages out.
            print("[marathon] 429 rate-limited by lichess - backing off 60 min",
                  flush=True)
            time.sleep(3600)
            consec_fail = 0
            continue
        consec_fail += 1
        time.sleep(CHALLENGE_CADENCE_S)
        continue
    consec_fail = 0
    base = len(bot._active)
    t0 = time.time()
    while time.time() - t0 < 25 and len(bot._active) <= base:
        time.sleep(3)
    accepted = len(bot._active) > base
    _k = name.lower()
    accept_score[_k] = max(-5, min(20, accept_score.get(_k, 0)
                                   + (3 if accepted else -1)))
    _save_accept(accept_score)
    if accepted:
        last_faced[_k] = time.time()
        _save_marathon_state()
    if not accepted:
        print(f"[marathon] {name} did not accept (score now {accept_score[_k]})",
              flush=True)
        # CANCEL the orphaned challenge: lichess keeps it alive indefinitely,
        # and a minutes-late accept stacks a second concurrent game past the
        # hardware cap (2026-07-11, two games at once; review finding #1).
        _cid = getattr(bot, "last_challenge_id", None)
        if _cid:
            bot.cancel_challenge(_cid)
        time.sleep(CHALLENGE_CADENCE_S)   # unaccepted: polite pause

print(f"[marathon] ENDED {datetime.datetime.now():%H:%M:%S} 24h={total24}",
      flush=True)
