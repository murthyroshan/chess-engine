"""YourFish Lichess bot integration (Phase 11, Track B / B5).

GOAL
----
Let YourFish play on Lichess as a BOT account through the public Board/Bot API:
stream incoming challenges, accept the ones we want, then for each accepted game
stream its state, compute a move with the same engine the app uses, and POST it
back — repeating until the game ends.

This module is the **integration scaffolding**. The decision logic and the
engine bridge are factored into small pure functions that are unit-tested
offline; only the actual HTTP streaming (`LichessBot.run`) needs a token and the
network, and it loads `requests` lazily so the module stays import-safe
(SKILL.md rule 3 — no network/threads/IO at import time).

The Lichess Bot API shape this mirrors (https://lichess.org/api#tag/Bot):
  - GET  /api/stream/event            -> challenge / gameStart events (NDJSON)
  - POST /api/challenge/{id}/accept   -> accept a challenge
  - GET  /api/bot/game/stream/{id}    -> per-game state stream (NDJSON)
  - POST /api/bot/game/{id}/move/{uci}-> play a move

PARALLEL-SAFE except live strength testing: building and unit-testing this is
non-CPU; only playing real rated games (and tuning strength) should be done on a
quiet machine, per the roadmap.
"""

from dataclasses import dataclass, field
from typing import List, Optional

STARTPOS_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
LICHESS_API = "https://lichess.org"


@dataclass
class BotConfig:
    """Which challenges to accept and how the engine should think."""
    allowed_variants: tuple = ("standard",)
    accept_rated: bool = False
    accept_casual: bool = True
    # Time-control band, increment-aware (the no-time-loss guarantee on weak
    # hardware). An increment lets the panic clock tiers rebuild the clock, so
    # incremented games are safe at a lower base; a zero-increment game only
    # counts down, so it needs a bigger base to never flag at 2 concurrent.
    min_initial_secs: int = 60          # zero-increment floor: 1+0 and up
    # 2026-07-23: 30 -> 120. A big increment let a TINY base slip past the
    # est-duration gate: 1+3 computes 60 + 40*3 = exactly 180, so it was
    # accepted by one second and played like bullet -- think cap ~4s, and
    # MbcPaWJQ vs ProsperoBot (2377) slid monotonically from +138 to -1099
    # with no blunder at all, one of only two losses that session.
    # Raising the BASE floor (rather than making the est check `<=`) is the
    # surgical fix: `<=` would also have declined 3+0, which is 180 + 0 = 180
    # exactly and is perfectly ordinary blitz we play fine.
    min_initial_inc_secs: int = 120     # with inc >= 1: base must still be 2min+
    min_estimated_secs: int = 180       # NO BULLET: Lichess classes a game as
                                        # bullet when estimated duration
                                        # (initial + 40*inc) is < 180s
    max_initial_secs: int = 3600        # reject absurdly long / correspondence
    max_depth: int = 64                 # depth cap; time is the real limiter
    move_overhead_ms: int = 200         # network/latency safety buffer
    min_movetime_ms: int = 50
    max_movetime_ms: int = 10000
    # Concurrent games this machine can actually sustain. Two engines sharing
    # a small laptop starve each other past the reply window and games are
    # lost ON TIME (2026-07-07, game 23FCf5nx) — cap to 1 on weak hardware.
    max_concurrent_games: int = 4
    # External UCI engine command (e.g. the Rust engine binary). None = use the
    # in-process Python engine, byte-identical to the pre-M8 behaviour.
    engine_cmd: Optional[str] = None


def should_accept_challenge(challenge: dict, cfg: Optional[BotConfig] = None) -> bool:
    """Pure decision: do we accept this incoming challenge?

    `challenge` is the Lichess `challenge` event payload. We accept only known
    variants, honour the rated/casual switches, and require a clock inside our
    configured initial-time band. Unknown / malformed payloads are rejected.
    """
    cfg = cfg or BotConfig()
    try:
        variant = (challenge.get("variant") or {}).get("key", "standard")
        if variant not in cfg.allowed_variants:
            return False
        rated = bool(challenge.get("rated", False))
        if rated and not cfg.accept_rated:
            return False
        if not rated and not cfg.accept_casual:
            return False
        tc = challenge.get("timeControl") or {}
        # Only real-time clocks are supported (not correspondence / unlimited).
        if tc.get("type") != "clock":
            return False
        initial = tc.get("limit")
        if initial is None:
            return False
        initial = int(initial)
        inc = int(tc.get("increment") or 0)
        if initial > cfg.max_initial_secs:
            return False
        # No bullet. Lichess classes a game as bullet when its estimated
        # duration (initial + 40*inc) is under 180s. We decline bullet: our
        # anti-flag time manager hoards the clock in short games and under-
        # thinks, so we get outplayed rather than time out (2026-07-08 vs
        # styx_reckless, 1+1 -> mated with 40s still on our clock, not a flag).
        # Blitz+ gives the search enough time to be sound.
        if initial + 40 * inc < cfg.min_estimated_secs:
            return False
        # Increment-aware base floor (hardware flag-safety): even within blitz,
        # reject a dangerously low base. An increment rebuilds the clock so a
        # lower base is survivable; zero-increment needs the bigger base.
        floor = cfg.min_initial_inc_secs if inc >= 1 else cfg.min_initial_secs
        return initial >= floor
    except Exception:
        return False


def clock_to_movetime(wtime_ms: int, btime_ms: int, winc_ms: int, binc_ms: int,
                      side: str, cfg: Optional[BotConfig] = None,
                      cap_ms: Optional[int] = None,
                      move_no: Optional[int] = None) -> int:
    """Pure time allocation: how long to think on this move, in milliseconds.

    Clock tiers first (flag safety is absolute), then a PHASE-WEIGHTED budget:
    a flat fraction of the clock spends as much on move 5 (still in book, one
    sane developing move) as on move 20 (where the game is decided). Games are
    lost in the middlegame, so that is where the clock should go.

      remaining <=  3s   scramble   -> <=200ms, survive on the increment
      remaining <= 12s   emergency  -> 300-800ms
      remaining <= 30s   conserve   -> 800-2000ms, pace under the increment
      otherwise          base = remaining/30 + 0.7*inc, then by phase:
        moves  1-8   opening      x0.6   (book//theory: nothing to solve)
        moves  9-45  middlegame   x1.5   (the decisive phase - SPEND here)
        moves 46+    endgame      x1.0   (technique; long tails need reserve)

    Move-number weighting added 2026-07-12: vs NICE_BOT (15+10 rapid) the bot
    was +4.1 and winning at move 18, then played three shallow moves (Ng4, b4,
    Rb8) in ~10s each while sitting on 15 MINUTES of clock, and lost the win.
    Never spends more than 40% of the remaining clock on one move.

    Middlegame window widened 9-30 -> 9-45 (2026-07-12 evening). Stockfish
    traces of six straight games put EVERY decisive blunder between move 27 and
    51 (stickshark m41 d4 -> mated; matmoi m29 Nc4 threw away +1.9; Flower-Queen
    m38 fxe4 threw away +4.1) - i.e. just past the old boundary, where think
    time fell off a cliff (12.0s -> 7.7s and 7.0s -> 3.4s in the two losses).
    The engine was throttled exactly where the games are decided. There is room
    for it: both losses ENDED with 157s and 61s unused. The budget is a fraction
    of the REMAINING clock, so a longer 1.5x window self-tapers instead of
    running us out - and the panic tiers above still own flag safety.
    """
    cfg = cfg or BotConfig()
    if side not in ("w", "b"):
        raise ValueError("side must be 'w' or 'b'")
    remaining = max(0, wtime_ms if side == "w" else btime_ms)
    inc = max(0, winc_ms if side == "w" else binc_ms)
    # PANIC TIERS — losing on time is the one unacceptable loss (2026-07-07:
    # two games flagged in playable positions). Below these thresholds we
    # trade depth for clock survival; with any increment the clock REBUILDS
    # because every tier budgets under it.
    # The returned value is the ENGINE THINK time; the real wall cost of a move
    # is think + move_overhead_ms (two HTTP round-trips + latency). The base and
    # conserve tiers already subtract the overhead; the scramble/emergency tiers
    # historically did NOT, so a move that "thinks 200ms" could burn 700ms of a
    # near-empty clock and flag. Subtract it here too, floored at the engine's
    # minimum (below that we cannot go — just move as fast as possible).
    if remaining <= 3_000:
        # scramble: near-instant replies, survive on the increment
        budget = min(200, int(remaining / 5)) - cfg.move_overhead_ms
        return max(cfg.min_movetime_ms, budget)
    if remaining <= 12_000:
        # emergency: sub-second moves
        budget = int(min(800, inc * 0.5 + 200)) - cfg.move_overhead_ms
        return max(cfg.min_movetime_ms, budget)
    if remaining <= 30_000:
        # conserve: pace under the increment, never dig into the reserve
        return int(max(800, min(2000, inc * 0.8 + remaining / 60.0
                                 - cfg.move_overhead_ms)))
    budget = remaining / 30.0 + 0.7 * inc
    if move_no is not None:
        if move_no <= 8:
            budget *= 0.6
        elif move_no <= 45:
            budget *= 1.5
    budget -= cfg.move_overhead_ms
    # Never commit more than a fraction of what we have left.
    budget = min(budget, remaining * 0.4)
    cap = cap_ms if cap_ms is not None else cfg.max_movetime_ms
    budget = max(cfg.min_movetime_ms, min(cap, budget))
    return int(budget)


def tc_movetime_cap(initial_ms: Optional[int], inc_ms: Optional[int],
                    cfg: Optional[BotConfig] = None) -> int:
    """Per-move think ceiling scaled to the time control.

    Blitz keeps the configured cap; rapid/classical are allowed to think much
    longer so the engine goes deeper, while the flag-safety panic tiers in
    clock_to_movetime stay in force regardless. Estimated duration is
    initial + 40*inc (Lichess's own speed classification).
    """
    cfg = cfg or BotConfig()
    base = cfg.max_movetime_ms
    if initial_ms is None:
        return base
    est = initial_ms / 1000.0 + 40.0 * ((inc_ms or 0) / 1000.0)
    if est < 180:            # bullet (normally declined) — stay fast/shallow
        return min(base, 1000)
    if est < 480:            # blitz — use the clock surplus. A flat 4s cap left
                             # 4+ min unused and under-thought sharp middlegames
                             # (vbmWZkga: collapsed with 4:07 still on the clock);
                             # ~initial/25 gives ~12s at 5+3, and clock_to_movetime's
                             # remaining/30 taper + panic tiers keep it flag-safe.
        return max(base, initial_ms // 25)
    if est < 1500:           # rapid — go deeper. A FLAT 15s cap throttled the
                             # engine to blitz depth in a rapid game: vs
                             # NICE_BOT (2026-07-12, 15+10) we sat on 15:00 of
                             # clock, spent ~10s/move, and threw away a +4.1
                             # winning position with three shallow moves while
                             # the clock REBUILT on the increment. Scale with
                             # the TC (initial/30 ≈ the budget formula itself);
                             # the remaining/30 taper + panic tiers still keep
                             # it flag-safe.
        return max(base, 15000, initial_ms // 30)
    # classical — deepest
    return max(base, 45000, initial_ms // 25)


# --------------------------------------------------------------- tablebase ---
# Lichess hosts a free 7-piece Syzygy tablebase. Any position with <= 7 pieces
# is SOLVED there: perfect play, no search required. Our endgames were the one
# phase we kept throwing away (a won R-vs-pawn stalemated because the king
# walked the wrong way; a rook ending lost to three bad king moves), and this
# removes the phase from the engine's hands entirely.
TABLEBASE_URL = "https://tablebase.lichess.ovh/standard"
TABLEBASE_MAX_PIECES = 7


def piece_count(fen: str) -> int:
    """Pieces on the board, from a FEN's placement field."""
    return sum(1 for c in fen.split()[0] if c.isalpha())


def tablebase_move(fen: str, session=None, timeout: float = 3.0) -> Optional[str]:
    """Perfect move from the Lichess tablebase, or None.

    None on: too many pieces, any network/parse failure, or an empty answer -
    every one of which just falls through to the engine. Best-effort by design:
    the tablebase must never be able to cost us a move.
    """
    try:
        if piece_count(fen) > TABLEBASE_MAX_PIECES:
            return None
        import json as _json
        import urllib.parse
        import urllib.request
        url = f"{TABLEBASE_URL}?fen={urllib.parse.quote(fen)}"
        if session is not None:                       # tests inject a fake
            data = session(url)
        else:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                data = _json.loads(r.read().decode())
        moves = data.get("moves") or []
        if not moves:
            return None
        # The API returns moves already sorted best-first for the side to move.
        return moves[0].get("uci") or None
    except Exception:  # noqa: BLE001 - never let the tablebase break a game
        return None


def moves_to_board(moves_str: str, start_fen: str = STARTPOS_FEN):
    """Apply a space-separated UCI move list to a board and return it.

    Mirrors how Lichess reports game state (`gameState.moves`). Reuses the
    engine's own move parsing/make so legality and side-to-move stay correct.
    """
    from yourfish import Board, make_move_v2, parse_human_move
    board = Board()
    board.parse_fen(start_fen)
    for tok in moves_str.split():
        mv = parse_human_move(tok, board)
        if mv is None:
            raise ValueError(f"illegal/unparseable move {tok!r} in stream")
        make_move_v2(board, mv)
    return board


def pick_move_uci(board, movetime_ms: int, cfg: Optional[BotConfig] = None,
                  state=None) -> Optional[str]:
    """Run the engine on `board` for ~movetime_ms and return the best move UCI.

    Returns None only if the position has no legal move (game already over).
    """
    import threading
    from yourfish import SearchState, TimeManager, search
    cfg = cfg or BotConfig()
    st = state or SearchState()
    stop_ev = threading.Event()
    tm = TimeManager(max(0.001, movetime_ms / 1000.0), stop_ev)
    move = search(board, cfg.max_depth, tm, state=st)
    return str(move) if move else None


def my_side(white_id: Optional[str], my_id: Optional[str]) -> str:
    """Which colour are we? Compares the game's white player id to our bot id."""
    if white_id is not None and my_id is not None and white_id == my_id:
        return "w"
    return "b"


def kibitz_line(state: dict, kind: str, val: int, depth: int,
                we_white: bool) -> Optional[str]:
    """Spectator-chat commentary for the latest search result.

    Pure decision logic (unit-testable): `state` carries prev_cp/mate_done
    across moves and is mutated in place. Scores arrive stm-POV (ours) and
    are reported White-POV so watchers read them like an eval bar. Quiet by
    design: one line when a forced mate is first found (never when WE are
    getting mated — no gloating from the loser's seat), one line per ≥150cp
    swing; the caller adds time-throttling on top.
    """
    if kind == "mate":
        if val > 0 and not state.get("mate_done"):
            state["mate_done"] = True
            return f"Found it — mate in {val}. 🐟"
        return None
    cp = val if we_white else -val
    prev = state.get("prev_cp")
    state["prev_cp"] = cp
    if prev is not None and abs(cp - prev) >= 150:
        return (f"Big swing: {prev / 100.0:+.2f} → {cp / 100.0:+.2f} "
                f"(White POV, depth {depth})")
    return None


class UciEngineClient:
    """Persistent UCI subprocess for one game (keeps the engine's TT warm).

    Thin wrapper over ab_harness.UciEngine (imported lazily to keep this
    module import-light) rather than a re-implementation: the harness class
    already strips Windows path quotes, RAISES on a failed uci/readyok
    handshake (so play_game's spawn-time fallback actually fires for a wedged
    binary, not just a missing one), raises when the process has died, and
    flushes bestmoves still OWED by a timed-out search before each query, by
    count, so a late one cannot be mistaken for the answer to the next position.
    That last one matters here specifically: our timeout is tight (movetime+4s),
    so this wrapper is the caller that actually trips the race.
    The Python board remains the referee for turn/legality either way.
    """

    def __init__(self, cmd: str):
        import os
        from ab_harness import UciEngine
        self._eng = UciEngine(cmd, name="external")
        # Online-play tuning: the book varies our openings (a deterministic
        # engine replays identical losses against the same opponent). Hash
        # is env-tunable: concurrent games on a small-RAM machine must not
        # swap (a paged-out TT stalls the search and flags the clock).
        hash_mb = int(os.environ.get("YOURFISH_HASH_MB", "256"))
        self._eng._send(f"setoption name Hash value {hash_mb}")
        self._eng._send("setoption name OwnBook value true")
        self._eng.new_game()

    @property
    def _proc(self):
        return self._eng.proc

    def bestmove(self, start_fen: str, moves_str: str,
                 movetime_ms: int) -> Optional[str]:
        """position + go movetime -> the engine's UCI move (None on timeout).
        Raises if the engine process has died (caller falls back in-process)."""
        fen = None if start_fen == STARTPOS_FEN else start_fen
        # Grace beyond movetime is CLOCK BURNED when the engine stalls (the
        # in-process fallback still has to think after this returns None) —
        # keep it tight; a healthy engine answers at ~movetime regardless.
        uci = self._eng.bestmove(moves_str.split(), movetime=movetime_ms,
                                 timeout=movetime_ms / 1000.0 + 4.0,
                                 start_fen=fen)
        return uci if uci and uci != "0000" else None

    def last_eval_data(self) -> Optional[tuple]:
        """('cp'|'mate', value, depth) from the last search's final info line
        (value is side-to-move POV, i.e. ours), or None when not captured."""
        toks = getattr(self._eng, "last_info", "").split()
        try:
            depth = int(toks[toks.index("depth") + 1])
            i = toks.index("score")
            return toks[i + 1], int(toks[i + 2]), depth
        except (ValueError, IndexError):
            return None

    def last_search_stats(self) -> str:
        """' [d13 n1.83M 1180ms sc+34]' from the last search, '' if not captured.

        Logged per move so loss analysis can join centipawn loss to the depth we
        actually REACHED. Without it a sweep can only conclude "we played worse",
        never "we searched 3 plies shallower" — the 53-game sweep (2026-07-23)
        died on exactly that gap: losses showed a sustained 3.7x cp loss over
        wins with an identical blunder rate, and there was no way to test whether
        depth explained it. The engine has always emitted depth/nodes/time on its
        final info line; we simply threw it away.
        """
        toks = getattr(self._eng, "last_info", "").split()

        def after(key):
            try:
                return toks[toks.index(key) + 1]
            except (ValueError, IndexError):
                return None

        depth, nodes, ms = after("depth"), after("nodes"), after("time")
        if depth is None:
            return ""
        parts = [f"d{depth}"]
        if nodes and nodes.isdigit():
            n = int(nodes)
            parts.append(f"n{n / 1e6:.2f}M" if n >= 1_000_000
                         else f"n{n / 1e3:.0f}k" if n >= 1_000
                         else f"n{n}")
        if ms and ms.isdigit():
            parts.append(f"{ms}ms")
        data = self.last_eval_data()
        if data:
            kind, val, _ = data
            parts.append(f"m{val:+d}" if kind == "mate" else f"sc{val:+d}")
        return " [" + " ".join(parts) + "]"

    def last_eval(self) -> Optional[str]:
        """Human-readable score/depth from the last search, or None."""
        data = self.last_eval_data()
        if data is None:
            return None
        kind, val, depth = data
        if kind == "mate":
            whose = "for me" if val > 0 else "against me"
            return f"mate in {abs(val)} {whose} (depth {depth})"
        return f"{val / 100.0:+.2f} for me (depth {depth})"

    def quit(self) -> None:
        self._eng.quit()


class LichessBot:
    """Thin streaming client around the pure helpers above.

    Only this class needs the network. It is intentionally not started at import
    time; call `run()` from a `__main__` guard with a real token.

    A `session` can be injected (any object exposing requests-style `get`/`post`)
    to unit-test the streaming/decision flow offline without a token or network.
    """

    def __init__(self, token: str, cfg: Optional[BotConfig] = None, session=None):
        if not token:
            raise ValueError("a Lichess BOT API token is required")
        self.token = token
        self.cfg = cfg or BotConfig()
        self._session = session       # injected (tests) or lazily created in _http()
        self.bot_id: Optional[str] = None
        self._active = set()          # game ids currently being played
        self._active_lock = None      # lazily created threading.Lock
        # Challenges accepted but whose gameStart has not arrived yet. They
        # occupy a concurrency slot from the moment we accept, so two challenges
        # racing in cannot both pass the capacity check and start at once
        # (2026-07-10: two rated blitz games at once -> both lost on time on the
        # 2C/4T box). challenge id == the eventual game id on Lichess. Maps id ->
        # monotonic accept time so a reservation that never starts (opponent
        # cancels / accept silently 4xx'd) expires instead of blocking forever.
        self._pending = {}
        self._pending_ttl = 30.0      # seconds before a dead reservation frees its slot

    def _log(self, msg: str) -> None:
        import time
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    # -- HTTP plumbing (lazy import so the module stays import-safe) ----------
    def _http(self):
        if self._session is None:
            try:
                import requests
            except ImportError as e:
                raise NotImplementedError(
                    "LichessBot.run needs the optional 'requests' package "
                    "(pip install requests)."
                ) from e
            s = requests.Session()
            s.headers.update({"Authorization": f"Bearer {self.token}"})
            self._session = s
        return self._session

    @staticmethod
    def _ok(resp) -> bool:
        return getattr(resp, "status_code", 200) < 400

    def upgrade_account(self) -> bool:
        """Irreversibly upgrade this (fresh, gameless) account to a BOT account.
        One-time setup; safe to re-run (Lichess returns an error if already a bot)."""
        r = self._http().post(f"{LICHESS_API}/api/bot/account/upgrade", timeout=(10, 15))
        ok = self._ok(r)
        self._log("account upgrade: " + ("OK — now a BOT account" if ok
                  else f"FAILED ({getattr(r,'status_code','?')}: {str(getattr(r,'text',''))[:200]})"))
        return ok

    def accept_challenge(self, challenge_id: str) -> None:
        self._http().post(f"{LICHESS_API}/api/challenge/{challenge_id}/accept", timeout=(10, 15))
        self._log(f"accepted challenge {challenge_id}")

    def decline_challenge(self, challenge_id: str) -> None:
        self._http().post(f"{LICHESS_API}/api/challenge/{challenge_id}/decline", timeout=(10, 15))
        self._log(f"declined challenge {challenge_id}")

    def send_chat(self, game_id: str, text: str, room: str = "player") -> None:
        """Post a chat message into a game. Best-effort: chat must never be
        able to disturb play, so every failure is swallowed after a log."""
        try:
            self._http().post(f"{LICHESS_API}/api/bot/game/{game_id}/chat",
                              data={"room": room, "text": text}, timeout=(10, 15))
        except Exception as e:  # noqa: BLE001 - cosmetic feature
            self._log(f"game {game_id}: chat failed ({e!r})")

    def chat_command_reply(self, text: str, client=None) -> Optional[str]:
        """Map a '!command' chat message to a reply, or None to stay silent.
        Pure (no I/O) so it is unit-testable without a game."""
        cmd = (text or "").strip().lower()
        if cmd == "!help":
            return "Commands: !eval — my current evaluation · !engine — about me"
        if cmd == "!engine":
            return ("I'm YourFish 🐟 — a from-scratch engine: Rust alpha-beta "
                    "search with a hand-crafted evaluation and its own "
                    "opening book.")
        if cmd == "!eval":
            ev = client.last_eval() if client is not None else None
            return ev or "No evaluation yet — ask again after my next move!"
        return None

    def create_challenge(self, username: str, clock_limit: int = 300,
                         clock_increment: int = 3, rated: bool = False,
                         color: str = "random", variant: str = "standard") -> bool:
        """Challenge another player/bot to a game (for bot-vs-bot fights). When
        they accept, a gameStart arrives on our event stream and we play it."""
        data = {"rated": "true" if rated else "false",
                "clock.limit": clock_limit, "clock.increment": clock_increment,
                "color": color, "variant": variant}
        r = self._http().post(f"{LICHESS_API}/api/challenge/{username}", data=data,
                              timeout=(10, 15))
        ok = self._ok(r)
        # Remember the challenge id so a driver can CANCEL an unaccepted
        # challenge instead of abandoning it: an orphaned challenge accepted
        # minutes later stacks a second concurrent game past the hardware cap
        # (2026-07-11, two games at once; review finding #1).
        try:
            body = r.json() or {}
            self.last_challenge_id = body.get("id") or (body.get("challenge") or {}).get("id")
        except Exception:  # noqa: BLE001
            self.last_challenge_id = None
        # Drivers need to tell "target is quota-capped" (400) from "WE are
        # rate-limited" (429) — the latter demands a long back-off.
        self.last_challenge_status = getattr(r, "status_code", 0)
        self._log(f"challenge -> {username} "
                  f"({clock_limit // 60}+{clock_increment}, {'rated' if rated else 'casual'}): "
                  + ("sent" if ok else f"FAILED {getattr(r,'status_code','?')} "
                     f"{str(getattr(r,'text',''))[:150]}"))
        return ok

    def cancel_challenge(self, challenge_id: str) -> None:
        """Cancel our own unaccepted outgoing challenge (best-effort)."""
        try:
            self._http().post(f"{LICHESS_API}/api/challenge/{challenge_id}/cancel",
                              timeout=(10, 15))
            self._log(f"cancelled unaccepted challenge {challenge_id}")
        except Exception as e:  # noqa: BLE001
            self._log(f"cancel challenge {challenge_id} failed ({e!r})")

    def send_move(self, game_id: str, uci: str) -> None:
        # Retry TRANSIENT failures until the move lands (network blip, 429,
        # 5xx): giving up after two attempts lost E6ntJoTE on time 2026-07-12
        # with the winning move in hand (two SSL errors, then silence while
        # the clock ran out). Hard rejections (4xx) still stop immediately —
        # the game state moved on. Every attempt is time-bounded so a
        # black-holed connection cannot hang the worker (review finding #3).
        import time as _time
        attempt = 0
        while attempt < 30:                     # ~2 min of trying, max
            attempt += 1
            try:
                r = self._http().post(
                    f"{LICHESS_API}/api/bot/game/{game_id}/move/{uci}",
                    timeout=(10, 15))
            except Exception as e:  # noqa: BLE001 - network layer
                self._log(f"move {uci} POST failed ({e!r}), attempt {attempt}")
                _time.sleep(min(1.0 + 0.5 * attempt, 5.0))
                continue
            if self._ok(r):
                return
            code = getattr(r, "status_code", 0)
            if code == 429 or code >= 500:
                self._log(f"move {uci} got {code}, attempt {attempt}")
                _time.sleep(2.0 if code == 429 else 1.2)
                continue
            self._log(f"move {uci} rejected in {game_id}: "
                      f"{code} {str(getattr(r,'text',''))[:120]}")
            return
        self._log(f"move {uci} in {game_id}: gave up after {attempt} attempts")

    def play_game(self, game_id: str) -> None:
        """Stream one game and answer with engine moves until it ends.

        Each gameState carries the full UCI move list and both clocks, so we
        rebuild the board from scratch every state (cheap, and immune to missed
        events) and only move when it is our turn. `initialFen` (from `gameFull`)
        is honoured so from-position games start from the right board.
        """
        import json
        import time as _time
        from yourfish import SearchState, legal_moves
        sess = self._http()
        state = SearchState()
        last_chat_reply = 0.0   # throttle !command replies (one per 3s)
        kibitz = {}             # kibitz_line state (prev_cp / mate_done)
        last_kibitz = 0.0       # spectator commentary: one line per 30s max
        # One persistent external engine per game when configured (M8): its TT
        # stays warm across our moves, exactly like the in-process SearchState.
        client = None
        engine_respawns = 0
        greeted = False   # greet once per game, even if the stream reconnects
        if self.cfg.engine_cmd:
            try:
                client = UciEngineClient(self.cfg.engine_cmd)
                self._log(f"game {game_id}: using external engine "
                          f"{self.cfg.engine_cmd!r}")
            except Exception as e:
                self._log(f"game {game_id}: engine spawn failed ({e!r}); "
                          f"falling back to in-process engine")
                client = None
        url = f"{LICHESS_API}/api/bot/game/stream/{game_id}"
        white_id = None
        start_fen = STARTPOS_FEN
        move_cap_ms = self.cfg.max_movetime_ms   # TC-aware; set on gameFull
        game_over = False
        stream_drops = 0
        try:
            while not game_over:
                try:
                    with sess.get(url, stream=True, timeout=(15, 60)) as resp:
                        for raw in resp.iter_lines():
                            if not raw:
                                continue
                            event = json.loads(raw)
                            etype = event.get("type")
                            if etype == "gameFull":
                                white_id = ((event.get("white") or {}).get("id"))
                                ifen = event.get("initialFen") or "startpos"
                                start_fen = STARTPOS_FEN if ifen == "startpos" else ifen
                                gs = event.get("state", {})
                                clk = event.get("clock") or {}
                                move_cap_ms = tc_movetime_cap(clk.get("initial"),
                                                              clk.get("increment"),
                                                              self.cfg)
                                # Opponent + TC go in the log so a loss sweep is
                                # answerable from this file alone. Re-fetching
                                # PGNs from the API to recover them is what hit
                                # a 429 on 2026-07-23.
                                me_white = my_side(white_id, self.bot_id) == "w"
                                opp = (event.get("black") if me_white
                                       else event.get("white")) or {}
                                tc = (f"{clk.get('initial', 0) // 1000}+"
                                      f"{clk.get('increment', 0) // 1000}")
                                self._log(f"game {game_id}: we are "
                                          f"{'White' if me_white else 'Black'}"
                                          f" ({event.get('speed','?')}, think cap {move_cap_ms}ms)"
                                          f" vs {opp.get('name','?')} "
                                          f"({opp.get('rating','?')}) tc={tc}")
                                if not greeted:
                                    greeted = True
                                    self.send_chat(game_id,
                                                   "Hi! YourFish here — a handcrafted "
                                                   "Rust engine. Good luck, have fun! 🐟")
                            elif etype == "gameState":
                                gs = event
                            elif etype == "chatLine":
                                # Opponent/spectator !commands. Never answer our own
                                # messages, and at most one reply per 3s so a chat
                                # storm can never eat API budget mid-game.
                                if ((event.get("username") or "").lower()
                                        != (self.bot_id or "").lower()
                                        and _time.time() - last_chat_reply >= 3.0):
                                    reply = self.chat_command_reply(
                                        event.get("text", ""), client)
                                    if reply:
                                        last_chat_reply = _time.time()
                                        self.send_chat(game_id, reply,
                                                       room=event.get("room") or "player")
                                continue
                            else:  # opponentGone, etc.
                                continue
                            status = gs.get("status", "started")
                            if status not in ("started", "created"):
                                # Record WHO WON, not just how it ended. The
                                # payload has always carried `winner`; dropping
                                # it meant W-L was unanswerable locally and every
                                # loss analysis started by scraping the API.
                                winner = gs.get("winner")   # absent on a draw
                                ours = my_side(white_id, self.bot_id)
                                outcome = ("DRAW" if not winner
                                           else "WIN" if winner[0] == ours
                                           else "LOSS")
                                self._log(f"game {game_id} ended: {status} "
                                          f"result={outcome}")
                                self.send_chat(game_id, "Good game, thanks! 🐟")
                                game_over = True
                                break
                            board = moves_to_board(gs.get("moves", ""), start_fen)
                            side = "w" if board.side == 1 else "b"
                            if my_side(white_id, self.bot_id) != side:
                                continue                              # not our turn
                            if not legal_moves(board):
                                game_over = True
                                break
                            # Move number drives the phase weighting (opening
                            # cheap, middlegame expensive): plies played // 2.
                            move_no = len((gs.get("moves") or "").split()) // 2 + 1
                            mt = clock_to_movetime(gs.get("wtime", 0), gs.get("btime", 0),
                                                   gs.get("winc", 0), gs.get("binc", 0),
                                                   side, self.cfg, move_cap_ms,
                                                   move_no=move_no)
                            # Invariant: our turn ALWAYS produces a move. Every external
                            # failure mode (dead process, timeout/no bestmove, illegal
                            # move) degrades to the in-process engine instead of
                            # silently skipping the turn and flagging.
                            # A DEAD external engine is retried on later moves (max 3
                            # respawns/game) rather than abandoned: a transient spawn
                            # failure (memory pressure, 2026-07-10 GBtdpvYY) must not
                            # demote us to the weak in-process engine for 40 moves.
                            if client is None and self.cfg.engine_cmd and engine_respawns < 3:
                                engine_respawns += 1
                                try:
                                    client = UciEngineClient(self.cfg.engine_cmd)
                                    self._log(f"game {game_id}: external engine respawned "
                                              f"(attempt {engine_respawns}/3)")
                                except Exception as e:
                                    self._log(f"game {game_id}: engine respawn failed ({e!r})")
                                    client = None
                            # PERFECT ENDGAMES: <= 7 pieces is solved territory.
                            # Ask the tablebase first; it is authoritative, and a
                            # failure of any kind falls straight through to the
                            # engine (2026-07-12).
                            uci = None
                            tb = tablebase_move(board.to_fen())
                            if tb and any(str(m) == tb for m in legal_moves(board)):
                                self._log(f"game {game_id}: tablebase move {tb} "
                                          f"(perfect play, {piece_count(board.to_fen())} pieces)")
                                self.send_move(game_id, tb)
                                continue
                            external_tried = client is not None
                            if client is not None:
                                try:
                                    uci = client.bestmove(start_fen, gs.get("moves", ""), mt)
                                except Exception as e:
                                    self._log(f"game {game_id}: external engine died "
                                              f"({e!r}); in-process engine takes over")
                                    client.quit()
                                    client = None
                                # Referee: never trust an external move blindly.
                                if uci and not any(str(m) == uci for m in legal_moves(board)):
                                    self._log(f"game {game_id}: external engine gave "
                                              f"illegal {uci!r}?! falling back in-process")
                                    uci = None
                                elif uci is None and client is not None:
                                    self._log(f"game {game_id}: external engine gave no "
                                              f"move; falling back in-process")
                            from_external = uci is not None
                            if uci is None:
                                # Rescue think is CAPPED when the external engine already
                                # burned its slot this move — the clock paid once; a fast
                                # sane move now beats a deep one 8s later.
                                rescue_mt = min(mt, 2000) if external_tried else mt
                                uci = pick_move_uci(board, rescue_mt, self.cfg, state=state)
                            if uci:
                                # mv/depth/nodes let a sweep join cp loss to the
                                # search that produced the move. Only meaningful
                                # for external-engine moves — a rescue move would
                                # pair with a STALE info line from an earlier
                                # search, same trap the kibitz below avoids.
                                stats = (client.last_search_stats()
                                         if from_external and client is not None
                                         else "")
                                self._log(f"game {game_id}: play {uci} ({mt}ms) "
                                          f"mv{move_no}{stats}")
                                self.send_move(game_id, uci)
                                # Spectator kibitz AFTER the move is posted — chat
                                # must never delay the clock. Only when the move came
                                # from the external engine (a rescue move would pair
                                # with a STALE info line from an earlier search).
                                if from_external and client is not None:
                                    data = client.last_eval_data()
                                    if data:
                                        msg = kibitz_line(kibitz, *data,
                                                          my_side(white_id, self.bot_id) == "w")
                                        if msg and _time.time() - last_kibitz >= 30.0:
                                            last_kibitz = _time.time()
                                            self.send_chat(game_id, msg, room="spectator")
                except Exception as e:
                    # Network drop / malformed line mid-game. The old code
                    # released the game here and the clock ran out (review
                    # finding #1); now we reconnect - lichess replays gameFull
                    # so the loop resumes exactly where the game stands.
                    stream_drops += 1
                    self._log(f"game {game_id} stream error ({e!r}); "
                              f"reconnect {stream_drops}/10")
                    if stream_drops >= 10:
                        break
                    _time.sleep(min(2.0 * stream_drops, 10.0))
                    continue
                if not game_over:
                    # Stream closed cleanly but the game is still running:
                    # half-open drop - reconnect.
                    stream_drops += 1
                    if stream_drops >= 10:
                        self._log(f"game {game_id}: stream closed "
                                  f"{stream_drops}x - giving up")
                        break
                    _time.sleep(1.0)
        finally:
            if client is not None:
                client.quit()
            self._discard_active(game_id)

    # -- concurrency bookkeeping (one worker per game) -----------------------
    def _lock(self):
        import threading
        if self._active_lock is None:
            self._active_lock = threading.Lock()
        return self._active_lock

    def _reserve_slot(self, challenge_id: str) -> bool:
        """Atomically check capacity (active + pending) and reserve a slot for a
        challenge we are about to accept. Returns False if already at capacity.

        Reserving here — not at gameStart — closes the TOCTOU window where two
        challenges both saw an empty _active and both got accepted. Stale
        reservations (accepted but no gameStart within the TTL) are swept first
        so a cancelled/lost accept cannot permanently consume a slot.
        """
        import time as _t
        with self._lock():
            now = _t.monotonic()
            for cid in [c for c, ts in self._pending.items()
                        if now - ts > self._pending_ttl]:
                self._pending.pop(cid, None)
                self._log(f"reservation {cid} expired (no gameStart in "
                          f"{self._pending_ttl:.0f}s) - slot freed")
            if len(self._active) + len(self._pending) >= self.cfg.max_concurrent_games:
                return False
            self._pending[challenge_id] = now
            return True

    def _cancel_reservation(self, challenge_id: str) -> None:
        with self._lock():
            self._pending.pop(challenge_id, None)

    def _mark_active(self, game_id: str) -> bool:
        """Reserve a game id; returns False if it is already being played."""
        with self._lock():
            # The game started: convert its reservation into an active game.
            self._pending.pop(game_id, None)
            if game_id in self._active:
                return False
            self._active.add(game_id)
            return True

    def _discard_active(self, game_id: str) -> None:
        if self._active_lock is None:
            self._active.discard(game_id)
            return
        with self._active_lock:
            self._active.discard(game_id)

    def _start_game(self, game_id: str) -> None:
        """Spawn a background worker to play one game (override in tests)."""
        import threading
        if not self._mark_active(game_id):
            return
        threading.Thread(target=self.play_game, args=(game_id,), daemon=True).start()

    def run(self, reconnect: bool = True) -> None:
        """Main event loop: accept wanted challenges, play started games.

        Games run in their own worker threads so one game never blocks accepting
        the next challenge. The event stream auto-reconnects with backoff on drop
        (set `reconnect=False` in tests so a finite fake stream terminates)."""
        import json
        import time
        sess = self._http()
        # The bot is useless without its identity: my_side() treats an unknown
        # id as "we are Black", so a swallowed startup failure made the bot
        # skip every turn as White (review finding #2). Retry until it works.
        self.bot_id = None
        while not self.bot_id:
            try:
                self.bot_id = (sess.get(f"{LICHESS_API}/api/account",
                                        timeout=(10, 15)).json() or {}).get("id")
            except Exception as e:  # noqa: BLE001
                self._log(f"account fetch failed ({e!r}); retrying in 5s")
            if not self.bot_id:
                time.sleep(5)
        self._log(f"connected as '{self.bot_id}' — waiting for challenges "
                  f"(rated={self.cfg.accept_rated}, casual={self.cfg.accept_casual})")
        backoff = 1
        while True:
            try:
                # Read-timeout is the stale-stream detector: lichess sends
                # keep-alive newlines every ~7s, so 60s of silence means the
                # connection is half-open/dead (observed 2026-07-08: stream
                # went stale with no exception -> bot showed offline forever,
                # received no challenges, and would have missed gameStart).
                with sess.get(f"{LICHESS_API}/api/stream/event", stream=True,
                              timeout=(15, 60)) as resp:
                    backoff = 1
                    for raw in resp.iter_lines():
                        if not raw:
                            continue
                        event = json.loads(raw)
                        etype = event.get("type")
                        if etype == "challenge":
                            ch = event["challenge"]
                            challenger = (ch.get("challenger") or {}).get("id")
                            if challenger and challenger == self.bot_id:
                                continue  # our own outgoing challenge echoing back
                            if not should_accept_challenge(ch, self.cfg):
                                tc = ch.get("timeControl") or {}
                                self._log(f"declining {ch.get('id')}: "
                                          f"rated={ch.get('rated')} "
                                          f"variant={(ch.get('variant') or {}).get('key')} "
                                          f"tc={tc.get('type')} "
                                          f"limit={tc.get('limit')} inc={tc.get('increment')}")
                                self.decline_challenge(ch["id"])
                            elif not self._reserve_slot(ch["id"]):
                                # active + already-accepted-pending fills the cap:
                                # reserving at accept time (not gameStart) is what
                                # stops two challenges from both slipping through.
                                self._log(f"declining {ch.get('id')}: busy "
                                          f"({len(self._active)} active + "
                                          f"{len(self._pending)} pending)")
                                self.decline_challenge(ch["id"])
                            else:
                                try:
                                    self.accept_challenge(ch["id"])
                                except Exception as e:  # noqa: BLE001
                                    # Accept failed (challenge gone, network): free
                                    # the slot immediately, don't wait for the TTL.
                                    self._cancel_reservation(ch["id"])
                                    self._log(f"accept {ch.get('id')} failed "
                                              f"({e!r}); reservation freed")
                        elif etype == "gameStart":
                            self._start_game(event["game"]["id"])
            except Exception as e:
                self._log(f"event stream error: {e!r}")
            if not reconnect:
                break
            time.sleep(min(backoff, 30))
            backoff = min(backoff * 2, 30)
            self._log("reconnecting to event stream…")


def main() -> None:
    import argparse
    import os
    parser = argparse.ArgumentParser(description="Run YourFish as a Lichess bot.")
    parser.add_argument("--token", default=os.environ.get("LICHESS_TOKEN"),
                        help="Lichess BOT API token (or set LICHESS_TOKEN).")
    parser.add_argument("--rated", action="store_true", help="Accept rated games.")
    parser.add_argument("--upgrade", action="store_true",
                        help="One-time: upgrade this fresh account to a BOT account, then exit.")
    parser.add_argument("--max-move-ms", type=int, default=2500,
                        help="Cap on think-time per move in ms (default 2500; lower = snappier/weaker)")
    parser.add_argument("--min-move-ms", type=int, default=50,
                        help="Floor on think-time per move in ms (default 50)")
    parser.add_argument("--challenge", default=None, metavar="USERNAME",
                        help="Challenge this player/bot on startup (bot-vs-bot fight), then play.")
    parser.add_argument("--clock", default="5+3", metavar="M+S",
                        help="Clock for --challenge as minutes+seconds (default 5+3).")
    parser.add_argument("--engine", default=None, metavar="CMD",
                        help="External UCI engine command (e.g. "
                             "engine\\target\\release\\yourfish.exe). "
                             "Default: the in-process Python engine.")
    args = parser.parse_args()
    if not args.token:
        parser.error("a token is required (--token or LICHESS_TOKEN)")
    cfg = BotConfig(accept_rated=args.rated,
                    max_movetime_ms=args.max_move_ms, min_movetime_ms=args.min_move_ms,
                    engine_cmd=args.engine)
    bot = LichessBot(args.token, cfg)
    if args.upgrade:
        bot.upgrade_account()
        return
    if args.challenge:
        try:
            mins, secs = (int(x) for x in args.clock.split("+"))
        except Exception:
            parser.error("--clock must look like M+S, e.g. 5+3")
        # bot_id is needed by play_game; run() sets it, but fetch it now too.
        try:
            bot.bot_id = (bot._http().get(f"{LICHESS_API}/api/account").json() or {}).get("id")
        except Exception:
            pass
        bot.create_challenge(args.challenge, clock_limit=mins * 60,
                             clock_increment=secs, rated=args.rated)
    bot.run()


if __name__ == "__main__":
    main()
