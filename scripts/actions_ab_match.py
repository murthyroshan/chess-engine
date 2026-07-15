"""A/B match runner for GitHub Actions: TEST exe vs BASE exe.

Plays a color-paired seat-swapped match with the repo's ab_harness (games 2k
and 2k+1 replay the same opening with TEST taking each color once), prints
milestones, and Telegrams the verdict. Exits 0 always (the verdict is the
output, not the exit code) unless the match itself could not run.

Usage:
  python scripts/actions_ab_match.py --test-exe X --base-exe Y \
      --games 100 --movetime 300 --label "soundness-bundle"
Env: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID (optional).
"""
import argparse
import json
import os
import queue
import sys
import threading
import time
import urllib.request

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)
from ab_harness import OPENINGS, UciEngine, _play_with_side_depths, summarize  # noqa: E402

MAXMV = 200


def _crash_result(exc, test_eng, base_eng):
    """Score a game that raised mid-play instead of dropping it.

    An exception out of _play_with_side_depths means an engine process died
    (crash / OOM) or wedged — exactly the regression an A/B exists to catch.
    Silently discarding it (the old behaviour) let a crash-prone TEST build
    delete its own bad games and slip past the elo_lo>0 gate; the bias always
    favoured the crashier side. Returns (test_relative_result, reason).

    Attribution, most reliable first:
      1. UciEngine._send tags the dead process by name in its RuntimeError.
      2. Otherwise poll() both processes; the one that exited lost.
      3. Still ambiguous (both/neither dead — e.g. a hang): charge it to TEST.
         A deploy gate must be conservative about shipping a flaky build.
    """
    msg = str(exc)
    if "'TEST'" in msg:
        return 0.0, "TEST crashed"
    if "'BASE'" in msg:
        return 1.0, "BASE crashed"
    test_dead = test_eng.proc.poll() is not None
    base_dead = base_eng.proc.poll() is not None
    if test_dead and not base_dead:
        return 0.0, "TEST process died"
    if base_dead and not test_dead:
        return 1.0, "BASE process died"
    return 0.0, "unattributable crash (charged to TEST)"


def tg(text, title=""):
    tok = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat = os.environ.get("TELEGRAM_CHAT_ID", "")
    if not tok or not chat:
        return
    body = f"{title}\n\n{text}" if title else text
    try:
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{tok}/sendMessage",
            data=json.dumps({"chat_id": chat, "text": body}).encode(),
            headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=25)
    except Exception as e:  # noqa: BLE001
        print(f"[tg] failed: {e!r}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-exe", required=True)
    ap.add_argument("--base-exe", required=True)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--movetime", type=int, default=300)
    ap.add_argument("--label", default="ab-test")
    # 1 = one game at a time - the honest setting for a THREADS test,
    # where two concurrent games would leave the helpers no idle core.
    ap.add_argument("--workers", type=int, default=2)
    # Per-side hash: the harness used to force 64MB on both engines, so a
    # "bigger hash" experiment could never be measured at all.
    ap.add_argument("--test-hash", type=int, default=64)
    ap.add_argument("--base-hash", type=int, default=64)
    # Extra CLI args per side - e.g. --test-args "--evalparams FILE" to
    # A/B eval WEIGHTS with the same binary (no code change, no oracle
    # churn: the oracle pins Rust-vs-Python parity, which baking tuned
    # defaults into the source would intentionally break).
    ap.add_argument("--test-args", default="")
    ap.add_argument("--base-args", default="")
    args = ap.parse_args()

    def make_pair():
        a = UciEngine(f'"{args.test_exe}" {args.test_args}'.strip(), "TEST")
        b = UciEngine(f'"{args.base_exe}" {args.base_args}'.strip(), "BASE")
        for e, mb in ((a, args.test_hash), (b, args.base_hash)):
            e._send(f"setoption name Hash value {mb}")
            e._send("isready")
            e._wait("readyok", 10)
        return a, b

    lock = threading.Lock()
    # Results keyed by GAME INDEX (not append order): workers finish games out
    # of order, but pentanomial summarize() needs consecutive (2k, 2k+1) pairs
    # aligned, so we reorder by index before summarizing.
    results = {}
    jobs = queue.Queue()
    for i in range(args.games):
        jobs.put(i)

    def worker(wid):
        try:
            a, b = make_pair()
        except Exception as e:  # noqa: BLE001
            print(f"[ab] worker {wid} start failed: {e!r}", flush=True)
            return
        try:
            while True:
                try:
                    i = jobs.get_nowait()
                except queue.Empty:
                    break
                opening = OPENINGS[(i // 2) % len(OPENINGS)]
                test_is_white = (i % 2 == 0)
                try:
                    res, _ = _play_with_side_depths(a, b, opening, test_is_white,
                                                    None, None, args.movetime, MAXMV)
                except Exception as e:  # noqa: BLE001
                    # Never drop the game — attribute the crash and score it,
                    # so a crashy build cannot hide its losses from the gate.
                    res, why = _crash_result(e, a, b)
                    print(f"[ab] game err w{wid}: {e!r} -> {why}, scored {res}",
                          flush=True)
                    with lock:
                        results[i] = res
                    try:
                        a.quit(); b.quit()
                    except Exception:
                        pass
                    try:
                        a, b = make_pair()
                    except Exception as e2:  # noqa: BLE001
                        print(f"[ab] w{wid} respawn failed: {e2!r}", flush=True)
                        return
                    continue
                with lock:
                    results[i] = res
                    done = len(results)
                    if done % 20 == 0:
                        vals = list(results.values())
                        w = sum(1 for r in vals if r == 1.0)
                        d = sum(1 for r in vals if r == 0.5)
                        l = sum(1 for r in vals if r == 0.0)
                        print(f"[ab] {done}/{args.games} TEST {w}-{l}-{d}",
                              flush=True)
        finally:
            try:
                a.quit(); b.quit()
            except Exception:
                pass

    t0 = time.time()
    threads = [threading.Thread(target=worker, args=(k,)) for k in range(args.workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    mins = round((time.time() - t0) / 60.0, 1)
    if not results:
        tg(f"{args.label}: A/B produced no games (engine start failure?)",
           title="YourFish cloud A/B ERROR")
        sys.exit(1)
    # Reorder by game index so consecutive (2k, 2k+1) seat-swap pairs align for
    # the pentanomial estimate. With H1 every game records a result, so this is
    # normally the full 0..games-1 range; a truly lost worker just yields fewer.
    ordered = [results[i] for i in range(args.games) if i in results]
    s = summarize(ordered, "TEST", "BASE")
    verdict = (f"TEST vs BASE: {s['wins']}-{s['losses']}-{s['draws']} "
               f"({s['score']*100:.1f}%), Elo {s['elo']:+.0f} "
               f"[{s['elo_lo']:+.0f},{s['elo_hi']:+.0f}] ({s['model']}) | "
               f"{s['n']} games / {s['n_pairs']} pairs @{args.movetime}ms / {mins} min\n"
               f"SPRT LLR {s['llr']:+.2f} [{s['sprt_lower']:.2f},{s['sprt_upper']:.2f}] "
               f"(H0={s['elo0']:+.0f}/H1={s['elo1']:+.0f} Elo) -> {s['sprt_verdict']}")
    # Prefer the SPRT verdict; fall back to the CI lower bound if it's still
    # inconclusive (not enough games to accept either hypothesis yet).
    v = s["sprt_verdict"]
    if v.startswith("H1"):
        call = "DEPLOY-WORTHY (SPRT accepted H1)"
    elif v.startswith("H0"):
        call = "DO NOT DEPLOY (SPRT accepted H0)"
    elif s["elo_lo"] > 0:
        call = "likely gain but SPRT inconclusive - consider more games"
    elif s["score"] >= 0.5:
        call = "positive but not significant"
    else:
        call = "regression/neutral - do not deploy"
    print(f"[verdict] {verdict}\n[call] {call}", flush=True)
    tg(f"{verdict}\n{call}", title=f"YourFish cloud A/B: {args.label}")


if __name__ == "__main__":
    main()
