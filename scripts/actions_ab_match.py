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
    outcomes = []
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
                    print(f"[ab] game err w{wid}: {e!r}", flush=True)
                    try:
                        a.quit(); b.quit()
                    except Exception:
                        pass
                    a, b = make_pair()
                    continue
                with lock:
                    outcomes.append(res)
                    if len(outcomes) % 20 == 0:
                        w = sum(1 for r in outcomes if r == 1.0)
                        d = sum(1 for r in outcomes if r == 0.5)
                        l = sum(1 for r in outcomes if r == 0.0)
                        print(f"[ab] {len(outcomes)}/{args.games} TEST {w}-{l}-{d}",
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
    if not outcomes:
        tg(f"{args.label}: A/B produced no games (engine start failure?)",
           title="YourFish cloud A/B ERROR")
        sys.exit(1)
    s = summarize(outcomes, "TEST", "BASE")
    verdict = (f"TEST vs BASE: {s['wins']}-{s['losses']}-{s['draws']} "
               f"({s['score']*100:.1f}%), Elo {s['elo']:+.0f} "
               f"[{s['elo_lo']:+.0f},{s['elo_hi']:+.0f}] | {s['n']} games "
               f"@{args.movetime}ms / {mins} min")
    call = ("DEPLOY-WORTHY (lower bound > 0)" if s["elo_lo"] > 0 else
            "positive but not significant" if s["score"] >= 0.5 else
            "regression/neutral - do not deploy")
    print(f"[verdict] {verdict}\n[call] {call}", flush=True)
    tg(f"{verdict}\n{call}", title=f"YourFish cloud A/B: {args.label}")


if __name__ == "__main__":
    main()
