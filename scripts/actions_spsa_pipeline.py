"""SPSA eval-parameter tuning on GitHub Actions — one self-chained chunk.

Port of the local spsa_tune.py (scratchpad) to the Actions runner: same SPEC,
same fishtest-style paired-perturbation updates, but state lives in state/
(restored from the previous run's artifact; first run seeds from the repo's
spsa_seed.json — the 2026-07-11 local run's checkpoint at k=120).

Runs until --budget-min is exhausted, checkpoints every 10 iterations, and
Telegrams the drift summary at the end of the chunk. Deployment is NOT done
here: when the drift stabilizes across runs, harvest the params locally and
put them through the usual gate -> 300-game A/B -> deploy pipeline.

Env: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID (repo secrets, optional).
"""
import argparse
import json
import os
import random
import shutil
import sys
import threading
import time
import urllib.request

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)
from ab_harness import OPENINGS, UciEngine, _play_with_side_depths  # noqa: E402

EXE = os.path.join(_ROOT, "engine", "target", "release",
                   "yourfish.exe" if os.name == "nt" else "yourfish")
STATE_DIR = os.path.join(_ROOT, "state")
STATE = os.path.join(STATE_DIR, "spsa_state.json")
SEED = os.path.join(_ROOT, "spsa_seed.json")
OUT = os.path.join(STATE_DIR, "spsa_tuned_params.txt")

MT = 300              # ms/move
MAXMV = 200
PAIRS_PER_BATCH = 2   # 2 pairs = 4 concurrent engines (4 vCPU runner)
R0 = 0.10
R_DECAY_K = 150.0

# (name, start, c (perturbation), lo, hi) — material frozen on purpose.
# MUST match engine/src/eval.rs defaults and the local spsa_tune.py SPEC.
SPEC = [
    ("doubled", 10, 5, 0, 60),
    ("isolated", 15, 5, 0, 60),
    ("passed_4", 20, 8, 0, 120),
    ("passed_5", 40, 12, 0, 180),
    ("passed_6", 70, 18, 0, 260),
    ("passed_7", 120, 25, 0, 400),
    ("shield_pawn", 10, 5, 0, 50),
    ("king_open_file", 15, 6, 0, 60),
    ("king_open_file_extra", 10, 5, 0, 50),
    ("katt_div", 3, 1, 1, 12),
    ("katt_cap", 44, 10, 10, 100),
    ("rook_open", 20, 8, 0, 80),
    ("rook_seventh", 20, 8, 0, 80),
    ("bishop_pair", 50, 12, 0, 150),
    ("mobility", 2, 1, 0, 8),
    ("tempo", 15, 6, 0, 60),
    ("rook_behind_passer", 0, 8, 0, 60),
    ("passed_blocker_pct", 0, 15, 0, 100),
    ("knight_outpost", 0, 10, 0, 80),
]
NAMES = [s[0] for s in SPEC]
START = [float(s[1]) for s in SPEC]
C = [float(s[2]) for s in SPEC]
LO = [s[3] for s in SPEC]
HI = [s[4] for s in SPEC]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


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
        log(f"tg failed: {e!r}")


def clampi(vals):
    return [max(lo, min(hi, int(round(v)))) for v, lo, hi in zip(vals, LO, HI)]


def write_params(path, ints):
    with open(path, "w", encoding="utf-8") as f:
        for n, v in zip(NAMES, ints):
            f.write(f"{n} {int(round(v))}\n")


def play_pair(pair_id, plus_file, minus_file, opening):
    a = UciEngine(f'"{EXE}" --evalparams "{plus_file}"', f"P{pair_id}")
    b = UciEngine(f'"{EXE}" --evalparams "{minus_file}"', f"M{pair_id}")
    for e in (a, b):
        e._send("setoption name Hash value 64")
        e._send("isready")
        e._wait("readyok", 10)
    try:
        r1, _ = _play_with_side_depths(a, b, opening, True, None, None, MT, MAXMV)
        r2, _ = _play_with_side_depths(a, b, opening, False, None, None, MT, MAXMV)
        return int(round(2 * (r1 + r2))) - 2  # -2..+2 (plus engine's margin)
    finally:
        try:
            a.quit()
            b.quit()
        except Exception:  # noqa: BLE001
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-min", type=float, default=280.0)
    args = ap.parse_args()
    deadline = time.time() + args.budget_min * 60

    os.makedirs(STATE_DIR, exist_ok=True)
    theta, k0 = list(START), 0
    src = None
    for cand in (STATE, SEED):
        if os.path.exists(cand):
            try:
                st = json.load(open(cand, encoding="utf-8"))
                theta, k0 = st["theta"], st["k"]
                src = cand
                break
            except Exception:  # noqa: BLE001
                pass
    log(f"SPSA chunk start: k0={k0} (from {os.path.basename(src) if src else 'defaults'}), "
        f"budget {args.budget_min:.0f} min, {len(SPEC)} params")

    games, k = 0, k0
    while time.time() < deadline:
        k += 1
        rk = R0 / (1.0 + k / R_DECAY_K) ** 0.602
        grads = [0.0] * len(SPEC)
        results = []
        lock = threading.Lock()
        threads = []

        def one_pair(pid):
            delta = [random.choice((-1, 1)) for _ in SPEC]
            raw_plus = [int(round(t + c * d)) for t, c, d in zip(theta, C, delta)]
            raw_minus = [int(round(t - c * d)) for t, c, d in zip(theta, C, delta)]
            plus = clampi(raw_plus)
            minus = clampi(raw_minus)
            # A clamped probe is one-sided/half-width; crediting its result at
            # the full 2c spacing corrupts theta for at-bound params (the three
            # zero-start terms drifted on pure artifact, 2026-07-11 review).
            # Zero those params' gradient contribution for this pair.
            for i in range(len(SPEC)):
                if plus[i] != raw_plus[i] or minus[i] != raw_minus[i]:
                    delta[i] = 0
            pf = os.path.join(STATE_DIR, f"spsa_plus_{pid}.txt")
            mf = os.path.join(STATE_DIR, f"spsa_minus_{pid}.txt")
            write_params(pf, plus)
            write_params(mf, minus)
            opening = OPENINGS[(k * PAIRS_PER_BATCH + pid) % len(OPENINGS)]
            try:
                d = play_pair(pid, pf, mf, opening)
            except Exception as e:  # noqa: BLE001
                log(f"pair {pid} err: {e!r}")
                return
            with lock:
                results.append(d)
                for i in range(len(SPEC)):
                    grads[i] += (d / 2.0) * delta[i]

        for pid in range(PAIRS_PER_BATCH):
            t = threading.Thread(target=one_pair, args=(pid,))
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
        if not results:
            continue
        games += 2 * len(results)
        for i in range(len(SPEC)):
            theta[i] += rk * C[i] * grads[i] / len(results)
            theta[i] = max(LO[i], min(HI[i], theta[i]))
        if k % 10 == 0:
            json.dump({"theta": theta, "k": k},
                      open(STATE, "w", encoding="utf-8"))
        if k % 25 == 0:
            diffs = [f"{n}:{s[1]}->{int(round(t))}"
                     for n, s, t in zip(NAMES, SPEC, theta)
                     if int(round(t)) != s[1]]
            log(f"iter {k} ({games} games this chunk, rk={rk:.4f}): "
                + (", ".join(diffs) or "no drift"))

    json.dump({"theta": theta, "k": k}, open(STATE, "w", encoding="utf-8"))
    final = clampi(theta)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(f"# SPSA cloud checkpoint k={k}\n")
        for n, v in zip(NAMES, final):
            f.write(f"{n} {v}\n")
    changed = [f"{n}: {s[1]} -> {v}"
               for n, s, v in zip(NAMES, SPEC, final) if v != s[1]]
    log(f"chunk done: k={k} (+{k - k0} iters, {games} games)")
    tg(f"SPSA cloud chunk: iters {k0}->{k} (+{games} games).\nDrift vs defaults:\n"
       + ("\n".join(changed) or "none"),
       title="🔧 SPSA LOOP chunk done")


if __name__ == "__main__":
    main()
