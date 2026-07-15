"""NNUE training pipeline for GitHub Actions — one time-budgeted chunk.

Each run (chained every ~5h by the workflow):
  1. restore state/  (cumulative CSV + weight checkpoint + meta, downloaded
     from the previous run's artifact by the workflow)
  2. DATAGEN: all-cores parallel self-play rounds -> new CSV shards -> merged
     into the cumulative training CSV (the artifact the user asked for)
  3. TRAIN: resumable chunk on the cumulative CSV (wall-clock capped)
  4. EXPORT + A/B: quantified net vs handcrafted, verdict to Telegram
  5. leave state/ ready for artifact upload; meta.json carries run counters

Telegram updates at every stage via scripts/tg_notify.py. Every stage is
wall-clock budgeted so the job always finishes inside the Actions 6h cap.
"""
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
os.chdir(REPO)
from tg_notify import notify  # noqa: E402

ENGINE = os.path.join("engine", "target", "release",
                      "yourfish" + (".exe" if os.name == "nt" else ""))
STATE = os.path.join(REPO, "state")
CUM_CSV = os.path.join(STATE, "training_data_actions.csv")
CKPT = os.path.join(STATE, "weights_actions.npy")
META = os.path.join(STATE, "meta.json")


def sh(cmd, **kw):
    print(f"[pipe] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, **kw)


def load_meta():
    if os.path.exists(META):
        with open(META, encoding="utf-8") as f:
            return json.load(f)
    return {"run": 0, "epochs_done": 0, "rows": 0, "last_ab": None,
            "last_val": None}


def save_meta(meta):
    with open(META, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)


def count_rows(path):
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8", errors="replace") as f:
        return max(0, sum(1 for _ in f) - 1)


def merge_shards(shards, dest):
    """Append shard rows onto the cumulative CSV (header written once)."""
    new_rows = 0
    fresh = not os.path.exists(dest)
    with open(dest, "a", encoding="utf-8", newline="") as out:
        w = csv.writer(out)
        if fresh:
            w.writerow(["fen", "score", "result"])
        for shard in shards:
            with open(shard, encoding="utf-8", errors="replace") as f:
                r = csv.reader(f)
                for i, row in enumerate(r):
                    if i == 0 and row and row[0].strip().lower() == "fen":
                        continue
                    if len(row) >= 3:
                        w.writerow(row[:3])
                        new_rows += 1
    return new_rows


def stage_datagen(minutes, cores, meta, games_per_round=120, depth=6):
    """Parallel self-play rounds until the datagen budget is spent."""
    t_end = time.time() + minutes * 60
    procs_n = max(1, cores - 1)
    total_new = 0
    rnd = 0
    while time.time() < t_end - 120:
        rnd += 1
        shards, procs = [], []
        for i in range(procs_n):
            shard = os.path.join(STATE, f"shard_r{rnd}_p{i}.csv")
            shards.append(shard)
            seed = meta["run"] * 10_000 + rnd * 100 + i
            procs.append(subprocess.Popen(
                [ENGINE, "datagen", "--games", str(games_per_round),
                 "--depth", str(depth), "--seed", str(seed),
                 "--random-openings", "8", "--quiet-only",
                 "--hash", "32", "--out", shard],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        for p in procs:
            # generous per-round ceiling; rounds are sized to ~5-10 min
            try:
                p.wait(timeout=max(180, (t_end - time.time()) + 300))
            except subprocess.TimeoutExpired:
                p.kill()
        got = merge_shards([s for s in shards if os.path.exists(s)], CUM_CSV)
        total_new += got
        for s in shards:
            if os.path.exists(s):
                os.remove(s)
        print(f"[pipe] datagen round {rnd}: +{got} rows "
              f"({(t_end - time.time())/60:.0f} min left)", flush=True)
    return total_new


# v4 is a PURE Stockfish-self-play bank: the lichess teacher stage is off
# (target 0) because that DB is a material-equal bubble (94% within 2 pawns).
TEACHER_TARGET_ROWS = 0
GAME_TARGET_ROWS = 20_000_000
# Bank history:
#   v2 dropped mate rows (21% of v1 was +/-2000 mate clamps -> training
#      stalled at ~600cp RMSE) and |cp| > 1000.
#   v3 added self-play rows labeled by Stockfish, but self-played with OUR
#      engine at 60ms -> so weak the positions were mostly DECIDED (measured
#      avg |material| 875cp, 42% queen-class, only 17% within a pawn). Mixed
#      with the too-balanced lichess DB, the net plateaued (~148cp RMSE) and
#      lost: it could count material but not judge near-balanced middlegames.
#   v4 REBUILDS from scratch: drop both bad halves (lichess bubble + weak
#      self-play) and bank ONLY Stockfish-vs-Stockfish self-play (book opening
#      + random plies, SF plays out, its search score is the label). Measured
#      distribution is realistic: ~66% within a pawn, ~1/3 imbalance tail,
#      avg ~300cp -- the shape a competent eval must cover.
#   v5 (2026-07-12) SCALES THE DATA. v4's bank was capped at 2M rows and the
#      net plateaued at ~119cp validation RMSE - an eval with 119cp of error
#      cannot tell a pawn-up position from an equal one, so it lost every A/B
#      (-255 to -800 Elo). Real NNUE training uses 100M-1B positions; we were
#      feeding it ~1% of that. The architecture, the Stockfish labels and the
#      export path were all verified sound (2026-07-11 review) - the net was
#      simply starved. v5 keeps everything and raises the bank to 20M rows.
BANK_VERSION = 5

# The A/B match is only worth its runner time once the net can actually tell
# positions apart. At 102cp validation RMSE the eval cannot separate a pawn-up
# position from an equal one, and the match duly came back 0/16/0 (-800 Elo) on
# runs #3 and #4 - two runs that each spent ~45 min (ab_min + slack, carved out
# of the TRAINING window) to reprove a foregone conclusion. Skip the match until
# val RMSE clears this gate and give the time back to the actual bottleneck:
# data and epochs.
AB_GATE_CP = 60.0


def apply_bank_version(meta):
    ver = meta.get("bank_ver", 1)
    if ver == BANK_VERSION:
        return
    # v4 is a full rebuild: the v2 lichess-DB rows are material-blind and the
    # v3 weak-self-play rows are mostly-decided blowouts. Both go; the bank is
    # rebuilt purely from realistic Stockfish self-play.
    if os.path.exists(CUM_CSV):
        os.remove(CUM_CSV)
    if os.path.exists(CKPT):
        os.remove(CKPT)
    meta["epochs_done"] = 0
    meta["teacher_lines"] = 0
    meta["game_rows"] = 0
    meta["rows"] = 0
    meta["bank_ver"] = BANK_VERSION
    print(f"[pipe] bank version -> v{BANK_VERSION}: full rebuild, old CSV "
          f"dropped (10x data target)", flush=True)
    notify(f"bank v{BANK_VERSION}: full rebuild, target {GAME_TARGET_ROWS:,} rows "
           f"(10x the v4 cap). v4 plateaued at ~119cp val RMSE because 2M "
           f"positions is ~1% of what NNUE needs - the net was starved, not "
           f"broken. Same Stockfish self-play labels, same architecture, same "
           f"verified export path. Checkpoint reset; expect several runs of "
           f"pure datagen before training gets interesting.",
           title="🧹 BANK v5 — 10x data rebuild")


def stage_teacher(minutes, meta):
    """Stream-convert a fresh slice of the Lichess eval DB (Stockfish teacher)
    onto the cumulative CSV. Collection is finite: once TEACHER_TARGET_ROWS
    are banked, later runs skip straight to training."""
    from lichess_eval_convert import convert
    apply_bank_version(meta)
    have = count_rows(CUM_CSV)
    if have >= TEACHER_TARGET_ROWS:
        print(f"[pipe] teacher data complete ({have} rows) - skipping collection",
              flush=True)
        return 0
    skip = meta.get("teacher_lines", 0)
    want = TEACHER_TARGET_ROWS - have
    written, consumed = convert(CUM_CSV, max_rows=want, skip=skip,
                                min_depth=20, append=True,
                                max_seconds=minutes * 60)
    meta["teacher_lines"] = skip + consumed
    return written


def stage_sf_datagen(minutes, meta):
    """Append SF-labeled self-play rows (game-trajectory coverage) to the
    cumulative CSV. Needs SF_EXE (the workflow downloads Stockfish)."""
    apply_bank_version(meta)
    have = meta.get("game_rows", 0)
    if have >= GAME_TARGET_ROWS:
        print(f"[pipe] game rows complete ({have}) - skipping", flush=True)
        return 0
    sf = os.environ.get("SF_EXE", "")
    if not sf or not os.path.exists(sf):
        print("[pipe] SF_EXE not set/found - skipping sf datagen", flush=True)
        return 0
    if minutes < 3:
        return 0
    from sf_label_datagen import generate
    workers = max(2, (os.cpu_count() or 2) - 1)
    written = generate(sf, CUM_CSV, max_rows=GAME_TARGET_ROWS - have,
                       max_seconds=minutes * 60, sf_depth=10,
                       workers=workers, append=True)
    meta["game_rows"] = have + written
    return written


def stage_train(minutes, epochs=200):
    cmd = [sys.executable, "nnue_train3.py", "--data", CUM_CSV,
           "--epochs", str(epochs), "--batch-size", "256", "--lr", "1e-3",
           "--weights", CKPT, "--max-minutes", str(int(minutes)),
           # Blend cp-space loss in (default 0.5). Overridable via env so the
           # loop can sweep it without a code edit; keeps gradient on the
           # decisive tail the keep-gate grades, the main lever past ~0.60 corr.
           "--cp-weight", os.environ.get("NNUE_CP_WEIGHT", "0.5")]
    if os.path.exists(CKPT):
        cmd += ["--init-weights", CKPT]
    r = sh(cmd, capture_output=True, text=True)
    tail = "\n".join((r.stdout or "").splitlines()[-25:])
    print(tail, flush=True)
    epochs_done = len(re.findall(r"^Epoch \d+/", r.stdout or "", re.M))
    m = re.findall(r"val_cpRMSE=(\d+)", r.stdout or "")
    val = int(m[-1]) if m else None
    if r.returncode != 0:
        raise RuntimeError(f"training failed:\n{(r.stderr or '')[-800:]}")
    return epochs_done, val


def stage_ab(games=16, movetime=100):
    binp = os.path.join(STATE, "weights_actions.bin")
    r = sh([sys.executable, os.path.join("tools", "nnue_export.py"), CKPT, binp],
           capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"export failed: {(r.stderr or '')[-400:]}")
    r = sh([sys.executable, "ab_harness.py",
            "--a", f"{ENGINE} --nnue {binp}", "--b", ENGINE,
            "--games", str(games), "--movetime", str(movetime)],
           capture_output=True, text=True, timeout=45 * 60)
    out = r.stdout or ""
    print("\n".join(out.splitlines()[-12:]), flush=True)
    wld = re.search(r"A W/L/D:\s*(\d+)\s*/\s*(\d+)\s*/\s*(\d+)", out)
    elo = re.search(r"Elo\(A-B\):\s*(-?\d+)", out)
    los = re.search(r"LOS\s*:\s*([\d.]+)%", out)
    return {"wld": wld.groups() if wld else None,
            "elo": int(elo.group(1)) if elo else None,
            "los": float(los.group(1)) if los else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-min", type=float, default=290,
                    help="total wall-clock budget for this run")
    ap.add_argument("--source", choices=("lichess", "selfplay"),
                    default="lichess",
                    help="training data: Stockfish-teacher (lichess eval DB) "
                         "or engine self-play")
    ap.add_argument("--datagen-frac", type=float, default=0.35)
    ap.add_argument("--ab-min", type=float, default=35)
    args = ap.parse_args()
    t0 = time.time()
    cores = os.cpu_count() or 2
    meta = load_meta()
    meta["run"] += 1
    run_no = meta["run"]

    notify(f"run #{run_no} started on a {cores}-core runner. "
           f"Budget {args.budget_min:.0f} min "
           f"(state: {meta['rows']} rows, {meta['epochs_done']} epochs so far).",
           title="🚀 NNUE LOOP — RUN STARTED")
    try:
        os.makedirs(STATE, exist_ok=True)
        if not os.path.exists(ENGINE):
            raise RuntimeError(f"engine binary missing at {ENGINE}")

        dg_min = args.budget_min * args.datagen_frac
        if args.source == "lichess":
            t_dg = time.time()
            teach_rows = stage_teacher(dg_min, meta)
            left = dg_min - (time.time() - t_dg) / 60
            game_rows = stage_sf_datagen(left, meta)
            new_rows = teach_rows + game_rows
            src = (f"rows ({teach_rows} lichess-teacher + {game_rows} "
                   f"SF-labeled self-play; game bank "
                   f"{meta.get('game_rows', 0)}/{GAME_TARGET_ROWS})")
        else:
            new_rows = stage_datagen(dg_min, cores, meta)
            src = "self-play rows"
        meta["rows"] = count_rows(CUM_CSV)
        save_meta(meta)
        notify(f"run #{run_no}: +{new_rows} {src} "
               f"({meta['rows']} total in the cumulative CSV). Training next.",
               title="📊 DATA STAGE DONE")

        # Reserve A/B time only when the PREVIOUS run's net cleared the gate -
        # the training budget has to be sized before we know this run's val, so
        # the decision keys off last_val. A net that crosses the gate this run
        # gets its match on the next one; a one-run delay costs nothing.
        prev_val = meta.get("last_val")
        ab_due = prev_val is not None and prev_val <= AB_GATE_CP
        reserve = args.ab_min if ab_due else 0.0

        remaining = args.budget_min - (time.time() - t0) / 60 - reserve - 10
        epochs, val = stage_train(max(10, remaining))
        meta["epochs_done"] += epochs
        meta["last_val"] = val
        save_meta(meta)
        notify(f"run #{run_no}: +{epochs} epochs (total {meta['epochs_done']}), "
               f"best val RMSE {val}cp. "
               + ("A/B match next." if ab_due else
                  f"A/B skipped (gate {AB_GATE_CP:.0f}cp)."),
               title="🧠 TRAINING CHUNK DONE")

        if not ab_due:
            meta["last_ab"] = None
            save_meta(meta)
            notify(f"run #{run_no}: no A/B - val RMSE {val}cp is above the "
                   f"{AB_GATE_CP:.0f}cp gate, so the net still cannot separate "
                   f"a pawn-up position from an equal one and the match is a "
                   f"foregone loss. {args.ab_min + 10:.0f} min went to data and "
                   f"epochs instead. The match resumes automatically once val "
                   f"clears the gate.",
                   title="⏭ A/B SKIPPED — net not ready")
        else:
            ab = stage_ab()
            meta["last_ab"] = ab
            save_meta(meta)
            wld = "/".join(ab["wld"]) if ab["wld"] else "?"
            notify(f"run #{run_no}: NNUE vs handcrafted W/L/D {wld}, "
                   f"Elo {ab['elo']}, LOS {ab['los']}%. "
                   f"(keep rule: +Elo and LOS ≥ 75%)",
                   title="⚔️ A/B RESULT")

        took = (time.time() - t0) / 60
        notify(f"run #{run_no} finished cleanly in {took:.0f} min. "
               f"Artifacts uploading; next run chains automatically unless "
               f"you stop the loop (repo variable NNUE_LOOP=off).",
               title="✅ RUN COMPLETE")
    except Exception as e:  # noqa: BLE001
        notify(f"run #{run_no} FAILED: {e!r}. The loop will still chain the "
               f"next run; stop it with repo variable NNUE_LOOP=off.",
               title="❌ RUN FAILED")
        raise


if __name__ == "__main__":
    main()
