---
name: yourfish-contribution-rules
description: >
  Engineering rules for the YourFish chess engine. Read and follow these before
  adding a feature or fixing a bug. The guiding principle: keep the codebase
  clean and make sure changes never break or silently alter existing behaviour.
---

# YourFish Contribution Rules

These rules apply to every change in this repository (`yourfish.py`, `server.py`,
`tools/nnue_train.py`, `static/`, and the tests). They exist to keep the engine
correct, readable, and safe to extend.

## 1. Core principle — do not disturb working code

- **Touch the minimum.** Change only what the task requires. Do not reformat,
  rename, or "tidy" unrelated lines in the same edit — it hides the real change
  in the diff and risks breaking something that already works.
- **Preserve existing behaviour.** A bug fix or feature must not alter the result
  of any other code path. If a change *must* affect shared behaviour, call it out
  explicitly and update the affected callers and tests in the same change.
- **No drive-by rewrites.** Refactors are separate, clearly-labelled changes —
  never bundled into a feature or bug fix.
- **Respect the public surface.** `yourfish.py` is imported by `server.py` and
  `tools/nnue_train.py`. Before renaming or removing any function, constant, or class,
  search for every importer and update them together. Treat the names in those
  `from yourfish import (...)` lists as an API contract.

## 2. Keep the codebase clean

- **No duplicated code.** Never copy a block "just in case." (The test suite was
  once accidentally pasted twice — that kind of duplication must be removed, not
  added.)
- **One source of truth.** A piece of logic lives in exactly one place. If two
  call sites need it, extract a function rather than copy it.
- **Readable over clever.** Prefer one statement per line. Avoid long
  `;`-chained one-liners in any code you add — they are hard to debug and review.
- **Remove dead code.** Delete unused imports, variables, and functions you
  introduce or that your change makes obsolete. Do not leave commented-out code.
- **Name things honestly.** A function called `make_move` must make a move with
  no surprising side effects. Avoid parallel `*_v2` / `_orig_*` naming for new
  code; if behaviour must change, change it in place behind tests.

## 3. No import-time side effects

- Modules must be **safe to import**. Do not mutate global interpreter state
  (e.g. reassigning `sys.stdout` / `sys.stderr`, opening files, starting threads,
  or running a game) at module top level.
- Anything that runs the program belongs under `if __name__ == "__main__":` or
  inside an explicit `main()` — never at import scope. Importing a module for its
  functions (as the tests and the server do) must have zero observable effects.

## 4. Concurrency and shared state

- The server runs the **live game** and the **analysis worker** on different
  threads. Per-search mutable state (transposition table, killers, history,
  node counter) is isolated in a `SearchState` instance — **one per purpose**.
  Never reintroduce module-level mutable search globals.
- **Module-level singletons are shared by all threads.** If you add caches,
  accumulators, or buffers that search reads/writes (for example NNUE
  accumulators/weights), they must either be immutable, per-`SearchState`, or
  guarded by a lock. Do not let one search corrupt another's state.
- All access to the global `game` dict and analysis state goes through the
  existing locks (`_lock`, `_analysis_lock`). New routes and threads must take
  the same locks; never read or mutate shared state lock-free.
- Use the game-epoch id (`game_id`) pattern when starting a background thread so
  a stale thread cannot apply results to a newer game.

## 5. Chess correctness

- Move generation, make/unmake, zobrist, and NNUE accumulator updates must stay
  in lockstep. If you add a move type or a board-state field, update **make,
  unmake, zobrist hashing, and the NNUE feature path together** — a mismatch
  causes silent search corruption and repetition-detection bugs.
- Any function that mutates the board must be perfectly reversible by its unmake
  counterpart. Verify with a make → unmake round-trip on a representative
  position before relying on it.
- Game-rule logic (checkmate, stalemate, repetition, 50/75-move, insufficient
  material, draw offers) must match the FIDE rules already encoded. When in
  doubt, prefer the stricter, standard interpretation and add a test.

## 6. Tests are mandatory

- **Run the suite before and after every change:** `python tests/test_yourfish.py`.
  It must print `=== Results: N passed, 0 failed ===` with **no traceback after
  it**. A trailing error means something is wrong even if counts look fine.
- **Every bug fix gets a regression test** that fails before the fix and passes
  after.
- **Every new feature gets tests** covering the normal case and at least one edge
  case.
- Keep tests importable and side-effect-free, consistent with rule 3. Do not
  duplicate the suite or re-run setup blocks.

## 7. Before you finish — checklist

1. Does the change touch only what the task needs?
2. Could it alter the output of any existing code path? If so, is that intended,
   documented, and covered by tests?
3. Is all new code free of duplication, dead code, and import-time side effects?
4. Is shared/threaded state still correctly isolated or locked?
5. Do make/unmake/zobrist/NNUE still agree?
6. Does `python tests/test_yourfish.py` pass cleanly with no trailing traceback?
7. Are new/changed behaviours covered by tests?

If you cannot answer "yes" to all seven, the change is not done.
