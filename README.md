<div align="center">

# ♟️ YourFish

**A chess engine and full game platform — written from scratch in Python.**

No chess libraries. The core engine is pure standard library; the web app and NNUE
trainer add only Flask and numpy. It grows from a terminal game into a Lichess-styled
web app with a chess.com-style post-game review.

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![Engine](https://img.shields.io/badge/engine-pure%20stdlib-success.svg)](#-engine-yourfishpy)
[![Protocol](https://img.shields.io/badge/UCI-compatible-orange.svg)](#run-as-a-uci-engine)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](#-license)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)](#run-the-tests)

</div>

---

## ✨ Highlights

- **A real engine, from zero** — alpha-beta + iterative deepening, transposition
  table, quiescence with Static Exchange Evaluation, null-move, LMR, futility,
  aspiration windows, killer/history ordering, a tapered hand-crafted evaluation,
  and an optional from-scratch **NNUE**.
- **Plays anywhere** — terminal, any **UCI** GUI (Arena, Cutechess, Banksia), or the
  built-in browser app.
- **chess.com-style Game Review** — per-player accuracy, the full move-classification
  taxonomy, estimated game & phase ratings, best-move arrows, and a coach headline.
- **Honest about strength** — ships with `ab_harness.py`, a self-play A/B tester that
  reports score, **Elo ± 95% CI**, and **LOS**, so every engine change is measured,
  not guessed.

---

## 📸 Screenshots

> Drop images into `docs/screenshots/` with the names below and they'll render here.
> (They can be captured from a live `python server.py` session.)

<div align="center">

| Play | Game Review |
|:---:|:---:|
| ![Play screen](docs/screenshots/play.png) | ![Game review](docs/screenshots/review.png) |
| Click-to-move board, eval bar, clocks, captured material | Accuracy, classifications, estimated rating |

| Move classifications | Evaluation graph |
|:---:|:---:|
| ![Classifications](docs/screenshots/classifications.png) | ![Eval graph](docs/screenshots/graph.png) |
| Brilliant · Great · Best · … · Blunder | Turning points across the whole game |

</div>

---

## 🚀 Features

### Engine (`yourfish.py`)
- **10×12 mailbox** board; full legal move generation (castling, en passant, promotion)
- **Alpha-beta** + **iterative deepening** + **aspiration windows**
- **Zobrist hashing** + **transposition table** (bounded, with eviction)
- **Quiescence search** with **Static Exchange Evaluation (SEE)** pruning of losing captures
- **Null-move pruning**, **Late Move Reductions**, **futility pruning**
- **Killer** + **history** heuristics, **MVV-LVA** capture ordering
- Tapered evaluation: **piece-square tables** (MG/EG), **pawn structure** (doubled,
  isolated, backward, passed), **king safety**, **mobility**, **bishop pair**,
  **rooks on open files**
- **Opening book** for common 1.e4 / 1.d4 / 1.Nf3 lines
- **Optional NNUE** evaluation (HalfKP, opt-in via `--nnue weights.npy`), with automatic
  fallback to the hand-crafted eval
- **UCI protocol** — drops into Arena, Cutechess, Banksia, or any UCI GUI
- Thread-safe `SearchState` so live play and background analysis never share state

### Web app (`server.py` + `static/index.html`)
Flask backend driving a single-file, dependency-free frontend:
- Click-to-move board with legal-move dots, last-move highlight, check glow
- **Animated piece movement**, two-tone pieces, chess.com-green board
- Timed play (bullet / blitz / rapid + Fischer increment), flag-on-time, captured material
- **All draw rules** — threefold/fivefold repetition, 50/75-move, insufficient material,
  plus human/AI draw **offers**
- Live **eval bar** + post-match **evaluation graph**
- **Game Review (chess.com-style):** per-player accuracy, move classifications
  (Brilliant · Great · Best · Excellent · Good · Book · Inaccuracy · Mistake · Miss ·
  Blunder), estimated game rating, opening/middlegame/endgame ratings, best-move arrows,
  a coach headline, and move-by-move navigation with an Explore mode
- Analysis is **pre-computed during your turn** (while the engine is idle) so the report
  is near-instant, with SSE progress streaming

### Training (`tools/nnue_train.py`)
Self-play data generation → from-scratch NNUE training in numpy (manual backprop + Adam).

### Tooling
- **`ab_harness.py`** — UCI self-play A/B strength tester: pits any two engine commands
  (git revisions, NNUE vs hand-crafted, two depths) and reports score, Elo ± 95% CI, and LOS
- **`tests/test_yourfish.py`** — engine unit tests (board, movegen, SEE, search, …)
- **`test_server_analysis.py`** — unit tests for the review/analysis taxonomy
- **`SKILL.md`** — contribution rules for keeping the codebase clean and changes non-breaking

---

## 📦 Installation

```bash
git clone https://github.com/murthyroshan/chess-engine.git
cd chess-engine
```

| What you want to run | Install |
|----------------------|---------|
| Terminal / UCI engine | nothing (pure stdlib) |
| Browser web app | `pip install flask flask-cors` |
| NNUE training / `--nnue` | `pip install numpy` |

---

## 🎮 Usage

```bash
# Play in the browser (opens http://127.0.0.1:8765 automatically)
python server.py

# Play in the terminal
python yourfish.py            # type moves like: e2e4

# Run as a UCI engine
python yourfish.py uci

# Run the engine with a trained NNUE network
python yourfish.py uci --nnue weights.npy
```

### Generate data & train an NNUE
```bash
python tools/nnue_train.py --generate --games 200 --depth 4   # self-play -> training_data.csv
python tools/nnue_train.py --train --epochs 5 --batch-size 256 # -> weights.npy
```

### Measure an engine change (A/B)
```bash
# Sanity: a deeper engine should win
python ab_harness.py --games 40 --depth 4 --b-depth 3

# Did my change help? (keep a baseline copy of the old engine first)
python ab_harness.py --games 60 --depth 4 \
  --a "python yourfish.py uci" --b "python yourfish_base.py uci"
```

### Run the tests
```bash
python tests/test_yourfish.py          # engine: prints "=== Results: N passed, 0 failed ==="
python test_server_analysis.py   # review/analysis taxonomy
```

---

## 🧠 How it works

```
                     ┌─────────────────────────────────────────┐
   UCI GUI ──uci──▶  │              yourfish.py                 │
   Terminal ──────▶  │  search: αβ · ID · TT · quiescence+SEE   │
                     │  pruning: null-move · LMR · futility     │
                     │  ordering: TT · SEE · MVV-LVA · killers  │
                     │  eval: tapered PST + structure  │ NNUE   │
                     └───────────────────┬─────────────────────┘
                                         │ (shared engine)
   Browser ◀──HTTP/SSE──┐                ▼
                        │      ┌──────────────────────┐
   static/index.html ◀──┴────▶ │       server.py      │
   (board, review,            │  games · clocks · draws │
    eval bar, graph)          │  analysis pipeline      │
                              └──────────────────────────┘
```

- **Search → eval:** the search calls a single evaluation function; with `--nnue` that's
  the network, otherwise the tapered hand-crafted eval. Same engine powers terminal,
  UCI, and the web app.
- **Web app isolation:** each game gets its own `SearchState`, and post-game analysis runs
  on a background thread — live play and analysis never share mutable state.
- **Near-instant review:** while it's your move and the engine is idle, the server
  pre-computes analysis for positions already on the board, so the final report is ready
  almost immediately.

---

## 🗂️ File structure

```
chess-engine/
├── yourfish.py             # Core engine — search, eval, SEE, NNUE, UCI
├── server.py               # Flask backend: game, clocks, draws, analysis pipeline
├── static/
│   └── index.html          # Single-file browser frontend (board, review, graphs)
├── tools/nnue_train.py     # NNUE self-play data generation + training (numpy)
├── ab_harness.py           # Self-play A/B strength tester (UCI, Elo + CI)
├── tests/test_yourfish.py  # Engine unit tests
├── test_server_analysis.py # Review/analysis taxonomy tests
├── SKILL.md                # Contribution rules
├── docs/screenshots/       # Images used by this README
│
│   ── Not committed (generated / private) ──
├── weights*.npy            # NNUE weights
├── training_data.csv       # Self-play training data
└── yourfish_base.py        # Transient baseline copy used by A/B runs
```

---

## 🏗️ Build phases

| Phase | Feature | Status |
|-------|---------|--------|
| 1 | Foundation engine (terminal play) | ✅ Done |
| 2 | Alpha-beta, transposition table, quiescence | ✅ Done |
| 3 | Piece-square tables, pawn structure, king safety | ✅ Done |
| 4 | UCI protocol, null move, LMR, opening book | ✅ Done |
| 5 | NNUE neural-network evaluation | ✅ Done |
| 6 | Browser UI with timers | ✅ Done |
| 6B | All draw conditions + draw offers | ✅ Done |
| 7 | Live eval bar + post-match graph | ✅ Done |
| 7B | Full game review (accuracy, classifications) | ✅ Done |
| 8 | Online multiplayer via WebSockets | ⬜ Todo |
| 9 | YourFish Lens (screen-capture analysis) | ⬜ Todo |
| 10 | CNN vision upgrade (any board style) | ⬜ Todo |
| 11 | Lichess bot integration | ⬜ Todo |

Beyond the original plan: **SEE**, a **chess.com-style review** with the full
classification taxonomy + game/phase ratings, **live pre-computed analysis**, and an
**A/B strength-testing harness**.

---

## 🤝 Contributing

Read **`SKILL.md`** first. The short version: touch the minimum, preserve existing
behavior, no duplication or dead code, no import-time side effects, keep concurrency
isolated, and keep make/unmake/Zobrist/NNUE in lockstep. Every change must keep
`python tests/test_yourfish.py` at **"N passed, 0 failed"** — and add tests for new behavior.

---

## 📝 License

MIT — do whatever you like with it.
