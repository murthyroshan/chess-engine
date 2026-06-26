# ♟️ YourFish

A chess engine and full game platform written **from scratch in Python** — no chess
libraries. The core engine is pure standard library; the browser app and NNUE
trainer add only Flask and numpy. It grows from a terminal game into a Lichess-styled
web app with a chess.com-style post-game review.

---

## 🚀 Features

### Engine (`yourfish.py`)
- **10×12 mailbox** board; full legal move generation (castling, en passant, promotion)
- **Alpha-beta** + **iterative deepening** + **aspiration windows**
- **Zobrist hashing** + **transposition table** (bounded with eviction)
- **Quiescence search** with **Static Exchange Evaluation (SEE)** pruning of losing captures
- **Null-move pruning**, **Late Move Reductions**, **futility pruning**
- **Killer** + **history** heuristics, **MVV-LVA** capture ordering
- Tapered evaluation: **piece-square tables** (MG/EG), **pawn structure** (doubled,
  isolated, backward, passed), **king safety**, **mobility**, **bishop pair**, **rooks on open files**
- **Opening book** for common 1.e4 / 1.d4 / 1.Nf3 lines
- **Optional NNUE** evaluation (HalfKP, opt-in via `--nnue weights.npy`), with automatic
  fallback to the handcrafted eval
- **UCI protocol** — drops into Arena, Cutechess, Banksia, or any UCI GUI
- Thread-safe `SearchState` so live play and background analysis never share state

### Web app (`server.py` + `static/index.html`)
Flask backend (`pip install flask flask-cors`) driving a single-file, dependency-free frontend:
- Click-to-move board with legal-move dots, last-move highlight, check glow
- **Animated piece movement**, two-tone pieces, chess.com-green board
- Timed play (bullet/blitz/rapid + Fischer increment), flag-on-time, captured material
- **All draw rules**: threefold/fivefold repetition, 50/75-move, insufficient material,
  plus human/AI draw **offers**
- Live **eval bar** + post-match **evaluation graph**
- **Game Review (chess.com-style):** per-player accuracy, move classifications
  (Brilliant · Great · Best · Excellent · Good · Book · Inaccuracy · Mistake · Miss · Blunder),
  estimated game rating, opening/middlegame/endgame ratings, best-move arrows, and
  move-by-move navigation with an Explore mode
- Analysis is **pre-computed during your turn** (engine idle) so the report is near-instant,
  with SSE progress streaming

### Training (`nnue_train.py`)
Self-play data generation → from-scratch NNUE training in numpy (manual backprop + Adam).

### Tooling
- **`ab_harness.py`** — UCI self-play A/B strength tester: pits any two engine commands
  (git revisions, NNUE vs handcrafted, two depths) and reports score, Elo ± 95% CI, and LOS
- **`test_yourfish.py`** — engine unit tests (board, movegen, SEE, search, …)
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
python nnue_train.py --generate --games 200 --depth 4   # self-play -> training_data.csv
python nnue_train.py --train --epochs 5 --batch-size 256 # -> weights.npy
```

### Measure an engine change (A/B)
```bash
# Sanity: a deeper engine should win
python ab_harness.py --games 40 --depth 4 --b-depth 3

# Did my change help? (keep a baseline copy of the old engine first)
python ab_harness.py --games 60 --depth 4 \
  --a "python yourfish.py uci" --b "python yourfish_base.py uci"
```

### Run tests
```bash
python test_yourfish.py     # prints "=== Results: N passed, 0 failed ==="
```

---

## 🗂️ File structure

```
chess-engine/
├── yourfish.py          # Core engine — search, eval, SEE, NNUE, UCI
├── server.py            # Flask backend: game, clocks, draws, analysis pipeline
├── static/
│   └── index.html       # Single-file browser frontend (board, review, graphs)
├── nnue_train.py        # NNUE self-play data generation + training (numpy)
├── ab_harness.py        # Self-play A/B strength tester (UCI, Elo + CI)
├── test_yourfish.py     # Engine unit tests
├── SKILL.md             # Contribution rules
│
│   ── Not committed (generated / private) ──
├── weights*.npy         # NNUE weights
├── training_data.csv    # Self-play training data
└── yourfish_base.py     # Transient baseline copy used by A/B runs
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

## 📝 License

MIT — do whatever you like with it.
