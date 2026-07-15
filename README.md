<div align="center">

# ♟️ YourFish

**A chess engine built from scratch — and everything around it.**

A Rust alpha-beta search core with a hand-crafted evaluation, a from-scratch NNUE,
a browser app with chess.com-style game review, and a bot that plays rated games on
Lichess around **1930 blitz**. No chess libraries anywhere in the stack.

[![Rust](https://img.shields.io/badge/engine-Rust%20·%20zero%20deps-orange.svg)](#-the-engine-rust)
[![Python](https://img.shields.io/badge/app-Python%203.9%2B-blue.svg)](#-the-web-app)
[![UCI](https://img.shields.io/badge/UCI-compatible-success.svg)](#run-it-as-a-uci-engine)
[![Lichess](https://img.shields.io/badge/lichess-%40YourFishBot-brightgreen.svg)](https://lichess.org/@/YourFishBot)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](#-license)

</div>

---

## What this is

YourFish started as a terminal chess program written in pure Python standard library.
It is now three things that share one engine:

| | |
|---|---|
| 🦀 **The engine** | A zero-dependency Rust UCI engine — alpha-beta, transposition table, quiescence with SEE, null-move, LMR, RFP, futility, aspiration windows, a tapered hand-crafted eval, and an optional NNUE. |
| 🌐 **The web app** | A Flask backend and a single-file frontend: click-to-move board, clocks, eval bar, and a full chess.com-style post-game review. |
| 🐟 **The bot** | [**@YourFishBot**](https://lichess.org/@/YourFishBot) plays real rated games on Lichess — bullet through classical — with time-control-aware thinking and in-game chat commands. |

Every strength claim below was measured, not guessed: engine changes ship only after an
A/B match reports a positive Elo lower bound. See [Measuring a change](#-measuring-a-change).

---

## 📸 Screenshots

<div align="center">

### Play
Click-to-move board with legal-move dots, animated pieces, eval bar, clocks, captured material, and live FEN.

<img src="docs/screenshots/play.png" alt="YourFish play screen" width="900">

### Game Review
Per-player accuracy, the full move-classification taxonomy, an evaluation graph with the
turning point marked, and an estimated game rating for both sides.

<img src="docs/screenshots/review.png" alt="YourFish game review" width="900">

<table>
<tr>
<td width="50%" valign="top">

**Move classifications**

<img src="docs/screenshots/classifications.png" alt="Move classifications" width="100%">

Brilliant · Great · Best · Excellent · Good · Book · Inaccuracy · Mistake · Miss · Blunder

</td>
<td width="50%" valign="top">

**Evaluation graph**

<img src="docs/screenshots/graph.png" alt="Evaluation graph" width="100%">

Every move plotted, so you can see exactly where the game turned.

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Moves**

<img src="docs/screenshots/moves.png" alt="Move list" width="100%">

Move list with navigation and an Explore mode for branching off any position.

</td>
<td width="50%" valign="top">

**Settings**

<img src="docs/screenshots/settings.png" alt="Settings" width="100%">

Eval bar, board flip, sound, and engine depth.

</td>
</tr>
</table>

### 🔍 Lens
Read a board from anywhere on your screen — lichess, YouTube, a PDF — and analyse it here.

<img src="docs/screenshots/lens.png" alt="YourFish Lens" width="900">

</div>

---

## 🚀 Quick start

```bash
git clone https://github.com/murthyroshan/chess-engine.git
cd chess-engine
```

| What you want | What you need |
|---|---|
| The Rust engine (UCI) | a Rust toolchain — no crates, zero runtime dependencies |
| The browser app | `pip install flask flask-cors` |
| NNUE training | `pip install numpy` |
| The Lichess bot | `pip install requests` + a Lichess BOT token |
| YourFish Lens | `pip install numpy pillow` (see [Lens](#-yourfish-lens)) |

### Play in the browser

```bash
python server.py           # opens http://127.0.0.1:8765
```

### Run it as a UCI engine

```bash
cd engine && cargo build --release
./target/release/yourfish uci
```

Drops straight into Arena, Cutechess, Banksia, or any UCI GUI. It exposes
`Hash` (1–512 MB), `Contempt`, and `OwnBook`.

Other subcommands, all useful for development:

```bash
yourfish perft 6                  # node counts — movegen correctness
yourfish divide 5 "<fen>"         # per-root-move counts, diffable against Stockfish
yourfish eval "<fen>"             # per-term evaluation breakdown
yourfish bench                    # fixed node count — regression-detects search changes
yourfish uci --nnue net.bin       # run with a trained network instead of the handcrafted eval
```

A pure-Python engine (`yourfish.py`) is still in the tree and still plays — it is the
reference implementation the Rust port is oracle-validated against.

---

## 🦀 The engine (Rust)

`engine/src/` — ~4,200 lines, no external crates by design.

**Search**
- Alpha-beta with iterative deepening and aspiration windows
- Zobrist hashing into a depth-preferred transposition table with generation-based eviction and mate-ply adjustment
- Quiescence search with **Static Exchange Evaluation** pruning, including check evasions *(+25 Elo, measured)*
- **Null-move pruning**, **Late Move Reductions**, **futility pruning**, **reverse futility pruning** *(+50 Elo, measured)*
- **SEE in the main search** — losing captures ordered dead-last and pruned at shallow depths
- Move ordering: TT move → SEE → MVV-LVA → killers → history
- Repetition and 50-move draws detected *inside* the search, not just at game level

**Evaluation**
- Tapered middlegame/endgame blend by material phase
- Piece-square tables, pawn structure (doubled, isolated, backward, passed), king safety (pawn shield, open files), mobility, bishop pair, rooks on open files, tempo, low-material endgame knowledge
- Every scalar is exposed through an `EvalParams` struct, loadable at runtime with `--evalparams` — this is what the SPSA tuner drives
- Its own opening book, generated with Stockfish and pruned of gambit lines the engine handles badly

**NNUE (optional)**
- HalfKP-style feature set with incremental accumulator updates, written from scratch — no ML framework at inference
- Trained in numpy with manual backprop and Adam (`tools/nnue_train.py`)
- Opt-in via `--nnue`; a load failure is **fatal by design**, so a run that asked for a net can never silently fall back to the handcrafted eval and poison an A/B result

**Correctness**
The engine is validated against golden files in `oracles/`: perft node counts, per-term
evaluation totals, tactical best-moves, and NNUE feature vectors. `cargo test` runs all of
them. Any refactor that changes a single centipawn fails the suite.

---

## 🌐 The web app

`server.py` + `static/index.html` — a Flask backend driving a single-file, build-free frontend.

- Click-to-move board, legal-move dots, last-move highlight, check glow, animated pieces
- Timed play (bullet / blitz / rapid + Fischer increment), flag-on-time, captured material
- **Every draw rule**: threefold and fivefold repetition, 50- and 75-move, insufficient material, plus human and engine draw offers
- Live eval bar, and a post-game evaluation graph
- **Game Review**: per-player accuracy, the full classification taxonomy, opening/middlegame/endgame ratings, best-move arrows, a coach headline, and move-by-move navigation with an Explore mode
- Analysis is **pre-computed while it's your turn** and the engine is otherwise idle, streamed over SSE — so the report is ready almost the moment the game ends

Each game owns its own `SearchState` and analysis runs on a background thread; live play
and analysis never share mutable state.

### Review a game you didn't play here

You can feed an outside game into the same review pipeline (`pgn_import.py`):

| Source | Endpoint |
|---|---|
| PGN text or a `.pgn` file | `POST /api/import/pgn` |
| A text-based PDF of a game | `POST /api/import/pdf` |
| A single position | `POST /api/import/fen` |

PDF parsing is lazy and optional — PGN and FEN import work with no extra dependency installed.

### 🔍 YourFish Lens

Point the engine at **any chessboard on your screen** — a website, a PDF, a video — and get a
YourFish analysis of the position. Lens captures the region, recognises the pieces, assembles a
FEN, and hands it to the same engine everything else uses.

```bash
# Once per board theme, with the START position on screen:
python tools/lens_cli.py calibrate --pick     # drag a rectangle over the board

# Any position after that — the region is remembered:
python tools/lens_cli.py scan --side b --castling KQkq
```

Calibration stores templates in `lens_profile_<name>.npz`, so day-to-day scans need no
arguments. It's also wired into the web app (`/api/lens/calibrate`, `/api/lens/scan`).

**Dependencies** — the vision stages need **numpy**. The screen grab needs **Pillow *or* mss**:
it tries `PIL.ImageGrab` first (native on Windows) and falls back to `mss`, so either one is
enough. The `--pick` region picker uses **tkinter** (stdlib — but on Linux that's a separate
`python3-tk` package). All of it is imported lazily, so `--image screenshot.png` works on a
headless box with nothing but numpy and Pillow.

Recognition is template-matching against a calibrated theme; a CNN that generalises to any
board style without calibration is still on the list.

---

## 🐟 Live on Lichess — [@YourFishBot](https://lichess.org/@/YourFishBot)

`lichess_bot.py` runs YourFish as a Lichess BOT account over the public Bot API.
Challenge it: **https://lichess.org/@/YourFishBot**

- Streams challenges and games as NDJSON; accepts standard chess, rated or casual, bullet through classical
- **Time-control-aware thinking**: the per-move cap is derived from the estimated game duration (~1s in bullet, `initial/25` in blitz, ~15s rapid, ~45s classical), with panic tiers that guarantee it never flags
- Survives a dead engine process — it respawns the UCI child mid-game rather than silently degrading
- In-game chat: `!help`, `!engine`, `!eval`, plus a greeting and a `gg`

```bash
export LICHESS_TOKEN=...    # a BOT-scoped token
python lichess_bot.py --engine "engine/target/release/yourfish uci"
```

`scripts/lichess_marathon_v8.py` keeps it busy unattended: it rotates a pool of opponents in
a target rating band, rotates time controls, mixes rated and casual challenges, and cools
down opponents it has just played.

**Where it stands:** ~1930 blitz, and it has beaten 2100+ rated opposition at both rapid and
classical. It never resigns.

---

## 📊 Measuring a change

Nothing ships on vibes. `ab_harness.py` pits two UCI engine commands against each other from a
400-position opening book with colors swapped, and reports **score, Elo ± 95% CI, and LOS**.

```bash
# Sanity check: a deeper engine should beat a shallower one
python ab_harness.py --games 40 --depth 4 --b-depth 3

# Did my change actually help?
python ab_harness.py --games 300 --movetime 600 \
  --a "engine/target_myidea/release/yourfish uci" \
  --b "engine/target/release/yourfish uci"
```

**The rule: a change deploys only if the Elo lower bound is above zero.** That rule has killed
as many ideas as it has shipped — late-move pruning came back at 49% and history malus at 48.7%,
and both were reverted despite looking good for the first hundred games. Anything under ~150
games is noise.

Three GitHub Actions workflows do the heavy compute so experiments never steal CPU from the
live bot:

| Workflow | What it does |
|---|---|
| `ab-test.yml` | On-demand A/B of any branch against `master` — builds both, runs the test suite first, plays a color-paired match, reports the verdict |
| `nnue-loop.yml` | Self-chaining NNUE loop: self-play datagen → resumable training chunk → A/B vs the handcrafted eval → hand off to the next run |
| `spsa-loop.yml` | Self-chaining SPSA loop tuning the eval's positional parameters on paired games |

Both loops checkpoint to artifacts, stop on a repo variable, and report to Telegram each stage.
Neither deploys anything — deployment stays a local, human-approved step.

---

## 🗂️ Layout

```
chess-engine/
├── engine/                  # 🦀 The Rust engine — zero runtime deps
│   ├── src/
│   │   ├── board.rs         #    10×12 mailbox, make/unmake, Zobrist
│   │   ├── movegen.rs       #    legal movegen (castling, en passant, promotion)
│   │   ├── search.rs        #    αβ · ID · aspiration · null-move · LMR · RFP
│   │   ├── eval.rs          #    tapered handcrafted eval + tunable EvalParams
│   │   ├── see.rs           #    static exchange evaluation
│   │   ├── nnue.rs          #    HalfKP net + incremental accumulator
│   │   ├── tt.rs            #    transposition table
│   │   └── uci.rs           #    UCI protocol + opening book
│   └── tests/               #    oracle suites — perft, eval, tactics, NNUE features
│
├── server.py                # 🌐 Flask backend: games, clocks, draws, analysis pipeline
├── static/index.html        #    single-file frontend (board, review, eval graph)
├── pgn_import.py            #    import a game from PGN / PDF / FEN for review
├── lens.py                  # 🔍 Lens — screen capture → piece recognition → FEN
│
├── lichess_bot.py           # 🐟 Lichess Bot API client
├── scripts/                 #    marathon challenger, CI A/B, NNUE + SPSA drivers
│
├── yourfish.py              # Reference Python engine (the Rust port's oracle)
├── ab_harness.py            # A/B strength tester — Elo ± CI, LOS
├── tools/                   # NNUE training, Lens CLI, oracle capture, benchmarks
├── oracles/                 # Golden files the engine is validated against
├── tests/                   # Python test suite
├── book.txt                 # Opening book (Stockfish-generated, gambit-pruned)
└── docs/screenshots/        # The images above
```

---

## 🧪 Tests

```bash
cd engine && cargo test           # unit tests + perft/eval/tactics/NNUE oracles
python tests/test_yourfish.py     # engine — prints "=== Results: N passed, 0 failed ==="
python -m pytest tests/           # the rest: server, review taxonomy, bot, formats
```

Each file in `tests/` is also runnable on its own and prints its own pass/fail summary, which
is handy when pytest isn't available.

---

## 🗺️ Status

| | |
|---|---|
| ✅ | Foundation engine, alpha-beta, TT, quiescence |
| ✅ | Piece-square tables, pawn structure, king safety, tapered eval |
| ✅ | UCI protocol, null-move, LMR, opening book |
| ✅ | Browser app with clocks, all draw rules, eval bar |
| ✅ | chess.com-style game review — accuracy, classifications, ratings |
| ✅ | Rust port — oracle-validated against the Python reference |
| ✅ | SEE, RFP, qsearch check evasions — each A/B-verified |
| ✅ | Lichess bot, live and rated |
| ✅ | Cloud A/B, NNUE, and SPSA tuning loops |
| ✅ | Game import — review any PGN, PDF, or FEN |
| ✅ | YourFish Lens — screen-capture board analysis (calibrated template matching) |
| 🔬 | NNUE — trains cleanly, not yet stronger than the handcrafted eval |
| ⬜ | Online multiplayer (WebSockets) |
| ⬜ | Lens CNN upgrade — recognise any board style without calibration |

---

## 🤝 Contributing

Read **`SKILL.md`** first. The short version: touch the minimum, preserve existing behavior,
no dead code, no import-time side effects, keep concurrency isolated, and keep
make/unmake/Zobrist/NNUE in lockstep.

Both suites must stay green, and any change that claims strength needs an A/B run with a
positive Elo lower bound to back it up.

---

## 📝 License

MIT — do whatever you like with it.
