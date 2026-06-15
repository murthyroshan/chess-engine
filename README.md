# ♟️ YourFish

A chess engine written **entirely from scratch in pure Python** — no chess libraries, no external dependencies for the core engine. Designed to be a learning project that grows from a simple terminal game into a full chess platform.

---

## 🚀 Features

### Engine (`yourfish.py`)
- **10×12 mailbox** board representation
- Complete legal move generation for all pieces (castling, en passant, promotion)
- **Alpha-beta pruning** with iterative deepening
- **Zobrist hashing** + transposition table
- **Quiescence search** to avoid the horizon effect
- **Killer move** heuristic + **history heuristic**
- **MVV-LVA** capture ordering
- **Null move pruning** (R=2)
- **Late Move Reductions (LMR)**
- **Aspiration windows**
- **Futility pruning**
- **Piece-square tables** (separate middlegame & endgame)
- **Pawn structure** evaluation (doubled, isolated, backward, passed pawns)
- **King safety** (pawn shield, open file penalties)
- **Mobility** scoring, bishop pair bonus, rook on open file
- Tapered **game phase** evaluation (smooth MG→EG blend)
- **Opening book** with common responses to 1.e4 / 1.d4 / 1.Nf3
- **UCI protocol** — works in Arena, Cutechess, Fritz, or any UCI GUI
- **Time management** (`TimeManager` class)

### Server (`server.py`)
- Lightweight HTTP server (Python stdlib — no Flask required)
- REST API for game state, moves, engine moves, resign, draw
- Eval history tracking for every move

### Frontend (`static/index.html`)
- Browser-based chess UI
- Click-to-move with legal move highlighting
- Last move highlight, check indicator
- Move history panel
- Eval bar

---

## 📦 Installation

No external packages are needed for the core engine or server.

```bash
# Clone the repo
git clone https://github.com/murthyroshan/chess-engine.git
cd yourfish

# Run the web server (opens browser automatically)
python server.py
```

For future phases, additional packages will be needed:

| Feature | Package |
|---------|---------|
| NNUE training | `numpy` |
| Flask-based server | `flask flask-cors` |
| Online multiplayer | `flask-sock` |
| Screen capture (Lens) | `mss Pillow opencv-python numpy` |
| Lichess bot | `requests` |

---

## 🎮 Usage

### Play in the browser
```bash
python server.py
# Opens http://127.0.0.1:8765 automatically
```

### Play in the terminal
```bash
python yourfish.py
# Type moves like: e2e4
```

### Use as a UCI engine (in Arena, Cutechess, etc.)
```bash
python yourfish.py uci
```

---

## 🗂️ File Structure

```
yourfish/
├── yourfish.py          # Core chess engine (all search & eval)
├── server.py            # HTTP backend serving the browser UI
├── static/
│   └── index.html       # Single-file browser frontend
├── test_yourfish.py     # Engine unit tests
│
│   ── Future phases ──
├── nnue_train.py        # NNUE self-play training (Phase 5)
├── lens_capture.py      # Screen capture (Phase 9)
├── lens_vision.py       # Piece recognition (Phase 9)
├── lens_state.py        # Lens runtime state (Phase 9)
├── train_vision.py      # CNN vision training (Phase 10)
├── lichess_bot.py       # Lichess bot integration (Phase 11)
│
│   ── Auto-generated (not committed) ──
├── weights.npy          # NNUE weights
├── piece_classifier.npy # CNN vision weights
├── lens_config.json     # Screen region config
└── lichess_token.txt    # API token (keep private!)
```

---

## 🏗️ Build Phases

| Phase | Feature | Status |
|-------|---------|--------|
| 1 | Foundation engine (terminal play) | ✅ Done |
| 2 | Alpha-beta, transposition table, quiescence | ✅ Done |
| 3 | Piece-square tables, pawn structure, king safety | ✅ Done |
| 4 | UCI protocol, null move, LMR, opening book | ✅ Done |
| 5 | NNUE neural network evaluation | ⬜ Todo |
| 6 | Browser UI with timers | ⬜ Todo |
| 6B | All draw conditions + draw offers | ⬜ Todo |
| 7 | Live eval bar + post-match graph | ⬜ Todo |
| 7B | Full game review (accuracy, blunders) | ⬜ Todo |
| 8 | Online multiplayer via WebSockets | ⬜ Todo |
| 9 | YourFish Lens (screen capture analysis) | ⬜ Todo |
| 10 | CNN vision upgrade (any board style) | ⬜ Todo |
| 11 | Lichess bot integration | ⬜ Todo |

---

## 🧪 Running Tests

```bash
python test_yourfish.py
```

---

## 📝 License

MIT — do whatever you like with it.
