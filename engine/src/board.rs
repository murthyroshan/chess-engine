//! Board representation: 10x12 mailbox, signed piece encoding, FEN, Zobrist,
//! make/unmake with O(1) undo. Faithful port of yourfish.py lines 45-234 and
//! 704-772, with the planned fixes: `key` is a real field maintained
//! incrementally in BOTH directions (Python recomputes on unmake), and the
//! king squares are cached (Python re-scans the mailbox on every check test).

// ---------------------------------------------------------------- pieces ---

pub const EMPTY: i8 = 0;
pub const WP: i8 = 1;
pub const WN: i8 = 2;
pub const WB: i8 = 3;
pub const WR: i8 = 4;
pub const WQ: i8 = 5;
pub const WK: i8 = 6;
pub const BP: i8 = -1;
pub const BN: i8 = -2;
pub const BB: i8 = -3;
pub const BR: i8 = -4;
pub const BQ: i8 = -5;
pub const BK: i8 = -6;
pub const OFF_BOARD: i8 = 99;

pub fn piece_symbol(p: i8) -> char {
    match p {
        WP => 'P', WN => 'N', WB => 'B', WR => 'R', WQ => 'Q', WK => 'K',
        BP => 'p', BN => 'n', BB => 'b', BR => 'r', BQ => 'q', BK => 'k',
        _ => '.',
    }
}

fn piece_from_symbol(c: char) -> Option<i8> {
    Some(match c {
        'P' => WP, 'N' => WN, 'B' => WB, 'R' => WR, 'Q' => WQ, 'K' => WK,
        'p' => BP, 'n' => BN, 'b' => BB, 'r' => BR, 'q' => BQ, 'k' => BK,
        _ => return None,
    })
}

// ------------------------------------------------------------ coordinates ---
// rank 1..=8 (1 = white's back rank), file 0..=7. Playable squares: 21..=98
// excluding the 0/9 file columns; everything else is the OFF_BOARD frame.

pub const fn sq(rank: i32, file: i32) -> usize {
    ((10 - rank) * 10 + file + 1) as usize
}

pub const fn rank_of(square: usize) -> i32 {
    10 - (square as i32 / 10)
}

pub const fn file_of(square: usize) -> i32 {
    (square as i32 % 10) - 1
}

pub fn square_name(square: usize) -> String {
    let f = file_of(square) as usize;
    format!("{}{}", (b'a' + f as u8) as char, rank_of(square))
}

pub fn square_from_name(name: &str) -> Option<usize> {
    let b = name.as_bytes();
    if b.len() < 2 || !(b'a'..=b'h').contains(&b[0]) || !(b'1'..=b'8').contains(&b[1]) {
        return None;
    }
    Some(sq((b[1] - b'0') as i32, (b[0] - b'a') as i32))
}

// ---------------------------------------------------------------- zobrist ---
// Fresh fixed-seed SplitMix64 tables (compile-time const). No oracle depends
// on the Python engine's key values, only on self-consistency.

pub struct ZobTables {
    pub pieces: [[u64; 120]; 12],
    pub side: u64,       // XORed into the key when black is to move
    pub castle: [u64; 4],
    pub ep_file: [u64; 8],
}

const fn sm_next(state: u64) -> (u64, u64) {
    let s = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31), s)
}

const fn build_zob() -> ZobTables {
    let mut t = ZobTables {
        pieces: [[0; 120]; 12],
        side: 0,
        castle: [0; 4],
        ep_file: [0; 8],
    };
    let mut s: u64 = 20240101; // fixed seed: keys deterministic across builds
    let mut i = 0;
    while i < 12 {
        let mut j = 0;
        while j < 120 {
            let (v, ns) = sm_next(s);
            t.pieces[i][j] = v;
            s = ns;
            j += 1;
        }
        i += 1;
    }
    let (v, ns) = sm_next(s);
    t.side = v;
    s = ns;
    let mut c = 0;
    while c < 4 {
        let (v, ns) = sm_next(s);
        t.castle[c] = v;
        s = ns;
        c += 1;
    }
    let mut f = 0;
    while f < 8 {
        let (v, ns) = sm_next(s);
        t.ep_file[f] = v;
        s = ns;
        f += 1;
    }
    t
}

pub static ZOB: ZobTables = build_zob();

/// Signed piece -> 0..=11 index into ZOB.pieces (wP..wK = 0..5, bP..bK = 6..11).
#[inline(always)]
pub fn zob_piece_index(piece: i8) -> usize {
    if piece > 0 { (piece - 1) as usize } else { (5 - piece) as usize }
}

// ------------------------------------------------------------------- move ---

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Move {
    pub from: u8,
    pub to: u8,
    pub piece: i8,
    pub captured: i8,
    pub promotion: i8,
    pub is_castling: bool,
    pub is_en_passant: bool,
}

impl Move {
    pub fn new(from: usize, to: usize, piece: i8) -> Self {
        Move { from: from as u8, to: to as u8, piece, captured: EMPTY,
               promotion: EMPTY, is_castling: false, is_en_passant: false }
    }

    /// UCI long-algebraic string (e.g. "e2e4", "e7e8q") — matches Python __repr__.
    pub fn uci(&self) -> String {
        let mut s = square_name(self.from as usize) + &square_name(self.to as usize);
        if self.promotion != EMPTY {
            s.push(piece_symbol(self.promotion).to_ascii_lowercase());
        }
        s
    }
}

/// State that make_move cannot recompute on unmake; restored wholesale.
#[derive(Copy, Clone)]
pub struct Undo {
    pub castling: [bool; 4],
    pub ep_square: Option<u8>,
    pub halfmove_clock: u16,
    pub key: u64,
    pub king_sq: [u8; 2],
}

// ------------------------------------------------------------------ board ---

#[derive(Clone)]
pub struct Board {
    pub mailbox: [i8; 120],
    pub side: i8,                 // 1 = white to move, -1 = black
    pub castling: [bool; 4],      // [K, Q, k, q]
    pub ep_square: Option<u8>,
    pub halfmove_clock: u16,
    pub fullmove_number: u16,
    pub king_sq: [u8; 2],         // [white, black]; 0 = king absent
    pub key: u64,                 // zobrist, incrementally maintained
}

pub const STARTPOS_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

impl Board {
    pub fn startpos() -> Board {
        Board::from_fen(STARTPOS_FEN).expect("startpos FEN is valid")
    }

    pub fn from_fen(fen: &str) -> Result<Board, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err(format!("Invalid FEN: {fen}"));
        }
        let mut mailbox = [OFF_BOARD; 120];
        for r in 1..=8 {
            for f in 0..8 {
                mailbox[sq(r, f)] = EMPTY;
            }
        }
        let mut rank: i32 = 8;
        let mut file: i32 = 0;
        for ch in parts[0].chars() {
            if ch == '/' {
                rank -= 1;
                file = 0;
            } else if let Some(d) = ch.to_digit(10) {
                file += d as i32;
            } else {
                let p = piece_from_symbol(ch).ok_or_else(|| format!("bad FEN piece '{ch}'"))?;
                if !(1..=8).contains(&rank) || !(0..8).contains(&file) {
                    return Err(format!("FEN square out of range in: {fen}"));
                }
                mailbox[sq(rank, file)] = p;
                file += 1;
            }
        }
        let side = if parts[1] == "w" { 1 } else { -1 };
        let castling = [
            parts[2].contains('K'),
            parts[2].contains('Q'),
            parts[2].contains('k'),
            parts[2].contains('q'),
        ];
        let ep_square = if parts[3] == "-" {
            None
        } else {
            Some(square_from_name(parts[3]).ok_or_else(|| format!("bad ep square: {}", parts[3]))? as u8)
        };
        let halfmove_clock = if parts.len() > 4 { parts[4].parse().unwrap_or(0) } else { 0 };
        let fullmove_number = if parts.len() > 5 { parts[5].parse().unwrap_or(1) } else { 1 };

        let mut b = Board {
            mailbox, side, castling, ep_square, halfmove_clock, fullmove_number,
            king_sq: [0, 0],
            key: 0,
        };
        for s in 20..100 {
            match b.mailbox[s] {
                WK => b.king_sq[0] = s as u8,
                BK => b.king_sq[1] = s as u8,
                _ => {}
            }
        }
        b.key = b.compute_zobrist();
        Ok(b)
    }

    pub fn to_fen(&self) -> String {
        let mut rows = Vec::with_capacity(8);
        for rank in (1..=8).rev() {
            let mut row = String::new();
            let mut empties = 0;
            for f in 0..8 {
                let p = self.mailbox[sq(rank, f)];
                if p == EMPTY {
                    empties += 1;
                } else {
                    if empties > 0 {
                        row.push_str(&empties.to_string());
                        empties = 0;
                    }
                    row.push(piece_symbol(p));
                }
            }
            if empties > 0 {
                row.push_str(&empties.to_string());
            }
            rows.push(row);
        }
        let castle: String = ['K', 'Q', 'k', 'q']
            .iter()
            .zip(self.castling.iter())
            .filter(|(_, &on)| on)
            .map(|(c, _)| *c)
            .collect();
        let castle = if castle.is_empty() { "-".to_string() } else { castle };
        let ep = match self.ep_square {
            Some(s) => square_name(s as usize),
            None => "-".to_string(),
        };
        format!(
            "{} {} {} {} {} {}",
            rows.join("/"),
            if self.side == 1 { 'w' } else { 'b' },
            castle,
            ep,
            self.halfmove_clock,
            self.fullmove_number
        )
    }

    /// Full-board hash rebuild; the ground truth the incremental key must match.
    pub fn compute_zobrist(&self) -> u64 {
        let mut key = 0u64;
        for s in 20..100 {
            let p = self.mailbox[s];
            if p != EMPTY && p != OFF_BOARD {
                key ^= ZOB.pieces[zob_piece_index(p)][s];
            }
        }
        if self.side == -1 {
            key ^= ZOB.side;
        }
        for i in 0..4 {
            if self.castling[i] {
                key ^= ZOB.castle[i];
            }
        }
        if let Some(ep) = self.ep_square {
            key ^= ZOB.ep_file[file_of(ep as usize) as usize];
        }
        key
    }

    /// Make `m`, returning the Undo needed to reverse it. Semantics are a
    /// verbatim port of Python make_move + the incremental zobrist of
    /// make_move_v2 (yourfish.py 170-198, 742-768).
    pub fn make_move(&mut self, m: Move) -> Undo {
        let undo = Undo {
            castling: self.castling,
            ep_square: self.ep_square,
            halfmove_clock: self.halfmove_clock,
            key: self.key,
            king_sq: self.king_sq,
        };

        // XOR out state-dependent components under the OLD state.
        if let Some(ep) = self.ep_square {
            self.key ^= ZOB.ep_file[file_of(ep as usize) as usize];
        }
        for i in 0..4 {
            if self.castling[i] {
                self.key ^= ZOB.castle[i];
            }
        }

        let piece = m.piece;
        let from_s = m.from as usize;
        let to_s = m.to as usize;
        let captured = m.captured;

        if piece.abs() == WP || captured != EMPTY {
            self.halfmove_clock = 0;
        } else {
            self.halfmove_clock += 1;
        }
        self.ep_square = None;

        if m.is_castling {
            self.mailbox[to_s] = piece;
            self.mailbox[from_s] = EMPTY;
            self.key ^= ZOB.pieces[zob_piece_index(piece)][from_s];
            self.key ^= ZOB.pieces[zob_piece_index(piece)][to_s];
            if piece == WK {
                if to_s > from_s {
                    self.mailbox[sq(1, 5)] = WR;
                    self.mailbox[sq(1, 7)] = EMPTY;
                    self.key ^= ZOB.pieces[zob_piece_index(WR)][sq(1, 7)];
                    self.key ^= ZOB.pieces[zob_piece_index(WR)][sq(1, 5)];
                } else {
                    self.mailbox[sq(1, 3)] = WR;
                    self.mailbox[sq(1, 0)] = EMPTY;
                    self.key ^= ZOB.pieces[zob_piece_index(WR)][sq(1, 0)];
                    self.key ^= ZOB.pieces[zob_piece_index(WR)][sq(1, 3)];
                }
                self.castling[0] = false;
                self.castling[1] = false;
            } else {
                if to_s > from_s {
                    self.mailbox[sq(8, 5)] = BR;
                    self.mailbox[sq(8, 7)] = EMPTY;
                    self.key ^= ZOB.pieces[zob_piece_index(BR)][sq(8, 7)];
                    self.key ^= ZOB.pieces[zob_piece_index(BR)][sq(8, 5)];
                } else {
                    self.mailbox[sq(8, 3)] = BR;
                    self.mailbox[sq(8, 0)] = EMPTY;
                    self.key ^= ZOB.pieces[zob_piece_index(BR)][sq(8, 0)];
                    self.key ^= ZOB.pieces[zob_piece_index(BR)][sq(8, 3)];
                }
                self.castling[2] = false;
                self.castling[3] = false;
            }
        } else if m.is_en_passant {
            self.mailbox[to_s] = piece;
            self.mailbox[from_s] = EMPTY;
            let victim_sq = sq(rank_of(from_s), file_of(to_s));
            self.mailbox[victim_sq] = EMPTY;
            self.key ^= ZOB.pieces[zob_piece_index(piece)][from_s];
            self.key ^= ZOB.pieces[zob_piece_index(piece)][to_s];
            self.key ^= ZOB.pieces[zob_piece_index(-piece)][victim_sq];
        } else {
            let dest_piece = if m.promotion != EMPTY { m.promotion } else { piece };
            if captured != EMPTY {
                self.key ^= ZOB.pieces[zob_piece_index(captured)][to_s];
            }
            self.mailbox[to_s] = dest_piece;
            self.mailbox[from_s] = EMPTY;
            self.key ^= ZOB.pieces[zob_piece_index(piece)][from_s];
            self.key ^= ZOB.pieces[zob_piece_index(dest_piece)][to_s];
            if piece.abs() == WP && (rank_of(to_s) - rank_of(from_s)).abs() == 2 {
                self.ep_square =
                    Some(sq((rank_of(from_s) + rank_of(to_s)) / 2, file_of(from_s)) as u8);
            }
            self.update_castling_rights(from_s, to_s, piece);
        }

        if piece == WK {
            self.king_sq[0] = m.to;
        } else if piece == BK {
            self.king_sq[1] = m.to;
        }

        if self.side == -1 {
            self.fullmove_number += 1;
        }
        self.side = -self.side;

        // XOR in state-dependent components under the NEW state.
        if let Some(ep) = self.ep_square {
            self.key ^= ZOB.ep_file[file_of(ep as usize) as usize];
        }
        for i in 0..4 {
            if self.castling[i] {
                self.key ^= ZOB.castle[i];
            }
        }
        self.key ^= ZOB.side;

        debug_assert_eq!(
            self.key,
            self.compute_zobrist(),
            "incremental zobrist diverged after {}",
            m.uci()
        );

        undo
    }

    /// Reverse `m` using its Undo. O(1): hash and cached state are restored,
    /// only the mailbox is repaired piece-by-piece (port of yourfish.py 214-233).
    pub fn unmake_move(&mut self, m: Move, undo: Undo) {
        self.castling = undo.castling;
        self.ep_square = undo.ep_square;
        self.halfmove_clock = undo.halfmove_clock;
        self.key = undo.key;
        self.king_sq = undo.king_sq;

        self.side = -self.side;
        if self.side == -1 {
            self.fullmove_number -= 1;
        }

        let piece = m.piece;
        let from_s = m.from as usize;
        let to_s = m.to as usize;
        if m.is_castling {
            self.mailbox[from_s] = piece;
            self.mailbox[to_s] = EMPTY;
            if piece == WK {
                if to_s > from_s {
                    self.mailbox[sq(1, 7)] = WR;
                    self.mailbox[sq(1, 5)] = EMPTY;
                } else {
                    self.mailbox[sq(1, 0)] = WR;
                    self.mailbox[sq(1, 3)] = EMPTY;
                }
            } else if to_s > from_s {
                self.mailbox[sq(8, 7)] = BR;
                self.mailbox[sq(8, 5)] = EMPTY;
            } else {
                self.mailbox[sq(8, 0)] = BR;
                self.mailbox[sq(8, 3)] = EMPTY;
            }
        } else if m.is_en_passant {
            self.mailbox[from_s] = piece;
            self.mailbox[to_s] = EMPTY;
            self.mailbox[sq(rank_of(from_s), file_of(to_s))] = -piece;
        } else {
            self.mailbox[from_s] = piece;
            self.mailbox[to_s] = m.captured;
        }
    }

    /// Port of _update_castling_rights (yourfish.py 201-211). The king-move
    /// clauses fold into make_move's castling branch for castles; this covers
    /// ordinary moves plus any move touching a rook home square.
    fn update_castling_rights(&mut self, from_s: usize, to_s: usize, piece: i8) {
        if piece == WK {
            self.castling[0] = false;
            self.castling[1] = false;
        } else if piece == BK {
            self.castling[2] = false;
            self.castling[3] = false;
        }
        for s in [from_s, to_s] {
            if s == sq(1, 7) {
                self.castling[0] = false;
            }
            if s == sq(1, 0) {
                self.castling[1] = false;
            }
            if s == sq(8, 7) {
                self.castling[2] = false;
            }
            if s == sq(8, 0) {
                self.castling[3] = false;
            }
        }
    }

    /// Null move for null-move pruning (port of make_null_move_v2, 872-882).
    /// Returns (old_ep, old_key) for the corresponding unmake.
    pub fn make_null_move(&mut self) -> (Option<u8>, u64) {
        let old_ep = self.ep_square;
        let old_key = self.key;
        if let Some(ep) = self.ep_square {
            self.key ^= ZOB.ep_file[file_of(ep as usize) as usize];
        }
        self.ep_square = None;
        self.side = -self.side;
        self.key ^= ZOB.side;
        (old_ep, old_key)
    }

    pub fn unmake_null_move(&mut self, old_ep: Option<u8>, old_key: u64) {
        self.side = -self.side;
        self.ep_square = old_ep;
        self.key = old_key;
    }
}

// ------------------------------------------------------------------ tests ---

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coordinates_round_trip() {
        assert_eq!(sq(1, 0), 91); // a1
        assert_eq!(sq(8, 7), 28); // h8
        assert_eq!(square_name(91), "a1");
        assert_eq!(square_name(28), "h8");
        for r in 1..=8 {
            for f in 0..8 {
                let s = sq(r, f);
                assert_eq!(rank_of(s), r);
                assert_eq!(file_of(s), f);
                assert_eq!(square_from_name(&square_name(s)), Some(s));
            }
        }
    }

    #[test]
    fn startpos_fen_round_trip() {
        let b = Board::startpos();
        assert_eq!(b.to_fen(), STARTPOS_FEN);
        assert_eq!(b.mailbox[sq(1, 4)], WK);
        assert_eq!(b.mailbox[sq(8, 4)], BK);
        assert_eq!(b.king_sq[0] as usize, sq(1, 4));
        assert_eq!(b.king_sq[1] as usize, sq(8, 4));
        assert_eq!(b.key, b.compute_zobrist());
    }

    #[test]
    fn fen_round_trip_various() {
        for fen in [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2", // ep square set
        ] {
            let b = Board::from_fen(fen).unwrap();
            assert_eq!(b.to_fen(), fen, "round-trip failed");
            assert_eq!(b.key, b.compute_zobrist());
        }
    }

    #[test]
    fn make_unmake_restores_everything() {
        let mut b =
            Board::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
                .unwrap();
        let before_fen = b.to_fen();
        let before_key = b.key;
        let before_kings = b.king_sq;

        // e1g1 castling
        let castle = Move {
            from: sq(1, 4) as u8,
            to: sq(1, 6) as u8,
            piece: WK,
            captured: EMPTY,
            promotion: EMPTY,
            is_castling: true,
            is_en_passant: false,
        };
        let u = b.make_move(castle);
        assert_eq!(b.mailbox[sq(1, 6)], WK);
        assert_eq!(b.mailbox[sq(1, 5)], WR);
        assert_eq!(b.king_sq[0] as usize, sq(1, 6));
        b.unmake_move(castle, u);
        assert_eq!(b.to_fen(), before_fen);
        assert_eq!(b.key, before_key);
        assert_eq!(b.king_sq, before_kings);
    }

    #[test]
    fn null_move_round_trip() {
        let mut b = Board::from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2").unwrap();
        let fen = b.to_fen();
        let key = b.key;
        let (ep, k) = b.make_null_move();
        assert_ne!(b.key, key);
        assert_eq!(b.key, b.compute_zobrist());
        b.unmake_null_move(ep, k);
        assert_eq!(b.to_fen(), fen);
        assert_eq!(b.key, key);
    }
}
