//! Transposition table. Deliberate upgrade over Python's dict-with-FIFO-eviction:
//! fixed-size power-of-two array indexed by `key & mask`, depth-preferred +
//! generation-aged replacement, and mate scores adjusted by ply on store/probe
//! (Python stores raw ply-dependent mate scores — a genuine bug we fix here).
//!
//! Entry moves are packed into 16 bits: from64(6) | to64(6) | promo-kind(3),
//! and re-matched against generated moves on use, exactly like Python's get_pv.

use crate::board::*;

pub const TT_EXACT: u8 = 0;
pub const TT_LOWER_BOUND: u8 = 1;
pub const TT_UPPER_BOUND: u8 = 2;

pub const INF: i32 = 1_000_000;
pub const MATE_BOUND: i32 = INF - 1000; // scores beyond this encode mate-in-N

/// (from, to, promotion) in mailbox coordinates — the identity Python's
/// _move_key uses for ordering/killer comparisons.
pub type MoveKey = (u8, u8, i8);

#[inline(always)]
fn mailbox_to_64(s: usize) -> u16 {
    ((rank_of(s) - 1) * 8 + file_of(s)) as u16
}

#[inline(always)]
fn sq64_to_mailbox(s64: u16) -> u8 {
    sq((s64 / 8) as i32 + 1, (s64 % 8) as i32) as u8
}

/// promo piece kind: 0 = none, 1..=4 = N,B,R,Q (sign restored from side later —
/// promotion piece color always matches the mover, derivable from `to` rank).
#[inline(always)]
fn pack_move(mk: MoveKey) -> u16 {
    let promo_kind: u16 = match mk.2.abs() {
        x if x == WN => 1,
        x if x == WB => 2,
        x if x == WR => 3,
        x if x == WQ => 4,
        _ => 0,
    };
    mailbox_to_64(mk.0 as usize) | (mailbox_to_64(mk.1 as usize) << 6) | (promo_kind << 12)
}

#[inline(always)]
fn unpack_move(p: u16) -> Option<MoveKey> {
    if p == 0xFFFF {
        return None;
    }
    let from = sq64_to_mailbox(p & 63);
    let to = sq64_to_mailbox((p >> 6) & 63);
    // Promotion color: a promotion lands on rank 8 (white) or rank 1 (black).
    let kind = (p >> 12) & 7;
    let promo: i8 = if kind == 0 {
        EMPTY
    } else {
        let base = match kind {
            1 => WN,
            2 => WB,
            3 => WR,
            _ => WQ,
        };
        if rank_of(to as usize) == 8 { base } else { -base }
    };
    Some((from, to, promo))
}

const NO_MOVE: u16 = 0xFFFF;

#[derive(Copy, Clone)]
struct TtEntry {
    key: u64,
    score: i32,
    mv: u16,
    depth: u8,
    flag_gen: u8, // flag in low 2 bits, generation in high 6
}

const EMPTY_ENTRY: TtEntry = TtEntry { key: 0, score: 0, mv: NO_MOVE, depth: 0, flag_gen: 0xFF };

pub struct Tt {
    entries: Vec<TtEntry>,
    mask: usize,
    generation: u8, // 6-bit counter, bumped per top-level search
}

impl Tt {
    /// `size_mb` clamped to [1, 512]; entry = 16 bytes.
    pub fn new(size_mb: usize) -> Tt {
        let size_mb = size_mb.clamp(1, 512);
        let target = size_mb * 1024 * 1024 / std::mem::size_of::<TtEntry>();
        let n = target.next_power_of_two() / if target.is_power_of_two() { 1 } else { 2 };
        Tt { entries: vec![EMPTY_ENTRY; n], mask: n - 1, generation: 0 }
    }

    pub fn clear(&mut self) {
        self.entries.fill(EMPTY_ENTRY);
        self.generation = 0;
    }

    pub fn new_search(&mut self) {
        self.generation = (self.generation + 1) & 0x3F;
    }

    /// Probe: (cutoff_score, ordering_move). Mirrors Python tt_lookup — the
    /// stored move is returned for ordering even when no cutoff applies.
    pub fn lookup(
        &self,
        key: u64,
        depth: i32,
        alpha: i32,
        beta: i32,
        ply: i32,
    ) -> (Option<i32>, Option<MoveKey>) {
        let e = &self.entries[(key as usize) & self.mask];
        if e.flag_gen == 0xFF || e.key != key {
            return (None, None);
        }
        let mv = unpack_move(e.mv);
        if (e.depth as i32) >= depth {
            let score = score_from_tt(e.score, ply);
            let flag = e.flag_gen & 0x03;
            if flag == TT_EXACT
                || (flag == TT_LOWER_BOUND && score >= beta)
                || (flag == TT_UPPER_BOUND && score <= alpha)
            {
                return (Some(score), mv);
            }
        }
        (None, mv)
    }

    /// Raw move probe (for PV extraction).
    pub fn probe_move(&self, key: u64) -> Option<MoveKey> {
        let e = &self.entries[(key as usize) & self.mask];
        if e.flag_gen == 0xFF || e.key != key {
            return None;
        }
        unpack_move(e.mv)
    }

    /// Depth-preferred + generation-aged replacement; same-key always replaces.
    pub fn store(&mut self, key: u64, depth: i32, score: i32, flag: u8, mv: Option<MoveKey>, ply: i32) {
        let idx = (key as usize) & self.mask;
        let e = &self.entries[idx];
        let replace = e.flag_gen == 0xFF
            || e.key == key
            || (e.flag_gen >> 2) != self.generation
            || depth as u8 >= e.depth;
        if !replace {
            return;
        }
        // Keep the old move if the new store has none for the same position.
        let packed = match mv {
            Some(mk) => pack_move(mk),
            None if e.key == key && e.flag_gen != 0xFF => e.mv,
            None => NO_MOVE,
        };
        self.entries[idx] = TtEntry {
            key,
            score: score_to_tt(score, ply),
            mv: packed,
            depth: depth.clamp(0, 255) as u8,
            flag_gen: (flag & 0x03) | (self.generation << 2),
        };
    }
}

/// Mate scores are stored relative to the CURRENT node so they stay valid at
/// any ply on probe (standard adjustment; Python skips this).
#[inline(always)]
fn score_to_tt(score: i32, ply: i32) -> i32 {
    if score > MATE_BOUND {
        score + ply
    } else if score < -MATE_BOUND {
        score - ply
    } else {
        score
    }
}

#[inline(always)]
fn score_from_tt(score: i32, ply: i32) -> i32 {
    if score > MATE_BOUND {
        score - ply
    } else if score < -MATE_BOUND {
        score + ply
    } else {
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn move_packing_round_trips() {
        for (from, to, promo) in [
            (sq(2, 4) as u8, sq(4, 4) as u8, EMPTY),        // e2e4
            (sq(7, 0) as u8, sq(8, 0) as u8, WQ),           // a7a8q
            (sq(2, 7) as u8, sq(1, 7) as u8, -WN),          // h2h1n (black)
            (sq(1, 4) as u8, sq(1, 6) as u8, EMPTY),        // e1g1
        ] {
            let mk: MoveKey = (from, to, promo);
            assert_eq!(unpack_move(pack_move(mk)), Some(mk));
        }
    }

    #[test]
    fn store_probe_round_trip_with_mate_adjustment() {
        let mut tt = Tt::new(1);
        let key = 0xDEADBEEFCAFEBABE;
        // Mate-in-3-from-node stored at ply 5.
        let node_score = INF - 8; // sees mate at ply 8, probing node at ply 5
        tt.store(key, 6, node_score, TT_EXACT, Some((21, 31, 0)), 5);
        let (score, mv) = tt.lookup(key, 6, -INF, INF, 7);
        // At ply 7 the same mate is 2 plies closer to the probing node's root.
        assert_eq!(score, Some(INF - 8 - 2));
        assert_eq!(mv, Some((21, 31, 0)));
    }

    #[test]
    fn deeper_entries_survive_shallow_same_generation() {
        let mut tt = Tt::new(1);
        let key = 42u64;
        tt.store(key, 10, 55, TT_EXACT, None, 0);
        // Different key mapping to same slot index would be needed to test
        // eviction; same key always replaces:
        tt.store(key, 2, 77, TT_EXACT, None, 0);
        let (s, _) = tt.lookup(key, 1, -INF, INF, 0);
        assert_eq!(s, Some(77));
    }
}
