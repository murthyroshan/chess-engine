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

/// Lockless shared transposition table (Hyatt XOR trick).
///
/// Lazy SMP needs every thread hitting ONE table, so entries are two atomic
/// words instead of a plain struct: `data` carries score/move/depth/flag, and
/// `key_xor` carries `key ^ data`. A reader recomputes `key_xor ^ data` and
/// only trusts the entry when it equals the key it asked for - so an entry
/// torn by a concurrent writer is *detected*, never used. No locks, no
/// per-thread tables, and a single-threaded search behaves exactly as before.
///
/// data layout (u64):  [63:32] score i32 | [31:16] move u16 | [15:8] depth u8
///                     | [7:0] flag(2 bits) | generation(6 bits)
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

const EMPTY_DATA: u64 = 0;

#[inline(always)]
fn pack_data(score: i32, mv: u16, depth: u8, flag_gen: u8) -> u64 {
    ((score as u32 as u64) << 32) | ((mv as u64) << 16) | ((depth as u64) << 8)
        | (flag_gen as u64)
}

#[inline(always)]
fn unpack_data(d: u64) -> (i32, u16, u8, u8) {
    (
        (d >> 32) as u32 as i32,
        ((d >> 16) & 0xFFFF) as u16,
        ((d >> 8) & 0xFF) as u8,
        (d & 0xFF) as u8,
    )
}

pub struct Tt {
    /// pairs: [key_xor, data]
    entries: Vec<(AtomicU64, AtomicU64)>,
    mask: usize,
    generation: AtomicU8, // 6-bit counter, bumped per top-level search
}

// Safety: every access goes through the atomics above, and the XOR check makes
// a torn entry unusable rather than wrong.
unsafe impl Sync for Tt {}
unsafe impl Send for Tt {}

impl Tt {
    /// `size_mb` clamped to [1, 512]; entry = 16 bytes (two u64s).
    pub fn new(size_mb: usize) -> Tt {
        let size_mb = size_mb.clamp(1, 512);
        let target = size_mb * 1024 * 1024 / 16;
        let n = target.next_power_of_two() / if target.is_power_of_two() { 1 } else { 2 };
        let mut entries = Vec::with_capacity(n);
        for _ in 0..n {
            entries.push((AtomicU64::new(0), AtomicU64::new(EMPTY_DATA)));
        }
        Tt { entries, mask: n - 1, generation: AtomicU8::new(0) }
    }

    pub fn clear(&self) {
        for e in &self.entries {
            e.0.store(0, Ordering::Relaxed);
            e.1.store(EMPTY_DATA, Ordering::Relaxed);
        }
        self.generation.store(0, Ordering::Relaxed);
    }

    pub fn new_search(&self) {
        let g = self.generation.load(Ordering::Relaxed);
        self.generation.store((g + 1) & 0x3F, Ordering::Relaxed);
    }

    /// Read an entry and verify it was not torn by a concurrent writer.
    #[inline(always)]
    fn read(&self, key: u64) -> Option<(i32, u16, u8, u8)> {
        let e = &self.entries[(key as usize) & self.mask];
        let kx = e.0.load(Ordering::Relaxed);
        let data = e.1.load(Ordering::Relaxed);
        if data == EMPTY_DATA || (kx ^ data) != key {
            return None;
        }
        Some(unpack_data(data))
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
        let Some((e_score, e_mv, e_depth, e_flag_gen)) = self.read(key) else {
            return (None, None);
        };
        let mv = unpack_move(e_mv);
        if (e_depth as i32) >= depth {
            let score = score_from_tt(e_score, ply);
            let flag = e_flag_gen & 0x03;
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
        self.read(key).and_then(|(_, mv, _, _)| unpack_move(mv))
    }

    /// Depth-preferred + generation-aged replacement.
    ///
    /// Replace an entry when the slot is empty, the stored entry is from an
    /// older search (aged out), or the new search is at least as deep. Crucially
    /// this is uniform for same-key and colliding-key entries: a SHALLOW
    /// re-search of a position (e.g. an LMR-reduced or verification search) must
    /// NOT clobber a deeper bound/move already stored for that same position —
    /// the old `old_key_matches => always replace` rule threw that depth away.
    pub fn store(&self, key: u64, depth: i32, score: i32, flag: u8, mv: Option<MoveKey>,
                 ply: i32) {
        let idx = (key as usize) & self.mask;
        let e = &self.entries[idx];
        let generation = self.generation.load(Ordering::Relaxed);
        let old_kx = e.0.load(Ordering::Relaxed);
        let old_data = e.1.load(Ordering::Relaxed);
        let old_valid = old_data != EMPTY_DATA;
        let old_key_matches = old_valid && (old_kx ^ old_data) == key;
        let (_, old_mv, old_depth, old_flag_gen) = unpack_data(old_data);

        let stale_gen = (old_flag_gen >> 2) != generation;
        let replace = !old_valid
            || stale_gen
            || depth as u8 >= old_depth;
        if !replace {
            return;
        }
        // Keep the old move if the new store has none for the same position.
        let packed = match mv {
            Some(mk) => pack_move(mk),
            None if old_key_matches => old_mv,
            None => NO_MOVE,
        };
        let data = pack_data(
            score_to_tt(score, ply),
            packed,
            depth.clamp(0, 255) as u8,
            (flag & 0x03) | (generation << 2),
        );
        // Write data first, then the XOR guard: a reader that catches us
        // mid-write fails the check and simply misses.
        e.1.store(data, Ordering::Relaxed);
        e.0.store(key ^ data, Ordering::Relaxed);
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
        // A SHALLOWER re-search of the same position must not clobber the
        // deeper entry (that threw away the depth-10 bound and cost Elo).
        tt.store(key, 2, 77, TT_EXACT, None, 0);
        let (s, _) = tt.lookup(key, 1, -INF, INF, 0);
        assert_eq!(s, Some(55), "deeper entry must survive a shallow store");
    }

    #[test]
    fn equal_or_deeper_store_updates_same_key() {
        let mut tt = Tt::new(1);
        let key = 7u64;
        tt.store(key, 5, 10, TT_EXACT, None, 0);
        // Equal depth updates (fresher bound/move for the same position)...
        tt.store(key, 5, 20, TT_EXACT, None, 0);
        assert_eq!(tt.lookup(key, 1, -INF, INF, 0).0, Some(20));
        // ...and a deeper search overrides it.
        tt.store(key, 9, 30, TT_EXACT, None, 0);
        assert_eq!(tt.lookup(key, 1, -INF, INF, 0).0, Some(30));
    }

    #[test]
    fn new_search_generation_lets_shallow_overwrite() {
        let mut tt = Tt::new(1);
        let key = 99u64;
        tt.store(key, 12, 44, TT_EXACT, None, 0);
        // A later search (bumped generation) may reclaim the slot even with a
        // shallower entry — otherwise deep stale entries would never age out.
        tt.new_search();
        tt.store(key, 1, 88, TT_EXACT, None, 0);
        assert_eq!(tt.lookup(key, 1, -INF, INF, 0).0, Some(88));
    }
}
