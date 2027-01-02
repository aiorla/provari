//! Defender AND-node synergy for Atomic df-pn:
//!
//! 1. **Easy-first dual-number selection (`AND_PN_MULT`, `AND_MIN_DN`)**: once
//!    a defender AND-node has no immediate refutation (`min_dn >= 32`), `dfpn`
//!    selects among eligible open defences by minimizing `dn * pn^0.20` while
//!    preserving exact `(sum pn, min dn)` numbers in the transposition table.
//!    On won AND-nodes this proves cheap defences first, populating `Proofs`
//!    and triggering Kawano sibling simulations early instead of round-robining
//!    across 25–35 defences.
//! 2. **Defender 2-ply AB + explosion-quiescence refutation weighting**: on
//!    costly defender AND-nodes (`work >= 500`, `disproof_limit >= 32`,
//!    `pieces >= 8`), an embedded 2-ply AB + 2-ply explosion-quiescence search
//!    scores the open defences using lazy incremental NNUE (`update_quiet` /
//!    `update`) + read-only `EvalCache` + Syzygy WDL. Defences scoring at least
//!    one Atomic pawn (`208`) below the defender's best reply receive a
//!    persistent multiplicative weight `DEF_WEIGHT = 4` (stored in a shared
//!    1 MiB cache fronted by a lock-free 2 KiB presence filter). That weight
//!    overpowers `pn^0.20` while the #1 refutation is open so bad attacker
//!    moves are refuted immediately; once the #1 defence is proven,
//!    [`normalize_open_weights`] resets the remaining open weights to `1` so
//!    `dn` never compounds exponentially and easy-first selection immediately
//!    sweeps the remaining defences.

use std::collections::TryReserveError;
#[cfg(not(target_arch = "wasm32"))]
use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, PoisonError};

use shakmaty::{Bitboard, Role, Square, attacks};
use shakmaty_syzygy::Wdl;

use super::{Child, Dfpn, LAST};
use crate::board::{Move, Position};
use crate::chess::ProbeOutcome;
use crate::moves::{self, Mover};
use crate::nnue::{Accumulator, Network, RefreshCache, Transformed};
use crate::tablebase::Tablebase;
use crate::variant;

/// Minimum combined `disproof` number at a defender AND-node before easy-first
/// `dn * pn^0.20` selection activates.
pub(crate) const AND_MIN_DN: u32 = 32;

/// Fixed-point multipliers `round(1024 * (2^(i / 4))^0.20)` indexed by
/// [`log4_idx`] of a child's proof number (`pn`). Max entry is `83,530 < 2^17`,
/// so `u64::from(dn) * u64::from(mult)` never overflows `u64`.
pub(crate) const AND_PN_MULT: [u32; 128] = [
    1024, 1060, 1097, 1136, 1176, 1218, 1261, 1305, 1351, 1399, 1448, 1499, 1552, 1607, 1663, 1722,
    1783, 1846, 1911, 1978, 2048, 2120, 2195, 2272, 2353, 2435, 2521, 2610, 2702, 2798, 2896, 2998,
    3104, 3214, 3327, 3444, 3566, 3692, 3822, 3956, 4096, 4240, 4390, 4545, 4705, 4871, 5043, 5221,
    5405, 5595, 5793, 5997, 6208, 6427, 6654, 6889, 7132, 7383, 7643, 7913, 8192, 8481, 8780, 9090,
    9410, 9742, 10086, 10441, 10809, 11191, 11585, 11994, 12417, 12855, 13308, 13777, 14263, 14766,
    15287, 15826, 16384, 16962, 17560, 18179, 18820, 19484, 20171, 20882, 21619, 22381, 23170,
    23988, 24834, 25709, 26616, 27554, 28526, 29532, 30574, 31652, 32768, 33924, 35120, 36358,
    37641, 38968, 40342, 41765, 43238, 44762, 46341, 47975, 49667, 51419, 53232, 55109, 57052,
    59064, 61147, 63304, 65536, 67847, 70240, 72717, 75281, 77936, 80684, 83530,
];

/// Quarter-octave base-2 log index (`0..128`) for `AND_PN_MULT`.
#[inline(always)]
pub(crate) fn log4_idx(x: u32) -> usize {
    if x <= 1 {
        return 0;
    }
    let bit = 31 - x.leading_zeros();
    let frac = if bit >= 2 { (x >> (bit - 2)) & 3 } else { 0 };
    ((bit as usize) * 4 + (frac as usize)).min(127)
}

/// Embedded defender AB probe parameters.
const DEF_AB_DEPTH: u8 = 2;
const DEF_Q_DEPTH: u8 = 2;
const DEF_WORK_TRIGGER: u64 = 500;
const DEF_ROOT_WORK_TRIGGER: u64 = 200;
const DEF_LIMIT_TRIGGER: u32 = 32;
const DEF_MIN_PIECES: u32 = 8;
const DEF_NODE_CAP: u32 = 25_000;
/// Gap below the defender's best 2-ply reply (in Atomic run3b units, `208 = 1 pawn`).
const DEF_GAP: i32 = 208;
/// Multiplicative weight on defences scoring at least `DEF_GAP` below best.
const DEF_WEIGHT: u8 = 4;
/// Fail-low floor for defender root replies (`-4,000` ≈ `-19` Atomic pawns):
/// low enough to differentiate surviving defences in heavily winning Atomic
/// attacks (`-1,600` to `-3,500`) from immediate explosion/mate blunders, while
/// skipping differentiation when every defence is already mated or dead lost.
const DEF_WIN_LO: i32 = -4_000;

/// Maximum AB + quiescence ply depth and move buffer capacity.
const MAX_AB_PLY: usize = 10;
const MAX_MOVES: usize = 128;

/// AB evaluation constants in Atomic run3b units (`208 = 1 pawn`).
const AB_INF: i32 = 30_000;
const AB_MATE: i32 = 20_000;
const AB_TB_WIN: i32 = 15_000;

/// ProbeCache geometry: 64 mutex shards × 256 direct-mapped 64-byte slots
/// (1 MiB total), fronted by a lock-free 2 KiB L1 presence filter.
const SHARDS: usize = 64;
const SLOTS_PER_SHARD: usize = 256;
const FILTER_WORDS: usize = 256; // 256 × 64 = 16,384 bits = 2 KiB
const FILTER_MASK: usize = FILTER_WORDS * 64 - 1;
const MAX_STORED: usize = 24;

/// Single 64-byte cache-line slot holding the smaller of the good (`weight=1`)
/// or penalized (`weight=DEF_WEIGHT`) defender move sets.
#[derive(Clone, Copy)]
struct ProbeSlot {
    key: u64,
    moves: [u16; MAX_STORED],
    len: u8,
    /// Weight assigned to moves *not* listed in `moves[..len]` (`1` when
    /// storing penalized moves, `DEF_WEIGHT` when storing good moves).
    default_weight: u8,
}

impl Default for ProbeSlot {
    fn default() -> Self {
        Self {
            key: 0,
            moves: [0; MAX_STORED],
            len: 0,
            default_weight: 1,
        }
    }
}

/// Shared cache of probed persistent defender weights, lock-free on misses via
/// a 2 KiB presence filter.
pub(super) struct ProbeCache {
    filter: Box<[AtomicU64; FILTER_WORDS]>,
    shards: Box<[Mutex<Box<[ProbeSlot]>>]>,
}

impl ProbeCache {
    pub(super) fn try_new() -> Result<Arc<Self>, TryReserveError> {
        let mut shards_vec = Vec::new();
        shards_vec.try_reserve_exact(SHARDS)?;
        for _ in 0..SHARDS {
            let mut slots = Vec::new();
            slots.try_reserve_exact(SLOTS_PER_SHARD)?;
            slots.resize(SLOTS_PER_SHARD, ProbeSlot::default());
            shards_vec.push(Mutex::new(slots.into_boxed_slice()));
        }
        let filter = Box::new(std::array::from_fn(|_| AtomicU64::new(0)));
        Ok(Arc::new(Self {
            filter,
            shards: shards_vec.into_boxed_slice(),
        }))
    }

    pub(super) fn clear(&self) {
        for word in self.filter.iter() {
            word.store(0, Relaxed);
        }
        for shard in self.shards.iter() {
            let mut guard = shard.lock().unwrap_or_else(PoisonError::into_inner);
            for slot in guard.iter_mut() {
                slot.key = 0;
            }
        }
    }

    #[inline(always)]
    fn key(hash: u64) -> u64 {
        if hash == 0 { 1 } else { hash }
    }

    #[inline(always)]
    fn filter_bit(key: u64) -> (usize, u64) {
        let idx = ((key ^ (key >> 16)) as usize) & FILTER_MASK;
        (idx >> 6, 1u64 << (idx & 63))
    }

    #[inline(always)]
    fn shard_and_slot(key: u64) -> (usize, usize) {
        let shard = ((key >> 14) as usize) & (SHARDS - 1);
        let slot = (key as usize) & (SLOTS_PER_SHARD - 1);
        (shard, slot)
    }

    #[inline(always)]
    fn may_have(&self, key: u64) -> bool {
        let (word, mask) = Self::filter_bit(key);
        (self.filter[word].load(Relaxed) & mask) != 0
    }

    /// Loads cached defender weights for `hash` onto `children` and normalizes
    /// open weights. Returns `true` on cache hit.
    pub(super) fn apply(&self, hash: u64, children: &mut [Child]) -> bool {
        let key = Self::key(hash);
        if !self.may_have(key) {
            return false;
        }
        let (shard_idx, slot_idx) = Self::shard_and_slot(key);
        let guard = self.shards[shard_idx]
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let slot = &guard[slot_idx];
        if slot.key != key {
            return false;
        }
        let len = slot.len as usize;
        let default_w = slot.default_weight;
        if len == 0 && default_w <= 1 {
            return true;
        }
        let listed_w = if default_w > 1 { 1 } else { DEF_WEIGHT };
        let moves = &slot.moves[..len];
        for child in children.iter_mut() {
            let bits = child.m.bits();
            let mut w = default_w;
            for &m in moves {
                if m == bits {
                    w = listed_w;
                    break;
                }
            }
            child.weight = w;
        }
        drop(guard);
        super::normalize_open_weights(children);
        true
    }

    pub(super) fn put(&self, hash: u64, default_weight: u8, moves: &[u16]) {
        let key = Self::key(hash);
        let (shard_idx, slot_idx) = Self::shard_and_slot(key);
        {
            let mut guard = self.shards[shard_idx]
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let slot = &mut guard[slot_idx];
            slot.key = key;
            slot.default_weight = default_weight;
            let len = moves.len().min(MAX_STORED);
            slot.len = len as u8;
            slot.moves[..len].copy_from_slice(&moves[..len]);
        }
        let (word, mask) = Self::filter_bit(key);
        self.filter[word].fetch_or(mask, Relaxed);
    }

    /// Streams non-empty defender probe entries in little-endian form.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn write_entries(&self, out: &mut impl Write) -> io::Result<()> {
        let mut count = 0u32;
        for shard in self.shards.iter() {
            let guard = shard.lock().unwrap_or_else(PoisonError::into_inner);
            for slot in guard.iter() {
                if slot.key != 0 {
                    count += 1;
                }
            }
        }
        out.write_all(&count.to_le_bytes())?;
        for shard in self.shards.iter() {
            let guard = shard.lock().unwrap_or_else(PoisonError::into_inner);
            for slot in guard.iter() {
                if slot.key == 0 {
                    continue;
                }
                let len = (slot.len as usize).min(MAX_STORED);
                out.write_all(&slot.key.to_le_bytes())?;
                out.write_all(&[slot.default_weight, len as u8])?;
                for &m in &slot.moves[..len] {
                    out.write_all(&m.to_le_bytes())?;
                }
            }
        }
        Ok(())
    }

    /// Reads defender probe entries written by `write_entries`, inserting them
    /// into `target` when present (or validating and discarding them otherwise).
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn read_entries_into(
        target: Option<&Self>,
        input: &mut impl Read,
    ) -> Result<(), String> {
        let damaged = |error: io::Error| format!("damaged checkpoint probes: {error}");
        let mut n = [0u8; 4];
        input.read_exact(&mut n).map_err(damaged)?;
        let count = u32::from_le_bytes(n);
        if count as usize > SHARDS * SLOTS_PER_SHARD {
            return Err("damaged checkpoint probes: too many entries".into());
        }
        let mut head = [0u8; 10];
        let mut moves = [0u16; MAX_STORED];
        let mut raw = [0u8; 2];
        for _ in 0..count {
            input.read_exact(&mut head).map_err(damaged)?;
            let key = u64::from_le_bytes(head[0..8].try_into().unwrap());
            let default_weight = head[8];
            let len = head[9] as usize;
            if key == 0 || len > MAX_STORED {
                return Err("damaged checkpoint probes: invalid entry".into());
            }
            for slot in &mut moves[..len] {
                input.read_exact(&mut raw).map_err(damaged)?;
                *slot = u16::from_le_bytes(raw);
            }
            if let Some(cache) = target {
                cache.put(key, default_weight, &moves[..len]);
            }
        }
        Ok(())
    }
}

/// Lazily allocated per-thread scratch space for embedded Atomic AB probes.
pub(super) struct AbScratch {
    acc: [Accumulator; MAX_AB_PLY],
    pos: [Option<Position>; MAX_AB_PLY],
    /// Quiet non-king move that reached `pos[ply]` (for `Network::update_quiet`).
    quiet_move: [Option<(Square, Square)>; MAX_AB_PLY],
    hashes: [u64; MAX_AB_PLY],
    cache: RefreshCache,
    transformed: Transformed,
    killers: [Move; MAX_AB_PLY],
    ply1_refutation: Move,
    moves: [[(Move, i32); MAX_MOVES]; MAX_AB_PLY],
    nodes: u32,
    aborted: bool,
}

impl AbScratch {
    fn new(network: &Network) -> Box<Self> {
        Box::new(Self {
            acc: std::array::from_fn(|_| Accumulator::default()),
            pos: [None; MAX_AB_PLY],
            quiet_move: [None; MAX_AB_PLY],
            hashes: [0; MAX_AB_PLY],
            cache: RefreshCache::new(network),
            transformed: Transformed::default(),
            killers: [Move::default(); MAX_AB_PLY],
            ply1_refutation: Move::default(),
            moves: [[(Move::default(), 0); MAX_MOVES]; MAX_AB_PLY],
            nodes: 0,
            aborted: false,
        })
    }
}

/// Atomic piece values matching `moves::piece_value` (for blast capture ordering).
#[inline(always)]
fn piece_value(role: Role) -> i32 {
    match role {
        Role::Pawn => 301,
        Role::Knight => 702,
        Role::Bishop => 738,
        Role::Rook => 1079,
        Role::Queen => 1862,
        Role::King => 0,
    }
}

/// Net Atomic blast material delta (for side to move) of a legal capture `m`.
#[inline]
fn blast_gain(pos: &Position, m: Move) -> i32 {
    let us = pos.turn();
    let ours = pos.by_color(us);
    let from = m.from();
    let to = m.to();
    let mut destroyed = (attacks::king_attacks(to) & pos.occupied() & !pos.by_role(Role::Pawn))
        | Bitboard::from(from);
    if m.is_en_passant() {
        let cap_sq = Square::from_coords(to.file(), from.rank());
        destroyed |= Bitboard::from(cap_sq);
    } else {
        destroyed |= Bitboard::from(to);
    }
    let mut gain = 0i32;
    for sq in destroyed {
        if let Some(role) = pos.role_at(sq) {
            let v = piece_value(role);
            if ours.contains(sq) {
                gain -= v;
            } else {
                gain += v;
            }
        }
    }
    gain
}

#[inline(always)]
fn eval_cache_key_for(search: &Dfpn<'_, variant::Atomic>, hash: u64, attacking: bool) -> u64 {
    match search.var.aid.guide {
        super::atomic::Guide::Model(_, Some(_)) => {
            hash ^ (u64::from(attacking) * 0x9E37_79B9_7F4A_7C15)
        }
        _ => hash,
    }
}

/// Evaluates `scratch.pos[ply]` for its side to move using read-only `EvalCache`
/// hits first, falling back to lazy incremental `Network::update_quiet` / `update`.
#[inline]
fn ab_eval(
    search: &Dfpn<'_, variant::Atomic>,
    network: &Network,
    scratch: &mut AbScratch,
    ply: usize,
    computed: &mut usize,
) -> i32 {
    let pos = scratch.pos[ply].expect("ab pos set");
    let attacking = pos.turn() == search.attacker;
    let key = eval_cache_key_for(search, pos.hash(), attacking);
    let taught = match search.var.aid.guide {
        super::atomic::Guide::Model(model, _) => model.taught(),
        _ => None,
    };
    if let Some(output) = search.var.aid.frames.cached_value(key) {
        return taught.map_or(output, |taught| taught.value_of(output));
    }
    for i in (*computed + 1)..=ply {
        let (left, right) = scratch.acc.split_at_mut(i);
        if let Some((from, to)) = scratch.quiet_move[i] {
            network.update_quiet(&left[i - 1], from, to, &mut right[0]);
        } else {
            let child_pos = scratch.pos[i].expect("ab ancestor pos set");
            network.update(&left[i - 1], &child_pos, &mut right[0], &mut scratch.cache);
        }
    }
    *computed = (*computed).max(ply);
    network.transform_at(&scratch.acc[ply], &pos, &mut scratch.transformed);
    let (layer, frame) = (&scratch.transformed, &scratch.acc[ply]);
    if let Some(taught) = taught {
        // As the guide, whose values the cache holds.
        return taught.value_of(taught.output_for(network, layer, frame, pos.turn(), !attacking));
    }
    let val = network.output_at(layer, frame, &pos);
    debug_assert_eq!(val, network.evaluate(&pos));
    val
}

#[inline]
fn probe_tb_score(tb: Option<&Tablebase>, pos: &Position, ply: usize) -> Option<i32> {
    let tb = tb?;
    if pos.has_castling() {
        return None;
    }
    let pieces = pos.occupied().count() as u32;
    if !tb.has_piece_count(pieces) {
        return None;
    }
    if tb.has_piece_count(pieces.saturating_sub(1)) && !tb.has_material_key(pos.material_key()) {
        return None;
    }
    let wdl = tb.probe_wdl_cached(pos, pos.hash(), false)?;
    Some(match wdl {
        Wdl::Win => AB_TB_WIN - ply as i32,
        Wdl::Loss => -(AB_TB_WIN - ply as i32),
        Wdl::Draw | Wdl::CursedWin | Wdl::BlessedLoss => 0,
    })
}

#[inline]
fn is_ab_repetition(
    path: &[u64],
    hashes: &[u64; MAX_AB_PLY],
    ply: usize,
    hash: u64,
    halfmoves: u32,
) -> bool {
    let max_back = halfmoves as usize;
    let mut back = 2usize;
    while back <= max_back {
        if back <= ply {
            if hashes[ply - back] == hash {
                return true;
            }
        } else {
            let need = back - ply;
            if path.len() > need {
                if path[path.len() - 1 - need] == hash {
                    return true;
                }
            } else {
                break;
            }
        }
        back += 2;
    }
    false
}

/// Picks the highest-scoring entry in `buf[idx..count]` and swaps it to `idx`.
#[inline(always)]
fn pick_next(buf: &mut [(Move, i32)], idx: usize, count: usize) -> Move {
    let mut best_i = idx;
    let mut best_s = buf[idx].1;
    for (i, &(_, score)) in buf.iter().enumerate().take(count).skip(idx + 1) {
        if score > best_s {
            best_s = score;
            best_i = i;
        }
    }
    if best_i != idx {
        buf.swap(idx, best_i);
    }
    buf[idx].0
}

#[inline(always)]
fn quiet_non_king(pos: &Position, m: Move) -> Option<(Square, Square)> {
    if m.is_castle() || m.is_en_passant() || m.promotion().is_some() || pos.is_capture(m) {
        return None;
    }
    let from = m.from();
    if pos.role_at(from) == Some(Role::King) {
        return None;
    }
    Some((from, m.to()))
}

/// Accounts for one probe node in both the probe cap and the enclosing df-pn
/// search budget, polling cancellation, deadline, and cooperative thread pause.
#[inline]
fn step_probe(search: &mut Dfpn<'_, variant::Atomic>, scratch: &mut AbScratch) -> bool {
    if search.stopped || search.nodes >= search.limit {
        search.stopped = true;
        scratch.aborted = true;
        return false;
    }
    scratch.nodes += 1;
    if scratch.nodes >= DEF_NODE_CAP {
        scratch.aborted = true;
        return false;
    }
    search.tick();
    if search.stopped || ((scratch.nodes & 63) == 0 && search.check_deadline()) {
        scratch.aborted = true;
        return false;
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn ab_qsearch(
    search: &mut Dfpn<'_, variant::Atomic>,
    network: &Network,
    tb: Option<&Tablebase>,
    scratch: &mut AbScratch,
    ply: usize,
    qply: u8,
    mut alpha: i32,
    beta: i32,
    computed: &mut usize,
) -> i32 {
    if qply > 0 && !step_probe(search, scratch) {
        return 0;
    }
    let pos = scratch.pos[ply].expect("ab q pos");
    if let Some(tb_score) = probe_tb_score(tb, &pos, ply) {
        return tb_score;
    }
    if moves::exploding_capture(&pos, pos.turn()).is_some() {
        return AB_MATE - ply as i32;
    }
    let in_check = pos.in_check();
    let mut best = -AB_INF;
    if !in_check {
        let stand_pat = ab_eval(search, network, scratch, ply, computed);
        if stand_pat >= beta {
            return stand_pat;
        }
        best = stand_pat;
        if stand_pat > alpha {
            alpha = stand_pat;
        }
        if qply >= DEF_Q_DEPTH || ply >= MAX_AB_PLY - 1 {
            return alpha;
        }
    } else if qply >= DEF_Q_DEPTH || ply >= MAX_AB_PLY - 1 {
        if !moves::has_legal_move(&pos) {
            return -(AB_MATE - ply as i32);
        }
        return ab_eval(search, network, scratch, ply, computed);
    }

    let mover = Mover::for_defence(&pos);
    let mut count = 0usize;
    let mut any_legal = false;
    let mut has_exposed = false;
    for &m in pos.pseudo_legal().as_slice() {
        if !in_check && !pos.is_capture(m) && m.promotion() != Some(Role::Queen) {
            continue;
        }
        let Some((occ, cap)) = mover.legal_occupied(m) else {
            continue;
        };
        any_legal = true;
        if mover.explodes_them_after(occ, cap) {
            return AB_MATE - ply as i32;
        }
        if mover.exposes_after(m, occ, cap) {
            has_exposed = true;
            continue;
        }
        let ord = if cap {
            20_000 + blast_gain(&pos, m)
        } else if m.promotion().is_some() {
            15_000
        } else {
            0
        };
        if count < MAX_MOVES {
            scratch.moves[ply][count] = (m, ord);
            count += 1;
        }
    }
    if in_check {
        if !any_legal {
            return -(AB_MATE - ply as i32);
        }
        if count == 0 {
            return if has_exposed {
                -(AB_MATE - ply as i32 - 1)
            } else {
                0
            };
        }
    }

    for idx in 0..count {
        let m = pick_next(&mut scratch.moves[ply], idx, count);
        let next = pos.play(m);
        scratch.pos[ply + 1] = Some(next);
        scratch.quiet_move[ply + 1] = quiet_non_king(&pos, m);
        scratch.hashes[ply + 1] = next.hash();
        let score = -ab_qsearch(
            search,
            network,
            tb,
            scratch,
            ply + 1,
            qply + 1,
            -beta,
            -alpha,
            computed,
        );
        *computed = (*computed).min(ply);
        if scratch.aborted {
            return 0;
        }
        if score > best {
            best = score;
            if score > alpha {
                alpha = score;
                if alpha >= beta {
                    return alpha;
                }
            }
        }
    }
    if in_check && has_exposed {
        best.max(-(AB_MATE - ply as i32 - 1))
    } else {
        best
    }
}

#[allow(clippy::too_many_arguments)]
fn ab_search(
    search: &mut Dfpn<'_, variant::Atomic>,
    network: &Network,
    tb: Option<&Tablebase>,
    scratch: &mut AbScratch,
    depth: u8,
    ply: usize,
    mut alpha: i32,
    beta: i32,
    computed: &mut usize,
) -> i32 {
    if !step_probe(search, scratch) {
        return 0;
    }
    let pos = scratch.pos[ply].expect("ab pos");
    if ply > 0 {
        let hm = pos.halfmoves();
        if hm > LAST || is_ab_repetition(&search.path, &scratch.hashes, ply, pos.hash(), hm) {
            return 0;
        }
    }
    if let Some(tb_score) = probe_tb_score(tb, &pos, ply) {
        return tb_score;
    }
    if moves::exploding_capture(&pos, pos.turn()).is_some() {
        return AB_MATE - ply as i32;
    }
    if depth == 0 || ply >= MAX_AB_PLY - 1 {
        return ab_qsearch(search, network, tb, scratch, ply, 0, alpha, beta, computed);
    }

    let mover = Mover::for_defence(&pos);
    let killer = scratch.killers[ply];
    let refut = if ply == 1 {
        scratch.ply1_refutation
    } else {
        Move::default()
    };
    let pseudo = pos.pseudo_legal();
    let mut best = -AB_INF;
    let mut any_legal = false;
    let mut tried_refut = Move::default();
    if refut != Move::default()
        && pseudo.as_slice().contains(&refut)
        && let Some((occ, cap)) = mover.legal_occupied(refut)
    {
        any_legal = true;
        if mover.explodes_them_after(occ, cap) {
            return AB_MATE - ply as i32;
        }
        if !mover.exposes_after(refut, occ, cap) {
            tried_refut = refut;
            let next = pos.play(refut);
            scratch.pos[ply + 1] = Some(next);
            scratch.quiet_move[ply + 1] = quiet_non_king(&pos, refut);
            scratch.hashes[ply + 1] = next.hash();
            let score = -ab_search(
                search,
                network,
                tb,
                scratch,
                depth - 1,
                ply + 1,
                -beta,
                -alpha,
                computed,
            );
            *computed = (*computed).min(ply);
            if scratch.aborted {
                return 0;
            }
            if score > best {
                best = score;
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        if !pos.is_capture(refut) {
                            scratch.killers[ply] = refut;
                        }
                        return alpha;
                    }
                }
            }
        }
    }

    let side_att = pos.turn() == search.attacker;
    let mut count = 0usize;
    for &m in pseudo.as_slice() {
        if m == tried_refut {
            continue;
        }
        let Some((occ, cap)) = mover.legal_occupied(m) else {
            continue;
        };
        any_legal = true;
        if mover.explodes_them_after(occ, cap) {
            return AB_MATE - ply as i32;
        }
        if mover.exposes_after(m, occ, cap) {
            let loss = -(AB_MATE - ply as i32 - 1);
            if loss > best {
                best = loss;
            }
            continue;
        }
        let ord = if m == killer && killer != Move::default() {
            40_000
        } else if cap {
            20_000 + blast_gain(&pos, m)
        } else if m.promotion().is_some() {
            15_000
        } else {
            search.history(&pos, m, side_att).min(10_000) as i32
        };
        if count < MAX_MOVES {
            scratch.moves[ply][count] = (m, ord);
            count += 1;
        }
    }
    if !any_legal {
        return if pos.in_check() {
            -(AB_MATE - ply as i32)
        } else {
            0
        };
    }
    if count == 0 {
        return best;
    }
    if best > alpha {
        alpha = best;
        if alpha >= beta {
            return alpha;
        }
    }

    for idx in 0..count {
        let m = pick_next(&mut scratch.moves[ply], idx, count);
        let next = pos.play(m);
        scratch.pos[ply + 1] = Some(next);
        scratch.quiet_move[ply + 1] = quiet_non_king(&pos, m);
        scratch.hashes[ply + 1] = next.hash();
        let score = -ab_search(
            search,
            network,
            tb,
            scratch,
            depth - 1,
            ply + 1,
            -beta,
            -alpha,
            computed,
        );
        *computed = (*computed).min(ply);
        if scratch.aborted {
            return 0;
        }
        if score > best {
            best = score;
            if score > alpha {
                alpha = score;
                if alpha >= beta {
                    if !pos.is_capture(m) {
                        scratch.killers[ply] = m;
                    }
                    if ply == 1 {
                        scratch.ply1_refutation = m;
                    }
                    return alpha;
                }
            }
        }
    }
    best
}

/// Loads cached persistent defence weights onto newly scored `children` at
/// defender position `pos`. Returns `true` if `pos` needs no further probe.
pub(super) fn load_defence_weights(
    search: &Dfpn<'_, variant::Atomic>,
    pos: &Position,
    children: &mut [Child],
) -> bool {
    if search.var.aid.guide.network().is_none() || search.record {
        return true;
    }
    search
        .var
        .aid
        .probes
        .as_ref()
        .is_none_or(|cache| cache.apply(pos.hash(), children))
}

/// Classifies root probe `(move, score, lo)` results into penalized and neutral
/// (`good`) move lists, leaving all replies neutral if every reply failed low
/// (`best_idx == None`) and leaving any individual fail-low reply unpenalized
/// unless its proven upper bound `lo` is already at least `DEF_GAP` below the
/// exact `best_score`.
fn classify_probe_scores(
    scores: &[(Move, i32, i32)],
    best_idx: Option<usize>,
    best_score: i32,
    penalized: &mut [u16; MAX_MOVES],
    good: &mut [u16; MAX_MOVES],
) -> (usize, usize) {
    let Some(best_idx) = best_idx else {
        return (0, 0);
    };
    let mut n_pen = 0usize;
    let mut n_good = 0usize;
    for (i, &(m, score, lo)) in scores.iter().enumerate() {
        let proven_upper = if score <= lo { lo } else { score };
        if i != best_idx && best_score - proven_upper >= DEF_GAP {
            penalized[n_pen] = m.bits();
            n_pen += 1;
        } else {
            good[n_good] = m.bits();
            n_good += 1;
        }
    }
    (n_pen, n_good)
}

/// Probes a costly defender AND-node with an embedded 2-ply AB + 2-ply
/// explosion-quiescence search and assigns `DEF_WEIGHT` to defences scoring at
/// least `DEF_GAP` below the defender's best reply.
pub(super) fn probe_defence_weights(
    search: &mut Dfpn<'_, variant::Atomic>,
    pos: &Position,
    disproof_limit: u32,
    work: u64,
    children: &mut [Child],
) -> ProbeOutcome {
    if search.record || search.check_deadline() {
        return ProbeOutcome::Done;
    }
    let Some(network) = search.var.aid.guide.network() else {
        return ProbeOutcome::Done;
    };
    if (pos.occupied().count() as u32) < DEF_MIN_PIECES {
        return ProbeOutcome::Done;
    }
    let is_root = search.path.len() <= 1;
    let needed_work = if is_root {
        DEF_ROOT_WORK_TRIGGER
    } else {
        DEF_WORK_TRIGGER
    };
    if !is_root && disproof_limit < DEF_LIMIT_TRIGGER {
        return ProbeOutcome::Done;
    }
    if work < needed_work {
        return ProbeOutcome::Wait;
    }

    // Re-check shared cache in case another thread probed this node meanwhile.
    if let Some(cache) = &search.var.aid.probes
        && cache.apply(pos.hash(), children)
    {
        return ProbeOutcome::Updated;
    }

    // Materialize parent accumulator (`mid` pushed `pos.hash()` onto `path`, so
    // `level = path.len() - 1`).
    let level = search.path.len() - 1;
    let tb = search.var.aid.tablebase;
    let mut scratch = search
        .var
        .aid
        .ab
        .take()
        .unwrap_or_else(|| AbScratch::new(network));
    scratch.acc[0].clone_from(search.var.aid.frames.ensure(network, level, pos));
    scratch.pos[0] = Some(*pos);
    scratch.hashes[0] = pos.hash();
    scratch.killers.fill(Move::default());
    scratch.ply1_refutation = Move::default();
    scratch.nodes = 0;
    scratch.aborted = false;

    // Collect open legal defences directly from `children` (no movegen or alloc).
    // Order purely by deterministic df-pn child state (`disproof`, `score`, move
    // bits), never by `EvalCache` hit/miss, so native (262K-slot cache) and
    // WebAssembly (32K-slot cache) execute identical alpha-beta cutoffs.
    let mut root_moves = [(Move::default(), 0i32); MAX_MOVES];
    let mut n_root = 0usize;
    for child in children.iter() {
        if !child.is_open() {
            continue;
        }
        if n_root < MAX_MOVES {
            let sort_key = 1_000_000 - (child.value.numbers.disproof.min(999_999) as i32)
                + (child.score.min(10_000) as i32);
            root_moves[n_root] = (child.m, sort_key);
            n_root += 1;
        }
    }
    if n_root <= 1 {
        search.var.aid.ab = Some(scratch);
        return ProbeOutcome::Done;
    }
    root_moves[..n_root].sort_unstable_by_key(|&(m, key)| (std::cmp::Reverse(key), m.bits()));

    let mut scores = [(Move::default(), 0i32, 0i32); MAX_MOVES];
    let mut n_scores = 0usize;
    let mut best_score = DEF_WIN_LO;
    let mut best_idx: Option<usize> = None;
    let mut computed = 0usize;

    for &(m, _) in &root_moves[..n_root] {
        let next = pos.play(m);
        scratch.pos[1] = Some(next);
        scratch.quiet_move[1] = quiet_non_king(pos, m);
        scratch.hashes[1] = next.hash();
        let lo = if best_idx.is_some() {
            DEF_WIN_LO.max(best_score - DEF_GAP - 1).min(AB_INF - 1)
        } else {
            DEF_WIN_LO
        };
        let score = -ab_search(
            search,
            network,
            tb,
            &mut scratch,
            DEF_AB_DEPTH - 1,
            1,
            -AB_INF,
            -lo,
            &mut computed,
        );
        computed = 0;
        if scratch.aborted || search.stopped {
            scratch.aborted = true;
            break;
        }
        if score > best_score {
            best_score = score;
            best_idx = Some(n_scores);
        }
        scores[n_scores] = (m, score, lo);
        n_scores += 1;
    }

    let aborted = scratch.aborted || search.stopped;
    search.var.aid.ab = Some(scratch);
    if aborted || n_scores == 0 {
        return ProbeOutcome::Done;
    }

    let mut penalized = [0u16; MAX_MOVES];
    let mut good = [0u16; MAX_MOVES];
    let (n_pen, n_good) = classify_probe_scores(
        &scores[..n_scores],
        best_idx,
        best_score,
        &mut penalized,
        &mut good,
    );

    if let Some(cache) = &search.var.aid.probes {
        if n_pen == 0 {
            cache.put(pos.hash(), 1, &[]);
        } else if n_good <= MAX_STORED && n_good < n_pen {
            cache.put(pos.hash(), DEF_WEIGHT, &good[..n_good]);
        } else {
            cache.put(pos.hash(), 1, &penalized[..n_pen.min(MAX_STORED)]);
        }
    }

    if n_pen == 0 {
        return ProbeOutcome::Done;
    }

    let mut changed = false;
    for child in children.iter_mut() {
        let bits = child.m.bits();
        let new_w = if penalized[..n_pen].contains(&bits) {
            DEF_WEIGHT
        } else {
            1
        };
        if new_w != child.weight {
            child.weight = new_w;
            changed = true;
        }
    }
    super::normalize_open_weights(children);
    if changed {
        ProbeOutcome::Updated
    } else {
        ProbeOutcome::Done
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dfpn::{Numbers, Value};

    fn dummy_child(bits: u16, proof: u32, disproof: u32, weight: u8) -> Child {
        Child {
            m: Move::from_bits(bits),
            hash: u64::from(bits),
            counter: 0,
            value: Value::open(Numbers { proof, disproof }),
            exploded: false,
            winning: false,
            score: 0,
            simulated: 0,
            fresh: false,
            group: false,
            weight,
        }
    }

    #[test]
    fn and_pn_mult_matches_power_law_and_is_monotonic() {
        for (i, &val) in AND_PN_MULT.iter().enumerate() {
            let expected = (1024.0 * 2.0_f64.powf(i as f64 / 20.0)).round() as u32;
            assert_eq!(val, expected, "mismatch at index {i}");
            if i > 0 {
                assert!(val >= AND_PN_MULT[i - 1], "not monotonic at {i}");
            }
        }
        assert_eq!(log4_idx(0), 0);
        assert_eq!(log4_idx(1), 0);
        assert_eq!(log4_idx(2), 4);
        assert_eq!(log4_idx(4), 8);
        assert_eq!(log4_idx(u32::MAX), 127);
    }

    #[test]
    fn normalize_open_weights_rescales_after_best_defence_proven() {
        let mut children = vec![
            dummy_child(1, 0, u32::MAX, 1), // proven #1 defence
            dummy_child(2, 10, 20, 4),
            dummy_child(3, 5, 15, 4),
        ];
        assert!(!super::super::normalize_open_weights(&mut children));
        assert_eq!(children[0].weight, 1);
        assert_eq!(children[1].weight, 1);
        assert_eq!(children[2].weight, 1);

        // If an open child still has weight 1, leave others untouched.
        let mut mixed = vec![dummy_child(1, 50, 10, 1), dummy_child(2, 10, 20, 4)];
        assert!(super::super::normalize_open_weights(&mut mixed));
        assert_eq!(mixed[0].weight, 1);
        assert_eq!(mixed[1].weight, 4);
    }

    #[test]
    fn classify_probe_scores_keeps_fail_low_and_undecided_bounds_neutral() {
        let mut pen = [0u16; MAX_MOVES];
        let mut good = [0u16; MAX_MOVES];

        // All replies failed low at DEF_WIN_LO (`best_idx == None`): nothing penalized,
        // even though fail-soft bounds differ by more than DEF_GAP.
        let all_low = [
            (Move::from_bits(1), DEF_WIN_LO - 100, DEF_WIN_LO),
            (Move::from_bits(2), DEF_WIN_LO - 800, DEF_WIN_LO),
            (Move::from_bits(3), DEF_WIN_LO - 1500, DEF_WIN_LO),
        ];
        let (n_pen, n_good) =
            classify_probe_scores(&all_low, None, DEF_WIN_LO, &mut pen, &mut good);
        assert_eq!((n_pen, n_good), (0, 0));

        // Exact best (DEF_WIN_LO + 100) with earlier fail-low at DEF_WIN_LO: gap is only
        // proven >= 100 (< DEF_GAP = 208), so the fail-low reply stays unpenalized even
        // if its fail-soft score was far below DEF_WIN_LO.
        let undecided = [
            (Move::from_bits(1), DEF_WIN_LO - 900, DEF_WIN_LO),
            (Move::from_bits(2), DEF_WIN_LO + 100, DEF_WIN_LO),
        ];
        let (n_pen, n_good) =
            classify_probe_scores(&undecided, Some(1), DEF_WIN_LO + 100, &mut pen, &mut good);
        assert_eq!((n_pen, n_good), (0, 2));

        // Exact best (DEF_WIN_LO + 400): an earlier fail-low at DEF_WIN_LO is provably
        // >= 400 worse (penalized), a later fail-low at best - 209 is provably >= 209 worse
        // (penalized), and an exact best - 150 stays neutral.
        let best = DEF_WIN_LO + 400;
        let lo_tight = best - DEF_GAP - 1;
        let decided = [
            (Move::from_bits(1), DEF_WIN_LO - 900, DEF_WIN_LO),
            (Move::from_bits(2), best, DEF_WIN_LO),
            (Move::from_bits(3), best - 150, lo_tight),
            (Move::from_bits(4), lo_tight - 41, lo_tight),
        ];
        let (n_pen, n_good) = classify_probe_scores(&decided, Some(1), best, &mut pen, &mut good);
        assert_eq!(n_pen, 2);
        assert_eq!(&pen[..n_pen], &[1, 4]);
        assert_eq!(n_good, 2);
        assert_eq!(&good[..n_good], &[2, 3]);
    }

    #[test]
    fn probe_respects_stop_flag_and_node_budget() {
        use std::sync::atomic::AtomicBool;
        use std::time::Duration;

        use shakmaty::variant::Atomic;

        use crate::clock::Instant;
        use crate::dfpn::Guide;

        let network = crate::nnue::tests::network();
        let root: Atomic = "2kr3r/1p5p/2np2pB/p4b2/1PPP1Q1b/8/P4PPP/2KRR3 b - - 0 1"
            .parse::<shakmaty::fen::Fen>()
            .unwrap()
            .into_position(shakmaty::CastlingMode::Standard)
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(60);
        let mem = crate::dfpn::split(4, 2);

        // 1. Pre-set stop flag: probe aborts immediately with 0 extra visits and no cache write.
        let stop = AtomicBool::new(true);
        let mut search = Dfpn::new(&root, None, Guide::Network(network), deadline, mem);
        search.set_attacker(shakmaty::Color::White);
        search.set_stop(&stop);
        let board = Position::of(&root);
        let mut children = Vec::new();
        search.score(&board, false, u32::MAX, &mut children);
        search.path.push(board.hash());
        let before_nodes = search.nodes;
        let outcome = probe_defence_weights(
            &mut search,
            &board,
            u32::MAX,
            DEF_ROOT_WORK_TRIGGER,
            &mut children,
        );
        assert!(outcome == ProbeOutcome::Done);
        assert_eq!(search.nodes, before_nodes);
        assert!(search.stopped);
        assert!(
            !search
                .var
                .aid
                .probes
                .as_ref()
                .unwrap()
                .apply(board.hash(), &mut children)
        );

        // 2. Tight node budget during probe: probe counts every visit against `limit`,
        // stops at `limit`, and discards partial results without writing to `ProbeCache`.
        let mut bounded = Dfpn::new(&root, None, Guide::Network(network), deadline, mem);
        bounded.set_attacker(shakmaty::Color::White);
        bounded.set_limit(247);
        let mut bounded_children = Vec::new();
        bounded.score(&board, false, u32::MAX, &mut bounded_children);
        bounded.path.push(board.hash());
        bounded.nodes = 240;
        let outcome = probe_defence_weights(
            &mut bounded,
            &board,
            u32::MAX,
            DEF_ROOT_WORK_TRIGGER,
            &mut bounded_children,
        );
        assert!(outcome == ProbeOutcome::Done);
        assert!(bounded.stopped);
        assert_eq!(bounded.nodes, 247);
        assert!(
            !bounded
                .var
                .aid
                .probes
                .as_ref()
                .unwrap()
                .apply(board.hash(), &mut bounded_children)
        );

        // 3. End-to-end solve with a 247-node limit on the defender root never
        // exceeds the budget even when the root probe triggers at work >= 200.
        let mut e2e = Dfpn::new(&root, None, Guide::Network(network), deadline, mem);
        e2e.set_attacker(shakmaty::Color::White);
        e2e.set_limit(247);
        let _ = e2e.solve(&root);
        assert!(e2e.nodes <= 247, "nodes {} exceeded limit 247", e2e.nodes);
    }

    #[test]
    fn probe_cache_round_trips_compact_good_and_penalized_modes() {
        let cache = ProbeCache::try_new().expect("alloc cache");

        // All equal (len=0, default=1)
        cache.put(0x1111, 1, &[]);
        let mut ch = vec![dummy_child(10, 5, 5, 1), dummy_child(20, 5, 5, 1)];
        assert!(cache.apply(0x1111, &mut ch));
        assert_eq!((ch[0].weight, ch[1].weight), (1, 1));

        // Good-move compact mode (default=4, good=[10])
        cache.put(0x2222, DEF_WEIGHT, &[10]);
        let mut ch2 = vec![
            dummy_child(10, 5, 5, 1),
            dummy_child(20, 5, 5, 1),
            dummy_child(30, 5, 5, 1),
        ];
        assert!(cache.apply(0x2222, &mut ch2));
        assert_eq!((ch2[0].weight, ch2[1].weight, ch2[2].weight), (1, 4, 4));

        // When good move (10) is already proven, normalize_open_weights resets 20 & 30 to 1.
        let mut ch3 = vec![
            dummy_child(10, 0, u32::MAX, 1),
            dummy_child(20, 5, 5, 1),
            dummy_child(30, 5, 5, 1),
        ];
        assert!(cache.apply(0x2222, &mut ch3));
        assert_eq!((ch3[1].weight, ch3[2].weight), (1, 1));

        // Penalized-move mode (default=1, penalized=[30])
        cache.put(0x3333, 1, &[30]);
        let mut ch4 = vec![
            dummy_child(10, 5, 5, 1),
            dummy_child(20, 5, 5, 1),
            dummy_child(30, 5, 5, 1),
        ];
        assert!(cache.apply(0x3333, &mut ch4));
        assert_eq!((ch4[0].weight, ch4[1].weight, ch4[2].weight), (1, 1, 4));

        // Clear wipes entries.
        cache.clear();
        assert!(!cache.apply(0x2222, &mut ch2));
        assert!(std::mem::size_of::<ProbeSlot>() <= 64);
    }

    #[test]
    fn probe_order_is_independent_of_eval_cache_contents() {
        use std::time::Duration;

        use shakmaty::variant::Atomic;

        use crate::clock::Instant;
        use crate::dfpn::Guide;

        let network = crate::nnue::tests::network();
        let root: Atomic = "rnb1kbnr/pp2p1pp/2pq1p2/3p2N1/4P3/2N5/PPPP1PPP/R1BQKB1R w KQkq - 0 1"
            .parse::<shakmaty::fen::Fen>()
            .unwrap()
            .into_position(shakmaty::CastlingMode::Standard)
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(60);
        let mem = crate::dfpn::split(32, 4);

        // Run once with a cold evaluation cache.
        let mut cold = Dfpn::new(&root, None, Guide::Network(network), deadline, mem);
        cold.set_attacker(shakmaty::Color::Black);
        cold.set_limit(532);
        cold.keep_line();
        let cold_found = cold.solve(&root);

        // Run again after pre-populating alternating root replies in EvalCache
        // (simulating cache-size-dependent hits/evictions between native and wasm32).
        let mut warm = Dfpn::new(&root, None, Guide::Network(network), deadline, mem);
        warm.set_attacker(shakmaty::Color::Black);
        warm.set_limit(532);
        warm.keep_line();
        let board = Position::of(&root);
        let mut tmp = Vec::new();
        warm.score(&board, false, u32::MAX, &mut tmp);
        if let Some(cache) = warm.var.aid.frames.shared_cache() {
            for (idx, child) in tmp.iter().enumerate() {
                if idx % 2 == 0 {
                    let next = board.play(child.m);
                    let val = network.evaluate(&next);
                    let key = eval_cache_key_for(&warm, child.hash, true);
                    cache.put(key, val);
                }
            }
        }
        let warm_found = warm.solve(&root);

        assert_eq!(cold_found, warm_found);
        assert_eq!(cold.nodes, warm.nodes);
        assert_eq!(cold.root_numbers, warm.root_numbers);
        assert_eq!(cold.line(), warm.line());
    }

    /// A second output that counts for nothing changes no search, and neither
    /// does a cache that holds all that the network said before.
    #[test]
    fn a_second_output_without_weight_changes_no_search() {
        use std::time::Duration;

        use crate::clock::Instant;
        use crate::dfpn::Guide;

        let with = crate::model::foretelling(0.0);
        let mut without = with.clone();
        without["foretold"] = serde_json::Value::Null;
        let models = [with, without];
        let models = models.map(|file| crate::model::Model::from_text(&file.to_string()).unwrap());
        for fen in [
            "rnb1kbnr/pp2p1pp/2pq1p2/3p2N1/4P3/2N5/PPPP1PPP/R1BQKB1R w KQkq - 0 1",
            "r1bqkbnr/1p1p2pp/p1n2p2/1B2p3/3PP3/2P2N2/PP3PPP/R1BQK2R w KQkq - 0 1",
        ] {
            let root = crate::position(fen).unwrap();
            let runs = models.iter().flat_map(|model| {
                let deadline = Instant::now() + Duration::from_secs(60);
                let guide = Guide::Model(model, Some(crate::nnue::tests::network()));
                let mut search = Dfpn::new(&root, None, guide, deadline, crate::dfpn::split(8, 0));
                // The look-ahead weighs a defender's moves, here the root's.
                search.set_attacker(!Position::of(&root).turn());
                search.set_limit(2_000);
                let runs = [(); 2].map(|()| {
                    search.clear();
                    search.nodes = 0;
                    (search.solve(&root), search.nodes, search.root_numbers)
                });
                assert!(search.var.aid.ab.is_some());
                runs
            });
            let runs: Vec<_> = runs.collect();
            assert!(runs.iter().all(|run| *run == runs[0]), "{fen}: {runs:?}");
        }
    }
}
