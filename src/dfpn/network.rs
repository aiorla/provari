//! A game's network in its search (`nnue`). The first layers along a
//! thread's line, each computed from its parent's as the search goes down,
//! are every game's alike (`Frames`): Atomic's guide reads them, with its
//! model and its grading of moves (`dfpn::atomic`). `Networked` maps the
//! playing evaluation to EF-PN's `[0, 2]` band in chess, Chess960, Three-check
//! and Crazyhouse. Chess and Chess960 can also correct the proof numbers.

use std::collections::TryReserveError;
use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use shakmaty::Chess;

use super::guide::{GuideStep, GuideSteps, perturb_band};
use super::{Child, Dfpn, Value};
use crate::board::Move;
use crate::chess::position::Position;
use crate::chess::{Aid, Rules, Start, Started};
use crate::model::ProofModel;
use crate::nnue::{Accumulator, Evaluated, Network, RefreshCache, Taught, Transformed};
use crate::proofs::Proof;
use crate::table::{Zeroed, large};
use crate::tablebase::{Refutation, Syzygy, wdl_wins};

/// Sigmoid scale (in varifish's units, 208 per pawn) mapping a network
/// evaluation smoothly onto EF-PN's `[0, 2]` step range.
const SPREAD: f32 = 350.0;
const CHESS_SPREAD: f32 = 450.0;

/// Entries in a shared direct-mapped network evaluation cache (262,144 × 16 B
/// = 4 MB natively, 32,768 × 16 B = 512 KB in WebAssembly), allocated lazily
/// only when a network is active.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const EVAL_SLOTS: usize = 1 << 18;
#[cfg(target_arch = "wasm32")]
pub(crate) const EVAL_SLOTS: usize = 1 << 15;
const EVAL_MASK: usize = EVAL_SLOTS - 1;

/// One slot of the shared evaluation cache, guarded against torn reads by
/// XORing the key with a mix of the packed `(eval, extra)` payload.
#[derive(Default)]
struct EvalSlot {
    check: AtomicU64,
    value: AtomicU64,
}

// SAFETY: two atomic integers, all-zero bytes are their default.
unsafe impl Zeroed for EvalSlot {}

/// Lock-free evaluation cache shared across all threads of a search: 4 MB
/// natively, 512 KB in WebAssembly. Stores `(eval: i32, extra: u32)` per key.
pub(crate) struct EvalCache {
    slots: Box<[EvalSlot]>,
}

impl EvalCache {
    pub(crate) fn try_new() -> Result<EvalCache, TryReserveError> {
        let slots = large::<EvalSlot>(EVAL_SLOTS)?.into_boxed_slice();
        Ok(EvalCache { slots })
    }

    pub(crate) fn new() -> EvalCache {
        EvalCache::try_new().expect("network evaluation cache")
    }

    #[inline(always)]
    fn pack(eval: i32, extra: u32) -> u64 {
        u64::from(eval as u32) | (u64::from(extra) << 32)
    }

    #[inline(always)]
    fn mix(packed: u64) -> u64 {
        packed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }

    #[inline(always)]
    pub(crate) fn get_with(&self, key: u64) -> Option<(i32, u32)> {
        if key == 0 {
            return None;
        }
        let slot = &self.slots[key as usize & EVAL_MASK];
        let check = slot.check.load(Relaxed);
        let packed = slot.value.load(Relaxed);
        ((check ^ Self::mix(packed)) == key)
            .then_some((packed as u32 as i32, (packed >> 32) as u32))
    }

    #[inline(always)]
    pub(crate) fn put_with(&self, key: u64, eval: i32, extra: u32) {
        if key == 0 {
            return;
        }
        let packed = Self::pack(eval, extra);
        let slot = &self.slots[key as usize & EVAL_MASK];
        slot.check.store(key ^ Self::mix(packed), Relaxed);
        slot.value.store(packed, Relaxed);
    }

    #[inline(always)]
    pub(crate) fn get(&self, key: u64) -> Option<i32> {
        self.get_with(key).map(|(eval, _)| eval)
    }

    #[inline(always)]
    pub(crate) fn put(&self, key: u64, eval: i32) {
        self.put_with(key, eval, 0);
    }
}

/// What a thread keeps of a network.
/// Stored in structure-of-arrays layout so per-ply invalidation touches a
/// single L1 cache line (`computed`) rather than striding across accumulators.
pub struct Frames<K: Evaluated> {
    /// The first layer at each depth of the line, updated lazily ply-by-ply
    /// from the deepest computed ancestor when a position needs evaluation.
    line: Vec<Accumulator>,
    /// Whether `line[level]` holds the current position at `level` on the
    /// active search path.
    computed: Vec<bool>,
    /// Deferred positions at levels whose evaluation was skipped or served from
    /// `evals`, so deeper misses can materialize them one ply at a time.
    deferred: Vec<Option<Position<K>>>,
    /// The first layer at each king square, for the network's refreshes.
    cache: Option<RefreshCache>,
    /// Shared lock-free direct-mapped cache of `(eval, extra)` keyed by
    /// position hash, avoiding repeated network evaluations across df-pn
    /// re-expansions, transpositions, and helper threads.
    evals: Option<Arc<EvalCache>>,
    /// The expanded position's first layer as the dense layers and a model
    /// read it, allocated lazily only when a network is active.
    transformed: Option<Box<Transformed>>,
}

impl<K: Evaluated> Default for Frames<K> {
    fn default() -> Frames<K> {
        Frames {
            line: Vec::new(),
            computed: Vec::new(),
            deferred: Vec::new(),
            cache: None,
            evals: None,
            transformed: None,
        }
    }
}

impl<K: Evaluated> Frames<K> {
    /// Creates thread frames attached to a shared evaluation cache.
    pub(super) fn with_cache(evals: Option<Arc<EvalCache>>) -> Frames<K> {
        Frames {
            evals,
            ..Frames::default()
        }
    }

    /// Returns a cloned handle to the shared evaluation cache, if allocated.
    pub(super) fn shared_cache(&self) -> Option<Arc<EvalCache>> {
        self.evals.clone()
    }

    /// Read-only lookup of a cached side-to-move network evaluation.
    #[inline(always)]
    pub(super) fn cached_value(&self, key: u64) -> Option<i32> {
        self.evals.as_ref()?.get(key)
    }

    /// Replaces the shared evaluation cache (e.g. when a different network is
    /// installed).
    pub(super) fn set_cache(&mut self, evals: Arc<EvalCache>) {
        self.evals = Some(evals);
    }

    /// Marks every level uncomputed when starting a fresh search or resuming
    /// after an unguided pass.
    #[inline(always)]
    pub(super) fn reset(&mut self) {
        self.computed.fill(false);
    }

    /// Drops cached first-layer weights (`RefreshCache`) and marks every level
    /// uncomputed when switching to a different network.
    pub(super) fn clear_network(&mut self) {
        self.computed.fill(false);
        self.deferred.clear();
        self.cache = None;
    }

    /// Marks `level` as uncomputed upon expanding a new position there, so a
    /// skipped evaluation never leaves a stale ancestor for deeper levels.
    #[inline(always)]
    pub(super) fn enter(&mut self, level: usize) {
        if let Some(flag) = self.computed.get_mut(level) {
            *flag = false;
        }
    }

    /// Returns the deferred root position if level 0 was skipped (for example
    /// on a helper thread or repeated solve whose root children are already in
    /// the table).
    #[inline(always)]
    pub(super) fn root_deferred(&self) -> Option<Position<K>> {
        self.deferred.first().copied().flatten()
    }

    /// Saves `pos` at `level` when its accumulator was not materialized, so a
    /// deeper level that misses `evals` can step through `level` one ply at a
    /// time.
    #[inline(always)]
    pub(super) fn defer(&mut self, level: usize, pos: &Position<K>) {
        if self.deferred.len() <= level {
            self.deferred.resize(level + 1, None);
        }
        self.deferred[level] = Some(*pos);
        if self.computed.len() <= level {
            self.computed.resize(level + 1, false);
        } else {
            self.computed[level] = false;
        }
    }

    /// Materializes `self.line[0..level]` ply-by-ply from the deepest computed
    /// ancestor, kept out of line so the hot adjacent-ply path stays small.
    #[cold]
    #[inline(never)]
    fn materialize_ancestors(&mut self, network: &Network<K::Net>, level: usize) {
        if self.line.len() <= level {
            self.line.resize_with(level + 1, Accumulator::default);
        }
        let mut start = level - 1;
        while start > 0 && !self.computed[start] {
            start -= 1;
        }
        if !self.computed[start] {
            let pos = self.deferred[0].expect("deferred root position must be recorded");
            network.refresh(&pos, &mut self.line[0]);
            self.computed[0] = true;
        }
        let cache = self.cache.get_or_insert_with(|| RefreshCache::new(network));
        for i in (start + 1)..level {
            let pos = self.deferred[i].expect("deferred ancestor position must be recorded");
            let (parents, rest) = self.line.split_at_mut(i);
            network.update(&parents[i - 1], &pos, &mut rest[0], cache);
            self.computed[i] = true;
        }
    }

    /// Ensures `self.line[level]` holds `pos`'s first layer, stepping one ply
    /// at a time from the deepest computed ancestor on the active line.
    #[inline(always)]
    pub(super) fn ensure(
        &mut self,
        network: &Network<K::Net>,
        level: usize,
        pos: &Position<K>,
    ) -> &Accumulator {
        if self.computed.len() <= level {
            self.computed.resize(level + 1, false);
        }
        if !self.computed[level] {
            if self.line.len() <= level {
                self.line.resize_with(level + 1, Accumulator::default);
            }
            if level == 0 {
                network.refresh(pos, &mut self.line[0]);
            } else {
                if !self.computed[level - 1] {
                    self.materialize_ancestors(network, level);
                }
                let cache = self.cache.get_or_insert_with(|| RefreshCache::new(network));
                let (parents, rest) = self.line.split_at_mut(level);
                network.update(&parents[level - 1], pos, &mut rest[0], cache);
            }
            self.computed[level] = true;
        }
        &self.line[level]
    }

    /// Looks up `(eval, extra)` by `key` in the shared cache, or computes and
    /// caches it after materializing `line[level]` and `transformed`. The
    /// value comes from the network's dense layers, or from `taught` ones if
    /// given, with whether the side to move defends.
    #[inline(always)]
    pub(super) fn value_with(
        &mut self,
        network: &Network<K::Net>,
        taught: Option<(&Taught, bool)>,
        level: usize,
        pos: &Position<K>,
        key: u64,
        extra: impl FnOnce(&Transformed, &Accumulator) -> u32,
    ) -> (i32, u32) {
        let from_scratch = || match taught {
            Some((taught, defends)) => taught.evaluate(network, pos, defends),
            None => network.evaluate(pos),
        };
        if key != 0
            && let Some(evals) = &self.evals
            && let Some((eval, extra_val)) = evals.get_with(key)
        {
            self.defer(level, pos);
            debug_assert_eq!(eval, from_scratch());
            return (eval, extra_val);
        }
        self.ensure(network, level, pos);
        let frame = &self.line[level];
        let transformed = self.transformed.get_or_insert_with(Box::default);
        network.transform_at(frame, pos, transformed);
        let value = match taught {
            Some((taught, defends)) => {
                taught.output_for(network, transformed, frame, pos.turn(), defends)
            }
            None => network.output_at(transformed, frame, pos),
        };
        let extra_val = extra(transformed, frame);
        debug_assert_eq!(value, from_scratch());
        debug_assert!(transformed.values == network.evaluate_layer(pos));
        if key != 0 {
            let evals = self.evals.get_or_insert_with(|| Arc::new(EvalCache::new()));
            evals.put_with(key, value, extra_val);
        }
        (value, extra_val)
    }

    /// The network's evaluation for the side to move of the position the
    /// search expands `level` moves below its root.
    #[inline(always)]
    pub(super) fn value(
        &mut self,
        network: &Network<K::Net>,
        level: usize,
        pos: &Position<K>,
    ) -> i32 {
        self.value_with(network, None, level, pos, pos.key(), |_, _| 0)
            .0
    }
}

/// A playing network with an optional proof model. With neither, a plain
/// search allocates no frame buffers.
pub struct Networked<K>(PhantomData<K>);

impl<'a> Dfpn<'a, crate::variant::Chess> {
    /// A small search with this one's network, evaluations and tables of
    /// endgames, but its own proof numbers and lessons.
    pub fn beside(&self) -> Result<Self, TryReserveError> {
        self.small_search(self.var.shared(), super::learned::Cells::few()?)
    }
}

/// The fewest pieces at the root for the network to guide a standard chess
/// search without a bound on its moves. From seven down the search needs more
/// nodes with it than without it. Bounded searches and Chess960 go by
/// `Kind::MIN_ENDGAME_PIECES`.
const GUIDED_FROM: u32 = 8;

/// Shared network, evaluation cache, and optional Syzygy tablebases for a
/// `Networked<K>` search.
pub struct NetworkedShared<'a, K: Evaluated> {
    pub network: Option<&'a Network<K::Net>>,
    proof: Option<&'a ProofModel>,
    pub tablebase: Option<&'a Syzygy<Chess>>,
    evaluations: Option<Arc<EvalCache>>,
}

impl<K: Evaluated> Clone for NetworkedShared<'_, K> {
    fn clone(&self) -> Self {
        NetworkedShared {
            network: self.network,
            proof: self.proof,
            tablebase: self.tablebase,
            evaluations: self.evaluations.clone(),
        }
    }
}

impl<K: Evaluated> Default for NetworkedShared<'_, K> {
    fn default() -> Self {
        NetworkedShared {
            network: None,
            proof: None,
            tablebase: None,
            evaluations: None,
        }
    }
}

/// What each thread of such a game's search keeps: the network, optional
/// Syzygy tablebases (chess / Chess960), and its first layers along the line.
pub struct Guided<'a, K: Evaluated> {
    network: Option<&'a Network<K::Net>>,
    proof: Option<&'a ProofModel>,
    tablebase: Option<&'a Syzygy<Chess>>,
    frames: Frames<K>,
    shortening: bool,
    /// Guide step at each ply of the active line, inherited across noisy
    /// in-check and single-move forced positions.
    steps: GuideSteps,
    /// Root evaluation from the attacker's perspective, centering the logistic
    /// band so imbalanced roots do not saturate EF-PN's tails.
    root_eval: Option<i32>,
    /// Whether this search uses the loaded network, decided at the root.
    active: bool,
}

impl<'a, K: Evaluated> Guided<'a, K> {
    /// Has the network alone guide the searches that follow.
    pub fn set_network(&mut self, network: &'a Network<K::Net>) {
        self.set_guide(network, None);
    }

    /// In chess and Chess960 a model can correct proof numbers. Changing
    /// either file invalidates cached evaluations shared with helpers.
    pub fn set_guide(&mut self, network: &'a Network<K::Net>, proof: Option<&'a ProofModel>) {
        let same = self.network.is_some_and(|old| std::ptr::eq(old, network))
            && self.proof.map(std::ptr::from_ref) == proof.map(std::ptr::from_ref);
        if !same || self.frames.shared_cache().is_none() {
            self.frames.set_cache(Arc::new(EvalCache::new()));
            if !same {
                self.frames.clear_network();
                self.steps.clear();
                self.root_eval = None;
            }
        }
        self.network = Some(network);
        self.proof = proof;
    }

    /// Has the Syzygy tablebases settle and refute endgame positions.
    pub fn set_tablebase(&mut self, tablebase: &'a Syzygy<Chess>) {
        self.tablebase = Some(tablebase);
    }

    /// The Syzygy tablebases attached to this search, if any.
    pub fn tablebase(&self) -> Option<&'a Syzygy<Chess>> {
        self.tablebase
    }
}

impl<K: Evaluated, R: Rules<Board = Position<K>, Aid = Networked<K>>> Aid<R> for Networked<K> {
    type Shared<'a> = NetworkedShared<'a, K>;
    type State<'a> = Guided<'a, K>;
    const STEPS: bool = true;
    const STARTS: bool = K::SYZYGY;
    const SETTLES: bool = K::SYZYGY;
    const TABLEBASE_WINS: bool = K::SYZYGY;

    fn state(shared: Self::Shared<'_>) -> Guided<'_, K> {
        let evaluations = shared
            .evaluations
            .or_else(|| shared.network.map(|_| Arc::new(EvalCache::new())));
        Guided {
            network: shared.network,
            proof: shared.proof,
            tablebase: shared.tablebase,
            frames: Frames::with_cache(evaluations),
            shortening: false,
            steps: GuideSteps::default(),
            root_eval: None,
            active: false,
        }
    }

    fn shared<'a>(state: &Self::State<'a>) -> Self::Shared<'a> {
        NetworkedShared {
            network: if state.shortening {
                None
            } else {
                state.network
            },
            proof: state.proof,
            tablebase: state.tablebase,
            evaluations: if state.shortening {
                None
            } else {
                state.frames.shared_cache()
            },
        }
    }

    fn clear(state: &mut Self::State<'_>) {
        state.frames.reset();
        state.steps.clear();
        state.root_eval = None;
        state.active = false;
    }

    #[inline(always)]
    fn active(state: &Self::State<'_>) -> bool {
        state.active
    }

    #[inline(always)]
    fn starts(_state: &mut Self::State<'_>, after: &Position<K>, start: Start) -> Started {
        if !K::SYZYGY {
            return Started::Open(start.numbers);
        }
        let attacker = if start.attacking {
            after.turn()
        } else {
            !after.turn()
        };
        if let Some((proof_f, disproof_f)) = bare_king_factors(after, attacker, start.seed) {
            let proof = ((start.numbers.proof as f32 * proof_f).round() as u32).clamp(1, 1 << 24);
            let disproof =
                ((start.numbers.disproof as f32 * disproof_f).round() as u32).clamp(1, 1 << 24);
            return Started::Open(super::Numbers { proof, disproof });
        }
        let flights = start
            .king_flights
            .unwrap_or_else(|| after.king_flights(!attacker))
            .min(7);
        let proof = start
            .numbers
            .proof
            .saturating_mul(1 + 2 * flights)
            .clamp(1, 1 << 24);
        let disproof = start
            .numbers
            .disproof
            .saturating_mul(1 + 2 * (7 - flights))
            .clamp(1, 1 << 24);
        Started::Open(super::Numbers { proof, disproof })
    }

    #[inline(always)]
    fn set_shortening(state: &mut Self::State<'_>, active: bool) {
        state.shortening = active;
        if !active {
            state.frames.reset();
            state.steps.clear();
            state.root_eval = None;
        }
    }

    #[inline(always)]
    fn groups(search: &Dfpn<'_, R>, pos: &Position<K>) -> bool {
        let pieces = pos.occupied().count() as u32;
        if K::SYZYGY
            && !search.exact
            && let Some(tb) = search.var.aid.tablebase
            && pieces <= tb.max_pieces() as u32 + 1
        {
            return false;
        }
        K::MIN_ENDGAME_PIECES == 0 || pieces >= K::MIN_ENDGAME_PIECES
    }

    #[inline(always)]
    fn last_keeps(search: &Dfpn<'_, R>, pos: &Position<K>, m: Move) -> bool {
        // A non-checking capture can enter the tables. Even a quiet move
        // can force every reply to reset the clock in a covered ending.
        K::SYZYGY
            && !search.exact
            && search.var.aid.tablebase.is_some_and(|tb| {
                let pieces = pos.pieces() - u32::from(pos.is_capture(m));
                tb.has_piece_count(pieces) || tb.has_piece_count(pieces.saturating_sub(1))
            })
    }

    #[cold]
    #[inline(never)]
    fn tablebase_win(
        search: &mut Dfpn<'_, R>,
        after: &Position<K>,
        hash: u64,
        attacking: bool,
    ) -> bool {
        if !K::SYZYGY || after.has_castling() {
            return false;
        }
        let Some(tb) = search.var.aid.tablebase else {
            return false;
        };
        let pieces = after.pieces();
        if !tb.has_piece_count(pieces) {
            return false;
        }
        if tb.has_piece_count(pieces.saturating_sub(1))
            && !tb.has_material_key(after.material_key())
        {
            return false;
        }
        // `Play::after` leaves the squares out, and the probe plays captures on them.
        let Some(wdl) = tb.probe_wdl_cached(&after.with_squares(), hash, false) else {
            return false;
        };
        if wdl_wins(wdl, attacking) {
            search.add_proof(hash, Proof::TABLEBASE);
            true
        } else {
            false
        }
    }

    #[inline(always)]
    fn settle(
        search: &mut Dfpn<'_, R>,
        pos: &Position<K>,
        hash: u64,
        attacking: bool,
        remaining: u32,
        level: usize,
    ) -> Option<Value> {
        if !K::SYZYGY {
            return None;
        }
        let tb = search.var.aid.tablebase?;
        if !tb.has_piece_count(pos.pieces()) || pos.has_castling() {
            return None;
        }
        settle_syzygy(search, pos, hash, attacking, remaining, level)
    }

    #[inline(always)]
    fn expands(state: &mut Self::State<'_>, pos: &Position<K>, level: usize, remaining: u32) {
        if level == 0 {
            let unbounded_chess = R::NAME == crate::variant::Chess::NAME && remaining == u32::MAX;
            let least = if unbounded_chess {
                GUIDED_FROM
            } else {
                K::MIN_ENDGAME_PIECES
            };
            state.root_eval = None;
            state.active = state.network.is_some() && !state.shortening && pos.pieces() >= least;
        }
        if state.active {
            state.frames.enter(level);
            state.steps.enter(level);
        }
    }

    #[inline(always)]
    fn defer(state: &mut Self::State<'_>, pos: &Position<K>, level: usize) {
        if state.active {
            state.frames.defer(level, pos);
            state.steps.defer(level);
        }
    }

    /// In-check and single-move positions inherit their parent's band.
    /// Bare-king endings without attacker pawns get geometry in `starts`
    /// alone. A chess model may correct the proof even on an inherited band.
    #[inline]
    fn step(
        search: &mut Dfpn<'_, R>,
        pos: &Position<K>,
        attacking: bool,
        children: &[Child],
        held: u32,
    ) -> Option<GuideStep> {
        if !search.var.aid.active {
            return None;
        }
        let bare = K::SYZYGY
            && pos.by_color(!search.attacker).count() == 1
            && (pos.by_color(search.attacker) & pos.by_role(shakmaty::Role::Pawn)).is_empty();
        if bare {
            return None;
        }
        let network = search.var.aid.network?;
        let level = search.path.len();
        let inherit = level > 0
            && (pos.is_check()
                || (held == 0 && children.len() <= 1)
                || (K::MIN_ENDGAME_PIECES > 0
                    && (pos.occupied().count() as u32) < K::MIN_ENDGAME_PIECES));
        let inherited = if inherit {
            search.var.aid.steps.inherit(level)
        } else {
            None
        };
        if K::SYZYGY
            && let Some(model) = search.var.aid.proof
            && model.shares[usize::from(!attacking)] > 0.0
            && (model.include_forced || inherited.is_none())
        {
            return Some(proof_step(
                search, network, model, pos, attacking, inherited,
            ));
        }
        if let Some(inherited) = inherited {
            search.var.aid.frames.defer(level, pos);
            return Some(inherited);
        }
        let step = band(search, network, pos, attacking);
        search.var.aid.steps.record(level, step);
        Some(step)
    }
}

#[inline(never)]
fn settle_syzygy<K: Evaluated, R: Rules<Board = Position<K>, Aid = Networked<K>>>(
    search: &mut Dfpn<'_, R>,
    pos: &Position<K>,
    hash: u64,
    attacking: bool,
    remaining: u32,
    level: usize,
) -> Option<Value> {
    let tb = search.var.aid.tablebase?;
    let pieces = pos.pieces();
    if tb.has_piece_count(pieces.saturating_sub(1)) && !tb.has_material_key(pos.material_key()) {
        return None;
    }
    let wdl = tb.probe_wdl_cached(pos, hash, false)?;
    if !wdl_wins(wdl, attacking) {
        return Some(Value::DRAWN);
    }
    let counter = pos.halfmoves();
    if !search.exact && counter == 0 {
        search.add_proof(hash, Proof::TABLEBASE);
        return Some(Value::WON);
    }
    if !tb.has_dtz() {
        return None;
    }
    let bounded = search.most.is_some();
    match tb.refutation_cached(
        pos,
        hash,
        wdl,
        attacking,
        counter,
        bounded.then_some(remaining),
        search.tablebase_wins(),
    ) {
        Refutation::Always => return Some(Value::DRAWN),
        Refutation::Fifty => return Some(Value::DRAWN_FIFTY),
        Refutation::None => {}
    }
    let auto_interior = pieces <= 4 && pos.by_color(!search.attacker).count() <= 1;
    let want_playout = search.exact
        && !bounded
        && pieces <= tb.max_dtz_pieces()
        && search.playout_pieces.is_none_or(|cap| pieces <= cap)
        && (level == 0 || auto_interior || search.playout_pieces.is_some());
    if want_playout
        && tb.can_playout_dtz(pos, hash, wdl, attacking, counter)
        && search.playout_dtz(pos, attacking, tb, level).is_some()
    {
        return Some(Value::WON);
    }
    None
}

/// Geometric mating-net guide for bare-king chess endings without attacker
/// pawns (`KBNvK`, `KBBvK`, `KRvK`, `KQvK`): drives the defender's king toward
/// a mating corner (bishop-color corners in `KBNvK`) and closes the attacker's
/// king in.
#[inline]
fn bare_king_factors<K: Evaluated>(
    pos: &Position<K>,
    attacker: shakmaty::Color,
    seed: u64,
) -> Option<(f32, f32)> {
    use shakmaty::{Bitboard, Role};

    let def = pos.by_color(!attacker);
    if def.count() != 1 {
        return None;
    }
    let att = pos.by_color(attacker);
    if (att & pos.by_role(Role::Pawn)).any() {
        return None;
    }
    let dk = def.first()?;
    let ak = (att & pos.by_role(Role::King)).first()?;
    let (df, dr) = (dk.file() as i32, dk.rank() as i32);
    let (af, ar) = (ak.file() as i32, ak.rank() as i32);
    let king_dist = (af - df).abs().max((ar - dr).abs()) as f32;
    let edge_dist = (df.min(7 - df) + dr.min(7 - dr)) as f32;
    let heavy = att & (pos.by_role(Role::Queen) | pos.by_role(Role::Rook));
    let bishops = att & pos.by_role(Role::Bishop);
    let light = (bishops & Bitboard::LIGHT_SQUARES).any();
    let dark = (bishops & Bitboard::DARK_SQUARES).any();
    let (proof, disproof) = if heavy.is_empty() && (light ^ dark) {
        // KBNvK (or single-shade bishops + knights): drive defender's king to
        // a corner matching the bishop's color (a8/h1 light, a1/h8 dark) while
        // closing attacker's king and knight in.
        let corner = if light {
            df.max(7 - dr).min((7 - df).max(dr))
        } else {
            df.max(dr).min((7 - df).max(7 - dr))
        } as f32;
        let knight_dist = (att & pos.by_role(Role::Knight)).first().map_or(0.0, |kn| {
            let kf = (kn.file() as i32 - df).abs();
            let kr = (kn.rank() as i32 - dr).abs();
            (kf.max(kr) as f32 - 2.0).max(0.0)
        });
        let exponent = 0.55 * corner
            + 0.20 * edge_dist
            + 0.20 * (king_dist - 2.0).max(0.0)
            + 0.12 * knight_dist;
        let proof = exponent.exp().clamp(1.0, 1024.0);
        let disproof = (1.0 + 3.0 * (2.0 - (corner / 3.5).min(2.0))).max(1.0);
        (proof, disproof)
    } else if heavy.is_empty() {
        // KBBvK (or minor pieces only): mate requires a corner.
        let exponent = 0.30 * edge_dist + 0.15 * (king_dist - 2.0).max(0.0);
        let proof = exponent.exp().clamp(1.0, 24.0);
        let disproof = (1.0 + 2.5 * (2.0 - (edge_dist / 3.0).min(2.0))).max(1.0);
        (proof, disproof)
    } else {
        // KRvK / KQvK / KRRvK: mate succeeds on any board edge.
        let nearest_edge = df.min(7 - df).min(dr.min(7 - dr)) as f32;
        let exponent = 0.35 * nearest_edge + 0.15 * (king_dist - 2.0).max(0.0);
        let proof = exponent.exp().clamp(1.0, 16.0);
        let disproof = (1.0 + 2.5 * (2.0 - (nearest_edge / 1.5).min(2.0))).max(1.0);
        (proof, disproof)
    };
    let jitter = if seed == 0 {
        1.0
    } else {
        1.0 + 0.02 * super::guide::seed_unit(pos.key(), seed)
    };
    Some(((proof * jitter).max(1.0), (disproof / jitter).max(1.0)))
}

/// The prediction belongs to this node. Only a playing band can be
/// inherited. Both evaluations share the first layer.
fn proof_step<K: Evaluated, R: Rules<Board = Position<K>, Aid = Networked<K>>>(
    search: &mut Dfpn<'_, R>,
    network: &Network<K::Net>,
    model: &ProofModel,
    pos: &Position<K>,
    attacking: bool,
    inherited: Option<GuideStep>,
) -> GuideStep {
    let level = search.path.len();
    // The cache also holds plain network evaluations (a deferred root).
    // Distinguish both sides and whether the playing value was needed.
    let kind = 1 + u64::from(attacking) + 2 * u64::from(inherited.is_some());
    let key = pos.key() ^ kind.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let (value, playing) = search.var.aid.frames.value_with(
        network,
        Some((&model.layers, !attacking)),
        level,
        pos,
        key,
        |layer, frame| {
            if inherited.is_some() {
                0
            } else {
                network.output_at(layer, frame, pos) as u32
            }
        },
    );
    let step = inherited.unwrap_or_else(|| {
        let step = band_of(search, network, pos, attacking, Some(playing as i32));
        search.var.aid.steps.record(level, step);
        step
    });
    let GuideStep::Gentle(band) = step else {
        unreachable!("chess uses gentle scaling")
    };
    let log = ProofModel::log_proof(value, attacking);
    GuideStep::Proof {
        log,
        share: model.shares[usize::from(!attacking)],
        band,
    }
}

/// Maps the network's evaluation, centred on the root's evaluation, smoothly
/// into `[0, 2]` via a logistic curve (`SPREAD`), perturbed by `search.seed`
/// when non-zero. A function of its own, out of `score`: a call beside an
/// evaluation.
#[inline(never)]
fn band<K: Evaluated, R: Rules<Board = Position<K>, Aid = Networked<K>>>(
    search: &mut Dfpn<'_, R>,
    network: &Network<K::Net>,
    pos: &Position<K>,
    attacking: bool,
) -> GuideStep {
    band_of(search, network, pos, attacking, None)
}

fn band_of<K: Evaluated, R: Rules<Board = Position<K>, Aid = Networked<K>>>(
    search: &mut Dfpn<'_, R>,
    network: &Network<K::Net>,
    pos: &Position<K>,
    attacking: bool,
    playing: Option<i32>,
) -> GuideStep {
    let level = search.path.len();
    if level > 0
        && search.var.aid.root_eval.is_none()
        && let Some(root_pos) = search.var.aid.frames.root_deferred()
    {
        let root_val = search.var.aid.frames.value(network, 0, &root_pos);
        let root_val = if root_pos.turn() == search.attacker {
            root_val
        } else {
            -root_val
        };
        search.var.aid.root_eval = Some(root_val);
    }
    let value = playing.unwrap_or_else(|| search.var.aid.frames.value(network, level, pos));
    let value = if attacking { value } else { -value };
    if level == 0 {
        search.var.aid.root_eval = Some(value);
    }
    let root_eval = search.var.aid.root_eval.unwrap_or(0);
    let adjusted = value - root_eval;
    let spread = if K::SYZYGY { CHESS_SPREAD } else { SPREAD };
    let step = perturb_band(
        pos.key(),
        search.seed,
        2.0 / (1.0 + (-(adjusted as f32) / spread).exp()),
    );
    if K::SYZYGY {
        GuideStep::Gentle(step)
    } else {
        GuideStep::Band(step)
    }
}

#[cfg(test)]
mod tests {
    use shakmaty::{Color, FromSetup};

    use super::super::Dfpn;
    use crate::chess::{Networks, parse_fen_as};
    use crate::nnue::{self, Evaluated};
    use crate::variant;

    /// A game's search with its network finds, within the moves given for
    /// each position, the wins the plain search finds, through other nodes,
    /// on one thread and on two; a non-zero seed perturbs the guided path
    /// without changing what is won; and in a build that asserts, each first
    /// layer it carried down its line is the position's own (`Frames::value`).
    fn guides<G: Networks>(positions: &[(u32, &str)])
    where
        G::Pos: FromSetup,
    {
        let network = nnue::tests::whole::<<G::Kind as Evaluated>::Net>();
        let mut guides = false;
        let mut seeded = false;
        for &(most, fen) in positions {
            let root: G::Pos = parse_fen_as(fen, G::CHESS960).unwrap();
            let make = |threads| {
                let mut search = Dfpn::<G>::for_rules(Color::White, (16, 8), threads).unwrap();
                search.set_bound(Some(most));
                search
            };
            let mut plain = make(1);
            let found = plain.solve(&root).is_some();
            for threads in [1, 2] {
                let mut guided = make(threads);
                guided.aid().set_network(network);
                assert_eq!(guided.solve(&root).is_some(), found, "{fen} {threads}");
                if threads == 1 {
                    guides |= guided.nodes != plain.nodes;
                    let mut with_seed = make(1);
                    with_seed.aid().set_network(network);
                    with_seed.set_seed(1);
                    assert_eq!(with_seed.solve(&root).is_some(), found, "{fen} seed=1");
                    seeded |= with_seed.nodes != guided.nodes;
                }
            }
        }
        assert!(guides);
        assert!(seeded, "seed=1 left guided search unchanged");
    }

    #[test]
    fn a_network_guides_chess_without_changing_what_is_won() {
        guides::<variant::Chess>(&[
            (4, "8/8/8/3k4/8/8/8/R3K3 w - - 0 1"),
            (4, "r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1"),
            (4, "kbK5/pp6/1P6/8/8/8/8/R7 w - - 0 1"),
            (3, "2r3k1/5ppp/8/8/3N4/8/5PPP/3RR1K1 w - - 0 1"),
        ]);
    }

    #[test]
    fn checks_and_forced_moves_can_correct_the_inherited_band() {
        use super::{Aid, GuideStep, Networked, Position, ProofModel, Taught};
        use crate::chess::position::Standard;
        type Chess = variant::Chess;
        type Guide = Networked<Standard>;
        let net = nnue::tests::whole::<Standard>();
        let (places, bytes) = nnue::tests::taught();
        let model = ProofModel {
            layers: Taught::new(places, &bytes).unwrap(),
            shares: [0.25; 2],
            include_forced: true,
        };
        let root: Position<Standard> =
            Position::of(&parse_fen_as("6k1/5pp1/8/8/8/8/5PPP/R5K1 w - - 0 1", false).unwrap());
        let mut search = Dfpn::<Chess>::for_rules(Color::White, (2, 2), 1).unwrap();
        search.aid().set_guide(net, Some(&model));
        <Guide as Aid<Chess>>::expands(search.aid(), &root, 0, u32::MAX);
        let step = <Guide as Aid<Chess>>::step(&mut search, &root, true, &[], 1);
        assert!(matches!(step, Some(GuideStep::Proof { band: 1.0, .. })));
        search.path.push(root.key());
        for (to, held) in [(shakmaty::Square::A8, 1), (shakmaty::Square::A2, 0)] {
            let child = root.play(crate::board::Move::normal(shakmaty::Square::A1, to));
            assert_eq!(child.is_check(), held == 1);
            <Guide as Aid<Chess>>::expands(search.aid(), &child, 1, u32::MAX);
            // A check with no need for the single-move rule, then the
            // single-move rule alone. Neither inherits a proof number.
            for attacking in [false, true, false] {
                let step = <Guide as Aid<Chess>>::step(&mut search, &child, attacking, &[], held);
                let Some(GuideStep::Proof { log, share, band }) = step else {
                    panic!()
                };
                let value = model.layers.evaluate(net, &child, !attacking);
                assert_eq!(log, ProofModel::log_proof(value, attacking));
                assert_eq!(share, 0.25);
                assert_eq!(band, 1.0);
            }
        }
        let helper = search.beside().unwrap();
        assert!(helper.aid_kept().proof.is_some());
        search.aid().set_network(net);
        assert!(search.aid_kept().proof.is_none());
    }

    #[test]
    fn chess_can_skip_a_role_inherited_bands_and_bare_kings() {
        use super::{Aid, GuideStep, Networked, Position, ProofModel, Taught};
        use crate::chess::position::Standard;
        type Chess = variant::Chess;
        type Guide = Networked<Standard>;
        let net = nnue::tests::whole::<Standard>();
        let (places, bytes) = nnue::tests::taught();
        let model = ProofModel {
            layers: Taught::new(places, &bytes).unwrap(),
            shares: [0.0, 0.25],
            include_forced: false,
        };
        let board = |fen| Position::<Standard>::of(&parse_fen_as(fen, false).unwrap());
        let root = board("6k1/5pp1/8/8/8/8/5PPP/R5K1 w - - 0 1");
        let mut search = Dfpn::<Chess>::for_rules(Color::White, (2, 2), 1).unwrap();
        search.aid().set_guide(net, Some(&model));
        <Guide as Aid<Chess>>::expands(search.aid(), &root, 0, u32::MAX);
        let root_step = <Guide as Aid<Chess>>::step(&mut search, &root, true, &[], 1);
        assert!(matches!(root_step, Some(GuideStep::Gentle(1.0))));
        search.path.push(root.key());
        for (to, held, correct) in [
            (shakmaty::Square::A8, 1, false), // check
            (shakmaty::Square::A2, 0, false), // no other move
            (shakmaty::Square::A2, 1, true),
        ] {
            let child = root.play(crate::board::Move::normal(shakmaty::Square::A1, to));
            <Guide as Aid<Chess>>::expands(search.aid(), &child, 1, u32::MAX);
            let step = <Guide as Aid<Chess>>::step(&mut search, &child, false, &[], held);
            if correct {
                assert!(matches!(step, Some(GuideStep::Proof { .. })));
            } else {
                assert!(matches!(step, Some(GuideStep::Gentle(1.0))));
            }
        }
        let bare = board("6k1/8/8/8/8/8/8/R5K1 b - - 0 1");
        <Guide as Aid<Chess>>::expands(search.aid(), &bare, 1, u32::MAX);
        assert!(<Guide as Aid<Chess>>::step(&mut search, &bare, false, &[], 1).is_none());
    }

    #[test]
    fn chess_without_a_bound_uses_its_network_from_eight_pieces() {
        let network = nnue::tests::whole::<crate::chess::position::Standard>();
        let mut search = Dfpn::<variant::Chess>::for_rules(Color::White, (2, 2), 1).unwrap();
        search.aid().set_network(network);
        for (fen, bound, guided) in [
            ("4k2r/5pp1/8/8/8/8/5PP1/4K2R w - - 0 1", None, true),
            ("4k2r/5p2/8/8/8/8/5PP1/4K2R w - - 0 1", None, false),
            ("4k2r/5p2/8/8/8/8/5PP1/4K2R w - - 0 1", Some(4), true),
            ("4k3/5p2/8/8/8/8/5PP1/4K2R w - - 0 1", Some(4), false),
            ("4k2r/5pp1/8/8/8/8/5PP1/4K2R b - - 0 1", None, true),
        ] {
            let root = parse_fen_as(fen, false).unwrap();
            search.clear();
            search.set_bound(bound);
            search.set_limit(search.nodes + 64);
            search.solve(&root);
            assert_eq!(search.aid_kept().root_eval.is_some(), guided, "{fen}");
        }
    }

    #[test]
    fn chess960_corrects_proofs_with_the_chess_model() {
        use super::{Aid, GuideStep, Networked, Position, ProofModel, Taught};
        use crate::chess::position::{Chess960, Standard};
        type Game = variant::Chess960;
        type Guide = Networked<Chess960>;
        let network = nnue::tests::whole::<Standard>();
        let (places, bytes) = nnue::tests::taught();
        let model = ProofModel {
            layers: Taught::new(places, &bytes).unwrap(),
            shares: [0.25; 2],
            include_forced: false,
        };
        let root: Position<Chess960> =
            Position::of(&parse_fen_as("2rkr3/2p1p3/8/8/8/8/8/RK6 w A - 0 1", true).unwrap());
        let mut search = Dfpn::<Game>::for_rules(Color::White, (2, 2), 1).unwrap();
        search.aid().set_guide(network, Some(&model));
        <Guide as Aid<Game>>::expands(search.aid(), &root, 0, u32::MAX);
        let step = <Guide as Aid<Game>>::step(&mut search, &root, true, &[], 1);
        assert!(matches!(step, Some(GuideStep::Proof { share: 0.25, .. })));
    }

    #[test]
    fn chess960_keeps_its_guide_at_seven_pieces() {
        let network = nnue::tests::whole::<crate::chess::position::Standard>();
        let root = parse_fen_as("4k2r/5p2/8/8/8/8/5PP1/4K2R w - - 0 1", true).unwrap();
        let mut search = Dfpn::<variant::Chess960>::for_rules(Color::White, (2, 2), 1).unwrap();
        search.aid().set_network(network);
        search.set_limit(64);
        search.solve(&root);
        assert!(search.aid_kept().root_eval.is_some());
    }

    #[test]
    fn a_network_guides_chess960_sharing_chess_network() {
        guides::<variant::Chess960>(&[
            (4, "2rkr3/2p1p3/8/8/8/8/8/RK6 w A - 0 1"),
            (4, "r5rk/5p1p/5R2/4B3/8/8/7P/1K1R4 w D - 0 1"),
            (4, "1r3kr1/5p1p/8/8/8/8/5P1P/1R3KR1 w GBgb - 0 1"),
        ]);
    }

    #[test]
    fn a_network_guides_three_check_without_changing_what_is_won() {
        guides::<variant::ThreeCheck>(&[
            (4, "8/8/8/3k4/8/8/8/R3K3 w - - 3+3 0 1"),
            (
                4,
                "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 1+3 4 4",
            ),
            (4, "4k3/8/8/8/8/8/8/R3K2R w KQ - 2+3 0 1"),
            (4, "6k1/5ppp/8/8/8/8/5PPP/3RR1K1 w - - 2+3 0 1"),
        ]);
    }

    #[test]
    fn a_network_guides_crazyhouse_without_changing_what_is_won() {
        guides::<variant::Crazyhouse>(&[
            (4, "6k1/5ppp/8/8/8/8/8/4K3[QR] w - - 0 1"),
            (3, "r5rk/5p1p/5R2/4B3/8/8/7P/7K[Nn] w - - 0 1"),
            (
                3,
                "r4rk1/ppp2ppp/8/8/8/8/PPP2PPP/R4RK1[QRNNBPqrbbnp] w - - 0 20",
            ),
        ]);
    }

    #[test]
    fn shorten_runs_unguided_and_resumes_guidance() {
        let network = nnue::tests::whole::<crate::chess::position::Standard>();
        let root: shakmaty::Chess =
            parse_fen_as("r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1", false).unwrap();
        let mut search = Dfpn::<variant::Chess>::for_rules(Color::White, (16, 8), 1).unwrap();
        search.aid().set_network(network);
        search.set_bound(Some(4));
        let first = search.solve(&root).expect("forced mate");
        let short = search.shorten(&root, first, search.nodes, |_, _| {});
        assert!(short.shortest);
        assert!(short.length <= first);
        // Guidance resumes cleanly for a subsequent solve after shorten().
        search.clear();
        search.set_bound(Some(4));
        assert_eq!(search.solve(&root), Some(short.length));
    }

    #[test]
    fn non_chess_variants_keep_band_scaling() {
        use super::super::guide::GuideStep;
        use crate::chess::Play;

        let chess_net = nnue::tests::whole::<crate::chess::position::Standard>();
        let chess_pos: shakmaty::Chess =
            parse_fen_as("r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1", false).unwrap();
        let mut chess_search = Dfpn::<variant::Chess>::for_rules(Color::White, (16, 8), 1).unwrap();
        let chess_step = super::band(&mut chess_search, chess_net, &Play::of(&chess_pos), true);
        assert!(matches!(chess_step, GuideStep::Gentle(_)));

        let tc_net = nnue::tests::whole::<crate::chess::position::ThreeChecks>();
        let tc_pos: shakmaty::variant::ThreeCheck =
            parse_fen_as("8/8/8/3k4/8/8/8/R3K3 w - - 3+3 0 1", false).unwrap();
        let mut tc_search =
            Dfpn::<variant::ThreeCheck>::for_rules(Color::White, (16, 8), 1).unwrap();
        let tc_board = Play::of(&tc_pos);
        let tc_step = super::band(&mut tc_search, tc_net, &tc_board, true);
        assert!(matches!(tc_step, GuideStep::Band(_)));
        // Verify non-root Three-check uses SPREAD = 350.0, not CHESS_SPREAD.
        tc_search.var.aid.root_eval = Some(tc_search.var.aid.root_eval.unwrap() - 350);
        tc_search.path.push(0);
        let GuideStep::Band(tc_off) = super::band(&mut tc_search, tc_net, &tc_board, true) else {
            panic!("expected Band for Three-check");
        };
        let expected = 2.0 / (1.0 + (-1.0f32).exp());
        assert!(
            (tc_off - expected).abs() < 1e-4,
            "Three-check spread drifted: {tc_off} vs {expected}"
        );
        tc_search.path.pop();
        tc_search.clear();
        tc_search.aid().set_network(tc_net);
        tc_search.set_limit(512);
        assert_eq!(tc_search.solve(&tc_pos), Some(3));

        let zh_net = nnue::tests::whole::<crate::chess::position::Crazy>();
        let zh_pos: shakmaty::variant::Crazyhouse = parse_fen_as(
            "r4rk1/ppp2ppp/8/8/8/8/PPP2PPP/R4RK1[QRNNBPqrbbnp] w - - 0 20",
            false,
        )
        .unwrap();
        let mut zh_search =
            Dfpn::<variant::Crazyhouse>::for_rules(Color::White, (16, 8), 1).unwrap();
        let zh_board = Play::of(&zh_pos);
        let zh_step = super::band(&mut zh_search, zh_net, &zh_board, true);
        assert!(matches!(zh_step, GuideStep::Band(_)));
        zh_search.var.aid.root_eval = Some(zh_search.var.aid.root_eval.unwrap() - 350);
        zh_search.path.push(0);
        let GuideStep::Band(zh_off) = super::band(&mut zh_search, zh_net, &zh_board, true) else {
            panic!("expected Band for Crazyhouse");
        };
        assert!(
            (zh_off - expected).abs() < 1e-4,
            "Crazyhouse spread drifted: {zh_off} vs {expected}"
        );
        zh_search.path.pop();
        zh_search.clear();
        zh_search.aid().set_network(zh_net);
        zh_search.set_limit(2048);
        assert!(zh_search.solve(&zh_pos).is_some());
    }

    /// Switching to a different network must drop `RefreshCache` so king-move
    /// refreshes cannot leak the previous network's weights into the main
    /// thread or into helper threads via the shared `EvalCache`.
    #[test]
    fn switching_networks_clears_refresh_cache_for_main_and_helpers() {
        use super::{Frames, Position};
        use crate::chess::Play;
        use crate::chess::position::Standard;

        let first = nnue::tests::whole::<Standard>();
        let file = nnue::tests::file_of::<Standard>();
        let mut second = nnue::Network::<Standard>::from_bytes(&file).unwrap();
        second.shift_biases(16);

        let root_pos: shakmaty::Chess =
            parse_fen_as("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", false).unwrap();
        let after_kd2: shakmaty::Chess =
            parse_fen_as("4k3/8/8/8/8/8/3KP3/8 b - - 1 1", false).unwrap();
        let root_board: Position<Standard> = Play::of(&root_pos);
        let child_board: Position<Standard> = Play::of(&after_kd2);

        let first_expected = first.evaluate(&child_board);
        let second_expected = second.evaluate(&child_board);
        assert_ne!(first_expected, second_expected);

        let mut search = Dfpn::<variant::Chess>::for_rules(Color::White, (16, 8), 1).unwrap();
        search.aid().set_network(first);
        search.aid().frames.enter(0);
        let _ = search.aid().frames.value(first, 0, &root_board);
        search.aid().frames.enter(1);
        assert_eq!(
            search.aid().frames.value(first, 1, &child_board),
            first_expected
        );

        search.aid().set_network(&second);
        search.aid().frames.enter(0);
        let _ = search.aid().frames.value(&second, 0, &root_board);
        search.aid().frames.enter(1);
        let main_val = search.aid().frames.value(&second, 1, &child_board);
        assert_eq!(main_val, second_expected);

        let mut helper = Frames::<Standard>::with_cache(search.aid().frames.shared_cache());
        helper.enter(0);
        assert_eq!(helper.value(&second, 0, &child_board), second_expected);
    }
}
