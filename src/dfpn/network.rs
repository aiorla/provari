//! A game's network in its search (`nnue`). The first layers along a
//! thread's line, each computed from its parent's as the search goes down,
//! are every game's alike (`Frames`): Atomic's guide reads them, with its
//! model and its grading of moves (`dfpn::atomic`), and so does the guide of
//! a game that has its network and nothing more (`Networked`: chess,
//! Chess960, Three-check and Crazyhouse), mapping its evaluation smoothly into
//! EF-PN's `[0, 2]` band.

use std::marker::PhantomData;

use shakmaty::Chess;

use super::guide::{GuideStep, perturb_band};
use super::{Child, Dfpn, Value};
use crate::board::Move;
use crate::chess::position::Position;
use crate::chess::{Aid, Rules};
use crate::nnue::{Accumulator, Evaluated, Network, RefreshCache, Transformed, WHOLE};
use crate::proofs::Proof;
use crate::tablebase::{Refutation, Syzygy, dtz_wins_within_fifty, wdl_wins};

/// Sigmoid scale (in varifish's units, 208 per pawn) mapping a network
/// evaluation smoothly onto EF-PN's `[0, 2]` step range.
const SPREAD: f32 = 350.0;

/// Entries in a thread's direct-mapped network evaluation cache (262,144 × 16 B
/// = 4 MB natively, 32,768 × 16 B = 512 KB in WebAssembly), allocated lazily
/// only when a network is active.
#[cfg(not(target_arch = "wasm32"))]
const EVAL_SLOTS: usize = 1 << 18;
#[cfg(target_arch = "wasm32")]
const EVAL_SLOTS: usize = 1 << 15;
const EVAL_MASK: usize = EVAL_SLOTS - 1;

#[derive(Clone, Copy, Default)]
struct EvalEntry {
    key: u64,
    eval: i32,
    extra: u32,
}

/// What a thread keeps of a network whose first layer has H values a side.
/// Stored in structure-of-arrays layout so per-ply invalidation touches a
/// single L1 cache line (`computed`) rather than striding across accumulators.
pub struct Frames<K: Evaluated, const H: usize> {
    /// The first layer at each depth of the line, updated lazily ply-by-ply
    /// from the deepest computed ancestor when a position needs evaluation.
    line: Vec<Accumulator<H>>,
    /// Whether `line[level]` holds the current position at `level` on the
    /// active search path.
    computed: Vec<bool>,
    /// Deferred positions at levels whose evaluation was skipped or served from
    /// `evals`, so deeper misses can materialize them one ply at a time.
    deferred: Vec<Option<Position<K>>>,
    /// The first layer at each king square, for the network's refreshes.
    cache: Option<RefreshCache<H>>,
    /// Per-thread direct-mapped cache of `(eval, extra)` keyed by position hash,
    /// avoiding repeated network evaluations on df-pn re-expansions and
    /// transpositions.
    evals: Option<Box<[EvalEntry]>>,
    /// The expanded position's first layer as the dense layers and a model
    /// read it, allocated lazily only when a network is active.
    transformed: Option<Box<Transformed>>,
}

impl<K: Evaluated, const H: usize> Default for Frames<K, H> {
    fn default() -> Frames<K, H> {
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

impl<K: Evaluated, const H: usize> Frames<K, H> {
    /// Marks every level uncomputed when starting a fresh search or resuming
    /// after an unguided pass.
    #[inline(always)]
    pub(super) fn reset(&mut self) {
        self.computed.fill(false);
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
    fn materialize_ancestors(&mut self, network: &Network<K::Net, H>, level: usize) {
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
        network: &Network<K::Net, H>,
        level: usize,
        pos: &Position<K>,
    ) -> &Accumulator<H> {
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

    /// Looks up `(eval, extra)` by `key` in the thread-local cache, or computes
    /// and caches it after materializing `line[level]` and `transformed`.
    #[inline(always)]
    pub(super) fn value_with(
        &mut self,
        network: &Network<K::Net, H>,
        level: usize,
        pos: &Position<K>,
        key: u64,
        extra: impl FnOnce(&Transformed) -> u32,
    ) -> (i32, u32) {
        if key != 0
            && let Some(evals) = &self.evals
        {
            let entry = evals[key as usize & EVAL_MASK];
            if entry.key == key {
                self.defer(level, pos);
                debug_assert_eq!(entry.eval, network.evaluate(pos));
                return (entry.eval, entry.extra);
            }
        }
        self.ensure(network, level, pos);
        let frame = &self.line[level];
        let transformed = self.transformed.get_or_insert_with(Box::default);
        network.transform_at(frame, pos, transformed);
        let value = network.output_at(transformed, frame, pos);
        let extra_val = extra(transformed);
        debug_assert_eq!(value, network.evaluate(pos));
        debug_assert!(transformed.values == network.evaluate_layer(pos));
        if key != 0 {
            let evals = self
                .evals
                .get_or_insert_with(|| vec![EvalEntry::default(); EVAL_SLOTS].into_boxed_slice());
            evals[key as usize & EVAL_MASK] = EvalEntry {
                key,
                eval: value,
                extra: extra_val,
            };
        }
        (value, extra_val)
    }

    /// The network's evaluation for the side to move of the position the
    /// search expands `level` moves below its root.
    #[inline(always)]
    pub(super) fn value(
        &mut self,
        network: &Network<K::Net, H>,
        level: usize,
        pos: &Position<K>,
    ) -> i32 {
        self.value_with(network, level, pos, pos.key(), |_| 0).0
    }
}

/// The guide of a game by its network alone, one of varifish's own for the
/// game `K::Net`, read whole. None unless a search is given one
/// (`Guided::set_network`), and then the search is the game's plain one, move
/// for move, allocating no frame buffers.
pub struct Networked<K>(PhantomData<K>);

/// Shared network and optional Syzygy tablebases for a `Networked<K>` search.
pub struct NetworkedShared<'a, K: Evaluated> {
    pub network: Option<&'a Network<K::Net, WHOLE>>,
    pub tablebase: Option<&'a Syzygy<Chess>>,
}

impl<K: Evaluated> Clone for NetworkedShared<'_, K> {
    fn clone(&self) -> Self {
        NetworkedShared {
            network: self.network,
            tablebase: self.tablebase,
        }
    }
}

impl<K: Evaluated> Default for NetworkedShared<'_, K> {
    fn default() -> Self {
        NetworkedShared {
            network: None,
            tablebase: None,
        }
    }
}

/// What each thread of such a game's search keeps: the network, optional
/// Syzygy tablebases (chess / Chess960), and its first layers along the line.
pub struct Guided<'a, K: Evaluated> {
    network: Option<&'a Network<K::Net, WHOLE>>,
    tablebase: Option<&'a Syzygy<Chess>>,
    frames: Frames<K, WHOLE>,
    shortening: bool,
    /// Guide step at each ply of the active line, inherited across noisy
    /// in-check and single-move forced positions.
    steps: Vec<Option<GuideStep>>,
    /// Root evaluation from the attacker's perspective, centering the logistic
    /// band so imbalanced roots do not saturate EF-PN's tails.
    root_eval: Option<i32>,
    /// Piece count at the root, gating guidance off on tiny endgames.
    root_pieces: u32,
}

impl<'a, K: Evaluated> Guided<'a, K> {
    /// Has the network guide the searches that follow.
    pub fn set_network(&mut self, network: &'a Network<K::Net, WHOLE>) {
        self.network = Some(network);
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
    type Memo = ();
    const STEPS: bool = true;
    const SETTLES: bool = K::SYZYGY;
    const TABLEBASE_WINS: bool = K::SYZYGY;

    fn state(shared: Self::Shared<'_>) -> Guided<'_, K> {
        Guided {
            network: shared.network,
            tablebase: shared.tablebase,
            frames: Frames::default(),
            shortening: false,
            steps: Vec::new(),
            root_eval: None,
            root_pieces: 0,
        }
    }

    fn shared<'a>(state: &Self::State<'a>) -> Self::Shared<'a> {
        NetworkedShared {
            network: if state.shortening {
                None
            } else {
                state.network
            },
            tablebase: state.tablebase,
        }
    }

    fn clear(state: &mut Self::State<'_>) {
        state.frames.reset();
        state.steps.clear();
        state.root_eval = None;
        state.root_pieces = 0;
    }

    #[inline(always)]
    fn active(state: &Self::State<'_>) -> bool {
        state.network.is_some() && !state.shortening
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
        let Some(wdl) = tb.probe_wdl_cached(after, hash, false) else {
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
    fn expands(state: &mut Self::State<'_>, pos: &Position<K>, level: usize, _: u32) -> bool {
        if state.network.is_some() && !state.shortening {
            state.frames.enter(level);
            if level == 0 {
                state.root_eval = None;
                state.root_pieces = pos.occupied().count() as u32;
            }
            if state.steps.len() <= level {
                state.steps.resize(level + 1, None);
            } else {
                state.steps[level] = None;
            }
        }
        false
    }

    #[inline(always)]
    fn defer(state: &mut Self::State<'_>, pos: &Position<K>, level: usize) {
        if state.network.is_some() && !state.shortening {
            state.frames.defer(level, pos);
            if level > 0 && state.steps.len() > level {
                state.steps[level] = state.steps[level - 1];
            }
        }
    }

    /// The band of the network's evaluation, where the search has one; noisy
    /// in-check and single-move forced positions inherit their parent's step.
    #[inline]
    fn step(
        search: &mut Dfpn<'_, R>,
        pos: &Position<K>,
        attacking: bool,
        children: &[Child],
        held: u32,
    ) -> Option<GuideStep> {
        if search.var.aid.shortening {
            return None;
        }
        let network = search.var.aid.network?;
        if K::MIN_ENDGAME_PIECES > 0 && search.var.aid.root_pieces < K::MIN_ENDGAME_PIECES {
            return None;
        }
        let level = search.path.len();
        let inherit = level > 0
            && (pos.is_check()
                || (held == 0 && children.len() <= 1)
                || (K::MIN_ENDGAME_PIECES > 0
                    && (pos.occupied().count() as u32) < K::MIN_ENDGAME_PIECES));
        if inherit && let Some(inherited) = search.var.aid.steps.get(level - 1).copied().flatten() {
            search.var.aid.frames.defer(level, pos);
            if search.var.aid.steps.len() > level {
                search.var.aid.steps[level] = Some(inherited);
            }
            return Some(inherited);
        }
        let step = band(search, network, pos, attacking);
        if search.var.aid.steps.len() <= level {
            search.var.aid.steps.resize(level + 1, None);
        }
        search.var.aid.steps[level] = Some(step);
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
    if want_playout {
        let can_playout = if counter == 0 {
            true
        } else if let Some((dtz_wdl, _, upper)) = tb.probe_dtz_bounds_cached(pos, hash, Some(wdl)) {
            dtz_wins_within_fifty(dtz_wdl, upper, attacking, counter)
        } else {
            false
        };
        if can_playout && search.playout_dtz(pos, attacking, tb, level).is_some() {
            return Some(Value::WON);
        }
    }
    None
}

/// Maps the network's evaluation, centred on the root's evaluation, smoothly
/// into `[0, 2]` via a logistic curve (`SPREAD`), perturbed by `search.seed`
/// when non-zero. A function of its own, out of `score`: a call beside an
/// evaluation.
#[inline(never)]
fn band<K: Evaluated, R: Rules<Board = Position<K>, Aid = Networked<K>>>(
    search: &mut Dfpn<'_, R>,
    network: &Network<K::Net, WHOLE>,
    pos: &Position<K>,
    attacking: bool,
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
    let value = search.var.aid.frames.value(network, level, pos);
    let value = if attacking { value } else { -value };
    if level == 0 {
        search.var.aid.root_eval = Some(value);
    }
    let root_eval = search.var.aid.root_eval.unwrap_or(0);
    let adjusted = value - root_eval;
    let step = 2.0 / (1.0 + (-(adjusted as f32) / SPREAD).exp());
    GuideStep::Band(perturb_band(pos.key(), search.seed, step))
}

#[cfg(test)]
mod tests {
    use shakmaty::{Color, FromSetup};

    use super::super::Dfpn;
    use crate::chess::{Networks, parse_fen_as};
    use crate::nnue::{self, Evaluated};
    use crate::variant;

    /// A game's search with its network finds, within four moves, the wins
    /// the plain search finds, through other nodes, on one thread and on
    /// two; a non-zero seed perturbs the guided path without changing what is
    /// won; and in a build that asserts, each first layer it carried down its
    /// line is the position's own (`Frames::value`).
    fn guides<G: Networks>(fens: &[&str])
    where
        G::Pos: FromSetup,
    {
        let network = nnue::tests::whole::<<G::Kind as Evaluated>::Net>();
        let mut guides = false;
        let mut seeded = false;
        for fen in fens {
            let root: G::Pos = parse_fen_as(fen, G::CHESS960).unwrap();
            let make = |threads| {
                let mut search = Dfpn::<G>::for_rules(Color::White, (16, 8), threads).unwrap();
                search.set_bound(Some(4));
                search
            };
            let mut plain = make(1);
            let found = plain.solve(&root).is_some();
            for threads in [1, 2] {
                let mut guided = make(threads);
                guided.aid().set_network(&network);
                assert_eq!(guided.solve(&root).is_some(), found, "{fen} {threads}");
                if threads == 1 {
                    guides |= guided.nodes != plain.nodes;
                    let mut with_seed = make(1);
                    with_seed.aid().set_network(&network);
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
            "8/8/8/3k4/8/8/8/R3K3 w - - 0 1",
            "r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1",
            "kbK5/pp6/1P6/8/8/8/8/R7 w - - 0 1",
            "2r3k1/5ppp/8/8/3N4/8/5PPP/3RR1K1 w - - 0 1",
        ]);
    }

    #[test]
    fn a_network_guides_chess960_sharing_chess_network() {
        guides::<variant::Chess960>(&[
            "2rkr3/2p1p3/8/8/8/8/8/RK6 w A - 0 1",
            "r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1",
            "2r3k1/5ppp/8/8/3N4/8/5PPP/3RR1K1 w - - 0 1",
        ]);
    }

    #[test]
    fn a_network_guides_three_check_without_changing_what_is_won() {
        guides::<variant::ThreeCheck>(&[
            "8/8/8/3k4/8/8/8/R3K3 w - - 3+3 0 1",
            "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 1+3 4 4",
            "4k3/8/8/8/8/8/8/R3K2R w KQ - 2+3 0 1",
            "6k1/5ppp/8/8/8/8/5PPP/3RR1K1 w - - 2+3 0 1",
        ]);
    }

    #[test]
    fn a_network_guides_crazyhouse_without_changing_what_is_won() {
        guides::<variant::Crazyhouse>(&[
            "6k1/5ppp/8/8/8/8/8/4K3[QR] w - - 0 1",
            "r5rk/5p1p/5R2/4B3/8/8/7P/7K[Nn] w - - 0 1",
            "r4rk1/ppp2ppp/8/8/8/8/PPP2PPP/R4RK1[QRNNBPqrbbnp] w - - 0 20",
        ]);
    }

    #[test]
    fn shorten_runs_unguided_and_resumes_guidance() {
        let network = nnue::tests::whole::<crate::chess::position::Standard>();
        let root: shakmaty::Chess =
            parse_fen_as("r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1", false).unwrap();
        let mut search = Dfpn::<variant::Chess>::for_rules(Color::White, (16, 8), 1).unwrap();
        search.aid().set_network(&network);
        search.set_bound(Some(4));
        let first = search.solve(&root).expect("forced mate");
        let short = search.shorten(&root, first, |_, _| {});
        assert!(short.shortest);
        assert!(short.length <= first);
        // Guidance resumes cleanly for a subsequent solve after shorten().
        search.clear();
        search.set_bound(Some(4));
        assert_eq!(search.solve(&root), Some(short.length));
    }
}
