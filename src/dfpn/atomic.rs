//! Atomic for the search (`Dfpn`): its board, its tactics, its guidance and
//! its replays, which made the search before it served other variants.
//!
//! Explosions in one move, either way, are settled without a search, and so
//! are checks and double threats after which every defence lets the king be
//! exploded. Forcing attacker moves start cheaper than quiet ones, so they
//! are tried first while the quiet ones stay available: a check starts at its
//! number of evasions that survive, and a threat to explode the king cheaper
//! the more ways it threatens, unless its piece is cheap to blow up, and a
//! plain move whose piece is cheap to blow up starts dearer than the others.
//! Defences unlikely to refute start harder to refute, and ties go to the
//! moves that proved or refuted most so far (the history heuristic). When a
//! defence is proven, its proof is replayed on the other defences (Kawano's
//! simulation), which proves those it also answers. So is a threat: when a
//! defender position not in check is first expanded, a win the attacker would
//! have at once if the defender passed is replayed on every defence, and only
//! those that parry it stay open.
//!
//! Children are scored from their moves' effects; a child position is built
//! only to descend into it. The attacker's plain moves, quiet ones that
//! neither check nor threaten, wait together as one child, the group, scored
//! only when the search first wants one of them (as KomoringHeights delays
//! expansions): most positions never want one. When they are scored, the
//! network evaluates the position after each, and those it likes less than
//! its best few start dearer.
//!
//! Each expanded position is evaluated once, by a hand-crafted evaluation,
//! varifish's network, or a provability model, and its prospects for
//! the attacker, as a step from behind to ahead, scale its new children's
//! starting numbers (EF-PN, Winands and Schadd): lines that look winnable
//! start cheaper to prove and harder to refute.
//!
//! Proofs that come out the same whenever worked out again are not kept: the
//! attacker exploding the king at once, the defender mated, a defence after
//! which every move lets the king be exploded (`recomputed`), and a win that
//! the tables of distances tell (`told`). The proof's writer plays such a win
//! out by the tables (`chess::format`).

use std::collections::{HashMap, HashSet, TryReserveError};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use crate::clock::Instant;

use shakmaty::{Color, variant::Atomic};

use super::atomic_ab::{self, AbScratch, ProbeCache};
use super::chess::dtz_playout_budget;
use super::guide::{
    FINER, GuideStep, model_factors, perturb_band, perturb_model_step, seed_unit, today,
};
use super::learned::Cells;
use super::network::{EvalCache, Frames};
use super::{Child, Dfpn, LAST, Numbers, Store, Value, before, lock, mated, proof_through};
use crate::board::{Atom, Effect, Move, Position};
use crate::chess::position::{Listed, Siege};
use crate::chess::{Aid, Entry, ProbeOutcome, Rules, Take};
use crate::distances::{self, Settled, Tablebases};
use crate::model::{FEATURES, Model};
use crate::moves::{self, Mover};
use crate::nnue::{Accumulator, Network, Transformed};
use crate::proofs::Proof;
use crate::search::{Key, Status, status};
use crate::table::Known;
use crate::tablebase::{Refutation, Tablebase, wdl_wins};
use crate::variant;

/// The starting proof numbers of attacker moves: a check or a threat to
/// explode the king two ways starts at 1, one threat at `THREAT`, and a quiet
/// move at `QUIET`.
const THREAT: u32 = 4;
const QUIET: u32 = 9;
/// A plain move whose piece the defender can blow up without losing
/// material, after Stockfish's ordering, which ranks a quiet move lower when
/// a cheaper piece attacks where it lands.
const HANGING: u32 = 15;
/// When the plain moves' group opens, the network evaluates the position
/// after each, and all but the best `GRADED` start at `UNGRADED` times their
/// number.
const GRADED: usize = 3;
const UNGRADED: u32 = 3;
/// A quiet move's starting number when the provability model was fitted,
/// which its feature of the cheapest child's number keeps as its scale.
const FITTED_QUIET: f32 = 16.0;
/// A threat from a piece the defender can blow up without losing material.
const WEAK_THREAT: u32 = 8;
/// A check starts at its number of evasions that do not lose at once, up to
/// this many.
const EVASIONS: u32 = 8;
/// A defence unlikely to refute starts at this disproof number, so that
/// likelier ones are tried first.
const UNLIKELY: u32 = 2;
/// How many positions a replay of a sibling's proof may visit.
const SIMULATION: u32 = 64;
/// The evaluation that decides a position: five pawns for the network, 500
/// for the hand-crafted evaluation.
const DECISIVE: i32 = 5 * 208;
const HAND_DECISIVE: i32 = 500;

/// What guides the search's starting numbers.
#[derive(Clone, Copy, Default)]
pub enum Guide<'a> {
    #[default]
    None,
    /// The hand-crafted evaluation, cheap.
    Hand,
    /// A network, better but dearer.
    Network(&'a Network),
    /// A provability model, with the network's evaluation among its features
    /// when there is one.
    Model(&'a Model, Option<&'a Network>),
}

impl<'a> Guide<'a> {
    pub(super) fn network(&self) -> Option<&'a Network> {
        match *self {
            Guide::Network(network) | Guide::Model(_, Some(network)) => Some(network),
            _ => None,
        }
    }

    /// Whether the network grades the plain moves, as a model may say it
    /// does not.
    fn grades(&self) -> bool {
        match *self {
            Guide::Network(_) => true,
            Guide::Model(model, Some(_)) => model.grades(),
            _ => false,
        }
    }
}

/// What every thread of an Atomic search shares: the optional tablebases,
/// guide, shared evaluation cache, and optional AB probe weight cache.
#[derive(Clone, Default)]
pub struct Shared<'a> {
    tablebase: Option<&'a Tablebase>,
    distances: Option<Tablebases<Atom>>,
    guide: Guide<'a>,
    evaluations: Option<Arc<EvalCache>>,
    probes: Option<Arc<ProbeCache>>,
}

/// What each thread of an Atomic search keeps: the guide and the tables it
/// reads, the network's layers along its line and its scratch.
pub struct State<'a> {
    pub(super) tablebase: Option<&'a Tablebase>,
    /// The tables of distances to a win, and how many positions they settled.
    distances: Option<Tablebases<Atom>>,
    pub hits: u64,
    pub(super) guide: Guide<'a>,
    /// The network's first layers along the line, and the expanded
    /// position's as the dense layers and the model read it.
    pub(super) frames: Frames<Atom>,
    /// A plain move's first layer while the moves are graded.
    scratch_frame: Box<Accumulator>,
    scratch_transformed: Box<Transformed>,
    /// The line of a replay (`simulate`), kept between replays.
    line: Vec<u64>,
    /// Shared persistent edge-weight cache from embedded AB probes.
    pub(super) probes: Option<Arc<ProbeCache>>,
    /// Lazily allocated per-thread scratch space for embedded AB probes.
    pub(super) ab: Option<Box<AbScratch>>,
}

impl<'a> State<'a> {
    #[cfg(test)]
    pub(crate) fn set_tablebase(&mut self, tablebase: &'a Tablebase) {
        self.tablebase = Some(tablebase);
    }

    /// Settles later searches' positions from tables of distances to a win where
    /// they can (`distances::settle`).
    pub fn set_distances(&mut self, distances: Tablebases<Atom>) {
        self.distances = Some(distances);
    }

    /// Whether the search reads tables of distances to a win.
    pub fn has_distances(&self) -> bool {
        self.distances.is_some()
    }
}

/// Atomic's guide and tablebases, what its search is given beyond its rules,
/// with what each thread keeps of its own techniques.
pub enum Aids {}

impl Aid<variant::Atomic> for Aids {
    type Shared<'a> = Shared<'a>;
    type State<'a> = State<'a>;

    fn state(shared: Self::Shared<'_>) -> State<'_> {
        State {
            tablebase: shared.tablebase,
            distances: shared.distances,
            hits: 0,
            guide: shared.guide,
            frames: Frames::with_cache(shared.evaluations),
            scratch_frame: Box::default(),
            scratch_transformed: Box::default(),
            line: Vec::new(),
            probes: shared.probes,
            ab: None,
        }
    }

    fn shared<'a>(state: &Self::State<'a>) -> Self::Shared<'a> {
        Shared {
            tablebase: state.tablebase,
            distances: state.distances,
            guide: state.guide,
            evaluations: state.frames.shared_cache(),
            probes: state.probes.clone(),
        }
    }

    fn gather<'a>(state: &mut State<'a>, helper: State<'a>) {
        state.hits += helper.hits;
    }

    fn clear(state: &mut Self::State<'_>) {
        if let Some(probes) = &state.probes {
            probes.clear();
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn write_checkpoint(
        state: &Self::State<'_>,
        mut out: &mut dyn std::io::Write,
    ) -> std::io::Result<()> {
        match &state.probes {
            Some(probes) => {
                out.write_all(&[1])?;
                probes.write_entries(&mut out)
            }
            None => out.write_all(&[0]),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn read_checkpoint(
        state: &mut Self::State<'_>,
        mut input: &mut dyn std::io::Read,
    ) -> Result<(), String> {
        let mut tag = [0u8; 1];
        input
            .read_exact(&mut tag)
            .map_err(|error| format!("damaged checkpoint probes: {error}"))?;
        match tag[0] {
            0 => Ok(()),
            1 => ProbeCache::read_entries_into(state.probes.as_deref(), &mut input),
            other => Err(format!("damaged checkpoint probes: unknown tag {other}")),
        }
    }

    fn distance(
        state: &Self::State<'_>,
        pos: &Position,
        by_rule: bool,
    ) -> Option<distances::Entry> {
        state.distances?.entry(pos, by_rule)
    }

    const STEPS: bool = true;
    const SETTLES: bool = true;

    #[inline(always)]
    fn settle(
        search: &mut Dfpn<'_, variant::Atomic>,
        pos: &Position,
        hash: u64,
        attacking: bool,
        remaining: u32,
        level: usize,
    ) -> Option<Value> {
        let State {
            tablebase,
            distances,
            ..
        } = search.var.aid;
        let pieces = pos.pieces();
        let syzygy = tablebase.is_some_and(|tables| tables.has_piece_count(pieces));
        let told = distances.is_some_and(|tables| pieces <= tables.most());
        if !(syzygy || told) || pos.has_castling() {
            return None;
        }
        settle_by_tables(search, pos, hash, attacking, remaining, level)
    }

    #[inline(always)]
    fn active(state: &Self::State<'_>) -> bool {
        !matches!(state.guide, Guide::None)
    }

    #[inline(always)]
    fn expands(state: &mut Self::State<'_>, _: &Position, level: usize, _: u32) {
        if state.guide.network().is_some() {
            state.frames.enter(level);
        }
    }

    #[inline(always)]
    fn step_before_group(search: &Dfpn<'_, variant::Atomic>) -> bool {
        matches!(search.var.aid.guide, Guide::Model(..))
    }

    #[inline(always)]
    fn defer(state: &mut Self::State<'_>, pos: &Position, level: usize) {
        if state.guide.network().is_some() {
            state.frames.defer(level, pos);
        }
    }

    /// The attacker's plain moves wait together, except where a pawn move
    /// could reach the tablebases.
    fn groups(search: &Dfpn<'_, variant::Atomic>, pos: &Position) -> bool {
        let State {
            tablebase,
            distances,
            ..
        } = &search.var.aid;
        tablebase.is_none_or(|tables| pos.occupied().count() > tables.max_pieces() + 1)
            && distances.is_none_or(|tables| pos.pieces() > tables.most())
    }

    /// A plain move takes no pieces, but a forced reply can take up to ten.
    fn last_keeps(search: &Dfpn<'_, variant::Atomic>, pos: &Position, _: Move) -> bool {
        !search.exact
            && search
                .var
                .aid
                .tablebase
                .is_some_and(|tables| pos.occupied().count() <= tables.max_pieces() + 10)
    }

    #[inline(always)]
    fn step(
        search: &mut Dfpn<'_, variant::Atomic>,
        pos: &Position,
        attacking: bool,
        children: &[Child],
        held: u32,
    ) -> Option<GuideStep> {
        search.step(pos, attacking, children, held)
    }

    #[inline(always)]
    fn grade(search: &mut Dfpn<'_, variant::Atomic>, pos: &Position, plain: &mut [Child]) {
        search.grade(pos, plain);
    }
}

/// `Aids::settle` for a position that either kind of tables could hold: by the
/// distances first, but where a win may end at one of Syzygy's, which then counts
/// no moves from there.
#[inline(never)]
fn settle_by_tables(
    search: &mut Dfpn<'_, variant::Atomic>,
    pos: &Position,
    hash: u64,
    attacking: bool,
    remaining: u32,
    level: usize,
) -> Option<Value> {
    if !search.exact {
        return settle_syzygy(search, pos, hash, attacking, remaining, level)
            .or_else(|| settle_distance(search, pos, attacking, remaining));
    }
    settle_distance(search, pos, attacking, remaining)
        .or_else(|| settle_syzygy(search, pos, hash, attacking, remaining, level))
}

/// Settles a position by the tables of distances: won within the moves left and
/// before the 50-move rule could draw, or not won, or in need of more moves than
/// are left.
fn settle_distance(
    search: &mut Dfpn<'_, variant::Atomic>,
    pos: &Position,
    attacking: bool,
    remaining: u32,
) -> Option<Value> {
    let tables = search.var.aid.distances?;
    // To one of Syzygy's wins it can take fewer moves.
    let budget = if search.ends_at_syzygy() {
        u32::MAX
    } else {
        remaining
    };
    let settled = tables.settle(pos, attacking, budget)?;
    if matches!(settled, Settled::Won { need, .. } if need > remaining) {
        return None;
    }
    search.var.aid.hits += 1;
    Some(settled.into())
}

fn settle_syzygy(
    search: &mut Dfpn<'_, variant::Atomic>,
    pos: &Position,
    hash: u64,
    attacking: bool,
    remaining: u32,
    level: usize,
) -> Option<Value> {
    let tb = search.var.aid.tablebase?;
    let pieces = pos.pieces();
    if !tb.has_piece_count(pieces)
        || tb.has_piece_count(pieces.saturating_sub(1)) && !tb.has_material_key(pos.material_key())
    {
        return None;
    }
    let wdl = tb.probe_wdl_cached(pos, hash, false)?;
    if !wdl_wins(wdl, attacking) {
        return Some(Value::DRAWN);
    }
    let counter = pos.halfmoves();
    if !search.exact && counter == 0 {
        #[cfg(test)]
        search.check_short(pos, Proof::TABLEBASE);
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
        && search
            .playout_dtz_atomic(pos, attacking, tb, level)
            .is_some()
    {
        return Some(Value::WON);
    }
    None
}

/// Atomic as a game of the layer the variants share, on provari's own board
/// with Atomic's moves (`board::Atom`), with its own scoring of moves and
/// its own techniques in place of the common ones, until those take them in.
impl Rules for variant::Atomic {
    type Pos = Atomic;
    type Board = Position;
    type Aid = Aids;
    type Marks = Siege<4>;
    const NAME: &'static str = "atomic";
    const EPSILON: u32 = 8;
    const WEIGHTED_DEFENCE: bool = true;
    const DUAL_AND: bool = true;
    const DROPS_SHORT: bool = true;
    const COMPACT_TABLE: bool = true;
    const HISTORY: bool = true;
    const GROUP: Option<u32> = Some(QUIET);
    const SHORTCUT: bool = true;
    // Every visit. A new position's first look at its moves is one, and with
    // only the visits of 8 nodes and more long searches took 14% more nodes.
    const TEACHES_FROM: u64 = 1;

    #[inline(always)]
    fn marks(pos: &Position, attacker: Color) -> Siege<4> {
        pos.siege(!attacker)
    }

    #[inline(always)]
    fn marks_after(pos: &Position, attacker: Color, before: Siege<4>) -> impl Fn(Move) -> Siege<4> {
        pos.siege_after(!attacker, before)
    }

    #[inline(always)]
    fn dual_and_active(search: &Dfpn<'_, Self>) -> bool {
        search.var.aid.guide.network().is_some()
    }

    #[inline(always)]
    fn whole_proof(search: &Dfpn<'_, Self>) -> u32 {
        match search.var.aid.guide {
            Guide::Model(..) => FINER as u32,
            _ => 1,
        }
    }

    #[inline(always)]
    fn load_defence_weights(
        search: &Dfpn<'_, Self>,
        pos: &Position,
        children: &mut [Child],
    ) -> bool {
        atomic_ab::load_defence_weights(search, pos, children)
    }

    #[inline(always)]
    fn probe_defence_weights(
        search: &mut Dfpn<'_, Self>,
        pos: &Position,
        disproof_limit: u32,
        work: u64,
        children: &mut [Child],
    ) -> ProbeOutcome {
        atomic_ab::probe_defence_weights(search, pos, disproof_limit, work, children)
    }

    fn view(search: &Dfpn<'_, Self>, root: &Position) -> i32 {
        let network = search.var.aid.guide.network();
        network.map_or(0, |network| network.evaluate(root))
    }

    fn status(root: &Atomic, attacker: Color) -> Status {
        status(root, attacker)
    }

    #[inline(always)]
    fn child(
        search: &mut Dfpn<'_, Self>,
        pos: &Position,
        mover: &Mover,
        &(Listed { effect, m }, _, _, seen): &Entry<Self>,
        attacking: bool,
        left: u32,
    ) -> Child {
        search.evaluate::<false>(pos, mover, m, &effect, seen, attacking, left, EVASIONS)
    }

    fn scored(
        search: &mut Dfpn<'_, Self>,
        pos: &Position,
        attacking: bool,
        fresh: bool,
        remaining: u32,
        children: &mut [Child],
    ) {
        if !attacking && remaining > 0 && fresh && !children.is_empty() && !pos.in_check() {
            search.replay_threat(pos, remaining, children);
        }
    }

    /// A defence just proven may prove its siblings too: its proof is
    /// replayed on each defence still open.
    fn defence_proven(
        search: &mut Dfpn<'_, Self>,
        pos: &Position,
        next: &Position,
        best: usize,
        remaining: u32,
        children: &mut [Child],
    ) {
        let tight =
            search.short_drops() > 0 || search.proofs().taken() * 5 >= search.proofs().room() * 4;
        let sim_budget = if tight { 16 } else { SIMULATION };
        let best_m = children[best].m;
        let best_role = pos.role_at(best_m.from());
        let retry_role = (!pos.is_capture(best_m))
            .then_some(best_role)
            .flatten()
            .filter(|&r| r != shakmaty::Role::King);
        for (index, sibling) in children.iter_mut().enumerate() {
            let open = sibling.value.numbers.proof != 0 && sibling.value.numbers.disproof != 0;
            if index == best || !open || search.full || search.stopped {
                continue;
            }
            let limit = if tight {
                1
            } else if retry_role.is_some() && pos.role_at(sibling.m.from()) == retry_role {
                3
            } else {
                2
            };
            if sibling.simulated >= limit {
                continue;
            }
            sibling.simulated = sibling.simulated.saturating_add(1);
            let position = pos.play(sibling.m);
            let mut left = sim_budget;
            let mut line = std::mem::take(&mut search.var.aid.line);
            let reached = search.simulate(&position, next, remaining, &mut left, &mut line);
            search.var.aid.line = line;
            if reached.is_some_and(|(length, _)| length <= remaining) {
                debug_assert!(
                    search.full
                        || search.proof_at(sibling.hash, sibling.counter).is_some()
                        || search.recomputed(&position).is_some()
                );
                sibling.value = Value::WON;
            }
        }
    }

    fn record_proof(
        search: &mut Dfpn<'_, Self>,
        pos: &Position,
        hash: u64,
        children: &[Child],
        attacking: bool,
    ) {
        search.record_proof(pos, hash, children, attacking);
    }

    fn recomputed(search: &Dfpn<'_, Self>, pos: &Position) -> Option<Proof> {
        search.recomputed(pos)
    }

    fn mates_with(search: &Dfpn<'_, Self>, pos: &Position, m: Move) -> bool {
        search.mates_with(pos, m)
    }
}

impl<'a> Dfpn<'a, variant::Atomic> {
    /// A search of `root` with a table and proofs of these megabytes.
    pub fn new(
        root: &Atomic,
        tablebase: Option<&'a Tablebase>,
        guide: Guide<'a>,
        deadline: Instant,
        memory: (usize, usize),
    ) -> Dfpn<'a> {
        Dfpn::try_new(root, tablebase, guide, deadline, memory)
            .unwrap_or_else(|error| panic!("the search's memory: {error}"))
    }

    /// As `new`, unless the memory cannot be had, as a browser may refuse it.
    pub fn try_new(
        root: &Atomic,
        tablebase: Option<&'a Tablebase>,
        guide: Guide<'a>,
        deadline: Instant,
        memory: (usize, usize),
    ) -> Result<Dfpn<'a>, TryReserveError> {
        Dfpn::try_with_threads(root, tablebase, guide, deadline, memory, 1)
    }

    /// As `try_with_threads`, sizing the table and proofs by exact cluster and
    /// place counts (for resuming a checkpoint).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn try_with_threads_exact(
        root: &Atomic,
        tablebase: Option<&'a Tablebase>,
        guide: Guide<'a>,
        deadline: Instant,
        table_clusters: usize,
        proofs_places: usize,
        threads: usize,
    ) -> Result<Dfpn<'a>, TryReserveError> {
        let attacker = shakmaty::Position::turn(root);
        let evaluations = if guide.network().is_some() {
            Some(Arc::new(EvalCache::try_new()?))
        } else {
            None
        };
        let probes = if guide.network().is_some() {
            Some(ProbeCache::try_new()?)
        } else {
            None
        };
        Dfpn::with_threads_exact(
            attacker,
            Shared {
                tablebase,
                distances: None,
                guide,
                evaluations,
                probes,
            },
            deadline,
            table_clusters,
            proofs_places,
            threads,
        )
    }

    /// A small search beside this one, with the same guide, tables and
    /// network evaluations, to look at many positions one after another with a
    /// few hundred nodes each: its own memory is so small that forgetting a
    /// position (`clear`) takes no time.
    pub fn beside(&self) -> Result<Dfpn<'a>, TryReserveError> {
        let shared = Shared {
            // This search's, which clearing the other would empty.
            probes: None,
            ..Aids::shared(&self.var.aid)
        };
        self.small_search(shared, Cells::few()?)
    }

    /// As `try_new`, for `threads` threads that search together, sharing the
    /// table and the proofs: this search is one of them, and starts the
    /// others for each `solve`, each with a seed of its own.
    pub fn try_with_threads(
        root: &Atomic,
        tablebase: Option<&'a Tablebase>,
        guide: Guide<'a>,
        deadline: Instant,
        memory: (usize, usize),
        threads: usize,
    ) -> Result<Dfpn<'a>, TryReserveError> {
        let attacker = shakmaty::Position::turn(root);
        let evaluations = if guide.network().is_some() {
            Some(Arc::new(EvalCache::try_new()?))
        } else {
            None
        };
        let probes = if guide.network().is_some() {
            Some(ProbeCache::try_new()?)
        } else {
            None
        };
        Dfpn::with_threads(
            attacker,
            Shared {
                tablebase,
                distances: None,
                guide,
                evaluations,
                probes,
            },
            deadline,
            memory,
            threads,
        )
    }

    /// The winning move for an attacker position, for reading the proof back:
    /// once the proofs have dropped their mates in one, a mate in one found
    /// again; and once they have dropped their short proofs, the move of a
    /// win of so few moves worked out again (`short_proof`), before any proof
    /// kept is read. A position may keep a longer proof than the short one
    /// its parents counted on, and a walk that followed the longer one could
    /// come back to a position on its line. Of the proofs kept, the shortest
    /// that holds at the counter. For the same reason a win that the tables of
    /// distances tell comes first of all, unless one of the others is shorter, as
    /// one that ends at Syzygy's wins can be.
    pub fn proof_move(&self, pos: &Position) -> Option<Move> {
        self.walk_moves().walk_move(pos)
    }

    /// Calls `write` with `proof_move` for a proof's walk, worked out ahead
    /// by `threads - 1` other threads once the proofs have dropped their
    /// short ones, which a walk works out again at every attacker position:
    /// from each defender position the walk reaches, they take the attacker
    /// positions its replies reach, work out each one's move as the walk
    /// would, and go on below it, the most recent first, as a walk goes depth
    /// first. The walk takes a move they found, waits for one they are
    /// working out, or works one out itself, so the moves and the proof are
    /// the same whatever the threads do. Without drops, or on one thread,
    /// `write` is called with `proof_move` alone.
    pub fn with_moves_ahead<R>(
        &self,
        threads: usize,
        write: impl FnOnce(&mut dyn FnMut(&Position) -> Option<Move>) -> R,
    ) -> R {
        if threads <= 1 || self.short_drops() == 0 {
            return write(&mut |pos| self.proof_move(pos));
        }
        let (ahead, moves) = (Ahead::default(), self.walk_moves());
        std::thread::scope(|scope| {
            // The threads ahead end with the walk, also when it fails.
            let _stop = StopAhead(&ahead);
            for _ in 1..threads {
                // A thread that cannot start leaves its share to the walk.
                let _ = std::thread::Builder::new().spawn_scoped(scope, || ahead.work(&moves));
            }
            write(&mut |pos| {
                ahead
                    .take(&(pos.hash(), pos.halfmoves()))
                    .unwrap_or_else(|| {
                        let m = moves.walk_move(pos);
                        if let Some(m) = m {
                            ahead.give(pos.play(m));
                        }
                        m
                    })
            })
        })
    }

    fn walk_moves(&self) -> WalkMoves<'_> {
        WalkMoves {
            attacker: self.attacker,
            tables: self.var.aid.tablebase.filter(|_| !self.exact),
            distances: self.var.aid.distances,
            store: &self.store,
            filtering: self.filtering,
        }
    }

    /// Whether a line of a proof may end at one of Syzygy's wins, which then
    /// counts no moves from there.
    pub fn ends_at_syzygy(&self) -> bool {
        !self.exact && self.var.aid.tablebase.is_some()
    }

    /// The expanded position's evaluation for the attacker, squashed to a
    /// step from 0, the defender clearly ahead, to 2, the attacker clearly
    /// ahead, when an evaluation guides the search.
    #[inline(always)]
    fn step(
        &mut self,
        pos: &Position,
        attacking: bool,
        children: &[Child],
        plain: u32,
    ) -> Option<GuideStep> {
        let level = self.path.len();
        // What the model foretells of the proof number.
        let mut foretold = None;
        let (value, layer_score) = match self.var.aid.guide {
            Guide::Network(network) => (Some(self.var.aid.frames.value(network, level, pos)), 0.0),
            Guide::Model(model, Some(network)) => {
                let key = pos.hash() ^ (u64::from(attacking) * 0x9E37_79B9_7F4A_7C15);
                let taught = model.taught().map(|taught| (taught, !attacking));
                let frames = &mut self.var.aid.frames;
                let (output, extra) =
                    frames.value_with(network, taught, level, pos, key, |layer, _| {
                        if model.reads_layer() {
                            model.layer_score(attacking, layer).to_bits()
                        } else {
                            0
                        }
                    });
                foretold = model
                    .foretold()
                    .map(|foretold| (foretold, foretold.log(attacking, output)));
                let value = taught.map_or(output, |(taught, _)| taught.value_of(output));
                (Some(value), f32::from_bits(extra))
            }
            Guide::None | Guide::Hand | Guide::Model(_, None) => (None, 0.0),
        };
        if self.record {
            // The first position expanded: the root.
            self.recorded = Some(self.features(pos, attacking, children, plain, value));
            self.record = false;
        }
        match self.var.aid.guide {
            Guide::None => None,
            Guide::Hand => {
                let value = crate::eval::evaluate(pos);
                let step = self.band(pos, value, HAND_DECISIVE);
                Some(GuideStep::Band(perturb_band(pos.hash(), self.seed, step)))
            }
            Guide::Network(_) => value.map(|value| {
                let step = self.band(pos, value, DECISIVE);
                GuideStep::Band(perturb_band(pos.hash(), self.seed, step))
            }),
            Guide::Model(model, _) => {
                let features = self.features(pos, attacking, children, plain, value);
                let logit = |chance: f32| {
                    let chance = chance.clamp(1e-6, 1.0 - 1e-6);
                    (chance / (1.0 - chance)).ln()
                };
                // Centred on the share proven among the model's own positions,
                // so that an average position takes the middle step.
                let chance = model.predict_with_layer_score(attacking, &features, layer_score);
                let centred = logit(chance) - logit(model.prior(attacking));
                let step = 2.0 / (1.0 + (-centred).exp());
                let step = if self.seed == 0 {
                    step
                } else {
                    perturb_model_step(step, seed_unit(pos.hash(), self.seed))
                };
                let mut factors = model_factors(attacking, step);
                if foretold.is_some() || self.sampler.is_some() {
                    let today = today(children, attacking, factors[0]);
                    if let Some(sampler) = &mut self.sampler {
                        sampler.today = today;
                    }
                    if let Some((foretold, log)) = foretold {
                        factors[0] *= foretold.correction(attacking, today, log);
                    }
                }
                Some(GuideStep::Model { step, factors })
            }
        }
    }

    /// A position's features for the provability model, from the attacker's
    /// side, given its children's starting numbers before any scaling and
    /// the network's evaluation for the side to move, if any.
    fn features(
        &self,
        pos: &Position,
        attacking: bool,
        children: &[Child],
        plain: u32,
        value: Option<i32>,
    ) -> [f32; FEATURES] {
        let for_attacker = |value: i32| if attacking { value } else { -value };
        let clip = |value: f32| value.clamp(-3.0, 3.0);
        let net = value.map(for_attacker);
        let material =
            crate::eval::material(pos, self.attacker) - crate::eval::material(pos, !self.attacker);
        let kings_touch = match (pos.king(self.attacker), pos.king(!self.attacker)) {
            (Some(ours), Some(theirs)) => shakmaty::attacks::king_attacks(ours).contains(theirs),
            _ => false,
        };
        // One pass over the children: those open, the moves, and among the
        // fresh moves the forcing, the strong, the cheapest and the good.
        let (mut open, mut moves, mut losing) = (0, plain as usize, 0);
        let (mut forcing, mut strong, mut good, mut cheapest) = (0, 0, 0, None::<u32>);
        for child in children.iter() {
            let numbers = child.value.numbers;
            open += usize::from(numbers.proof != 0 && numbers.disproof != 0);
            losing += usize::from(child.winning);
            if child.group {
                continue;
            }
            moves += 1;
            if child.fresh {
                forcing += usize::from(numbers.proof <= 8);
                strong += usize::from(numbers.proof == 1);
                good += usize::from(numbers.disproof == 1);
                cheapest = Some(cheapest.map_or(numbers.proof, |known| known.min(numbers.proof)));
            }
        }
        let (forcing, strong, cheapest, good, losing) = if attacking {
            (forcing, strong, cheapest.unwrap_or(QUIET), 0, 0.0)
        } else {
            (
                0,
                0,
                QUIET,
                good,
                losing as f32 / children.len().max(1) as f32,
            )
        };
        let ln = |count: usize| ln1p(count);
        [
            net.map_or(0.0, |net| clip(net as f32 / 2080.0)),
            net.map_or(0.0, |net| f32::from(net >= DECISIVE)),
            net.map_or(0.0, |net| f32::from(net <= -DECISIVE)),
            clip(material as f32 / 3000.0),
            pos.occupied().count() as f32 / 32.0,
            f32::from(kings_touch),
            f32::from(pos.in_check()),
            ln(moves) / 4.0,
            ln(forcing) / 3.0,
            strong.min(4) as f32 / 4.0,
            if cheapest >= QUIET {
                1.0
            } else {
                cheapest as f32 / FITTED_QUIET
            },
            if attacking { 0.0 } else { ln(open) / 3.0 },
            ln(good) / 3.0,
            losing,
            pos.halfmoves() as f32 / 100.0,
        ]
    }

    /// An evaluation for the side to move, squashed for the attacker to 0
    /// when the defender is clearly ahead, 1 when neither is, or 2.
    fn band(&self, pos: &Position, value: i32, decisive: i32) -> f32 {
        let value = if pos.turn() == self.attacker {
            value
        } else {
            -value
        };
        if value >= decisive {
            2.0
        } else if value <= -decisive {
            0.0
        } else {
            1.0
        }
    }

    /// Raises the starting numbers of the plain moves the network likes less
    /// than its best `GRADED`, by its evaluation after each.
    fn grade(&mut self, pos: &Position, plain: &mut [Child]) {
        if !self.var.aid.guide.grades() {
            return;
        }
        let Some(network) = self.var.aid.guide.network() else {
            return;
        };
        let level = self.path.len();
        if plain.len() <= GRADED || !plain.iter().any(|child| child.fresh) {
            return;
        }
        let parent = self.var.aid.frames.ensure(network, level, pos);
        // The best GRADED values and their moves, earlier moves first among
        // equal values.
        let mut best: [Option<(i32, usize)>; GRADED] = [None; GRADED];
        for (index, child) in plain.iter().enumerate() {
            if !child.fresh {
                continue;
            }
            // A plain move is quiet and not a king's: its first layer follows
            // from the expanded position's without building the position.
            let (m, them) = (child.m, !pos.turn());
            network.update_quiet(parent, m.from(), m.to(), &mut self.var.aid.scratch_frame);
            network.transform_for(
                &self.var.aid.scratch_frame,
                them,
                &mut self.var.aid.scratch_transformed,
            );
            // The defender moves next: the attacker's view is the negation.
            let value = -network.output_for(
                &self.var.aid.scratch_transformed,
                &self.var.aid.scratch_frame,
                them,
            );
            debug_assert_eq!(value, -network.evaluate(&pos.play(m)));
            // Moves come in order, so only a higher value displaces a kept
            // one.
            if let Some(place) = best
                .iter()
                .position(|kept| kept.is_none_or(|(kept, _)| value > kept))
            {
                best.copy_within(place..GRADED - 1, place + 1);
                best[place] = Some((value, index));
            }
        }
        for (index, child) in plain.iter_mut().enumerate() {
            if child.fresh && !best.iter().flatten().any(|&(_, kept)| kept == index) {
                let numbers = &mut child.value.numbers;
                numbers.proof = (numbers.proof * UNGRADED).min(1 << 24);
            }
        }
    }

    /// What is known about a child before searching it, from its move's
    /// effect, with `remaining` attacker moves left there; the child position
    /// is built only for a check, a tablebase probe, or en passant.
    /// When `ONLY_WIN` is true (`replay_threat`), only whether the move wins at
    /// once matters, so unused history and non-winning proof heuristics are
    /// skipped.
    #[allow(clippy::too_many_arguments)]
    fn evaluate<const ONLY_WIN: bool>(
        &mut self,
        pos: &Position,
        mover: &Mover,
        m: Move,
        effect: &Effect,
        seen: bool,
        attacking: bool,
        remaining: u32,
        evasions: u32,
    ) -> Child {
        let counter = effect.counter;
        let hash = effect.hash;
        let key = self.key(hash, remaining);
        let score = if ONLY_WIN {
            0
        } else {
            self.history(pos, m, attacking)
        };
        let child = |value: Value, exploded: bool| Child {
            m,
            hash,
            counter,
            value,
            exploded,
            winning: false,
            score,
            simulated: 0,
            fresh: false,
            group: false,
            weight: 1,
        };
        // Only a capture explodes a king, never the mover's.
        if mover.explodes_them(effect) {
            return if attacking {
                child(Value::WON, true)
            } else {
                child(Value::DRAWN, false)
            };
        }
        // A move after which the defender explodes the attacker's king at
        // once loses on any line.
        if attacking && mover.exposes(m, effect) {
            return child(Value::DRAWN, false);
        }
        if let Some(depth) = self.repeated(hash, counter) {
            let repeated = Value {
                cycle: depth,
                ..Value::DRAWN
            };
            return child(repeated, false);
        }
        // A defence after which the attacker explodes the defender's king at
        // once is won without a search, as a mate in one is, unless it
        // reaches the 50-move limit.
        if !attacking && remaining > 0 && counter <= LAST && mover.exposes(m, effect) {
            return Child {
                winning: true,
                ..child(Value::WON, false)
            };
        }
        #[cfg(feature = "known")]
        if !attacking
            && let Some(value) = self.external(hash, counter, remaining, || {
                super::Board::tag(&pos.play_to(m, hash))
            })
        {
            return child(value, false);
        }
        // Most children are new: one bit of the filter says so for both tables.
        if seen && self.proof_within(hash, counter, remaining).is_some() {
            return child(Value::WON, false);
        }
        // The tables decide a child reached by a capture or pawn move, with
        // any moves left.
        if counter == 0
            && (self.var.aid.tablebase.is_some() || self.var.aid.distances.is_some())
            && let Some(value) = self.tablebase_value(pos, m, effect, key, seen, remaining)
        {
            return child(value, false);
        }
        // The last attacker move must mate or leave the defender
        // with only replies that reach tablebase wins.
        if remaining == 0 {
            if attacking && mover.gives_check(m, effect) && !moves::has_legal_move(&pos.play(m)) {
                return child(Value::WON, false);
            }
            if attacking && counter > LAST {
                return child(Value::DRAWN_FIFTY, false);
            }
            if attacking
                && !self.exact
                && self
                    .var
                    .aid
                    .tablebase
                    .is_some_and(|tables| effect.occupied.count() <= tables.max_pieces() + 10)
            {
                return child(
                    Value::open(Numbers {
                        proof: 1,
                        disproof: 1,
                    }),
                    false,
                );
            }
            return child(Value::DRAWN, false);
        }
        let check = mover.gives_check(m, effect);
        if counter > LAST {
            // Past the 50-move limit only a mate still counts.
            let value = match check.then(|| self.mated(&pos.play(m))).flatten() {
                Some(value) => self.settle(key, counter, value, 0),
                None => Value {
                    fifty: true,
                    ..Value::DRAWN
                },
            };
            return child(value, false);
        }
        // A mate in one the table notes is checked on the child's position,
        // made only then.
        let known = if seen {
            self.lookup(key, counter, |mate| self.mates_with(&pos.play(m), mate))
        } else {
            None
        };
        if let Some(value) = known {
            return child(value, false);
        }
        // Met for the first time: settle mates and positions the attacker
        // cannot win, and otherwise start from how forcing the move was.
        let mut check_proof = 1;
        if check {
            let next = pos.play(m);
            if attacking {
                // A check is as hard to prove as it has evasions that
                // survive, and with none it wins in two moves; with no
                // evasion at all it mates.
                let (any, safe) = moves::replies(&next, evasions);
                if !any || safe == 0 && self.exposed(&next).is_some() {
                    return child(Value::WON, false);
                }
                check_proof = safe.max(1);
            } else if let Some(value) = self.mated(&next) {
                return child(self.settle(key, counter, value, 0), false);
            }
        }
        // Only a capture or a promotion changes the material.
        if (effect.capture || m.promotion().is_some())
            && mover.might_end_material(self.attacker, effect)
            && moves::cannot_win(&pos.play(m), self.attacker)
        {
            return child(self.settle(key, counter, Value::DRAWN, 0), false);
        }
        if !attacking {
            // A defence likely to refute is tried first: a check, a blast
            // that removes an attacking piece, or kings that can touch.
            let attackers = pos.by_color(self.attacker) & !pos.by_role(shakmaty::Role::Pawn);
            let good = check
                || (effect.capture && (attackers & !effect.occupied).any())
                || mover.connectable(m, effect);
            let disproof = if good { 1 } else { UNLIKELY };
            return Child {
                fresh: true,
                ..child(Value::open(Numbers { proof: 1, disproof }), false)
            };
        }
        let threats = if check { 0 } else { mover.threats(m, effect) };
        // So does a double threat no defence parries.
        if threats >= 2 && self.exposed(&pos.play(m)).is_some() {
            return child(Value::WON, false);
        }
        if ONLY_WIN {
            return child(
                Value::open(Numbers {
                    proof: 1,
                    disproof: 1,
                }),
                false,
            );
        }
        let proof = if check {
            check_proof
        } else {
            match threats {
                0 if mover.plain(m) && mover.blasted_cheaply(m, effect) => HANGING,
                0 => QUIET,
                1 if mover.blasted_cheaply(m, effect) => WEAK_THREAT,
                1 => THREAT,
                _ => 1,
            }
        };
        Child {
            fresh: true,
            ..child(Value::open(Numbers { proof, disproof: 1 }), false)
        }
    }

    /// A child reached by a capture or pawn move as the tablebases score it,
    /// where they hold it: won, by the tables of distances within the moves
    /// left, or by Syzygy's, its proof kept, with any moves left, unless the
    /// search is exact; otherwise refuted, as the table then keeps it for
    /// these moves left, so that the tables are read once.
    fn tablebase_value(
        &mut self,
        pos: &Position,
        m: Move,
        effect: &Effect,
        key: u64,
        seen: bool,
        remaining: u32,
    ) -> Option<Value> {
        let State {
            tablebase,
            distances,
            ..
        } = self.var.aid;
        let pieces = effect.occupied.count() as u32;
        let tablebase = tablebase.filter(|tables| tables.has_piece_count(pieces));
        let told = distances.is_some_and(|tables| pieces <= tables.most());
        if tablebase.is_none() && !told {
            return None;
        }
        if seen
            && let Some(value) = self.lookup(key, 0, |_| false)
            && value.numbers.disproof == 0
        {
            return Some(value);
        }
        let child_pos = pos.play(m);
        if child_pos.has_castling() {
            return None;
        }
        let distance = |search: &mut Self| {
            let attacking = child_pos.turn() == search.attacker;
            let value = settle_distance(search, &child_pos, attacking, remaining)?;
            if value.numbers.disproof == 0 {
                search.store(key, 0, value, 0);
            }
            Some(value)
        };
        let syzygy =
            |search: &mut Self| search.syzygy_value(tablebase?, &child_pos, effect.hash, key);
        if self.exact {
            distance(self).or_else(|| syzygy(self))
        } else {
            syzygy(self).or_else(|| distance(self))
        }
    }

    /// `tablebase_value` by Syzygy's tables.
    fn syzygy_value(
        &mut self,
        tables: &Tablebase,
        child_pos: &Position,
        hash: u64,
        key: u64,
    ) -> Option<Value> {
        let pieces = child_pos.pieces();
        if tables.has_piece_count(pieces.saturating_sub(1))
            && !tables.has_material_key(child_pos.material_key())
        {
            return None;
        }
        let wdl = tables.probe_wdl_cached(child_pos, hash, false)?;
        if !wdl_wins(wdl, child_pos.turn() == self.attacker) {
            self.store(key, 0, Value::DRAWN, 0);
            return Some(Value::DRAWN);
        }
        if self.exact {
            return None;
        }
        #[cfg(test)]
        self.check_short(child_pos, Proof::TABLEBASE);
        self.add_proof(hash, Proof::TABLEBASE);
        Some(Value::WON)
    }

    /// Plays a verified Atomic Syzygy DTZ win out into self-contained proofs
    /// stored in `self.proofs` (sound by construction).
    fn playout_dtz_atomic(
        &mut self,
        pos: &Position,
        attacking: bool,
        tables: &Tablebase,
        level: usize,
    ) -> Option<(u32, u32)> {
        let mut budget = dtz_playout_budget(level, pos.pieces());
        let mut line = std::mem::take(&mut self.var.aid.line);
        let reached = if attacking {
            self.playout_dtz_atomic_attack(pos, tables, &mut budget, &mut line)
        } else {
            self.playout_dtz_atomic_defend(pos, tables, &mut budget, &mut line)
        };
        self.var.aid.line = line;
        reached
    }

    fn playout_dtz_atomic_attack(
        &mut self,
        pos: &Position,
        tables: &Tablebase,
        budget: &mut u32,
        line: &mut Vec<u64>,
    ) -> Option<(u32, u32)> {
        let counter = pos.halfmoves();
        if let Some(proof) = self.held(pos, u32::MAX) {
            return Some((proof.length, proof.limit));
        }
        if pos.king(!self.attacker).is_none() {
            return Some((0, u32::MAX));
        }
        if pos.king(self.attacker).is_none()
            || counter > LAST
            || *budget == 0
            || self.on_line(pos.hash(), line)
            || self.full
            || self.stopped
        {
            return None;
        }
        *budget -= 1;
        self.tick();
        if self.nodes >= self.limit {
            self.stopped = true;
            return None;
        }
        if (*budget & 15 == 0) && self.check_deadline() {
            return None;
        }
        // Fast path: immediate king explosion, already-proven child, or
        // WDL-cached winning capture/move selection so only the few
        // WDL-winning quiet moves ever touch DTZ.
        if let Some(m) = moves::exploding_capture(pos, self.attacker) {
            let after = pos.play(m);
            let limit = before(after.halfmoves(), u32::MAX);
            if limit >= counter {
                let proof = Proof {
                    m: Some(m),
                    length: 1,
                    limit,
                };
                self.keep_attacker(pos, proof, false);
                return Some((1, limit));
            }
        }
        let pieces = pos.occupied().count() as u32;
        let max_pieces = tables.max_pieces() as u32;
        let mut capture_win: Option<(Move, Position)> = None;
        let mut quiet_wins: Vec<(Move, Position, bool)> = Vec::new();
        for &m in pos.legal_moves_only().as_slice() {
            let after = pos.play(m);
            if after.king(!self.attacker).is_none() {
                let limit = before(after.halfmoves(), u32::MAX);
                if limit >= counter {
                    let proof = Proof {
                        m: Some(m),
                        length: 1,
                        limit,
                    };
                    self.keep_attacker(pos, proof, false);
                    return Some((1, limit));
                }
            }
            if let Some(child) = self.proof_at(after.hash(), after.halfmoves()) {
                let mates = mated(child.length, child.limit);
                let limit = before(after.halfmoves(), child.limit);
                if limit >= counter {
                    let proof = Proof {
                        m: Some(m),
                        length: child.length + 1,
                        limit,
                    };
                    self.keep_attacker(pos, proof, mates);
                    return Some((proof.length, proof.limit));
                }
            }
            let after_pieces = after.occupied().count() as u32;
            if after_pieces > max_pieces || after.has_castling_rights() {
                continue;
            }
            let Some(wdl) = tables.probe_wdl_cached(&after, after.hash(), false) else {
                continue;
            };
            if wdl != shakmaty_syzygy::Wdl::Loss {
                continue;
            }
            let check = after.in_check();
            if after_pieces < pieces {
                if check {
                    capture_win = Some((m, after));
                    break;
                }
                if capture_win.is_none() {
                    capture_win = Some((m, after));
                }
            } else {
                quiet_wins.push((m, after, check));
            }
        }
        let (m, after) = if let Some(chosen) = capture_win {
            chosen
        } else if quiet_wins.len() == 1 {
            let (m, after, _) = quiet_wins.pop().unwrap();
            (m, after)
        } else if !quiet_wins.is_empty() {
            let mut best: Option<(bool, u32, bool, u32, Move, Position)> = None;
            for (m, after, check) in quiet_wins {
                let Some((wdl, lower, upper)) = tables.probe_dtz_bounds_cached(
                    &after,
                    after.hash(),
                    Some(shakmaty_syzygy::Wdl::Loss),
                ) else {
                    continue;
                };
                if wdl != shakmaty_syzygy::Wdl::Loss {
                    continue;
                }
                let fits = after.halfmoves() + upper <= 100;
                if best.as_ref().is_none_or(|(bf, bu, bc, bl, _, _)| {
                    (!fits, upper, !check, lower) < (!*bf, *bu, !*bc, *bl)
                }) {
                    best = Some((fits, upper, check, lower, m, after));
                }
            }
            let (_, _, _, _, m, after) = best?;
            (m, after)
        } else {
            return None;
        };
        line.push(pos.hash());
        let reached = self.playout_dtz_atomic_defend(&after, tables, budget, line);
        line.pop();
        let (length, limit) = reached?;
        let mates = mated(length, limit);
        let limit = before(after.halfmoves(), limit);
        if limit < counter {
            return None;
        }
        let proof = Proof {
            m: Some(m),
            length: length + 1,
            limit,
        };
        self.keep_attacker(pos, proof, mates);
        Some((proof.length, proof.limit))
    }

    fn playout_dtz_atomic_defend(
        &mut self,
        pos: &Position,
        tables: &Tablebase,
        budget: &mut u32,
        line: &mut Vec<u64>,
    ) -> Option<(u32, u32)> {
        if pos.king(!self.attacker).is_none() {
            return Some((0, u32::MAX));
        }
        pos.king(self.attacker)?;
        let counter = pos.halfmoves();
        if let Some(proof) = self.held(pos, u32::MAX) {
            return Some((proof.length, proof.limit));
        }
        if counter > LAST || self.on_line(pos.hash(), line) || self.full || self.stopped {
            return None;
        }
        let mover = Mover::for_defence(pos);
        let mut length = 0;
        let mut limit = LAST;
        let mut defences = 0;
        let mut exposed = true;
        let mut answered = true;
        line.push(pos.hash());
        for &reply in pos.pseudo_legal().as_slice() {
            let Some((occupied, capture)) = mover.legal_occupied(reply) else {
                continue;
            };
            defences += 1;
            if mover.explodes_them_after(occupied, capture) {
                answered = false;
                break;
            }
            let next = pos.play(reply);
            let exposing =
                next.halfmoves() <= LAST && mover.exposes_after(reply, occupied, capture);
            exposed &= exposing;
            let reached = if exposing {
                moves::exploding_capture(&next, self.attacker).map(|_| (1, LAST))
            } else {
                self.playout_dtz_atomic_attack(&next, tables, budget, line)
            };
            let Some((reply_length, reply_limit)) = reached else {
                answered = false;
                break;
            };
            length = length.max(reply_length);
            limit = limit.min(before(next.halfmoves(), reply_limit));
        }
        line.pop();
        if !answered || (defences == 0 && !pos.in_check()) || limit < counter {
            return None;
        }
        let proof = if defences == 0 {
            Proof::FINISHED
        } else {
            Proof {
                m: None,
                length,
                limit,
            }
        };
        if defences != 0 && !(exposed && counter < LAST) {
            #[cfg(test)]
            self.check_short(pos, proof);
            self.add_proof(pos.hash(), proof);
        }
        Some((proof.length, proof.limit))
    }

    /// Tries to prove `pos`, attacker to move, by replaying the proof of
    /// `guide`, a similar position (Kawano's simulation): the attacker plays
    /// the guide's winning moves, and every defence must be answered by a
    /// known proof, an explosion at once, or the same defence in the guide.
    /// The proofs it finds are recorded as the search records its own, so it
    /// is exact; it gives up when the budget runs out. Under a limit, a proof
    /// must take at most `remaining` attacker moves: a known one that takes
    /// more leaves the replay to look for a shorter one.
    fn simulate(
        &mut self,
        pos: &Position,
        guide: &Position,
        remaining: u32,
        budget: &mut u32,
        line: &mut Vec<u64>,
    ) -> Option<(u32, u32)> {
        let counter = pos.halfmoves();
        if let Some(proof) = self.held(pos, remaining) {
            return Some((proof.length, proof.limit));
        }
        if !self.mates_kept()
            && self.most.is_none()
            && counter <= LAST
            && remaining >= 1
            && self.table().may_hold(pos.hash(), self.filtering)
            && self
                .lookup(pos.hash(), counter, |mate| self.mates_with(pos, mate))
                .is_some_and(|value| value.numbers.proof == 0)
        {
            return Some((1, LAST));
        }
        if counter > LAST
            || *budget == 0
            || remaining == 0
            || self.full
            || self.stopped
            || self.on_line(pos.hash(), line)
        {
            return None;
        }
        *budget -= 1;
        self.tick();
        let m = match self.proof_at(guide.hash(), guide.halfmoves()) {
            Some(proof) => proof.m?,
            None => self.explosion(guide).or_else(|| self.dropped_mate(guide))?,
        };
        if !pos.is_pseudo_legal(m) || !pos.legal(m) {
            return None;
        }
        let after = pos.play(m);
        line.push(pos.hash());
        let reached = self.simulate_defences(&after, &guide.play(m), remaining - 1, budget, line);
        line.pop();
        let (length, limit) = reached?;
        let mates = mated(length, limit);
        let limit = before(after.halfmoves(), limit);
        if limit < counter {
            return None;
        }
        let proof = Proof {
            m: Some(m),
            length: length + 1,
            limit,
        };
        // A capture that explodes the king at once is not kept.
        if after.king(!self.attacker).is_some() {
            self.keep_attacker(pos, proof, mates);
        }
        Some((proof.length, proof.limit))
    }

    /// The defender's side of `simulate`, with `remaining` attacker moves
    /// left.
    fn simulate_defences(
        &mut self,
        pos: &Position,
        guide: &Position,
        remaining: u32,
        budget: &mut u32,
        line: &mut Vec<u64>,
    ) -> Option<(u32, u32)> {
        if pos.king(!self.attacker).is_none() {
            return Some((0, u32::MAX));
        }
        let counter = pos.halfmoves();
        if let Some(proof) = self.held(pos, remaining) {
            return Some((proof.length, proof.limit));
        }
        if counter > LAST || self.full || self.stopped || self.on_line(pos.hash(), line) {
            return None;
        }
        let mover = Mover::for_defence(pos);
        let mut length = 0;
        let mut limit = LAST;
        let mut defences = 0;
        line.push(pos.hash());
        let mut answered = true;
        // Whether every defence lets the king be exploded at once, which
        // makes the proof one `recomputed` finds again.
        let mut exposed = true;
        let mut guide_moves: Option<crate::chess::position::Moves> = None;
        for &reply in pos.pseudo_legal().as_slice() {
            let Some((occupied, capture)) = mover.legal_occupied(reply) else {
                continue;
            };
            defences += 1;
            if mover.explodes_them_after(occupied, capture) {
                answered = false;
                break;
            }
            let next = pos.play(reply);
            let exposing =
                next.halfmoves() <= LAST && mover.exposes_after(reply, occupied, capture);
            exposed &= exposing;
            let reached = if exposing {
                moves::exploding_capture(&next, self.attacker)
                    .filter(|_| remaining > 0)
                    .map(|_| (1, LAST))
            } else if let Some(proof) = self.held(&next, remaining) {
                Some((proof.length, proof.limit))
            } else if guide.is_pseudo_legal(reply) && guide.legal(reply) {
                self.simulate(&next, &guide.play(reply), remaining, budget, line)
            } else if *budget > 0
                && self.short_drops() == 0
                && self.proofs().taken() * 5 < self.proofs().room() * 4
            {
                let role = pos.role_at(reply.from());
                if role == Some(shakmaty::Role::King) {
                    None
                } else {
                    let greplies = guide_moves
                        .get_or_insert_with(|| guide.legal_moves_only())
                        .as_slice();
                    let mut tries = [Move::default(); 3];
                    let mut ntries = 0usize;
                    if let Some(&g) = greplies
                        .iter()
                        .find(|&&g| g.to() == reply.to() && guide.role_at(g.from()) == role)
                    {
                        tries[ntries] = g;
                        ntries += 1;
                    }
                    for &g in greplies {
                        if guide.role_at(g.from()) == role && !tries[..ntries].contains(&g) {
                            tries[ntries] = g;
                            ntries += 1;
                            if ntries >= 2 {
                                break;
                            }
                        }
                    }
                    if let Some(&g) = greplies.first()
                        && ntries < 3
                        && !tries[..ntries].contains(&g)
                    {
                        tries[ntries] = g;
                        ntries += 1;
                    }
                    let mut got = None;
                    for &g in &tries[..ntries] {
                        if *budget == 0 {
                            break;
                        }
                        got = self.simulate(&next, &guide.play(g), remaining, budget, line);
                        if got.is_some() {
                            break;
                        }
                    }
                    got
                }
            } else {
                None
            };
            let Some((reply_length, reply_limit)) = reached else {
                answered = false;
                break;
            };
            length = length.max(reply_length);
            limit = limit.min(before(next.halfmoves(), reply_limit));
        }
        line.pop();
        // No defence at all is a mate if in check, else a stalemate.
        if !answered || (defences == 0 && !pos.in_check()) || limit < counter {
            return None;
        }
        let proof = if defences == 0 {
            Proof::FINISHED
        } else {
            Proof {
                m: None,
                length,
                limit,
            }
        };
        // A mate, or a defence every move of which lets the king be exploded,
        // is not kept: `recomputed` finds it again.
        if defences != 0 && !(exposed && counter < LAST) {
            #[cfg(test)]
            self.check_short(pos, proof);
            self.add_proof(pos.hash(), proof);
        }
        debug_assert!(
            defences != 0 && !(exposed && counter < LAST) || self.recomputed(pos) == Some(proof)
        );
        Some((proof.length, proof.limit))
    }

    /// The proof of a position, defender to move, in which every move lets
    /// the attacker explode the king at once, short of the 50-move limit: a
    /// win in two attacker moves, settled without a search and not kept.
    fn exposed(&self, pos: &Position) -> Option<Proof> {
        if pos.halfmoves() >= LAST {
            return None;
        }
        let mover = Mover::for_defence(pos);
        let mut any = false;
        let mut limit = LAST;
        for &reply in pos.pseudo_legal().as_slice() {
            let Some((occupied, capture)) = mover.legal_occupied(reply) else {
                continue;
            };
            if mover.explodes_them_after(occupied, capture)
                || !mover.exposes_after(reply, occupied, capture)
            {
                return None;
            }
            any = true;
            // Where a reply leaves the 50-move counter running, the win holds
            // at one counter less.
            if !capture && pos.role_at(reply.from()) != Some(shakmaty::Role::Pawn) {
                limit = LAST - 1;
            }
        }
        any.then_some(Proof {
            m: None,
            length: 1,
            limit,
        })
    }

    /// The proof of a position whose proof is not kept because it comes out
    /// the same whenever it is worked out again: the attacker exploding the
    /// king at once, the defender mated, or a defence after which every move
    /// lets the king be exploded; else the shorter of a win that the tables of
    /// distances tell (`told`) and one that the proofs have dropped, a mate in
    /// one or a win of few moves (`short_proof`).
    fn recomputed(&self, pos: &Position) -> Option<Proof> {
        let at_once = |m: Move| Proof {
            m: Some(m),
            length: 1,
            limit: LAST,
        };
        let attacking = pos.turn() == self.attacker;
        let plain = if attacking {
            self.explosion(pos).map(at_once)
        } else if pos.in_check() && !moves::has_legal_move(pos) {
            Some(Proof::FINISHED)
        } else {
            self.exposed(pos)
        };
        if plain.is_some() {
            return plain;
        }
        let told = self.told(pos);
        // None is shorter, unless it ends at one of Syzygy's.
        if told.is_some() && !self.ends_at_syzygy() {
            return told;
        }
        #[cfg(feature = "known")]
        let told = self.or_external(pos, told);
        let mate = attacking.then(|| self.dropped_mate(pos)).flatten();
        let dropped = mate.map(at_once).or_else(|| self.short_proof(pos));
        told.into_iter()
            .chain(dropped)
            .min_by_key(|proof| proof.length)
    }

    /// The proof of a win that the tables of distances tell from the position's
    /// counter on, which is not kept: without its first move, which the proof's
    /// writer asks for (`proof_move`).
    #[inline]
    fn told(&self, pos: &Position) -> Option<Proof> {
        let attacking = pos.turn() == self.attacker;
        match self.var.aid.distances?.settle(pos, attacking, u32::MAX)? {
            Settled::Won { need: 0, .. } => Some(Proof::FINISHED),
            Settled::Won { need, limit } => Some(Proof {
                m: None,
                length: need,
                limit,
            }),
            Settled::Refuted { .. } => None,
        }
    }

    /// The proof of a position at its counter that is kept, or that the tables of
    /// distances tell, of at most `remaining` attacker moves.
    #[inline]
    fn held(&self, pos: &Position, remaining: u32) -> Option<Proof> {
        self.proof_within(pos.hash(), pos.halfmoves(), remaining)
            .or_else(|| self.told(pos).filter(|proof| proof.length <= remaining))
    }

    /// Once the proofs have dropped their short proofs (`drop_short`): a
    /// position's win in at most `proofs::SHORT` moves, worked out again
    /// from the position alone (`format::short`), as the search counts a
    /// proof's length, its tablebase wins too unless it is exact. The win
    /// is found at the position's counter, so the proof holds up to there.
    fn short_proof(&self, pos: &Position) -> Option<Proof> {
        if self.short_drops() == 0 {
            return None;
        }
        let tables = self.var.aid.tablebase.filter(|_| !self.exact);
        let (length, m) = crate::format::short(pos, self.attacker, tables)?;
        Some(Proof {
            m,
            length,
            limit: pos.halfmoves(),
        })
    }

    /// A mate in one, once the proofs have dropped them and keep none.
    fn dropped_mate(&self, pos: &Position) -> Option<Move> {
        if self.mates_kept() {
            None
        } else {
            mate_in_one(pos)
        }
    }

    /// Whether a move mates at once in an attacker position, as `mate_in_one`
    /// finds a mate: how a mate in one the table notes is checked.
    fn mates_with(&self, pos: &Position, m: Move) -> bool {
        pos.turn() == self.attacker
            && pos.halfmoves() <= LAST
            && pos.is_pseudo_legal(m)
            && mates(&Mover::for_mate(pos), pos, m)
    }

    /// The proof of the attacker exploding the king at once.
    fn exploding(&self, pos: &Position) -> Option<Proof> {
        self.explosion(pos).map(|m| Proof {
            m: Some(m),
            length: 1,
            limit: LAST,
        })
    }

    /// Keeps an attacker position's proof, mated whether its move mates,
    /// unless it explodes the king at once: those make up most short proofs,
    /// and replays make many of them.
    fn keep_win(&mut self, pos: &Position, proof: Proof, mated: bool) {
        if proof.length <= 1 && self.exploding(pos) == Some(proof) {
            return;
        }
        self.keep_attacker(pos, proof, mated);
    }

    /// Keeps an attacker position's proof, mated whether its move mates. Once
    /// the proofs have dropped their mates in one, a position that has one
    /// keeps no proof, and drops any it kept before: a parent may count on
    /// the mate, as `recomputed` finds it, and a longer proof found by lookup
    /// would make the parent's win longer than it says. The table notes the
    /// mate instead, so that meeting the position again costs a check of its
    /// move rather than a node.
    fn keep_attacker(&mut self, pos: &Position, proof: Proof, mated: bool) {
        #[cfg(test)]
        self.check_short(pos, proof);
        let hash = pos.hash();
        if self.mates_kept() {
            if !mated {
                self.add_proof(hash, proof);
                return;
            }
            self.filtering = self.table().note(hash, self.filtering);
            if self.proofs().add_mate(hash, proof) && self.proofs().taken() < self.drop_mates_at {
                return;
            }
            // Dropped with the others.
            self.drop_mates();
        }
        let mate = if mated { proof.m } else { mate_in_one(pos) };
        match mate {
            Some(m) => {
                self.proofs().remove(hash);
                // With a limit, the table's keys count the moves left.
                if self.most.is_none() {
                    let known = Known::Mate(m.bits());
                    self.filtering = self.table().put(hash, known, 1, self.filtering);
                    self.puts += usize::from(self.together);
                    self.refresh_filter();
                }
            }
            None => self.add_proof(hash, proof),
        }
    }

    /// Replays on a defender position's open defences the win the attacker
    /// would have at once if the defender passed: the first move the tactics
    /// that score moves find winning (an explosion, a check every evasion of
    /// loses, a double threat no defence parries, or a move into a known
    /// proof). It becomes the passed position's proof, and each defence it
    /// still answers is proven by replaying it, as a proven sibling's proof
    /// is replayed; a defence that parries it starts at half its proof
    /// number. Plain moves are not tried: they win at once only into a known
    /// proof.
    pub(super) fn replay_threat(&mut self, pos: &Position, remaining: u32, children: &mut [Child]) {
        if self.stopped || self.full {
            return;
        }
        let passed = pos.null();
        let left = remaining.saturating_sub(1);
        let counter = passed.halfmoves();
        if counter > LAST {
            return;
        }
        let has_proofs = self.proofs().taken() > 0;
        let existing = if has_proofs && self.table().may_hold(passed.hash(), self.filtering) {
            self.proof_at(passed.hash(), counter)
        } else {
            None
        };
        let has_proof = existing.is_some_and(|proof| proof.length <= remaining)
            || (existing.is_none() && self.explosion(&passed).is_some());
        if !has_proof {
            let mover = Mover::new(&passed);
            let mut win: Option<(Proof, bool)> = None;
            // The moves first, their table reads started, as `score` does.
            let mut moves = std::mem::take(&mut self.var.scratch);
            self.list(&passed, &mover, left, &mut moves, |m| {
                if mover.plain(m) {
                    Take::Skip
                } else {
                    Take::List
                }
            });
            self.mark_repetitions(passed.halfmoves());
            for &(Listed { effect, m }, _, _, seen) in &moves {
                // Only whether the move wins at once counts here, so a check
                // needs one surviving evasion, not their number.
                let child = self.evaluate::<true>(&passed, &mover, m, &effect, seen, true, left, 1);
                if child.value.numbers.proof != 0 {
                    continue;
                }
                let (length, limit) = if child.exploded {
                    (0, u32::MAX)
                } else if let Some(proof) = self
                    .proof_at(child.hash, child.counter)
                    .filter(|proof| proof.length <= left)
                    .or_else(|| {
                        self.recomputed(&passed.play(m))
                            .filter(|proof| proof.length <= left)
                    })
                {
                    (proof.length, proof.limit)
                } else {
                    continue;
                };
                let mates = !child.exploded && mated(length, limit);
                let limit = before(child.counter, limit);
                let proof = Proof {
                    m: Some(m),
                    length: length + 1,
                    limit,
                };
                if limit >= counter
                    && proof.length <= remaining
                    && win.is_none_or(|(best, _)| {
                        proof.length < best.length
                            || (proof.length == best.length && proof.limit > best.limit)
                    })
                {
                    win = Some((proof, mates));
                    if proof.length == 1 {
                        break;
                    }
                }
            }
            self.var.scratch = moves;
            let Some((proof, mates)) = win else {
                return;
            };
            self.keep_win(&passed, proof, mates);
        }
        for child in children.iter_mut() {
            if self.stopped || self.full {
                break;
            }
            if child.value.numbers.proof == 0 || child.value.numbers.disproof == 0 {
                continue;
            }
            let position = pos.play(child.m);
            let mut budget = SIMULATION;
            let mut line = std::mem::take(&mut self.var.aid.line);
            let reached = self.simulate(&position, &passed, remaining, &mut budget, &mut line);
            self.var.aid.line = line;
            if reached.is_some_and(|(length, _)| length <= remaining) {
                child.value = Value::WON;
                child.simulated = 1;
            } else if child.fresh {
                child.value.numbers.proof = (child.value.numbers.proof / 2).max(1);
            }
        }
    }

    /// The value of a mate, if the side to move, in check, is mated.
    fn mated(&self, pos: &Position) -> Option<Value> {
        if moves::has_legal_move(pos) {
            return None;
        }
        Some(if pos.turn() == self.attacker {
            Value::DRAWN
        } else {
            Value::WON
        })
    }

    /// The attacker's capture that explodes the defender's king at once before
    /// the 50-move limit: the proof of a position whose proof is not kept.
    fn explosion(&self, pos: &Position) -> Option<Move> {
        if pos.halfmoves() > LAST {
            return None;
        }
        moves::exploding_capture(pos, self.attacker)
    }

    /// Records a proven position: attacking, through the shortest winning
    /// move; defending, through every defence.
    fn record_proof(&mut self, pos: &Position, hash: u64, children: &[Child], attacking: bool) {
        let left = self.remaining(self.path.len());
        let left = left.saturating_sub(u32::from(attacking));
        // A child's proof: its length, the highest counter it holds at, and
        // whether it is the defender mated.
        let reach = |child: &Child| -> Option<(u32, u32, bool)> {
            let (length, limit) = if child.exploded {
                (0, u32::MAX)
            } else if child.winning {
                (1, LAST)
            } else {
                if child.value.numbers.proof != 0 {
                    return None;
                }
                // One kept from a higher counter may take more moves than are
                // left, where the tables of distances told a win at this one.
                let proof = self
                    .proof_within(child.hash, child.counter, left)
                    .or_else(|| self.recomputed(&pos.play(child.m)))?;
                (proof.length, proof.limit)
            };
            Some((length, limit, !child.exploded && mated(length, limit)))
        };
        let proof = proof_through(children, attacking, reach);
        if attacking && let Some((Proof { m: Some(m), .. }, _)) = proof {
            self.credit(pos, m, true);
        }
        if let Some((proof, mates)) = proof {
            debug_assert_eq!(hash, pos.hash());
            // An attacker's shortest win longer than one move leaves no mate
            // in one there: one would have been shorter.
            if attacking && proof.length <= 1 {
                self.keep_win(pos, proof, mates);
            } else if attacking
                || !(pos.halfmoves() < LAST && children.iter().all(|child| child.winning))
            {
                #[cfg(test)]
                self.check_short(pos, proof);
                self.add_proof(hash, proof);
            }
        }
    }

    /// For tests that ask: fails unless a short proof the search has found
    /// is one `format::short` works out again as short, at the position's
    /// counter and at the highest one the proof holds at: what dropping the
    /// short proofs relies on (`drop_short`).
    #[cfg(test)]
    fn check_short(&mut self, pos: &Position, proof: Proof) {
        if !self.checking || proof.length > crate::proofs::SHORT {
            return;
        }
        let tables = self.var.aid.tablebase.filter(|_| !self.exact);
        let counter = pos.halfmoves();
        for counter in [counter, proof.limit.min(LAST).max(counter)] {
            let found = crate::format::short(&pos.at_counter(counter), self.attacker, tables);
            assert!(
                found.is_some_and(|(length, _)| length <= proof.length),
                "{:?} at counter {counter}: {proof:?}, worked out {found:?}",
                pos.to_atomic()
            );
        }
        self.checked += 1;
    }
}

/// What `Dfpn::proof_move` reads, apart from the search, for the threads of
/// `with_moves_ahead` too.
struct WalkMoves<'a> {
    attacker: Color,
    /// Syzygy's, where a line may end at their wins.
    tables: Option<&'a Tablebase>,
    distances: Option<Tablebases<Atom>>,
    store: &'a Store,
    filtering: bool,
}

impl WalkMoves<'_> {
    /// Whether the walk takes a position's move from the tables of distances itself,
    /// as it does where no line may end at one of Syzygy's wins.
    fn told(&self, pos: &Position) -> bool {
        let distances = self.distances.filter(|_| self.tables.is_none());
        let entry = distances.and_then(|tables| tables.probe_position(pos));
        matches!(entry, Some(distances::Entry::Win(_)))
    }

    /// `proof_move`: of the win that the tables of distances tell and the search's
    /// own, the shorter, so that the lengths fall along a line.
    fn walk_move(&self, pos: &Position) -> Option<Move> {
        let told = self.distances.and_then(|tables| tables.quickest(pos));
        let Some((length, m)) = told else {
            return self.own(pos).map(|(_, m)| m);
        };
        // None is shorter, unless it ends at one of Syzygy's.
        let own = self.tables.and_then(|_| self.own(pos));
        Some(own.map_or(m, |(own, shorter)| if own < length { shorter } else { m }))
    }

    /// The length and the first move of the search's own win: the short one worked
    /// out again once the proofs have dropped those, else the one kept, else a mate
    /// in one if the proofs dropped theirs.
    fn own(&self, pos: &Position) -> Option<(u32, Move)> {
        if self.store.short_drops.load(Relaxed) > 0
            && let Some((length, Some(m))) = crate::format::short(pos, self.attacker, self.tables)
        {
            return Some((length, m));
        }
        let (hash, counter) = (pos.hash(), pos.halfmoves());
        if self.store.table.may_hold(hash, self.filtering)
            && let Some(proof) = self.store.proofs.get(hash, counter)
        {
            return Some((proof.length, proof.m?));
        }
        if self.store.mates_kept.load(Relaxed) {
            None
        } else {
            mate_in_one(pos).map(|m| (1, m))
        }
    }
}

/// The moves `Dfpn::with_moves_ahead` works out ahead of a proof's walk,
/// and the positions waiting for them.
#[derive(Default)]
struct Ahead {
    state: Mutex<AheadState>,
    /// Signalled when a position waits, or the walk ends.
    waiting: Condvar,
    /// Signalled when a win is worked out.
    worked: Condvar,
}

#[derive(Default)]
struct AheadState {
    /// Defender positions the walk reached, and the attacker positions their
    /// replies reach, last in first out.
    queue: Vec<Position>,
    /// Attacker positions being worked out.
    running: HashSet<Key>,
    found: HashMap<Key, Option<Move>>,
    /// Positions the walk worked out itself, left alone if met in the queue.
    taken: HashSet<Key>,
    stopped: bool,
}

/// How many positions the queue and the wins found may hold, before the
/// oldest positions go, or the wins the walk never asked for.
const AHEAD: usize = 1 << 15;

impl Ahead {
    /// A defender position the walk has reached.
    fn give(&self, pos: Position) {
        let mut state = lock(&self.state);
        state.push(pos);
        drop(state);
        self.waiting.notify_one();
    }

    /// The move of an attacker position, if a thread has worked it out or is
    /// working it out; none if the walk must.
    fn take(&self, key: &Key) -> Option<Option<Move>> {
        let mut state = lock(&self.state);
        loop {
            if let Some(m) = state.found.remove(key) {
                return Some(m);
            }
            if !state.running.contains(key) {
                if state.taken.len() >= AHEAD {
                    state.taken.clear();
                }
                state.taken.insert(*key);
                return None;
            }
            state = self
                .worked
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn stop(&self) {
        lock(&self.state).stopped = true;
        self.waiting.notify_all();
    }

    /// A thread's work until the walk ends: a defender position's replies go
    /// to the queue; an attacker position's move is worked out, and the
    /// position it leads to goes to the queue.
    fn work(&self, moves: &WalkMoves) {
        let attacker = moves.attacker;
        let mut state = lock(&self.state);
        loop {
            if state.stopped {
                return;
            }
            let Some(pos) = state.queue.pop() else {
                state = self
                    .waiting
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
                continue;
            };
            if pos.king(Color::White).is_none() || pos.king(Color::Black).is_none() {
                continue;
            }
            if pos.turn() != attacker {
                // The walk takes the replies in the format's order: the first
                // goes on top.
                for &reply in crate::format::replies(&pos).iter().rev() {
                    state.push(pos.play(reply));
                }
                self.waiting.notify_all();
                continue;
            }
            let key = (pos.hash(), pos.halfmoves());
            if moves.told(&pos)
                || state.taken.remove(&key)
                || state.found.contains_key(&key)
                || !state.running.insert(key)
            {
                continue;
            }
            drop(state);
            let working = Working { ahead: self, key };
            let m = moves.walk_move(&pos);
            std::mem::forget(working);
            state = lock(&self.state);
            state.running.remove(&key);
            if state.found.len() >= AHEAD {
                state.found.clear();
            }
            state.found.insert(key, m);
            if let Some(m) = m {
                state.push(pos.play(m));
            }
            self.worked.notify_all();
        }
    }
}

impl AheadState {
    /// A position for the queue, the oldest half going once it is full.
    fn push(&mut self, pos: Position) {
        if self.queue.len() >= AHEAD {
            self.queue.drain(..AHEAD / 2);
        }
        self.queue.push(pos);
    }
}

/// Stops the threads ahead when dropped.
struct StopAhead<'a>(&'a Ahead);

impl Drop for StopAhead<'_> {
    fn drop(&mut self) {
        self.0.stop();
    }
}

/// An attacker position a thread ahead is working out. Dropped only if that
/// fails: it is no longer running, and the threads ahead stop, so that the
/// walk works it out itself rather than wait for it.
struct Working<'a> {
    ahead: &'a Ahead,
    key: Key,
}

impl Drop for Working<'_> {
    fn drop(&mut self) {
        let mut state = lock(&self.ahead.state);
        state.running.remove(&self.key);
        state.stopped = true;
        drop(state);
        self.ahead.worked.notify_all();
        self.ahead.waiting.notify_all();
    }
}

/// A check the defender has no move against, before the 50-move limit.
fn mate_in_one(pos: &Position) -> Option<Move> {
    if pos.halfmoves() > LAST {
        return None;
    }
    let mover = Mover::for_mate(pos);
    pos.pseudo_legal()
        .as_slice()
        .iter()
        .copied()
        .find(|&m| mates(&mover, pos, m))
}

/// Whether a pseudo-legal move mates: a check the other side has no move
/// against, rather than an explosion of its king.
fn mates(mover: &Mover, pos: &Position, m: Move) -> bool {
    if !mover.might_check(m) {
        return false;
    }
    let Some((occupied, capture)) = mover.legal_occupied(m) else {
        return false;
    };
    !mover.explodes_them_after(occupied, capture)
        && mover.gives_check_after(m, occupied, capture)
        && !moves::has_legal_move(&pos.play(m))
}

/// `(1.0 + count as f32).ln()`, cached for small move counts so `features`
/// avoids repeated `logf` calls with bit-identical results.
#[inline(always)]
fn ln1p(count: usize) -> f32 {
    static TABLE: std::sync::LazyLock<[f32; 128]> =
        std::sync::LazyLock::new(|| std::array::from_fn(|n| (1.0 + n as f32).ln()));
    TABLE
        .get(count)
        .copied()
        .unwrap_or_else(|| (1.0 + count as f32).ln())
}
