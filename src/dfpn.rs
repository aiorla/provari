//! Depth-first proof-number search (df-pn, Nagai 2002) for wins in chess
//! variants: the search itself, which every variant shares. A variant is a
//! game's rules (`chess::Rules`), which say what it alone knows and where
//! its search departs from the common one (`chess`); Atomic's departs most
//! (`atomic`).
//!
//! Every position has a proof number, how many unsettled leaves must still be
//! won to win it, and a disproof number, how many must fail to refute it. The
//! search always descends into the child that looks cheapest to settle, within
//! thresholds that keep it depth-first, and uses the 1+ε trick against
//! thrashing. In Antichess the attacker's move is picked by what it has taken
//! so far too, so that a line that only gets longer gives way to another move
//! (`patience`). The variant scores a position's children before the search
//! descends: which are settled at once, and the starting numbers of the
//! others, as its rules and its guide judge them.
//!
//! A variant is a type parameter of the search, so that each variant compiles
//! to its own search and none tests at run time which variant it searches: what
//! one variant does at every node costs another nothing.
//!
//! A position keeps its children's numbers while it is searched and updates
//! only the child it searched. A variant may hold some moves back as one
//! child, a group, opened only when the search first wants one of them.
//!
//! Positions are keyed without the 50-move counter, so that move orders share
//! their work. A proof records its length in attacker moves and the highest
//! counter it holds at, and only a proof that is shorter or holds further
//! joins it, so lengths shrink along every line of a proof and none can repeat
//! a position. Proofs that come out the same whenever worked out again are not
//! kept; when
//! the kept ones fill their memory, the mates in one go too, and each time
//! they fill after that, every proof of at most two moves (`drop_short`): the
//! search then works one out again where it needs it, and stops only once the
//! longer proofs alone fill the memory. Repeating a position of the current
//! line, the 50-move limit, and stalemate count as draws. A refutation that
//! relies on a single repeated ancestor applies while that ancestor is on the
//! line; one that relies on more than one distinct ancestor is never cached in
//! the table until unwinding clears its cycle dependency (avoiding Graph
//! History Interaction false refutations), but leaves the position open and
//! costly, so that the search doesn't come back to it at once; and one that
//! relies on the 50-move limit applies only from the same counter upward.
//!
//! A search may be limited to wins in at most so many attacker moves. Proofs
//! know their lengths, so one counts wherever it fits the moves left; the
//! table keeps what it learns apart for each number of moves left, since a
//! position refuted for lack of moves may be won with more. A tablebase win
//! counts as won where it is reached, as a proof's length counts it
//! (FORMAT.md), with any moves left; an exact search plays it out instead,
//! so that its every line ends in a finished game (`set_exact`).
//!
//! Threads may search a position together (`try_with_threads`), as chess
//! engines' threads do (Lazy SMP): they share the table and the proofs, each
//! searches from the root with a seed of its own, which moves its path, and
//! a thread that has searched 16 nodes since it last read its position's
//! open children reads them again from the store before its next descent
//! (`REFRESH_AFTER`), so that it builds on what the others have found. A
//! thread also sees a child as dearer the more of the others search below
//! it, as Kaneko's virtual numbers do (2010), so that the threads spread out
//! over the tree rather than follow one line. The first to settle the root
//! stops the others. Dropping the mates in one or the short proofs and
//! rebuilding the table's filter move what every thread reads, so one thread
//! makes them while the others wait (`pause`).
//!
//! A search can report how it goes (`set_progress`): besides its nodes, its
//! line, the first plies of the path it is on, which is the attacker's
//! cheapest move, the defender's likeliest refutation, and so on; the moves
//! still open where each was played, for the defender the defences not yet
//! beaten; the root move searched most; and the root's numbers rebuilt from
//! the line. The root's own are combined only when the search comes back to
//! it, which it may not do for millions of nodes, so each level of the line
//! keeps its other children's numbers as it last combined them, and a report
//! combines them again from the bottom up. That costs some 1.5% of a
//! search's time, so a search keeps its line only while it reports, or when
//! asked (`keep_line`).

use std::cmp::Reverse;
use std::collections::TryReserveError;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use crate::clock::Instant;

use shakmaty::Color;

use self::chess::{Shared, State, Step};
use self::estimate::Signs;
use self::learned::Kind;
pub use self::learned::Marks;
use self::patience::{Spent, Tried};
use crate::board::{Move, Position};
use crate::chess::{Play, ProbeOutcome, Rules};
use crate::distances::Settled;
use crate::model::FEATURES;
use crate::pause::Pause;
use crate::proofs::{Proof, Proofs};
use crate::search::Status;
use crate::table::{self, Known, Table};
use crate::variant;

pub(crate) const INFINITY: u32 = 1 << 30;

/// The highest 50-move counter at which the game goes on.
const LAST: u32 = 99;

/// The depth of a refutation's repetition when it relies on none.
const ANY_LINE: u32 = u32::MAX;

/// Where the table keeps a position's plain moves together.
const GROUP: u64 = 0x2545_f491_4f6c_dd1d;

/// The plies of its line a search keeps for its progress lines.
const LINE: usize = 16;

/// What spreads a seed over all bits (`set_seed`).
const SEED_SPREAD: u64 = 0xD1B5_4A32_D192_ED03;

/// While it shortens a win, a search asks a guide that costs much for this
/// many times the nodes that the last win took, counted as `WON_LEAST` or
/// more, and then goes without it in turns (`turn`).
const ASKS_FOR: u64 = 4;
const WON_LEAST: u64 = 1024;

/// Whether a search that shortens a win found at `won_at` nodes goes without
/// its guide at `nodes`, and the nodes at which that turn ends.
///
/// Asking the guide finds a shorter win sooner. Proving that there is none
/// takes fewer nodes without it, and each is cheaper. Most shorter wins come
/// before `ASKS_FOR` times the last one's nodes, and some much later. So from
/// there on the first three quarters of each doubling go without the guide and
/// the last asks it, which makes about half and half of the time.
fn turn(nodes: u64, won_at: u64) -> (bool, u64) {
    let mut from = won_at.max(WON_LEAST).saturating_mul(ASKS_FOR);
    if nodes < from {
        return (false, from);
    }
    while nodes - from >= from {
        from *= 2;
    }
    let asks = from.saturating_add(from / 4 * 3);
    if nodes < asks {
        (true, asks)
    } else {
        (false, from.saturating_mul(2))
    }
}

/// The bits of a position's hash that pick its slot among the threads' marks
/// (`Store::busy`).
const BUSY_BITS: u32 = 18;

/// How much a child's deciding number grows, in percent of it and by at least
/// a whole one, for each other thread searching below it (`crowd`): at 8
/// threads, 1 proved 1.31 times as fast as 10.
const SPREAD: u64 = 1;

/// Together: the nodes a thread searches after reading what the others found
/// of a position's children before it reads them again (`refresh`). A short
/// search leaves the others little time to find anything, and a child the
/// search goes on to is read anew there. Counted at 4 threads, 16 cut the
/// reads by 85% with as many nodes to a proof; at 8 threads, it proved 1.08
/// times as fast as a read after every child.
const REFRESH_AFTER: u64 = 16;

mod atomic;
mod atomic_ab;
pub mod chess;
mod estimate;
mod fitted;
pub(crate) mod guide;
#[cfg(feature = "known")]
pub mod known;
mod learned;
pub(crate) mod network;
mod patience;

pub use atomic::Guide;
pub use estimate::Estimate;
pub use guide::GuideStep;
pub use network::Networked;

/// What the search needs of a variant's board: its own board, built for
/// speed, whose moves fit in 16 bits as `Move` holds them.
pub trait Board: Clone + Send + Sync {
    /// The position's Zobrist hash, its 50-move counter left out.
    fn hash(&self) -> u64;
    /// The next 32 bits of shakmaty's 128-bit key, which begins with `hash`.
    /// They are worked out from scratch.
    #[cfg(feature = "known")]
    fn tag(&self) -> u32;
    /// The 50-move counter.
    fn halfmoves(&self) -> u32;
    fn turn(&self) -> Color;
    /// The position after a legal move.
    fn play(&self, m: Move) -> Self;
    /// The position after a legal move whose child's hash is known.
    #[inline(always)]
    fn play_known(&self, m: Move, _hash: u64) -> Self {
        self.play(m)
    }
    /// How many pieces stand on the board.
    fn pieces(&self) -> u32;
    /// A legal move in UCI's notation.
    fn uci(&self, m: Move) -> String;
    /// A legal move's place among `PIECE_TO` by the piece that moves, or is
    /// dropped, and its destination: where the history of moves counts it.
    fn piece_to(&self, m: Move) -> usize;
}

/// How many places `Board::piece_to` tells apart: a piece's code, 1 to 6 or
/// 0 for none, and a square.
pub const PIECE_TO: usize = 7 * 64;

/// Where progress lines go instead of standard error.
pub type ProgressSink = Box<dyn FnMut(&serde_json::Value)>;

/// What runs with the search after each progress line while it goes on
/// (`set_progress_hook`).
pub type ProgressHook<'a, V = variant::Atomic> = Box<dyn FnMut(&Dfpn<'_, V>) + 'a>;

/// A search's progress lines: how often, the next one, when the search
/// started, the time and nodes at the last line, and where they go if not
/// to standard error.
struct Progress {
    every: Duration,
    next: Instant,
    started: Instant,
    last: (Instant, u64),
    sink: Option<ProgressSink>,
}

/// The nodes of the first record a search's trace keeps (`keep_trace`).
const TRACE_FROM: u64 = 1 << 16;

/// A search that keeps signs hears what the guide thinks at one node in so
/// many.
const HEARD: u64 = 16;

/// How a search went (`keep_trace`): a record at every doubling of its nodes,
/// and the root's numbers seen since the last one, at their lowest and highest,
/// with the sums of their logarithms and how many there were.
struct Trace {
    next: u64,
    records: Vec<serde_json::Value>,
    low: [u32; 2],
    high: [u32; 2],
    logs: [f64; 2],
    seen: u32,
}

impl Trace {
    fn new() -> Trace {
        Trace {
            next: TRACE_FROM,
            records: Vec::new(),
            low: [INFINITY; 2],
            high: [0; 2],
            logs: [0.0; 2],
            seen: 0,
        }
    }

    fn see(&mut self, (proof, disproof): (u32, u32)) {
        for (i, number) in [proof, disproof].into_iter().enumerate() {
            self.low[i] = self.low[i].min(number);
            self.high[i] = self.high[i].max(number);
            self.logs[i] += f64::from(number.max(1)).ln();
        }
        self.seen += 1;
    }
}

/// A position on the search's line, while the search is below it: which of
/// its children it is below, by its place in `Dfpn::buffers`, and how their
/// numbers combine (`combine`).
#[derive(Clone, Copy, Default)]
struct Level {
    best: usize,
    attacking: bool,
    damp: u32,
    floor: u32,
}

/// Positions a search expands near its root, kept at random for labelling.
pub struct Sampler<P = Position> {
    pub max_depth: usize,
    pub min_pieces: usize,
    /// How many to keep of the attacker's positions, and of the defender's.
    pub keep: usize,
    /// Whether to take only positions that the search expands for the first
    /// time, as far as its table still knows.
    pub first_only: bool,
    /// The proof number of the position being expanded (`guide::today`), as
    /// Atomic's model gives it before any correction, or 0.
    today: f32,
    /// How many positions it chose from, the defender's and the attacker's.
    pub seen: [u64; 2],
    rng: u64,
    /// Each with its depth and that number.
    pub kept: [Vec<(P, usize, f32)>; 2],
}

impl<P: Board> Sampler<P> {
    pub fn new(max_depth: usize, min_pieces: usize, keep: usize, seed: u64) -> Sampler<P> {
        Sampler {
            max_depth,
            min_pieces,
            keep,
            first_only: false,
            today: 0.0,
            seen: [0; 2],
            rng: seed | 1,
            kept: [Vec::new(), Vec::new()],
        }
    }

    /// Reservoir sampling, for each side apart. Inlined where the search
    /// expands a position, as the compiler did by itself before one driver
    /// ran every game's search: with a call there, Atomic searched 0.5%
    /// slower on an M2 in each of the five builds timed, and as fast as
    /// before in the two with this.
    #[inline(always)]
    fn offer(&mut self, pos: &P, attacking: bool, depth: usize) {
        if depth > self.max_depth || (pos.pieces() as usize) < self.min_pieces {
            return;
        }
        let side = usize::from(attacking);
        self.seen[side] += 1;
        if self.kept[side].len() < self.keep {
            self.kept[side].push((pos.clone(), depth, self.today));
            return;
        }
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        let slot = (self.rng % self.seen[side]) as usize;
        if slot < self.keep {
            self.kept[side][slot] = (pos.clone(), depth, self.today);
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct Numbers {
    pub(crate) proof: u32,
    pub(crate) disproof: u32,
}

const WON: Numbers = Numbers {
    proof: 0,
    disproof: INFINITY,
};

const LOST: Numbers = Numbers {
    proof: INFINITY,
    disproof: 0,
};

/// What the search knows about a position on the current line.
#[derive(Clone, Copy)]
pub struct Value {
    numbers: Numbers,
    /// For a refutation: the depth on the line of the earliest repeated
    /// position it relies on, or `ANY_LINE`.
    cycle: u32,
    /// For a refutation: whether it relies on more than one distinct ancestor
    /// on the line (such refutations are never cached in the table).
    multi_cycle: bool,
    /// For a refutation: whether it relies on the 50-move limit.
    fifty: bool,
    /// For an open position, in a game that learns: the balance it started
    /// from (`learned::began`), or 0 if not known.
    began: u8,
}

impl Value {
    pub(crate) const WON: Value = Value::open(WON);
    pub(crate) const DRAWN: Value = Value::open(LOST);
    pub(crate) const DRAWN_FIFTY: Value = Value {
        fifty: true,
        ..Value::DRAWN
    };

    const fn open(numbers: Numbers) -> Value {
        Value {
            numbers,
            cycle: ANY_LINE,
            multi_cycle: false,
            fifty: false,
            began: 0,
        }
    }
}

/// What tables settle at a position's own 50-move counter.
impl From<Settled> for Value {
    fn from(settled: Settled) -> Value {
        match settled {
            Settled::Won { .. } => Value::WON,
            Settled::Refuted { from: 0 } => Value::DRAWN,
            Settled::Refuted { .. } => Value::DRAWN_FIFTY,
        }
    }
}

#[derive(Clone)]
pub struct Child {
    m: Move,
    hash: u64,
    counter: u32,
    value: Value,
    /// The move exploded the defender's king.
    exploded: bool,
    /// A defence after which the attacker explodes the king at once.
    winning: bool,
    /// How often the move proved a position, attacking, or refuted one,
    /// defending: the history heuristic, which breaks ties.
    score: u32,
    /// A defence a sibling's proof has been replayed on.
    simulated: u8,
    /// Starting numbers, which the parent's evaluation scales, rather than
    /// known ones.
    fresh: bool,
    /// Not a move: the attacker's plain moves together, scored only when the
    /// search first wants one of them.
    group: bool,
    /// Persistent multiplicative weight applied to this defender child's
    /// deciding number when `Rules::WEIGHTED_DEFENCE` is true (`1` = neutral).
    pub(super) weight: u8,
}

impl Child {
    #[inline(always)]
    pub(crate) fn is_open(&self) -> bool {
        self.value.numbers.proof != 0 && self.value.numbers.disproof != 0
    }

    #[inline(always)]
    pub(crate) fn is_unconditional_refutation(&self) -> bool {
        self.value.numbers.disproof == 0
            && self.value.cycle == ANY_LINE
            && !self.value.multi_cycle
            && !self.value.fifty
    }

    #[inline(always)]
    pub(crate) fn packed(&self) -> Move {
        self.m
    }

    #[cfg(test)]
    pub(crate) fn is_group(&self) -> bool {
        self.group
    }

    #[cfg(test)]
    pub(crate) fn numbers(&self) -> Numbers {
        self.value.numbers
    }
}

/// What `Dfpn::shorten` found: the shortest win's length, the passes it ran,
/// and whether that length is known to be the shortest, by the search's
/// rules.
pub struct Shortening {
    pub length: u32,
    pub passes: u32,
    pub shortest: bool,
}

/// What a search keeps of what it learns, its table and its proofs, with
/// what the threads that search a position together share about how the
/// search goes (`try_with_threads`).
struct Store {
    table: Table,
    /// The proven positions, in a fixed amount of memory. A proof that comes
    /// out the same whenever it is worked out again (`recomputed`) is not
    /// kept: the attacker exploding the king at once, the defender mated, or
    /// a defence after which every move lets the king be exploded. The search
    /// spots those whenever it scores the move leading there, and proofs
    /// leave out the explosions for the checkers to find. Once the proofs
    /// first fill, a mate in one is not kept either (`drop_mates`), and each
    /// time they fill after that, they drop every proof of at most
    /// `proofs::SHORT` moves (`drop_short`).
    proofs: Proofs,
    /// Whether the proofs keep mates in one: until they first fill, when they
    /// drop them so that the search goes on (`drop_mates`).
    mates_kept: AtomicBool,
    /// How many threads search together: one for a search alone, which needs
    /// none of the rest.
    threads: usize,
    /// The nodes the threads have searched, as each adds its own now and then.
    nodes: AtomicU64,
    /// Stops every thread at its next look at the clock: set when one settles
    /// the root, or the budget, the deadline, the stop flag or the proofs end
    /// the search.
    stop: AtomicBool,
    /// Whether the proofs filled their memory, which stops the search.
    full: AtomicBool,
    /// The nodes searched when the proofs dropped their mates in one.
    mates_dropped: Mutex<Option<u64>>,
    /// How many times the proofs have dropped their short proofs
    /// (`drop_short`): once they have, the search and a proof's walk work
    /// one out again where they need it (`short_proof`).
    short_drops: AtomicU64,
    /// The root's numbers as the thread that settled it left them.
    settled: Mutex<Option<Numbers>>,
    /// Lets a thread drop the mates in one, or rebuild or drop the table's
    /// filter, while the others wait, as these move what they read.
    pause: Pause,
    /// Together: how many threads search below each position, by its hash
    /// (`crowded`); none for a search alone.
    busy: Vec<AtomicU16>,
    /// What the placements searched have taught, in a game that learns.
    cells: learned::Cells,
}

/// A thread's part in a search together, from before it starts: when it
/// ends, the pause no longer waits for it, and if it panicked, the others
/// stop too, and the search fails with it once they end.
struct Part<'s>(&'s Store);

impl<'s> Part<'s> {
    fn new(store: &'s Store) -> Part<'s> {
        store.pause.enter();
        Part(store)
    }
}

impl Drop for Part<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.stop.store(true, Relaxed);
        }
        self.0.pause.leave();
    }
}

/// What a thread that helps a search takes from it: all but its own state.
struct Settings<'a, V: Rules> {
    attacker: Color,
    variant: Shared<'a, V>,
    deadline: Instant,
    stop: Option<&'a AtomicBool>,
    limit: u64,
    drop_mates_at: usize,
    most: Option<u32>,
    /// Whether tablebase wins are played out (`true` by default: distance to
    /// mate; `false` under `--tablebase-wins`).
    exact: bool,
    /// Optional piece-count cap for DTZ-guided mate playout (`None` = all
    /// loaded DTZ pieces, `Some(0)` = disabled).
    playout_pieces: Option<u32>,
    root_attacking: bool,
}

// By hand, as a derive would ask the variant itself to be `Clone`.
impl<V: Rules> Clone for Settings<'_, V> {
    fn clone(&self) -> Self {
        Settings {
            attacker: self.attacker,
            variant: self.variant.clone(),
            deadline: self.deadline,
            stop: self.stop,
            limit: self.limit,
            drop_mates_at: self.drop_mates_at,
            most: self.most,
            exact: self.exact,
            playout_pieces: self.playout_pieces,
            root_attacking: self.root_attacking,
        }
    }
}

pub struct Dfpn<'a, V: Rules = variant::Atomic> {
    attacker: Color,
    #[cfg(feature = "known")]
    bounds: Option<&'a dyn known::Known>,
    /// Moves that the root leaves out, and then the root's key.
    #[cfg(feature = "known")]
    without: Vec<Move>,
    #[cfg(feature = "known")]
    avoided: Option<u64>,
    /// What this thread keeps for the variant.
    var: State<'a, V>,
    /// The table and the proofs, which other threads may share.
    store: Arc<Store>,
    /// Whether other threads search with this one, sharing its store.
    together: bool,
    /// Together: the nodes this thread has added to the store's, and the
    /// entries it has stored in the table since it last added them (`flush`).
    flushed: u64,
    puts: usize,
    /// Whether the table's filter is read, as this thread last took it from
    /// the table (`Table::filtering`): after each change it made, and after
    /// waiting while another thread made one.
    filtering: bool,
    path: Vec<u64>,
    /// Each depth's children, kept between expansions to spare allocations, and
    /// while the search is below them on the part of the line that it keeps
    /// (`mid_below`).
    buffers: Vec<Vec<Child>>,
    /// One bit, by hash, for each position on the line that the moves being
    /// scored could repeat (`mark_repetitions`): a clear bit spares
    /// `repeated` its walk back along the line.
    repetitions: [u64; 16],
    deadline: Instant,
    /// Set from outside to stop the search, as its deadline does.
    stop: Option<&'a AtomicBool>,
    /// The node budget, checked at every node so that it repeats exactly.
    limit: u64,
    /// The node at which one of the attacker's moves on the line gives way to
    /// the next best (`patience`).
    turn_ends: u64,
    /// Lists for `Tried`, kept from one position to the next.
    spare: Vec<Vec<Tried>>,
    /// The proofs filled their memory, which stopped the search.
    full: bool,
    /// The proofs taken at which they drop their mates in one, if before they
    /// fill: for tests of the search after.
    drop_mates_at: usize,
    /// When and how to print progress lines, if at all.
    progress: Option<Progress>,
    hook: Option<ProgressHook<'a, V>>,
    /// How the search went, when it keeps that (`keep_trace`).
    trace: Option<Trace>,
    /// The signs of what the search still needs, when it keeps them
    /// (`keep_estimate`, `keep_trace`), the fewest nodes of a visit to a
    /// position that they count, at the most when it doesn't, whether they
    /// are for an estimate, and whether progress lines tell it.
    signs: Option<Box<Signs>>,
    heavy: u64,
    estimating: bool,
    live: bool,
    /// The root's proof and disproof numbers as the search last combined them.
    root: (u32, u32),
    /// Whether the search keeps its line and its root moves' nodes: while it
    /// reports, or when asked (`keep_line`).
    keeping: bool,
    /// The first `LINE` plies of the search's line, `line_len` of them now,
    /// from `line_root` (`Level`), and the line that the search stopped on.
    levels: [Level; LINE],
    line_len: usize,
    line_root: Option<V::Board>,
    stopped_on: Option<(Vec<String>, Vec<u32>)>,
    /// This thread's nodes below each root move searched.
    root_moves: Vec<(Move, u64)>,
    /// The highest root proof number a progress line has reported.
    peak: u32,
    /// The perturbation's seed, spread over all bits; 0 for none.
    seed: u64,
    /// The most attacker moves a win may take, if limited.
    pub(crate) most: Option<u32>,
    /// Whether tablebase wins are played out (`true` by default: distance to
    /// mate; `false` under `--tablebase-wins`).
    exact: bool,
    /// Optional piece-count cap for DTZ-guided mate playout (`None` = all
    /// loaded DTZ pieces, `Some(0)` = disabled).
    playout_pieces: Option<u32>,
    /// Whether the attacker is to move at the root, which tells the line's
    /// attacker moves from its plies.
    root_attacking: bool,
    pub nodes: u64,
    pub stopped: bool,
    /// The nodes searched when the proofs dropped their mates in one.
    pub mates_dropped: Option<u64>,
    /// The root's proof and disproof numbers when the search last stopped.
    pub root_numbers: Option<(u32, u32)>,
    /// Expanded positions kept for labelling, when sampling.
    pub sampler: Option<Sampler<V::Board>>,
    /// Whether to keep the features of the next expanded position, once.
    pub record: bool,
    pub recorded: Option<[f32; FEATURES]>,
    /// For tests: whether each short proof found is checked against the
    /// search that works one out again (`check_short`), and how many were.
    #[cfg(test)]
    checking: bool,
    #[cfg(test)]
    checked: u64,
}

impl<'a, V: Rules> Dfpn<'a, V> {
    /// A search for `attacker`'s wins, with a table and proofs of these
    /// megabytes, for `threads` threads that search together, sharing the
    /// table and the proofs: this search is one of them, and starts the
    /// others for each `solve`, each with a seed of its own. Unless the
    /// memory cannot be had, as a browser may refuse it.
    fn with_threads(
        attacker: Color,
        variant: Shared<'a, V>,
        deadline: Instant,
        (table_mb, proofs_mb): (usize, usize),
        threads: usize,
    ) -> Result<Dfpn<'a, V>, TryReserveError> {
        let threads = threads.max(1);
        let shared = threads > 1;
        let table = Table::new(table_mb, shared)?;
        let proofs = Proofs::new(proofs_mb, shared)?;
        Dfpn::from_tables(attacker, variant, deadline, table, proofs, threads)
    }

    /// As `with_threads`, with exact table cluster and proof place counts.
    #[cfg(not(target_arch = "wasm32"))]
    fn with_threads_exact(
        attacker: Color,
        variant: Shared<'a, V>,
        deadline: Instant,
        table_clusters: usize,
        proofs_places: usize,
        threads: usize,
    ) -> Result<Dfpn<'a, V>, TryReserveError> {
        let threads = threads.max(1);
        let shared = threads > 1;
        let table = Table::with_clusters(table_clusters, shared)?;
        let proofs = Proofs::with_places(proofs_places, shared)?;
        Dfpn::from_tables(attacker, variant, deadline, table, proofs, threads)
    }

    /// A separate, single-thread search for repeated short looks. Only the
    /// guide and caches in `shared` survive clearing its small tables.
    fn small_search(
        &self,
        shared: Shared<'a, V>,
        cells: learned::Cells,
    ) -> Result<Self, TryReserveError> {
        let table = Table::with_clusters(1 << 10, false)?;
        let proofs = Proofs::with_places(1 << 12, false)?;
        let mut search = Dfpn::from_tables(self.attacker, shared, self.deadline, table, proofs, 1)?;
        let store = Arc::get_mut(&mut search.store).expect("one thread has it");
        store.cells = cells;
        Ok(search)
    }

    fn from_tables(
        attacker: Color,
        variant: Shared<'a, V>,
        deadline: Instant,
        table: Table,
        proofs: Proofs,
        threads: usize,
    ) -> Result<Dfpn<'a, V>, TryReserveError> {
        let shared = threads > 1;
        let store = Store {
            table,
            proofs,
            mates_kept: AtomicBool::new(V::DROPS_SHORT),
            threads,
            nodes: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            full: AtomicBool::new(false),
            mates_dropped: Mutex::new(None),
            short_drops: AtomicU64::new(0),
            settled: Mutex::new(None),
            pause: Pause::new(),
            busy: if shared { busy_slots()? } else { Vec::new() },
            cells: learned::Cells::new(V::LEARNS)?,
        };
        let settings = Settings {
            attacker,
            variant,
            deadline,
            stop: None,
            limit: u64::MAX,
            drop_mates_at: usize::MAX,
            most: None,
            exact: true,
            playout_pieces: None,
            root_attacking: true,
        };
        Ok(Dfpn::with_store(Arc::new(store), settings))
    }

    /// A search with these settings and a state of its own, which keeps what
    /// it learns in `store`.
    fn with_store(store: Arc<Store>, settings: Settings<'a, V>) -> Dfpn<'a, V> {
        Dfpn {
            attacker: settings.attacker,
            #[cfg(feature = "known")]
            bounds: None,
            #[cfg(feature = "known")]
            without: Vec::new(),
            #[cfg(feature = "known")]
            avoided: None,
            var: State::new(settings.variant),
            together: store.threads > 1,
            filtering: store.table.filtering(),
            store,
            flushed: 0,
            puts: 0,
            path: Vec::new(),
            buffers: Vec::new(),
            repetitions: [0; 16],
            deadline: settings.deadline,
            stop: settings.stop,
            limit: settings.limit,
            turn_ends: u64::MAX,
            spare: Vec::new(),
            full: false,
            drop_mates_at: settings.drop_mates_at,
            progress: None,
            hook: None,
            trace: None,
            signs: None,
            heavy: u64::MAX,
            estimating: false,
            live: false,
            root: (1, 1),
            keeping: false,
            levels: [Level::default(); LINE],
            line_len: 0,
            line_root: None,
            stopped_on: None,
            root_moves: Vec::new(),
            peak: 0,
            seed: 0,
            most: settings.most,
            exact: settings.exact,
            playout_pieces: settings.playout_pieces,
            root_attacking: settings.root_attacking,
            nodes: 0,
            stopped: false,
            mates_dropped: None,
            root_numbers: None,
            sampler: None,
            record: false,
            recorded: None,
            #[cfg(test)]
            checking: false,
            #[cfg(test)]
            checked: 0,
        }
    }

    /// What a thread that helps this search takes from it.
    fn settings(&self) -> Settings<'a, V> {
        Settings {
            attacker: self.attacker,
            variant: self.var.shared(),
            deadline: self.deadline,
            stop: self.stop,
            limit: self.limit,
            drop_mates_at: self.drop_mates_at,
            most: self.most,
            exact: self.exact,
            playout_pieces: self.playout_pieces,
            root_attacking: self.root_attacking,
        }
    }

    /// Has the table hold half again as many entries in its memory, for a
    /// search that is very short of it (`cramped`), where the game allows it
    /// (`Rules::COMPACT_TABLE`). Only before the first search.
    pub fn compact_table(&mut self) -> Result<(), TryReserveError> {
        if !V::COMPACT_TABLE {
            return Ok(());
        }
        let store = Arc::get_mut(&mut self.store).expect("no thread searches yet");
        store.table.compact()
    }

    /// Searches for a win of `attacker`, who need not be the side to move.
    pub fn set_attacker(&mut self, attacker: Color) {
        self.attacker = attacker;
    }

    /// The side whose win the search looks for.
    pub fn attacker(&self) -> Color {
        self.attacker
    }

    /// The current depth in plies below the root.
    #[inline(always)]
    pub(crate) fn depth(&self) -> usize {
        self.path.len()
    }

    /// The spread perturbation seed, or 0 for none.
    #[inline(always)]
    pub(crate) fn seed(&self) -> u64 {
        self.seed
    }

    /// Perturbs the search: each position's step moves by up to 1% either
    /// way, by the position and the seed (a model's through its odds). 0
    /// leaves it alone.
    pub fn set_seed(&mut self, seed: u64) {
        self.seed = seed.wrapping_mul(SEED_SPREAD);
    }

    /// Stops the search after `nodes` nodes as well as at the deadline: unlike
    /// a time limit, a node budget gives the same search on any machine.
    pub fn set_limit(&mut self, nodes: u64) {
        self.limit = nodes;
    }

    /// Stops the search at `deadline` instead of the one it was made with.
    pub fn set_deadline(&mut self, deadline: Instant) {
        self.deadline = deadline;
    }

    /// Stops the search once `stop` is set, as at the deadline: for a search
    /// that another thread ends.
    pub fn set_stop(&mut self, stop: &'a AtomicBool) {
        self.stop = Some(stop);
    }

    /// Accepts only wins in at most `moves` attacker moves.
    pub fn set_most(&mut self, moves: u32) {
        self.most = Some(moves);
    }

    /// Says whether the limit on the moves lies below a win that is known, as in
    /// the passes of `shorten`, and returns what was said before. Most such
    /// searches end without a win, which Antichess's settles sooner for it.
    pub fn set_below_win(&mut self, below: bool) -> bool {
        <V::Aid as crate::chess::Aid<V>>::set_below_win(&mut self.var.aid, below)
    }

    /// Whether the limit lies below a win that is known (`set_below_win`).
    #[inline(always)]
    fn below_win(&self) -> bool {
        <V::Aid as crate::chess::Aid<V>>::below_win(&self.var.aid)
    }

    /// How much dearer than the second best a child may get, as a share of it,
    /// before the search turns to that one. Where a longer win is known most
    /// visits are to positions searched before, and the more so near the limit.
    /// A search short of moves (`Aid::short`) learns little from turning to
    /// another of the attacker's.
    #[inline(always)]
    fn room(&self, attacking: bool, remaining: u32) -> (u32, u32) {
        let near = remaining < NEAR;
        if !self.below_win() {
            (1, V::EPSILON)
        } else if attacking && <V::Aid as crate::chess::Aid<V>>::short(&self.var.aid) {
            (if near { 8 } else { 2 }, 1)
        } else {
            (1, if near { 1 } else { V::EPSILON })
        }
    }

    /// Whether the attacker certainly can't win in the `left` moves it has.
    #[inline(always)]
    fn out_of_moves(&self, pos: &V::Board, left: u32) -> bool {
        self.exact && left < 16 && V::cannot_win_within(pos, self.attacker, left, self.below_win())
    }

    /// Plays tablebase wins out rather than count them as won where they are
    /// reached, so that every line of a win ends in a mate or variant win and
    /// proofs check without tablebases (the default).
    pub fn set_exact(&mut self) {
        self.exact = true;
    }

    /// Controls whether verified tablebase wins at zeroing boundaries
    /// (`halfmoves == 0`) stop the search immediately as terminal leaves
    /// (`--tablebase-wins`). Off by default (distance to mate).
    pub fn set_tablebase_wins(&mut self, enable: bool) {
        self.exact = !enable;
    }

    /// Whether verified tablebase wins stop the search immediately.
    pub fn tablebase_wins(&self) -> bool {
        !self.exact
    }

    /// Caps DTZ-guided mate playout at `max_pieces` (`None` = all loaded DTZ
    /// piece counts, `Some(0)` = disabled).
    pub fn set_tablebase_playout(&mut self, max_pieces: Option<u32>) {
        self.playout_pieces = max_pieces;
    }

    /// The piece-count cap for DTZ-guided mate playout (`None` = all loaded).
    pub fn tablebase_playout(&self) -> Option<u32> {
        self.playout_pieces
    }

    /// Prints a progress line every `every` (see `report`), keeping the
    /// search's line for it.
    pub fn set_progress(&mut self, every: Duration) {
        let now = Instant::now();
        self.keeping = true;
        self.progress = Some(Progress {
            every,
            next: now + every,
            started: now,
            last: (now, self.nodes),
            sink: None,
        });
    }

    /// Hands each progress line to `sink` instead of printing it: the
    /// browser build passes them to its page.
    pub fn set_progress_sink(&mut self, every: Duration, sink: ProgressSink) {
        self.set_progress(every);
        if let Some(progress) = &mut self.progress {
            progress.sink = Some(sink);
        }
    }

    /// Runs `hook` with the search after each progress line, unless the
    /// search has stopped: for what reads its proofs while it goes on, as
    /// the browser build writes a shorter win's proof for its page.
    pub fn set_progress_hook(&mut self, hook: ProgressHook<'a, V>) {
        self.hook = Some(hook);
    }

    /// Keeps the search's line without reporting it, for `line` once the
    /// search stops.
    pub fn keep_line(&mut self) {
        self.keeping = true;
    }

    /// Keeps how the search goes, for `take_trace`: a record at every doubling
    /// of its nodes, with the signs that estimates are learnt from. It takes
    /// little more time and changes no search.
    pub fn keep_trace(&mut self) {
        self.keep_signs();
        self.trace = Some(Trace::new());
    }

    /// Keeps the signs that `estimate` reads and, `live`, that progress lines
    /// tell from as well (`report`). It takes little more time and changes no
    /// search.
    pub fn keep_estimate(&mut self, live: bool) {
        self.keep_signs();
        self.estimating = true;
        self.live = live;
    }

    /// Whether there are estimates for the game (`estimate`), and for searches
    /// with a limit on the moves.
    pub fn estimates(limited: bool) -> bool {
        fitted::model(V::NAME, limited).is_some()
    }

    /// What the search still needs, if it keeps the signs of that
    /// (`keep_estimate`): none early in the search, once its root is settled,
    /// without a guide, or for a game that has none (`estimates`). They were
    /// learnt from searches with the game's own guide, and tell little of
    /// others. With several threads, the first one's part of the search tells.
    pub fn estimate(&self) -> Option<Estimate> {
        if !self.estimating {
            return None;
        }
        let nodes = if self.together {
            self.store.nodes.load(Relaxed)
        } else {
            self.nodes
        };
        let settled = |(proof, disproof)| proof == 0 || disproof == 0;
        if self.root_numbers.is_some_and(settled) {
            return None;
        }
        let signs = self.signs.as_ref()?.now()?;
        let model = fitted::model(V::NAME, self.most.is_some())?;
        Some(model.estimate(&signs, nodes))
    }

    /// Keeps the signs of what the search still needs, with the line that
    /// gives the root's numbers at any moment.
    fn keep_signs(&mut self) {
        self.keeping = true;
        self.signs = Some(Box::default());
    }

    /// The records kept so far (`keep_trace`), the last where the search
    /// stopped without a win, and keeps no more.
    ///
    /// Each has the nodes, the root's proof and disproof numbers rebuilt from
    /// the line (`root_now`), as pairs their geometric mean, lowest and highest
    /// since the last record, seen every 1,024 nodes, and, as a progress line
    /// has them (`report`), the moves open along the line, the root move
    /// searched most with its share of this thread's nodes, and how full the
    /// table and the proofs are. Nothing in it depends on the clock, so with
    /// one thread and a node limit a trace repeats exactly.
    pub fn take_trace(&mut self) -> Vec<serde_json::Value> {
        if self.trace.as_ref().is_some_and(|trace| trace.seen > 0)
            && self.root_numbers.is_none_or(|(proof, _)| proof != 0)
        {
            self.record_trace(if self.together {
                self.store.nodes.load(Relaxed)
            } else {
                self.nodes
            });
        }
        self.trace
            .take()
            .map_or_else(Vec::new, |trace| trace.records)
    }

    /// How many attacker moves the proven win takes, if one is found in time.
    pub fn solve(&mut self, root: &V::Pos) -> Option<u32> {
        self.stopped_on = None;
        self.root_moves.clear();
        self.peak = 0;
        self.flushed = self.flushed.min(self.nodes);
        // The search settles a position that has ended before reaching it;
        // a root that has ended, such as a sampled defender position, is
        // settled here, for the attacker as set.
        match V::status(root, self.attacker) {
            Status::Won => {
                self.add_proof(V::Board::of(root).hash(), Proof::FINISHED);
                self.root_numbers = Some((0, INFINITY));
                return Some(0);
            }
            Status::Over => {
                self.root_numbers = Some((INFINITY, 0));
                return None;
            }
            Status::Open => {}
        }
        self.root_attacking = shakmaty::Position::turn(root) == self.attacker;
        let begun = shakmaty::Board::new();
        let home = shakmaty::Position::board(root)
            .iter()
            .filter(|&(square, piece)| begun.piece_at(square) == Some(piece))
            .count() as u32;
        let root = V::Board::of(root);
        #[cfg(feature = "known")]
        {
            self.avoided = (!self.without.is_empty()).then(|| root.hash());
        }
        #[cfg(feature = "known")]
        if self.root_attacking
            && let Some(bounds) = self.bounds.and_then(|b| b.bounds(root.hash()))
            && bounds.tag == root.tag()
            && let Some(value) = bounds.value(root.halfmoves(), self.remaining(0))
            && (self.without.is_empty() || value.numbers.proof != 0)
        {
            self.root_numbers = Some((value.numbers.proof, value.numbers.disproof));
            return bounds.win.filter(|_| value.numbers.proof == 0);
        }
        self.line_root = Some(root.clone());
        let aid = &mut self.var.aid;
        <V::Aid as crate::chess::Aid<V>>::begins(aid, &root, self.attacker, self.most);
        if self.signs.is_some() {
            let value = V::view(self, &root);
            let begins = estimate::Root {
                hash: root.hash(),
                pieces: root.pieces(),
                home,
                value: if self.root_attacking { value } else { -value },
                most: self.most,
            };
            if let Some(signs) = &mut self.signs {
                signs.begin(self.nodes, begins);
            }
            self.heavy = Signs::least(self.nodes);
        }
        let numbers = if self.together {
            self.search_together(&root)
        } else {
            self.mid(&root, INFINITY, INFINITY).numbers
        };
        self.root_numbers = Some((numbers.proof, numbers.disproof));
        // Once the proofs are full, a win may rest on a proof never kept.
        if numbers.proof != 0 || self.full {
            return None;
        }
        // One kept can be longer than the limit where tables that came later
        // settle the root.
        self.proof_within(root.hash(), root.halfmoves(), self.remaining(0))
            .or_else(|| V::recomputed(self, &root))
            .map(|proof| proof.length)
    }

    /// Searches the root with the other threads until one of them settles it
    /// or they stop: this thread with its own seed, each other with another.
    /// Returns the root's numbers as the thread that settled it left them,
    /// else as this one did.
    fn search_together(&mut self, root: &V::Board) -> Numbers {
        let store = Arc::clone(&self.store);
        store.nodes.store(self.nodes, Relaxed);
        store.stop.store(false, Relaxed);
        *lock(&store.settled) = None;
        self.flushed = self.nodes;
        self.puts = 0;
        let settings = self.settings();
        let numbers = std::thread::scope(|scope| {
            let mut helpers = Vec::new();
            for thread in 1..store.threads {
                let part = Part::new(&store);
                let (shared, seed, settings) = (Arc::clone(&store), self.seed, settings.clone());
                let helper = std::thread::Builder::new().stack_size(crate::STACK);
                // A thread that cannot start drops its part: the others search
                // without it.
                #[cfg(feature = "known")]
                let (bounds, without, avoided) = (self.bounds, self.without.clone(), self.avoided);
                let started = helper.spawn_scoped(scope, move || {
                    let _part = part;
                    let mut search = Dfpn::with_store(shared, settings);
                    #[cfg(feature = "known")]
                    {
                        search.bounds = bounds;
                        search.without = without;
                        search.avoided = avoided;
                    }
                    search.seed = seed.wrapping_add(SEED_SPREAD.wrapping_mul(thread as u64));
                    let numbers = search.search_root(root);
                    (numbers, search.var)
                });
                helpers.extend(started.ok());
            }
            let numbers = {
                let _part = Part::new(&store);
                self.search_root(root)
            };
            // Joined, as the scope's end does not: it waits for the threads'
            // work, and a thread joined has exited too, which the browser
            // build's next spawn may wait for (web/worker.js).
            for helper in helpers {
                match helper.join() {
                    Ok((_, state)) => self.var.gather(state),
                    Err(panic) => std::panic::resume_unwind(panic),
                }
            }
            numbers
        });
        // The others may have changed the filter after this thread left.
        self.filtering = store.table.filtering();
        self.nodes = store.nodes.load(Relaxed);
        self.full = store.full.load(Relaxed);
        if self.mates_dropped.is_none() {
            self.mates_dropped = *lock(&store.mates_dropped);
        }
        let settled = lock(&store.settled).take();
        self.stopped = settled.is_none();
        settled.unwrap_or(numbers)
    }

    /// One thread's search of the root among others: once it settles the
    /// root, they stop.
    fn search_root(&mut self, root: &V::Board) -> Numbers {
        let numbers = self.mid(root, INFINITY, INFINITY).numbers;
        self.flush();
        if numbers.proof == 0 || numbers.disproof == 0 {
            lock(&self.store.settled).get_or_insert(numbers);
            self.store.stop.store(true, Relaxed);
        }
        numbers
    }

    /// Together: adds this thread's nodes since it last did to the store's,
    /// and its entries to the table's count of them, and returns every
    /// thread's nodes.
    fn flush(&mut self) -> u64 {
        let new = self.nodes - self.flushed;
        self.flushed = self.nodes;
        let puts = std::mem::take(&mut self.puts);
        self.table().count(puts);
        self.store.nodes.fetch_add(new, Relaxed) + new
    }

    /// After a win of `length`, found at `won_at` nodes, searches again with a
    /// limit one below the last win's length, so that the tables and proofs
    /// carry over: a position with so many moves left is the same problem
    /// whatever the root's limit, and stored proofs count wherever they fit.
    /// Calls `improved` after each shorter win, with the search and its
    /// length. Stops when the budget ends, the proofs fill, or a pass settles
    /// that no shorter win exists.
    pub fn shorten(
        &mut self,
        root: &V::Pos,
        mut length: u32,
        mut won_at: u64,
        mut improved: impl FnMut(&Self, u32),
    ) -> Shortening {
        let mut passes = 0;
        // The signs told of the search for a first win.
        self.signs = None;
        self.heavy = u64::MAX;
        <V::Aid as crate::chess::Aid<V>>::set_shortening(&mut self.var.aid, true);
        let below = self.set_below_win(true);
        let outcome = loop {
            if length <= 1 {
                // No win is shorter than one move.
                break Shortening {
                    length,
                    passes,
                    shortest: true,
                };
            }
            self.set_most(length - 1);
            passes += 1;
            match self.solve_in_turns(root, won_at) {
                Some(shorter) if shorter < length => {
                    length = shorter;
                    won_at = self.nodes;
                    improved(self, shorter);
                }
                found => {
                    debug_assert!(found.is_none(), "a win over its limit");
                    let shortest = !self.stopped
                        && !self.full
                        && self.root_numbers.is_some_and(|(_, disproof)| disproof == 0);
                    break Shortening {
                        length,
                        passes,
                        shortest,
                    };
                }
            }
        };
        <V::Aid as crate::chess::Aid<V>>::set_shortening(&mut self.var.aid, false);
        self.set_below_win(below);
        outcome
    }

    /// A pass of `shorten`, as `solve` searches it, but with a guide that
    /// costs much (`Aid::set_quiet`) in turns that ask it and that go without
    /// it (`turn`). Each is a search of its own that goes on from what the
    /// tables hold.
    fn solve_in_turns(&mut self, root: &V::Pos, won_at: u64) -> Option<u32> {
        let limit = self.limit;
        loop {
            let (quiet, ends) = turn(self.nodes, won_at);
            if !<V::Aid as crate::chess::Aid<V>>::set_quiet(&mut self.var.aid, quiet) {
                return self.solve(root);
            }
            self.limit = limit.min(ends);
            let found = self.solve(root);
            self.limit = limit;
            let turn_over = self.stopped && !self.full && (ends..limit).contains(&self.nodes);
            if !turn_over {
                return found;
            }
            self.clear_stopped(Duration::ZERO);
        }
    }

    /// Forgets everything the search has learned, its table and its proofs,
    /// so that the next `solve` starts afresh: between solves, when no other
    /// thread shares the store.
    pub fn clear(&mut self) {
        self.clear_but_lessons();
        let store = Arc::get_mut(&mut self.store).expect("no thread searches between solves");
        store.cells.clear();
    }

    /// As `clear`, but the next `solve` still goes by what this one was taught
    /// (`learned`), for a position related to the one before.
    pub fn clear_but_lessons(&mut self) {
        let store = Arc::get_mut(&mut self.store).expect("no thread searches between solves");
        store.table.clear();
        store.proofs.clear();
        *store.mates_kept.get_mut() = V::DROPS_SHORT;
        *store.full.get_mut() = false;
        *store.short_drops.get_mut() = 0;
        *lock(&store.mates_dropped) = None;
        self.filtering = store.table.filtering();
        self.full = false;
        self.mates_dropped = None;
        self.forget_root();
    }

    /// Forgets how the last `solve` went, but not what its tables hold.
    fn forget_root(&mut self) {
        self.stopped = false;
        self.root_numbers = None;
        if let Some(signs) = &mut self.signs {
            **signs = Signs::default();
        }
        self.var.clear();
    }

    /// The proofs kept, and the most the proofs' memory takes.
    pub fn proofs_kept(&self) -> (usize, usize) {
        (self.proofs().taken(), self.proofs().room())
    }

    /// Has the proofs drop their mates in one once they hold this share of
    /// their room, rather than when they fill: for tests of the search after.
    pub fn set_drop_mates_at(&mut self, share: f64) {
        if !V::DROPS_SHORT {
            return;
        }
        self.drop_mates_at = (self.proofs().room() as f64 * share) as usize;
        if self.drop_mates_at == 0 {
            self.drop_mates();
        }
    }

    /// Whether the search stopped because its proofs filled their memory.
    pub fn proofs_full(&self) -> bool {
        self.full
    }

    /// How many times the proofs have dropped their short proofs
    /// (`drop_short`).
    pub fn short_drops(&self) -> u64 {
        self.store.short_drops.load(Relaxed)
    }

    /// Clears the `stopped` flag so a paused search can continue from its
    /// existing table and proofs, shifting any active progress clock forward by
    /// `paused` so reporting intervals carry across slices and reported elapsed
    /// time and node rates exclude pause overhead.
    pub fn clear_stopped(&mut self, paused: Duration) {
        self.stopped = false;
        self.store.stop.store(false, Relaxed);
        if let Some(progress) = &mut self.progress {
            progress.started += paused;
            progress.last.0 += paused;
            progress.next += paused;
        }
    }

    /// Exact table cluster count and proof place count allocated by this
    /// search.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn geometry(&self) -> (usize, usize) {
        (self.store.table.clusters_len(), self.store.proofs.places())
    }

    /// Whether the search still keeps mates in one in `proofs`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn mates_kept_flag(&self) -> bool {
        self.mates_kept()
    }

    /// Streams the search's table, proofs, move history, and any persistent
    /// aid cache to `out`. Must be called between `solve` calls when no helper
    /// threads are running.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn write_checkpoint_body(
        &self,
        out: &mut impl std::io::Write,
    ) -> std::io::Result<()> {
        self.store.table.write_entries(out)?;
        self.store.proofs.write_entries(out)?;
        self.store.cells.write(out)?;
        self.var.write_checkpoint(out)
    }

    /// Restores the search's table, proofs, move history, aid cache, and store
    /// flags from `input`, rebuilding or dropping the table's Bloom filter to
    /// match. Must be called before `solve` when no helper threads are running.
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read_checkpoint_body(
        &mut self,
        input: &mut impl std::io::Read,
        saved_clusters: usize,
        saved_places: usize,
        expected_proofs: usize,
        skip_table: bool,
        nodes: u64,
        mates_kept: bool,
        mates_dropped: Option<u64>,
        short_drops: u64,
    ) -> Result<(), String> {
        let store = Arc::get_mut(&mut self.store).expect("no thread searches between solves");
        store
            .table
            .read_entries(input, saved_clusters, skip_table)?;
        store
            .proofs
            .read_entries(input, saved_places, expected_proofs)?;
        store.cells.read_from(input)?;
        self.var.read_checkpoint(input)?;
        let filtering = store
            .table
            .rebuild_filter(store.proofs.checks(), store.proofs.taken());
        *store.mates_kept.get_mut() = V::DROPS_SHORT && mates_kept;
        *store.short_drops.get_mut() = short_drops;
        *store.full.get_mut() = false;
        *store.stop.get_mut() = false;
        *store.nodes.get_mut() = nodes;
        *lock(&store.mates_dropped) = mates_dropped;
        self.filtering = filtering;
        self.nodes = nodes;
        self.flushed = nodes;
        self.mates_dropped = mates_dropped;
        self.full = false;
        self.stopped = false;
        if let Some(progress) = &mut self.progress {
            let now = Instant::now();
            progress.started = now;
            progress.last = (now, nodes);
            progress.next = now + progress.every;
        }
        Ok(())
    }

    /// Checks wall-clock deadline, node limit, and external stop flag right
    /// away (used inside DTZ playouts where each node is heavier than a normal
    /// df-pn expansion).
    #[inline]
    pub(crate) fn check_deadline(&mut self) -> bool {
        if self.together && self.store.pause.check() {
            self.filtering = self.table().filtering();
        }
        if self.stopped {
            return true;
        }
        if self.nodes >= self.limit
            || self.stop.is_some_and(|stop| stop.load(Relaxed))
            || self.store.stop.load(Relaxed)
            || Instant::now() >= self.deadline
        {
            self.stopped = true;
            return true;
        }
        false
    }

    fn mid(&mut self, pos: &V::Board, proof_limit: u32, disproof_limit: u32) -> Value {
        let start = self.nodes;
        let hash = pos.hash();
        let counter = pos.halfmoves();
        let remaining = self.remaining(self.path.len());
        // A transposition may have settled the position, or taken it past the
        // limits, since its parent looked.
        if self.proof_within(hash, counter, remaining).is_some() {
            return Value::WON;
        }
        let key = self.key(hash, remaining);
        let known = self.lookup(key, counter, |m| V::mates_with(self, pos, m));
        // A mate in one the table notes comes back won, its disproof number
        // past every limit.
        if let Some(value) = known {
            let numbers = value.numbers;
            if numbers.disproof == 0
                || numbers.proof >= proof_limit
                || numbers.disproof >= disproof_limit
            {
                return value;
            }
        }
        if self.path.is_empty() && self.out_of_moves(pos, remaining) {
            return self.settle(key, counter, Value::DRAWN, 1);
        }
        self.tick();
        let attacking = pos.turn() == self.attacker;
        let level = self.path.len();
        if known.is_none()
            && <V::Aid as crate::chess::Aid<V>>::SETTLES
            && let Some(value) = <V::Aid as crate::chess::Aid<V>>::settle(
                self, pos, hash, attacking, remaining, level,
            )
        {
            return self.settle(key, counter, value, 1);
        }
        // A tablebase win at the root costs no moves. Only after probing
        // it does the attacker need a move. A defender can still play.
        if remaining == 0 && attacking {
            return Value::DRAWN;
        }
        if self.buffers.len() <= level {
            self.buffers.resize_with(level + 1, Vec::new);
        }
        let mut children = std::mem::take(&mut self.buffers[level]);
        if let Some(sampler) = &mut self.sampler {
            sampler.today = 0.0;
        }
        let step = self.score(pos, attacking, remaining, &mut children);
        V::scored(
            self,
            pos,
            attacking,
            known.is_none(),
            remaining,
            &mut children,
        );
        #[cfg(feature = "known")]
        if level == 0 && children.is_empty() && !self.without.is_empty() {
            self.buffers[level] = children;
            return Value::DRAWN;
        }
        if let Some(sampler) = &mut self.sampler
            && (known.is_none() || !sampler.first_only)
        {
            sampler.offer(pos, attacking, self.path.len());
        }
        if children.is_empty() {
            self.buffers[level] = children;
            let value = V::no_moves(self, pos);
            return self.settle(key, counter, value, 1);
        }
        if self.nodes.is_multiple_of(HEARD)
            && let Some(signs) = &mut self.signs
            && let Step::Done(Some(step)) = step
        {
            signs.judge(self.nodes, attacking, step);
        }
        let depth = self.path.len() as u32;
        self.path.push(hash);
        let mut opened = None;
        // Together: this thread's nodes when it last read the children.
        let mut read = self.nodes;
        let (damp, floor) = if self.most.is_some() {
            (1, 1)
        } else {
            V::damp_numbers(pos, attacking, &children)
        };
        let mut probed = if V::WEIGHTED_DEFENCE && !attacking {
            V::load_defence_weights(self, pos, &mut children)
        } else {
            true
        };
        let mut has_weights = V::WEIGHTED_DEFENCE
            && !attacking
            && children.iter().any(|c| c.is_open() && c.weight > 1);
        let dual_and = V::DUAL_AND && !attacking && V::dual_and_active(self);
        // What the attacker's move that led here has taken so far, and what
        // each of the attacker's moves here has.
        let timed = V::PATIENCE > 0 && !attacking;
        let mut spent = if timed {
            Spent::unpack(self.table().work(key, self.filtering))
        } else {
            Spent::default()
        };
        let mut tried = if V::PATIENCE > 0 && attacking {
            self.spare.pop().unwrap_or_default()
        } else {
            Vec::new()
        };
        let (value, best) = loop {
            let (mut value, mut best, mut second, summed, dual_target) = if dual_and {
                if !self.together {
                    if V::WEIGHTED_DEFENCE && has_weights {
                        combine_and_dual::<true>(
                            &children,
                            depth,
                            damp,
                            floor,
                            disproof_limit,
                            V::EPSILON,
                            |_, d| d,
                        )
                    } else {
                        combine_and_dual::<false>(
                            &children,
                            depth,
                            damp,
                            floor,
                            disproof_limit,
                            V::EPSILON,
                            |_, d| d,
                        )
                    }
                } else if V::WEIGHTED_DEFENCE && has_weights {
                    combine_and_dual::<true>(
                        &children,
                        depth,
                        damp,
                        floor,
                        disproof_limit,
                        V::EPSILON,
                        |child, d| self.crowded(child, attacking, d),
                    )
                } else {
                    combine_and_dual::<false>(
                        &children,
                        depth,
                        damp,
                        floor,
                        disproof_limit,
                        V::EPSILON,
                        |child, d| self.crowded(child, attacking, d),
                    )
                }
            } else if !self.together {
                let (v, b, s, st) = if V::WEIGHTED_DEFENCE && !attacking && has_weights {
                    combine::<true>(&children, attacking, depth, damp, floor, |_, d| d)
                } else {
                    combine::<false>(&children, attacking, depth, damp, floor, |_, d| d)
                };
                (v, b, s, st, None)
            } else {
                let (v, b, s, st) = if V::WEIGHTED_DEFENCE && !attacking && has_weights {
                    combine::<true>(&children, attacking, depth, damp, floor, |child, d| {
                        self.crowded(child, attacking, d)
                    })
                } else {
                    combine::<false>(&children, attacking, depth, damp, floor, |child, d| {
                        self.crowded(child, attacking, d)
                    })
                };
                (v, b, s, st, None)
            };
            let still_open =
                (1..INFINITY).contains(&value.numbers.proof) && value.numbers.disproof != 0;
            if timed && still_open {
                spent.highest = spent.highest.max(value.numbers.proof);
            } else if V::PATIENCE > 0 && still_open {
                if tried.is_empty() {
                    tried.extend(children.iter().map(|child| {
                        Tried::new(self.spent(child), child.value.numbers.proof, V::PATIENCE)
                    }));
                }
                (best, second) = self.pick(&children, &tried);
                value.numbers.proof = children[best].value.numbers.proof;
            }
            let numbers = value.numbers;
            if depth == 0 {
                self.root = (numbers.proof, numbers.disproof);
            }
            if numbers.proof == 0
                || numbers.disproof == 0
                || numbers.proof >= proof_limit
                || numbers.disproof >= disproof_limit
                || self.nodes >= self.turn_ends
                || self.stopped
            {
                break (value, best);
            }
            if V::WEIGHTED_DEFENCE && !attacking && !probed && children.len() > 1 {
                match V::probe_defence_weights(
                    self,
                    pos,
                    disproof_limit,
                    self.nodes - start,
                    &mut children,
                ) {
                    ProbeOutcome::Wait => {}
                    ProbeOutcome::Done => probed = true,
                    ProbeOutcome::Updated => {
                        probed = true;
                        has_weights = children.iter().any(|c| c.is_open() && c.weight > 1);
                        if self.stopped {
                            break (value, best);
                        }
                        continue;
                    }
                }
                if self.stopped {
                    break (value, best);
                }
            }
            if V::GROUP.is_some() && children[best].group {
                children.swap_remove(best);
                opened = Some(children.len());
                self.path.pop();
                self.open(pos, remaining, &mut children, step);
                self.path.push(hash);
                tried.clear();
                continue;
            }
            let current = children[best].value.numbers;
            let dearest = widen(second, self.room(attacking, remaining));
            let mut most = dearest;
            let turn_ends = self.turn_ends;
            if V::PATIENCE > 0 && attacking {
                let turn;
                (most, turn) = tried[best].turn(most, V::PATIENCE);
                self.turn_ends = turn_ends.min(self.nodes.saturating_add(turn));
            }
            let (child_proof, child_disproof) = if attacking {
                (
                    proof_limit.min(most),
                    floored_damped_share(
                        disproof_limit,
                        numbers.disproof,
                        current.disproof,
                        best,
                        summed,
                        damp,
                        floor,
                    ),
                )
            } else {
                let target = dual_target.unwrap_or_else(|| disproof_limit.min(dearest));
                let w = if V::WEIGHTED_DEFENCE && has_weights {
                    children[best].weight
                } else {
                    1
                };
                let cd = if w > 1 && target < INFINITY {
                    target
                        .div_ceil(u32::from(w))
                        .max(current.disproof.saturating_add(1))
                        .min(disproof_limit)
                } else {
                    target
                };
                debug_assert!(cd > current.disproof);
                (
                    floored_damped_share(
                        proof_limit,
                        numbers.proof,
                        current.proof,
                        best,
                        summed,
                        damp,
                        floor,
                    ),
                    cd,
                )
            };
            let next = pos.play_known(children[best].m, children[best].hash);
            debug_assert_eq!(next.hash(), children[best].hash);
            // Together, the other threads see this one below the child while
            // it searches there.
            let busy = self.together.then(|| busy_slot(children[best].hash));
            if let Some(slot) = busy {
                self.store.busy[slot].fetch_add(1, Relaxed);
            }
            let began = children[best].value.began;
            if V::LEARNS {
                self.descend(pos, level, children[best].m, began);
            }
            let before = self.nodes;
            let mut value = if self.keeping && level < LINE {
                let ply = Level {
                    best,
                    attacking,
                    damp,
                    floor,
                };
                self.mid_below(ply, &mut children, &next, child_proof, child_disproof)
            } else {
                self.mid(&next, child_proof, child_disproof)
            };
            value.began = began;
            if V::PATIENCE > 0 && attacking {
                self.turn_ends = turn_ends;
                let mut spent = self.spent(&children[best]);
                spent.nodes = spent
                    .nodes
                    .max(tried[best].spent.nodes + self.nodes - before);
                spent.highest = spent.highest.max(tried[best].spent.highest);
                tried[best] = Tried::new(spent, value.numbers.proof, V::PATIENCE);
            }
            if V::LEARNS {
                let plain = opened.is_some_and(|first| best >= first);
                let nodes = self.nodes - before;
                self.learn(level, Kind::of(attacking, plain), nodes, value);
            }
            if let Some(slot) = busy {
                self.store.busy[slot].fetch_sub(1, Relaxed);
            }
            if self.keeping && depth == 0 {
                self.searched(children[best].m, self.nodes - before);
            }
            children[best].value = value;
            let mut closed_child = !children[best].is_open();
            if !attacking && value.numbers.proof == 0 && !self.stopped && !self.full {
                V::defence_proven(self, pos, &next, best, remaining, &mut children);
            }
            if self.together && !self.stopped && self.nodes - read >= REFRESH_AFTER {
                read = self.nodes;
                closed_child |= self.refresh(pos, &mut children);
                tried.clear();
            }
            if V::WEIGHTED_DEFENCE && !attacking && has_weights && closed_child {
                has_weights = normalize_open_weights(&mut children);
            }
        };
        self.path.pop();
        if V::HISTORY && !attacking && value.numbers.disproof == 0 {
            self.credit(pos, children[best].m, false);
        }
        // `combine` already clears cycle dependencies at or below `depth`.
        debug_assert!(value.cycle == ANY_LINE || value.cycle < depth);
        debug_assert!(value.cycle != ANY_LINE || !value.multi_cycle);
        // On clean stop (not proofs-full), flush open spine nodes and opened
        // quiet groups into the table so a resumed search picks up the active
        // path's latest proof/disproof numbers immediately.
        let can_store =
            !self.stopped || (!self.full && (!self.together || !self.store.full.load(Relaxed)));
        if let Some(first) = opened
            && value.numbers.proof != 0
            && can_store
        {
            let plain = &children[first..];
            let proof = plain.iter().map(|child| child.value.numbers.proof).min();
            let disproof = plain
                .iter()
                .map(|child| child.value.numbers.disproof)
                .fold(0, u32::saturating_add);
            if let Some(proof) = proof
                && proof != 0
                && proof < INFINITY
                && disproof != 0
            {
                let numbers = Numbers {
                    proof,
                    disproof: disproof.min(INFINITY - 1),
                };
                self.store(
                    key ^ GROUP,
                    counter,
                    Value::open(numbers),
                    self.nodes - start,
                );
            }
        }
        if value.numbers.proof == 0 {
            V::record_proof(self, pos, hash, &children, attacking);
            debug_assert!(
                self.full
                    || self.proof_within(hash, counter, remaining).is_some()
                    || V::recomputed(self, pos).is_some_and(|proof| proof.length <= remaining),
                "a win without a proof within the moves left"
            );
        } else if can_store {
            let work = self.nodes - start;
            let kept = if value.numbers.disproof == 0 && value.multi_cycle {
                // The refutation holds on this line alone. Forgotten, it would be
                // searched again on every line that comes here, and a closed
                // position has no end of those. So the position stays open, and
                // seems to take twice the work each time.
                let before = known.map_or(0, |value| value.numbers.proof);
                let proof = before
                    .max(u32::try_from(work).unwrap_or(INFINITY))
                    .saturating_mul(2)
                    .min(INFINITY - 1);
                Value::open(Numbers { proof, disproof: 1 })
            } else {
                value
            };
            let began = if V::LEARNS { self.began(level) } else { 0 };
            if timed && self.together {
                // Other threads may have added to it since.
                let now = Spent::unpack(self.table().work(key, self.filtering));
                spent.nodes = spent.nodes.max(now.nodes);
                spent.highest = spent.highest.max(now.highest);
            }
            spent.nodes += work;
            self.keep(key, counter, Value { began, ..kept }, spent);
        }
        if self.heavy < u64::MAX {
            self.follow(hash, self.nodes - start, value.numbers);
        }
        if V::PATIENCE > 0 && attacking {
            tried.clear();
            self.spare.push(tried);
        }
        self.buffers[level] = children;
        value
    }

    /// What an open child has taken so far (`patience`), with its parent last
    /// on the line.
    fn spent(&self, child: &Child) -> Spent {
        if !child.is_open() || child.group {
            return Spent::default();
        }
        let remaining = self.remaining(self.path.len());
        let key = self.key(child.hash, remaining);
        Spent::unpack(self.table().work(key, self.filtering))
    }

    /// The attacker's move to go on with (`patience`), of two alike the one that
    /// seems better, and what the next best counts as.
    fn pick(&self, children: &[Child], tried: &[Tried]) -> (usize, u32) {
        let (mut best, mut score, mut first, mut second) = (0, 0, u32::MAX, u32::MAX);
        for (index, (child, tried)) in children.iter().zip(tried).enumerate() {
            let worth = if self.together {
                self.crowded(child, true, tried.worth)
            } else {
                tried.worth
            };
            if worth < first || worth == first && child.score > score {
                second = first;
                (best, score, first) = (index, child.score, worth);
            } else {
                second = second.min(worth);
            }
        }
        (best, second.min(INFINITY))
    }

    /// `mid` for the chosen child of a position on the part of the line that is
    /// kept. Until it returns, that position's children stay in their buffer,
    /// where `root_now` and `line` find them.
    #[inline(never)]
    fn mid_below(
        &mut self,
        level: Level,
        children: &mut Vec<Child>,
        next: &V::Board,
        proof_limit: u32,
        disproof_limit: u32,
    ) -> Value {
        let depth = self.line_len;
        debug_assert_eq!(depth + 1, self.path.len());
        self.levels[depth] = level;
        self.line_len = depth + 1;
        std::mem::swap(&mut self.buffers[depth], children);
        let value = self.mid(next, proof_limit, disproof_limit);
        // Stopped, the search notes the line it was on before it leaves it.
        if self.stopped && self.stopped_on.is_none() {
            self.stopped_on = Some(self.line());
        }
        std::mem::swap(&mut self.buffers[depth], children);
        self.line_len = depth;
        value
    }

    /// Together: what the store now knows of the open children, which other
    /// threads may have searched since this one looked, as `mid` would find
    /// it on reaching each, with this position on the line. Returns whether
    /// any previously open child became settled (proven or disproven).
    fn refresh(&self, pos: &V::Board, children: &mut [Child]) -> bool {
        let remaining = self.remaining(self.path.len());
        let filtering = self.filtering;
        let open =
            |child: &Child| child.value.numbers.proof != 0 && child.value.numbers.disproof != 0;
        let moves = |child: &&Child| open(child) && !child.group;
        // The reads started first, as `children` starts them: the filter's
        // words, then the entries of the children it may hold.
        for child in children.iter().filter(moves) {
            self.prefetch_child(child.hash, remaining, filtering);
        }
        if filtering {
            for child in children.iter().filter(moves) {
                let key = self.key(child.hash, remaining);
                if self.seen(child.hash, key) {
                    self.table().prefetch(key);
                    self.proofs().prefetch(child.hash);
                }
            }
        }
        let mut closed = false;
        for child in children.iter_mut().filter(|child| open(child)) {
            let known = if child.group {
                self.lookup(child.hash, child.counter, |_| false)
                    .filter(|value| value.numbers.disproof != 0)
            } else if self
                .proof_within(child.hash, child.counter, remaining)
                .is_some()
            {
                Some(Value::WON)
            } else {
                let key = self.key(child.hash, remaining);
                self.lookup(key, child.counter, |mate| {
                    V::mates_with(self, &pos.play(child.m), mate)
                })
            };
            if let Some(value) = known {
                child.value = value;
                child.fresh = false;
                closed |= !child.is_open();
            }
        }
        closed
    }

    /// Together: a child's deciding number as this thread sees it, grown for
    /// each other thread searching below it (`crowd`), by at least a whole one
    /// where the attacker's choice counts in finer units
    /// (`Rules::whole_proof`). The plain moves' group is never searched below,
    /// so none is.
    fn crowded(&self, child: &Child, attacking: bool, deciding: u32) -> u32 {
        if child.group {
            return deciding;
        }
        let whole = if attacking { V::whole_proof(self) } else { 1 };
        let busy = self.store.busy[busy_slot(child.hash)].load(Relaxed);
        crowd(deciding, whole, busy)
    }

    /// The depth of a child's position on the current line, if it repeats
    /// one. The line ends with the child's parent's parent, and only positions
    /// since the last capture or pawn move can recur, with the same side to
    /// move: an even number of plies back.
    fn repeated(&self, hash: u64, counter: u32) -> Option<u32> {
        let bit = (hash >> 54) as usize;
        if self.repetitions[bit >> 6] & (1 << (bit & 63)) == 0 {
            return None;
        }
        let len = self.path.len();
        let back = (counter as usize).min(len + 1);
        (2..=back)
            .step_by(2)
            .map(|plies| len + 1 - plies)
            .find(|&depth| self.path[depth] == hash)
            .map(|depth| depth as u32)
    }

    /// Sets the bits `repeated` reads for the moves of a position whose
    /// 50-move counter is `counter`: their children's counters are at most one
    /// more, so only the line's positions that many plies back, with the
    /// children's side to move, could repeat.
    #[inline(always)]
    fn mark_repetitions(&mut self, counter: u32) {
        self.repetitions = [0; 16];
        let len = self.path.len();
        let back = (counter as usize + 1).min(len + 1);
        for plies in (2..=back).step_by(2) {
            let bit = (self.path[len + 1 - plies] >> 54) as usize;
            self.repetitions[bit >> 6] |= 1 << (bit & 63);
        }
    }

    /// Whether a position is on the search's line or the replay's.
    fn on_line(&self, hash: u64, line: &[u64]) -> bool {
        self.path.contains(&hash) || line.contains(&hash)
    }

    /// Remembers a finished game that is not won, as a refutation: a won one
    /// is the defender mated, which `recomputed` finds again.
    fn settle(&mut self, hash: u64, counter: u32, value: Value, work: u64) -> Value {
        if value.numbers.proof != 0 {
            self.store(hash, counter, value, work);
        }
        value
    }

    /// The attacker moves left `depth` plies from the root.
    fn remaining(&self, depth: usize) -> u32 {
        match self.most {
            None => u32::MAX,
            Some(most) => {
                let made = (depth + usize::from(self.root_attacking)) / 2;
                most.saturating_sub(u32::try_from(made).unwrap_or(u32::MAX))
            }
        }
    }

    /// A position's key in the table with `remaining` attacker moves left:
    /// its hash, apart for each number of moves left under a limit.
    fn key(&self, hash: u64, remaining: u32) -> u64 {
        match self.most {
            None => hash,
            Some(_) if V::LENDS => table::bounded(hash, remaining),
            Some(_) => hash ^ (u64::from(remaining) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        }
    }

    /// Whether the proofs or the table may hold a child: its hash for the
    /// proofs, its key for the table, which the filter takes for its hash
    /// where neighbouring numbers of moves left are kept together.
    fn seen(&self, hash: u64, key: u64) -> bool {
        self.table().may_hold(hash, self.filtering)
            || (!V::LENDS && key != hash && self.table().may_hold(key, self.filtering))
    }

    /// Starts loading what a child's scoring reads: its filter words while the
    /// filter is read, else its table cluster and proof slot at once.
    fn prefetch_child(&self, hash: u64, remaining: u32, filtering: bool) {
        #[cfg(feature = "known")]
        if let Some(known) = self.bounds {
            known.prefetch(hash);
        }
        if filtering {
            self.prefetch_seen(hash, remaining);
        } else {
            self.table().prefetch(self.key(hash, remaining));
            self.proofs().prefetch(hash);
        }
    }

    /// Starts loading the filter's words for a child that `seen` reads.
    fn prefetch_seen(&self, hash: u64, remaining: u32) {
        self.table().prefetch_filter(hash);
        let key = self.key(hash, remaining);
        if !V::LENDS && key != hash {
            self.table().prefetch_filter(key);
        }
    }

    /// The shortest proof of a position that holds at this counter, if it
    /// takes at most `remaining` attacker moves.
    fn proof_within(&self, hash: u64, counter: u32, remaining: u32) -> Option<Proof> {
        self.proof_at(hash, counter)
            .filter(|proof| proof.length <= remaining)
    }

    /// What the table knows about a position at this counter on this line: a
    /// mate in one only where `mates` finds that its move mates.
    fn lookup(&self, hash: u64, counter: u32, mates: impl FnOnce(Move) -> bool) -> Option<Value> {
        let known = self.table().get(hash, self.filtering)?;
        self.read(known, counter, mates)
    }

    /// What the table knows of a position, not of a mate in one, with `left`
    /// attacker moves left, or lends it from other numbers of them.
    #[inline(always)]
    fn known(&self, hash: u64, counter: u32, left: u32) -> Option<Value> {
        let key = self.key(hash, left);
        if !V::LENDS || self.most.is_none() {
            return self.lookup(key, counter, |_| false);
        }
        if !self.table().holds_near(hash, left, self.filtering) {
            return None;
        }
        self.lookup(key, counter, |_| false)
            .or_else(|| self.lent(hash, counter, left))
    }

    /// What the entries of a position for other numbers of moves left say of
    /// it with `left`, under a limit, where the table has none for `left`
    /// itself. A refutation with more moves left holds with fewer. Otherwise
    /// the nearest open entry lends its numbers: each move fewer makes a proof
    /// a third dearer and a disproof a quarter cheaper.
    #[inline(never)]
    fn lent(&self, hash: u64, counter: u32, left: u32) -> Option<Value> {
        // The nearest, that with more moves first.
        let far = |other: u32| (other.abs_diff(left), other < left);
        let mut nearest: Option<(u32, Numbers)> = None;
        for (other, known) in self.table().others(hash, left) {
            let Some(value) = self.read(known, counter, |_| false) else {
                continue;
            };
            if value.numbers.disproof == 0 {
                if other > left {
                    return Some(value);
                }
            } else if nearest.is_none_or(|(near, _)| far(other) < far(near)) {
                nearest = Some((other, value.numbers));
            }
        }
        let (other, Numbers { proof, disproof }) = nearest?;
        let away = other.abs_diff(left);
        let times = |number: u32, (by, of): (u64, u64)| {
            let number = u64::from(number) * by.pow(away) / of.pow(away);
            number.clamp(1, u64::from(INFINITY) - 1) as u32
        };
        let (dearer, cheaper) = ((4, 3), (3, 4));
        let (up, down) = if other > left {
            (dearer, cheaper)
        } else {
            (cheaper, dearer)
        };
        Some(Value::open(Numbers {
            proof: times(proof, up),
            disproof: times(disproof, down),
        }))
    }

    /// What an entry says at this counter on this line, a mate in one only
    /// where `mates` finds that its move mates.
    #[inline(always)]
    fn read(&self, known: Known, counter: u32, mates: impl FnOnce(Move) -> bool) -> Option<Value> {
        match known {
            Known::Mate(bits) => mates(Move::from_bits(bits)).then_some(Value::WON),
            Known::Open {
                proof,
                disproof,
                began,
            } => Some(Value {
                began,
                ..Value::open(Numbers { proof, disproof })
            }),
            Known::Refuted { cycle, from } => {
                if counter < from {
                    return None;
                }
                let cycle = match cycle {
                    None => ANY_LINE,
                    Some(repeated) => {
                        let start = if <V::Pos as crate::chess::Game>::FIFTY {
                            self.path.len().saturating_sub(counter as usize)
                        } else {
                            0
                        };
                        self.path[start..]
                            .iter()
                            .position(|&on_line| table::check(on_line) == repeated)
                            .map(|offset| (start + offset) as u32)?
                    }
                };
                Some(Value {
                    numbers: LOST,
                    cycle,
                    multi_cycle: false,
                    fifty: from > 0,
                    began: 0,
                })
            }
        }
    }

    /// Stores a value with the work that found it (`keep`).
    #[inline(always)]
    fn store(&mut self, hash: u64, counter: u32, value: Value, work: u64) {
        let spent = Spent {
            nodes: work,
            highest: 0,
        };
        self.keep(hash, counter, value, spent);
    }

    /// Stores a value with what its position has taken so far, whose nodes
    /// decide how long the table keeps it. Out of line, with the table's `put`
    /// in it: the other way round costs the search's loops more instructions.
    #[inline(never)]
    fn keep(&mut self, hash: u64, counter: u32, value: Value, spent: Spent) {
        let known = if value.numbers.disproof != 0 {
            Known::Open {
                proof: value.numbers.proof,
                disproof: value.numbers.disproof,
                began: value.began,
            }
        } else {
            debug_assert!(
                !value.multi_cycle,
                "multi-cycle refutations must not be cached in the table"
            );
            Known::Refuted {
                cycle: (value.cycle != ANY_LINE)
                    .then(|| table::check(self.path[value.cycle as usize])),
                // At zero the very same board can end the proof immediately.
                from: if value.fifty {
                    counter
                } else {
                    u32::from(!self.exact && counter > 0)
                },
            }
        };
        let work = match V::PATIENCE {
            0 => spent.nodes,
            _ => spent.pack(),
        };
        self.filtering = self.table().put(hash, known, work, self.filtering);
        self.puts += usize::from(self.together);
        self.refresh_filter();
    }

    /// Rebuilds the table's filter once it is stale; together, the threads
    /// count their entries now and then, and `tick_together` rebuilds it or
    /// drops it.
    #[inline(always)]
    fn refresh_filter(&mut self) {
        if !self.together && !self.stopped && self.table().filter_is_stale() {
            self.filtering = self
                .table()
                .rebuild_filter(self.proofs().checks(), self.proofs().taken());
        }
    }

    /// Together: rebuilds the table's filter once it is stale, or drops it
    /// once it is dense, while the other threads wait, unless one did
    /// meanwhile; returns whether the filter is read.
    #[cold]
    fn change_filter_alone(&self) -> bool {
        let store = &*self.store;
        store.pause.alone(|| {
            if store.table.filter_is_stale() {
                store
                    .table
                    .rebuild_filter(store.proofs.checks(), store.proofs.taken());
            } else if store.table.filter_is_dense() {
                store.table.drop_filter();
            }
        });
        store.table.filtering()
    }

    /// The table, which other threads may share.
    fn table(&self) -> &Table {
        &self.store.table
    }

    /// The proofs, which other threads may share.
    fn proofs(&self) -> &Proofs {
        &self.store.proofs
    }

    /// Whether the proofs keep mates in one (`drop_mates`): only in a game
    /// that marks and recomputes them (`Rules::DROPS_SHORT`).
    fn mates_kept(&self) -> bool {
        V::DROPS_SHORT && self.store.mates_kept.load(Relaxed)
    }

    /// The shortest proof of a position that holds at this counter.
    fn proof_at(&self, hash: u64, counter: u32) -> Option<Proof> {
        if !self.table().may_hold(hash, self.filtering) {
            return None;
        }
        self.proofs().get(hash, counter)
    }

    /// Keeps a proof. When the proofs fill, the first time they drop their
    /// mates in one (`drop_mates`), and each time after that their short
    /// proofs (`drop_short`), until that no longer lets the search go on,
    /// which then stops.
    pub(crate) fn add_proof(&mut self, hash: u64, proof: Proof) {
        self.filtering = self.table().note(hash, self.filtering);
        if self.proofs().add(hash, proof) {
            if self.mates_kept() && self.proofs().taken() >= self.drop_mates_at {
                self.drop_mates();
            }
            return;
        }
        if self.mates_kept() {
            self.drop_mates();
            if self.proofs().add(hash, proof) {
                return;
            }
        }
        if self.drop_short() && self.proofs().add(hash, proof) {
            return;
        }
        self.full = true;
        self.stopped = true;
        if self.together {
            self.store.full.store(true, Relaxed);
            self.store.stop.store(true, Relaxed);
        }
    }

    /// Drops the mates in one from the proofs, so that the search goes on once
    /// they fill: from then on it keeps none (`keep_attacker`), and works each
    /// out again where it needs one (`recomputed`).
    fn drop_mates(&mut self) {
        if self.together {
            return self.drop_mates_alone();
        }
        self.store.mates_kept.store(false, Relaxed);
        self.proofs().drop_mates();
        self.mates_dropped = Some(self.nodes);
    }

    /// Together: `drop_mates` while the other threads wait, unless one did
    /// meanwhile, as they do when the proofs fill for them too.
    #[cold]
    fn drop_mates_alone(&mut self) {
        let nodes = self.flush();
        let store = &*self.store;
        store.pause.alone(|| {
            if store.mates_kept.load(Relaxed) {
                store.mates_kept.store(false, Relaxed);
                store.proofs.drop_mates();
                *lock(&store.mates_dropped) = Some(nodes);
            }
        });
        // Another thread's change may have come first.
        self.filtering = store.table.filtering();
        if self.mates_dropped.is_none() {
            self.mates_dropped = *lock(&store.mates_dropped);
        }
    }

    /// Drops every proof of at most `proofs::SHORT` moves from the proofs, so
    /// that the search goes on when they fill without their mates in one:
    /// most proofs are that short, and the search works one out again where
    /// it needs it (`short_proof`), as a proof's walk does (`winning_move`).
    /// The longer ones are never dropped, so the lengths still shrink along
    /// every line of a proof. Returns whether the search goes on: not once
    /// the longer proofs take more than nine tenths of the room, when the
    /// drops would soon come one after another; and not under a limit on
    /// moves, where nothing is dropped: a longer proof a position keeps could
    /// then stand in for its short one and pass the limit.
    fn drop_short(&mut self) -> bool {
        if !V::DROPS_SHORT || self.most.is_some() {
            return false;
        }
        if self.together {
            return self.drop_short_alone();
        }
        self.proofs().drop_short();
        self.store.short_drops.fetch_add(1, Relaxed);
        self.proofs().taken() * 10 <= self.proofs().room() * 9
    }

    /// Together: `drop_short` while the other threads wait, unless the proofs
    /// have room again, as they do when another thread's drop came first.
    #[cold]
    fn drop_short_alone(&mut self) -> bool {
        let store = &*self.store;
        store.pause.alone(|| {
            let proofs = &store.proofs;
            if proofs.taken() >= proofs.room() {
                proofs.drop_short();
                store.short_drops.fetch_add(1, Relaxed);
                if proofs.taken() * 10 > proofs.room() * 9 {
                    store.full.store(true, Relaxed);
                }
            }
        });
        // Another thread's change may have come first.
        self.filtering = store.table.filtering();
        !store.full.load(Relaxed)
    }

    fn tick(&mut self) {
        self.nodes += 1;
        if self.together {
            return self.tick_together();
        }
        if self.nodes >= self.limit {
            self.stopped = true;
        } else if self.nodes.saturating_sub(self.flushed) >= 1024 {
            self.flushed = self.nodes;
            let now = Instant::now();
            if now >= self.deadline || self.stop.is_some_and(|stop| stop.load(Ordering::Relaxed)) {
                self.stopped = true;
            }
            if let Some(progress) = &mut self.progress
                && now >= progress.next
            {
                progress.next = now + progress.every;
                self.report(now);
            }
            self.observe();
            if self.trace.is_some() {
                self.trace(self.nodes);
            }
        }
    }

    /// Tells the signs of a visit that took so many nodes, where it counts:
    /// it was a large one, or settled a position that may have had one.
    #[inline(never)]
    fn follow(&mut self, hash: u64, nodes: u64, numbers: Numbers) {
        let settled = numbers.proof == 0 || numbers.disproof == 0;
        if (nodes >= self.heavy || settled)
            && !self.stopped
            && let Some(signs) = &mut self.signs
        {
            signs.visit(hash, nodes, self.heavy, numbers);
        }
    }

    /// Sees the root's numbers for the signs, every 1,024 nodes.
    fn observe(&mut self) {
        if self.signs.is_none() {
            return;
        }
        let numbers = self.root_now();
        if let Some(signs) = &mut self.signs {
            signs.see(self.nodes, numbers);
            self.heavy = Signs::least(self.nodes);
        }
    }

    /// `tick` for a thread among others: it waits while another changes the
    /// store alone, and every 1,024 nodes adds its nodes to the store's, stops
    /// every thread at the budget, the deadline or the stop flag, stops itself
    /// once another has, and rebuilds a stale filter or drops a dense one.
    fn tick_together(&mut self) {
        if self.store.pause.check() {
            self.filtering = self.table().filtering();
        }
        // By the nodes since the last flush, not a multiple of 1,024, which
        // the nodes that simulations count between ticks can step over.
        if self.nodes - self.flushed < 1024 {
            return;
        }
        let nodes = self.flush();
        let now = Instant::now();
        let store = &*self.store;
        if nodes >= self.limit
            || now >= self.deadline
            || self.stop.is_some_and(|stop| stop.load(Relaxed))
        {
            store.stop.store(true, Relaxed);
        }
        if store.stop.load(Relaxed) {
            self.stopped = true;
        }
        if store.table.filter_is_stale() || store.table.filter_is_dense() {
            self.filtering = self.change_filter_alone();
        }
        if let Some(progress) = &mut self.progress
            && now >= progress.next
        {
            progress.next = now + progress.every;
            self.report(now);
        }
        self.observe();
        if self.trace.is_some() {
            self.trace(nodes);
        }
    }

    /// Sees the root's numbers for the trace, and records it once the nodes
    /// have doubled.
    fn trace(&mut self, nodes: u64) {
        let numbers = self.root_now();
        let Some(trace) = &mut self.trace else {
            return;
        };
        trace.see(numbers);
        if nodes >= trace.next {
            trace.next = (nodes + 1).next_power_of_two();
            self.record_trace(nodes);
        }
    }

    /// Adds a record to the trace (`take_trace`).
    fn record_trace(&mut self, nodes: u64) {
        let (proof, disproof) = self.root_now();
        let (_, open) = self.line();
        let most = self.most_searched();
        let searched: u64 = self.root_moves.iter().map(|(_, nodes)| nodes).sum();
        let share = self.root_moves.iter().map(|(_, nodes)| nodes).max();
        let round = |share: f64| (share * 1000.0).round() / 1000.0;
        let table = round(self.store.table.fill());
        let proofs = round(self.store.proofs.fill());
        let Some(trace) = &mut self.trace else {
            return;
        };
        let mean = trace
            .logs
            .map(|sum| (sum / f64::from(trace.seen.max(1))).exp().round() as u64);
        let mut record = serde_json::json!({
            "nodes": nodes,
            "proof": proof,
            "disproof": disproof,
            "mean": mean,
            "low": trace.low,
            "high": trace.high,
            "open": open,
            "table": table,
            "proofs": proofs,
        });
        if let Some(signs) = self.signs.as_ref().and_then(|signs| signs.now()) {
            record["signs"] = serde_json::json!(signs.map(|sign| (sign * 1e4).round() / 1e4));
        }
        if let (Some(most), Some(&share)) = (most, share) {
            record["most_searched"] = serde_json::json!(most);
            record["share"] = serde_json::json!(round(share as f64 / searched.max(1) as f64));
        }
        let records = std::mem::take(&mut trace.records);
        *trace = Trace {
            next: trace.next,
            records,
            ..Trace::new()
        };
        trace.records.push(record);
    }

    /// Counts `nodes` searched below the root move `m`.
    fn searched(&mut self, m: Move, nodes: u64) {
        match self.root_moves.iter_mut().find(|(known, _)| *known == m) {
            Some((_, searched)) => *searched += nodes,
            None => self.root_moves.push((m, nodes)),
        }
    }

    /// The root's numbers now, rebuilt from the line: from its deepest position
    /// up, the numbers below combined with the other children's, as the search
    /// combines them (`combine`). Without a line, as the root last combined
    /// them.
    fn root_now(&self) -> (u32, u32) {
        let mut below = None;
        for (depth, level) in self.levels[..self.line_len].iter().enumerate().rev() {
            let mut children = self.buffers[depth].clone();
            if let Some(numbers) = below {
                children[level.best].value.numbers = numbers;
            }
            // An attacker's move weighs 1, as does every move of most games.
            let (mut value, ..) = combine::<true>(
                &children,
                level.attacking,
                depth as u32,
                level.damp,
                level.floor,
                |_, deciding| deciding,
            );
            // Picked by more than its number, a move may have a larger one than
            // the others (`patience`).
            let taken = children[level.best].value.numbers.proof;
            if V::PATIENCE > 0 && level.attacking && taken < INFINITY {
                value.numbers.proof = taken;
            }
            below = Some(value.numbers);
        }
        below.map_or(self.root, |numbers| (numbers.proof, numbers.disproof))
    }

    /// The search's line, its first `LINE` plies at most, in UCI's notation,
    /// with the moves still open where each was played: for the defender,
    /// the defences not yet beaten; for the attacker, the moves not yet
    /// refuted, its quiet moves counted as one until the search opens them
    /// (`open_group`). When the search has stopped, the line it was on.
    /// Empty unless the search keeps its line (`keep_line`).
    pub fn line(&self) -> (Vec<String>, Vec<u32>) {
        if let Some(line) = &self.stopped_on {
            return line.clone();
        }
        let Some(mut pos) = self.line_root.clone() else {
            return (Vec::new(), Vec::new());
        };
        self.levels[..self.line_len]
            .iter()
            .zip(&self.buffers)
            .map(|(level, children)| {
                let m = children[level.best].m;
                let uci = pos.uci(m);
                pos = pos.play(m);
                (
                    uci,
                    children.iter().filter(|child| child.is_open()).count() as u32,
                )
            })
            .unzip()
    }

    /// The root move this thread has searched the most nodes below, in UCI's
    /// notation.
    fn most_searched(&self) -> Option<String> {
        let root = self.line_root.as_ref()?;
        let &(m, _) = self
            .root_moves
            .iter()
            .rev()
            .max_by_key(|(_, nodes)| *nodes)?;
        Some(root.uci(m))
    }

    /// Prints a line on how the search goes, as JSON to standard error, or
    /// hands it to the sink: the seconds and nodes so far, the nodes a second
    /// since the last line, the root's proof and disproof numbers rebuilt
    /// from the line (`root_now`), the highest proof number reported so far
    /// (`peak`), the line and the moves open along it (`line`, `open`), the
    /// root move searched most (`most_searched`, once one is), the share of
    /// the table's slots taken (from a sample), how full the proofs are, 1
    /// being where they fill, the nodes searched when they dropped their
    /// mates in one, once they have, and how many times they have dropped
    /// their short proofs since. Together, the line and the moves are this
    /// thread's.
    fn report(&mut self, now: Instant) {
        if self.progress.is_none() {
            return;
        }
        let (proof, disproof) = self.root_now();
        self.peak = self.peak.max(proof);
        let (line, open) = self.line();
        let most = self.most_searched();
        // Together, every thread's nodes, which `tick_together` has just
        // added up.
        let nodes = if self.together {
            self.store.nodes.load(Relaxed)
        } else {
            self.nodes
        };
        let table = (self.store.table.fill() * 1000.0).round() / 1000.0;
        let proofs = (self.store.proofs.fill() * 1000.0).round() / 1000.0;
        let dropped = self.mates_dropped.or_else(|| {
            self.together
                .then(|| *lock(&self.store.mates_dropped))
                .flatten()
        });
        let short_drops = self.short_drops();
        let estimate = if self.live { self.estimate() } else { None };
        let peak = self.peak;
        let Some(progress) = &mut self.progress else {
            return;
        };
        let seconds = now.duration_since(progress.started).as_secs_f64();
        let recent = now.duration_since(progress.last.0).as_secs_f64();
        let rate = (nodes - progress.last.1) as f64 / recent.max(1e-9);
        progress.last = (now, nodes);
        let mut record = serde_json::json!({
            "seconds": seconds.round() as u64,
            "nodes": nodes,
            "rate": rate.round() as u64,
            "proof": proof,
            "disproof": disproof,
            "peak": peak,
            "line": line,
            "open": open,
            "table": table,
            "proofs": proofs,
        });
        if let Some(most) = most {
            record["most_searched"] = serde_json::json!(most);
        }
        if let Some(nodes) = dropped {
            record["mates_dropped"] = serde_json::json!(nodes);
        }
        if short_drops > 0 {
            record["short_drops"] = serde_json::json!(short_drops);
        }
        if let Some(estimate) = estimate {
            record["estimate"] = estimate.json();
        }
        match &mut progress.sink {
            Some(sink) => sink(&record),
            None => eprintln!("{record}"),
        }
        if !self.stopped
            && let Some(mut hook) = self.hook.take()
        {
            hook(self);
            self.hook = Some(hook);
        }
    }
}

/// A lock's value, also after a thread panicked holding it.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A proven position's proof through its children, from what `reach` says of
/// each: its proof's length, the highest counter it holds at, and whether it
/// is the defender mated; nothing for a child that is not proven. The
/// attacker to move wins through the shortest winning move, the one that
/// holds at the highest counter of those, and the proof comes with whether
/// that move mates; a group of moves held back is no move. The defender to
/// move loses through every reply, so has no proof while one of them has
/// none. A proof holds one counter lower here than at the child, and a
/// capture or pawn move, which resets the counter, frees it.
#[inline]
fn proof_through(
    children: &[Child],
    attacking: bool,
    reach: impl Fn(&Child) -> Option<(u32, u32, bool)>,
) -> Option<(Proof, bool)> {
    let seen = |child: &Child| -> Option<(u32, u32, bool)> {
        let (length, limit, mates) = reach(child)?;
        Some((length, before(child.counter, limit), mates))
    };
    if attacking {
        children
            .iter()
            .filter(|child| !child.group)
            .filter_map(|child| seen(child).map(|reached| (child.m, reached)))
            .min_by_key(|&(_, (length, limit, _))| (length, Reverse(limit)))
            .map(|(m, (length, limit, mates))| {
                let proof = Proof {
                    m: Some(m),
                    length: length + 1,
                    limit,
                };
                (proof, mates)
            })
    } else {
        children
            .iter()
            .map(seen)
            .try_fold(
                Proof {
                    m: None,
                    length: 0,
                    limit: LAST,
                },
                |proof, reached| {
                    let (length, limit, _) = reached?;
                    Some(Proof {
                        m: None,
                        length: proof.length.max(length),
                        limit: proof.limit.min(limit),
                    })
                },
            )
            .map(|proof| (proof, false))
    }
}

/// The highest counter a proof holds at before the move that leads to it,
/// from the highest it holds at after the move, where the counter is
/// `counter`: one lower, or any when the move, a capture or a pawn move,
/// reset the counter.
#[inline]
fn before(counter: u32, limit: u32) -> u32 {
    if counter == 0 {
        LAST
    } else {
        limit.saturating_sub(1).min(LAST)
    }
}

/// Whether a child's proof, by its length and limit, is a finished game: for
/// a defender position, mated.
fn mated(length: u32, limit: u32) -> bool {
    length == Proof::FINISHED.length && limit == Proof::FINISHED.limit
}

impl Proof {
    /// A finished game: won at any counter.
    const FINISHED: Proof = Proof {
        m: None,
        length: 0,
        limit: u32::MAX,
    };
    /// A tablebase win, trusted only right after a capture or pawn move.
    pub(crate) const TABLEBASE: Proof = Proof {
        m: None,
        length: 0,
        limit: 0,
    };
}

/// How `--memory` divides between the table and the proofs: the proofs get
/// what the search's budget needs (`proofs_needed`), up to three quarters,
/// and at least what is left after the table's largest power of two up to two
/// thirds; the table gets the rest. Proofs that fill stop a search, once their
/// mates in one are dropped, while a full table costs little. Each takes at
/// most `MOST_ONE` megabytes.
pub fn split(memory_mb: usize, needed_mb: usize) -> (usize, usize) {
    let table = match memory_mb.saturating_mul(2) / 3 {
        0 => 0,
        most => (1 << most.ilog2()).min(MOST_ONE),
    };
    let proofs = needed_mb
        .min(memory_mb - memory_mb / 4)
        .max(memory_mb - table)
        .min(MOST_ONE);
    ((memory_mb - proofs).min(MOST_ONE), proofs)
}

/// Whether a search's budget leaves it very little memory: under 2.5 bytes
/// for each node, where the proofs alone may need `PROOF_BYTES_A_NODE`.
/// Atomic then takes fewer nodes with more entries in its table, whose
/// numbers are rounded (`Dfpn::compact_table`). With more memory they gain
/// nothing.
pub fn cramped(memory_mb: usize, needed_mb: usize) -> bool {
    needed_mb > memory_mb + memory_mb / 5
}

/// The proofs' megabytes a search's budget needs, the less of what its time
/// limit and its nodes need.
pub fn proofs_needed(seconds: Option<f64>, nodes: Option<u64>) -> usize {
    let for_time = seconds.map(|seconds| (seconds * PROOF_MB_A_SECOND).ceil() as usize);
    let for_nodes =
        nodes.map(|nodes| nodes.saturating_mul(PROOF_BYTES_A_NODE).div_ceil(1 << 20) as usize);
    match (for_nodes, for_time) {
        (Some(nodes), Some(time)) => nodes.min(time),
        (nodes, time) => nodes.or(time).unwrap_or(0),
    }
}

/// Proof memory a search may need for each second of its time limit and each
/// node of its budget, at 10 bytes a proof.
const PROOF_MB_A_SECOND: f64 = 1.5;

const PROOF_BYTES_A_NODE: u64 = 3;

/// The most megabytes one table may take: no allocation reaches `isize::MAX`
/// bytes, which on 32-bit targets such as WebAssembly is 2 GB.
const MOST_ONE: usize = isize::MAX as usize >> 20;

/// Combines the children: the position's value, the child to search, and the
/// second-best child's deciding number, each child's deciding number as
/// `seen` sees it from its own (`crowded`); the other numbers are summed as
/// they are.
#[derive(Clone, Copy)]
struct SumState {
    base_sum: u64,
    over_max1: u32,
    over_max1_idx: usize,
    over_max2: u32,
    over_sum: u64,
}

/// Effective deciding number under a persistent multiplicative edge weight.
#[inline(always)]
fn weighted_deciding(deciding: u32, weight: u8) -> u32 {
    if weight <= 1 || deciding == 0 || deciding >= INFINITY {
        deciding
    } else {
        (u64::from(deciding) * u64::from(weight)).min(u64::from(INFINITY - 1)) as u32
    }
}

/// Rescales weights among open defender children so the minimum open weight
/// stays `1`, preventing `dn` inflation once the best (weight-1) defences are
/// proven locally or via `refresh`. Returns whether any open child still has
/// `weight > 1`.
#[inline]
pub(super) fn normalize_open_weights(children: &mut [Child]) -> bool {
    let mut min_w = u8::MAX;
    let mut max_w = 0u8;
    for child in children.iter() {
        if child.is_open() {
            min_w = min_w.min(child.weight);
            max_w = max_w.max(child.weight);
        }
    }
    if min_w == u8::MAX {
        return false;
    }
    if min_w <= 1 {
        return max_w > 1;
    }
    let mut any_gt1 = false;
    for child in children.iter_mut() {
        if child.is_open() {
            let w = (child.weight / min_w).max(1);
            child.weight = w;
            any_gt1 |= w > 1;
        }
    }
    any_gt1
}

/// Single-pass dual-number `(pn, dn)` selection for defender AND-nodes:
/// computes exact df-pn combined `(proof, disproof)` numbers while selecting
/// among eligible open defences (`deciding < limit`) by
/// `deciding * AND_PN_MULT[log4_idx(proof)]` whenever `min_dec >= AND_MIN_DN`,
/// with exact monotonic threshold inversion.
#[allow(clippy::too_many_arguments)]
fn combine_and_dual<const WEIGHTED: bool>(
    children: &[Child],
    depth: u32,
    damp: u32,
    floor: u32,
    limit: u32,
    eps: u32,
    mut seen: impl FnMut(&Child, u32) -> u32,
) -> (Value, usize, u32, SumState, Option<u32>) {
    let mut best_score = 0u32;
    let mut best = 0usize;
    let mut first = u32::MAX;
    let mut second = u32::MAX;
    let mut dual_best = 0usize;
    let mut dual_best_score = 0u32;
    let mut dual_best_m = 1u64;
    let mut s_first = u64::MAX;
    let mut s_second = u64::MAX;
    let mut sum = 0u32;
    let mut has_inf = false;
    let mut base_sum = 0u64;
    let mut over_max1 = 0u32;
    let mut over_max1_idx = usize::MAX;
    let mut over_max2 = 0u32;
    let mut over_sum = 0u64;
    let mut sturdiest: Option<(u32, bool, bool)> = None;

    for (index, child) in children.iter().enumerate() {
        let numbers = child.value.numbers;
        let summed = numbers.proof;
        let raw_deciding = numbers.disproof;
        let weighted_dec = if WEIGHTED {
            weighted_deciding(raw_deciding, child.weight)
        } else {
            raw_deciding
        };
        has_inf |= summed >= INFINITY;
        if damp == 1 {
            sum = sum.saturating_add(summed);
        } else if summed > 0 && summed < INFINITY {
            base_sum += u64::from(summed.min(floor));
            let over = summed.saturating_sub(floor);
            over_sum += u64::from(over);
            if over > over_max1 || (over == over_max1 && over_max1_idx == usize::MAX) {
                over_max2 = over_max1;
                over_max1 = over;
                over_max1_idx = index;
            } else if over > over_max2 {
                over_max2 = over;
            }
        }
        let deciding = if weighted_dec >= limit {
            weighted_dec
        } else {
            seen(child, weighted_dec)
        };
        if deciding < first || (deciding == first && child.score > best_score) {
            second = first;
            first = deciding;
            best = index;
            best_score = child.score;
        } else if deciding < second {
            second = deciding;
        }
        if deciding > 0 && deciding < limit && summed > 0 && summed < INFINITY {
            let m = u64::from(atomic_ab::AND_PN_MULT[atomic_ab::log4_idx(summed)]);
            let s = u64::from(deciding) * m;
            if s < s_first || (s == s_first && child.score > dual_best_score) {
                s_second = s_first;
                s_first = s;
                dual_best = index;
                dual_best_score = child.score;
                dual_best_m = m;
            } else if s < s_second {
                s_second = s;
            }
        }
        if numbers.disproof == 0 {
            let (child_cycle, child_multi) = if child.value.cycle >= depth {
                (ANY_LINE, false)
            } else {
                (child.value.cycle, child.value.multi_cycle)
            };
            let sturdiness = (child_cycle, !child_multi, !child.value.fifty);
            if sturdiest.is_none_or(|known| sturdiness > known) {
                sturdiest = Some(sturdiness);
            }
        }
    }

    let (first, second) = (first.min(INFINITY), second.min(INFINITY));
    let sum = if has_inf {
        INFINITY
    } else if damp == 1 {
        sum.min(INFINITY - 1)
    } else {
        floored_damped_sum(base_sum, over_max1, over_sum, damp)
    };
    let numbers = Numbers {
        proof: sum,
        disproof: first,
    };
    let value = if numbers.disproof != 0 {
        Value::open(numbers)
    } else {
        let (cycle, single, sturdy) = sturdiest.unwrap_or((ANY_LINE, true, true));
        Value {
            numbers,
            cycle,
            multi_cycle: !single,
            fifty: !sturdy,
            began: 0,
        }
    };
    let state = SumState {
        base_sum,
        over_max1,
        over_max1_idx,
        over_max2,
        over_sum,
    };
    if numbers.proof == 0
        || numbers.disproof == 0
        || first >= limit
        || first < atomic_ab::AND_MIN_DN
        || s_first == u64::MAX
    {
        return (value, best, second, state, None);
    }
    let s_target = if s_second == u64::MAX {
        u64::MAX
    } else {
        s_second
            .saturating_add(1)
            .saturating_add(s_second / u64::from(eps))
    };
    let target = if s_target == u64::MAX {
        limit
    } else {
        s_target.div_ceil(dual_best_m).min(u64::from(limit)) as u32
    };
    (value, dual_best, second, state, Some(target))
}

fn combine<const WEIGHTED: bool>(
    children: &[Child],
    attacking: bool,
    depth: u32,
    damp: u32,
    floor: u32,
    mut seen: impl FnMut(&Child, u32) -> u32,
) -> (Value, usize, u32, SumState) {
    let mut best_score = 0;
    let mut best = 0;
    let mut first = u32::MAX;
    let mut second = u32::MAX;
    let mut sum = 0u32;
    let mut has_inf = false;
    let mut base_sum = 0u64;
    let mut over_max1 = 0u32;
    let mut over_max1_idx = usize::MAX;
    let mut over_max2 = 0u32;
    let mut over_sum = 0u64;
    // With every child refuted, a refutation relies on what any of them does;
    // dependencies at or below `depth` are internal to this subtree and unwind
    // to `ANY_LINE`.
    let mut cycle = ANY_LINE;
    let mut multi_cycle = false;
    let mut fifty = false;
    // With one refuted, it relies only on what the sturdiest one does.
    let mut sturdiest: Option<(u32, bool, bool)> = None;
    for (index, child) in children.iter().enumerate() {
        let numbers = child.value.numbers;
        // Attacking, a child is best when cheapest to prove; defending, when
        // cheapest to refute.
        let (raw_deciding, summed) = if attacking {
            (numbers.proof, numbers.disproof)
        } else {
            (numbers.disproof, numbers.proof)
        };
        let deciding = if WEIGHTED {
            weighted_deciding(raw_deciding, child.weight)
        } else {
            raw_deciding
        };
        has_inf |= summed >= INFINITY;
        if damp == 1 {
            sum = sum.saturating_add(summed);
        } else if summed > 0 && summed < INFINITY {
            base_sum += u64::from(summed.min(floor));
            let over = summed.saturating_sub(floor);
            over_sum += u64::from(over);
            if over > over_max1 || (over == over_max1 && over_max1_idx == usize::MAX) {
                over_max2 = over_max1;
                over_max1 = over;
                over_max1_idx = index;
            } else if over > over_max2 {
                over_max2 = over;
            }
        }
        // A child seen no cheaper than it is, already dearer than the second
        // best, can be neither: it needs no look.
        let deciding = if deciding > second {
            deciding
        } else {
            seen(child, deciding)
        };
        // Ties go to the move with more history.
        if deciding < first || (deciding == first && child.score > best_score) {
            second = first;
            first = deciding;
            best = index;
            best_score = child.score;
        } else if deciding < second {
            second = deciding;
        }
        if numbers.disproof == 0 {
            let (child_cycle, child_multi) = if child.value.cycle >= depth {
                (ANY_LINE, false)
            } else {
                (child.value.cycle, child.value.multi_cycle)
            };
            if child_cycle != ANY_LINE {
                if cycle == ANY_LINE {
                    cycle = child_cycle;
                    multi_cycle = child_multi;
                } else if child_cycle == cycle {
                    multi_cycle |= child_multi;
                } else {
                    cycle = cycle.min(child_cycle);
                    multi_cycle = true;
                }
            }
            fifty |= child.value.fifty;
            let sturdiness = (child_cycle, !child_multi, !child.value.fifty);
            if sturdiest.is_none_or(|known| sturdiness > known) {
                sturdiest = Some(sturdiness);
            }
        }
    }
    let (first, second) = (first.min(INFINITY), second.min(INFINITY));
    // Only a settled child makes a sum infinite: sums over many open ones
    // grow fast, and one that reached infinity would read as settled.
    let sum = if has_inf {
        INFINITY
    } else if damp == 1 {
        sum.min(INFINITY - 1)
    } else {
        floored_damped_sum(base_sum, over_max1, over_sum, damp)
    };
    let numbers = if attacking {
        Numbers {
            proof: first,
            disproof: sum,
        }
    } else {
        Numbers {
            proof: sum,
            disproof: first,
        }
    };
    let value = if numbers.disproof != 0 {
        Value::open(numbers)
    } else if attacking {
        Value {
            numbers,
            cycle,
            multi_cycle,
            fifty,
            began: 0,
        }
    } else {
        let (cycle, single, sturdy) = sturdiest.unwrap_or((ANY_LINE, true, true));
        Value {
            numbers,
            cycle,
            multi_cycle: !single,
            fifty: !sturdy,
            began: 0,
        }
    };
    (
        value,
        best,
        second,
        SumState {
            base_sum,
            over_max1,
            over_max1_idx,
            over_max2,
            over_sum,
        },
    )
}

/// A deciding number grown by `SPREAD` percent of it, and by at least `whole`,
/// a whole one in its units, for each of `busy` threads searching below its
/// position, as Kaneko's virtual numbers count them (2010), and kept below
/// infinity, which would read as settled. A settled position's stays as it is.
fn crowd(deciding: u32, whole: u32, busy: u16) -> u32 {
    if busy == 0 || deciding == 0 || deciding >= INFINITY {
        return deciding;
    }
    let each = (u64::from(deciding) * SPREAD)
        .div_ceil(100)
        .max(u64::from(whole));
    let crowded = u64::from(deciding) + each * u64::from(busy);
    crowded.min(u64::from(INFINITY - 1)) as u32
}

/// A position's slot among the threads' marks (`Store::busy`).
fn busy_slot(hash: u64) -> usize {
    (hash >> (64 - BUSY_BITS)) as usize
}

/// The threads' marks, all clear, unless the memory cannot be had.
fn busy_slots() -> Result<Vec<AtomicU16>, TryReserveError> {
    let mut busy = Vec::new();
    busy.try_reserve_exact(1 << BUSY_BITS)?;
    busy.resize_with(1 << BUSY_BITS, AtomicU16::default);
    Ok(busy)
}

/// A child's limit on the number its parent sums: its own number plus what
/// the sum may still grow by. A parent without a limit gives none: its sum may
/// stand just below infinity (see `combine`), and taking that from infinity
/// would leave the child a margin of one, sending it back after every step.
fn share(limit: u32, sum: u32, own: u32) -> u32 {
    if limit >= INFINITY {
        INFINITY
    } else {
        capped(limit - sum + own)
    }
}

/// Combines open children's summed numbers, keeping the first `floor` units of
/// each child exact and damping excess above `floor` beyond the largest excess
/// (`0` = pure max above `floor`, `2..` = damped excess). `floor == 1` matches
/// standard damped proof numbers.
#[inline(always)]
fn floored_damped_sum(base_sum: u64, over_max1: u32, over_sum: u64, damp: u32) -> u32 {
    if base_sum == 0 {
        return 0;
    }
    let extra = if damp == 0 {
        0
    } else {
        (over_sum - u64::from(over_max1)) / u64::from(damp)
    };
    (base_sum + u64::from(over_max1) + extra).min(u64::from(INFINITY - 1)) as u32
}

/// Exact inverse of `floored_damped_sum`: returns the smallest threshold for
/// `best` that pushes the parent's combined summed number to at least `limit`.
#[inline(always)]
fn floored_damped_share(
    limit: u32,
    sum: u32,
    own: u32,
    best: usize,
    state: SumState,
    damp: u32,
    floor: u32,
) -> u32 {
    if limit >= INFINITY {
        return INFINITY;
    }
    if damp == 1 {
        return share(limit, sum, own);
    }
    debug_assert!(state.base_sum >= 1 && (1..INFINITY).contains(&own));
    let lim = u64::from(limit);
    let f = u64::from(floor);
    let base_own = u64::from(own.min(floor));
    let over_own = u64::from(own.saturating_sub(floor));
    let b = state.base_sum - base_own;
    let m = u64::from(if best == state.over_max1_idx {
        state.over_max2
    } else {
        state.over_max1
    });
    let e = state.over_sum - over_own;
    let other_extra = if damp == 0 {
        0
    } else {
        (e - m) / u64::from(damp)
    };
    let at_f = b + f + m + other_extra;
    let child_lim = if lim <= at_f {
        lim - (b + m + other_extra)
    } else if damp == 0 {
        lim - b
    } else {
        let d = u64::from(damp);
        let at_fm = b + f + m + e / d;
        if lim > at_fm {
            lim - b - e / d
        } else {
            let need = (lim - b - f - m) * d;
            let have = e - m;
            f + need - have
        }
    };
    debug_assert!(child_lim > u64::from(own));
    capped(child_lim.min(u64::from(INFINITY)) as u32)
}

fn capped(value: u32) -> u32 {
    value.min(INFINITY)
}

/// Fewer of the attacker's moves left than this are near the limit (`room`).
const NEAR: u32 = 7;

/// The 1+ε trick, ε = `room.0 / room.1`: a child may run until it is so much
/// dearer than the second-best one, which spares many switches between
/// near-equal children.
#[inline(always)]
fn widen(second: u32, room: (u32, u32)) -> u32 {
    if second >= INFINITY {
        INFINITY
    } else {
        capped(
            (second / room.1)
                .saturating_mul(room.0)
                .saturating_add(second + 1),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::Ordering::Relaxed;
    use std::time::{Duration, Instant};

    use shakmaty::{Color, Position as _, uci::UciMove, variant::Atomic};

    use super::guide::{perturb_model_step, scale};
    use super::{
        Child, Dfpn, Guide, INFINITY, Level, Numbers, Proof, Proofs, Rules, Value, combine, crowd,
        share, split,
    };
    use crate::board::{Move, Position, from_fen};
    use crate::chess::format::longest_line;
    use crate::tablebase::Tablebase;

    /// The length of a search's win as `provari prove` writes its proof, in
    /// the proof format, which the checker confirms.
    fn checked_length(search: &Dfpn, root: &Atomic) -> u32 {
        checked_length_with(search, root, crate::format::MOST, None)
    }

    /// `checked_length` with tablebases: the prover's, and the same as the
    /// checker reads them.
    fn checked_length_with(
        search: &Dfpn,
        root: &Atomic,
        most: u32,
        tables: Option<(&Tablebase, &shakmaty_syzygy::Tablebase<Atomic>)>,
    ) -> u32 {
        let prover = tables.map(|(prover, _)| prover);
        let write = |threads| {
            let proof = crate::format::from_search(search, root, most, prover, threads);
            proof.unwrap()
        };
        let proof = write(1);
        // Short wins worked out ahead by other threads give the same proof.
        if search.short_drops() > 0 {
            assert_eq!(write(4).bytes, proof.bytes);
        }
        let (header, bytes) = (proof.header, proof.bytes);
        let checker = tables.map(|(_, checker)| checker);
        let checked = crate::chess::check::check_proof("proof", &bytes, checker);
        assert_eq!(checked["valid"], true, "{checked}");
        header.moves
    }

    #[test]
    fn terminal_roots_use_the_fixed_attacker() {
        use shakmaty::Color;

        for (fen, winner) in [
            ("8/8/8/8/8/8/P7/4K3 b - - 0 1", Color::White),
            ("4k3/p7/8/8/8/8/8/8 w - - 0 1", Color::Black),
            // An already completed mate takes precedence over the draw clock.
            ("3qkb2/3pRp2/8/8/8/8/8/K7 b - - 100 1", Color::White),
        ] {
            let root = crate::position(fen).unwrap();
            for attacker in [winner, !winner] {
                let mut search = Dfpn::new(
                    &root,
                    None,
                    Guide::None,
                    Instant::now() + Duration::from_secs(1),
                    split(1, 0),
                );
                search.set_attacker(attacker);
                search.record = true;
                search.set_limit(1);
                assert_eq!(search.solve(&root), (attacker == winner).then_some(0));
                assert_eq!(search.nodes, 0);
                assert_eq!(search.recorded, None);
                assert_eq!(
                    search.root_numbers,
                    Some(if attacker == winner {
                        (0, super::INFINITY)
                    } else {
                        (super::INFINITY, 0)
                    })
                );
            }
        }
    }

    #[test]
    fn a_root_draw_cannot_be_reset_by_a_winning_capture() {
        for clock in [99, 100] {
            let root = crate::position(&format!(
                "rnbqkb1r/pp1p3p/2pBppp1/8/3PP3/2N5/PPP2P1P/R2QKB1R w KQ - {clock} 2"
            ))
            .unwrap();
            let mut search = Dfpn::new(
                &root,
                None,
                Guide::None,
                Instant::now() + Duration::from_secs(1),
                split(1, 0),
            );
            assert_eq!(search.solve(&root), (clock == 99).then_some(1));
            if clock == 100 {
                assert_eq!(search.root_numbers, Some((super::INFINITY, 0)));
                assert_eq!(search.nodes, 0);
            }
        }
    }

    /// The browser build's rounding gives what `round` does, bit for bit:
    /// at every half and quarter in a wide range, around the largest values
    /// with fractions, and at random bit patterns of every kind.
    #[test]
    fn rounds_by_truncation_as_round_does() {
        let mut values = vec![0.49999997, -0.49999997, 8_388_607.5, -8_388_607.5];
        values.extend((-400_000..400_000).map(|quarter| quarter as f32 / 4.0));
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for _ in 0..200_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            values.push(f32::from_bits(state as u32));
        }
        for x in values {
            let (ours, theirs) = (super::guide::round_by_truncation(x), x.round());
            assert!(
                ours.to_bits() == theirs.to_bits() || (ours.is_nan() && theirs.is_nan()),
                "{x}: {ours} for {theirs}"
            );
        }
    }

    /// A child's limit leaves its parent's sum room to grow to the parent's
    /// limit, and none under a parent without one, whose sum may stand just
    /// below infinity.
    #[test]
    fn a_child_shares_only_a_limit() {
        assert_eq!(share(1000, 900, 5), 105);
        assert_eq!(share(1000, 1000, 5), 5);
        assert_eq!(share(INFINITY, INFINITY - 1, 5), INFINITY);
        assert_eq!(share(INFINITY, 7, 5), INFINITY);
    }

    #[test]
    fn model_noise_preserves_domain_direction_and_endpoints() {
        let extra = [
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            f32::from_bits(2.0f32.to_bits() - 1),
        ];
        let steps = (0..=65536).map(|i| 2.0 * i as f32 / 65536.0).chain(extra);
        for step in steps {
            assert_eq!(perturb_model_step(step, 0.0), step);
            for unit in [-1.0, -0.5, 0.5, 1.0] {
                let changed = perturb_model_step(step, unit);
                if step == 0.0 || step == 2.0 {
                    assert_eq!(changed, step);
                } else {
                    assert!(changed > 0.0 && changed < 2.0);
                    assert!((unit < 0.0 && changed <= step) || (unit > 0.0 && changed >= step));
                    assert!((changed - step).abs() <= 0.010001 * step + f32::MIN_POSITIVE);
                }
                if (0.01..1.99).contains(&step) {
                    let odds = |value: f32| f64::from(value) / (2.0 - f64::from(value));
                    assert!(
                        (odds(changed) / odds(step) - (1.0 + 0.01 * f64::from(unit))).abs()
                            < 0.00002
                    );
                }
            }
        }
    }

    /// What a step makes of a new child that starts from 1 and 1, under the
    /// attacker's position or the defender's.
    fn scaled(attacking: bool, step: super::GuideStep) -> Numbers {
        let mut children = [Child {
            m: Default::default(),
            hash: 0,
            counter: 0,
            value: Value::open(Numbers {
                proof: 1,
                disproof: 1,
            }),
            exploded: false,
            winning: false,
            score: 0,
            simulated: 0,
            fresh: true,
            group: false,
            weight: 1,
        }];
        scale(&mut children, attacking, Some(step));
        children[0].value.numbers
    }

    fn scaled_by_model(attacking: bool, step: f32) -> Numbers {
        let factors = super::guide::model_factors(attacking, step);
        scaled(attacking, super::GuideStep::Model { step, factors })
    }

    #[test]
    fn a_chess_prediction_corrects_only_new_proofs_and_rounds_once() {
        let child = |proof, fresh| Child {
            m: Default::default(),
            hash: 0,
            counter: 0,
            value: Value::open(Numbers { proof, disproof: 3 }),
            exploded: false,
            winning: false,
            score: 0,
            simulated: 0,
            fresh,
            group: false,
            weight: 1,
        };
        // The attacker's number counts only new moves, the defender's the
        // known reply too, whose number stays as it is.
        let children = [child(1, false), child(2, true), child(4, true)];
        assert_eq!(super::guide::today(&children, true, 1.25), 2.5);
        assert_eq!(super::guide::today(&children, false, 1.25), 8.5);
        // Gentle multiplies new proofs by 2.875. The unrounded minimum
        // is 5.75, the sum with the known defence 45.5. Predict 16.
        for (attacking, share, expected) in [
            (true, 0.0, [6, 12, 17, 11]),
            (false, 0.0, [6, 12, 17, 11]),
            (true, 0.25, [7, 15, 22, 11]),
            (false, 0.25, [4, 9, 13, 11]),
            (true, 1.0, [16, 32, 48, 11]),
            (false, 1.0, [2, 4, 6, 11]),
        ] {
            let mut children = [
                child(2, true),
                child(4, true),
                child(6, true),
                child(11, false),
            ];
            let mut ordinary = children.clone();
            let band = 1.25;
            scale(
                &mut ordinary,
                attacking,
                Some(super::GuideStep::Gentle(band)),
            );
            scale(
                &mut children,
                attacking,
                Some(super::GuideStep::Proof {
                    log: 4.0,
                    share,
                    band,
                }),
            );
            for ((new, old), proof) in children.iter().zip(ordinary).zip(expected) {
                assert_eq!(new.value.numbers.proof, proof);
                assert_eq!(new.value.numbers.disproof, old.value.numbers.disproof);
            }
        }
    }

    #[test]
    fn positive_model_noise_does_not_reduce_disproof_estimate() {
        // A step near 2, raised by positive noise: it stays below 2, where
        // the formula would change, so the disproof estimate only grows.
        let step = 1.991_977_6;
        let unit = 0.812_429_8;
        let native = scaled_by_model(true, step);
        let changed = scaled_by_model(true, perturb_model_step(step, unit));
        assert_eq!((native.proof, native.disproof), (4, 263));
        assert_eq!((changed.proof, changed.disproof), (4, 264));
    }

    /// However sure of a win, a model still tells a better position from a
    /// good one: in whole units the proof numbers of all of these would be 1.
    #[test]
    fn a_sure_model_still_tells_positions_apart() {
        for (attacking, expected) in [(true, [10, 5, 3]), (false, [18, 10, 6])] {
            let proofs = [4.0f32, 5.0, 6.0].map(|logit| {
                let chance = 1.0 / (1.0 + (-logit).exp());
                scaled_by_model(attacking, 2.0 * chance).proof
            });
            assert_eq!(proofs, expected, "{attacking}");
        }
    }

    /// A number of 0 settles a position: a guide, however sure, leaves 1.
    #[test]
    fn a_guide_settles_no_new_position() {
        let step = |proof, disproof| super::GuideStep::Scale { proof, disproof };
        let won = scaled(true, step(0.3, 1_000.0));
        assert_eq!((won.proof, won.disproof), (1, 1_000));
        let lost = scaled(true, step(1_000.0, 0.3));
        assert_eq!((lost.proof, lost.disproof), (1_000, 1));
    }

    /// Short wins replayed near the 50-move limit, where a defence that lets
    /// the king be exploded reaches the limit and draws. Debug builds check,
    /// as the search goes, that every position it calls won has a proof.
    #[test]
    fn calls_won_only_what_it_proves() {
        let wins = [
            "r1b1kbnr/pp1pq2p/2n1ppp1/1B6/3PPB2/5N2/PPP2PPP/R2QK2R w KQkq -",
            "r1bqkbnr/1p1p2pp/p1n2p2/1B2p3/3PP3/2P2N2/PP3PPP/R1BQK2R w KQkq -",
            "rnb1kb1r/pp1p3p/4pp1n/q5p1/3N1P2/2P1P3/PP1P2PP/R1BQKB1R w KQkq -",
        ];
        for win in wins {
            for clock in [0, 96, 98] {
                let root = from_fen(&format!("{win} {clock} 1")).unwrap().to_atomic();
                let deadline = Instant::now() + Duration::from_secs(600);
                let mut search = Dfpn::new(&root, None, Guide::None, deadline, split(4, 0));
                search.set_limit(100_000);
                let found = search.solve(&root);
                if clock == 0 {
                    assert!(found.is_some(), "{win}");
                }
            }
        }
    }

    /// Defender positions after quiet threats: if the defender could pass,
    /// the attacker would win at once, and replaying that win proves most
    /// defences, each with a proof.
    #[test]
    fn replays_a_threat_on_the_defences() {
        for fen in [
            "rnb1k3/p3p2P/2p1P3/qp1p4/3P1pp1/2N5/PPP2PP1/R1BQKB1R b KQq - 0 6",
            "r1bk1bnr/pp1p3p/2nBppp1/qB6/3PP3/2P2N2/PP3PPP/R2QK2R b KQ - 1 1",
        ] {
            let pos = from_fen(fen).unwrap();
            let root = pos.to_atomic();
            let deadline = Instant::now() + Duration::from_secs(10);
            let mut search = Dfpn::new(&root, None, Guide::None, deadline, split(4, 0));
            search.set_attacker(!pos.turn());
            let mut children = Vec::new();
            search.score(&pos, false, u32::MAX, &mut children);
            let open = |children: &[Child]| {
                children
                    .iter()
                    .filter(|child| child.value.numbers.proof != 0)
                    .count()
            };
            let before = open(&children);
            search.replay_threat(&pos, u32::MAX, &mut children);
            let after = open(&children);
            assert!(after * 2 < before, "{fen}: {before} open, then {after}");
            for child in children.iter().filter(|child| child.simulated != 0) {
                assert!(
                    search.proof_at(child.hash, child.counter).is_some(),
                    "{fen}"
                );
            }
        }
    }

    /// Shortening brings a first win down to the shortest one the exhaustive
    /// baseline finds, and says it is the shortest, as its proof reads back;
    /// also once the proofs have dropped their mates in one, which leaves the
    /// first win the shortest here.
    #[test]
    fn shortens_to_the_shortest_win() {
        let root = from_fen("r1bqkbnr/1p1p2pp/p1n2p2/1B2p3/3PP3/2P2N2/PP3PPP/R1BQK2R w KQkq - 0 1")
            .unwrap()
            .to_atomic();
        let deadline = Instant::now() + Duration::from_secs(60);
        for dropped in [false, true] {
            let mut search = Dfpn::new(&root, None, Guide::None, deadline, (16, 8));
            if dropped {
                search.set_drop_mates_at(0.0);
            }
            let first = search.solve(&root).unwrap();
            let first_nodes = search.nodes;
            let mut wins = Vec::new();
            let shortening = search.shorten(&root, first, first_nodes, |search, length| {
                wins.push((length, search.nodes));
                let (line, at_table) = longest_line(search, &root, length).unwrap();
                assert_eq!((line.len() as u32, at_table), (2 * length - 1, false));
                let mut end = root.clone();
                for m in line {
                    assert!(end.is_legal(m));
                    end.play_unchecked(m);
                }
                assert_eq!(end.outcome().winner(), Some(Color::White));
            });
            let fewest = crate::search::Search::new(&root, None, deadline, 1 << 20)
                .solve(&root, first)
                .unwrap();
            assert_eq!((shortening.length, shortening.shortest), (fewest, true));
            assert_eq!(checked_length(&search, &root), fewest);
            assert_eq!(search.mates_dropped.is_some(), dropped);
            if dropped {
                assert_eq!((first, shortening.passes), (fewest, 1));
                continue;
            }
            assert!(
                fewest < first,
                "a first win of {first} that is already the shortest"
            );
            // At least one pass that shortened and the one that settled it.
            assert!(shortening.passes >= 2, "{}", shortening.passes);
            assert_eq!(wins.last().map(|win| win.0), Some(fewest));
            assert!(wins.iter().all(|&(_, nodes)| nodes > first_nodes));
        }
    }

    /// With one attacker move left only a move that wins at once counts, and
    /// with two the search looks no further: it agrees with the exhaustive
    /// baseline on whether a win exists within one move and within two, with
    /// its mates in one kept or dropped.
    #[test]
    fn decides_the_last_moves_as_the_baseline() {
        for fen in [
            // The queen takes next to the king, which explodes.
            "4k3/3p4/8/8/8/8/8/3QK3 w - - 0 1",
            // No capture reaches the king's neighbours, and no check mates.
            "4k3/3p4/8/8/8/8/8/2Q1K3 w - - 0 1",
            // The shortest win takes two moves.
            "r1b1kbnr/pp1pq2p/2n1ppp1/1B6/3PPB2/5N2/PPP2PPP/R2QK2R w KQkq - 0 1",
        ] {
            let root = from_fen(fen).unwrap().to_atomic();
            for (most, dropped) in [(1, false), (2, false), (1, true), (2, true)] {
                let deadline = Instant::now() + Duration::from_secs(10);
                let baseline =
                    crate::search::Search::new(&root, None, deadline, 1 << 16).solve(&root, most);
                let mut search = Dfpn::new(&root, None, Guide::Hand, deadline, split(4, 0));
                if dropped {
                    search.set_drop_mates_at(0.0);
                }
                search.set_most(most);
                let found = search.solve(&root);
                assert_eq!(found.is_some(), baseline.is_some(), "{fen} within {most}");
                assert!(
                    found.is_none_or(|length| length <= most),
                    "{fen} within {most}"
                );
                match found {
                    Some(_) => assert!(checked_length(&search, &root) <= most, "{fen}"),
                    None => {
                        let refuted = search
                            .root_numbers
                            .is_some_and(|(_, disproof)| disproof == 0);
                        assert!(refuted, "{fen} within {most}");
                    }
                }
            }
        }
    }

    /// Bishops on different colors cannot take each other, but a king in a
    /// corner between two of its own can still be mated: the search finds
    /// that as the exhaustive baseline does, also past the capture that
    /// leaves bishops alone.
    #[test]
    fn mates_a_king_between_its_own_bishops() {
        for (fen, fewest) in [
            // 1... Be5#.
            ("8/8/3k4/8/8/8/B6b/KB6 b - - 0 1", 1),
            // 1... Bd4+ 2. Nxd4, the only move, and 2... Be5#.
            ("7k/b7/8/8/8/5N2/B6b/KB6 b - - 0 1", 2),
        ] {
            let root = from_fen(fen).unwrap().to_atomic();
            let deadline = Instant::now() + Duration::from_secs(10);
            let baseline =
                crate::search::Search::new(&root, None, deadline, 1 << 16).solve(&root, fewest);
            assert_eq!(baseline, Some(fewest), "{fen}");
            for most in [None, Some(fewest)] {
                let mut search = Dfpn::new(&root, None, Guide::Hand, deadline, split(4, 0));
                if let Some(most) = most {
                    search.set_most(most);
                }
                assert_eq!(search.solve(&root), Some(fewest), "{fen} within {most:?}");
                assert_eq!(checked_length(&search, &root), fewest, "{fen}");
            }
        }
    }

    /// Under a limit, a search proves a win in as many attacker moves as the
    /// exhaustive baseline's fewest, as its proof reads back, and refutes the
    /// position with one less; also with its mates in one dropped.
    #[test]
    fn wins_within_the_most_moves() {
        for fen in [
            "r1b1kbnr/pp1pq2p/2n1ppp1/1B6/3PPB2/5N2/PPP2PPP/R2QK2R w KQkq - 0 1",
            "r1bqkbnr/1p1p2pp/p1n2p2/1B2p3/3PP3/2P2N2/PP3PPP/R1BQK2R w KQkq - 0 1",
        ] {
            let root = from_fen(fen).unwrap().to_atomic();
            let deadline = Instant::now() + Duration::from_secs(60);
            let fewest = crate::search::Search::new(&root, None, deadline, 1 << 20)
                .solve(&root, 8)
                .unwrap();
            let solve = |most, dropped| {
                let mut search = Dfpn::new(&root, None, Guide::Hand, deadline, split(4, 0));
                if dropped {
                    search.set_drop_mates_at(0.0);
                }
                search.set_most(most);
                let found = search.solve(&root);
                let written = found.map(|_| checked_length(&search, &root));
                (found, written, search.root_numbers)
            };
            for dropped in [false, true] {
                let (found, written, _) = solve(fewest, dropped);
                assert_eq!((found, written), (Some(fewest), Some(fewest)), "{fen}");
                let (found, _, numbers) = solve(fewest - 1, dropped);
                assert_eq!(found, None, "{fen}");
                assert_eq!(numbers.map(|(_, disproof)| disproof), Some(0), "{fen}");
            }
        }
    }

    /// Every Black move leaves an immediate explosion, which still costs
    /// White one move.
    #[test]
    fn an_explosion_after_a_defence_costs_a_move() {
        let root = from_fen("7k/6pp/8/8/8/8/8/K5RR b - - 1 1")
            .unwrap()
            .to_atomic();
        let mut search =
            Dfpn::<crate::variant::Atomic>::for_rules(shakmaty::Color::White, (4, 2), 1).unwrap();
        search.set_limit(500);
        search.set_most(0);
        assert_eq!(search.solve(&root), None);
        search.set_most(1);
        assert_eq!(search.solve(&root), Some(1));
    }

    /// With the tablebases, a win counts as won where it reaches one: under a
    /// limit the search agrees with the exhaustive baseline, which counts
    /// them the same way, on whether a win exists within one, two and three
    /// moves, and its proof reads back no longer; shortening brings a first
    /// win down to the baseline's fewest. An exact search agrees with the
    /// baseline without the tables, which plays every line out. In
    /// positions of five pieces past a capture or pawn move, where the
    /// tables decide what captures and pawn moves reach, quiet pawn moves in
    /// the last; with the tables up to five pieces in `PROVARI_TABLEBASES`
    /// (a list as `PATH` is):
    /// `cargo test --release -- --ignored counts_tablebase_wins_as_reached`.
    #[test]
    #[ignore = "needs the tablebases"]
    fn counts_tablebase_wins_as_reached() {
        let path = std::env::var_os("PROVARI_TABLEBASES").expect("PROVARI_TABLEBASES");
        let tables = Tablebase::open(std::path::Path::new(&path)).unwrap();
        let mut checker = shakmaty_syzygy::Tablebase::<Atomic>::new();
        for directory in std::env::split_paths(&path) {
            checker.add_directory(directory).unwrap();
        }
        // A refutation with a running clock must not hide a tablebase
        // stop on the same board after a zeroing move.
        let at = |clock| {
            from_fen(&format!("7k/8/p7/8/8/8/5Q2/K7 w - - {clock} 1"))
                .unwrap()
                .to_atomic()
        };
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut reused = Dfpn::new(&at(1), Some(&tables), Guide::Hand, deadline, split(4, 0));
        reused.set_tablebase_wins(true);
        reused.set_most(0);
        assert_eq!(reused.solve(&at(1)), None);
        assert_eq!(reused.solve(&at(0)), Some(0));

        for fen in [
            // A pawn takes the knight, which leaves the queen.
            "7k/8/8/3n4/4P3/8/8/K5Q1 w - - 3 1",
            // A pawn takes the rook.
            "8/8/5k2/8/2r5/3P4/8/K3Q3 w - - 3 1",
            // Qf7 forces a pawn reply into the tables.
            "7k/p7/8/8/8/8/5Q2/K7 w - - 1 1",
            // Quiet pawn moves reach the tables.
            "k7/1n6/8/8/8/8/6P1/K2Q4 w - - 3 1",
        ] {
            let root = from_fen(fen).unwrap().to_atomic();
            let deadline = Instant::now() + Duration::from_secs(60);
            for most in 1..=3 {
                for exact in [false, true] {
                    let seen = (!exact).then_some(&tables);
                    let baseline = crate::search::Search::new(&root, seen, deadline, 1 << 20)
                        .solve(&root, most);
                    let mut search =
                        Dfpn::new(&root, Some(&tables), Guide::Hand, deadline, split(16, 0));
                    search.set_tablebase_wins(!exact);
                    search.set_most(most);
                    let found = search.solve(&root);
                    let case = format!("{fen} within {most}, exact {exact}");
                    assert_eq!(found.is_some(), baseline.is_some(), "{case}");
                    if let Some(length) = found {
                        let read = seen.map(|tables| (tables, &checker));
                        assert!(length <= most, "{case}");
                        assert!(
                            checked_length_with(&search, &root, length, read) <= length,
                            "{case}"
                        );
                    }
                }
            }
            let mut search = Dfpn::new(&root, Some(&tables), Guide::Hand, deadline, split(16, 0));
            search.set_tablebase_wins(true);
            let first = search.solve(&root).unwrap();
            let shortening = search.shorten(&root, first, search.nodes, |_, _| {});
            let fewest = crate::search::Search::new(&root, Some(&tables), deadline, 1 << 20)
                .solve(&root, first)
                .unwrap();
            assert_eq!(
                (shortening.length, shortening.shortest),
                (fewest, true),
                "{fen}"
            );
            let read = Some((&tables, &checker));
            assert_eq!(
                checked_length_with(&search, &root, shortening.length, read),
                fewest,
                "{fen}"
            );
        }
    }

    /// A search whose proofs fill their memory drops its mates in one, then
    /// its short proofs each time they fill again, and stops once the longer
    /// ones alone leave too little room, claiming no win. Under a limit on
    /// moves it drops no short proofs, and stops when they fill again.
    #[test]
    fn stops_when_its_proofs_are_full() {
        let root = from_fen("r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1")
            .unwrap()
            .to_atomic();
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut search = Dfpn::new(&root, None, Guide::Hand, deadline, split(4, 0));
        let found = search.solve(&root);
        assert!(found.is_some() && !search.proofs_full());
        for most in [None, found] {
            let mut search = Dfpn::new(&root, None, Guide::Hand, deadline, split(4, 0));
            Arc::get_mut(&mut search.store).unwrap().proofs = Proofs::sized(16, false);
            if let Some(most) = most {
                search.set_most(most);
            }
            assert_eq!(search.solve(&root), None, "{most:?}");
            assert!(search.proofs_full() && search.stopped && search.mates_dropped.is_some());
            assert_eq!(search.short_drops() > 0, most.is_none(), "{most:?}");
        }
    }

    /// Proofs that fill again once their mates in one are gone drop their
    /// short proofs, as often as they fill, and the search goes on to a win,
    /// its proof whole, where it used to stop: the smaller the proofs, the
    /// more often. With room to spare nothing is dropped. Every short proof
    /// these searches find is one the search for short wins works out again
    /// (`check_short`), which the drops rely on.
    #[test]
    fn drops_its_short_proofs_and_goes_on() {
        let solve = |fen: &str, places: Option<usize>| {
            let root = from_fen(fen).unwrap().to_atomic();
            let deadline = Instant::now() + Duration::from_secs(60);
            let mut search = Dfpn::new(&root, None, Guide::Hand, deadline, split(4, 0));
            if let Some(places) = places {
                Arc::get_mut(&mut search.store).unwrap().proofs = Proofs::sized(places, false);
            }
            search.checking = true;
            let found = search.solve(&root);
            let written = found.map(|_| checked_length(&search, &root));
            assert!(
                found.is_some() && written <= found && !search.proofs_full(),
                "{fen} with {places:?}: {found:?} {written:?}"
            );
            assert!(search.checked > 0, "{fen} with {places:?}");
            search.short_drops()
        };
        let three = "r1bqkbnr/1p1p2pp/p1n2p2/1B2p3/3PP3/2P2N2/PP3PPP/R1BQK2R w KQkq - 0 1";
        let eight = "r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1";
        assert_eq!((solve(three, None), solve(eight, None)), (0, 0));
        assert!(solve(three, Some(4)) > 0);
        let (few, many) = (solve(eight, Some(256)), solve(eight, Some(96)));
        assert!(0 < few && few < many, "{few} {many}");
    }

    /// A position that keeps a short proof up to a low counter and a longer
    /// one, with another move, up to a higher one gives a walk the shortest
    /// proof that holds at its counter.
    #[test]
    fn gives_the_shortest_proof_at_each_counter() {
        let pos = from_fen("2N1kN2/2R5/3PP3/7p/7P/8/7K/8 w - - 2 2").unwrap();
        let root = pos.to_atomic();
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut search = Dfpn::new(&root, None, Guide::None, deadline, (16, 8));
        let uci =
            |m: Option<Move>| m.map(|m| UciMove::from_standard(pos.to_shakmaty(m)).to_string());
        let m = |uci: &str| {
            let m = uci.parse::<UciMove>().unwrap().to_move(&root).unwrap();
            crate::format::replies(&pos)
                .into_iter()
                .find(|&legal| pos.to_shakmaty(legal) == m)
        };
        for (uci, length, limit) in [("c7f7", 3, 4), ("c7e7", 5, 40)] {
            let proof = Proof {
                m: m(uci),
                length,
                limit,
            };
            search.add_proof(pos.hash(), proof);
        }
        for (counter, shortest) in [
            (2, Some("c7f7")),
            (4, Some("c7f7")),
            (5, Some("c7e7")),
            (40, Some("c7e7")),
            (41, None),
        ] {
            let at = pos.at_counter(counter);
            let m = search.proof_move(&at);
            assert_eq!(uci(m).as_deref(), shortest, "{counter}");
        }
    }

    /// With the tablebases, the short proofs dropped include the wins the
    /// tables give where they are reached, worked out again from the tables:
    /// searches of eight pieces given half the room their proofs take go on
    /// to their wins, each short proof found one the search for short wins
    /// works out again, and each win's proof whole as the checker reads it
    /// with the tables. An exact search, which plays tablebase wins out,
    /// works its short proofs out again without the tables. With the tables
    /// up to five pieces in `PROVARI_TABLEBASES` (a list as `PATH` is):
    /// `cargo test --release -- --ignored drops_short_proofs_with_tablebases`.
    #[test]
    #[ignore = "needs the tablebases"]
    fn drops_short_proofs_with_tablebases() {
        let path = std::env::var_os("PROVARI_TABLEBASES").expect("PROVARI_TABLEBASES");
        let tables = Tablebase::open(std::path::Path::new(&path)).unwrap();
        let mut checker = shakmaty_syzygy::Tablebase::<Atomic>::new();
        for directory in std::env::split_paths(&path) {
            checker.add_directory(directory).unwrap();
        }
        // A pawn takes the rook, which leaves a queen the tables hold: a
        // win in one move with them, in none where they hold the position
        // itself, its counter at 0, and no short win without them.
        let pawn = from_fen("8/8/5k2/8/2r5/3P4/8/K3Q3 w - - 3 1").unwrap();
        let short = |pos: &Position, tables| {
            crate::format::short(pos, shakmaty::Color::White, tables)
                .map(|(length, m)| (length, m.is_some()))
        };
        assert_eq!(short(&pawn, Some(&tables)), Some((1, true)));
        assert_eq!(short(&pawn.at_counter(0), Some(&tables)), Some((0, false)));
        assert_eq!(short(&pawn, None), None);
        for (fen, exact) in [
            ("8/2k4K/8/8/2Np2p1/2P4P/3B4/8 w - - 0 1", false),
            ("8/N7/2P1k3/2p5/3Kn3/2R5/5P2/8 w - - 0 1", false),
            ("1k1r4/p7/8/2p5/4P3/8/2Q3P1/3K4 w - - 0 1", true),
        ] {
            let root = from_fen(fen).unwrap().to_atomic();
            let solve = |places: Option<usize>| {
                let deadline = Instant::now() + Duration::from_secs(120);
                let mut search =
                    Dfpn::new(&root, Some(&tables), Guide::Hand, deadline, split(64, 0));
                if let Some(places) = places {
                    Arc::get_mut(&mut search.store).unwrap().proofs = Proofs::sized(places, false);
                }
                search.checking = true;
                search.set_tablebase_wins(!exact);
                (search.solve(&root), search)
            };
            // Room for half the proofs the search keeps when it drops none,
            // its mates in one aside, which go first. From a third to three
            // quarters would do.
            let (_, roomy) = solve(None);
            assert_eq!(roomy.short_drops(), 0, "{fen}");
            roomy.proofs().drop_mates();
            let (found, search) = solve(Some(roomy.proofs().taken() / 2));
            assert!(
                found.is_some() && search.short_drops() > 0,
                "{fen}: found={found:?} short_drops={} kept={:?} full={}",
                search.short_drops(),
                search.proofs_kept(),
                search.proofs_full(),
            );
            assert!(search.checked > 0, "{fen}");
            let read = (!exact).then_some((&tables, &checker));
            let length = found.unwrap();
            assert!(
                checked_length_with(&search, &root, length, read) <= length,
                "{fen}"
            );
        }
    }

    /// A search told to stop stops at its next look at the clock, within
    /// 1024 nodes, as at its deadline, and claims no win.
    #[test]
    fn stops_when_told() {
        let root = Atomic::default();
        let deadline = Instant::now() + Duration::from_secs(60);
        let stop = std::sync::atomic::AtomicBool::new(true);
        let mut search = Dfpn::new(&root, None, Guide::Hand, deadline, split(4, 0));
        search.set_stop(&stop);
        assert_eq!(search.solve(&root), None);
        assert!(search.stopped && search.nodes < 2048, "{}", search.nodes);
    }

    /// Proofs that fill drop their mates in one, and the search goes on to the
    /// win it finds with room to spare, in nearly as many nodes, its proof
    /// whole; where they keep up, nothing is dropped. The drop can be forced
    /// at any share of the proofs.
    #[test]
    fn drops_its_mates_and_goes_on() {
        let root = from_fen("r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1")
            .unwrap()
            .to_atomic();
        let solve = |slots, share: Option<f64>| {
            let deadline = Instant::now() + Duration::from_secs(60);
            let mut search = Dfpn::new(&root, None, Guide::Hand, deadline, split(4, 0));
            Arc::get_mut(&mut search.store).unwrap().proofs = Proofs::sized(slots, false);
            if let Some(share) = share {
                search.set_drop_mates_at(share);
            }
            let found = search.solve(&root);
            let written = found.map(|_| checked_length(&search, &root));
            (
                found,
                written,
                search.nodes,
                search.mates_dropped,
                search.proofs_full(),
            )
        };
        let (found, written, nodes, dropped, full) = solve(1024, None);
        assert_eq!((dropped, full), (None, false));
        assert!(found.is_some() && written <= found, "{found:?} {written:?}");
        for (slots, share) in [(480, None), (1024, Some(0.3)), (1024, Some(0.0))] {
            let (again, written, more, dropped, full) = solve(slots, share);
            assert_eq!((again, full), (found, false), "{slots} {share:?}");
            assert!(dropped.is_some_and(|at| at < more), "{slots} {share:?}");
            assert!(written <= again, "{slots} {share:?}");
            assert!(more <= nodes + nodes / 5, "{slots} {share:?}: {more} nodes");
        }
    }

    /// Under a limit, Antichess's guide takes positions below the root with
    /// the attacker to move for harder than its network does, and without one
    /// for no harder. Where the limit lies below a known win, disproof numbers
    /// count in eighths and the network half as much for them.
    #[test]
    fn antichess_corrects_its_guide_by_side_only_under_a_limit() {
        use super::guide::GuideStep;
        use crate::antichess::aid::Guide as Network;
        use crate::chess::Aid;
        use crate::variant::Antichess;

        type Hints = <Antichess as crate::chess::Rules>::Aid;
        let network =
            Network::from_bytes(&crate::antichess::network::testing::sample_network()).unwrap();
        let root: shakmaty::variant::Antichess =
            crate::chess::parse_fen("7k/p7/8/8/8/8/3P4/KN4R1 w - - 0 1").unwrap();
        let pos = crate::chess::position::Position::<crate::chess::position::Anti>::of(&root);
        // The root's step, and the same position's further down the line,
        // which the network finds no easier or harder than the root.
        let steps = |attacker, most, below| {
            let mut search = Dfpn::<Antichess>::for_rules(attacker, (1, 1), 1).unwrap();
            search.aid().set_network(&network);
            search.most = most;
            search.set_below_win(below);
            [0, 1].map(|level| {
                let left = most.unwrap_or(u32::MAX);
                <Hints as Aid<Antichess>>::expands(search.aid(), &pos, level, left);
                let attacking = attacker == shakmaty::Color::White;
                let step = <Hints as Aid<Antichess>>::step(&mut search, &pos, attacking, &[], 1);
                search.path.push(pos.key());
                match step {
                    Some(GuideStep::Scale { proof, disproof }) => (proof, disproof),
                    _ => panic!("no step"),
                }
            })
        };
        let near = |(proof, disproof): (f32, f32), even: [f32; 2], by: [f32; 2]| {
            (proof / even[0] / by[0] - 1.0).abs() < 1e-3
                && (disproof / even[1] * by[1] - 1.0).abs() < 1e-3
        };
        let (white, black) = (shakmaty::Color::White, shakmaty::Color::Black);
        for (attacker, most, below, by) in [
            (white, None, false, 0.0f32),
            (white, Some(30), false, 1.25),
            (white, Some(30), true, 1.25),
            (black, None, false, 0.0),
            (black, Some(30), false, 0.0),
        ] {
            let [first, second] = steps(attacker, most, below);
            let (parts, share) = if below { (8.0, 0.5) } else { (1.0, 1.0) };
            let even = [first.0, first.0 / parts];
            let case = format!("{attacker} {most:?} {below}");
            assert!(near(first, even, [1.0; 2]), "{case} {first:?}");
            let by = [by.exp(), (share * by).exp()];
            assert!(near(second, even, by), "{case} {second:?}");
        }
    }

    /// A search that shortens a win asks a costly guide up to `ASKS_FOR` times
    /// the last win's nodes, and from there on for the last quarter of each
    /// doubling, wherever it is asked from.
    #[test]
    fn takes_turns_with_a_costly_guide() {
        use super::{ASKS_FOR, WON_LEAST, turn};

        let won_at = 10_000;
        let mut nodes = won_at;
        let turns: Vec<(bool, u64)> = std::iter::repeat_with(|| {
            let (quiet, ends) = turn(nodes, won_at);
            assert_eq!(turn((nodes + ends) / 2, won_at), (quiet, ends));
            nodes = ends;
            (quiet, ends / won_at)
        })
        .take(6)
        .collect();
        let expected = [
            (false, 4),
            (true, 7),
            (false, 8),
            (true, 14),
            (false, 16),
            (true, 28),
        ];
        assert_eq!(turns, expected);
        assert_eq!(turn(0, 0), (false, ASKS_FOR * WON_LEAST));
        assert_eq!(turn(u64::MAX, 1), (false, u64::MAX));
    }

    /// Antichess takes turns with its network in a long pass, which stops at
    /// its budget and goes on from there like any other. The next search asks
    /// the network from its first node on.
    #[test]
    fn antichess_goes_without_its_network_in_turns() {
        use super::{ASKS_FOR, WON_LEAST};
        use crate::antichess::aid::Guide as Network;
        use crate::variant::Antichess;

        let network =
            Network::from_bytes(&crate::antichess::network::testing::sample_network()).unwrap();
        let root = crate::chess::parse_fen("8/8/8/6N1/P7/8/5PP1/3n4 w - - 0 1").unwrap();
        let new = |threads| {
            let mut search =
                Dfpn::<Antichess>::for_rules(shakmaty::Color::White, (16, 8), threads).unwrap();
            search.aid().set_network(&network);
            search
        };
        // The first win is the shortest, and the pass that proves it goes past
        // the first turn without the network.
        let mut search = new(1);
        let first = search.solve(&root).unwrap();
        let won_at = search.nodes;
        let short = search.shorten(&root, first, won_at, |_, _| {});
        assert_eq!(
            (short.length, short.passes, short.shortest),
            (first, 1, true)
        );
        let asked = ASKS_FOR * won_at.max(WON_LEAST);
        assert!(search.nodes > asked / 4 * 7, "{} {asked}", search.nodes);
        // Asking throughout, the same pass goes another way.
        let mut asking = new(1);
        asking.solve(&root);
        asking.set_most(first - 1);
        assert_eq!(asking.solve(&root), None);
        assert_ne!(asking.nodes, search.nodes);

        let proved_at = search.nodes;
        search.clear();
        search.set_bound(None);
        assert_eq!(search.solve(&root), Some(first));
        assert_eq!(search.nodes - proved_at, won_at);

        // Paused within a turn, and by several threads.
        let mut paused = new(1);
        paused.solve(&root);
        paused.set_limit(asked + asked / 2);
        let short = paused.shorten(&root, first, won_at, |_, _| {});
        assert!(paused.stopped && !short.shortest);
        assert_eq!(paused.nodes, asked + asked / 2);
        paused.clear_stopped(Duration::ZERO);
        paused.set_limit(u64::MAX);
        assert!(paused.shorten(&root, first, won_at, |_, _| {}).shortest);
        let mut together = new(3);
        let first = together.solve(&root).unwrap();
        let won_at = together.nodes;
        let short = together.shorten(&root, first, won_at, |_, _| {});
        assert!(short.shortest && !together.stopped);
    }

    /// Under a limit, a position's entries for near numbers of moves left
    /// stand in for the one it lacks: a refutation with more moves left as it
    /// is, else the nearest open entry, that with more moves first, dearer to
    /// prove with fewer moves left and cheaper with more.
    #[test]
    fn near_numbers_of_moves_left_lend_theirs() {
        type Search = Dfpn<'static, crate::variant::Antichess>;
        let known = |search: &Search, hash, left| {
            let numbers = search.known(hash, 0, left)?.numbers;
            Some((numbers.proof, numbers.disproof))
        };
        let store = |search: &mut Search, hash, left, value| {
            let key = search.key(hash, left);
            search.store(key, 0, value, 1);
        };
        let open = |proof, disproof| Value::open(Numbers { proof, disproof });
        let mut search = Search::for_rules(shakmaty::Color::White, (1, 1), 1).unwrap();
        search.set_most(20);

        // 12 to 15 moves left are kept together.
        let hash = 0x0123_4567_89ab_cdef;
        store(&mut search, hash, 14, open(90, 64));
        assert_eq!(known(&search, hash, 14), Some((90, 64)));
        assert_eq!(known(&search, hash, 15), Some((67, 85)));
        assert_eq!(known(&search, hash, 13), Some((120, 48)));
        assert_eq!(known(&search, hash, 12), Some((160, 36)));
        assert_eq!(known(&search, hash, 11), None);
        assert_eq!(known(&search, hash, 16), None);
        store(&mut search, hash, 12, open(1_000, 1));
        assert_eq!(known(&search, hash, 13), Some((120, 48)));
        store(&mut search, hash, 15, Value::DRAWN);
        assert_eq!(known(&search, hash, 13), Some((INFINITY, 0)));
        assert_eq!(known(&search, hash, 14), Some((90, 64)));

        // Too few moves to win in say nothing of more, and no number is lent
        // as a win or a refutation.
        let hash = 0xfedc_ba98_7654_3210;
        store(&mut search, hash, 13, Value::DRAWN);
        assert_eq!(known(&search, hash, 14), None);
        assert_eq!(known(&search, hash, 12), Some((INFINITY, 0)));
        store(&mut search, hash, 14, open(INFINITY - 1, 1));
        assert_eq!(known(&search, hash, 15), Some((INFINITY / 4 * 3 - 1, 1)));
        let hash = hash ^ 1 << 63;
        store(&mut search, hash, 15, open(INFINITY - 1, 1));
        assert_eq!(known(&search, hash, 13), Some((INFINITY - 1, 1)));

        // Without a limit nothing depends on the moves left.
        let mut search = Search::for_rules(shakmaty::Color::White, (1, 1), 1).unwrap();
        store(&mut search, hash, 14, open(90, 64));
        assert_eq!(known(&search, hash, 3), Some((90, 64)));
    }

    /// A refutation that relies on the 50-move rule is lent with its counter:
    /// it says nothing at a lower one, and what rests on it relies on the rule
    /// too.
    #[test]
    fn a_lent_refutation_keeps_its_counter() {
        let mut search =
            Dfpn::<crate::variant::Antichess>::for_rules(shakmaty::Color::White, (1, 1), 1)
                .unwrap();
        search.set_most(20);
        let hash = 0x0123_4567_89ab_cdef;
        let key = search.key(hash, 15);
        search.store(key, 60, Value::DRAWN_FIFTY, 1);
        assert!(search.known(hash, 59, 14).is_none());
        let lent = search.known(hash, 60, 14).expect("a refutation");
        assert!(lent.numbers.disproof == 0 && lent.fifty);
    }

    /// A search that found no win within so many moves finds one within many
    /// more, in the smallest table too.
    #[test]
    fn a_shorter_limit_refutes_no_longer_one() {
        let root = crate::chess::parse_fen("8/5p2/8/8/8/4P3/8/R7 w - - 0 1").unwrap();
        let mut search =
            Dfpn::<crate::variant::Antichess>::for_rules(shakmaty::Color::White, (0, 1), 1)
                .unwrap();
        for (most, won) in [(2, false), (129, true)] {
            search.set_most(most);
            assert_eq!(search.solve(&root).is_some(), won, "within {most}");
            assert!(!search.stopped);
        }
    }

    /// A node budget stops the search where it says, and the same budget
    /// gives the same search again.
    #[test]
    fn repeats_under_a_node_budget() {
        let root = from_fen("r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1")
            .unwrap()
            .to_atomic();
        let run = || {
            let deadline = Instant::now() + Duration::from_secs(60);
            let mut search = Dfpn::new(&root, None, Guide::Hand, deadline, split(4, 0));
            search.set_limit(300);
            let found = search.solve(&root);
            (found, search.nodes, search.stopped)
        };
        let first = run();
        assert_eq!(first, run());
        assert!(first.1 >= 300 && first.2, "{first:?}");
    }

    /// A seed perturbs the search's path, not what it proves.
    #[test]
    fn proves_the_same_under_a_seed() {
        let root = from_fen("r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1")
            .unwrap()
            .to_atomic();
        let solve = |seed| {
            let deadline = Instant::now() + Duration::from_secs(60);
            let mut search = Dfpn::new(&root, None, Guide::Hand, deadline, split(4, 0));
            search.set_seed(seed);
            (search.solve(&root), search.nodes)
        };
        let (plain, seeded) = (solve(0), solve(1));
        assert!(
            plain.0.is_some() && seeded.0.is_some(),
            "{plain:?} {seeded:?}"
        );
        assert_ne!(plain.1, seeded.1, "the seed left the search unchanged");
    }

    /// A search with `threads` threads together, with a table and proofs of
    /// so many megabytes.
    fn together<'a>(root: &Atomic, threads: usize, memory: (usize, usize)) -> Dfpn<'a> {
        let deadline = Instant::now() + Duration::from_secs(60);
        Dfpn::try_with_threads(root, None, Guide::Hand, deadline, memory, threads).unwrap()
    }

    /// Only Atomic's table rounds, and only once it is asked to. A budget asks
    /// for it where it leaves under 2.5 bytes for each node.
    #[test]
    fn only_atomic_holds_more_in_its_table() {
        use super::{cramped, proofs_needed};
        use crate::table::{Known, Table};
        use crate::variant::{Antichess, Chess};
        use shakmaty::Color::White;

        let read_back = |table: &Table| {
            let entry = Known::Open {
                proof: 32769,
                disproof: 1,
                began: 0,
            };
            table.put(1, entry, 1, false);
            let Some(Known::Open { proof, .. }) = table.get(1, false) else {
                panic!("lost open entry");
            };
            proof
        };
        let memory = split(4, 3);
        let mut chess = Dfpn::<Chess>::for_rules(White, memory, 1).unwrap();
        let mut anti = Dfpn::<Antichess>::for_rules(White, memory, 1).unwrap();
        let mut atomic = together(&Atomic::default(), 1, memory);
        assert_eq!(read_back(atomic.table()), 32769);
        chess.compact_table().unwrap();
        anti.compact_table().unwrap();
        atomic.compact_table().unwrap();
        assert_eq!(read_back(chess.table()), 32769);
        assert_eq!(read_back(anti.table()), 32769);
        assert_eq!(read_back(atomic.table()), 32784);

        let billions = |n: u64| proofs_needed(None, Some(n * 1_000_000_000));
        assert!(cramped(800, billions(1)) && cramped(8192, billions(4)));
        assert!(!cramped(2560, billions(1)));
    }

    /// Threads that search together prove the wins one thread proves, each
    /// with a proof the checker confirms, also under a limit on moves, and
    /// settle a root with no win so short as refuted; they leave no mark of
    /// a thread below any position.
    #[test]
    fn threads_prove_what_one_proves() {
        for fen in [
            "r1b1kbnr/pp1pq2p/2n1ppp1/1B6/3PPB2/5N2/PPP2PPP/R2QK2R w KQkq - 0 1",
            "r1bqkbnr/1p1p2pp/p1n2p2/1B2p3/3PP3/2P2N2/PP3PPP/R1BQK2R w KQkq - 0 1",
            "r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1",
        ] {
            let root = from_fen(fen).unwrap().to_atomic();
            for (threads, compact) in [(2, false), (4, false), (4, true)] {
                let mut search = together(&root, threads, split(4, 0));
                if compact {
                    search.compact_table().unwrap();
                }
                assert!(search.solve(&root).is_some(), "{fen} with {threads}");
                assert!(!search.stopped && !search.proofs_full());
                checked_length(&search, &root);
                let busy = &search.store.busy;
                assert!(busy.iter().all(|slot| slot.load(Relaxed) == 0));
            }
        }
        let root = from_fen("r1bqkbnr/1p1p2pp/p1n2p2/1B2p3/3PP3/2P2N2/PP3PPP/R1BQK2R w KQkq - 0 1")
            .unwrap()
            .to_atomic();
        let deadline = Instant::now() + Duration::from_secs(60);
        let fewest = crate::search::Search::new(&root, None, deadline, 1 << 20)
            .solve(&root, 8)
            .unwrap();
        let mut search = together(&root, 3, split(4, 0));
        search.set_most(fewest);
        assert_eq!(search.solve(&root), Some(fewest));
        assert_eq!(checked_length(&search, &root), fewest);
        let mut search = together(&root, 3, split(4, 0));
        search.set_most(fewest - 1);
        assert_eq!(search.solve(&root), None);
        assert_eq!(search.root_numbers.map(|(_, disproof)| disproof), Some(0));
        assert!(!search.stopped);
    }

    /// Threads stop together at their node budget, which counts every
    /// thread's nodes, and once told to stop.
    #[test]
    fn threads_stop_together() {
        let root = Atomic::default();
        let mut search = together(&root, 3, split(4, 0));
        search.set_limit(100_000);
        assert_eq!(search.solve(&root), None);
        assert!(search.stopped, "{}", search.nodes);
        assert!(
            (100_000..100_000 + 3 * 4096).contains(&search.nodes),
            "{}",
            search.nodes
        );
        let stop = std::sync::atomic::AtomicBool::new(true);
        let mut search = together(&root, 3, split(4, 0));
        search.set_stop(&stop);
        assert_eq!(search.solve(&root), None);
        assert!(
            search.stopped && search.nodes < 3 * 4096,
            "{}",
            search.nodes
        );
    }

    /// Threads whose proofs fill drop their mates in one, once, while the
    /// others wait, and go on to the win; proofs too small for it fill again
    /// and stop them all, with no win claimed. A table of one cluster, whose
    /// filter goes stale at every count, has them rebuild it while the
    /// others wait, again and again.
    #[test]
    fn threads_share_their_changes() {
        let root = from_fen("r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1")
            .unwrap()
            .to_atomic();
        let mut search = together(&root, 4, split(4, 0));
        Arc::get_mut(&mut search.store).unwrap().proofs = Proofs::sized(4096, true);
        search.set_drop_mates_at(0.05);
        assert!(search.solve(&root).is_some());
        assert!(search.mates_dropped.is_some() && !search.proofs_full());
        checked_length(&search, &root);
        let mut search = together(&root, 4, split(4, 0));
        Arc::get_mut(&mut search.store).unwrap().proofs = Proofs::new(0, true).unwrap();
        assert_eq!(search.solve(&root), None);
        assert!(search.proofs_full() && search.stopped && search.mates_dropped.is_some());
        let mut search = together(&root, 4, (0, 4));
        assert!(search.solve(&root).is_some());
        checked_length(&search, &root);
    }

    /// Threads whose proofs fill again once their mates in one are gone drop
    /// their short proofs while the others wait, as often as they fill, and
    /// go on to the win, its proof whole. Two threads' lines keep more long
    /// proofs than one's, which at this size now and then leaves too little
    /// room: the search then stops, claiming no win, and another is run.
    #[test]
    fn threads_drop_their_short_proofs() {
        let root = from_fen("r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1")
            .unwrap()
            .to_atomic();
        let won = (0..20).any(|_| {
            let mut search = together(&root, 2, split(4, 0));
            Arc::get_mut(&mut search.store).unwrap().proofs = Proofs::sized(256, true);
            search.checking = true;
            let found = search.solve(&root);
            assert_eq!(found.is_none(), search.proofs_full());
            if found.is_some() {
                checked_length(&search, &root);
            }
            found.is_some() && search.short_drops() > 0
        });
        assert!(won);
    }

    /// Threads that find the table's filter a quarter set drop it while the
    /// others wait, and each stops reading it.
    #[test]
    fn threads_drop_a_dense_filter() {
        let root = Atomic::default();
        let mut search = together(&root, 4, split(4, 0));
        // A third of the filter's 2^20 bits, each position's check bits a bit
        // of their own.
        for i in 0..(1u32 << 20) / 3 {
            let check = u64::from(i.wrapping_mul(0x9e37_79b9));
            search.table().note(check << 32, true);
        }
        assert!(search.table().filter_is_dense() && search.filtering);
        search.set_limit(20_000);
        assert_eq!(search.solve(&root), None);
        assert!(search.stopped && !search.table().filtering() && !search.filtering);
    }

    /// A seed for each thread: the threads' paths differ, and so do their
    /// nodes, while what they prove does not.
    #[test]
    fn threads_search_with_seeds_of_their_own() {
        let root = from_fen("r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1")
            .unwrap()
            .to_atomic();
        for seed in [0, 7] {
            let mut search = together(&root, 2, split(4, 0));
            search.set_seed(seed);
            assert!(search.solve(&root).is_some(), "{seed}");
            checked_length(&search, &root);
        }
    }

    /// A busy position's number grows by 1% for each thread below it, by at
    /// least 1, and stays below infinity; a settled one's, or a number no
    /// thread is below, stays as it is.
    #[test]
    fn crowding_grows_a_busy_number() {
        assert_eq!(crowd(40, 1, 0), 40);
        assert_eq!(crowd(40, 1, 1), 41);
        assert_eq!(crowd(40, 1, 3), 43);
        assert_eq!(crowd(1, 1, 2), 3);
        assert_eq!(crowd(250, 1, 1), 253);
        assert_eq!(crowd(250, 1, 2), 256);
        assert_eq!(crowd(0, 1, 3), 0);
        assert_eq!(crowd(INFINITY, 1, 3), INFINITY);
        assert_eq!(crowd(INFINITY - 1, 1, 1), INFINITY - 1);
        assert_eq!(crowd(INFINITY / 2, 1, 100), INFINITY - 1);
        // In units 16 times finer, by at least a whole one.
        assert_eq!(crowd(40, 16, 3), 88);
        assert_eq!(crowd(1_600, 16, 1), 1_616);
        assert_eq!(crowd(4_000, 16, 1), 4_040);
        assert_eq!(crowd(0, 16, 3), 0);
    }

    /// Together, a child is chosen, and its parent numbered, by the
    /// children's deciding numbers as seen, while the other numbers sum as
    /// they are; a child already dearer than the second best is not looked
    /// at.
    #[test]
    fn combine_chooses_by_the_numbers_seen() {
        let child = |proof, disproof| Child {
            m: Default::default(),
            hash: u64::from(proof),
            counter: 0,
            value: Value::open(Numbers { proof, disproof }),
            exploded: false,
            winning: false,
            score: 0,
            simulated: 0,
            fresh: false,
            group: false,
            weight: 1,
        };
        let children = [child(10, 5), child(11, 7), child(30, 1)];
        let (value, best, second, _) =
            combine::<false>(&children, true, 0, 1, 1, |_, deciding| deciding);
        assert_eq!((value.numbers.proof, value.numbers.disproof), (10, 13));
        assert_eq!((best, second), (0, 11));
        // Two threads below the first child: 10 is seen as 12.
        let mut looked = Vec::new();
        let (value, best, second, _) =
            combine::<false>(&children, true, 0, 1, 1, |child, deciding| {
                looked.push(deciding);
                crowd(deciding, 1, if child.hash == 10 { 2 } else { 0 })
            });
        assert_eq!((value.numbers.proof, value.numbers.disproof), (11, 13));
        assert_eq!((best, second), (1, 12));
        assert_eq!(looked, [10, 11]);
        // Defending, the disproof numbers decide.
        let (value, best, second, _) =
            combine::<false>(&children, false, 0, 1, 1, |child, deciding| {
                crowd(deciding, 1, u16::from(child.hash == 30))
            });
        assert_eq!((value.numbers.proof, value.numbers.disproof), (51, 2));
        assert_eq!((best, second), (2, 5));
    }

    /// `combine` keeps single-ancestor cycle refutations cacheable, flags
    /// multi-ancestor combinations as `multi_cycle`, and clears internal
    /// cycles at or below `depth`.
    #[test]
    fn combine_tracks_single_and_multi_ancestor_cycles() {
        let refuted = |cycle, multi_cycle, fifty| Child {
            m: Default::default(),
            hash: 0,
            counter: 0,
            value: Value {
                numbers: super::LOST,
                cycle,
                multi_cycle,
                fifty,
                began: 0,
            },
            exploded: false,
            winning: false,
            score: 0,
            simulated: 0,
            fresh: false,
            group: false,
            weight: 1,
        };
        // Same ancestor plus an internal cycle (>= depth 6) stays single-ancestor.
        let same = [
            refuted(2, false, false),
            refuted(2, false, false),
            refuted(6, false, false),
        ];
        let (val, _, _, _) = combine::<false>(&same, true, 6, 1, 1, |_, d| d);
        assert_eq!((val.cycle, val.multi_cycle), (2, false));

        // Two distinct external ancestors (2 and 4 < depth 6) become multi_cycle.
        let mixed = [refuted(2, false, false), refuted(4, false, false)];
        let (val, _, _, _) = combine::<false>(&mixed, true, 6, 1, 1, |_, d| d);
        assert_eq!((val.cycle, val.multi_cycle), (2, true));

        // Unwinding to depth <= 2 clears multi_cycle back to ANY_LINE.
        let (val, _, _, _) = combine::<false>(&[refuted(2, true, false)], true, 2, 1, 1, |_, d| d);
        assert_eq!((val.cycle, val.multi_cycle), (super::ANY_LINE, false));

        // Defending prefers single-cycle over multi-cycle at the same depth.
        let def = [refuted(3, true, false), refuted(3, false, true)];
        let (val, _, _, _) = combine::<false>(&def, false, 6, 1, 1, |_, d| d);
        assert_eq!((val.cycle, val.multi_cycle, val.fifty), (3, false, true));
    }

    #[test]
    fn damped_combine_and_share_invert_each_other() {
        let open = |proof, disproof| Child {
            m: Default::default(),
            hash: u64::from(proof),
            counter: 0,
            value: Value::open(Numbers { proof, disproof }),
            exploded: false,
            winning: false,
            score: 0,
            simulated: 0,
            fresh: false,
            group: false,
            weight: 1,
        };
        let won = || Child {
            m: Default::default(),
            hash: 0,
            counter: 0,
            value: Value::WON,
            exploded: false,
            winning: false,
            score: 0,
            simulated: 0,
            fresh: false,
            group: false,
            weight: 1,
        };
        for floor in [1u32, 4, 16, 32] {
            for damp in [0u32, 1, 2, 4] {
                // Fresh children with proof <= floor always combine to their exact sum.
                let fresh = [open(1, 5), open(1, 3), won(), open(1, 7)];
                let (val, _, _, _) = combine::<false>(&fresh, false, 0, damp, floor, |_, d| d);
                assert_eq!(val.numbers.proof, 3, "floor={floor} damp={damp}");

                // Raising `best`'s proof number to `floored_damped_share(limit)` reaches `limit`,
                // and `child_limit - 1` stays strictly below `limit`.
                let cases = [
                    vec![open(5, 1), open(20, 4), open(9, 7)],
                    vec![open(20, 1), open(5, 4), open(9, 7)],
                    vec![open(12, 1), won()],
                    vec![open(3, 1), open(15, 2), open(15, 5), open(8, 9)],
                    vec![open(1, 1), open(100, 2), open(40, 3), open(16, 4)],
                    vec![open(50, 1), open(50, 2), open(12, 3), open(100, 4)],
                ];
                for mut children in cases {
                    let (val, best, _, state) =
                        combine::<false>(&children, false, 0, damp, floor, |_, d| d);
                    let own = children[best].value.numbers.proof;
                    for bump in [1u32, 2, 5, 17, 50, 150] {
                        let limit = val.numbers.proof + bump;
                        let child_limit = super::floored_damped_share(
                            limit,
                            val.numbers.proof,
                            own,
                            best,
                            state,
                            damp,
                            floor,
                        );
                        assert!(child_limit > own, "floor={floor} damp={damp} limit={limit}");
                        children[best].value.numbers.proof = child_limit;
                        let (after, _, _, _) =
                            combine::<false>(&children, false, 0, damp, floor, |_, d| d);
                        children[best].value.numbers.proof = child_limit - 1;
                        let (below, _, _, _) =
                            combine::<false>(&children, false, 0, damp, floor, |_, d| d);
                        children[best].value.numbers.proof = own;
                        assert!(
                            after.numbers.proof >= limit && below.numbers.proof < limit,
                            "floor={floor} damp={damp} limit={limit} child={child_limit} after={} below={}",
                            after.numbers.proof,
                            below.numbers.proof
                        );
                    }
                }
            }
        }
    }

    /// An open child with these numbers, which count `weight` times as hard to
    /// refute (`Rules::WEIGHTED_DEFENCE`).
    fn open_child(proof: u32, disproof: u32, weight: u8) -> Child {
        Child {
            m: Move::default(),
            hash: 0,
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

    /// Takes the search one ply down, below the first of these children, as
    /// `mid` does.
    fn descend<V: Rules>(
        search: &mut Dfpn<'_, V>,
        attacking: bool,
        (damp, floor): (u32, u32),
        children: Vec<Child>,
    ) {
        let depth = search.line_len;
        search.buffers.resize_with(depth, Vec::new);
        search.buffers.push(children);
        search.levels[depth] = Level {
            best: 0,
            attacking,
            damp,
            floor,
        };
        search.line_len = depth + 1;
    }

    /// A small search beside another says the same of a position again, with
    /// others looked at in between, and the other goes on as if alone.
    #[test]
    fn a_look_beside_a_search_starts_afresh() {
        let [root, other, defending] = [
            "r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1",
            "rnbqkbnr/ppp1pppp/3p4/8/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 0 2",
            "rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R b KQkq - 1 1",
        ]
        .map(|fen| from_fen(fen).unwrap().to_atomic());
        let deadline = Instant::now() + Duration::from_secs(60);
        let twice = |between: &mut dyn FnMut(&Dfpn)| {
            let mut search = Dfpn::new(&root, None, Guide::Hand, deadline, split(4, 0));
            let mut numbers = [None; 2];
            for (limit, numbers) in [500, 1000].into_iter().zip(&mut numbers) {
                search.set_limit(limit);
                search.stopped = false;
                assert_eq!(search.solve(&root), None);
                *numbers = search.root_numbers;
                between(&search);
            }
            (numbers, search.nodes)
        };
        let mut looks = Vec::new();
        let beside = twice(&mut |search| {
            let mut side = search.beside().unwrap();
            for (pos, attacker) in
                [&root, &other, &defending, &other, &root].map(|pos| (pos, shakmaty::Color::White))
            {
                side.clear();
                side.set_attacker(attacker);
                (side.nodes, side.record) = (0, true);
                side.set_limit(256);
                side.solve(pos);
                let recorded = side.recorded.take().expect("the features");
                looks.push((side.root_numbers, side.nodes, recorded));
            }
        });
        assert_eq!(beside, twice(&mut |_| ()));
        let (first, second) = looks.split_at(5);
        assert_eq!(first, second);
        assert_eq!((&first[0], &first[1]), (&first[4], &first[3]));
        assert!(first.iter().all(|look| look.1 == 256));
    }

    /// The root's numbers rebuilt from the line combine each position's other
    /// children with the numbers below, from the deepest position's child as
    /// it was chosen up, as `combine` does: the attacker's least proof number
    /// and summed disproof numbers, the defender's the other way round,
    /// sums short of infinity; without a line, the root's own.
    #[test]
    fn rebuilds_the_roots_numbers_from_the_line() {
        let root = Atomic::default();
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut search = Dfpn::new(&root, None, Guide::Hand, deadline, split(4, 0));
        search.root = (3, 4);
        assert_eq!(search.root_now(), (3, 4));
        let open = |proof, disproof| open_child(proof, disproof, 1);
        descend(&mut search, true, (1, 1), vec![open(50, 9), open(7, 10)]);
        descend(&mut search, false, (1, 1), vec![open(40, 9), open(8, 6)]);
        // As it was when the search went down; the others' are from below.
        descend(&mut search, true, (1, 1), vec![open(2, 4)]);
        // Below: (2, 4); defending: (8 + 2, min(6, 4)) = (10, 4); attacking:
        // (min(7, 10), 10 + 4) = (7, 14).
        assert_eq!(search.root_now(), (7, 14));
        search.buffers[0][1] = open(7, INFINITY - 2);
        assert_eq!(search.root_now(), (7, INFINITY - 1));
        // Antichess's attacker counts as the move it went on with, unless that
        // one has failed.
        let mut search =
            Dfpn::<crate::variant::Antichess>::for_rules(shakmaty::Color::White, (16, 8), 1)
                .unwrap();
        descend(&mut search, true, (1, 1), vec![open(50, 9), open(7, 10)]);
        assert_eq!(search.root_now(), (50, 19));
        search.buffers[0][0] = open(INFINITY, 0);
        assert_eq!(search.root_now(), (7, 10));
    }

    /// Against a king with few pieces, where the search damps its sums, the
    /// rebuilt numbers are damped as it damps them there.
    #[test]
    fn rebuilds_damped_numbers_from_the_line() {
        use shakmaty::Color;

        use crate::chess::parse_fen;

        let mut search =
            Dfpn::<crate::variant::Chess>::for_rules(Color::White, (16, 8), 1).unwrap();
        for (fen, damping) in [
            ("8/8/8/3k4/8/8/8/R3K3 b - - 0 1", (4, 1)),
            ("8/8/2p5/2k5/8/2K5/8/R7 b - - 0 1", (8, 4)),
        ] {
            let root: shakmaty::Chess = parse_fen(fen).unwrap();
            let board = <crate::variant::Chess as Rules>::Board::of(&root);
            let mut children = Vec::new();
            search.score(&board, false, u32::MAX, &mut children);
            assert_eq!(
                crate::variant::Chess::damp_numbers(&board, false, &children),
                damping
            );
            // Below the first child, whose proof number stays under the floor,
            // reaches it, or passes the other children's.
            for proof in [1, 2, 4, 5, 200] {
                search.line_len = 0;
                descend(&mut search, false, damping, children.clone());
                descend(&mut search, true, (1, 1), vec![open_child(proof, 3, 1)]);
                let mut below = children.clone();
                below[0] = open_child(proof, 3, 1);
                let (damp, floor) = damping;
                let (now, ..) = combine::<false>(&below, false, 0, damp, floor, |_, d| d);
                assert_eq!(
                    search.root_now(),
                    (now.numbers.proof, now.numbers.disproof),
                    "{fen} {proof}"
                );
            }
        }
    }

    /// A search's progress lines carry its line, the moves open along it, the
    /// root move it has searched most and the root's numbers rebuilt from the
    /// line with their peak; the search itself goes as it would without them,
    /// and keeps no line unless it reports or is asked to.
    #[test]
    fn reports_its_line_and_numbers() {
        let root = Atomic::default();
        let run = |progress: bool, keep: bool| {
            let deadline = Instant::now() + Duration::from_secs(60);
            let mut search = Dfpn::new(&root, None, Guide::Hand, deadline, split(4, 0));
            search.set_limit(20_000);
            let records = Arc::new(std::sync::Mutex::new(Vec::new()));
            if progress {
                let kept = records.clone();
                search.set_progress_sink(
                    Duration::ZERO,
                    Box::new(move |record| kept.lock().unwrap().push(record.clone())),
                );
            }
            if keep {
                search.keep_line();
            }
            let found = search.solve(&root);
            let records = records.lock().unwrap().clone();
            (found, search.nodes, search.line(), records)
        };
        let (found, nodes, line, records) = run(true, false);
        let (kept_found, kept_nodes, kept_line, _) = run(false, true);
        assert_eq!((found, nodes, &line), (kept_found, kept_nodes, &kept_line));
        let (quiet_found, quiet_nodes, quiet_line, _) = run(false, false);
        assert_eq!((found, nodes), (quiet_found, quiet_nodes));
        assert!(quiet_line.0.is_empty() && quiet_line.1.is_empty());
        // A report at most every 1,024 nodes, where the clock is read.
        assert!(records.len() >= 10, "{}", records.len());
        let mut peak = 0;
        for record in &records {
            let moves = record["line"].as_array().unwrap();
            let open = record["open"].as_array().unwrap();
            assert!(!moves.is_empty() && moves.len() <= super::LINE, "{record}");
            assert_eq!(moves.len(), open.len(), "{record}");
            let mut pos = root.clone();
            for (uci, open) in moves.iter().zip(open) {
                let m = uci
                    .as_str()
                    .unwrap()
                    .parse::<shakmaty::uci::UciMove>()
                    .unwrap();
                pos.play_unchecked(m.to_move(&pos).unwrap());
                assert!(open.as_u64().unwrap() >= 1, "{record}");
            }
            let most = record["most_searched"].as_str().unwrap();
            assert!(
                root.legal_moves()
                    .iter()
                    .any(|&m| shakmaty::uci::UciMove::from_standard(m).to_string() == most),
                "{record}"
            );
            let proof = record["proof"].as_u64().unwrap();
            assert!(proof > 0 && proof < u64::from(INFINITY), "{record}");
            peak = peak.max(proof);
            assert_eq!(record["peak"].as_u64(), Some(peak), "{record}");
        }
        // Stopped, the search tells the line it was on.
        assert!(
            !line.0.is_empty() && line.0.len() == line.1.len(),
            "{line:?}"
        );
    }

    /// A search that keeps its trace goes as it would without one. It records
    /// the root's numbers at every doubling of its nodes and where it stopped,
    /// the same each time.
    #[test]
    fn traces_how_it_went() {
        let root = Atomic::default();
        let run = |trace: bool| {
            let deadline = Instant::now() + Duration::from_secs(60);
            let mut search = Dfpn::new(&root, None, Guide::Hand, deadline, split(4, 0));
            search.set_limit(300_000);
            if trace {
                search.keep_trace();
            }
            let found = search.solve(&root);
            (found, search.nodes, search.take_trace())
        };
        let (found, nodes, trace) = run(true);
        assert_eq!(run(true).2, trace);
        assert_eq!(run(false), (found, nodes, Vec::new()));
        let at: Vec<u64> = trace.iter().map(|r| r["nodes"].as_u64().unwrap()).collect();
        assert_eq!(at.len(), 4, "{at:?}");
        for (at, due) in at.iter().zip([1 << 16, 1 << 17, 1 << 18, nodes]) {
            assert!((due..due + 2048).contains(at), "{at} for {due}");
        }
        for record in &trace {
            let pair = |name: &str| [0, 1].map(|i| record[name][i].as_u64().unwrap());
            let (low, mean, high) = (pair("low"), pair("mean"), pair("high"));
            for i in [0, 1] {
                assert!(0 < low[i] && low[i] <= mean[i], "{record}");
                assert!(
                    mean[i] <= high[i] && high[i] < u64::from(INFINITY),
                    "{record}"
                );
            }
            assert!(record["proof"].as_u64().unwrap() > 0, "{record}");
            assert!(!record["open"].as_array().unwrap().is_empty(), "{record}");
            let share = record["share"].as_f64().unwrap();
            assert!(0.0 < share && share <= 1.0, "{record}");
        }
    }

    /// A search that estimates what it still needs goes as it would without.
    /// It says nothing until it has gone on for a while, and nothing at all
    /// without a guide or once the root is settled.
    #[test]
    fn estimates_what_it_still_needs() {
        let network = crate::nnue::tests::network();
        // How the search went, what its last progress line told, and what it
        // tells once it has stopped.
        let run = |root: &Atomic, guide: Guide<'static>, nodes: u64, live: Option<bool>| {
            let deadline = Instant::now() + Duration::from_secs(60);
            let mut search = Dfpn::new(root, None, guide, deadline, split(4, 0));
            search.set_limit(nodes);
            let last = Arc::new(std::sync::Mutex::new(None));
            let line = last.clone();
            let sink = move |record: &serde_json::Value| {
                *line.lock().unwrap() = record.get("estimate").cloned();
            };
            search.set_progress_sink(Duration::ZERO, Box::new(sink));
            if let Some(live) = live {
                search.keep_estimate(live);
            }
            let found = search.solve(root);
            let told = last.lock().unwrap().take();
            let went = (found, search.nodes, search.root_numbers);
            (went, told, search.estimate())
        };
        let root = Atomic::default();
        let network = Guide::Network(network);
        let (went, told, estimate) = run(&root, network, 300_000, Some(true));
        let estimate = estimate.unwrap();
        assert!(estimate.won >= 0.0 && estimate.won <= 1.0, "{estimate:?}");
        assert!(estimate.horizon > 9_000_000_000, "{estimate:?}");
        assert!(told.is_some());
        let (same, told, last) = run(&root, network, 300_000, Some(false));
        assert_eq!((same, told, last), (went, None, Some(estimate)));
        assert_eq!(run(&root, network, 300_000, None), (went, None, None));
        assert_eq!(run(&root, network, 100_000, Some(true)).2, None);
        assert_eq!(run(&root, Guide::None, 300_000, Some(true)).2, None);
        let mate = crate::position("4k3/3p4/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
        let (went, _, estimate) = run(&mate, network, 300_000, Some(true));
        assert!(went.0.is_some() && estimate.is_none());
    }

    /// A search with the network and the model takes every position's value
    /// and first layer from its parent's, and grades a plain move without
    /// its position: both as computed from scratch, which `Frames::value`
    /// and `grade` assert at each position and move where debug assertions
    /// are on, as in tests. The searches open with pieces to blow up, kings
    /// that move and an ending; the test passes without checking when
    /// Atomic's default network or model is not in `data/`, where
    /// `data/fetch.sh` puts them.
    #[test]
    fn a_search_values_positions_as_from_scratch() {
        let file = |what| {
            let (name, _) = crate::defaults::listed(what).unwrap();
            std::path::Path::new("data").join(name)
        };
        let (network, model) = (file("atomic"), file("atomic-model"));
        if !cfg!(debug_assertions) || !network.exists() || !model.exists() {
            return;
        }
        let network = crate::nnue::Network::load(&network).unwrap();
        let model = crate::model::Model::load(&model).unwrap();
        let mut nodes = 0;
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rn2k2r/pp3ppp/2p5/3pP3/8/2N5/PPP2PPP/R3K2R w KQkq d6 0 1",
            "r3k2r/1P4pp/8/2pP4/8/8/p5PP/R3K2R w KQkq c6 0 1",
            "r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1",
            "8/1p4pp/2pk4/8/P6P/7B/1PP5/6K1 w - - 1 20",
        ] {
            let root = from_fen(fen).unwrap().to_atomic();
            let mut search = Dfpn::new(
                &root,
                None,
                Guide::Model(&model, Some(&network)),
                Instant::now() + Duration::from_secs(600),
                split(4, 0),
            );
            search.set_limit(10_000);
            search.solve(&root);
            nodes += search.nodes;
        }
        assert!(nodes > 30_000, "{nodes}");
    }

    /// The same of a network in varifish's format, SFNNv20: the test's own,
    /// of generated weights, with a model of weights as arbitrary, since
    /// the values only need to be those from scratch.
    #[test]
    fn a_search_values_an_sfnnv20_networks_positions_as_from_scratch() {
        if !cfg!(debug_assertions) {
            return;
        }
        let network = crate::nnue::tests::network();
        let mut random = crate::nnue::tests::Random(0x2545_f491_4f6c_dd1d);
        let mut side = |bias: f32| {
            let mut weights = |count: usize, scale: f32| -> Vec<f32> {
                (0..count)
                    .map(|_| ((random.next() % 2001) as f32 - 1000.0) * scale)
                    .collect()
            };
            serde_json::json!({
                "bias": bias,
                "prior": 0.4,
                "weights": weights(crate::model::FEATURES, 1e-3),
                "layer": weights(crate::model::LAYER, 2e-4),
            })
        };
        let mut model = serde_json::json!({
            "features": crate::model::NAMES,
            "attacker": side(-0.5),
            "defender": side(0.5),
        });
        // The model alone, then with dense layers of its own.
        for taught in [false, true] {
            if taught {
                let (stacks, weights) = crate::nnue::tests::taught();
                let weights = crate::model::to_base64(&weights);
                model["layers"] = serde_json::json!({"stacks": stacks, "weights": weights});
            }
            let model = crate::model::Model::from_text(&model.to_string()).unwrap();
            assert_eq!(model.taught().is_some(), taught);
            values_from_scratch(&model, network);
        }
    }

    /// Searches five positions with a debug build's assertions.
    fn values_from_scratch(model: &crate::model::Model, network: &crate::nnue::Network) {
        let mut nodes = 0;
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rn2k2r/pp3ppp/2p5/3pP3/8/2N5/PPP2PPP/R3K2R w KQkq d6 0 1",
            "r3k2r/1P4pp/8/2pP4/8/8/p5PP/R3K2R w KQkq c6 0 1",
            "r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1",
            "8/1p4pp/2pk4/8/P6P/7B/1PP5/6K1 w - - 1 20",
        ] {
            let root = from_fen(fen).unwrap().to_atomic();
            let mut search = Dfpn::new(
                &root,
                None,
                Guide::Model(model, Some(network)),
                Instant::now() + Duration::from_secs(600),
                split(4, 0),
            );
            search.set_limit(10_000);
            search.solve(&root);
            nodes += search.nodes;
        }
        assert!(nodes > 30_000, "{nodes}");
    }

    /// `clear` resets `stopped` and the history of moves so that reusing a
    /// `Dfpn` after a stopped search behaves as a fresh one of the same size.
    #[test]
    fn clear_resets_stopped_and_history_for_next_solve() {
        let root = from_fen("1k1r4/ppp5/8/8/8/3Q4/PPP5/1K6 w - - 0 1")
            .unwrap()
            .to_atomic();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut fresh = Dfpn::new(&root, None, Guide::None, deadline, (16, 8));
        let fresh_length = fresh.solve(&root).unwrap();
        let fresh_nodes = fresh.nodes;

        let mut reused = Dfpn::new(&root, None, Guide::None, deadline, (16, 8));
        reused.set_limit(1);
        assert_eq!(reused.solve(&root), None);
        assert!(reused.stopped);

        reused.clear();
        reused.nodes = 0;
        reused.set_limit(u64::MAX);
        assert!(!reused.stopped);
        assert_eq!(reused.solve(&root), Some(fresh_length));
        assert_eq!(reused.nodes, fresh_nodes);
    }

    /// Resetting `nodes` to zero between solves (as `refine` does) must also
    /// reset `flushed`, so deadline and stop polling still fire at 1,024 nodes
    /// instead of waiting for `nodes` to pass the previous attempt's count.
    #[test]
    fn reused_search_resets_deadline_polling_counter() {
        let root = shakmaty::Chess::default();
        let mut search =
            Dfpn::<crate::variant::Chess>::for_rules(shakmaty::Color::White, (16, 8), 1).unwrap();
        search.set_limit(4_096);
        assert_eq!(search.solve(&root), None);
        assert_eq!(search.nodes, 4_096);

        search.clear();
        search.nodes = 0;
        search.set_limit(4_096);
        search.set_deadline(Instant::now());
        assert_eq!(search.solve(&root), None);
        assert!(search.stopped);
        assert_eq!(search.nodes, 1_024);
    }

    #[test]
    fn combine_and_dual_selects_easy_first_and_respects_weights() {
        let mk = open_child;
        // Below AND_MIN_DN (32), falls back to standard min-dn selection (`dual_target = None`).
        let low = vec![mk(500, 10, 1), mk(2, 12, 1)];
        let (val, best, _, _, dt) =
            super::combine_and_dual::<false>(&low, 0, 1, 1, 1000, 8, |_, d| d);
        assert_eq!((val.numbers.proof, val.numbers.disproof), (502, 10));
        assert_eq!(best, 0);
        assert_eq!(dt, None);

        // Above AND_MIN_DN without weights, easy-first picks the low-pn child (index 1)
        // while preserving exact combined `(sum pn, min dn)`.
        let high = vec![mk(500, 40, 1), mk(4, 50, 1)];
        let (val, best, _, _, dt) =
            super::combine_and_dual::<false>(&high, 0, 1, 1, 1000, 8, |_, d| d);
        assert_eq!((val.numbers.proof, val.numbers.disproof), (504, 40));
        assert_eq!(best, 1);
        let target = dt.expect("dual target active");
        assert!(target > 50 && target <= 1000);

        // With weight=4 on the weak defence (index 1), the #1 refutation (index 0)
        // overrides pn^0.20 (`500^0.20 / 4^0.20 = 2.63 < 4`).
        let weighted = vec![mk(500, 40, 1), mk(4, 50, 4)];
        let (val, best, _, _, dt) =
            super::combine_and_dual::<true>(&weighted, 0, 1, 1, 1000, 8, |_, d| d);
        assert_eq!((val.numbers.proof, val.numbers.disproof), (504, 40));
        assert_eq!(best, 0);
        assert!(dt.expect("dual target active") > 40);

        // Weighted child selected near INFINITY clamp still yields strict progress (`cd > raw`).
        let clamped = vec![mk(10, INFINITY / 2, 4), mk(10, INFINITY - 1, 1)];
        let (_, best, _, _, dt) =
            super::combine_and_dual::<true>(&clamped, 0, 1, 1, INFINITY, 8, |_, d| d);
        let target = dt.unwrap_or(INFINITY);
        let w = clamped[best].weight;
        let cd = if w > 1 && target < INFINITY {
            target
                .div_ceil(u32::from(w))
                .max(clamped[best].value.numbers.disproof.saturating_add(1))
                .min(INFINITY)
        } else {
            target
        };
        assert!(cd > clamped[best].value.numbers.disproof);
    }

    #[test]
    fn refresh_closing_last_neutral_defence_normalizes_remaining_weights() {
        let root: Atomic = "2kr3r/1p5p/2np2pB/p4b2/1PPP1Q1b/8/P4PPP/2KRR3 b - - 0 1"
            .parse::<shakmaty::fen::Fen>()
            .unwrap()
            .into_position(shakmaty::CastlingMode::Standard)
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(60);
        // White attacking from a Black-to-move defender root.
        let mut search = Dfpn::<crate::variant::Atomic>::with_threads(
            shakmaty::Color::White,
            super::atomic::Shared::default(),
            deadline,
            split(4, 2),
            2,
        )
        .unwrap();
        let board = Position::of(&root);
        let mut children = Vec::new();
        search.score(&board, false, u32::MAX, &mut children);
        search.path.push(board.hash());
        assert!(children.len() >= 2);
        // Simulate a probed defender node where child 0 is neutral (weight 1) and
        // every other open child carries weight 4 with raw disproof 10.
        children[0].weight = 1;
        children[0].value = Value::open(Numbers {
            proof: 50,
            disproof: 10,
        });
        for child in &mut children[1..] {
            child.weight = 4;
            child.value = Value::open(Numbers {
                proof: 20,
                disproof: 10,
            });
        }
        // Keep only two open replies so proving child 0 leaves child 1 as the
        // sole open reply.
        for child in &mut children[2..] {
            child.value = Value::WON;
        }
        // Another thread proves child 0 and writes it into the shared proofs store.
        search.add_proof(
            children[0].hash,
            Proof {
                m: None,
                length: 1,
                limit: crate::dfpn::LAST,
            },
        );
        let closed = search.refresh(&board, &mut children);
        assert!(closed);
        assert!(!children[0].is_open());
        let has_weights = super::normalize_open_weights(&mut children);
        assert!(!has_weights);
        assert_eq!(children[1].weight, 1);
        // Remaining reply keeps its raw disproof (10) instead of inflated 40.
        let (val, _, _, _) = combine::<false>(&children, false, 0, 1, 1, |_, d| d);
        assert_eq!(val.numbers.disproof, 10);
    }

    /// The rebuilt numbers weigh the defender's chosen move as the search
    /// does, also with the numbers from below it.
    #[test]
    fn root_now_preserves_selected_defender_edge_weight_across_deeper_levels() {
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut search = Dfpn::<crate::variant::Atomic>::with_threads(
            shakmaty::Color::White,
            super::atomic::Shared::default(),
            deadline,
            split(4, 2),
            1,
        )
        .unwrap();
        let defences = vec![open_child(25, 10, 4), open_child(10, 50, 1)];
        descend(&mut search, false, (1, 1), defences);
        assert_eq!(search.root_now(), (35, 40));
        // Below an attacker's move whose numbers combine to the same (25, 10).
        let attacks = vec![open_child(25, 4, 1), open_child(40, 6, 1)];
        descend(&mut search, true, (1, 1), attacks);
        assert_eq!(search.root_now(), (35, 40));
    }
}
