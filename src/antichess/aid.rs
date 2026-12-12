//! Antichess's network and tables as what its search on chess's layer is
//! given beyond its rules (`chess::Aid`), for either side as the attacker.
//!
//! With tolius's tables (`tablebases`), a position of four pieces or fewer
//! is settled from them where they can (`settle`), rather than searched, and
//! its proof is not kept. With a network (`Guide`: varifish's for the game,
//! `network`, or Fairy-Stockfish's, `nnue`, in a program with the
//! `antichess` feature):
//! - Under a move bound (`most == Some`), the position after each reply of
//!   the defender far enough from the end (`GUIDE_FROM`) has its starting
//!   numbers scaled by how the network rates it for the attacker, who is to
//!   move there (`guided_numbers`).
//! - Without a move bound (`most == None`), each expanded position scales its
//!   new children's starting numbers through EF-PN (`Aids::step`, matching
//!   `dfpn::Networked`): centred on the root's evaluation with half the
//!   bounded spread, and inherited across single-move and mandatory-capture
//!   positions.

use std::collections::{HashMap, TryReserveError};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use shakmaty::Color;
use shakmaty::variant::Antichess;

use crate::antichess::network;
#[cfg(feature = "antichess")]
use crate::antichess::nnue;
use crate::antichess::rules::LAST_COUNTER;
use crate::antichess::syzygy::{self, Syzygy};
use crate::antichess::tablebases::{
    Entry, MOST_PIECES, Tablebases, may_reach_locked_position, quickest,
};
use crate::chess::position::{Anti, Position};
use crate::chess::{Aid, Start, Started};
use crate::dfpn::guide::{GuideStep, perturb_band};
use crate::dfpn::{Child, Dfpn, INFINITY, Numbers, Value};
use crate::nnue::Transformed;
use crate::proofs::Proof;
use crate::table::{Zeroed, large};
use crate::tablebase::{Refutation, dtz_wins_within_fifty, wdl_wins};
use crate::variant;

/// With a network, how far its evaluation of the position after each Black
/// reply scales that position's starting numbers, as EF-PN does (Winands and
/// Schadd): White's evaluation squashed to a step from 0 (Black far ahead)
/// to 2 (White far ahead), `2 / (1 + e^(-evaluation / spread))`, the
/// network's spread (`Guide::spread`),
/// multiplies the disproof number by `1 + GUIDE_DISPROOF * step` and the
/// proof number by `1 + GUIDE_PROOF * (2 - step)`. Black's replies that
/// leave White worse off are then tried first as refutations, and White's
/// moves after which they all leave White better off look cheaper to prove.
const GUIDE_DISPROOF: f32 = 8.0;
const GUIDE_PROOF: f32 = 4.0;
/// The spread for Fairy-Stockfish's network, which these numbers were
/// chosen with.
#[cfg(feature = "antichess")]
const FAIRY_SPREAD: f32 = 300.0;
/// The spread for varifish's networks: Fairy-Stockfish's, scaled by how far
/// apart their evaluations of the same positions are. Over 5,000 opening
/// positions after 1. e3, the middle half of the evaluations of varifish
/// 0.3.0's network lie within 105 to 423 of zero, and of Fairy-Stockfish's
/// within 85 to 295: about ×1.35 wider.
const VARIFISH_SPREAD: f32 = 400.0;
/// The fewest White moves left at which the network guides the search:
/// nearer the end, counting moves orders it about as well, for less.
pub const GUIDE_FROM: u32 = 12;
/// How many of the network's evaluations are remembered, a power of two
/// (262,144 × 16 B = 4 MB natively, 32,768 × 16 B = 512 KB in WebAssembly).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const EVALUATIONS: usize = 1 << 18;
#[cfg(target_arch = "wasm32")]
pub(crate) const EVALUATIONS: usize = 1 << 15;
/// How many first layers of rated positions are kept for Fairy-Stockfish, a
/// power of two.
#[cfg(feature = "antichess")]
const RATED: usize = 64;
/// How many of the tables' answers are remembered, a power of two: 32 MB
/// shared across all search threads.
pub(crate) const ANSWERS: usize = 1 << 22;

const ANSWER_INDEX_MASK: u64 = (ANSWERS as u64) - 1;
const ANSWER_KEY_MASK: u64 = !ANSWER_INDEX_MASK;
const ANSWER_TAG_MASK: u64 = 7;
const ANSWER_EMPTY: u64 = 0;
const ANSWER_ABSENT: u64 = 1;
const ANSWER_DRAW: u64 = 2;
const ANSWER_WIN: u64 = 3;
const ANSWER_LOSS: u64 = 4;
const ANSWER_MAX_PLIES: u32 = (1 << 19) - 1;

/// One slot of the shared evaluation cache, guarded against torn reads by
/// XORing the key with a mix of the stored value (as `table::Table` does).
#[derive(Default)]
struct EvalSlot {
    check: AtomicU64,
    value: AtomicU64,
}

// SAFETY: two atomic integers, all-zero bytes are their default.
unsafe impl Zeroed for EvalSlot {}

/// Lock-free evaluation cache shared across threads of a search: 4 MB natively,
/// 512 KB in WebAssembly.
struct EvalCache {
    slots: Box<[EvalSlot]>,
}

impl EvalCache {
    fn try_new() -> Result<EvalCache, TryReserveError> {
        let slots = large::<EvalSlot>(EVALUATIONS)?.into_boxed_slice();
        Ok(EvalCache { slots })
    }

    fn new() -> EvalCache {
        EvalCache::try_new().expect("Antichess evaluation cache")
    }

    #[inline(always)]
    fn mix(value: i32) -> u64 {
        u64::from(value as u32).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }

    #[inline]
    fn get(&self, key: u64) -> Option<i32> {
        if key == 0 {
            return None;
        }
        let slot = &self.slots[key as usize & (EVALUATIONS - 1)];
        let check = slot.check.load(Relaxed);
        let value = slot.value.load(Relaxed) as u32 as i32;
        ((check ^ Self::mix(value)) == key).then_some(value)
    }

    #[inline]
    fn put(&self, key: u64, value: i32) {
        if key == 0 {
            return;
        }
        let slot = &self.slots[key as usize & (EVALUATIONS - 1)];
        slot.check.store(key ^ Self::mix(value), Relaxed);
        slot.value.store(u64::from(value as u32), Relaxed);
    }
}

/// Lock-free tablebase answer cache shared across threads of a search: 32 MB
/// in all, packing the upper 42 key bits with the 22-bit answer into a single
/// `AtomicU64` (lossless 64-bit key match with zero tearing).
struct AnswerCache {
    slots: Box<[AtomicU64]>,
}

impl AnswerCache {
    fn new() -> AnswerCache {
        let slots = large::<AtomicU64>(ANSWERS)
            .expect("Antichess tablebase cache")
            .into_boxed_slice();
        AnswerCache { slots }
    }

    #[inline]
    fn get(&self, key: u64) -> Option<Option<Entry>> {
        if key == 0 {
            return None;
        }
        let word = self.slots[key as usize & (ANSWERS - 1)].load(Relaxed);
        let tag = word & ANSWER_TAG_MASK;
        if tag == ANSWER_EMPTY || (word & ANSWER_KEY_MASK) != (key & ANSWER_KEY_MASK) {
            return None;
        }
        let plies = ((word & ANSWER_INDEX_MASK) >> 3) as u32;
        match tag {
            ANSWER_ABSENT => Some(None),
            ANSWER_DRAW => Some(Some(Entry::Draw)),
            ANSWER_WIN => Some(Some(Entry::Win(plies))),
            ANSWER_LOSS => Some(Some(Entry::Loss(plies))),
            _ => None,
        }
    }

    #[inline]
    fn put(&self, key: u64, entry: Option<Entry>) {
        if key == 0 {
            return;
        }
        let payload = match entry {
            None => ANSWER_ABSENT,
            Some(Entry::Draw) => ANSWER_DRAW,
            Some(Entry::Win(plies)) if plies <= ANSWER_MAX_PLIES => {
                ANSWER_WIN | (u64::from(plies) << 3)
            }
            Some(Entry::Loss(plies)) if plies <= ANSWER_MAX_PLIES => {
                ANSWER_LOSS | (u64::from(plies) << 3)
            }
            _ => return,
        };
        let word = (key & ANSWER_KEY_MASK) | payload;
        self.slots[key as usize & (ANSWERS - 1)].store(word, Relaxed);
    }
}

/// What every thread of a search shares: the network and the tables it
/// reads, if any, the fewest attacker moves left at which the network guides
/// it, and their shared caches.
#[derive(Clone)]
pub struct Shared<'a> {
    network: Option<&'a Guide>,
    tablebases: Option<Tablebases>,
    syzygy: Option<&'a Syzygy>,
    guide_from: u32,
    syzygy_from: u32,
    evaluations: Option<Arc<EvalCache>>,
    answers: Option<Arc<AnswerCache>>,
}

impl Default for Shared<'_> {
    fn default() -> Self {
        Shared {
            network: None,
            tablebases: None,
            syzygy: None,
            guide_from: GUIDE_FROM,
            syzygy_from: syzygy::DEFAULT_FROM,
            evaluations: None,
            answers: None,
        }
    }
}

/// A position on the search's line whose first layer is materialized lazily
/// only when an uncached child evaluation needs it.
struct Frame {
    pos: Position<Anti>,
    computed: bool,
    acc: Option<Box<First>>,
}

/// The network that guides Antichess's search: one of varifish's for the
/// game, or Fairy-Stockfish's where the program has the `antichess`
/// feature, told apart by its file.
#[cfg_attr(feature = "antichess", allow(clippy::large_enum_variant))]
pub enum Guide {
    Varifish(network::Network),
    #[cfg(feature = "antichess")]
    Fairy(nnue::Network),
}

/// A first layer of the network that guides the search. Fairy-Stockfish's
/// carries the `shakmaty::Board` its incremental update compares against;
/// varifish's updates directly from `Position<Anti>` with no board conversion.
#[cfg_attr(feature = "antichess", allow(clippy::large_enum_variant))]
enum First {
    Varifish(network::Accumulator),
    #[cfg(feature = "antichess")]
    Fairy(nnue::Accumulator, shakmaty::Board),
}

/// Copies only the network's own first layer, which for Fairy-Stockfish's
/// is a quarter of the enum.
impl Clone for First {
    fn clone(&self) -> First {
        match self {
            First::Varifish(acc) => First::Varifish(acc.clone()),
            #[cfg(feature = "antichess")]
            First::Fairy(acc, board) => First::Fairy(acc.clone(), board.clone()),
        }
    }

    fn clone_from(&mut self, source: &First) {
        match (self, source) {
            (First::Varifish(acc), First::Varifish(from)) => acc.clone_from(from),
            #[cfg(feature = "antichess")]
            (First::Fairy(acc, board), First::Fairy(from, from_board)) => {
                acc.clone_from(from);
                board.clone_from(from_board);
            }
            #[cfg(feature = "antichess")]
            (this, source) => *this = source.clone(),
        }
    }
}

#[cfg(feature = "antichess")]
impl First {
    fn matches(&self, pos: &Position<Anti>) -> bool {
        match self {
            First::Varifish(acc) => acc.matches(pos),
            First::Fairy(_, board) => *board == pos.board(),
        }
    }
}

impl Guide {
    /// Reads a network file: varifish's, else Fairy-Stockfish's.
    pub fn load(path: &std::path::Path) -> Result<Guide, String> {
        let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
        Guide::from_bytes(&bytes).map_err(|error| format!("{}: {error}", path.display()))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Guide, String> {
        let varifish = match network::Network::from_bytes(bytes) {
            Ok(network) => return Ok(Guide::Varifish(network)),
            Err(error) => error,
        };
        #[cfg(feature = "antichess")]
        if let Ok(network) = nnue::Network::from_bytes(bytes) {
            return Ok(Guide::Fairy(network));
        }
        Err(varifish)
    }

    /// The spread of its evaluations in `guided_numbers` (bounded search).
    pub fn spread(&self) -> f32 {
        match self {
            Guide::Varifish(_) => VARIFISH_SPREAD,
            #[cfg(feature = "antichess")]
            Guide::Fairy(_) => FAIRY_SPREAD,
        }
    }

    /// The spread of its root-centred evaluations in unbounded EF-PN
    /// (`Aids::step`).
    fn step_spread(&self) -> f32 {
        self.spread() * 0.5
    }

    fn refresh_pos(&self, pos: &Position<Anti>) -> First {
        match self {
            Guide::Varifish(network) => First::Varifish(network.refresh_position(pos)),
            #[cfg(feature = "antichess")]
            Guide::Fairy(network) => {
                let board = pos.board();
                First::Fairy(network.refresh_board(&board), board)
            }
        }
    }

    fn refresh_into(&self, pos: &Position<Anti>, out: &mut First) {
        match (self, out) {
            (Guide::Varifish(network), First::Varifish(out)) => {
                network.refresh_position_into(pos, out);
            }
            #[cfg(feature = "antichess")]
            (Guide::Fairy(network), First::Fairy(out, board)) => {
                *board = pos.board();
                *out = network.refresh_board(board);
            }
            #[cfg(feature = "antichess")]
            (_, out) => *out = self.refresh_pos(pos),
        }
    }

    /// The first layer of `child`, a position after a move from `acc`'s
    /// position, into `out`, reusing its storage.
    fn update_pos(&self, acc: &First, child: &Position<Anti>, out: &mut First) {
        match (self, acc, out) {
            (Guide::Varifish(network), First::Varifish(acc), First::Varifish(out)) => {
                network.update_position(acc, child, out);
            }
            #[cfg(feature = "antichess")]
            (Guide::Fairy(network), First::Fairy(acc, parent), First::Fairy(out, board)) => {
                *board = child.board();
                network.update_into(acc, parent, board, out);
            }
            #[cfg(feature = "antichess")]
            (Guide::Fairy(network), First::Fairy(acc, parent), out) => {
                let board = child.board();
                *out = First::Fairy(network.update_board(acc, parent, &board), board);
            }
            #[cfg(feature = "antichess")]
            _ => unreachable!("a first layer of the network's own"),
        }
    }

    fn update_new(&self, acc: &First, child: &Position<Anti>) -> First {
        match (self, acc) {
            (Guide::Varifish(network), First::Varifish(acc)) => {
                let mut out = network.empty_accumulator();
                network.update_position(acc, child, &mut out);
                First::Varifish(out)
            }
            #[cfg(feature = "antichess")]
            (Guide::Fairy(network), First::Fairy(acc, parent)) => {
                let board = child.board();
                First::Fairy(network.update_board(acc, parent, &board), board)
            }
            #[cfg(feature = "antichess")]
            _ => unreachable!("a first layer of the network's own"),
        }
    }

    /// The evaluation of a position, for the side to move.
    pub fn evaluate(&self, pos: &Antichess) -> i32 {
        use shakmaty::Position as _;
        let board = pos.board();
        match self {
            Guide::Varifish(network) => {
                let first = network.refresh_board(board);
                network.evaluate_for(&first, pos.turn())
            }
            #[cfg(feature = "antichess")]
            Guide::Fairy(network) => {
                let first = network.refresh_board(board);
                network.evaluate(&first, pos)
            }
        }
    }

    /// The evaluation of a position from its first layer, for the side to
    /// move, reusing `transformed`.
    fn evaluate_first(
        &self,
        first: &First,
        pos: &Position<Anti>,
        transformed: &mut Transformed,
    ) -> i32 {
        match (self, first) {
            (Guide::Varifish(network), First::Varifish(first)) => {
                network.evaluate_into(first, pos.turn(), transformed)
            }
            #[cfg(feature = "antichess")]
            (Guide::Fairy(network), First::Fairy(first, _)) => {
                network.evaluate_for(first, pos.pieces() as usize, pos.turn())
            }
            #[cfg(feature = "antichess")]
            _ => unreachable!("a first layer of the network's own"),
        }
    }
}

/// Setups can have more pieces than the starting position.
pub(super) const PIECE_COUNTS: usize = shakmaty::Square::ALL.len() + 1;

/// What each thread of a search keeps.
pub struct State<'a> {
    shared: Shared<'a>,
    /// With a network, each position on the line from the root with
    /// `guide_from` attacker moves left or more, with its first layer
    /// computed lazily when a child evaluation misses the cache.
    frames: Vec<Frame>,
    depth: usize,
    /// For Fairy-Stockfish's network, the first layers of the positions rated
    /// last, by key. Varifish evaluates children directly into `transformed`.
    #[cfg(feature = "antichess")]
    rated: Vec<(u64, Option<Box<First>>)>,
    /// Lazily allocated transformed first layer for varifish dense evaluation.
    transformed: Option<Box<Transformed>>,
    /// Whether `Dfpn::shorten` is running unguided bounded shortening passes.
    shortening: bool,
    /// Whether the current expansion is an unbounded search (`remaining == u32::MAX`),
    /// using parent-level EF-PN (`Aids::step`) instead of child-level `guided_numbers`.
    unbounded: bool,
    /// Root evaluation from the attacker's perspective, centering the logistic
    /// band in unbounded search so imbalanced roots do not saturate EF-PN's tails.
    root_eval: Option<i32>,
    /// Guide step at each ply of the active line in unbounded search, inherited
    /// across single-move forced and mandatory-capture positions.
    steps: Vec<Option<GuideStep>>,
    /// The positions the tables have settled, over every search and thread.
    pub hits: u64,
    /// Positions expanded by their count of pieces, likewise.
    pub by_pieces: [u64; PIECE_COUNTS],
}

impl<'a> State<'a> {
    /// Guides later searches by an Antichess network, returning an error if
    /// the evaluation cache cannot be allocated.
    pub fn try_set_network(&mut self, network: &'a Guide) -> Result<(), TryReserveError> {
        let same = self
            .shared
            .network
            .is_some_and(|old| std::ptr::eq(old, network));
        if !same || self.shared.evaluations.is_none() {
            let evaluations = Arc::new(EvalCache::try_new()?);
            if !same {
                self.frames.clear();
                #[cfg(feature = "antichess")]
                self.rated.clear();
                self.depth = 0;
                self.root_eval = None;
                self.steps.clear();
                if let Some(transformed) = self.transformed.as_deref_mut() {
                    *transformed = Default::default();
                }
            }
            self.shared.evaluations = Some(evaluations);
        }
        self.shared.network = Some(network);
        Ok(())
    }

    /// Guides later searches by an Antichess network.
    pub fn set_network(&mut self, network: &'a Guide) {
        self.try_set_network(network)
            .expect("Antichess evaluation cache");
    }

    /// Settles later searches' positions of four pieces or fewer from
    /// tolius's tables where they can (`settle`).
    pub fn set_tablebases(&mut self, tables: Tablebases) {
        let same = self.shared.tablebases.is_some_and(|old| old.same(tables));
        self.shared.tablebases = Some(tables);
        if !same || self.shared.answers.is_none() {
            self.shared.answers = Some(Arc::new(AnswerCache::new()));
        }
    }

    /// The fewest attacker moves left at which the network guides the
    /// search.
    pub fn set_guide_from(&mut self, moves: u32) {
        self.shared.guide_from = moves;
    }

    /// The tables the search reads, if any.
    pub fn tablebases(&self) -> Option<Tablebases> {
        self.shared.tablebases
    }

    /// Refutes newly expanded quiet positions using Lichess's Antichess Syzygy
    /// WDL tables (`.gtbw`/`.stbw`).
    pub fn set_syzygy(&mut self, syzygy: &'a Syzygy) {
        self.shared.syzygy = Some(syzygy);
    }

    /// The fewest attacker moves left at which Syzygy WDL tables are probed on
    /// expansion.
    pub fn set_syzygy_from(&mut self, moves: u32) {
        self.shared.syzygy_from = moves;
    }

    /// The Syzygy WDL tables the search reads, if any.
    pub fn syzygy(&self) -> Option<&'a Syzygy> {
        self.shared.syzygy
    }

    /// Allocates shared caches if a network or tables were supplied through
    /// `Shared` without them.
    fn allocate(&mut self) {
        if self.shared.network.is_some() && self.shared.evaluations.is_none() {
            self.shared.evaluations = Some(Arc::new(EvalCache::new()));
        }
        if self.shared.tablebases.is_some() && self.shared.answers.is_none() {
            self.shared.answers = Some(Arc::new(AnswerCache::new()));
        }
    }

    /// Records `pos` on the line at `level` without computing its first layer
    /// yet (`ensure_frame` computes ancestors lazily on an evaluation cache
    /// miss). Kept out of the search's own code, as `aided` is.
    #[inline(never)]
    fn record_frame(&mut self, pos: &Position<Anti>, level: usize) -> bool {
        self.depth = self.depth.min(level);
        if level > 0 && self.depth < level {
            return false;
        }
        if self.frames.len() <= level {
            self.frames.resize_with(level + 1, || Frame {
                pos: *pos,
                computed: false,
                acc: None,
            });
        }
        let frame = &mut self.frames[level];
        frame.pos = *pos;
        frame.computed = false;
        self.depth = level + 1;
        true
    }

    /// Materializes `self.frames[level]`'s first layer from the nearest
    /// already-computed (or, for Fairy-Stockfish, recently-rated) ancestor,
    /// refreshing at the root only when none is ready.
    fn ensure_frame(&mut self, network: &Guide, level: usize) {
        if self.frames[level].computed {
            return;
        }
        let mut k = level;
        #[cfg(feature = "antichess")]
        let mut from_rated = None;
        #[cfg(feature = "antichess")]
        let has_rated = !self.rated.is_empty();
        while k > 0 {
            k -= 1;
            if self.frames[k].computed {
                break;
            }
            #[cfg(feature = "antichess")]
            if has_rated {
                let key = self.frames[k].pos.key();
                if key != 0
                    && let Some((kept, Some(rated))) = self.rated.get(key as usize & (RATED - 1))
                    && *kept == key
                    && rated.matches(&self.frames[k].pos)
                {
                    from_rated = Some(k);
                    break;
                }
            }
        }
        #[cfg(feature = "antichess")]
        if let Some(hit) = from_rated {
            let key = self.frames[hit].pos.key();
            let slot = &mut self.rated[key as usize & (RATED - 1)];
            slot.0 = 0;
            std::mem::swap(&mut self.frames[hit].acc, &mut slot.1);
            self.frames[hit].computed = true;
        } else if !self.frames[k].computed {
            debug_assert_eq!(k, 0);
            let frame = &mut self.frames[0];
            match &mut frame.acc {
                Some(acc) => network.refresh_into(&frame.pos, acc),
                slot => *slot = Some(Box::new(network.refresh_pos(&frame.pos))),
            }
            frame.computed = true;
        }
        #[cfg(not(feature = "antichess"))]
        if !self.frames[k].computed {
            debug_assert_eq!(k, 0);
            let frame = &mut self.frames[0];
            match &mut frame.acc {
                Some(acc) => network.refresh_into(&frame.pos, acc),
                slot => *slot = Some(Box::new(network.refresh_pos(&frame.pos))),
            }
            frame.computed = true;
        }
        for i in (k + 1)..=level {
            let (parents, rest) = self.frames.split_at_mut(i);
            let parent_acc = parents[i - 1].acc.as_deref().expect("computed ancestor");
            let child = &mut rest[0];
            match &mut child.acc {
                Some(out) => network.update_pos(parent_acc, &child.pos, out),
                slot => *slot = Some(Box::new(network.update_new(parent_acc, &child.pos))),
            }
            child.computed = true;
        }
    }

    #[cold]
    #[inline(never)]
    fn alloc_transformed() -> Box<Transformed> {
        Box::default()
    }

    #[cfg(feature = "antichess")]
    #[inline(never)]
    fn evaluate_fairy(
        &mut self,
        network: &Guide,
        level: usize,
        after: &Position<Anti>,
        hash: u64,
    ) -> i32 {
        let parent = self.frames[level]
            .acc
            .as_deref()
            .expect("materialized parent frame");
        if self.rated.is_empty() {
            self.rated = (0..RATED).map(|_| (0, None)).collect();
        }
        let kept = &mut self.rated[hash as usize & (RATED - 1)];
        let first: &First = match kept.1 {
            Some(ref mut out) => {
                network.update_pos(parent, after, out);
                out
            }
            ref mut slot => slot.insert(Box::new(network.update_new(parent, after))),
        };
        let transformed = self.transformed.get_or_insert_with(Self::alloc_transformed);
        let value = network.evaluate_first(first, after, transformed);
        kept.0 = hash;
        value
    }

    /// Evaluates the recorded frame at `level` for the side to move, reading
    /// and populating the shared evaluation cache.
    fn evaluate_at(&mut self, network: &Guide, level: usize, pos: &Position<Anti>) -> i32 {
        debug_assert_eq!(self.frames[level].pos.key(), pos.key());
        let key = pos.key();
        if let Some(value) = self
            .shared
            .evaluations
            .as_deref()
            .expect("network evaluation cache")
            .get(key)
        {
            return value;
        }
        self.ensure_frame(network, level);
        let transformed = self.transformed.get_or_insert_with(Self::alloc_transformed);
        let acc = self.frames[level]
            .acc
            .as_deref()
            .expect("materialized frame");
        let value = network.evaluate_first(acc, pos, transformed);
        self.shared
            .evaluations
            .as_deref()
            .expect("network evaluation cache")
            .put(key, value);
        value
    }

    /// How a position starts that the tables may settle or the network
    /// rates: the tables' answer, or its starting numbers, which the
    /// network's evaluation scales where it is rated.
    #[inline(never)]
    fn aided(&mut self, after: &Position<Anti>, start: Start) -> Started {
        if let Some(tables) = self.shared.tablebases
            && after.pieces() as usize <= MOST_PIECES
            && let Some(entry) = self.probe(tables, after, start.hash)
            && let Some(settled) = settled(entry, start.attacking, after.halfmoves(), start.left)
        {
            self.hits += 1;
            return match settled {
                Settled::Won { .. } => Started::Won,
                Settled::Refuted => Started::NotWon,
            };
        }
        let numbers = match (start.rated, self.shared.network) {
            (true, Some(network)) => {
                let cached = self
                    .shared
                    .evaluations
                    .as_deref()
                    .expect("network evaluation cache")
                    .get(start.hash);
                let value = match cached {
                    Some(value) => value,
                    None => {
                        self.ensure_frame(network, start.level);
                        let value = match (network, self.frames[start.level].acc.as_deref()) {
                            (Guide::Varifish(net), Some(First::Varifish(acc))) => {
                                let transformed =
                                    self.transformed.get_or_insert_with(Self::alloc_transformed);
                                net.evaluate_child(acc, after, transformed)
                            }
                            #[cfg(feature = "antichess")]
                            _ => self.evaluate_fairy(network, start.level, after, start.hash),
                            #[cfg(not(feature = "antichess"))]
                            _ => unreachable!("materialized parent frame"),
                        };
                        self.shared
                            .evaluations
                            .as_deref()
                            .expect("network evaluation cache")
                            .put(start.hash, value);
                        value
                    }
                };
                guided_numbers(
                    start.numbers,
                    value,
                    network.spread(),
                    start.hash,
                    start.seed,
                )
            }
            _ => start.numbers,
        };
        Started::Open(numbers)
    }

    /// What the tables say of an open position, by its key, as remembered.
    fn probe(&mut self, tables: Tablebases, pos: &Position<Anti>, key: u64) -> Option<Entry> {
        let cache = self.shared.answers.as_deref().expect("tablebase cache");
        if let Some(entry) = cache.get(key) {
            return entry;
        }
        let entry = tables.probe_position(pos, true);
        cache.put(key, entry);
        entry
    }
}

/// What a table's entry settles for the attacker, to move or not: `settle`
/// reads it for White, so the attacker stands in for White.
fn settled(entry: Entry, attacking: bool, counter: u32, budget: u32) -> Option<Settled> {
    let turn = if attacking {
        Color::White
    } else {
        Color::Black
    };
    settle(entry, turn, counter, budget)
}

/// Antichess's network and tables, as its search's aid.
pub enum Aids {}

impl Aid<variant::Antichess> for Aids {
    type Shared<'a> = Shared<'a>;
    type State<'a> = State<'a>;
    /// The tables' answers by position, through one proof's writing.
    type Memo = HashMap<u64, Option<Entry>>;
    const STARTS: bool = true;
    const STEPS: bool = true;
    const SETTLES: bool = true;
    const TABLEBASE_WINS: bool = true;

    #[cold]
    #[inline(never)]
    fn tablebase_win(
        search: &mut Dfpn<'_, variant::Antichess>,
        after: &Position<Anti>,
        hash: u64,
        attacking: bool,
    ) -> bool {
        let Some(syzygy) = search.aid_kept().shared.syzygy else {
            return false;
        };
        let pieces = after.pieces();
        let has_dtw = search.aid_kept().shared.tablebases.is_some();
        if (has_dtw && pieces as usize <= MOST_PIECES)
            || pieces > syzygy.proof_pieces
            || may_reach_locked_position(after)
        {
            return false;
        }
        let Some(wdl) = syzygy.probe_antichess_wdl(after, hash, false) else {
            return false;
        };
        if wdl_wins(wdl, attacking) {
            search.aid().hits += 1;
            search.add_proof(hash, Proof::TABLEBASE);
            true
        } else {
            false
        }
    }

    #[inline(always)]
    fn settle(
        search: &mut Dfpn<'_, variant::Antichess>,
        pos: &Position<Anti>,
        hash: u64,
        attacking: bool,
        remaining: u32,
        level: usize,
    ) -> Option<Value> {
        let state = search.aid_kept();
        let syzygy = state.shared.syzygy?;
        if !syzygy.has_piece_count(pos.pieces()) {
            return None;
        }
        settle_syzygy(search, pos, hash, attacking, remaining, level)
    }

    fn state(shared: Self::Shared<'_>) -> Self::State<'_> {
        let mut state = State {
            shared,
            frames: Vec::new(),
            depth: 0,
            #[cfg(feature = "antichess")]
            rated: Vec::new(),
            transformed: None,
            shortening: false,
            unbounded: false,
            root_eval: None,
            steps: Vec::new(),
            hits: 0,
            by_pieces: [0; PIECE_COUNTS],
        };
        state.allocate();
        state
    }

    fn shared<'a>(state: &Self::State<'a>) -> Self::Shared<'a> {
        let mut shared = state.shared.clone();
        if state.shortening {
            shared.network = None;
        }
        shared
    }

    fn clear(state: &mut Self::State<'_>) {
        state.depth = 0;
        state.root_eval = None;
        state.steps.clear();
    }

    #[inline(always)]
    fn active(state: &Self::State<'_>) -> bool {
        state.unbounded && state.shared.network.is_some() && !state.shortening
    }

    #[inline(always)]
    fn set_shortening(state: &mut Self::State<'_>, active: bool) {
        state.shortening = active;
        if !active {
            state.depth = 0;
            state.root_eval = None;
            state.steps.clear();
        }
    }

    /// Counts the position by its pieces and, with a network, records it on
    /// the line (`record_frame`; first layers are computed lazily on evaluation
    /// misses). Unbounded searches guide at the parent via `step` (returning
    /// `false` so children are not rated individually); bounded searches rate
    /// defender replies via `starts` when at least `guide_from` moves remain.
    #[inline]
    fn expands(state: &mut State<'_>, pos: &Position<Anti>, level: usize, remaining: u32) -> bool {
        state.by_pieces[pos.pieces() as usize] += 1;
        let unbounded = remaining == u32::MAX;
        state.unbounded = unbounded;
        if state.shared.network.is_none() || state.shortening {
            state.depth = state.depth.min(level);
            return false;
        }
        if unbounded {
            if level == 0 {
                state.root_eval = None;
            }
            if state.steps.len() <= level {
                state.steps.resize(level + 1, None);
            } else {
                state.steps[level] = None;
            }
            state.record_frame(pos, level);
            false
        } else if remaining >= state.shared.guide_from {
            state.record_frame(pos, level)
        } else {
            state.depth = state.depth.min(level);
            false
        }
    }

    #[inline(always)]
    fn defer(state: &mut Self::State<'_>, _pos: &Position<Anti>, level: usize) {
        if state.unbounded
            && state.shared.network.is_some()
            && !state.shortening
            && level > 0
            && state.steps.len() > level
        {
            state.steps[level] = state.steps[level - 1];
        }
    }

    /// In unbounded search, the EF-PN band of the network's root-centred
    /// evaluation; single-move forced positions and mandatory-capture
    /// positions inherit their parent's step.
    #[inline]
    fn step(
        search: &mut Dfpn<'_, variant::Antichess>,
        pos: &Position<Anti>,
        attacking: bool,
        children: &[Child],
        held: u32,
    ) -> Option<GuideStep> {
        if search.most.is_some() {
            return None;
        }
        let level = search.depth();
        let state = search.aid();
        if !state.unbounded || state.shortening || state.depth <= level {
            return None;
        }
        let network = state.shared.network?;
        if level > 0
            && ((held == 0 && children.len() <= 1) || pos.has_capture())
            && let Some(inherited) = state.steps.get(level - 1).copied().flatten()
        {
            if state.steps.len() > level {
                state.steps[level] = Some(inherited);
            }
            return Some(inherited);
        }
        let step = step_band(search, network, pos, attacking);
        let state = search.aid();
        if state.steps.len() <= level {
            state.steps.resize(level + 1, None);
        }
        state.steps[level] = Some(step);
        Some(step)
    }

    /// The position's starting numbers as they are, where neither the
    /// tables can hold it nor the network rates it: asked here, in the
    /// search's own code, so that a search without them pays no call for
    /// each position. Otherwise what they make of it (`aided`).
    #[inline]
    fn starts(state: &mut State<'_>, after: &Position<Anti>, start: Start) -> Started {
        let tabled = state.shared.tablebases.is_some() && after.pieces() as usize <= MOST_PIECES;
        if !tabled && !start.rated {
            return Started::Open(start.numbers);
        }
        state.aided(after, start)
    }

    /// The proof of a position the tables settle as the attacker's win,
    /// which the format's writer plays out.
    fn proof(state: &State<'_>, pos: &Position<Anti>, attacking: bool) -> Option<Proof> {
        let tables = state.shared.tablebases?;
        if pos.pieces() as usize > MOST_PIECES {
            return None;
        }
        let key = pos.key();
        let entry = state
            .shared
            .answers
            .as_deref()
            .and_then(|cache| cache.get(key))
            .unwrap_or_else(|| tables.probe_position(pos, false))?;
        match settled(entry, attacking, pos.halfmoves(), u32::MAX)? {
            Settled::Won { need, limit } => Some(Proof {
                m: None,
                length: need,
                limit,
            }),
            Settled::Refuted => None,
        }
    }

    /// The tables' quickest win, in a position they hold, as Antichess's
    /// writer plays it (`tablebases::quickest`): every position along it is one
    /// they settle too, so the proof plays their win out to its end.
    fn plays(
        state: &State<'_>,
        answers: &mut Self::Memo,
        pos: &Antichess,
        budget: u32,
        ordered: &[shakmaty::Move],
    ) -> Option<shakmaty::Move> {
        quickest(state.shared.tablebases?, answers, pos, budget, ordered)
    }

    /// The tables' settled positions and the positions expanded by their
    /// pieces count every thread's.
    fn gather<'a>(state: &mut State<'a>, helper: State<'a>) {
        state.hits += helper.hits;
        for (count, more) in state.by_pieces.iter_mut().zip(helper.by_pieces) {
            *count += more;
        }
    }
}

#[inline(never)]
fn settle_syzygy(
    search: &mut Dfpn<'_, variant::Antichess>,
    pos: &Position<Anti>,
    hash: u64,
    attacking: bool,
    remaining: u32,
    level: usize,
) -> Option<Value> {
    let (syzygy, syzygy_from, has_dtw) = {
        let state = search.aid_kept();
        (
            state.shared.syzygy?,
            state.shared.syzygy_from,
            state.shared.tablebases.is_some(),
        )
    };
    if !search.tablebase_wins() && remaining < syzygy_from {
        return None;
    }
    let pieces = pos.pieces();
    if has_dtw && pieces as usize <= MOST_PIECES {
        return None;
    }
    // A proof may stop here even with a mandatory capture. Only skip
    // recursive probing when the search must play the capture anyway.
    let counter = pos.halfmoves();
    let can_stop = search.tablebase_wins()
        && counter == 0
        && pieces <= syzygy.proof_pieces
        && !may_reach_locked_position(pos);
    // Otherwise skip missing materials and let the search itself handle
    // captures into a smaller table.
    let lower_covered = pieces > 1
        && ((has_dtw && (pieces - 1) as usize <= MOST_PIECES)
            || syzygy.has_piece_count(pieces - 1));
    let wdl = if lower_covered && !can_stop {
        if !syzygy.has_material(pos) || pos.has_capture() {
            return None;
        }
        syzygy.probe_antichess_wdl(pos, hash, true)?
    } else {
        syzygy.probe_antichess_wdl(pos, hash, false)?
    };
    if !wdl_wins(wdl, attacking) {
        search.aid().hits += 1;
        return Some(Value::DRAWN);
    }
    if !search.tablebase_wins() {
        if !syzygy.has_dtz() {
            return None;
        }
        let bounded = search.most.is_some();
        match syzygy.eval_refutation_cached(
            pos,
            hash,
            wdl,
            attacking,
            counter,
            bounded.then_some(remaining),
        ) {
            Refutation::Always => {
                search.aid().hits += 1;
                return Some(Value::DRAWN);
            }
            Refutation::Fifty => {
                search.aid().hits += 1;
                return Some(Value::DRAWN_FIFTY);
            }
            Refutation::None => {}
        }
        let auto_interior = pieces <= 4
            && (pos.by_color(search.attacker()).count() <= 1
                || pos.by_color(!search.attacker()).count() <= 1);
        let want_playout = !bounded
            && pieces <= syzygy.max_dtz_pieces()
            && search.tablebase_playout().is_none_or(|cap| pieces <= cap)
            && (level == 0 || auto_interior || search.tablebase_playout().is_some());
        if want_playout {
            let can_playout = if counter == 0 {
                true
            } else if let Some((dtz_wdl, _, upper)) =
                syzygy.probe_dtz_bounds_cached(pos, hash, Some(wdl))
            {
                dtz_wins_within_fifty(dtz_wdl, upper, attacking, counter)
            } else {
                false
            };
            if can_playout && search.playout_dtz(pos, attacking, syzygy, level).is_some() {
                search.aid().hits += 1;
                return Some(Value::WON);
            }
        }
        return None;
    }
    if can_stop {
        search.aid().hits += 1;
        search.add_proof(hash, Proof::TABLEBASE);
        return Some(Value::WON);
    }
    None
}

/// Maps the network's evaluation, centred on the root's evaluation, smoothly
/// into `[0, 2]` via a logistic curve (`Guide::step_spread`), perturbed by
/// `search.seed()` when non-zero. Kept out of line from `score`, matching
/// `dfpn::network::band`.
#[inline(never)]
fn step_band(
    search: &mut Dfpn<'_, variant::Antichess>,
    network: &Guide,
    pos: &Position<Anti>,
    attacking: bool,
) -> GuideStep {
    let level = search.depth();
    let seed = search.seed();
    let attacker = search.attacker();
    let state = search.aid();
    if level > 0 && state.root_eval.is_none() && !state.frames.is_empty() {
        let root_pos = state.frames[0].pos;
        let root_raw = state.evaluate_at(network, 0, &root_pos);
        let root_val = if root_pos.turn() == attacker {
            root_raw
        } else {
            -root_raw
        };
        state.root_eval = Some(root_val);
    }
    let raw = state.evaluate_at(network, level, pos);
    let value = if attacking { raw } else { -raw };
    if level == 0 {
        state.root_eval = Some(value);
    }
    let adjusted = value - state.root_eval.unwrap_or(0);
    let step = 2.0 / (1.0 + (-(adjusted as f32) / network.step_spread()).exp());
    GuideStep::Band(perturb_band(pos.key(), seed, step))
}

/// What a table's entry settles for White.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Settled {
    /// Won within `need` White moves at 50-move counters up to `limit`.
    Won { need: u32, limit: u32 },
    /// Not won within the moves left, at any counter.
    Refuted,
}

/// What a table's entry for a position settles for White, with `budget`
/// White moves left and its 50-move `counter`: nothing when the search must
/// go on.
pub fn settle(entry: Entry, turn: Color, counter: u32, budget: u32) -> Option<Settled> {
    // The plies to White's win. A draw or a loss without the 50-move rule is
    // no win with it.
    let plies = match (entry, turn) {
        (Entry::Win(plies), Color::White) | (Entry::Loss(plies), Color::Black) => plies,
        _ => return Some(Settled::Refuted),
    };
    // White's moves in so many plies, the first of them where White is to
    // move.
    let moves = |plies: u32| match turn {
        Color::White => plies.div_ceil(2),
        Color::Black => plies / 2,
    };
    // No win is quicker. Up to 100 plies the tables' depth is the quickest
    // win's, whether they count it within the 50-move rule from counter 0 or
    // without it; beyond, it shows only that every win takes more than 100.
    if moves(plies.min(101)) > budget {
        return Some(Settled::Refuted);
    }
    // Every line then ends before the 50-move rule could draw it, and none
    // repeats a position, as the depth falls with every ply. Further, the
    // search goes on: a win may reset the counter on its way.
    let last = LAST_COUNTER + 1;
    (counter + plies <= last).then(|| Settled::Won {
        need: moves(plies),
        limit: last - plies,
    })
}

/// Starting numbers scaled by White's evaluation of the position, for White
/// to move, by a network of this spread (`GUIDE_DISPROOF`), perturbed by up to
/// 1% in odds space when `seed != 0` so multi-threaded searches explore
/// distinct lines.
pub(crate) fn guided_numbers(
    numbers: Numbers,
    evaluation: i32,
    spread: f32,
    key: u64,
    seed: u64,
) -> Numbers {
    let mut step = 2.0 / (1.0 + (-(evaluation as f32) / spread).exp());
    if seed != 0 {
        step =
            crate::dfpn::guide::perturb_model_step(step, crate::dfpn::guide::seed_unit(key, seed));
    }
    let times =
        |number: u32, factor: f32| ((number as f32 * factor).round() as u32).min(INFINITY - 1);
    Numbers {
        proof: times(numbers.proof, 1.0 + GUIDE_PROOF * (2.0 - step)),
        disproof: times(numbers.disproof, 1.0 + GUIDE_DISPROOF * step),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_cache_round_trips_and_rejects_zero_and_collisions() {
        let cache = EvalCache::new();
        assert_eq!(cache.get(0), None);
        cache.put(0, 123);
        assert_eq!(cache.get(0), None);

        let key = 0x1234_5678_9abc_def1;
        assert_eq!(cache.get(key), None);
        for value in [0, 1, -1, 420, -13_000, i32::MIN, i32::MAX] {
            cache.put(key, value);
            assert_eq!(cache.get(key), Some(value));
            // Same index, different upper bits must miss.
            assert_eq!(cache.get(key ^ (1 << 30)), None);
        }
    }

    #[test]
    fn answer_cache_round_trips_all_variants() {
        let cache = AnswerCache::new();
        assert_eq!(cache.get(0), None);
        cache.put(0, Some(Entry::Draw));
        assert_eq!(cache.get(0), None);

        let key = 0xfedc_ba98_7654_3210;
        assert_eq!(cache.get(key), None);
        for entry in [
            None,
            Some(Entry::Draw),
            Some(Entry::Win(1)),
            Some(Entry::Win(13_106)),
            Some(Entry::Loss(1)),
            Some(Entry::Loss(13_106)),
        ] {
            cache.put(key, entry);
            assert_eq!(cache.get(key), Some(entry));
            // Same low 22 index bits, different upper 42 bits must miss.
            assert_eq!(cache.get(key ^ (1 << 22)), None);
        }
    }

    #[test]
    fn unbounded_guidance_preserves_wins_with_seed_and_threads() {
        let network = Guide::from_bytes(&network::testing::sample_network()).unwrap();
        let d6: Antichess =
            crate::chess::parse_fen("rnbqkbnr/ppp1pppp/3p4/8/8/4P3/PPPP1PPP/RNBQKBNR w - - 0 2")
                .unwrap();

        let mut plain = Dfpn::<variant::Antichess>::for_rules(Color::White, (16, 8), 1).unwrap();
        let plain_need = plain.solve(&d6).expect("1. e3 d6 is a forced win");

        let mut guided = Dfpn::<variant::Antichess>::for_rules(Color::White, (16, 8), 1).unwrap();
        guided.aid().set_network(&network);
        let guided_need = guided.solve(&d6).expect("guided unbounded win");
        assert_ne!(
            guided.nodes, plain.nodes,
            "unbounded guidance should steer the search"
        );
        assert!(guided_need > 0 && plain_need > 0);

        let mut parallel = Dfpn::<variant::Antichess>::for_rules(Color::White, (16, 8), 2).unwrap();
        parallel.aid().set_network(&network);
        let parallel_need = parallel.solve(&d6).expect("2-thread unbounded win");
        assert!(parallel_need > 0);

        // Verify seed perturbation on a richer unbounded tree (node-bounded so it stays fast).
        let a6: Antichess =
            crate::chess::parse_fen("rnbqkbnr/1ppppppp/p7/8/8/4P3/PPPP1PPP/RNBQKBNR w - - 0 2")
                .unwrap();
        let mut unseeded = Dfpn::<variant::Antichess>::for_rules(Color::White, (16, 8), 1).unwrap();
        unseeded.aid().set_network(&network);
        unseeded.set_limit(2_000);
        unseeded.solve(&a6);

        let mut seeded = Dfpn::<variant::Antichess>::for_rules(Color::White, (16, 8), 1).unwrap();
        seeded.aid().set_network(&network);
        seeded.set_seed(1);
        seeded.set_limit(2_000);
        seeded.solve(&a6);
        assert_ne!(
            seeded.root_numbers, unseeded.root_numbers,
            "seed=1 should perturb unbounded guidance"
        );
    }

    #[test]
    fn unbounded_shorten_runs_unguided_and_resumes_guidance() {
        let network = Guide::from_bytes(&network::testing::sample_network()).unwrap();
        let small: Antichess = crate::chess::parse_fen("7r/8/8/8/8/2R5/8/R7 w - - 0 1").unwrap();
        let d6: Antichess =
            crate::chess::parse_fen("rnbqkbnr/ppp1pppp/3p4/8/8/4P3/PPPP1PPP/RNBQKBNR w - - 0 2")
                .unwrap();

        let mut plain = Dfpn::<variant::Antichess>::for_rules(Color::White, (16, 8), 1).unwrap();
        plain.solve(&d6).expect("plain win");
        let plain_d6_nodes = plain.nodes;

        let mut search = Dfpn::<variant::Antichess>::for_rules(Color::White, (16, 8), 1).unwrap();
        search.aid().set_network(&network);
        let first = search.solve(&small).expect("guided win");
        let short = search.shorten(&small, first, |_, _| {});
        assert!(short.shortest);
        assert!(short.length <= first);

        // Unbounded guidance resumes cleanly after shorten() and clear().
        search.clear();
        search.set_bound(None);
        let before = search.nodes;
        let again = search.solve(&d6).expect("resumed guided win");
        assert!(again >= 14);
        assert_ne!(search.nodes - before, plain_d6_nodes);

        // Switching to a bounded search below GUIDE_FROM uses bounded guidance
        // (skipped below GUIDE_FROM), matching an unguided bounded search node for node.
        search.clear();
        search.set_bound(Some(8));
        let before = search.nodes;
        assert_eq!(search.solve(&d6), None);
        let bounded_nodes = search.nodes - before;

        plain.clear();
        plain.set_bound(Some(8));
        let plain_before = plain.nodes;
        assert_eq!(plain.solve(&d6), None);
        assert_eq!(bounded_nodes, plain.nodes - plain_before);
    }
}
