//! Antichess's network and tables as what its search on chess's layer is
//! given beyond its rules (`chess::Aid`), for either side as the attacker.
//!
//! With tolius's tables (`tablebases`), a position of four pieces or fewer
//! is settled from them where they can (`settle`), rather than searched, and
//! its proof is not kept. With a network (`Guide`: varifish's for the game,
//! `network`, or Fairy-Stockfish's, `nnue`, in a program with the
//! `antichess` feature), each expanded position — unbounded, or with at least
//! `GUIDE_FROM` attacker moves left — scales its new children's starting
//! numbers at the parent through log-symmetric exponential EF-PN multipliers
//! (`Aids::step`), centred on a quiet root's evaluation and inherited across
//! single-move and mandatory-capture positions. `Aids::starts` and
//! `Aids::group_proof` additionally apply symmetric mobile-piece proof-distance
//! scaling: on unbounded searches (`left == u32::MAX`), triangular
//! (`T(eff) = eff * (eff + 1) / 2` with complementary `T(13 - eff.min(12))`
//! weights) on both plies plus lone-defender king herding (`(12 + herd) / 12`,
//! `24 / (12 + herd)`) when `mobile >= 2` against a bare king; on bounded
//! searches, linear proof weight `1 + 2 * (eff - 1)` and complementary
//! disproof numerator `2 * (1 + 2 * 10u32.saturating_sub(eff))`, scaled
//! respectively by `*(1 + pressure)` and `/(1 + pressure)` where
//! `pressure = (mobile + 5).saturating_sub(left + def_cap)` for `mobile >= 2`
//! and `left <= 24`.

use std::collections::{HashMap, TryReserveError};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use shakmaty::variant::Antichess;
use shakmaty::{Bitboard, Color, File};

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
use crate::dfpn::guide::{GuideStep, GuideSteps};
use crate::dfpn::network::EvalCache;
use crate::dfpn::{Child, Dfpn, INFINITY, Value};
use crate::nnue::Transformed;
use crate::proofs::Proof;
use crate::table::large;
use crate::tablebase::{Refutation, wdl_wins};
use crate::variant;

/// The spread for Fairy-Stockfish's network.
#[cfg(feature = "antichess")]
const FAIRY_SPREAD: f32 = 300.0;
/// The spread for varifish's networks: Fairy-Stockfish's, scaled by how far
/// apart their evaluations of the same positions are. Over 5,000 opening
/// positions after 1. e3, the middle half of the evaluations of varifish
/// 0.3.0's network lie within 105 to 423 of zero, and of Fairy-Stockfish's
/// within 85 to 295: about ×1.35 wider.
const VARIFISH_SPREAD: f32 = 400.0;
/// The fewest attacker moves left at which the network guides a bounded
/// search: nearer the end, counting moves and shedding potential order it about
/// as well, for less.
pub const GUIDE_FROM: u32 = 2;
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

/// Lock-free tablebase answer cache shared across threads of a search: 32 MB
/// in all, packing the upper 42 key bits with the 22-bit answer into a single
/// `AtomicU64` (lossless 64-bit key match with zero tearing).
pub(crate) struct AnswerCache {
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
    pub(crate) fn get(&self, key: u64) -> Option<Option<Entry>> {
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
    pub(crate) fn put(&self, key: u64, entry: Option<Entry>) {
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

    /// The spread of its evaluations in `step_exp_scale`.
    pub fn spread(&self) -> f32 {
        match self {
            Guide::Varifish(_) => VARIFISH_SPREAD,
            #[cfg(feature = "antichess")]
            Guide::Fairy(_) => FAIRY_SPREAD,
        }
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
    /// With a network, each position on the line from the root that is guided,
    /// with its first layer computed lazily when an evaluation misses the cache.
    frames: Vec<Frame>,
    depth: usize,
    /// Lazily allocated transformed first layer for varifish dense evaluation.
    transformed: Option<Box<Transformed>>,
    /// Whether `Dfpn::shorten` is running unguided bounded shortening passes.
    shortening: bool,
    /// Whether the current expansion uses parent-level network guidance
    /// (unbounded, or `remaining >= guide_from`).
    guided: bool,
    /// Quiet root evaluation from the attacker's perspective, centering
    /// exponential EF-PN scaling (`step_exp_scale`).
    root_eval: Option<i32>,
    /// Guide step at each ply of the active line, inherited across single-move
    /// forced and mandatory-capture positions.
    steps: GuideSteps,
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

    pub(crate) fn answers(&self) -> Option<&AnswerCache> {
        self.shared.answers.as_deref()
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
    /// miss). Kept out of line so the hot expansion path stays small.
    #[inline(never)]
    fn record_frame(&mut self, pos: &Position<Anti>, level: usize) {
        self.depth = self.depth.min(level);
        if level > 0 && self.depth < level {
            return;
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
    }

    /// Materializes `self.frames[level]`'s first layer from the nearest
    /// already-computed ancestor, refreshing at the root only when none is ready.
    fn ensure_frame(&mut self, network: &Guide, level: usize) {
        if self.frames[level].computed {
            return;
        }
        let mut k = level;
        while k > 0 {
            k -= 1;
            if self.frames[k].computed {
                break;
            }
        }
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

    /// Evaluates the recorded frame at `level` for the side to move, reading
    /// and populating the shared evaluation cache.
    fn evaluate_at(&mut self, network: &Guide, level: usize, pos: &Position<Anti>) -> i32 {
        debug_assert_eq!(self.frames[level].pos.key(), pos.key());
        let key = pos.key();
        if let Some(value) = self.eval_cache().get(key) {
            return value;
        }
        self.ensure_frame(network, level);
        let transformed = self.transformed.get_or_insert_with(Self::alloc_transformed);
        let acc = self.frames[level]
            .acc
            .as_deref()
            .expect("materialized frame");
        let value = network.evaluate_first(acc, pos, transformed);
        self.eval_cache().put(key, value);
        value
    }

    #[inline(always)]
    fn eval_cache(&self) -> &EvalCache {
        self.shared
            .evaluations
            .as_deref()
            .expect("network evaluation cache")
    }

    /// Probes tolius's tables for a position of at most `MOST_PIECES` pieces,
    /// returning `Some(Won | NotWon)` when the tables settle it within `start.left`.
    #[inline(never)]
    fn settle_tablebases(&mut self, after: &Position<Anti>, start: Start) -> Option<Started> {
        let tables = self.shared.tablebases?;
        let entry = self.probe(tables, after, start.hash)?;
        let settled = settled(entry, start.attacking, start.counter, start.left)?;
        self.hits += 1;
        Some(match settled {
            Settled::Won { .. } => Started::Won,
            Settled::Refuted => Started::NotWon,
        })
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

/// Count of attacker mobile pieces (non-pawns plus pawns that can push or capture).
#[inline(always)]
fn mobile_pieces(pos: &Position<Anti>, attacker: Color) -> u32 {
    let ours = pos.by_color(attacker);
    let pawns = ours & pos.by_role(shakmaty::Role::Pawn);
    let non_pawns = (ours ^ pawns).count() as u32;
    if pawns.is_empty() {
        return non_pawns;
    }
    let (fwd, west, east) = if attacker.is_white() {
        (8, 7, 9)
    } else {
        (-8, -9, -7)
    };
    let push = (pawns.shift(fwd) & !pos.occupied()).shift(-fwd);
    let mut targets = pos.by_color(!attacker);
    if attacker == pos.turn()
        && let Some(ep) = pos.ep()
    {
        targets.add(ep);
    }
    let cap_w = ((pawns & !Bitboard::from_file(File::A)).shift(west) & targets).shift(-west);
    let cap_e = ((pawns & !Bitboard::from_file(File::H)).shift(east) & targets).shift(-east);
    non_pawns + (push | cap_w | cap_e).count() as u32
}

/// Precomputed bitmasks of squares within 1 herding step of a lone defender
/// king for bishops (`|df - dr| <= 1`), rooks (`df <= 1 || dr <= 1`), and
/// queens (`df <= 1 || dr <= 1 || |df - dr| <= 1`), plus 64×64 distance tables
/// for knights (`(df + dr + 1) / 2`) and kings (`max(df, dr)`).
struct LoneKingTables {
    bishop_near: [u64; 64],
    rook_near: [u64; 64],
    queen_near: [u64; 64],
    knight_dist: [[u8; 64]; 64],
    king_dist: [[u8; 64]; 64],
}

const LONE_KING_TABLES: LoneKingTables = {
    let mut bishop_near = [0u64; 64];
    let mut rook_near = [0u64; 64];
    let mut queen_near = [0u64; 64];
    let mut knight_dist = [[0u8; 64]; 64];
    let mut king_dist = [[0u8; 64]; 64];
    let mut k = 0usize;
    while k < 64 {
        let kf = (k & 7) as i32;
        let kr = (k >> 3) as i32;
        let mut s = 0usize;
        while s < 64 {
            let f = (s & 7) as i32;
            let r = (s >> 3) as i32;
            let df = (f - kf).abs();
            let dr = (r - kr).abs();
            let bit = 1u64 << s;
            let b_near = (df - dr).abs() <= 1;
            let r_near = df <= 1 || dr <= 1;
            if b_near {
                bishop_near[k] |= bit;
            }
            if r_near {
                rook_near[k] |= bit;
            }
            if b_near || r_near {
                queen_near[k] |= bit;
            }
            knight_dist[k][s] = ((df + dr + 1) / 2) as u8;
            king_dist[k][s] = (if df > dr { df } else { dr }) as u8;
            s += 1;
        }
        k += 1;
    }
    LoneKingTables {
        bishop_near,
        rook_near,
        queen_near,
        knight_dist,
        king_dist,
    }
};

/// Estimated moves for `attacker`'s pieces to engage a lone defender king at
/// `king`: Chebyshev for kings, half-Manhattan for knights, 1-or-2 ray steps
/// for sliders (computed branchlessly via bitmasks), and promotion distance
/// (+2) for pawns so pawn pushes toward promotion are rewarded rather than
/// penalized. Uses bitboards only (compatible with `play_for_start_anti`).
#[inline]
fn lone_king_distance(pos: &Position<Anti>, attacker: Color, king: shakmaty::Square) -> u32 {
    use shakmaty::Role;
    let ours = pos.by_color(attacker).0;
    let k = king as usize;
    let t = &LONE_KING_TABLES;
    let b = ours & pos.by_role(Role::Bishop).0;
    let r = ours & pos.by_role(Role::Rook).0;
    let q = ours & pos.by_role(Role::Queen).0;
    let sliders = b | r | q;
    let mut total = if sliders != 0 {
        let near = (b & t.bishop_near[k]) | (r & t.rook_near[k]) | (q & t.queen_near[k]);
        2 * sliders.count_ones() - near.count_ones()
    } else {
        0
    };
    let mut ak = ours & pos.by_role(Role::King).0;
    while ak != 0 {
        total += u32::from(t.king_dist[k][ak.trailing_zeros() as usize]);
        ak &= ak - 1;
    }
    let mut knights = ours & pos.by_role(Role::Knight).0;
    while knights != 0 {
        total += u32::from(t.knight_dist[k][knights.trailing_zeros() as usize]);
        knights &= knights - 1;
    }
    let mut pawns = ours & pos.by_role(Role::Pawn).0;
    if pawns != 0 {
        if attacker.is_white() {
            while pawns != 0 {
                total += 9 - (pawns.trailing_zeros() >> 3);
                pawns &= pawns - 1;
            }
        } else {
            while pawns != 0 {
                total += 2 + (pawns.trailing_zeros() >> 3);
                pawns &= pawns - 1;
            }
        }
    }
    total
}

/// Returns `Some(king_square)` when `!attacker` has only a lone king left.
#[inline(always)]
fn lone_defender_king(pos: &Position<Anti>, attacker: Color) -> Option<shakmaty::Square> {
    let def = pos.by_color(!attacker);
    if def.0.is_power_of_two() && (def & pos.by_role(shakmaty::Role::King)).any() {
        def.first()
    } else {
        None
    }
}

/// Shared scaling constants for `Aids::starts` and `Aids::group_proof`.
const HERD_BASE: u32 = 12;
const PRESSURE_MAX_LEFT: u32 = 24;
const PRESSURE_OFFSET: u32 = 5;
const UNBOUNDED_MAX_EFF: u32 = 12;
const BOUNDED_MAX_EFF: u32 = 10;

#[inline(always)]
const fn triangular(n: u32) -> u32 {
    n * (n + 1) / 2
}

#[inline(always)]
const fn bounded_dist(eff: u32) -> u32 {
    1 + 2 * (eff - 1)
}

#[inline(always)]
const fn bounded_pressure(mobile: u32, left: u32, def_cap: u32) -> u32 {
    if mobile >= 2 && left <= PRESSURE_MAX_LEFT {
        (mobile + PRESSURE_OFFSET).saturating_sub(left + def_cap)
    } else {
        0
    }
}

#[inline(always)]
fn scale_herd_proof(proof: u32, herd: u32) -> u32 {
    ((u64::from(proof) * u64::from(HERD_BASE + herd)) / u64::from(HERD_BASE))
        .clamp(1, u64::from(INFINITY - 1)) as u32
}

#[inline(always)]
fn scale_herd_disproof(disproof: u32, herd: u32) -> u32 {
    ((u64::from(disproof) * u64::from(2 * HERD_BASE)) / u64::from(HERD_BASE + herd))
        .clamp(1, u64::from(INFINITY - 1)) as u32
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
        let full = after.with_squares();
        let Some(wdl) = syzygy.probe_antichess_wdl(&full, hash, false) else {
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
            transformed: None,
            shortening: false,
            guided: false,
            root_eval: None,
            steps: GuideSteps::default(),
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
        state.guided && state.shared.network.is_some() && !state.shortening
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

    /// Counts the position by its pieces and, when guided (unbounded or at
    /// least `guide_from` moves left with a network), records it on the line
    /// (`record_frame`; first layers are computed lazily on evaluation misses).
    #[inline]
    fn expands(state: &mut State<'_>, pos: &Position<Anti>, level: usize, remaining: u32) {
        state.by_pieces[pos.pieces() as usize] += 1;
        let use_step = remaining == u32::MAX || remaining >= state.shared.guide_from;
        state.guided = use_step;
        if state.shared.network.is_none() || state.shortening || !use_step {
            state.depth = state.depth.min(level);
            return;
        }
        if level == 0 {
            state.root_eval = None;
        }
        state.steps.enter(level);
        state.record_frame(pos, level);
    }

    #[inline(always)]
    fn defer(state: &mut Self::State<'_>, _pos: &Position<Anti>, level: usize) {
        if state.guided && state.shared.network.is_some() && !state.shortening {
            state.steps.defer(level);
        }
    }

    /// Log-symmetric exponential EF-PN multipliers (`step_exp_scale`) of the
    /// network's quiet-root-centred evaluation; single-move forced positions
    /// and mandatory-capture positions inherit their parent's step.
    #[inline]
    fn step(
        search: &mut Dfpn<'_, variant::Antichess>,
        pos: &Position<Anti>,
        attacking: bool,
        children: &[Child],
        held: u32,
    ) -> Option<GuideStep> {
        let level = search.depth();
        let state = search.aid();
        if !state.guided || state.shortening || state.depth <= level {
            return None;
        }
        let network = state.shared.network?;
        let inherit = level > 0 && ((held == 0 && children.len() <= 1) || pos.has_capture());
        if inherit && let Some(inherited) = state.steps.inherit(level) {
            return Some(inherited);
        }
        let step = step_exp_scale(search, network, pos, attacking);
        search.aid().steps.record(level, step);
        Some(step)
    }

    /// Scales the held plain-move group's starting proof number by the
    /// attacker's mobile-piece proof-distance (triangular `T(mobile)` plus
    /// lone-defender king herding when unbounded, linear `(1 + 2 * (mobile -
    /// 1)) * (1 + pressure)` when bounded) so deferred quiet moves stay ordered
    /// behind offering moves. Every plain move held by `AntiMover` leaves the
    /// defender with no capture, so at most `left` defender capture slots
    /// remain.
    #[inline(always)]
    fn group_proof(_: &State<'_>, pos: &Position<Anti>, left: u32, base: u32) -> u32 {
        let attacker = pos.turn();
        let mobile = mobile_pieces(pos, attacker);
        if mobile < 2 {
            return base;
        }
        if left == u32::MAX {
            let mut proof = base.saturating_mul(triangular(mobile)).min(INFINITY - 1);
            if let Some(king) = lone_defender_king(pos, attacker) {
                proof = scale_herd_proof(proof, lone_king_distance(pos, attacker, king));
            }
            proof
        } else {
            let pressure = bounded_pressure(mobile, left, 0);
            let scale = bounded_dist(mobile).saturating_mul(1 + pressure);
            base.saturating_mul(scale).min(INFINITY - 1)
        }
    }

    /// Settles positions of at most `MOST_PIECES` pieces from tolius's tables
    /// where available, and scales starting numbers by symmetric mobile-piece
    /// proof-distance, bounded shedding pressure, and unbounded lone-defender
    /// king herding.
    ///
    /// Unbounded nodes (`start.left == u32::MAX`, preserved across attacker
    /// moves by `Dfpn::score`/`Dfpn::open`) use symmetric triangular
    /// `T(eff) / T(13 - eff.min(12))` scaling on both plies, plus when
    /// `mobile >= 2` against a lone defender king, lone-king herding
    /// (`proof * (12 + herd) / 12`, `disproof * 24 / (12 + herd)`), filling
    /// the geometric distance signal that bounded searches already get from
    /// move-limit pressure and horizon pruning. Bounded nodes use linear
    /// `(1 + 2 * (eff - 1)) * (1 + pressure)` proof scaling with complementary
    /// multiplicative disproof scaling and zero lone-king overhead.
    #[inline]
    fn starts(state: &mut State<'_>, after: &Position<Anti>, start: Start) -> Started {
        if state.shared.tablebases.is_some()
            && after.pieces() as usize <= MOST_PIECES
            && let Some(settled) = state.settle_tablebases(after, start)
        {
            return settled;
        }
        let attacker = if start.attacking {
            after.turn()
        } else {
            !after.turn()
        };
        let mobile = mobile_pieces(after, attacker);
        let def_cap = if start.attacking {
            0
        } else {
            start
                .king_flights
                .unwrap_or_else(|| u32::from(after.has_capture()))
        };
        let eff = mobile.saturating_sub(def_cap).max(1);
        let mut numbers = start.numbers;
        if start.left == u32::MAX {
            let dist = triangular(eff);
            let d_scale = triangular(UNBOUNDED_MAX_EFF + 1 - eff.min(UNBOUNDED_MAX_EFF));
            numbers.proof = numbers.proof.saturating_mul(dist).min(INFINITY - 1);
            numbers.disproof = numbers.disproof.saturating_mul(d_scale).min(INFINITY - 1);
            if mobile >= 2
                && let Some(king) = lone_defender_king(after, attacker)
            {
                let herd = lone_king_distance(after, attacker, king);
                numbers.proof = scale_herd_proof(numbers.proof, herd);
                numbers.disproof = scale_herd_disproof(numbers.disproof, herd);
            }
        } else {
            let pressure = bounded_pressure(mobile, start.left, def_cap);
            let p_scale = bounded_dist(eff).saturating_mul(1 + pressure);
            let eff_rev = 1 + 2 * BOUNDED_MAX_EFF.saturating_sub(eff);
            let d_scale = eff_rev * 2;
            numbers.proof = numbers.proof.saturating_mul(p_scale).min(INFINITY - 1);
            numbers.disproof = ((u64::from(numbers.disproof) * u64::from(d_scale))
                / u64::from(1 + pressure))
            .clamp(1, u64::from(INFINITY - 1)) as u32;
        }
        Started::Open(numbers)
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
        quickest(
            state.shared.tablebases?,
            state.shared.answers.as_deref(),
            answers,
            pos,
            budget,
            ordered,
        )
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
        if want_playout
            && syzygy.can_playout_dtz(pos, hash, wdl, attacking, counter)
            && search.playout_dtz(pos, attacking, syzygy, level).is_some()
        {
            search.aid().hits += 1;
            return Some(Value::WON);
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

/// Maps the network's evaluation, centred on a quiet root's evaluation, into
/// log-symmetric exponential EF-PN multipliers (`proof = base * exp(-z)`,
/// `disproof = base * exp(+z)`), perturbed by `search.seed()` when non-zero.
#[inline(never)]
fn step_exp_scale(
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
        if root_pos.has_capture() {
            state.root_eval = Some(0);
        } else {
            let root_raw = state.evaluate_at(network, 0, &root_pos);
            let root_val = if root_pos.turn() == attacker {
                root_raw
            } else {
                -root_raw
            };
            state.root_eval = Some(root_val);
        }
    }
    let raw = state.evaluate_at(network, level, pos);
    let value = if attacking { raw } else { -raw };
    if level == 0 {
        state.root_eval = Some(if pos.has_capture() { 0 } else { value });
    }
    let adjusted = value - state.root_eval.unwrap_or(0);
    let base: f32 = 5.0;
    let max_z = base.ln();
    let mut z = adjusted as f32 / network.spread();
    if seed != 0 {
        z += 0.12 * crate::dfpn::guide::seed_unit(pos.key(), seed);
    }
    let z = z.clamp(-max_z, max_z);
    GuideStep::Scale {
        proof: base * (-z).exp(),
        disproof: base * z.exp(),
    }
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
        search.set_bound(Some(GUIDE_FROM - 1));
        let before = search.nodes;
        assert_eq!(search.solve(&d6), None);
        let bounded_nodes = search.nodes - before;

        plain.clear();
        plain.set_bound(Some(GUIDE_FROM - 1));
        let plain_before = plain.nodes;
        assert_eq!(plain.solve(&d6), None);
        assert_eq!(bounded_nodes, plain.nodes - plain_before);
    }

    #[test]
    fn mobile_pieces_counts_en_passant_only_for_side_to_move() {
        // White's e5 pawn is blocked by e6 and can only capture en passant on d6.
        let ep_white: Antichess =
            crate::chess::parse_fen("7k/8/4p3/3pP3/8/8/8/K7 w - d6 0 2").unwrap();
        let pos = Position::<Anti>::of(&ep_white);
        assert_eq!(mobile_pieces(&pos, Color::White), 2);
        assert_eq!(mobile_pieces(&pos, Color::Black), 2); // Kh8 + pushable Pd5

        // Black to move with ep target e3: Black's d4 pawn gains ep mobility,
        // while White's blocked d2 pawn (not to move) must not treat e3 as a target.
        let ep_black: Antichess =
            crate::chess::parse_fen("7k/8/8/4p3/3pP3/3p4/3P4/K7 b - e3 0 2").unwrap();
        let pos_b = Position::<Anti>::of(&ep_black);
        assert_eq!(mobile_pieces(&pos_b, Color::Black), 2); // Kh8 + Pd4 (dxe3 ep)
        assert_eq!(mobile_pieces(&pos_b, Color::White), 1); // Ka1 only; Pd2 and Pe4 blocked

        // Verify Aids::starts applies symmetric piece-distance and bounded
        // shedding pressure on the White ep FEN.
        let mut state = <Aids as Aid<variant::Antichess>>::state(Shared::default());
        let base = crate::dfpn::Numbers {
            proof: 2,
            disproof: 3,
        };
        let start = Start {
            hash: pos.key(),
            counter: pos.halfmoves(),
            attacking: true,
            left: 6,
            seed: 0,
            king_flights: None,
            numbers: base,
        };
        match <Aids as Aid<variant::Antichess>>::starts(&mut state, &pos, start) {
            Started::Open(numbers) => {
                // mobile=2, def_cap=0 => eff=2, dist=3, eff_rev=17, left=6 => pressure=1
                // p_scale = 3 * 2 = 6; disproof = (3 * 17 * 2) / 2 = 51
                assert_eq!(numbers.proof, base.proof * 6);
                assert_eq!(numbers.disproof, 51);
            }
            _ => panic!("expected open start"),
        }
    }

    #[test]
    fn lone_king_distance_matches_scalar_reference() {
        use shakmaty::{Board, FromSetup, Role, Setup, Square};

        let scalar = |pos: &Position<Anti>, attacker: Color, king: Square| -> u32 {
            let (kf, kr) = (king.file() as i32, king.rank() as i32);
            let white = attacker.is_white();
            let mut total = 0u32;
            for sq in pos.by_color(attacker) {
                let s = sq as usize;
                let f = (s & 7) as i32;
                let r = (s >> 3) as i32;
                total += match pos.squares[s] & 7 {
                    1 => (if white { 7 - r } else { r } + 2) as u32,
                    2 => (((f - kf).abs() + (r - kr).abs() + 1) / 2) as u32,
                    3 => {
                        let (df, dr) = ((f - kf).abs(), (r - kr).abs());
                        if (df - dr).abs() <= 1 { 1 } else { 2 }
                    }
                    4 => {
                        let (df, dr) = ((f - kf).abs(), (r - kr).abs());
                        if df <= 1 || dr <= 1 { 1 } else { 2 }
                    }
                    5 => {
                        let (df, dr) = ((f - kf).abs(), (r - kr).abs());
                        if df <= 1 || dr <= 1 || (df - dr).abs() <= 1 {
                            1
                        } else {
                            2
                        }
                    }
                    _ => (f - kf).abs().max((r - kr).abs()) as u32,
                };
            }
            total
        };

        for king in [Square::A1, Square::D4, Square::E5, Square::H8] {
            for attacker in Color::ALL {
                for role in Role::ALL {
                    for sq in Square::ALL {
                        if sq == king {
                            continue;
                        }
                        if role == Role::Pawn && !(8..56).contains(&(sq as usize)) {
                            continue;
                        }
                        let mut board = Board::empty();
                        board.set_piece_at(king, Role::King.of(!attacker));
                        board.set_piece_at(sq, role.of(attacker));
                        let setup = Setup {
                            board,
                            turn: attacker,
                            ..Setup::empty()
                        };
                        let anti =
                            Antichess::from_setup(setup, shakmaty::CastlingMode::Standard).unwrap();
                        let pos = Position::<Anti>::of(&anti);
                        assert_eq!(lone_defender_king(&pos, attacker), Some(king));
                        assert_eq!(
                            lone_king_distance(&pos, attacker, king),
                            scalar(&pos, attacker, king),
                            "king={king} attacker={attacker:?} role={role:?} sq={sq}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn starts_and_group_proof_scale_through_score_and_open() {
        use shakmaty::Square;

        use crate::board::Move;

        // White has 4 mobile pieces (Ka1, Nb1, Rg1, Pd2); Black has Kh8 and Pa7
        // (two defender pieces, isolating piece-distance & pressure without herding).
        let root: Antichess = crate::chess::parse_fen("7k/p7/8/8/8/8/3P4/KN4R1 w - - 0 1").unwrap();
        let pos_w = Position::<Anti>::of(&root);
        assert_eq!(mobile_pieces(&pos_w, Color::White), 4);
        assert_eq!(lone_defender_king(&pos_w, Color::White), None);

        let mut search = Dfpn::<variant::Antichess>::for_rules(Color::White, (1, 1), 1).unwrap();
        let mut children = Vec::new();

        // Unbounded attacker node via Dfpn::score + Dfpn::open: remaining == u32::MAX
        // stays u32::MAX across attacker moves, so group_proof and attacker moves use
        // symmetric triangular T(eff) / T(13 - eff.min(12)) scaling.
        let step = search.score(&pos_w, true, u32::MAX, &mut children);
        let group = children
            .iter()
            .find(|child| child.is_group())
            .expect("held plain-move group");
        // mobile = 4 => T(4) = 10 => 9 * 10 = 90
        assert_eq!(group.numbers().proof, 90);

        let find_move = |list: &[Child], target: Move| {
            list.iter()
                .find(|child| !child.is_group() && child.packed() == target)
                .unwrap_or_else(|| panic!("missing move {target:?}"))
                .numbers()
        };
        let g1g7 = Move::normal(Square::G1, Square::G7);
        let d2d3 = Move::normal(Square::D2, Square::D3);
        let h8h7 = Move::normal(Square::H8, Square::H7);

        // Offering move g1g7: 1 forced capture reply (h8g7), eff = 3 => T(3) = 6, T(10) = 55.
        let offer_unb = find_move(&children, g1g7);
        assert_eq!(offer_unb.proof, 6);
        assert_eq!(offer_unb.disproof, 55);

        // Open deferred plain moves via Dfpn::open: d2d3 leaves Black with 5 replies
        // (3 king + 2 pawn), def_cap = 0, eff = 4 => T(4) = 10, T(9) = 45 => pn = 50, dn = 45.
        search.open(&pos_w, u32::MAX, &mut children, step);
        let quiet_unb = find_move(&children, d2d3);
        assert_eq!(quiet_unb.proof, 50);
        assert_eq!(quiet_unb.disproof, 45);
        assert!(offer_unb.proof < quiet_unb.proof && offer_unb.disproof > quiet_unb.disproof);

        // Unbounded defender node after d2d3 via Dfpn::score: attacking == false also
        // uses triangular T(eff) / T(13 - eff) scaling.
        let after_d3: Antichess =
            crate::chess::parse_fen("7k/p7/8/8/8/3P4/8/KN4R1 b - - 0 1").unwrap();
        let pos_b = Position::<Anti>::of(&after_d3);
        let mut def_children = Vec::new();
        search.score(&pos_b, false, u32::MAX, &mut def_children);
        let reply_kh7 = find_move(&def_children, h8h7);
        let after_kh7: Antichess =
            crate::chess::parse_fen("8/p6k/8/8/8/3P4/8/KN4R1 w - - 1 2").unwrap();
        let white_moves = crate::antichess::rules::count_moves(&after_kh7) as u32;
        assert_eq!(reply_kh7.proof, 10);
        assert_eq!(reply_kh7.disproof, white_moves * 45);

        // Bounded attacker node under moderate pressure (remaining = 7 => left = 6):
        // group_proof = 9 * 7 * (1 + (4 + 5 - 6)) = 252; offer g1g7 has eff = 3,
        // pressure = (4 + 5) - (6 + 1) = 2 => pn = 1 * 5 * 3 = 15, dn = (1 * 30) / 3 = 10;
        // quiet d2d3 has 5 replies, eff = 4, pressure = 3 => pn = 5 * 7 * 4 = 140, dn = 6.
        search.clear();
        search.set_most(7);
        let mut bnd_children = Vec::new();
        let bnd_step = search.score(&pos_w, true, 7, &mut bnd_children);
        let bnd_group = bnd_children
            .iter()
            .find(|child| child.is_group())
            .expect("bounded plain-move group");
        assert_eq!(bnd_group.numbers().proof, 9 * 7 * 4);
        let offer_bnd = find_move(&bnd_children, g1g7);
        assert_eq!(offer_bnd.proof, 15);
        assert_eq!(offer_bnd.disproof, 10);
        search.open(&pos_w, 7, &mut bnd_children, bnd_step);
        let quiet_bnd = find_move(&bnd_children, d2d3);
        assert_eq!(quiet_bnd.proof, 140);
        assert_eq!(quiet_bnd.disproof, 6);
        assert!(offer_bnd.proof < quiet_bnd.proof && offer_bnd.disproof > quiet_bnd.disproof);

        // Lone-defender king herding: removing Pa7 leaves Black with lone Kh8.
        // At root, herd = Ka1(7) + Nb1(7) + Rg1(1) + Pd2(8) = 23 => unbounded group_proof
        // scales 90 by (12 + 23) / 12 = 262. Stepping Ka1->b2 reduces herd by 1 relative
        // to Ka1->a2 (both leave 3 Black king replies), so Kb2 gets lower pn and higher dn.
        let lone: Antichess = crate::chess::parse_fen("7k/8/8/8/8/8/3P4/KN4R1 w - - 0 1").unwrap();
        let pos_lone = Position::<Anti>::of(&lone);
        assert_eq!(
            lone_defender_king(&pos_lone, Color::White),
            Some(Square::H8)
        );
        assert_eq!(lone_king_distance(&pos_lone, Color::White, Square::H8), 23);
        search.clear();
        search.set_bound(None);
        let mut lone_children = Vec::new();
        let lone_step = search.score(&pos_lone, true, u32::MAX, &mut lone_children);
        let lone_group = lone_children
            .iter()
            .find(|child| child.is_group())
            .expect("lone-king plain-move group");
        assert_eq!(lone_group.numbers().proof, 90 * 35 / 12);
        search.open(&pos_lone, u32::MAX, &mut lone_children, lone_step);
        let ka1b2 = find_move(&lone_children, Move::normal(Square::A1, Square::B2));
        let ka1a2 = find_move(&lone_children, Move::normal(Square::A1, Square::A2));
        assert_eq!(ka1b2.proof, (3 * 10 * (12 + 22)) / 12);
        assert_eq!(ka1b2.disproof, (45 * 24) / (12 + 22));
        assert_eq!(ka1a2.proof, (3 * 10 * (12 + 23)) / 12);
        assert_eq!(ka1a2.disproof, (45 * 24) / (12 + 23));
        assert!(ka1b2.proof < ka1a2.proof && ka1b2.disproof > ka1a2.disproof);

        // Bounded lone-defender king skips herding completely (exact parity with
        // the bounded linear/pressure formula, zero extra cost on bounded nodes).
        search.clear();
        search.set_most(7);
        let mut lone_bnd = Vec::new();
        let lone_bnd_step = search.score(&pos_lone, true, 7, &mut lone_bnd);
        let lone_bnd_group = lone_bnd
            .iter()
            .find(|child| child.is_group())
            .expect("bounded lone-king plain-move group");
        assert_eq!(lone_bnd_group.numbers().proof, 9 * 7 * 4);
        search.open(&pos_lone, 7, &mut lone_bnd, lone_bnd_step);
        let ka1b2_bnd = find_move(&lone_bnd, Move::normal(Square::A1, Square::B2));
        let ka1a2_bnd = find_move(&lone_bnd, Move::normal(Square::A1, Square::A2));
        assert_eq!(ka1b2_bnd.proof, 3 * 7 * 4);
        assert_eq!(ka1b2_bnd.disproof, 6);
        assert_eq!(ka1a2_bnd.proof, ka1b2_bnd.proof);
        assert_eq!(ka1a2_bnd.disproof, ka1b2_bnd.disproof);

        // Under high piece count + tight pressure (mobile = 10, remaining = 11 => left = 10),
        // integer division and the lower clamp can still tie disproof at 1.
        let dense: Antichess =
            crate::chess::parse_fen("7k/p7/8/8/8/8/PPPPPP1P/KN4R1 w - - 0 1").unwrap();
        let pos_dense = Position::<Anti>::of(&dense);
        assert_eq!(mobile_pieces(&pos_dense, Color::White), 10);
        search.clear();
        search.set_most(11);
        let mut dense_children = Vec::new();
        let dense_step = search.score(&pos_dense, true, 11, &mut dense_children);
        let dense_offer = find_move(&dense_children, g1g7);
        search.open(&pos_dense, 11, &mut dense_children, dense_step);
        let dense_quiet = find_move(&dense_children, d2d3);
        assert_eq!(dense_offer.proof, 85);
        assert_eq!(dense_offer.disproof, 1);
        assert_eq!(dense_quiet.proof, 5 * 19 * 6);
        assert_eq!(dense_quiet.disproof, 1);
    }
}
