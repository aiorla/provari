//! Antichess's network and tables as what its search on chess's layer is
//! given beyond its rules (`chess::Aid`), for either side as the attacker.
//!
//! With tolius's tables (`tablebases`), a position of four pieces or fewer
//! is settled from them where they can (`settle`), rather than searched, and
//! its proof is not kept. With a network (`Guide`: varifish's for the game,
//! `network`, or Fairy-Stockfish's, `nnue`, in a program with the
//! `antichess` feature), the position after each reply of the defender far
//! enough from the end (`GUIDE_FROM`) has its starting numbers scaled by how
//! the network rates it for the attacker, who is to move there
//! (`guided_numbers`).

use std::collections::HashMap;

use shakmaty::Color;
use shakmaty::variant::Antichess;

use crate::antichess::network;
#[cfg(feature = "antichess")]
use crate::antichess::nnue;
use crate::antichess::rules::LAST_COUNTER;
use crate::antichess::tablebases::quickest;
use crate::antichess::tablebases::{Entry, MOST_PIECES, Tablebases};
use crate::chess::position::{Anti, Position};
use crate::chess::{Aid, Start, Started};
use crate::dfpn::{INFINITY, Numbers};
use crate::proofs::Proof;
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
/// How many of the network's evaluations are remembered, a power of two.
pub(crate) const EVALUATIONS: usize = 1 << 18;
/// How many first layers of rated positions are kept, a power of two.
const RATED: usize = 64;
/// How many of the tables' answers are remembered, a power of two: 64 MB a
/// search thread.
pub(crate) const ANSWERS: usize = 1 << 22;

/// What every thread of a search shares: the network and the tables it
/// reads, if any, and the fewest attacker moves left at which the network
/// guides it.
#[derive(Clone, Copy)]
pub struct Shared<'a> {
    network: Option<&'a Guide>,
    tablebases: Option<Tablebases>,
    guide_from: u32,
}

impl Default for Shared<'_> {
    fn default() -> Self {
        Shared {
            network: None,
            tablebases: None,
            guide_from: GUIDE_FROM,
        }
    }
}

/// The network's first layer of a position on the search's line, with its
/// board, from which the next one's is updated.
#[derive(Clone)]
struct Frame {
    acc: First,
    board: shakmaty::Board,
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

/// A first layer of the network that guides the search. Not boxed: one is
/// made at each position the guide follows, kept along the line.
#[cfg_attr(feature = "antichess", allow(clippy::large_enum_variant))]
enum First {
    Varifish(network::Accumulator),
    #[cfg(feature = "antichess")]
    Fairy(nnue::Accumulator),
}

/// Copies only the network's own first layer, which for Fairy-Stockfish's
/// is a quarter of the enum.
impl Clone for First {
    fn clone(&self) -> First {
        match self {
            First::Varifish(acc) => First::Varifish(acc.clone()),
            #[cfg(feature = "antichess")]
            First::Fairy(acc) => First::Fairy(acc.clone()),
        }
    }

    fn clone_from(&mut self, source: &First) {
        match (self, source) {
            (First::Varifish(acc), First::Varifish(from)) => acc.clone_from(from),
            #[cfg(feature = "antichess")]
            (First::Fairy(acc), First::Fairy(from)) => acc.clone_from(from),
            #[cfg(feature = "antichess")]
            (this, source) => *this = source.clone(),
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

    /// The spread of its evaluations in `guided_numbers`.
    pub fn spread(&self) -> f32 {
        match self {
            Guide::Varifish(_) => VARIFISH_SPREAD,
            #[cfg(feature = "antichess")]
            Guide::Fairy(_) => FAIRY_SPREAD,
        }
    }

    fn refresh(&self, board: &shakmaty::Board) -> First {
        match self {
            Guide::Varifish(network) => First::Varifish(network.refresh_board(board)),
            #[cfg(feature = "antichess")]
            Guide::Fairy(network) => First::Fairy(network.refresh_board(board)),
        }
    }

    /// The first layer of `child`, a board after a move from `parent`, from
    /// `parent`'s, into `out`, a first layer of the same network: varifish's
    /// keeps its board in its first layer.
    #[cfg_attr(not(feature = "antichess"), allow(unused_variables))]
    fn update(
        &self,
        acc: &First,
        parent: &shakmaty::Board,
        child: &shakmaty::Board,
        out: &mut First,
    ) {
        match (self, acc, out) {
            (Guide::Varifish(network), First::Varifish(acc), First::Varifish(out)) => {
                network.update_into(acc, child, out);
            }
            #[cfg(feature = "antichess")]
            (Guide::Fairy(network), First::Fairy(acc), First::Fairy(out)) => {
                network.update_into(acc, parent, child, out);
            }
            #[cfg(feature = "antichess")]
            (Guide::Fairy(network), First::Fairy(acc), out) => {
                *out = First::Fairy(network.update_board(acc, parent, child));
            }
            #[cfg(feature = "antichess")]
            _ => unreachable!("a first layer of the network's own"),
        }
    }

    /// The evaluation of a position from its first layer, for the side to
    /// move.
    fn evaluate(&self, first: &First, pos: &Position<Anti>) -> i32 {
        match (self, first) {
            (Guide::Varifish(network), First::Varifish(first)) => {
                network.evaluate_for(first, pos.turn())
            }
            #[cfg(feature = "antichess")]
            (Guide::Fairy(network), First::Fairy(first)) => {
                network.evaluate_for(first, pos.pieces() as usize, pos.turn())
            }
            #[cfg(feature = "antichess")]
            _ => unreachable!("a first layer of the network's own"),
        }
    }
}

/// What each thread of a search keeps.
pub struct State<'a> {
    shared: Shared<'a>,
    /// With a network, the first layer of each position on the line from the
    /// root, as far as they have `guide_from` attacker moves left or more:
    /// the first `depth`, each kept in place for the next position at its
    /// depth.
    frames: Vec<Frame>,
    depth: usize,
    /// The first layers of the positions rated last, by key: the search
    /// often expands a position soon after rating it, and its first layer
    /// is then this one.
    rated: Vec<(u64, Frame)>,
    /// The network's recent evaluations by position: a position is often
    /// met again before it is expanded. Zero stands for an empty slot, so a
    /// position keyed zero is never remembered.
    evaluations: Vec<(u64, i32)>,
    /// The tables' latest answers by position, likewise.
    answers: Vec<(u64, Option<Entry>)>,
    /// The positions the tables have settled, over every search and thread.
    pub hits: u64,
    /// Positions expanded by their count of pieces, likewise.
    pub by_pieces: [u64; 33],
}

impl<'a> State<'a> {
    /// Guides later searches by an Antichess network.
    pub fn set_network(&mut self, network: &'a Guide) {
        self.shared.network = Some(network);
        self.allocate();
    }

    /// Settles later searches' positions of four pieces or fewer from
    /// tolius's tables where they can (`settle`).
    pub fn set_tablebases(&mut self, tables: Tablebases) {
        self.shared.tablebases = Some(tables);
        self.allocate();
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

    /// The memory of evaluations and answers, for a network and tables.
    fn allocate(&mut self) {
        if self.shared.network.is_some() && self.evaluations.is_empty() {
            self.evaluations = vec![(0, 0); EVALUATIONS];
        }
        if self.shared.tablebases.is_some() && self.answers.is_empty() {
            self.answers = vec![(0, None); ANSWERS];
        }
    }

    /// With a network, the first layer of a position the search expands,
    /// where it has `guide_from` attacker moves left or more, or is the
    /// root: from its parent's, which then has one too. Whether its children
    /// are to be rated: where it has that many moves left. Kept out of the
    /// search's own code, as `aided` is: compiled into it, they cost a
    /// search without a network or tables 2% of its time on an M2.
    #[inline(never)]
    fn guide(
        &mut self,
        network: &Guide,
        pos: &Position<Anti>,
        level: usize,
        remaining: u32,
    ) -> bool {
        let guided = remaining >= self.shared.guide_from;
        self.depth = self.depth.min(level);
        let board = pos.board();
        if level == 0 {
            let frame = Frame {
                acc: network.refresh(&board),
                board,
            };
            match self.frames.first_mut() {
                Some(first) => *first = frame,
                None => self.frames.push(frame),
            }
        } else if self.depth == level && guided {
            if self.frames.len() == level {
                let acc = self.frames[level - 1].acc.clone();
                self.frames.push(Frame {
                    acc,
                    board: board.clone(),
                });
            }
            let (parents, frames) = self.frames.split_at_mut(level);
            let (parent, frame) = (&parents[level - 1], &mut frames[0]);
            let key = pos.key();
            match self.rated.get(key as usize & (RATED - 1)) {
                Some((kept, rated)) if *kept == key && key != 0 && rated.board == board => {
                    frame.acc.clone_from(&rated.acc);
                }
                _ => network.update(&parent.acc, &parent.board, &board, &mut frame.acc),
            }
            frame.board = board;
        } else {
            return false;
        }
        self.depth = level + 1;
        guided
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
                let at = start.hash as usize & (EVALUATIONS - 1);
                let slot = self.evaluations[at];
                let value = if slot.0 != start.hash || start.hash == 0 {
                    let frame = &self.frames[start.level];
                    if self.rated.is_empty() {
                        self.rated = vec![(0, frame.clone()); RATED];
                    }
                    // Into the slot the position is remembered by, in place.
                    let kept = &mut self.rated[start.hash as usize & (RATED - 1)];
                    let board = after.board();
                    network.update(&frame.acc, &frame.board, &board, &mut kept.1.acc);
                    let value = network.evaluate(&kept.1.acc, after);
                    kept.0 = start.hash;
                    kept.1.board = board;
                    self.evaluations[at] = (start.hash, value);
                    value
                } else {
                    slot.1
                };
                guided_numbers(start.numbers, value, network.spread())
            }
            _ => start.numbers,
        };
        Started::Open(numbers)
    }

    /// What the tables say of a position, by its key, as remembered.
    fn probe(&mut self, tables: Tablebases, pos: &Position<Anti>, key: u64) -> Option<Entry> {
        let slot = &mut self.answers[key as usize & (ANSWERS - 1)];
        if slot.0 == key && key != 0 {
            return slot.1;
        }
        let entry = pos.to_antichess().and_then(|pos| tables.probe(&pos));
        *slot = (key, entry);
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

impl Aid<variant::AntichessLayer> for Aids {
    type Shared<'a> = Shared<'a>;
    type State<'a> = State<'a>;
    /// The tables' answers by position, through one proof's writing.
    type Memo = HashMap<u64, Option<Entry>>;
    const STARTS: bool = true;

    fn state(shared: Self::Shared<'_>) -> Self::State<'_> {
        let mut state = State {
            shared,
            frames: Vec::new(),
            depth: 0,
            rated: Vec::new(),
            evaluations: Vec::new(),
            answers: Vec::new(),
            hits: 0,
            by_pieces: [0; 33],
        };
        state.allocate();
        state
    }

    fn shared<'a>(state: &Self::State<'a>) -> Self::Shared<'a> {
        state.shared
    }

    /// Counts the position by its pieces and, with a network, computes its
    /// first layer (`guide`).
    #[inline]
    fn expands(state: &mut State<'_>, pos: &Position<Anti>, level: usize, remaining: u32) -> bool {
        state.by_pieces[pos.pieces() as usize] += 1;
        match state.shared.network {
            Some(network) => state.guide(network, pos, level, remaining),
            None => false,
        }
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
        let slot = state
            .answers
            .get(key as usize & (ANSWERS - 1))
            .filter(|slot| slot.0 == key && key != 0);
        let entry = match slot {
            Some(slot) => slot.1,
            None => pos.to_antichess().and_then(|pos| tables.probe(&pos)),
        }?;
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
/// to move, by a network of this spread (`GUIDE_DISPROOF`).
pub(crate) fn guided_numbers(numbers: Numbers, evaluation: i32, spread: f32) -> Numbers {
    let step = 2.0 / (1.0 + (-(evaluation as f32) / spread).exp());
    let times =
        |number: u32, factor: f32| ((number as f32 * factor).round() as u32).min(INFINITY - 1);
    Numbers {
        proof: times(numbers.proof, 1.0 + GUIDE_PROOF * (2.0 - step)),
        disproof: times(numbers.disproof, 1.0 + GUIDE_DISPROOF * step),
    }
}
