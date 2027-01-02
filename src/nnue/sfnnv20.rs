//! varifish's networks, read whole: Stockfish's design, SFNNv20, under each
//! game's rules. Three sets of inputs feed the first layer's
//! values: K32H3's piece-square inputs (each piece by its square and the
//! perspective's king square, the board mirrored so that the king is on
//! files e to h, in one of three blocks by the heavy pieces on the board),
//! FullThreats (each piece attacking another, by the types, colors and
//! squares of both) and PP_3Wide (each pair of pawns on the same or adjacent
//! files). Pairs of the clipped values are multiplied into the outputs, the
//! side to move's half first, which layer stacks of 1024 → 32 → 32 → 1
//! read: one of 192 by the pieces, the queens, the pawns' halves of the board
//! and the officers, of which a file stores those its table says.
//!
//! Each side has 1024 values, 512 outputs, which the dense layers and
//! Atomic's provability model read. The game is a parameter of the reader
//! (`Inputs`): chess's networks are Atomic's design under chess's rules, and
//! Three-check's and Crazyhouse's add to it what their positions hold beyond
//! the board, the checks left and the pieces held, as vectors added to each
//! side's values and as layer stacks of their own.
//!
//! A position's first layer is kept in two parts, which the transform adds:
//! the piece-square sums, which a move of the side's own king or a change of
//! its block starts again from a cache, and the threats' and pairs' sums,
//! which follow from the parent's unless the king crosses the middle of the
//! board. The threats a move changes come from each square's row of attacked
//! squares: only the rows of the changed squares and of the pieces that
//! attacked them are worked out again.
//!
//! A translation into Rust, modified for provari in 2026, of the evaluation
//! of varifish (<https://github.com/aiorla/varifish>), whose networks are
//! Stockfish's design: Stockfish, a UCI chess playing engine derived from
//! Glaurung 2.1, Copyright (C) 2004-2026 The Stockfish developers (see
//! Stockfish's AUTHORS file), under the GNU General Public License, version
//! 3 or later.

use std::fs;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::path::Path;

use shakmaty::{Bitboard, Color, Role, Square, attacks};

use super::layer::Transformed;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use super::layer::{SET_BITS, SET_COUNTS};
use crate::board::Atom;
use crate::chess::position::{Crazy, Kind, Position, Standard, ThreeChecks};

/// The version varifish's files start with.
pub(crate) const VERSION: u32 = 0x6A44_8AFA;
/// The version provari's pruned files start with, Antichess's: "PRV2" read
/// backwards.
pub(crate) const PRUNED: u32 = 0x5052_5632;
/// The first layer's values a side in varifish's networks.
const HALF: usize = 1024;
/// The dense layers' inputs, both sides' 512 places, as `Transformed` holds
/// them; a pruned network's outputs fill the first of each side's.
const INPUTS: usize = 1024;
/// The threat inputs, then the pawn pairs', whose rows follow theirs.
const THREATS: usize = 59_808;
const PAIRS: usize = 96 * 95 / 2;
/// The piece-square inputs of a block: 32 king buckets of 11 planes.
const BLOCK: usize = 32 * 11 * 64;
const BLOCKS: usize = 3;
/// The layer stacks a position of chess chooses among, and the most of any
/// game.
const STACKS: usize = 192;
const FC0: usize = 32;
const FC1: usize = 32;
/// The inputs of the last dense layer: both activations of both layers
/// before it.
const LAST: usize = 2 * FC0 + 2 * FC1;
/// The most squares a move changes: a capture's two and the eight beside it.
const MOVED: usize = 10;
/// The most rows a list holds: 8 threats from each of 64 squares, or every
/// threat of a board with every pair of its pawns.
const LISTED: usize = 640;
const WEIGHT_SCALE_BITS: u32 = 6;
/// The chunks of four of the first layer's outputs.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    target_feature = "simd128"
))]
const CHUNKS: usize = INPUTS / 4;

/// `change_rows` with a processor's vectors, for rows of `$half` weights:
/// `$registers` registers of `$lanes` values at a time, every row applied to
/// them before they are stored, so that the values are read and written once
/// however many rows change. `$widen` reads `$lanes` weights as values. Every
/// row must lie inside `$weights`.
#[cfg(any(target_arch = "x86_64", target_feature = "simd128"))]
macro_rules! change_rows_in_tiles {
    (
        $half:expr, $lanes:expr, $registers:expr, $load:ident, $store:ident, $add:ident,
        $sub:ident, $widen:ident, $weights:expr, $from:expr, $to:expr, $removed:expr, $added:expr
    ) => {{
        const LANES: usize = $lanes;
        const REGISTERS: usize = $registers;
        const { assert!($half.is_multiple_of(LANES * REGISTERS)) };
        let (weights, from, to) = (
            $weights.as_ptr(),
            $from.as_ptr(),
            $to.as_mut_ptr().cast::<i16>(),
        );
        for tile in (0..$half).step_by(LANES * REGISTERS) {
            let mut sums = [$load(from.add(tile).cast()); REGISTERS];
            for (register, sum) in sums.iter_mut().enumerate().skip(1) {
                *sum = $load(from.add(tile + register * LANES).cast());
            }
            for &row in $removed {
                let row = weights.add(row as usize * $half + tile);
                for (register, sum) in sums.iter_mut().enumerate() {
                    *sum = $sub(*sum, $widen(row.add(register * LANES)));
                }
            }
            for &row in $added {
                let row = weights.add(row as usize * $half + tile);
                for (register, sum) in sums.iter_mut().enumerate() {
                    *sum = $add(*sum, $widen(row.add(register * LANES)));
                }
            }
            for (register, sum) in sums.iter().enumerate() {
                $store(to.add(tile + register * LANES).cast(), *sum);
            }
        }
    }};
}

/// A game whose networks varifish trains in this design, with what sets
/// them apart from chess's: a network reads the positions of its own game.
pub trait Inputs: Evaluated<Net = Self> {
    /// The word the hashes of its files carry, so that no game's network
    /// reads as another's: none in chess's.
    const WORD: u32;
    /// The game, as an error names its networks.
    const NAME: &'static str;
    /// The vectors a file of the game carries after its first layer's rows,
    /// which a position adds to each side's values by what it holds beyond
    /// its board (`vectors`): none in chess's. A game with vectors chooses
    /// among layer stacks of its own (`stack`).
    const VECTORS: usize = 0;
    /// The layer stacks a position chooses among.
    const STACKS: usize = STACKS;
    /// The factor, a numerator and a denominator, that brings the network's
    /// values to the units its search counts in: none where those are
    /// varifish's.
    const UNITS: (i64, i64) = (1, 1);

    /// The layer stack of a position with `us` to move, among the game's
    /// own: by the pieces on its board, by which sides have a queen there,
    /// the side to move's first, and by what it holds beyond the board.
    fn stack(_pieces: usize, _queens: [bool; 2], _more: &Self::More, _us: Color) -> usize {
        unreachable!("chess's layer stacks are chosen by the board alone")
    }

    /// Gives `add` each vector that a position holding `more` adds to
    /// `side`'s values.
    fn vectors(_more: &Self::More, _side: Color, _add: impl FnMut(usize)) {}
}

/// Maps a board `Kind` to the varifish network `Inputs` that evaluates it:
/// Chess960 shares `Standard`'s network without duplicating weights or
/// monomorphizations.
pub trait Evaluated: Kind {
    type Net: Inputs;

    fn net_more(more: &Self::More) -> &<Self::Net as Kind>::More;
}

impl Inputs for Standard {
    const WORD: u32 = 0;
    const NAME: &'static str = "chess";
}

impl Evaluated for Standard {
    type Net = Standard;

    #[inline(always)]
    fn net_more(more: &()) -> &() {
        more
    }
}

/// Chess960 shares standard chess's network (`Network<Standard>`).
impl Evaluated for crate::chess::position::Chess960 {
    type Net = Standard;

    #[inline(always)]
    fn net_more(_: &Self::More) -> &() {
        &()
    }
}

/// "Atom".
impl Inputs for Atom {
    const WORD: u32 = 0x4174_6F6D;
    const NAME: &'static str = "Atomic";
    /// The search's thresholds and the provability model count 208 to a
    /// pawn, as Atomic-Stockfish's run3b does. On 1,806 positions varifish's
    /// network gives 4/3 of the values that they were set with.
    const UNITS: (i64, i64) = (3, 4);
}

impl Evaluated for Atom {
    type Net = Atom;

    #[inline(always)]
    fn net_more(more: &Self::More) -> &Self::More {
        more
    }
}

/// "3Chk". A vector for each of the nine pairs of checks the two sides have
/// left to give, and 144 layer stacks: by the pieces, eight to a band, by the
/// queens, and by the checks left.
impl Inputs for ThreeChecks {
    const WORD: u32 = 0x3343_686B;
    const NAME: &'static str = "Three-check";
    const VECTORS: usize = 9;
    const STACKS: usize = 4 * 4 * 9;

    fn stack(pieces: usize, queens: [bool; 2], more: &[u8; 2], us: Color) -> usize {
        (band(pieces) * 4 + both(queens)) * 9 + checks_left(more, us)
    }

    fn vectors(more: &[u8; 2], side: Color, mut add: impl FnMut(usize)) {
        add(checks_left(more, side));
    }
}

impl Evaluated for ThreeChecks {
    type Net = ThreeChecks;

    #[inline(always)]
    fn net_more(more: &[u8; 2]) -> &[u8; 2] {
        more
    }
}

/// One of nine by the checks `side` has left to give, three, two or one,
/// and the other side's. A position where a side has none left has ended.
fn checks_left(more: &[u8; 2], side: Color) -> usize {
    let left = |color: Color| usize::from(more[color as usize]).clamp(1, 3) - 1;
    left(side) * 3 + left(!side)
}

/// Four bands of eight pieces. Composed positions with extra material use the last.
fn band(pieces: usize) -> usize {
    (pieces.clamp(1, 32) - 1) / 8
}

/// One of four by which sides have a queen, the side to move's first.
fn both(queens: [bool; 2]) -> usize {
    2 * usize::from(queens[0]) + usize::from(queens[1])
}

/// "ZhNN". A vector for each piece a side holds, 22 for the side's own hand
/// and 22 for the other's: the first eight pawns, four knights, four bishops,
/// four rooks and two queens. And 144 layer stacks: by the pieces on the
/// board, by the queens, on the board or held, and by how many pieces each
/// side holds, none, one or two, or more.
impl Inputs for Crazy {
    const WORD: u32 = 0x5A68_4E4E;
    const NAME: &'static str = "Crazyhouse";
    const VECTORS: usize = 2 * HELD;
    const STACKS: usize = 4 * 4 * 9;

    fn stack(pieces: usize, queens: [bool; 2], more: &Self::More, us: Color) -> usize {
        let held = |color: Color| Crazy::hand(more, color).expect("Crazyhouse has hands");
        let (ours, theirs) = (held(us), held(!us));
        let queens = [queens[0] || ours[QUEEN] > 0, queens[1] || theirs[QUEEN] > 0];
        let many = |held: [u8; 7]| match held[PAWN..=QUEEN].iter().map(|&n| u32::from(n)).sum() {
            0u32 => 0,
            1..=2 => 1,
            _ => 2,
        };
        (band(pieces) * 4 + both(queens)) * 9 + many(ours) * 3 + many(theirs)
    }

    fn vectors(more: &Self::More, side: Color, mut add: impl FnMut(usize)) {
        for (hand, color) in [side, !side].into_iter().enumerate() {
            let held = Crazy::hand(more, color).expect("Crazyhouse has hands");
            for (role, (first, most)) in (PAWN..=QUEEN).zip(HELD_VECTORS) {
                for piece in 0..usize::from(held[role]).min(most) {
                    add(hand * HELD + first + piece);
                }
            }
        }
    }
}

impl Evaluated for Crazy {
    type Net = Crazy;

    #[inline(always)]
    fn net_more(more: &Self::More) -> &Self::More {
        more
    }
}

/// The vectors of a hand in Crazyhouse's networks, and for each role from
/// the pawn to the queen its first and how many pieces held have one.
const HELD: usize = 22;
const HELD_VECTORS: [(usize, usize); 5] = [(0, 8), (8, 4), (12, 4), (16, 4), (20, 2)];

const TABLE_HASH: u32 = 0x5A7A_B1E5;
/// The hash of the inputs: FullThreats', PP_3Wide's and K32H3's, for a
/// first layer of `half` values a side, with a game's `word`.
const fn transformer_hash(half: usize, word: u32) -> u32 {
    let mut hash = 0x2C41_EAEAu32;
    hash = hash.rotate_left(1) ^ 0x5C80_FA69;
    hash = hash.rotate_left(1) ^ 0xAB00_5CEF;
    hash ^ word ^ (2 * half as u32)
}

/// The hash of a game's vectors.
const fn vectors_hash<K: Inputs>() -> u32 {
    K::WORD ^ (K::VECTORS * HALF) as u32
}

/// The hash the layer stacks' architecture writes into the file, for a
/// first layer of `half` values a side.
const fn stack_hash(half: usize) -> u32 {
    const fn affine(previous: u32, outputs: u32) -> u32 {
        (0xCC03_DAE4u32.wrapping_add(outputs) ^ (previous >> 1)) ^ (previous << 31)
    }
    const fn relu(previous: u32) -> u32 {
        0x538D_24C7u32.wrapping_add(previous)
    }
    let hash = 0xEC42_E90Du32 ^ (2 * half as u32);
    let hash = relu(affine(hash, FC0 as u32));
    let hash = relu(affine(hash, FC1 as u32));
    affine(hash, 1)
}

const WHITE: usize = Color::White as usize;
const PAWN: usize = Role::Pawn as usize;
const KNIGHT: usize = Role::Knight as usize;
const BISHOP: usize = Role::Bishop as usize;
const ROOK: usize = Role::Rook as usize;
const QUEEN: usize = Role::Queen as usize;
const KING: usize = Role::King as usize;

/// What turns a square into the one a side's inputs see: Black's board is
/// flipped, and a board whose king is on files a to d is mirrored.
const fn orientation(side: usize, king: usize) -> usize {
    (if king & 7 < 4 { 7 } else { 0 }) ^ (if side == WHITE { 0 } else { 56 })
}

/// For each side, square of its king and piece code, what a square is xored
/// with to give the piece's input in its block: the orientation in the low
/// six bits, above them the king's bucket and the piece's plane, the side's
/// own pieces of a role, then the other side's, and both kings in the last.
static PIECE_SQUARES: [[[u16; 16]; 64]; 2] = {
    let mut table = [[[0; 16]; 64]; 2];
    let mut side = 0;
    while side < 2 {
        let mut king = 0;
        while king < 64 {
            let seen = king ^ (if side == WHITE { 0 } else { 56 });
            let (rank, file) = (seen >> 3, seen & 7);
            let bucket = (7 - rank) * 4 + if file < 4 { file } else { 7 - file };
            let mut code = 0;
            while code < 16 {
                let (role, white) = (code & 7, code & 8 != 0);
                if role >= PAWN && role <= KING {
                    let plane = if role == KING {
                        10
                    } else {
                        2 * (role - 1) + (white != (side == WHITE)) as usize
                    };
                    table[side][king][code] =
                        ((bucket * 11 + plane) * 64 + orientation(side, king)) as u16;
                }
                code += 1;
            }
            king += 1;
        }
        side += 1;
    }
    table
};

/// A piece's attacks on an empty board, a pawn's by its color.
const fn reach(role: usize, white: bool, square: usize) -> u64 {
    let square = Square::new(square as u32);
    let color = if white { Color::White } else { Color::Black };
    match role {
        PAWN => attacks::pawn_attacks(color, square).0,
        KNIGHT => attacks::knight_attacks(square).0,
        BISHOP => attacks::bishop_attacks(square, Bitboard(0)).0,
        ROOK => attacks::rook_attacks(square, Bitboard(0)).0,
        QUEEN => attacks::queen_attacks(square, Bitboard(0)).0,
        _ => attacks::king_attacks(square).0,
    }
}

/// A threat's input is the sum of two numbers these tables hold.
struct ThreatTables {
    /// By the attacker's code times 16 plus the attacked piece's, as White
    /// sees them, and by whether the attacker's square is below the attacked
    /// one's: where the pair's inputs start, or THREATS and beyond for a
    /// pair without inputs. Pieces of one type attack each other alike, so
    /// only the attack from the higher square has an input.
    pairs: [[u32; 2]; 256],
    /// By the attacker's role and both squares, oriented: how many attacks
    /// its role makes from the squares before its own, then from its own on
    /// the squares below the attacked one. A pawn's attacks are Black's
    /// where the attacked square is below its own, else White's.
    squares: [[[u16; 64]; 64]; 7],
}

static THREAT_TABLES: ThreatTables = {
    // The place of each attacked role among an attacker's targets, or -1
    // where there is no input: a pawn's are knights and rooks (pawn pairs
    // have their own inputs), and no piece's are kings.
    const TARGETS: [[i32; 6]; 6] = [
        [-1, 0, -1, 1, -1, -1],
        [0, 1, 2, 3, 4, -1],
        [0, 1, 2, 3, -1, -1],
        [0, 1, 2, 3, -1, -1],
        [0, 1, 2, 3, 4, -1],
        [-1, -1, -1, -1, -1, -1],
    ];
    const TARGET_COUNTS: [i32; 7] = [0, 4, 10, 8, 8, 10, 0];
    let mut tables = ThreatTables {
        pairs: [[THREATS as u32; 2]; 256],
        squares: [[[0; 64]; 64]; 7],
    };
    let mut attacks_of = [0i32; 7];
    let mut role = PAWN;
    while role <= KING {
        let mut offset = 0u32;
        let mut from = 0;
        while from < 64 {
            let mut to = 0;
            while to < 64 {
                let reached = reach(role, to >= from, from);
                tables.squares[role][from][to] =
                    (offset + (((1u64 << to) - 1) & reached).count_ones()) as u16;
                to += 1;
            }
            if role != PAWN || (from >= 8 && from < 56) {
                offset += reach(role, true, from).count_ones();
            }
            from += 1;
        }
        attacks_of[role] = offset as i32;
        role += 1;
    }
    let mut start = 0i32;
    // White's pieces by role, then Black's, as the engine numbers them.
    let mut attacker = 0;
    while attacker < 12 {
        let (attacker_white, attacker_role) = (attacker < 6, attacker % 6 + 1);
        let count = TARGET_COUNTS[attacker_role];
        let mut attacked = 0;
        while attacked < 12 {
            let (attacked_white, attacked_role) = (attacked < 6, attacked % 6 + 1);
            let place = TARGETS[attacker_role - 1][attacked_role - 1];
            if place >= 0 {
                let enemy = attacker_white != attacked_white;
                let twin = attacker_role == attacked_role && (enemy || attacker_role != PAWN);
                let color = if attacked_white { 0 } else { count / 2 };
                let input = (start + (color + place) * attacks_of[attacker_role]) as u32;
                let pair = (attacker_role | if attacker_white { 8 } else { 0 }) << 4
                    | (attacked_role | if attacked_white { 8 } else { 0 });
                tables.pairs[pair][0] = input;
                if !twin {
                    tables.pairs[pair][1] = input;
                }
            }
            attacked += 1;
        }
        start += count * attacks_of[attacker_role];
        attacker += 1;
    }
    assert!(start as usize == THREATS);
    tables
};

/// The squares that can hold a pawn making a pair with a pawn on each
/// square: its file and the ones beside it, on ranks 2 to 7, without the
/// square itself.
static PAIRED: [u64; 64] = {
    let mut table = [0; 64];
    let mut square = 0;
    while square < 64 {
        let file = square & 7;
        let mut files = 0x0101_0101_0101_0101u64 << file;
        if file > 0 {
            files |= files >> 1;
        }
        if file < 7 {
            files |= (0x0101_0101_0101_0101u64 << file) << 1;
        }
        table[square] = files & 0x00ff_ffff_ffff_ff00 & !(1 << square);
        square += 1;
    }
    table
};

/// The squares set in a bitboard, from the lowest.
pub(crate) fn squares(mut bits: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        (bits != 0).then(|| {
            let square = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            square
        })
    })
}

/// A threat's input for a side whose orientation is `orient`: THREATS or
/// more where the threat has none.
fn threat(side: usize, orient: usize, attacker: u8, from: usize, to: usize, attacked: u8) -> u32 {
    // Black sees both pieces with their colors swapped.
    let swap = if side == WHITE { 0 } else { 0x88 };
    let pair = (usize::from(attacker) << 4 | usize::from(attacked)) ^ swap;
    let (from, to) = (from ^ orient, to ^ orient);
    THREAT_TABLES.pairs[pair][usize::from(from < to)]
        + u32::from(THREAT_TABLES.squares[usize::from(attacker & 7)][from][to])
}

/// The rows of the pairs that the pawns `updated` make among the pawns
/// `white` and `black`, each pair once, for a side whose orientation is
/// `orient`, the pairs' rows from `base` on: after chess's threats, or a
/// game's own (Antichess's).
pub(crate) fn pairs(
    side: usize,
    orient: usize,
    updated: u64,
    white: u64,
    black: u64,
    base: usize,
    rows: &mut List,
) {
    // A pawn's number: its square from a2, the other side's pawns after
    // the side's own.
    let id = |square: usize, is_white: bool| {
        let theirs = usize::from(is_white != (side == WHITE));
        (48 * theirs + (square ^ orient)).wrapping_sub(8)
    };
    let unchanged = (white | black) & !updated;
    let mut left = updated;
    while left != 0 {
        let pawn = left.trailing_zeros() as usize;
        left &= left - 1;
        let first = id(pawn, white >> pawn & 1 != 0);
        for partner in squares(PAIRED[pawn] & (unchanged | left)) {
            let second = id(partner, white >> partner & 1 != 0);
            let (low, high) = (first.min(second), first.max(second));
            let row = base + (high.wrapping_mul(high.wrapping_sub(1)) / 2).wrapping_add(low);
            // Pawns on the first or last rank, which no position holds,
            // would fall outside.
            rows.push_if(row as u32, row < base + PAIRS);
        }
    }
}

/// Rows of weights to take away or to add: up to LISTED, unwritten beyond
/// its length.
pub(crate) struct List {
    rows: [MaybeUninit<u32>; LISTED],
    len: usize,
}

impl List {
    /// An empty list. Only its length is written: built as a value, the
    /// whole list would be filled with zeros.
    #[inline(always)]
    pub(crate) fn new() -> List {
        let mut list = MaybeUninit::<List>::uninit();
        // SAFETY: the length is written, and the rows need no value.
        unsafe {
            (&raw mut (*list.as_mut_ptr()).len).write(0);
            list.assume_init()
        }
    }

    /// Adds a row if `keep`, without a branch on it.
    #[inline(always)]
    pub(crate) fn push_if(&mut self, row: u32, keep: bool) {
        self.rows[self.len].write(row);
        self.len += usize::from(keep);
    }

    pub(crate) fn as_slice(&self) -> &[u32] {
        // SAFETY: the first `len` rows are written, and a written
        // MaybeUninit<u32> is a u32.
        unsafe { std::slice::from_raw_parts(self.rows.as_ptr().cast(), self.len) }
    }
}

/// The pieces a first layer was computed from: by square, as codes (0 for
/// none, else the role plus 8 for white), and as bitboards by role and of
/// White's.
#[derive(Clone)]
struct Board {
    squares: [u8; 64],
    roles: [u64; 7],
    white: u64,
}

impl Board {
    fn of<K: Kind>(pos: &Position<K>) -> Board {
        let mut roles = [0; 7];
        for role in Role::ALL {
            roles[role as usize] = pos.by_role(role).0;
        }
        Board {
            squares: *pos.squares(),
            roles,
            white: pos.by_color(Color::White).0,
        }
    }

    fn occupied(&self) -> u64 {
        self.roles[PAWN]
            | self.roles[KNIGHT]
            | self.roles[BISHOP]
            | self.roles[ROOK]
            | self.roles[QUEEN]
            | self.roles[KING]
    }

    fn of_side(&self, side: usize) -> u64 {
        if side == WHITE {
            self.white
        } else {
            self.occupied() & !self.white
        }
    }

    /// A side's king's square, or a1 without a king: such positions have
    /// ended, and the engine never evaluates them.
    fn king(&self, side: usize) -> usize {
        (self.roles[KING] & self.of_side(side)).trailing_zeros() as usize & 63
    }

    /// The block of a side's piece-square inputs: 2 if the other side has a
    /// queen, else 1 if the board holds a rook or a queen, else 0.
    fn block(&self, side: usize) -> usize {
        if self.roles[QUEEN] & self.of_side(side ^ 1) != 0 {
            2
        } else {
            usize::from(self.roles[ROOK] | self.roles[QUEEN] != 0)
        }
    }

    /// White's pawns, and Black's.
    fn pawns(&self) -> (u64, u64) {
        let pawns = self.roles[PAWN];
        (pawns & self.white, pawns & !self.white)
    }

    /// The squares that each square's piece threatens.
    fn rows(&self) -> [u64; 64] {
        let occupied = Bitboard(self.occupied());
        let [_, pawns, knights, bishops, rooks, ..] = self.roles;
        let lesser = pawns | knights | bishops | rooks;
        std::array::from_fn(|square| self.row_with(square, occupied, lesser))
    }

    /// The rows of a side's threats and pawn pairs, given the squares that each
    /// piece threatens.
    fn threats(&self, side: usize, rows: &[u64; 64], out: &mut List) {
        let orient = orientation(side, self.king(side));
        for from in squares(self.occupied()) {
            for to in squares(rows[from]) {
                let (attacker, attacked) = (self.squares[from], self.squares[to]);
                let row = threat(side, orient, attacker, from, to, attacked);
                out.push_if(row, (row as usize) < THREATS);
            }
        }
        let (white, black) = self.pawns();
        pairs(side, orient, white | black, white, black, THREATS, out);
    }

    /// The squares a square's piece threatens, using precomputed `occupied` and
    /// `lesser` (`pawn | knight | bishop | rook`) bitboards.
    #[inline(always)]
    fn row_with(&self, square: usize, occupied: Bitboard, lesser: u64) -> u64 {
        let code = self.squares[square];
        let at = Square::new(square as u32);
        match usize::from(code & 7) {
            PAWN => {
                let color = Color::from_white(code & 8 != 0);
                attacks::pawn_attacks(color, at).0 & (self.roles[KNIGHT] | self.roles[ROOK])
            }
            KNIGHT => attacks::knight_attacks(at).0 & (lesser | self.roles[QUEEN]),
            BISHOP => attacks::bishop_attacks(at, occupied).0 & lesser,
            ROOK => attacks::rook_attacks(at, occupied).0 & lesser,
            QUEEN => attacks::queen_attacks(at, occupied).0 & (lesser | self.roles[QUEEN]),
            _ => 0,
        }
    }

    /// The pieces attacking any of `targets`, pieces or not, but the kings.
    /// Within `follow`, its one caller in a search: with a network of each
    /// game the compiler made it a call, which cost Atomic's guided searches
    /// 0.07% more instructions.
    #[inline(always)]
    fn attackers(&self, targets: u64) -> u64 {
        let occupied = Bitboard(self.occupied());
        let (white_pawns, black_pawns) = self.pawns();
        let knights = self.roles[KNIGHT];
        let diagonal = self.roles[BISHOP] | self.roles[QUEEN];
        let straight = self.roles[ROOK] | self.roles[QUEEN];
        let mut attackers = 0;
        for target in squares(targets) {
            let at = Square::new(target as u32);
            if knights != 0 {
                attackers |= attacks::knight_attacks(at).0 & knights;
            }
            if black_pawns != 0 {
                attackers |= attacks::pawn_attacks(Color::White, at).0 & black_pawns;
            }
            if white_pawns != 0 {
                attackers |= attacks::pawn_attacks(Color::Black, at).0 & white_pawns;
            }
            if diagonal != 0 {
                attackers |= attacks::bishop_attacks(at, occupied).0 & diagonal;
            }
            if straight != 0 {
                attackers |= attacks::rook_attacks(at, occupied).0 & straight;
            }
        }
        attackers
    }

    /// The layer stack of a position with `us` to move, among the 192: by
    /// its number of pieces, by which sides have a queen, by whether its
    /// pawns stand on both halves of the board, one or none, and by whether
    /// a side has two officers, pieces other than pawns and kings.
    fn stack(&self, us: usize) -> usize {
        let occupied = self.occupied();
        let pieces = (occupied.count_ones() as usize).clamp(1, 32);
        let queens = |side: usize| usize::from(self.roles[QUEEN] & self.of_side(side) != 0);
        const QUEEN_SIDE: u64 = 0x0f0f_0f0f_0f0f_0f0f;
        let pawns = self.roles[PAWN];
        let layout = if pawns == 0 {
            2
        } else if pawns & QUEEN_SIDE != 0 && pawns & !QUEEN_SIDE != 0 {
            0
        } else {
            1
        };
        let officers = occupied & !(pawns | self.roles[KING]);
        let most = (officers & self.white)
            .count_ones()
            .max((officers & !self.white).count_ones());
        ((((pieces - 1) / 4 * 4 + 2 * queens(us) + queens(us ^ 1)) * 3) + layout) * 2
            + usize::from(most >= 2)
    }
}

/// A network file's bytes, read in order.
pub(crate) struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Reader<'a> {
        Reader { bytes }
    }

    /// Passes over `count` bytes.
    fn skip(&mut self, count: usize) -> Result<(), String> {
        self.bytes = self
            .bytes
            .get(count..)
            .ok_or("the network file ends early")?;
        Ok(())
    }

    /// Whether every byte was read.
    fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    fn take<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let (head, rest) = self
            .bytes
            .split_first_chunk::<N>()
            .ok_or("the network file ends early")?;
        self.bytes = rest;
        Ok(*head)
    }

    fn u32(&mut self) -> Result<u32, String> {
        self.take().map(u32::from_le_bytes)
    }

    fn i32(&mut self) -> Result<i32, String> {
        self.take().map(i32::from_le_bytes)
    }

    fn i8(&mut self) -> Result<i8, String> {
        self.take().map(i8::from_le_bytes)
    }

    /// `count` values of `N` bytes each, read at once.
    pub(crate) fn many<const N: usize, T>(
        &mut self,
        count: usize,
        read: fn([u8; N]) -> T,
    ) -> Result<Vec<T>, String> {
        let (head, rest) = self
            .bytes
            .split_at_checked(count * N)
            .ok_or("the network file ends early")?;
        self.bytes = rest;
        let (values, _) = head.as_chunks::<N>();
        Ok(values.iter().map(|&bytes| read(bytes)).collect())
    }
}

/// The squares whose codes differ between two boards, a bit each. A code is
/// below 16, so a byte of two codes' difference plus 127 has its high bit set
/// if they differ and carries nothing into the next byte: no branch depends
/// on which squares changed.
pub(crate) fn changed_squares(before: &[u8; 64], after: &[u8; 64]) -> u64 {
    let (before, _) = before.as_chunks::<8>();
    let (after, _) = after.as_chunks::<8>();
    let mut changed = 0;
    for (rank, (old, new)) in before.iter().zip(after).enumerate() {
        let differ = u64::from_le_bytes(*old) ^ u64::from_le_bytes(*new);
        let high = differ.wrapping_add(0x7f7f_7f7f_7f7f_7f7f) & 0x8080_8080_8080_8080;
        // The eight high bits, gathered into the top byte.
        let bits = (high >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56;
        changed |= bits << (8 * rank);
    }
    changed
}

/// A network of the game `K`: Atomic's, where none is named.
pub struct Network<K: Inputs = Atom> {
    game: PhantomData<fn(&Position<K>)>,
    biases: Box<[i16; HALF]>,
    /// The threats' rows, then the pawn pairs', `HALF` weights each.
    threats: Vec<i8>,
    /// The piece-square rows, block after block.
    piece_squares: Vec<i8>,
    stacks: Vec<Stack>,
    /// Which of the stored stacks each of the game's uses.
    stored: [u16; STACKS],
    /// The game's vectors (`Inputs::VECTORS`), `HALF` values each.
    vectors: Vec<i16>,
}

struct Stack {
    b0: [i32; FC0],
    /// The first dense layer's weights by chunk of the first layer: for each
    /// four inputs, the four weights of every output in turn.
    w0: Vec<i8>,
    b1: [i32; FC1],
    /// The second dense layer's weights, a row of 64 an output.
    w1: Vec<i8>,
    b2: i32,
    w2: [i8; LAST],
}

impl Stack {
    /// The dense layers' value of a first layer, in varifish's units.
    #[inline(always)]
    fn value(&self, transformed: &Transformed) -> i32 {
        let mut sums = self.b0;
        first_layer(&self.w0, transformed, &mut sums);
        Self::evaluation(later_layers(self, &sums))
    }

    #[inline(always)]
    fn evaluation(total: i32) -> i32 {
        // The layers count 128 * 64 * 2 to one, where the evaluation counts
        // 600 * 16; then its sixteenths.
        ((i64::from(total) * (600 * 16) / (128 * 64 * 2)) as i32) / 16
    }
}

/// Dense layers that take the place of the network's own in Atomic's
/// provability model: taught to foretell what a short search says of a
/// position, on the network's first layer as it is. There are two for each of
/// its layer stacks, the first for the attacker's positions, the second for
/// the defender's. They may have a second output, for the logarithm of the
/// proof number, which reads the same activations as the first.
pub struct Taught {
    stacks: Vec<Stack>,
    /// For each raw stack the place of its layers, or none where the
    /// network's own stay, as for positions too rare to teach any.
    stored: [Option<u16>; 2 * STACKS],
    /// Each stack's second output, a bias and its weights, if they have one.
    second: Vec<(i32, [i8; LAST])>,
}

impl Taught {
    /// Reads the layers that a model's file holds: one after another in
    /// `bytes`, each as a network's file has them, with their places by raw
    /// stack.
    pub fn new(stored: Vec<Option<u16>>, bytes: &[u8]) -> Result<Taught, String> {
        let mut file = Reader::new(bytes);
        let mut stacks = Vec::new();
        while !file.is_empty() {
            stacks.push(placed(read_stack(&mut file, INPUTS)?, INPUTS));
        }
        let stored: [Option<u16>; 2 * STACKS] = stored
            .try_into()
            .map_err(|_| "an unexpected number of layer stacks")?;
        let missing = |&place: &u16| usize::from(place) >= stacks.len();
        if stored.iter().flatten().any(missing) {
            return Err("a layer stack that the file lacks".into());
        }
        Ok(Taught {
            stacks,
            stored,
            second: Vec::new(),
        })
    }

    /// Gives every stack a second output: for each in turn its bias, in four
    /// bytes, and its weights, in one each.
    pub fn with_second(mut self, bytes: &[u8]) -> Result<Taught, String> {
        if self.stored.contains(&None) {
            return Err("a second output needs layers for every stack".into());
        }
        let mut file = Reader::new(bytes);
        for _ in &self.stacks {
            let bias = file.i32()?;
            let weights = file.many(LAST, i8::from_le_bytes)?;
            self.second
                .push((bias, weights.try_into().expect("a row of weights")));
        }
        if file.is_empty() {
            Ok(self)
        } else {
            Err("more second outputs than layer stacks".into())
        }
    }

    /// Which of the raw stacks, two for each of the network's, a position with
    /// `us` to move uses.
    #[inline(always)]
    pub fn stack(accumulator: &Accumulator, us: Color, defends: bool) -> usize {
        2 * accumulator.board.stack(us as usize) + usize::from(defends)
    }

    /// The value of a position for its side to move, `us`, which attacks or
    /// `defends`, in the game's units. The layers were taught on
    /// the first layer of `network`. In chess they predict the log proof
    /// number alongside the network's playing evaluation. Layers with a
    /// second output give both in one word, as a cache keeps them: `value_of`
    /// and `second_of` read it.
    #[inline(always)]
    pub fn output_for<K: Inputs>(
        &self,
        network: &Network<K>,
        transformed: &Transformed,
        accumulator: &Accumulator,
        us: Color,
        defends: bool,
    ) -> i32 {
        let units = |value: i32| {
            let (numerator, denominator) = K::UNITS;
            (i64::from(value) * numerator / denominator) as i32
        };
        let stack = Taught::stack(accumulator, us, defends);
        let Some(place) = self.stored[stack].map(usize::from) else {
            return units(network.value_of(stack / 2, transformed));
        };
        let layers = &self.stacks[place];
        let Some((bias, weights)) = self.second.get(place) else {
            return units(layers.value(transformed));
        };
        let mut sums = layers.b0;
        first_layer(&layers.w0, transformed, &mut sums);
        let (value, second) = read_outputs(layers, &sums, |inputs| {
            bias.wrapping_add(dot(weights, inputs))
        });
        let half = |number: i32| number.clamp(i16::MIN.into(), i16::MAX.into());
        // The layers count 128 * 64 * 2 to one.
        half(second / 16) << 16 | half(units(Stack::evaluation(value))) & 0xffff
    }

    /// The value in what `output_for` gives.
    #[inline(always)]
    pub fn value_of(&self, output: i32) -> i32 {
        if self.second.is_empty() {
            output
        } else {
            i32::from(output as i16)
        }
    }

    /// The second output in it, in 1024ths.
    #[inline(always)]
    pub fn second_of(output: i32) -> i16 {
        (output >> 16) as i16
    }

    /// The same, computed from scratch.
    pub fn evaluate<P: Evaluated>(
        &self,
        network: &Network<P::Net>,
        pos: &Position<P>,
        defends: bool,
    ) -> i32 {
        let mut accumulator = Accumulator::default();
        network.refresh(pos, &mut accumulator);
        let mut transformed = Transformed::default();
        network.transform_at(&accumulator, pos, &mut transformed);
        self.output_for(network, &transformed, &accumulator, pos.turn(), defends)
    }
}

/// The rows of a first layer: the threats', the pawn pairs' and the pieces', in
/// their order in a file, of `HALF` weights each.
pub const ROWS: usize = THREATS + PAIRS + BLOCKS * BLOCK;

/// The rows that each side's first layer sums for a board in chess or Atomic, for a
/// trainer, and the raw stack (`Taught::stack`) of its side to move as the
/// attacker.
pub fn inputs<K: Kind>(pos: &Position<K>, rows: &mut [Vec<u32>; 2]) -> usize {
    let board = Board::of(pos);
    let threatened = board.rows();
    for (side, rows) in rows.iter_mut().enumerate() {
        let mut list = List::new();
        board.threats(side, &threatened, &mut list);
        let (king, block) = (board.king(side), board.block(side));
        let start = (THREATS + PAIRS + block * BLOCK) as u32;
        for square in squares(board.occupied()) {
            let row = piece_square(side, king, square, board.squares[square]);
            list.push_if(start + row, true);
        }
        rows.clear();
        rows.extend_from_slice(list.as_slice());
    }
    2 * board.stack(pos.turn() as usize)
}

/// A side's first layer from its rows, for a trainer.
pub fn sum_rows(weights: &[i8], biases: &[i16; HALF], rows: &[u32], out: &mut [i16; HALF]) {
    assert!(
        rows.iter()
            .all(|&row| (row as usize) < weights.len() / HALF)
    );
    // SAFETY: every row lies inside `weights`.
    unsafe { change_rows(weights, biases, out, &[], rows) }
}

impl<K: Inputs> Network<K> {
    #[cfg(test)]
    pub(crate) fn shift_biases(&mut self, delta: i16) {
        for bias in self.biases.iter_mut() {
            *bias = bias.saturating_add(delta);
        }
    }

    pub fn load(path: &Path) -> Result<Network<K>, String> {
        let bytes = fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
        Network::from_bytes(&bytes)
    }

    /// The evaluation for the side to move, in the units of the game's search
    /// (`Inputs::UNITS`), computed from scratch.
    pub fn evaluate<P: Evaluated<Net = K>>(&self, pos: &Position<P>) -> i32 {
        let mut accumulator = Accumulator::default();
        self.refresh(pos, &mut accumulator);
        self.output(&accumulator, pos)
    }

    /// The first layer for the side to move, computed from scratch.
    pub fn evaluate_layer<P: Evaluated<Net = K>>(&self, pos: &Position<P>) -> [u8; INPUTS] {
        let mut accumulator = Accumulator::default();
        self.refresh(pos, &mut accumulator);
        let mut transformed = Transformed::default();
        self.transform_at(&accumulator, pos, &mut transformed);
        transformed.values
    }

    /// The evaluation for the side to move from a position's first layer.
    pub fn output<P: Evaluated<Net = K>>(
        &self,
        accumulator: &Accumulator,
        pos: &Position<P>,
    ) -> i32 {
        let mut transformed = Transformed::default();
        self.transform_at(accumulator, pos, &mut transformed);
        self.output_at(&transformed, accumulator, pos)
    }

    /// A network from the bytes of a file of varifish's for the game.
    pub fn from_bytes(bytes: &[u8]) -> Result<Network<K>, String> {
        let mut file = Reader::new(bytes);
        let header = read_header::<K>(&mut file)?;
        let biases = file
            .many(HALF, i16::from_le_bytes)?
            .into_boxed_slice()
            .try_into()
            .expect("a side's biases");
        let threats = file.many((THREATS + PAIRS) * HALF, i8::from_le_bytes)?;
        let piece_squares = file.many(BLOCKS * BLOCK * HALF, i8::from_le_bytes)?;
        if K::VECTORS != 0 && file.u32()? != vectors_hash::<K>() {
            return Err("unexpected vectors after the first layer".into());
        }
        let vectors = file.many(K::VECTORS * HALF, i16::from_le_bytes)?;
        let mut stacks = Vec::with_capacity(header.count);
        for _ in 0..header.count {
            stacks.push(placed(read_stack(&mut file, HALF)?, HALF));
        }
        if !file.is_empty() {
            return Err("the network file has trailing bytes".into());
        }
        Ok(Network {
            game: PhantomData,
            biases,
            threats,
            piece_squares,
            stacks,
            stored: header.stored,
            vectors,
        })
    }

    /// Computes a position's first layer from scratch. A function of its
    /// own, as a search calls it once, at its root: compiled into the loop
    /// that grades the moves, it cost that loop a register.
    #[inline(never)]
    pub fn refresh<P: Evaluated<Net = K>>(&self, pos: &Position<P>, accumulator: &mut Accumulator) {
        accumulator.board = Board::of(pos);
        self.restart(accumulator, None);
    }

    /// Computes a position's first layer from its parent's: the rows of the
    /// pieces, threats and pawn pairs that changed. A side whose own king
    /// moved, or whose block changed, starts its piece-square sums from the
    /// cache's entry for the king's square, and one whose king crossed the
    /// middle of the board, which mirrors its inputs, sums its threats and
    /// pairs again.
    pub fn update<P: Evaluated<Net = K>>(
        &self,
        parent: &Accumulator,
        pos: &Position<P>,
        accumulator: &mut Accumulator,
        cache: &mut RefreshCache,
    ) {
        accumulator.board = Board::of(pos);
        let changed = changed_squares(&parent.board.squares, &accumulator.board.squares);
        if changed.count_ones() as usize <= MOVED {
            self.follow(parent, accumulator, changed, Some(cache));
        } else {
            // Not a move from its parent.
            self.restart(accumulator, Some(cache));
        }
    }

    /// A quiet move's first layer from its parent's, for a piece other than
    /// a king. The same values as `update`, without building the position.
    pub fn update_quiet(
        &self,
        parent: &Accumulator,
        from: Square,
        to: Square,
        accumulator: &mut Accumulator,
    ) {
        let (from, to) = (from as usize, to as usize);
        let code = parent.board.squares[from];
        debug_assert!(code != 0 && usize::from(code & 7) != KING);
        debug_assert!(parent.board.squares[to] == 0);
        let moved = 1u64 << from | 1 << to;
        let board = &mut accumulator.board;
        board.clone_from(&parent.board);
        board.squares[from] = 0;
        board.squares[to] = code;
        board.roles[usize::from(code & 7)] ^= moved;
        if code & 8 != 0 {
            board.white ^= moved;
        }
        self.follow(parent, accumulator, moved, None);
    }

    /// A first layer whose board is set, from its parent's, whose board
    /// differs on the squares `changed`.
    fn follow(
        &self,
        parent: &Accumulator,
        accumulator: &mut Accumulator,
        changed: u64,
        mut cache: Option<&mut RefreshCache>,
    ) {
        let (before, after) = (&parent.board, &accumulator.board);
        let kings = [after.king(0), after.king(1)];
        let orients = [orientation(0, kings[0]), orientation(1, kings[1])];
        // A side's threats and pairs follow from the parent's while its
        // inputs are oriented alike.
        let follows = [0, 1].map(|side| orients[side] == orientation(side, before.king(side)));
        let mut removed = [List::new(), List::new()];
        let mut added = [List::new(), List::new()];
        // The rows that may differ: those of the changed squares, and of
        // the pieces that attacked one. A piece that attacks one only after
        // the move attacked another before it, the one that stood in its
        // way or the one it left.
        accumulator.rows = parent.rows;
        let after_occ = Bitboard(after.occupied());
        let after_lesser =
            after.roles[PAWN] | after.roles[KNIGHT] | after.roles[BISHOP] | after.roles[ROOK];
        for from in squares(changed | before.attackers(changed)) {
            let (old, new) = (
                parent.rows[from],
                after.row_with(from, after_occ, after_lesser),
            );
            accumulator.rows[from] = new;
            // A threat stays if neither of its squares changed.
            let stays = if changed >> from & 1 != 0 {
                0
            } else {
                old & new & !changed
            };
            for (list, board, threats) in [
                (&mut removed, before, old & !stays),
                (&mut added, after, new & !stays),
            ] {
                let attacker = board.squares[from];
                for to in squares(threats) {
                    let attacked = board.squares[to];
                    for side in 0..2 {
                        let row = threat(side, orients[side], attacker, from, to, attacked);
                        list[side].push_if(row, follows[side] && (row as usize) < THREATS);
                    }
                }
            }
        }
        let (pawns_before, pawns_after) = (before.pawns(), after.pawns());
        if pawns_before != pawns_after {
            let gone = (pawns_before.0 & !pawns_after.0) | (pawns_before.1 & !pawns_after.1);
            let come = (pawns_after.0 & !pawns_before.0) | (pawns_after.1 & !pawns_before.1);
            for side in 0..2 {
                if follows[side] {
                    let orient = orients[side];
                    let (white, black) = pawns_before;
                    pairs(
                        side,
                        orient,
                        gone,
                        white,
                        black,
                        THREATS,
                        &mut removed[side],
                    );
                    let (white, black) = pawns_after;
                    pairs(side, orient, come, white, black, THREATS, &mut added[side]);
                }
            }
        }
        for side in 0..2 {
            if follows[side] {
                // SAFETY: `threat()` and `pairs()` only push rows below
                // `THREATS + PAIRS`, matching `self.threats.len()`.
                unsafe {
                    change_rows(
                        &self.threats,
                        &parent.threats[side],
                        &mut accumulator.threats[side],
                        removed[side].as_slice(),
                        added[side].as_slice(),
                    );
                }
            } else {
                self.sum_threats(side, accumulator);
            }
            let (king, block) = (kings[side], accumulator.board.block(side));
            if king != parent.board.king(side) || block != parent.board.block(side) {
                self.restart_piece_squares(side, accumulator, cache.as_deref_mut());
                continue;
            }
            let (mut removed, mut added) = (List::new(), List::new());
            let (before, after) = (&parent.board.squares, &accumulator.board.squares);
            let start = (block * BLOCK) as u32;
            for square in squares(changed) {
                let (old, new) = (before[square], after[square]);
                removed.push_if(start + piece_square(side, king, square, old), old != 0);
                added.push_if(start + piece_square(side, king, square, new), new != 0);
            }
            // SAFETY: `block < BLOCKS` and `piece_square < BLOCK`, matching
            // `self.piece_squares.len()`.
            unsafe {
                change_rows(
                    &self.piece_squares,
                    &parent.piece_squares[side],
                    &mut accumulator.piece_squares[side],
                    removed.as_slice(),
                    added.as_slice(),
                );
            }
        }
    }

    /// A first layer whose board is set, without a parent: every row of
    /// attacked squares, the threats and pairs summed, and the piece-square
    /// sums from the cache, if there is one.
    fn restart(&self, accumulator: &mut Accumulator, mut cache: Option<&mut RefreshCache>) {
        accumulator.rows = accumulator.board.rows();
        for side in 0..2 {
            self.sum_threats(side, accumulator);
            self.restart_piece_squares(side, accumulator, cache.as_deref_mut());
        }
    }

    /// A side's threats' and pairs' sums from scratch, from the rows of
    /// attacked squares.
    fn sum_threats(&self, side: usize, accumulator: &mut Accumulator) {
        let mut rows = List::new();
        accumulator
            .board
            .threats(side, &accumulator.rows, &mut rows);
        // SAFETY: `threats` only pushes rows below `THREATS + PAIRS`,
        // matching `self.threats.len()`.
        unsafe {
            change_rows(
                &self.threats,
                &[0; HALF],
                &mut accumulator.threats[side],
                &[],
                rows.as_slice(),
            );
        }
    }

    /// A side's piece-square sums without its parent's: from the cache's
    /// entry for its block and its king's square, brought up to date by the
    /// squares that differ, or without a cache from the biases.
    fn restart_piece_squares(
        &self,
        side: usize,
        accumulator: &mut Accumulator,
        cache: Option<&mut RefreshCache>,
    ) {
        let board = &accumulator.board;
        let (king, block) = (board.king(side), board.block(side));
        let mut entry = cache.map(|cache| &mut cache.entries[(block * 2 + side) * 64 + king]);
        let (from, before): (&[i16; HALF], &[u8; 64]) = match &entry {
            Some(entry) => (&entry.values, &entry.squares),
            None => (&self.biases, &[0; 64]),
        };
        let (mut removed, mut added) = (List::new(), List::new());
        let start = (block * BLOCK) as u32;
        for square in squares(changed_squares(before, &board.squares)) {
            let (old, new) = (before[square], board.squares[square]);
            removed.push_if(start + piece_square(side, king, square, old), old != 0);
            added.push_if(start + piece_square(side, king, square, new), new != 0);
        }
        // SAFETY: `block < BLOCKS` and `piece_square < BLOCK`, matching
        // `self.piece_squares.len()`.
        unsafe {
            change_rows(
                &self.piece_squares,
                from,
                &mut accumulator.piece_squares[side],
                removed.as_slice(),
                added.as_slice(),
            );
        }
        if let Some(entry) = &mut entry {
            entry.values = accumulator.piece_squares[side];
            entry.squares = board.squares;
        }
    }

    /// `output_for` for a position of the game, which chooses its layer
    /// stack by more than its board in a game with stacks of its own.
    #[inline(always)]
    pub fn output_at<P: Evaluated<Net = K>>(
        &self,
        transformed: &Transformed,
        accumulator: &Accumulator,
        pos: &Position<P>,
    ) -> i32 {
        let us = pos.turn();
        if K::VECTORS == 0 {
            return self.output_for(transformed, accumulator, us);
        }
        let board = &accumulator.board;
        let queen = |side: Color| board.roles[QUEEN] & board.of_side(side as usize) != 0;
        let pieces = board.occupied().count_ones() as usize;
        let stack = K::stack(pieces, [queen(us), queen(!us)], P::net_more(&pos.more), us);
        self.output_of(stack, transformed)
    }

    /// `transform_for` for a position of the game, which adds its vectors
    /// in a game that has them.
    #[inline(always)]
    pub fn transform_at<P: Evaluated<Net = K>>(
        &self,
        accumulator: &Accumulator,
        pos: &Position<P>,
        out: &mut Transformed,
    ) {
        if K::VECTORS == 0 {
            return self.transform_for(accumulator, pos.turn(), out);
        }
        self.transform_with(accumulator, pos, out);
    }

    /// `transform_for` in a game with vectors: each side's are added to the
    /// sums of its threats and pairs first, wrapping as the sums do.
    fn transform_with<P: Evaluated<Net = K>>(
        &self,
        accumulator: &Accumulator,
        pos: &Position<P>,
        out: &mut Transformed,
    ) {
        let us = pos.turn();
        let mut scratch = [[MaybeUninit::<i16>::uninit(); HALF]; 2];
        let mut has_vectors = [false; 2];
        for (half, side) in [us, !us].into_iter().enumerate() {
            let base = &accumulator.threats[side as usize];
            K::vectors(P::net_more(&pos.more), side, |vector| {
                let row = &self.vectors[vector * HALF..(vector + 1) * HALF];
                if !has_vectors[half] {
                    for (slot, (&base_val, &value)) in
                        scratch[half].iter_mut().zip(base.iter().zip(row))
                    {
                        slot.write(base_val.wrapping_add(value));
                    }
                    has_vectors[half] = true;
                } else {
                    // SAFETY: `has_vectors[half]` is true, so every element of
                    // `scratch[half]` was initialized on the first vector.
                    let dst = unsafe { &mut *(&raw mut scratch[half]).cast::<[i16; HALF]>() };
                    for (sum, &value) in dst.iter_mut().zip(row) {
                        *sum = sum.wrapping_add(value);
                    }
                }
            });
        }
        let threats = |half: usize, side: Color| -> &[i16; HALF] {
            if has_vectors[half] {
                // SAFETY: `has_vectors[half]` is true, so every element of
                // `scratch[half]` has been initialized.
                unsafe { &*(&raw const scratch[half]).cast::<[i16; HALF]>() }
            } else {
                &accumulator.threats[side as usize]
            }
        };
        transform_pair(
            [
                (&accumulator.piece_squares[us as usize], threats(0, us)),
                (&accumulator.piece_squares[!us as usize], threats(1, !us)),
            ],
            out,
        );
    }

    /// `output_from` for a position with `us` to move, whose pieces the
    /// first layer holds, in a game whose layer stacks are chess's.
    pub fn output_for(
        &self,
        transformed: &Transformed,
        accumulator: &Accumulator,
        us: Color,
    ) -> i32 {
        self.output_of(accumulator.board.stack(us as usize), transformed)
    }

    /// The evaluation by the layer stack `stack` of the game's.
    #[inline(always)]
    fn output_of(&self, stack: usize, transformed: &Transformed) -> i32 {
        let (numerator, denominator) = K::UNITS;
        (i64::from(self.value_of(stack, transformed)) * numerator / denominator) as i32
    }

    /// `output_of` in varifish's own units.
    #[inline(always)]
    fn value_of(&self, stack: usize, transformed: &Transformed) -> i32 {
        self.stacks[usize::from(self.stored[stack])].value(transformed)
    }

    /// The first layer as the dense layers read it, into `out`, with `us`
    /// to move: for the side to move, then the other side, the products of
    /// the first 512 values and the last, each clipped to 0-255, over 512;
    /// and which chunks of four outputs are not all zero.
    pub fn transform_for(&self, accumulator: &Accumulator, us: Color, out: &mut Transformed) {
        let (us, them) = (us as usize, !us as usize);
        transform_pair(
            [
                (&accumulator.piece_squares[us], &accumulator.threats[us]),
                (&accumulator.piece_squares[them], &accumulator.threats[them]),
            ],
            out,
        );
    }
}

/// What a network file says before its first layer: the layer stacks it
/// stores, and which of them each of the game's uses.
struct Header {
    count: usize,
    stored: [u16; STACKS],
}

/// Reads the header of a file of varifish's up to its first layer's biases.
fn read_header<K: Inputs>(file: &mut Reader) -> Result<Header, String> {
    let found = file.u32()?;
    let hash = file.u32()?;
    let length = file.u32()? as usize;
    // A game with vectors carries its word in their hash, and chess's
    // inputs' own.
    let own = K::VECTORS != 0;
    let transformer = transformer_hash(HALF, if own { 0 } else { K::WORD });
    let vectors = if own { vectors_hash::<K>() } else { 0 };
    if found != VERSION || hash != transformer ^ vectors ^ stack_hash(HALF) ^ TABLE_HASH {
        return Err(format!("not an SFNNv20 {} network of varifish's", K::NAME));
    }
    file.skip(length)?;
    const { assert!(K::STACKS <= STACKS) };
    let (count, stored, _) = read_table(file, K::STACKS)?;
    if file.u32()? != transformer {
        return Err("an unexpected feature transformer".into());
    }
    Ok(Header { count, stored })
}

/// Reads a file's table of layer stacks, `stacks` of them: how many the
/// file stores, for each the stored one it uses, and for each the one it
/// falls back on, which uses itself, as the file has it.
fn read_table(
    file: &mut Reader,
    stacks: usize,
) -> Result<(usize, [u16; STACKS], Vec<u16>), String> {
    if file.u32()? != TABLE_HASH || file.u32()? as usize != stacks {
        return Err("an unexpected table of layer stacks".into());
    }
    let count = file.u32()? as usize;
    let fallbacks = file.many(stacks, u16::from_le_bytes)?;
    let mut stored = [0; STACKS];
    let mut found = 0;
    for (stack, &fallback) in fallbacks.iter().enumerate() {
        if usize::from(fallback) == stack {
            stored[stack] = found;
            found += 1;
        }
    }
    if count == 0 || usize::from(found) != count {
        return Err("an unexpected table of layer stacks".into());
    }
    for (stack, &fallback) in fallbacks.iter().enumerate() {
        let fallback = usize::from(fallback);
        if fallbacks.get(fallback).map(|&own| usize::from(own)) != Some(fallback) {
            return Err("an unexpected table of layer stacks".into());
        }
        stored[stack] = stored[fallback];
    }
    Ok((count, stored, fallbacks))
}

/// A layer stack read from a file of `half` values a side, as the dense
/// layer reads it. The file has each output's weights in a row, the side
/// to move's `half` / 2 then the other's; the dense layer reads them at the
/// first `half` / 2 places of each side's 512, by chunk of four inputs: for
/// each, the four weights of every output in turn.
fn placed(layers: Stack, half: usize) -> Stack {
    let mut w0 = vec![0; FC0 * INPUTS];
    for (index, &weight) in layers.w0.iter().enumerate() {
        let (output, input) = (index / half, index % half);
        let input = input / (half / 2) * (INPUTS / 2) + input % (half / 2);
        w0[(input / 4 * FC0 + output) * 4 + input % 4] = weight;
    }
    Stack { w0, ..layers }
}

/// The dense layers of a file of varifish's (or a pruned one for provari)
/// whose first layer another reader reads, as Antichess's, whose inputs are
/// its own: its layer stacks, which of them each of the game's uses, and its
/// output scale.
pub(crate) struct Dense {
    stacks: Vec<Stack>,
    stored: [u16; STACKS],
    scale: (i64, i64),
}

impl Dense {
    /// Reads the leading version and file hash from `bytes`, if present.
    pub(crate) fn file_header(bytes: &[u8]) -> Option<(u32, u32)> {
        let version = u32::from_le_bytes(bytes.get(0..4)?.try_into().ok()?);
        let hash = u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?);
        Some((version, hash))
    }

    /// The expected file hash for a first layer hash `first` and width `half`.
    pub(crate) const fn file_hash(first: u32, half: usize) -> u32 {
        first ^ stack_hash(half) ^ TABLE_HASH
    }

    /// Reads a whole (`VERSION`) or pruned (`PRUNED`) file of a game named
    /// `name`, whose first layer has width `half` and hash `first` and is read
    /// by `read`, between the table of its `stacks` layer stacks and the
    /// stacks themselves.
    pub(crate) fn read<T>(
        bytes: &[u8],
        name: &str,
        version: u32,
        half: usize,
        first: u32,
        stacks: usize,
        read: impl FnOnce(&mut Reader) -> Result<T, String>,
    ) -> Result<(T, Dense), String> {
        let mut file = Reader::new(bytes);
        if file.u32()? != version || file.u32()? != Self::file_hash(first, half) {
            return Err(if version == VERSION {
                format!("not an SFNNv20 {name} network of varifish's")
            } else {
                format!("not an SFNNv20 {name} network pruned for provari")
            });
        }
        let length = file.u32()? as usize;
        file.skip(length)?;
        let scale = if version == PRUNED {
            let (numerator, denominator) = (file.i32()?, file.i32()?);
            if denominator <= 0 {
                return Err("an unexpected output scale".into());
            }
            (i64::from(numerator), i64::from(denominator))
        } else {
            (1, 1)
        };
        let (count, stored, _) = read_table(&mut file, stacks)?;
        if file.u32()? != first {
            return Err("an unexpected feature transformer".into());
        }
        let layer = read(&mut file)?;
        let mut stacks = Vec::with_capacity(count);
        for _ in 0..count {
            stacks.push(placed(read_stack(&mut file, half)?, half));
        }
        if !file.is_empty() {
            return Err("the network file has trailing bytes".into());
        }
        Ok((
            layer,
            Dense {
                stacks,
                stored,
                scale,
            },
        ))
    }

    /// Prunes a whole (`VERSION`) file whose first layer has `rows` rows of
    /// `HALF` weights into a `PRUNED` file keeping only the outputs in
    /// `keep` (each taking two lanes of every row and its weights in each
    /// stack's first dense layer).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prune_file(
        bytes: &[u8],
        name: &str,
        first_whole: u32,
        first_pruned: u32,
        stacks: usize,
        rows: usize,
        keep: &[usize],
        scale: (i32, i32),
        description: &str,
    ) -> Result<Vec<u8>, String> {
        let outputs = HALF / 2;
        let half = keep.len() * 2;
        if keep.is_empty()
            || !half.is_multiple_of(128)
            || half >= HALF
            || keep.iter().any(|&output| output >= outputs)
            || keep.iter().collect::<std::collections::HashSet<_>>().len() != keep.len()
        {
            return Err(format!(
                "keep a multiple of 64 distinct outputs below {outputs}"
            ));
        }
        if scale.1 <= 0 {
            return Err("the factor's denominator must be positive".into());
        }
        let mut file = Reader::new(bytes);
        if file.u32()? != VERSION || file.u32()? != Self::file_hash(first_whole, HALF) {
            return Err(format!("not an SFNNv20 {name} network of varifish's"));
        }
        let length = file.u32()? as usize;
        file.skip(length)?;
        let (count, _, fallbacks) = read_table(&mut file, stacks)?;
        if file.u32()? != first_whole {
            return Err("an unexpected feature transformer".into());
        }
        let lanes: Vec<usize> = keep
            .iter()
            .copied()
            .chain(keep.iter().map(|&output| output + outputs))
            .collect();
        let mut out = Vec::with_capacity(bytes.len() / 2);
        let u32s = |out: &mut Vec<u8>, values: &[u32]| {
            for value in values {
                out.extend_from_slice(&value.to_le_bytes());
            }
        };
        let description = description.as_bytes();
        u32s(
            &mut out,
            &[
                PRUNED,
                Self::file_hash(first_pruned, half),
                description.len() as u32,
            ],
        );
        out.extend_from_slice(description);
        out.extend_from_slice(&scale.0.to_le_bytes());
        out.extend_from_slice(&scale.1.to_le_bytes());
        u32s(&mut out, &[TABLE_HASH, stacks as u32, count as u32]);
        for fallback in &fallbacks {
            out.extend_from_slice(&fallback.to_le_bytes());
        }
        u32s(&mut out, &[first_pruned]);
        let biases = file.many(HALF, i16::from_le_bytes)?;
        for &lane in &lanes {
            out.extend_from_slice(&biases[lane].to_le_bytes());
        }
        for _ in 0..rows {
            let row = file.many(HALF, u8::from_le_bytes)?;
            out.extend(lanes.iter().map(|&lane| row[lane]));
        }
        for _ in 0..count {
            let stack = read_stack(&mut file, HALF)?;
            u32s(&mut out, &[stack_hash(half)]);
            for bias in stack.b0 {
                out.extend_from_slice(&bias.to_le_bytes());
            }
            for row in stack.w0.as_chunks::<HALF>().0 {
                out.extend(keep.iter().map(|&output| row[output] as u8));
                out.extend(keep.iter().map(|&output| row[outputs + output] as u8));
            }
            for bias in stack.b1 {
                out.extend_from_slice(&bias.to_le_bytes());
            }
            out.extend(stack.w1.iter().map(|&weight| weight as u8));
            out.extend_from_slice(&stack.b2.to_le_bytes());
            out.extend(stack.w2.iter().map(|&weight| weight as u8));
        }
        if !file.is_empty() {
            return Err("the network file has trailing bytes".into());
        }
        Ok(out)
    }

    /// Adds each first-layer output's L1 contribution to `fc0` (`value *
    /// ||w0[:, o]||_1`, summed over both sides) for `stack` into `impact`.
    pub(crate) fn accumulate_impact(
        &self,
        stack: usize,
        transformed: &Transformed,
        impact: &mut [u64; INPUTS / 2],
    ) {
        let stack = &self.stacks[usize::from(self.stored[stack])];
        for side in [0, INPUTS / 2] {
            for (output, total) in impact.iter_mut().enumerate() {
                let value = u64::from(transformed.values[side + output]);
                if value == 0 {
                    continue;
                }
                let input = side + output;
                let base = (input / 4) * FC0 * 4 + (input % 4);
                let mut norm = 0u64;
                for out in 0..FC0 {
                    norm += u64::from(i32::from(stack.w0[base + out * 4]).unsigned_abs());
                }
                *total += value * norm;
            }
        }
    }

    /// The evaluation by the layer stack `stack` of the game's, in
    /// varifish's units (scaled by `scale` if pruned with a non-unit factor).
    pub(crate) fn output(&self, stack: usize, transformed: &Transformed) -> i32 {
        let stack = &self.stacks[usize::from(self.stored[stack])];
        let mut sums = stack.b0;
        first_layer(&stack.w0, transformed, &mut sums);
        let total = later_layers(stack, &sums);
        let value = ((i64::from(total) * (600 * 16) / (128 * 64 * 2)) as i32) / 16;
        let (numerator, denominator) = self.scale;
        if numerator == denominator {
            value
        } else {
            (i64::from(value) * numerator / denominator) as i32
        }
    }
}

/// Fuses `products` + `Transformed::list_half` for both sides
/// (`sides[0]` is `(piece_squares, threats)` for the side to move,
/// `sides[1]` for the opponent) without a second pass over `out.values`.
fn transform_pair<const H: usize>(sides: [(&[i16; H], &[i16; H]); 2], out: &mut Transformed) {
    const { assert!(H.is_multiple_of(64) && H <= INPUTS) };
    #[cfg(target_arch = "aarch64")]
    transform_pair_neon::<H>(sides, out);
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
    {
        // SAFETY: the processor has AVX-512BW + AVX-512VL.
        unsafe { avx512::transform_pair::<H>(sides, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2.
        unsafe { avx2::transform_pair::<H>(sides, out) };
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (half, (piece_squares, threats)) in sides.into_iter().enumerate() {
            let place: &mut [u8; INPUTS / 2] = (&mut out.values
                [half * (INPUTS / 2)..(half + 1) * (INPUTS / 2)])
                .try_into()
                .expect("a side's places");
            products(piece_squares, threats, place);
            if H < INPUTS {
                place[H / 2..].fill(0);
            }
        }
        out.list_half::<H>();
    }
}

/// The first layer as the dense layers read it, into `out`, from each
/// side's combined first-layer sums, the side to move's first, of a
/// network of width `H`.
pub(crate) fn transform_single<const H: usize>(sides: [&[i16; H]; 2], out: &mut Transformed) {
    const { assert!(H.is_multiple_of(64) && H <= INPUTS) };
    #[cfg(target_arch = "aarch64")]
    transform_single_neon::<H>(sides, out);
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
    {
        // SAFETY: the processor has AVX-512BW + AVX-512VL.
        unsafe { avx512::transform_single::<H>(sides, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2.
        unsafe { avx2::transform_single::<H>(sides, out) };
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (half, values) in sides.into_iter().enumerate() {
            let place: &mut [u8; INPUTS / 2] = (&mut out.values
                [half * (INPUTS / 2)..(half + 1) * (INPUTS / 2)])
                .try_into()
                .expect("a side's places");
            products_single(values, place);
            if H < INPUTS {
                place[H / 2..].fill(0);
            }
        }
        out.list_half::<H>();
    }
}

/// Reads a layer stack of a first layer of `half` values a side, its first
/// dense layer's weights as the file has them, a row of `half` an output.
fn read_stack(file: &mut Reader, half: usize) -> Result<Stack, String> {
    if file.u32()? != stack_hash(half) {
        return Err("unexpected dense layers".into());
    }
    let mut b0 = [0; FC0];
    for bias in &mut b0 {
        *bias = file.i32()?;
    }
    let w0 = file.many(FC0 * half, i8::from_le_bytes)?;
    let mut b1 = [0; FC1];
    for bias in &mut b1 {
        *bias = file.i32()?;
    }
    let w1 = file.many(FC1 * 2 * FC0, i8::from_le_bytes)?;
    let b2 = file.i32()?;
    let mut w2 = [0; LAST];
    for weight in &mut w2 {
        *weight = file.i8()?;
    }
    Ok(Stack {
        b0,
        w0,
        b1,
        w1,
        b2,
        w2,
    })
}

/// A piece's row in its block, by its square and its code there, for a side
/// whose king is on `king`.
fn piece_square(side: usize, king: usize, square: usize, code: u8) -> u32 {
    (square ^ usize::from(PIECE_SQUARES[side][king][usize::from(code & 15)])) as u32
}

/// The piece-square sums last computed for each block, side and square of
/// its king, with the squares they were computed from, as Stockfish's
/// refresh cache keeps them: a side whose own king moved starts from its new
/// square's entry and changes only the squares that differ. One a search.
pub struct RefreshCache {
    entries: Vec<CacheEntry>,
}

#[derive(Clone)]
struct CacheEntry {
    values: [i16; HALF],
    squares: [u8; 64],
}

impl RefreshCache {
    /// Every entry starts as the empty board's: the biases alone.
    pub fn new<K: Inputs>(network: &Network<K>) -> RefreshCache {
        let empty = CacheEntry {
            values: *network.biases,
            squares: [0; 64],
        };
        RefreshCache {
            entries: vec![empty; BLOCKS * 2 * 64],
        }
    }
}

/// A position's first layer, for each side's perspective, in its two parts,
/// with the pieces it was computed from and the squares each threatens.
#[derive(Clone)]
pub struct Accumulator {
    /// The biases and the pieces' rows.
    piece_squares: [[i16; HALF]; 2],
    /// The threats' and the pawn pairs' rows.
    threats: [[i16; HALF]; 2],
    board: Board,
    /// For each square, the squares its piece threatens.
    rows: [u64; 64],
}

impl Default for Accumulator {
    fn default() -> Accumulator {
        Accumulator {
            piece_squares: [[0; HALF]; 2],
            threats: [[0; HALF]; 2],
            board: Board {
                squares: [0; 64],
                roles: [0; 7],
                white: 0,
            },
            rows: [0; 64],
        }
    }
}

/// A side's values, `to`: those of `from` less the rows `removed` plus the
/// rows `added`, of H weights each. Sums wrap, so the values are those of
/// applying the rows one after the other, in any order.
///
/// # Safety
///
/// Every row index in `removed` and `added` must satisfy `(row + 1) * H <= weights.len()`.
pub(crate) unsafe fn change_rows<const H: usize>(
    weights: &[i8],
    from: &[i16; H],
    to: &mut [i16; H],
    removed: &[u32],
    added: &[u32],
) {
    debug_assert!(
        removed
            .iter()
            .chain(added)
            .all(|&row| (row as usize + 1) * H <= weights.len())
    );
    #[cfg(target_arch = "aarch64")]
    // SAFETY: every aarch64 processor has NEON, and every row lies inside
    // `weights`.
    unsafe {
        use std::arch::aarch64::{
            vaddq_s16, vget_low_s8, vld1q_s8, vld1q_s16, vmovl_high_s8, vmovl_s8, vst1q_s16,
            vsubq_s16,
        };
        const { assert!(H.is_multiple_of(128)) };
        let (weights, from, to) = (weights.as_ptr(), from.as_ptr(), to.as_mut_ptr());
        for tile in (0..H).step_by(128) {
            let mut sums = [vld1q_s16(from.add(tile)); 16];
            for (register, sum) in sums.iter_mut().enumerate().skip(1) {
                *sum = vld1q_s16(from.add(tile + register * 8));
            }
            for &row in removed {
                let row = weights.add(row as usize * H + tile);
                for pair in 0..8 {
                    let v = vld1q_s8(row.add(pair * 16));
                    sums[2 * pair] = vsubq_s16(sums[2 * pair], vmovl_s8(vget_low_s8(v)));
                    sums[2 * pair + 1] = vsubq_s16(sums[2 * pair + 1], vmovl_high_s8(v));
                }
            }
            for &row in added {
                let row = weights.add(row as usize * H + tile);
                for pair in 0..8 {
                    let v = vld1q_s8(row.add(pair * 16));
                    sums[2 * pair] = vaddq_s16(sums[2 * pair], vmovl_s8(vget_low_s8(v)));
                    sums[2 * pair + 1] = vaddq_s16(sums[2 * pair + 1], vmovl_high_s8(v));
                }
            }
            for (register, sum) in sums.iter().enumerate() {
                vst1q_s16(to.add(tile + register * 8), *sum);
            }
        }
    }
    #[cfg(target_feature = "simd128")]
    // SAFETY: every row lies inside `weights`.
    unsafe {
        use std::arch::wasm32::{
            i16x8_add, i16x8_load_extend_i8x8, i16x8_sub, v128_load, v128_store,
        };
        change_rows_in_tiles!(
            H,
            8,
            8,
            v128_load,
            v128_store,
            i16x8_add,
            i16x8_sub,
            i16x8_load_extend_i8x8,
            weights,
            from,
            to,
            removed,
            added
        );
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
    {
        // SAFETY: the processor has AVX-512BW + AVX-512VL, and every row lies
        // inside `weights`.
        unsafe { avx512::change_rows(weights, from, to, removed, added) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and every row lies inside
        // `weights`.
        unsafe { avx2::change_rows(weights, from, to, removed, added) };
        return;
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "simd128")))]
    change_rows_portable(weights, from, to, removed, added);
}

/// `change_rows` one row after the other.
#[cfg_attr(
    any(target_arch = "aarch64", target_feature = "simd128"),
    allow(dead_code)
)]
fn change_rows_portable<const H: usize>(
    weights: &[i8],
    from: &[i16; H],
    to: &mut [i16; H],
    removed: &[u32],
    added: &[u32],
) {
    *to = *from;
    for &row in removed {
        let row = &weights[row as usize * H..(row as usize + 1) * H];
        for (value, &weight) in to.iter_mut().zip(row) {
            *value = value.wrapping_sub(i16::from(weight));
        }
    }
    for &row in added {
        let row = &weights[row as usize * H..(row as usize + 1) * H];
        for (value, &weight) in to.iter_mut().zip(row) {
            *value = value.wrapping_add(i16::from(weight));
        }
    }
}

/// A side's outputs, into the first H / 2 of its places: the two parts of its
/// first layer added, and each of the first H / 2 sums times the one H / 2
/// on, both clipped to 0-255, over 512.
#[cfg(not(target_arch = "aarch64"))]
fn products<const H: usize>(
    piece_squares: &[i16; H],
    threats: &[i16; H],
    output: &mut [u8; INPUTS / 2],
) {
    const { assert!(H.is_multiple_of(64) && H <= INPUTS) };
    #[cfg(target_feature = "simd128")]
    simd128::products(piece_squares, threats, output);
    #[cfg(not(target_feature = "simd128"))]
    products_portable(piece_squares, threats, output);
}

#[cfg(any(test, not(any(target_arch = "aarch64", target_feature = "simd128"))))]
fn products_portable<const H: usize>(
    piece_squares: &[i16; H],
    threats: &[i16; H],
    output: &mut [u8; INPUTS / 2],
) {
    let value = |index: usize| {
        piece_squares[index]
            .wrapping_add(threats[index])
            .clamp(0, 255) as u32
    };
    for (index, output) in output[..H / 2].iter_mut().enumerate() {
        *output = (value(index) * value(index + H / 2) / 512) as u8;
    }
}

/// Fused `products` + `Transformed::list_half` with NEON, 32 outputs at a
/// time, avoiding a second pass over `out.values`.
#[cfg(target_arch = "aarch64")]
fn transform_pair_neon<const H: usize>(sides: [(&[i16; H], &[i16; H]); 2], out: &mut Transformed) {
    use std::arch::aarch64::{
        vadd_u16, vaddq_s16, vaddvq_u32, vandq_u32, vcombine_u8, vdup_n_u16, vld1_u16, vld1q_s16,
        vld1q_u32, vmull_u8, vorrq_u32, vqmovun_s16, vreinterpretq_u32_u8, vshr_n_u8, vshrn_n_u16,
        vst1_u16, vst1q_u8, vtstq_u32,
    };
    let mut counts = [0usize; 2];
    // SAFETY: every aarch64 processor has NEON; `H <= INPUTS` and
    // `H.is_multiple_of(64)`, so all loads read inside `sides[half]` and all
    // stores stay within `out.values` and `out.chunks`.
    unsafe {
        let low_mask = vld1q_u32([1, 2, 4, 8].as_ptr());
        let high_mask = vld1q_u32([16, 32, 64, 128].as_ptr());
        for (half, (piece_squares, threats)) in sides.into_iter().enumerate() {
            let values_ptr = out.values.as_mut_ptr();
            let (ps, th) = (piece_squares.as_ptr(), threats.as_ptr());
            let base_group = half * (INPUTS / 64);
            let value =
                |at: usize| vqmovun_s16(vaddq_s16(vld1q_s16(ps.add(at)), vld1q_s16(th.add(at))));
            let prod = |at: usize| {
                let p = vmull_u8(value(at), value(at + H / 2));
                vshr_n_u8::<1>(vshrn_n_u16::<8>(p))
            };
            for at in (0..H / 2).step_by(32) {
                let q0 = vcombine_u8(prod(at), prod(at + 8));
                let q1 = vcombine_u8(prod(at + 16), prod(at + 24));
                let group = base_group + at / 32;
                let dst = values_ptr.add(group * 32);
                vst1q_u8(dst, q0);
                vst1q_u8(dst.add(16), q1);
                let first = vreinterpretq_u32_u8(q0);
                let second = vreinterpretq_u32_u8(q1);
                let bits = vorrq_u32(
                    vandq_u32(vtstq_u32(first, first), low_mask),
                    vandq_u32(vtstq_u32(second, second), high_mask),
                );
                let byte = vaddvq_u32(bits) as usize;
                let base = vdup_n_u16((group * 8) as u16);
                for (parity, count) in counts.iter_mut().enumerate() {
                    let indices = vadd_u16(vld1_u16(SET_BITS[byte][parity].as_ptr()), base);
                    vst1_u16(out.chunks[parity].as_mut_ptr().add(*count), indices);
                    *count += usize::from(SET_COUNTS[byte][parity]);
                }
            }
            if H < INPUTS {
                out.values[half * (INPUTS / 2) + H / 2..(half + 1) * (INPUTS / 2)].fill(0);
            }
        }
    }
    out.counts = counts;
}

#[cfg(test)]
fn transform_pair_portable<const H: usize>(
    sides: [(&[i16; H], &[i16; H]); 2],
    out: &mut Transformed,
) {
    for (half, (piece_squares, threats)) in sides.into_iter().enumerate() {
        let place: &mut [u8; INPUTS / 2] = (&mut out.values
            [half * (INPUTS / 2)..(half + 1) * (INPUTS / 2)])
            .try_into()
            .expect("a side's places");
        products_portable(piece_squares, threats, place);
        if H < INPUTS {
            place[H / 2..].fill(0);
        }
    }
    out.list_half::<H>();
}

/// Fused `products_single` + `Transformed::list_half` with NEON, 32 outputs at
/// a time, avoiding a second pass over `out.values`.
#[cfg(target_arch = "aarch64")]
fn transform_single_neon<const H: usize>(sides: [&[i16; H]; 2], out: &mut Transformed) {
    use std::arch::aarch64::{
        vadd_u16, vaddvq_u32, vandq_u32, vcombine_u8, vdup_n_u16, vld1_u16, vld1q_s16, vld1q_u32,
        vmull_u8, vorrq_u32, vqmovun_s16, vreinterpretq_u32_u8, vshr_n_u8, vshrn_n_u16, vst1_u16,
        vst1q_u8, vtstq_u32,
    };
    let mut counts = [0usize; 2];
    // SAFETY: every aarch64 processor has NEON; `H <= INPUTS` and
    // `H.is_multiple_of(64)`, so all loads read inside `sides[half]` and all
    // stores stay within `out.values` and `out.chunks`.
    unsafe {
        let low_mask = vld1q_u32([1, 2, 4, 8].as_ptr());
        let high_mask = vld1q_u32([16, 32, 64, 128].as_ptr());
        for (half, side) in sides.into_iter().enumerate() {
            let values_ptr = out.values.as_mut_ptr();
            let src = side.as_ptr();
            let base_group = half * (INPUTS / 64);
            let prod = |at: usize| {
                let p = vmull_u8(
                    vqmovun_s16(vld1q_s16(src.add(at))),
                    vqmovun_s16(vld1q_s16(src.add(at + H / 2))),
                );
                vshr_n_u8::<1>(vshrn_n_u16::<8>(p))
            };
            for at in (0..H / 2).step_by(32) {
                let q0 = vcombine_u8(prod(at), prod(at + 8));
                let q1 = vcombine_u8(prod(at + 16), prod(at + 24));
                let group = base_group + at / 32;
                let dst = values_ptr.add(group * 32);
                vst1q_u8(dst, q0);
                vst1q_u8(dst.add(16), q1);
                let first = vreinterpretq_u32_u8(q0);
                let second = vreinterpretq_u32_u8(q1);
                let bits = vorrq_u32(
                    vandq_u32(vtstq_u32(first, first), low_mask),
                    vandq_u32(vtstq_u32(second, second), high_mask),
                );
                let byte = vaddvq_u32(bits) as usize;
                let base = vdup_n_u16((group * 8) as u16);
                for (parity, count) in counts.iter_mut().enumerate() {
                    let indices = vadd_u16(vld1_u16(SET_BITS[byte][parity].as_ptr()), base);
                    vst1_u16(out.chunks[parity].as_mut_ptr().add(*count), indices);
                    *count += usize::from(SET_COUNTS[byte][parity]);
                }
            }
            if H < INPUTS {
                out.values[half * (INPUTS / 2) + H / 2..(half + 1) * (INPUTS / 2)].fill(0);
            }
        }
    }
    out.counts = counts;
}

#[cfg(test)]
fn transform_single_portable<const H: usize>(sides: [&[i16; H]; 2], out: &mut Transformed) {
    for (half, values) in sides.into_iter().enumerate() {
        let place: &mut [u8; INPUTS / 2] = (&mut out.values
            [half * (INPUTS / 2)..(half + 1) * (INPUTS / 2)])
            .try_into()
            .expect("a side's places");
        products_single_portable(values, place);
        if H < INPUTS {
            place[H / 2..].fill(0);
        }
    }
    out.list_half::<H>();
}

/// Pairwise clipped products of one combined first-layer array (`H` values a
/// side), where piece-square and attack sums are already merged.
#[cfg(not(target_arch = "aarch64"))]
fn products_single<const H: usize>(values: &[i16; H], output: &mut [u8; INPUTS / 2]) {
    const { assert!(H.is_multiple_of(64) && H <= INPUTS) };
    #[cfg(target_feature = "simd128")]
    simd128::products_single(values, output);
    #[cfg(not(target_feature = "simd128"))]
    products_single_portable(values, output);
}

#[cfg(any(test, not(any(target_arch = "aarch64", target_feature = "simd128"))))]
fn products_single_portable<const H: usize>(values: &[i16; H], output: &mut [u8; INPUTS / 2]) {
    let value = |index: usize| values[index].clamp(0, 255) as u32;
    for (index, output) in output[..H / 2].iter_mut().enumerate() {
        *output = (value(index) * value(index + H / 2) / 512) as u8;
    }
}

/// The first dense layer, over the first layer's nonzero chunks only: a
/// chunk of zeros adds nothing to any output.
#[inline]
fn first_layer(weights: &[i8], transformed: &Transformed, sums: &mut [i32; FC0]) {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: the processor has the dot-product instructions.
        unsafe { first_layer_dotprod(weights, transformed, sums) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("avx512vnni")
    {
        // SAFETY: the processor has AVX-512BW + AVX-512VL + AVX-512VNNI.
        unsafe { avx512::first_layer(weights, transformed, sums) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2.
        unsafe { avx2::first_layer(weights, transformed, sums) };
        return;
    }
    #[cfg(target_feature = "simd128")]
    simd128::first_layer(weights, transformed, sums);
    #[cfg(not(target_feature = "simd128"))]
    first_layer_portable(weights, transformed, sums);
}

/// The first dense layer with the dot-product instruction: each nonzero
/// chunk's four inputs against its 32 outputs' weights, the even chunks and
/// the odd ones into separate sums, so that they need not wait on each
/// other. Inputs are at most 127, so they read as signed bytes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn first_layer_dotprod(weights: &[i8], transformed: &Transformed, sums: &mut [i32; FC0]) {
    use std::arch::aarch64::{
        int32x4_t, vaddq_s32, vdotq_s32, vdupq_n_s32, vld1q_dup_u32, vld1q_s8, vld1q_s32,
        vreinterpretq_s8_u32, vst1q_s32,
    };
    assert_eq!(weights.len(), CHUNKS * FC0 * 4);
    let [even, odd] = transformed.nonzero();
    let both = even.len().min(odd.len());
    let mut first = [vdupq_n_s32(0); FC0 / 4];
    let mut second = [vdupq_n_s32(0); FC0 / 4];
    // Adds a chunk's four inputs times its 32 outputs' weights to `totals`,
    // four outputs each.
    let products = |totals: &mut [int32x4_t; FC0 / 4], chunk: u16| {
        let chunk = usize::from(chunk);
        debug_assert!(chunk < CHUNKS);
        // SAFETY: `Transformed::nonzero()` only yields chunk indices below
        // `CHUNKS`, so the loads read 4 bytes inside `values` (aligned since
        // `values` is 64-byte aligned) and 128 inside `weights`.
        unsafe {
            let inputs = transformed.values.as_ptr().add(chunk * 4).cast();
            let x = vreinterpretq_s8_u32(vld1q_dup_u32(inputs));
            let rows = weights.as_ptr().add(chunk * FC0 * 4);
            for (row, total) in totals.iter_mut().enumerate() {
                *total = vdotq_s32(*total, vld1q_s8(rows.add(row * 16)), x);
            }
        }
    };
    for (&a, &b) in even[..both].iter().zip(&odd[..both]) {
        products(&mut first, a);
        products(&mut second, b);
    }
    for &chunk in even[both..].iter().chain(&odd[both..]) {
        products(&mut first, chunk);
    }
    for (row, (first, second)) in first.into_iter().zip(second).enumerate() {
        // SAFETY: `sums` has 32 values, four per row.
        unsafe {
            let sum = sums.as_mut_ptr().add(row * 4);
            vst1q_s32(sum, vaddq_s32(vld1q_s32(sum), vaddq_s32(first, second)));
        }
    }
}

#[cfg_attr(target_feature = "simd128", allow(dead_code))]
fn first_layer_portable(weights: &[i8], transformed: &Transformed, sums: &mut [i32; FC0]) {
    let [even, odd] = transformed.nonzero();
    for &chunk in even.iter().chain(odd) {
        let chunk = usize::from(chunk);
        let inputs = &transformed.values[chunk * 4..chunk * 4 + 4];
        let (rows, _) = weights[chunk * FC0 * 4..(chunk + 1) * FC0 * 4].as_chunks::<4>();
        for (sum, row) in sums.iter_mut().zip(rows) {
            *sum = sum.wrapping_add(dot(row, inputs));
        }
    }
}

/// The layers after the first dense one, from its sums: both its
/// activations, the second dense layer and both of its, and the output's
/// sum over all four, with the first layer's last two sums added and taken
/// away.
#[inline]
fn later_layers(stack: &Stack, sums: &[i32; FC0]) -> i32 {
    read_outputs(stack, sums, |_| ()).0
}

/// The same, with what `extra` makes of the activations that the output reads.
#[inline]
fn read_outputs<T>(
    stack: &Stack,
    sums: &[i32; FC0],
    extra: impl FnOnce(&[u8; LAST]) -> T,
) -> (i32, T) {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: the processor has the dot-product instructions.
        return unsafe { later_layers_dotprod(stack, sums, extra) };
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("avx512vnni")
    {
        // SAFETY: the processor has AVX-512BW + AVX-512VL + AVX-512VNNI.
        return unsafe { avx512::later_layers(stack, sums, extra) };
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2.
        return unsafe { avx2::later_layers(stack, sums, extra) };
    }
    #[cfg(target_feature = "simd128")]
    let dot = simd128::dot;
    let inputs = hidden(stack, sums, dot);
    (output(stack, sums, &inputs, dot), extra(&inputs))
}

#[cfg(test)]
fn later_layers_portable(stack: &Stack, sums: &[i32; FC0]) -> i32 {
    let inputs = hidden(stack, sums, dot);
    output(stack, sums, &inputs, dot)
}

/// Both activations of 32 `i32` sums into 64 bytes on NEON: `squared` first,
/// then `clipped` (`BITS` = 7 or 6, `SQ_SHIFT` = `2 * BITS + 7` = 21 or 19).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn activations_neon<const BITS: i32, const SQ_SHIFT: i32>(
    sums: &[i32; FC0],
    output: &mut [u8],
) {
    use std::arch::aarch64::{
        vcombine_u16, vdup_n_u8, vget_low_u16, vld1q_s32, vmin_u8, vmull_high_u16, vmull_u16,
        vqabsq_s16, vqmovn_high_s32, vqmovn_s32, vqmovn_u16, vqmovn_u32, vqmovun_s16,
        vreinterpretq_u16_s16, vshrq_n_s32, vshrq_n_u32, vst1_u8,
    };
    let sums_ptr = sums.as_ptr();
    let out_ptr = output.as_mut_ptr();
    // SAFETY: `sums` has 32 elements and `output` has 64 bytes.
    unsafe {
        let cap = vdup_n_u8(127);
        for eight in (0..FC0).step_by(8) {
            let s0 = vld1q_s32(sums_ptr.add(eight));
            let s1 = vld1q_s32(sums_ptr.add(eight + 4));
            let w16 = vqmovn_high_s32(vqmovn_s32(s0), s1);
            let u16 = vreinterpretq_u16_s16(vqabsq_s16(w16));
            let sq_lo = vqmovn_u32(vshrq_n_u32::<SQ_SHIFT>(vmull_u16(
                vget_low_u16(u16),
                vget_low_u16(u16),
            )));
            let sq_hi = vqmovn_u32(vshrq_n_u32::<SQ_SHIFT>(vmull_high_u16(u16, u16)));
            let sq8 = vmin_u8(vqmovn_u16(vcombine_u16(sq_lo, sq_hi)), cap);
            vst1_u8(out_ptr.add(eight), sq8);

            let c0 = vshrq_n_s32::<BITS>(s0);
            let c1 = vshrq_n_s32::<BITS>(s1);
            let c16 = vqmovn_high_s32(vqmovn_s32(c0), c1);
            let c8 = vmin_u8(vqmovun_s16(c16), cap);
            vst1_u8(out_ptr.add(FC0 + eight), c8);
        }
    }
}

/// `later_layers` with the dot-product instruction: vectorized activations,
/// 4-row unrolled `fc1` reusing the loaded 64-byte input vector, and 2-way
/// unrolled `fc2`. Inputs are at most 127, so they read as signed bytes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn later_layers_dotprod<T>(
    stack: &Stack,
    sums: &[i32; FC0],
    extra: impl FnOnce(&[u8; LAST]) -> T,
) -> (i32, T) {
    use std::arch::aarch64::{
        vaddq_s32, vaddvq_s32, vdotq_s32, vdupq_n_s32, vld1q_s8, vld1q_s32, vpaddq_s32, vst1q_s32,
    };
    assert_eq!(stack.w1.len(), FC1 * 2 * FC0);
    let mut inputs = [0u8; LAST];
    let mut second = [0i32; FC1];
    // SAFETY: `inputs` has `LAST` (128) bytes, `second` and `b1` have `FC1`
    // (32) elements, and `w1` has `FC1 * 64` bytes.
    let output = unsafe {
        activations_neon::<7, 21>(sums, &mut inputs[..2 * FC0]);
        let in_ptr = inputs.as_ptr().cast::<i8>();
        let x0 = vld1q_s8(in_ptr);
        let x1 = vld1q_s8(in_ptr.add(16));
        let x2 = vld1q_s8(in_ptr.add(32));
        let x3 = vld1q_s8(in_ptr.add(48));
        let zero = vdupq_n_s32(0);
        for four in 0..FC1 / 4 {
            let rows = stack.w1.as_ptr().add(four * 4 * 2 * FC0);
            let mut t = [zero; 4];
            for (r, acc) in t.iter_mut().enumerate() {
                let row = rows.add(r * 2 * FC0);
                let mut s = vdotq_s32(zero, vld1q_s8(row), x0);
                s = vdotq_s32(s, vld1q_s8(row.add(16)), x1);
                s = vdotq_s32(s, vld1q_s8(row.add(32)), x2);
                *acc = vdotq_s32(s, vld1q_s8(row.add(48)), x3);
            }
            let p01 = vpaddq_s32(t[0], t[1]);
            let p23 = vpaddq_s32(t[2], t[3]);
            let summed = vpaddq_s32(p01, p23);
            let bias = vld1q_s32(stack.b1.as_ptr().add(four * 4));
            vst1q_s32(second.as_mut_ptr().add(four * 4), vaddq_s32(summed, bias));
        }
        activations_neon::<6, 19>(&second, &mut inputs[2 * FC0..]);
        let w2 = stack.w2.as_ptr();
        let mut t0 = vdotq_s32(zero, vld1q_s8(w2), x0);
        let mut t1 = vdotq_s32(zero, vld1q_s8(w2.add(16)), x1);
        t0 = vdotq_s32(t0, vld1q_s8(w2.add(32)), x2);
        t1 = vdotq_s32(t1, vld1q_s8(w2.add(48)), x3);
        t0 = vdotq_s32(t0, vld1q_s8(w2.add(64)), vld1q_s8(in_ptr.add(64)));
        t1 = vdotq_s32(t1, vld1q_s8(w2.add(80)), vld1q_s8(in_ptr.add(80)));
        t0 = vdotq_s32(t0, vld1q_s8(w2.add(96)), vld1q_s8(in_ptr.add(96)));
        t1 = vdotq_s32(t1, vld1q_s8(w2.add(112)), vld1q_s8(in_ptr.add(112)));
        vaddvq_s32(vaddq_s32(t0, t1))
    };
    (
        stack
            .b2
            .wrapping_add(output)
            .wrapping_add(sums[FC0 - 2])
            .wrapping_sub(sums[FC0 - 1]),
        extra(&inputs),
    )
}

/// The activations of both hidden layers, which an output reads. `dot` gives
/// the sum of weights times inputs, of 64 or 128 each.
#[inline(always)]
fn hidden(stack: &Stack, sums: &[i32; FC0], dot: impl Fn(&[i8], &[u8]) -> i32) -> [u8; LAST] {
    let mut inputs = [0u8; LAST];
    let (first, second) = inputs.split_at_mut(2 * FC0);
    for (index, &sum) in sums.iter().enumerate() {
        first[index] = squared(sum, WEIGHT_SCALE_BITS + 1);
        first[FC0 + index] = clipped(sum, WEIGHT_SCALE_BITS + 1);
    }
    for index in 0..FC1 {
        let row = &stack.w1[index * 2 * FC0..(index + 1) * 2 * FC0];
        let sum = stack.b1[index].wrapping_add(dot(row, first));
        second[index] = squared(sum, WEIGHT_SCALE_BITS);
        second[FC1 + index] = clipped(sum, WEIGHT_SCALE_BITS);
    }
    inputs
}

#[inline(always)]
fn output(
    stack: &Stack,
    sums: &[i32; FC0],
    inputs: &[u8; LAST],
    dot: impl Fn(&[i8], &[u8]) -> i32,
) -> i32 {
    stack
        .b2
        .wrapping_add(dot(&stack.w2, inputs))
        .wrapping_add(sums[FC0 - 2])
        .wrapping_sub(sums[FC0 - 1])
}

#[inline(always)]
fn dot(weights: &[i8], inputs: &[u8]) -> i32 {
    weights
        .iter()
        .zip(inputs)
        .map(|(&weight, &input)| i32::from(weight) * i32::from(input))
        .fold(0, i32::wrapping_add)
}

/// A sum as the next layer reads it: over `2^bits`, clipped to 0-127.
fn clipped(sum: i32, bits: u32) -> u8 {
    (sum >> bits).clamp(0, 127) as u8
}

/// A sum's square as the next layer reads it: over `2^(2 bits + 7)`, at
/// most 127.
fn squared(sum: i32, bits: u32) -> u8 {
    ((i64::from(sum) * i64::from(sum)) >> (2 * bits + 7)).min(127) as u8
}

/// The kernels with AVX2, for processors that have it.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{
        __m256i, _mm_add_epi16, _mm_add_epi32, _mm_cvtsi32_si128, _mm_cvtsi128_si32,
        _mm_loadl_epi64, _mm_loadu_si128, _mm_set1_epi16, _mm_shuffle_epi32, _mm_storel_epi64,
        _mm_storeu_si128, _mm256_add_epi16, _mm256_add_epi32, _mm256_castsi256_ps,
        _mm256_castsi256_si128, _mm256_cmpeq_epi32, _mm256_cvtepi8_epi16, _mm256_extracti128_si256,
        _mm256_hadd_epi32, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16,
        _mm256_max_epi8, _mm256_max_epi16, _mm256_min_epi16, _mm256_movemask_ps,
        _mm256_mulhi_epi16, _mm256_packs_epi16, _mm256_packs_epi32, _mm256_packus_epi16,
        _mm256_permute4x64_epi64, _mm256_permutevar8x32_epi32, _mm256_set1_epi16,
        _mm256_set1_epi32, _mm256_setr_epi32, _mm256_setzero_si256, _mm256_slli_epi16,
        _mm256_sra_epi32, _mm256_srl_epi16, _mm256_storeu_si256, _mm256_sub_epi16,
    };

    use super::{
        CHUNKS, FC0, FC1, INPUTS, LAST, SET_BITS, SET_COUNTS, Stack, Transformed, WEIGHT_SCALE_BITS,
    };

    /// Sixteen weights as values.
    ///
    /// # Safety
    ///
    /// The processor must have AVX2, and sixteen bytes at `row` be readable.
    #[target_feature(enable = "avx2")]
    unsafe fn widened(row: *const i8) -> __m256i {
        // SAFETY: the load reads sixteen bytes at `row`.
        unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(row.cast())) }
    }

    /// `change_rows`, 128 values at a time in eight registers.
    ///
    /// # Safety
    ///
    /// The processor must have AVX2, and every row lie inside `weights`, as
    /// H weights from the row times H.
    #[target_feature(enable = "avx2")]
    pub unsafe fn change_rows<const H: usize>(
        weights: &[i8],
        from: &[i16; H],
        to: &mut [i16; H],
        removed: &[u32],
        added: &[u32],
    ) {
        // SAFETY: the caller keeps every row inside `weights`; the loads and
        // stores need no alignment.
        unsafe {
            change_rows_in_tiles!(
                H,
                16,
                8,
                _mm256_loadu_si256,
                _mm256_storeu_si256,
                _mm256_add_epi16,
                _mm256_sub_epi16,
                widened,
                weights,
                from,
                to,
                removed,
                added
            );
        }
    }

    /// Fused `products` + `Transformed::list_half`, 32 outputs at a time,
    /// avoiding a second pass over `out.values`.
    ///
    /// # Safety
    ///
    /// The processor must have AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn transform_pair<const H: usize>(
        sides: [(&[i16; H], &[i16; H]); 2],
        out: &mut Transformed,
    ) {
        let (floor, ceiling) = (_mm256_setzero_si256(), _mm256_set1_epi16(255));
        let mut counts = [0usize; 2];
        // SAFETY: `H <= INPUTS` and `H.is_multiple_of(64)`, so all loads read
        // inside `sides[half]` and all stores stay within `out.values` and
        // `out.chunks`.
        unsafe {
            for (half, (piece_squares, threats)) in sides.into_iter().enumerate() {
                let values_ptr = out.values.as_mut_ptr();
                let (ps, th) = (piece_squares.as_ptr(), threats.as_ptr());
                let base_group = half * (INPUTS / 64);
                let value = |at: usize| {
                    let sum = _mm256_add_epi16(
                        _mm256_loadu_si256(ps.add(at).cast()),
                        _mm256_loadu_si256(th.add(at).cast()),
                    );
                    _mm256_min_epi16(_mm256_max_epi16(sum, floor), ceiling)
                };
                let product = |at: usize| {
                    _mm256_mulhi_epi16(_mm256_slli_epi16::<7>(value(at)), value(at + H / 2))
                };
                for at in (0..H / 2).step_by(32) {
                    let packed = _mm256_packus_epi16(product(at), product(at + 16));
                    let ordered = _mm256_permute4x64_epi64::<0b11_01_10_00>(packed);
                    let group = base_group + at / 32;
                    _mm256_storeu_si256(values_ptr.add(group * 32).cast(), ordered);
                    let zeros = _mm256_cmpeq_epi32(ordered, floor);
                    let byte = !_mm256_movemask_ps(_mm256_castsi256_ps(zeros)) as usize & 0xff;
                    let base = _mm_set1_epi16((group * 8) as i16);
                    for (parity, count) in counts.iter_mut().enumerate() {
                        let bits = _mm_loadl_epi64(SET_BITS[byte][parity].as_ptr().cast());
                        let dst = out.chunks[parity].as_mut_ptr().add(*count);
                        _mm_storel_epi64(dst.cast(), _mm_add_epi16(bits, base));
                        *count += usize::from(SET_COUNTS[byte][parity]);
                    }
                }
                if H < INPUTS {
                    out.values[half * (INPUTS / 2) + H / 2..(half + 1) * (INPUTS / 2)].fill(0);
                }
            }
        }
        out.counts = counts;
    }

    /// Fused `products_single` + `Transformed::list_half`, 32 outputs at a
    /// time, avoiding a second pass over `out.values`.
    ///
    /// # Safety
    ///
    /// The processor must have AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn transform_single<const H: usize>(sides: [&[i16; H]; 2], out: &mut Transformed) {
        let (floor, ceiling) = (_mm256_setzero_si256(), _mm256_set1_epi16(255));
        let mut counts = [0usize; 2];
        // SAFETY: `H <= INPUTS` and `H.is_multiple_of(64)`, so all loads read
        // inside `sides[half]` and all stores stay within `out.values` and
        // `out.chunks`.
        unsafe {
            for (half, side) in sides.into_iter().enumerate() {
                let values_ptr = out.values.as_mut_ptr();
                let values = side.as_ptr();
                let base_group = half * (INPUTS / 64);
                let value = |at: usize| {
                    let v = _mm256_loadu_si256(values.add(at).cast());
                    _mm256_min_epi16(_mm256_max_epi16(v, floor), ceiling)
                };
                let product = |at: usize| {
                    _mm256_mulhi_epi16(_mm256_slli_epi16::<7>(value(at)), value(at + H / 2))
                };
                for at in (0..H / 2).step_by(32) {
                    let packed = _mm256_packus_epi16(product(at), product(at + 16));
                    let ordered = _mm256_permute4x64_epi64::<0b11_01_10_00>(packed);
                    let group = base_group + at / 32;
                    _mm256_storeu_si256(values_ptr.add(group * 32).cast(), ordered);
                    let zeros = _mm256_cmpeq_epi32(ordered, floor);
                    let byte = !_mm256_movemask_ps(_mm256_castsi256_ps(zeros)) as usize & 0xff;
                    let base = _mm_set1_epi16((group * 8) as i16);
                    for (parity, count) in counts.iter_mut().enumerate() {
                        let bits = _mm_loadl_epi64(SET_BITS[byte][parity].as_ptr().cast());
                        let dst = out.chunks[parity].as_mut_ptr().add(*count);
                        _mm_storel_epi64(dst.cast(), _mm_add_epi16(bits, base));
                        *count += usize::from(SET_COUNTS[byte][parity]);
                    }
                }
                if H < INPUTS {
                    out.values[half * (INPUTS / 2) + H / 2..(half + 1) * (INPUTS / 2)].fill(0);
                }
            }
        }
        out.counts = counts;
    }

    /// `first_layer`: each nonzero chunk's four inputs, repeated, against its
    /// 32 outputs' weights, eight outputs a register, the even chunks and the
    /// odd ones into separate sums, so that they need not wait on each other.
    /// Inputs are at most 127, so the products' pairs fit 16 bits.
    ///
    /// # Safety
    ///
    /// The processor must have AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn first_layer(weights: &[i8], transformed: &Transformed, sums: &mut [i32; FC0]) {
        assert_eq!(weights.len(), CHUNKS * FC0 * 4);
        let [even, odd] = transformed.nonzero();
        let both = even.len().min(odd.len());
        let mut first = [_mm256_setzero_si256(); FC0 / 8];
        let mut second = [_mm256_setzero_si256(); FC0 / 8];
        let ones = _mm256_set1_epi16(1);
        // Adds a chunk's four inputs times its 32 outputs' weights to
        // `totals`, eight outputs each: the products summed in pairs, then
        // the pairs in fours.
        let products = |totals: &mut [__m256i; FC0 / 8], chunk: u16| {
            let chunk = usize::from(chunk);
            debug_assert!(chunk < CHUNKS);
            // SAFETY: `Transformed::nonzero()` only yields chunk indices below
            // `CHUNKS`, so the loads read 4 bytes inside `values` and 128 inside
            // `weights`.
            unsafe {
                let inputs = transformed.values.as_ptr().add(chunk * 4).cast::<i32>();
                let x = _mm256_set1_epi32(inputs.read_unaligned());
                let rows = weights.as_ptr().add(chunk * FC0 * 4);
                for (eight, total) in totals.iter_mut().enumerate() {
                    let row = _mm256_loadu_si256(rows.add(eight * 32).cast());
                    let pairs = _mm256_maddubs_epi16(x, row);
                    *total = _mm256_add_epi32(*total, _mm256_madd_epi16(pairs, ones));
                }
            }
        };
        for (&a, &b) in even[..both].iter().zip(&odd[..both]) {
            products(&mut first, a);
            products(&mut second, b);
        }
        for &chunk in even[both..].iter().chain(&odd[both..]) {
            products(&mut first, chunk);
        }
        for (eight, (first, second)) in first.into_iter().zip(second).enumerate() {
            // SAFETY: `sums` has 32 values, eight per register.
            unsafe {
                let at = sums.as_mut_ptr().add(eight * 8).cast::<__m256i>();
                let total = _mm256_add_epi32(first, second);
                _mm256_storeu_si256(at, _mm256_add_epi32(_mm256_loadu_si256(at), total));
            }
        }
    }

    /// `later_layers`: the activations of 32 sums at a time, and the dense
    /// layers 32 inputs at a time, their products with the weights summed in
    /// pairs, then the pairs in fours, as `first_layer` takes them; four
    /// outputs' fours are added up across registers.
    ///
    /// # Safety
    ///
    /// The processor must have AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn later_layers<T>(
        stack: &Stack,
        sums: &[i32; FC0],
        extra: impl FnOnce(&[u8; LAST]) -> T,
    ) -> (i32, T) {
        assert!(stack.w1.len() == FC1 * 2 * FC0);
        let ones = _mm256_set1_epi16(1);
        let mut inputs = [0u8; LAST];
        let mut second = [0i32; FC1];
        // SAFETY: `sums` and `second` hold 32 values, `inputs` and `w2` 128
        // bytes, of which each layer's activations take 64, and each row of
        // `w1` 64.
        let total = unsafe {
            let fours = |inputs: *const u8, weights: *const i8| {
                let pairs = _mm256_maddubs_epi16(
                    _mm256_loadu_si256(inputs.cast()),
                    _mm256_loadu_si256(weights.cast()),
                );
                _mm256_madd_epi16(pairs, ones)
            };
            activations(sums.as_ptr(), WEIGHT_SCALE_BITS + 1, inputs.as_mut_ptr());
            for four in 0..FC1 / 4 {
                let rows = stack.w1.as_ptr().add(four * 4 * 2 * FC0);
                let row = |index: usize| {
                    let weights = rows.add(index * 2 * FC0);
                    _mm256_add_epi32(
                        fours(inputs.as_ptr(), weights),
                        fours(inputs.as_ptr().add(32), weights.add(32)),
                    )
                };
                let outputs = _mm256_hadd_epi32(
                    _mm256_hadd_epi32(row(0), row(1)),
                    _mm256_hadd_epi32(row(2), row(3)),
                );
                let outputs = _mm_add_epi32(
                    _mm256_castsi256_si128(outputs),
                    _mm256_extracti128_si256::<1>(outputs),
                );
                let biases = _mm_loadu_si128(stack.b1.as_ptr().add(four * 4).cast());
                let at = second.as_mut_ptr().add(four * 4);
                _mm_storeu_si128(at.cast(), _mm_add_epi32(outputs, biases));
            }
            activations(
                second.as_ptr(),
                WEIGHT_SCALE_BITS,
                inputs.as_mut_ptr().add(2 * FC0),
            );
            let mut total = _mm256_setzero_si256();
            for at in (0..LAST).step_by(32) {
                let products = fours(inputs.as_ptr().add(at), stack.w2.as_ptr().add(at));
                total = _mm256_add_epi32(total, products);
            }
            total
        };
        let halves = _mm_add_epi32(
            _mm256_castsi256_si128(total),
            _mm256_extracti128_si256::<1>(total),
        );
        let pairs = _mm_add_epi32(halves, _mm_shuffle_epi32::<0b01_00_11_10>(halves));
        let output = _mm_cvtsi128_si32(_mm_add_epi32(
            pairs,
            _mm_shuffle_epi32::<0b10_11_00_01>(pairs),
        ));
        (
            stack
                .b2
                .wrapping_add(output)
                .wrapping_add(sums[FC0 - 2])
                .wrapping_sub(sums[FC0 - 1]),
            extra(&inputs),
        )
    }

    /// Both activations of 32 sums, into 64 bytes: `squared`'s, then
    /// `clipped`'s. The sums are first saturated to 16 bits, beyond which a
    /// square is over 127 and a clipped sum 127 or 0 anyway; a square's high
    /// 16 bits are then shifted down, and saturation to a byte clips.
    ///
    /// # Safety
    ///
    /// The processor must have AVX2, 32 values be readable at `sums` and 64
    /// bytes writable at `output`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn activations(sums: *const i32, bits: u32, output: *mut u8) {
        // Packing keeps to each 128-bit half, so the bytes come out as the
        // four registers' first fours, then their second fours.
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let by_bits = _mm_cvtsi32_si128(bits as i32);
        let by_square = _mm_cvtsi32_si128(2 * bits as i32 + 7 - 16);
        // SAFETY: the loads read 32 values at `sums`, and the stores write
        // 64 bytes at `output`.
        unsafe {
            let sum = |eight: usize| _mm256_loadu_si256(sums.add(eight * 8).cast());
            let squares = |first: __m256i, second: __m256i| {
                let words = _mm256_packs_epi32(first, second);
                _mm256_srl_epi16(_mm256_mulhi_epi16(words, words), by_square)
            };
            let squared = _mm256_packs_epi16(squares(sum(0), sum(1)), squares(sum(2), sum(3)));
            let shifted = |eight: usize| _mm256_sra_epi32(sum(eight), by_bits);
            let clipped = _mm256_max_epi8(
                _mm256_packs_epi16(
                    _mm256_packs_epi32(shifted(0), shifted(1)),
                    _mm256_packs_epi32(shifted(2), shifted(3)),
                ),
                _mm256_setzero_si256(),
            );
            _mm256_storeu_si256(output.cast(), _mm256_permutevar8x32_epi32(squared, order));
            _mm256_storeu_si256(
                output.add(32).cast(),
                _mm256_permutevar8x32_epi32(clipped, order),
            );
        }
    }
}

/// The kernels with AVX-512BW + AVX-512VL (and AVX-512VNNI for dense layers),
/// chosen at run time on x86-64 processors that support them.
#[cfg(target_arch = "x86_64")]
mod avx512 {
    use std::arch::x86_64::{
        __m512i, _MM_HINT_T0, _mm_add_epi16, _mm_add_epi32, _mm_loadl_epi64, _mm_loadu_si128,
        _mm_prefetch, _mm_set1_epi16, _mm_storel_epi64, _mm_storeu_si128, _mm256_add_epi32,
        _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_hadd_epi32, _mm256_loadu_si256,
        _mm512_add_epi16, _mm512_add_epi32, _mm512_castsi512_si256, _mm512_cmpneq_epi32_mask,
        _mm512_cvtepi8_epi16, _mm512_dpbusd_epi32, _mm512_extracti64x4_epi64, _mm512_loadu_si512,
        _mm512_max_epi16, _mm512_min_epi16, _mm512_mulhi_epi16, _mm512_packus_epi16,
        _mm512_permutexvar_epi64, _mm512_reduce_add_epi32, _mm512_set_epi64, _mm512_set1_epi16,
        _mm512_set1_epi32, _mm512_setzero_si512, _mm512_slli_epi16, _mm512_storeu_si512,
        _mm512_sub_epi16,
    };

    use super::{
        CHUNKS, FC0, FC1, INPUTS, LAST, SET_BITS, SET_COUNTS, Stack, Transformed,
        WEIGHT_SCALE_BITS, avx2,
    };

    #[target_feature(enable = "avx512bw,avx512vl")]
    #[inline]
    unsafe fn widened(row: *const i8) -> __m512i {
        // SAFETY: the load reads 32 bytes at `row`.
        unsafe { _mm512_cvtepi8_epi16(_mm256_loadu_si256(row.cast())) }
    }

    #[target_feature(enable = "avx512bw,avx512vl")]
    #[inline]
    unsafe fn change_rows_tiled<const H: usize, const REGS: usize>(
        weights: &[i8],
        from: &[i16; H],
        to: &mut [i16; H],
        removed: &[u32],
        added: &[u32],
    ) {
        const LANES: usize = 32;
        debug_assert!(H.is_multiple_of(LANES * REGS));
        let (weights_ptr, from_ptr, to_ptr) = (weights.as_ptr(), from.as_ptr(), to.as_mut_ptr());
        // SAFETY: caller keeps every row inside `weights`.
        unsafe {
            for tile in (0..H).step_by(LANES * REGS) {
                let mut sums = [_mm512_loadu_si512(from_ptr.add(tile).cast()); REGS];
                for (r, sum) in sums.iter_mut().enumerate().skip(1) {
                    *sum = _mm512_loadu_si512(from_ptr.add(tile + r * LANES).cast());
                }
                for (i, &row) in removed.iter().enumerate() {
                    if let Some(&next) = removed.get(i + 1) {
                        let p = weights_ptr.add(next as usize * H + tile);
                        _mm_prefetch(p.cast(), _MM_HINT_T0);
                        _mm_prefetch(p.add(64).cast(), _MM_HINT_T0);
                    }
                    let row = weights_ptr.add(row as usize * H + tile);
                    for (r, sum) in sums.iter_mut().enumerate() {
                        *sum = _mm512_sub_epi16(*sum, widened(row.add(r * LANES)));
                    }
                }
                for (i, &row) in added.iter().enumerate() {
                    if let Some(&next) = added.get(i + 1) {
                        let p = weights_ptr.add(next as usize * H + tile);
                        _mm_prefetch(p.cast(), _MM_HINT_T0);
                        _mm_prefetch(p.add(64).cast(), _MM_HINT_T0);
                    }
                    let row = weights_ptr.add(row as usize * H + tile);
                    for (r, sum) in sums.iter_mut().enumerate() {
                        *sum = _mm512_add_epi16(*sum, widened(row.add(r * LANES)));
                    }
                }
                for (r, sum) in sums.iter().enumerate() {
                    _mm512_storeu_si512(to_ptr.add(tile + r * LANES).cast(), *sum);
                }
            }
        }
    }

    /// `change_rows` with AVX-512BW: 512 values per tile (16 ZMM registers,
    /// only 2 tiles for `H = 1024`) when `H` is a multiple of 512, else 128.
    ///
    /// # Safety
    ///
    /// The processor must have AVX-512BW + AVX-512VL, and every row must lie
    /// inside `weights`.
    #[target_feature(enable = "avx512bw,avx512vl")]
    pub unsafe fn change_rows<const H: usize>(
        weights: &[i8],
        from: &[i16; H],
        to: &mut [i16; H],
        removed: &[u32],
        added: &[u32],
    ) {
        // SAFETY: caller guarantees AVX-512BW + AVX-512VL and valid row bounds.
        unsafe {
            if H.is_multiple_of(512) {
                change_rows_tiled::<H, 16>(weights, from, to, removed, added);
            } else {
                change_rows_tiled::<H, 4>(weights, from, to, removed, added);
            }
        }
    }

    /// Fused `products` + `Transformed::list_half`, 64 outputs at a time with
    /// AVX-512BW and 1-instruction `_mm512_cmpneq_epi32_mask`.
    ///
    /// # Safety
    ///
    /// The processor must have AVX-512BW + AVX-512VL.
    #[target_feature(enable = "avx512bw,avx512vl")]
    pub unsafe fn transform_pair<const H: usize>(
        sides: [(&[i16; H], &[i16; H]); 2],
        out: &mut Transformed,
    ) {
        if !(H / 2).is_multiple_of(64) {
            // SAFETY: AVX-512BW implies AVX2.
            unsafe { avx2::transform_pair(sides, out) };
            return;
        }
        let (floor, ceiling) = (_mm512_setzero_si512(), _mm512_set1_epi16(255));
        let perm = _mm512_set_epi64(7, 5, 3, 1, 6, 4, 2, 0);
        let mut counts = [0usize; 2];
        // SAFETY: `H / 2` is a multiple of 64 and `H <= INPUTS`.
        unsafe {
            for (half, (piece_squares, threats)) in sides.into_iter().enumerate() {
                let values_ptr = out.values.as_mut_ptr();
                let (ps, th) = (piece_squares.as_ptr(), threats.as_ptr());
                let base_group = half * (INPUTS / 64);
                let value = |at: usize| {
                    let sum = _mm512_add_epi16(
                        _mm512_loadu_si512(ps.add(at).cast()),
                        _mm512_loadu_si512(th.add(at).cast()),
                    );
                    _mm512_min_epi16(_mm512_max_epi16(sum, floor), ceiling)
                };
                let product = |at: usize| {
                    _mm512_mulhi_epi16(_mm512_slli_epi16::<7>(value(at)), value(at + H / 2))
                };
                for at in (0..H / 2).step_by(64) {
                    let packed = _mm512_packus_epi16(product(at), product(at + 32));
                    let ordered = _mm512_permutexvar_epi64(perm, packed);
                    let group = base_group + at / 32;
                    _mm512_storeu_si512(values_ptr.add(group * 32).cast(), ordered);
                    let mask = _mm512_cmpneq_epi32_mask(ordered, floor);
                    for (sub, byte) in [(0usize, (mask & 0xff) as usize), (1, (mask >> 8) as usize)]
                    {
                        let base = _mm_set1_epi16(((group + sub) * 8) as i16);
                        for (parity, count) in counts.iter_mut().enumerate() {
                            let bits = _mm_loadl_epi64(SET_BITS[byte][parity].as_ptr().cast());
                            let dst = out.chunks[parity].as_mut_ptr().add(*count);
                            _mm_storel_epi64(dst.cast(), _mm_add_epi16(bits, base));
                            *count += usize::from(SET_COUNTS[byte][parity]);
                        }
                    }
                }
                if H < INPUTS {
                    out.values[half * (INPUTS / 2) + H / 2..(half + 1) * (INPUTS / 2)].fill(0);
                }
            }
        }
        out.counts = counts;
    }

    /// Fused `products_single` + `Transformed::list_half`, 64 outputs at a
    /// time with AVX-512BW and 1-instruction `_mm512_cmpneq_epi32_mask`.
    ///
    /// # Safety
    ///
    /// The processor must have AVX-512BW + AVX-512VL.
    #[target_feature(enable = "avx512bw,avx512vl")]
    pub unsafe fn transform_single<const H: usize>(sides: [&[i16; H]; 2], out: &mut Transformed) {
        if !(H / 2).is_multiple_of(64) {
            // SAFETY: AVX-512BW implies AVX2.
            unsafe { avx2::transform_single(sides, out) };
            return;
        }
        let (floor, ceiling) = (_mm512_setzero_si512(), _mm512_set1_epi16(255));
        let perm = _mm512_set_epi64(7, 5, 3, 1, 6, 4, 2, 0);
        let mut counts = [0usize; 2];
        // SAFETY: `H / 2` is a multiple of 64 and `H <= INPUTS`.
        unsafe {
            for (half, side) in sides.into_iter().enumerate() {
                let values_ptr = out.values.as_mut_ptr();
                let values = side.as_ptr();
                let base_group = half * (INPUTS / 64);
                let value = |at: usize| {
                    let v = _mm512_loadu_si512(values.add(at).cast());
                    _mm512_min_epi16(_mm512_max_epi16(v, floor), ceiling)
                };
                let product = |at: usize| {
                    _mm512_mulhi_epi16(_mm512_slli_epi16::<7>(value(at)), value(at + H / 2))
                };
                for at in (0..H / 2).step_by(64) {
                    let packed = _mm512_packus_epi16(product(at), product(at + 32));
                    let ordered = _mm512_permutexvar_epi64(perm, packed);
                    let group = base_group + at / 32;
                    _mm512_storeu_si512(values_ptr.add(group * 32).cast(), ordered);
                    let mask = _mm512_cmpneq_epi32_mask(ordered, floor);
                    for (sub, byte) in [(0usize, (mask & 0xff) as usize), (1, (mask >> 8) as usize)]
                    {
                        let base = _mm_set1_epi16(((group + sub) * 8) as i16);
                        for (parity, count) in counts.iter_mut().enumerate() {
                            let bits = _mm_loadl_epi64(SET_BITS[byte][parity].as_ptr().cast());
                            let dst = out.chunks[parity].as_mut_ptr().add(*count);
                            _mm_storel_epi64(dst.cast(), _mm_add_epi16(bits, base));
                            *count += usize::from(SET_COUNTS[byte][parity]);
                        }
                    }
                }
                if H < INPUTS {
                    out.values[half * (INPUTS / 2) + H / 2..(half + 1) * (INPUTS / 2)].fill(0);
                }
            }
        }
        out.counts = counts;
    }

    /// `first_layer` with AVX-512VNNI (`vpdpbusd`): 2 instructions per nonzero
    /// chunk across all 32 outputs, split into independent even/odd sums.
    ///
    /// # Safety
    ///
    /// The processor must have AVX-512BW + AVX-512VL + AVX-512VNNI.
    #[target_feature(enable = "avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn first_layer(weights: &[i8], transformed: &Transformed, sums: &mut [i32; FC0]) {
        assert_eq!(weights.len(), CHUNKS * FC0 * 4);
        let [even, odd] = transformed.nonzero();
        let both = even.len().min(odd.len());
        let zero = _mm512_setzero_si512();
        let mut first = [zero; FC0 / 16];
        let mut second = [zero; FC0 / 16];
        let products = |totals: &mut [__m512i; FC0 / 16], chunk: u16| {
            let chunk = usize::from(chunk);
            debug_assert!(chunk < CHUNKS);
            // SAFETY: `chunk < CHUNKS`, so loads stay within `values` and `weights`.
            unsafe {
                let inputs = transformed.values.as_ptr().add(chunk * 4).cast::<i32>();
                let x = _mm512_set1_epi32(inputs.read_unaligned());
                let rows = weights.as_ptr().add(chunk * FC0 * 4);
                totals[0] = _mm512_dpbusd_epi32(totals[0], x, _mm512_loadu_si512(rows.cast()));
                totals[1] =
                    _mm512_dpbusd_epi32(totals[1], x, _mm512_loadu_si512(rows.add(64).cast()));
            }
        };
        for (&a, &b) in even[..both].iter().zip(&odd[..both]) {
            products(&mut first, a);
            products(&mut second, b);
        }
        for &chunk in even[both..].iter().chain(&odd[both..]) {
            products(&mut first, chunk);
        }
        for (idx, (a, b)) in first.into_iter().zip(second).enumerate() {
            // SAFETY: `sums` has `FC0 = 32` `i32`s (two 16-lane ZMM stores).
            unsafe {
                let at = sums.as_mut_ptr().add(idx * 16);
                let total = _mm512_add_epi32(a, b);
                _mm512_storeu_si512(
                    at.cast(),
                    _mm512_add_epi32(_mm512_loadu_si512(at.cast()), total),
                );
            }
        }
    }

    /// `later_layers` with AVX-512VNNI: 1 `vpdpbusd` per 64-byte `fc1` row and
    /// 2 `vpdpbusd` for `fc2`.
    ///
    /// # Safety
    ///
    /// The processor must have AVX-512BW + AVX-512VL + AVX-512VNNI.
    #[target_feature(enable = "avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn later_layers<T>(
        stack: &Stack,
        sums: &[i32; FC0],
        extra: impl FnOnce(&[u8; LAST]) -> T,
    ) -> (i32, T) {
        assert!(stack.w1.len() == FC1 * 2 * FC0);
        let zero = _mm512_setzero_si512();
        let mut inputs = [0u8; LAST];
        let mut second = [0i32; FC1];
        // SAFETY: `sums`/`second` hold 32 `i32`s, `inputs`/`w2` hold 128 bytes,
        // and each row of `w1` holds 64 bytes.
        let output = unsafe {
            avx2::activations(sums.as_ptr(), WEIGHT_SCALE_BITS + 1, inputs.as_mut_ptr());
            let x = _mm512_loadu_si512(inputs.as_ptr().cast());
            let fold = |v: __m512i| {
                _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v))
            };
            for four in 0..FC1 / 4 {
                let rows = stack.w1.as_ptr().add(four * 4 * 2 * FC0);
                let r0 = fold(_mm512_dpbusd_epi32(
                    zero,
                    x,
                    _mm512_loadu_si512(rows.cast()),
                ));
                let r1 = fold(_mm512_dpbusd_epi32(
                    zero,
                    x,
                    _mm512_loadu_si512(rows.add(64).cast()),
                ));
                let r2 = fold(_mm512_dpbusd_epi32(
                    zero,
                    x,
                    _mm512_loadu_si512(rows.add(128).cast()),
                ));
                let r3 = fold(_mm512_dpbusd_epi32(
                    zero,
                    x,
                    _mm512_loadu_si512(rows.add(192).cast()),
                ));
                let outputs =
                    _mm256_hadd_epi32(_mm256_hadd_epi32(r0, r1), _mm256_hadd_epi32(r2, r3));
                let outputs = _mm_add_epi32(
                    _mm256_castsi256_si128(outputs),
                    _mm256_extracti128_si256::<1>(outputs),
                );
                let biases = _mm_loadu_si128(stack.b1.as_ptr().add(four * 4).cast());
                let at = second.as_mut_ptr().add(four * 4);
                _mm_storeu_si128(at.cast(), _mm_add_epi32(outputs, biases));
            }
            avx2::activations(
                second.as_ptr(),
                WEIGHT_SCALE_BITS,
                inputs.as_mut_ptr().add(2 * FC0),
            );
            let w2 = stack.w2.as_ptr();
            let t0 = _mm512_dpbusd_epi32(zero, x, _mm512_loadu_si512(w2.cast()));
            let x1 = _mm512_loadu_si512(inputs.as_ptr().add(64).cast());
            let t = _mm512_dpbusd_epi32(t0, x1, _mm512_loadu_si512(w2.add(64).cast()));
            _mm512_reduce_add_epi32(t)
        };
        (
            stack
                .b2
                .wrapping_add(output)
                .wrapping_add(sums[FC0 - 2])
                .wrapping_sub(sums[FC0 - 1]),
            extra(&inputs),
        )
    }
}

/// The kernels with WebAssembly's 128-bit SIMD, which browsers run on any
/// processor, for the browser build: what NEON does on aarch64. It has no
/// dot product of bytes, so products are taken in 16 bits, of inputs at most
/// 127 and weights that are signed bytes: every product and sum is exact,
/// and the results are the portable code's.
#[cfg(target_feature = "simd128")]
mod simd128 {
    use std::arch::wasm32::{
        i16x8_add, i16x8_max, i16x8_min, i16x8_mul, i16x8_splat, i32x4_add, i32x4_extract_lane,
        i32x4_shuffle, i32x4_splat, u8x16_narrow_i16x8, u16x8_shr, v128, v128_load,
        v128_load32_splat, v128_store,
    };

    use super::{CHUNKS, FC0, INPUTS, Transformed};

    /// `products`, sixteen outputs at a time: the clipped values' products
    /// fit 16 bits without a sign.
    pub fn products<const H: usize>(
        piece_squares: &[i16; H],
        threats: &[i16; H],
        output: &mut [u8; INPUTS / 2],
    ) {
        let (floor, ceiling) = (i16x8_splat(0), i16x8_splat(255));
        let (piece_squares, threats) = (piece_squares.as_ptr(), threats.as_ptr());
        // SAFETY: the loads read eight values inside each part, from an
        // index below H / 2 or one H / 2 on, and the store writes sixteen
        // bytes inside `output`, whose places are no fewer.
        unsafe {
            let value = |at: usize| {
                let sum = i16x8_add(
                    v128_load(piece_squares.add(at).cast()),
                    v128_load(threats.add(at).cast()),
                );
                i16x8_min(i16x8_max(sum, floor), ceiling)
            };
            let product = |at: usize| u16x8_shr(i16x8_mul(value(at), value(at + H / 2)), 9);
            for at in (0..H / 2).step_by(16) {
                let bytes = u8x16_narrow_i16x8(product(at), product(at + 8));
                v128_store(output.as_mut_ptr().add(at).cast(), bytes);
            }
        }
    }

    /// `products_single`, 16 outputs at a time, without adding a second array.
    pub fn products_single<const H: usize>(values: &[i16; H], output: &mut [u8; INPUTS / 2]) {
        let (floor, ceiling) = (i16x8_splat(0), i16x8_splat(255));
        let values = values.as_ptr();
        // SAFETY: the loads read eight values inside `values`, from an index
        // below H / 2 or one H / 2 on, and the store writes sixteen bytes
        // inside `output`, whose places are no fewer.
        unsafe {
            let value = |at: usize| {
                let v = v128_load(values.add(at).cast());
                i16x8_min(i16x8_max(v, floor), ceiling)
            };
            let product = |at: usize| u16x8_shr(i16x8_mul(value(at), value(at + H / 2)), 9);
            for at in (0..H / 2).step_by(16) {
                let bytes = u8x16_narrow_i16x8(product(at), product(at + 8));
                v128_store(output.as_mut_ptr().add(at).cast(), bytes);
            }
        }
    }

    /// `first_layer`: each nonzero chunk's four inputs, widened to 16 bits
    /// and repeated, against its 32 outputs' weights in two passes of 16
    /// outputs (eight accumulator registers at a time, four pairs); each
    /// output's two half sums are added at the end of its pass.
    #[cfg(not(target_feature = "relaxed-simd"))]
    pub fn first_layer(weights: &[i8], transformed: &Transformed, sums: &mut [i32; FC0]) {
        use std::arch::wasm32::{
            i16x8_extend_high_i8x16, i16x8_extend_low_i8x16, i32x4_dot_i16x8,
            u16x8_extend_low_u8x16,
        };
        assert_eq!(weights.len(), CHUNKS * FC0 * 4);
        let lists = transformed.nonzero();
        for base_row in [0usize, FC0 / 8] {
            let mut totals = [[i32x4_splat(0); 2]; FC0 / 8];
            for list in lists {
                for &chunk in list {
                    let chunk = usize::from(chunk);
                    debug_assert!(chunk < CHUNKS);
                    // SAFETY: `Transformed::nonzero()` only yields chunk indices
                    // below `CHUNKS`, so its four inputs lie inside `values` and
                    // its 128 weights inside `weights`.
                    unsafe {
                        let inputs =
                            v128_load32_splat(transformed.values.as_ptr().add(chunk * 4).cast());
                        let x = u16x8_extend_low_u8x16(inputs);
                        let rows = weights.as_ptr().add(chunk * FC0 * 4 + base_row * 16);
                        for (row, [low, high]) in totals.iter_mut().enumerate() {
                            let w = v128_load(rows.add(row * 16).cast());
                            *low = i32x4_add(*low, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w), x));
                            *high =
                                i32x4_add(*high, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w), x));
                        }
                    }
                }
            }
            for (row, [low, high]) in totals.into_iter().enumerate() {
                let sum = i32x4_add(
                    i32x4_shuffle::<0, 2, 4, 6>(low, high),
                    i32x4_shuffle::<1, 3, 5, 7>(low, high),
                );
                // SAFETY: `sums` has 32 values, four per row.
                unsafe {
                    let at = sums.as_mut_ptr().add((base_row + row) * 4).cast::<v128>();
                    v128_store(at, i32x4_add(v128_load(at), sum));
                }
            }
        }
    }

    /// `first_layer` with relaxed SIMD's dot product of bytes: each nonzero
    /// chunk's four inputs, repeated, against its 32 outputs' weights, four
    /// outputs a register, the even chunks and the odd ones into separate
    /// sums, as NEON does. The inputs are at most 127, where the product is
    /// exact in every implementation.
    #[cfg(target_feature = "relaxed-simd")]
    pub fn first_layer(weights: &[i8], transformed: &Transformed, sums: &mut [i32; FC0]) {
        use std::arch::wasm32::i32x4_relaxed_dot_i8x16_i7x16_add;
        assert_eq!(weights.len(), CHUNKS * FC0 * 4);
        let [even, odd] = transformed.nonzero();
        let both = even.len().min(odd.len());
        let mut first = [i32x4_splat(0); FC0 / 4];
        let mut second = [i32x4_splat(0); FC0 / 4];
        // Adds a chunk's four inputs times its 32 outputs' weights to
        // `totals`, four outputs each.
        let products = |totals: &mut [v128; FC0 / 4], chunk: u16| {
            let chunk = usize::from(chunk);
            debug_assert!(chunk < CHUNKS);
            // SAFETY: `Transformed::nonzero()` only yields chunk indices below
            // `CHUNKS`, so its four inputs lie inside `values` and its 128
            // weights inside `weights`.
            unsafe {
                let x = v128_load32_splat(transformed.values.as_ptr().add(chunk * 4).cast());
                let rows = weights.as_ptr().add(chunk * FC0 * 4);
                for (row, total) in totals.iter_mut().enumerate() {
                    let w = v128_load(rows.add(row * 16).cast());
                    *total = i32x4_relaxed_dot_i8x16_i7x16_add(w, x, *total);
                }
            }
        };
        for (&a, &b) in even[..both].iter().zip(&odd[..both]) {
            products(&mut first, a);
            products(&mut second, b);
        }
        for &chunk in even[both..].iter().chain(&odd[both..]) {
            products(&mut first, chunk);
        }
        for (row, (first, second)) in first.into_iter().zip(second).enumerate() {
            // SAFETY: `sums` has 32 values, four per row.
            unsafe {
                let at = sums.as_mut_ptr().add(row * 4).cast::<v128>();
                v128_store(at, i32x4_add(v128_load(at), i32x4_add(first, second)));
            }
        }
    }

    /// The sum of weights times inputs, sixteen at a time: in two 16-bit dot
    /// products, or in one with relaxed SIMD's dot product of bytes.
    pub fn dot(weights: &[i8], inputs: &[u8]) -> i32 {
        assert!(weights.len() == inputs.len() && weights.len().is_multiple_of(16));
        let mut total = i32x4_splat(0);
        for at in (0..weights.len()).step_by(16) {
            // SAFETY: sixteen bytes from `at` lie inside both.
            let (w, x) = unsafe {
                (
                    v128_load(weights.as_ptr().add(at).cast()),
                    v128_load(inputs.as_ptr().add(at).cast()),
                )
            };
            #[cfg(not(target_feature = "relaxed-simd"))]
            {
                use std::arch::wasm32::{
                    i16x8_extend_high_i8x16, i16x8_extend_low_i8x16, i32x4_dot_i16x8,
                    u16x8_extend_high_u8x16, u16x8_extend_low_u8x16,
                };
                let low = i32x4_dot_i16x8(i16x8_extend_low_i8x16(w), u16x8_extend_low_u8x16(x));
                let high = i32x4_dot_i16x8(i16x8_extend_high_i8x16(w), u16x8_extend_high_u8x16(x));
                total = i32x4_add(total, i32x4_add(low, high));
            }
            #[cfg(target_feature = "relaxed-simd")]
            {
                total = std::arch::wasm32::i32x4_relaxed_dot_i8x16_i7x16_add(w, x, total);
            }
        }
        let pairs = i32x4_add(total, i32x4_shuffle::<2, 3, 0, 1>(total, total));
        i32x4_extract_lane::<0>(i32x4_add(pairs, i32x4_shuffle::<1, 0, 3, 2>(pairs, pairs)))
    }
}

#[cfg(test)]
impl Accumulator {
    /// The number of pieces of the position.
    fn pieces(&self) -> u32 {
        self.board.occupied().count_ones()
    }
}

/// Whether a value of a generated test network's first 512 is one of the three
/// chunks in four whose bias keeps it below zero, so that its output is always
/// zero.
fn dead_test_lane(index: usize) -> bool {
    index < HALF / 2 && !(index / 4).is_multiple_of(4)
}

/// A file of varifish's of generated weights: a first layer of `rows` rows
/// under the hash `transformer`, after it a game's vectors under theirs, and
/// `stacks` layer stacks of which every third is stored.
pub(crate) fn file_with(
    transformer: u32,
    stacks: usize,
    rows: usize,
    vectors: Option<(u32, usize)>,
) -> Vec<u8> {
    let hash = transformer ^ vectors.map_or(0, |(hash, _)| hash);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut file = Vec::with_capacity(140_000_000);
    let u32s = |file: &mut Vec<u8>, values: &[u32]| {
        for value in values {
            file.extend_from_slice(&value.to_le_bytes());
        }
    };
    let description = b"provari's test network";
    u32s(
        &mut file,
        &[
            VERSION,
            hash ^ stack_hash(HALF) ^ TABLE_HASH,
            description.len() as u32,
        ],
    );
    file.extend_from_slice(description);
    u32s(&mut file, &[TABLE_HASH, stacks as u32, stacks as u32 / 3]);
    for stack in 0..stacks as u16 {
        file.extend_from_slice(&(stack - stack % 3).to_le_bytes());
    }
    u32s(&mut file, &[transformer]);
    for index in 0..HALF {
        let bias = if dead_test_lane(index) {
            -2000 - (next() % 500) as i16
        } else {
            64 + (next() % 192) as i16
        };
        file.extend_from_slice(&bias.to_le_bytes());
    }
    // Bytes shifted down, as signed ones, by `shift` bits.
    let mut bytes = |file: &mut Vec<u8>, count: usize, shift: u32| {
        for _ in 0..count.div_ceil(8) {
            file.extend(
                next()
                    .to_le_bytes()
                    .map(|byte| ((byte as i8) >> shift) as u8),
            );
        }
        file.truncate(file.len() - (count.div_ceil(8) * 8 - count));
    };
    bytes(&mut file, rows * HALF, 3);
    if let Some((hash, vectors)) = vectors {
        u32s(&mut file, &[hash]);
        bytes(&mut file, 2 * vectors * HALF, 0);
        for value in file.rchunks_exact_mut(2).take(vectors * HALF) {
            let bits = u16::from_le_bytes([value[0], value[1]]);
            value.copy_from_slice(&((bits % 129) as i16 - 64).to_le_bytes());
        }
    }
    for _ in 0..stacks / 3 {
        file.extend_from_slice(&stack_hash(HALF).to_le_bytes());
        // Each layer's biases, within 4096 of zero, then its weights.
        for (outputs, inputs, shift) in [(FC0, HALF, 2), (FC1, 2 * FC0, 3), (1, LAST, 0)] {
            bytes(&mut file, 4 * outputs, 0);
            for bias in file.rchunks_exact_mut(4).take(outputs) {
                let bits = u32::from_le_bytes([bias[0], bias[1], bias[2], bias[3]]);
                bias.copy_from_slice(&((bits % 8193) as i32 - 4096).to_le_bytes());
            }
            bytes(&mut file, outputs * inputs, shift);
        }
    }
    file
}

#[cfg(test)]
pub(crate) mod tests {
    use std::any::Any;
    use std::sync::Mutex;

    use super::*;
    use crate::board::{Position, from_fen};

    type Chess = crate::chess::position::Position<Standard>;
    use crate::nnue::layer::tests::Random;

    /// A network file of pseudo-random weights, of the sizes a trained one
    /// has: first-layer sums spread around 0-255, three chunks in four of
    /// the first 512 outputs zero, as most are, and the 64 stacks the table
    /// says, every third of the 192.
    pub(crate) fn file() -> Vec<u8> {
        file_of::<Atom>()
    }

    /// The same weights as a game's file, every third of its layer stacks
    /// stored: with its word, and in a game that has them its vectors, of
    /// values within 64 of zero, and its own table of stacks.
    pub(crate) fn file_of<K: Inputs>() -> Vec<u8> {
        file_of_rows::<K>(THREATS + PAIRS + BLOCKS * BLOCK)
    }

    /// A game's file without the rows of its first layer: quick to make, and
    /// enough to say whose it is.
    pub(crate) fn start_of<K: Inputs>() -> Vec<u8> {
        file_of_rows::<K>(0)
    }

    fn file_of_rows<K: Inputs>(rows: usize) -> Vec<u8> {
        let own = K::VECTORS != 0;
        let transformer = transformer_hash(HALF, if own { 0 } else { K::WORD });
        let vectors = own.then_some((vectors_hash::<K>(), K::VECTORS));
        file_with(transformer, K::STACKS, rows, vectors)
    }

    /// Taught layers as a model's file holds them, with the weights of the
    /// test network's stacks: every third of the 192 for the attacker, and
    /// for the defender the same ones in the opposite order. The last band of
    /// pieces keeps the network's own.
    pub(crate) fn taught() -> (Vec<Option<u16>>, Vec<u8>) {
        let file = start_of::<Atom>();
        let size = 4 + 4 * (FC0 + FC1 + 1) + FC0 * HALF + FC1 * 2 * FC0 + LAST;
        let stacks = file[file.len() - STACKS / 3 * size..].chunks_exact(size);
        let places = (0..2 * STACKS as u16).map(|raw| {
            let kept = usize::from(raw) < 2 * STACKS / 8 * 7;
            kept.then_some(raw / 6 * 2 + raw % 2)
        });
        let pairs = stacks.clone().zip(stacks.rev());
        let bytes = pairs.flat_map(|(attacker, defender)| [attacker, defender].concat());
        (places.collect(), bytes.collect())
    }

    /// The same with a place for every stack, and a second output for each.
    pub(crate) fn taught_twice() -> (Vec<Option<u16>>, Vec<u8>, Vec<u8>) {
        let (mut places, bytes) = taught();
        for (raw, place) in places.iter_mut().enumerate() {
            place.get_or_insert(raw as u16 % 2);
        }
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        let second = (0..2 * STACKS / 3).flat_map(|_| {
            let bias = (random.next() % 40_000) as i32 - 20_000;
            let weights = std::array::from_fn::<_, LAST, _>(|_| (random.next() % 61) as u8);
            [
                &bias.to_le_bytes()[..],
                &weights.map(|w| w.wrapping_sub(30)),
            ]
            .concat()
        });
        let second = second.collect();
        (places, bytes, second)
    }

    /// A trainer sums a position's rows to what the network's first layer has,
    /// and finds the position's stack.
    #[test]
    fn a_trainers_rows_are_the_networks() {
        let network = network();
        let weights = [&network.threats[..], &network.piece_squares[..]].concat();
        assert_eq!(weights.len(), ROWS * HALF);
        let mut rows = [Vec::new(), Vec::new()];
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/1P4pp/8/2pP4/8/8/p5PP/R3K2R b KQkq - 0 1",
            "8/1p4pp/2pk4/8/P6P/7B/1PP5/6K1 w - - 1 20",
        ] {
            let pos: Position = from_fen(fen).unwrap();
            let mut accumulator = Accumulator::default();
            network.refresh(&pos, &mut accumulator);
            let raw = inputs(&pos, &mut rows);
            assert_eq!(raw, Taught::stack(&accumulator, pos.turn(), false));
            for side in 0..2 {
                let mut sums = [0; HALF];
                sum_rows(&weights, &network.biases, &rows[side], &mut sums);
                for (n, sum) in sums.into_iter().enumerate() {
                    let own = accumulator.threats[side][n]
                        .wrapping_add(accumulator.piece_squares[side][n]);
                    assert_eq!(sum, own, "{fen}");
                }
            }
        }
    }

    /// Taught layers have a stack for the side to move that attacks and one
    /// for the side that defends, leave the others to the network, and are
    /// read whole or not at all.
    #[test]
    fn taught_layers_tell_who_attacks() {
        let (places, bytes) = taught();
        let network = network();
        let layers = Taught::new(places.clone(), &bytes).unwrap();
        assert!(layers.stacks[1].w0 == layers.stacks[126].w0);
        let mut own = 0;
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/1P4pp/8/2pP4/8/8/p5PP/R3K2R b KQkq - 0 1",
            "8/1p4pp/2pk4/8/P6P/7B/1PP5/6K1 w - - 1 20",
        ] {
            let pos: Position = from_fen(fen).unwrap();
            let mut accumulator = Accumulator::default();
            network.refresh(&pos, &mut accumulator);
            let mut transformed = Transformed::default();
            network.transform_at(&accumulator, &pos, &mut transformed);
            for defends in [false, true] {
                let stack = Taught::stack(&accumulator, pos.turn(), defends);
                let value = match places[stack] {
                    Some(place) => layers.stacks[usize::from(place)].value(&transformed) * 3 / 4,
                    None => {
                        own += 1;
                        network.evaluate(&pos)
                    }
                };
                assert_eq!(layers.evaluate(network, &pos, defends), value, "{fen}");
            }
        }
        assert_eq!(own, 2);
        assert!(Taught::new(places.clone(), &bytes[..bytes.len() - 1]).is_err());
        assert!(Taught::new(places.clone(), &bytes[..bytes.len() / 2]).is_err());
        assert!(Taught::new(places[1..].to_vec(), &bytes).is_err());
    }

    /// A second output comes with the value that the layers give without it, in
    /// one word, and is its own weights' sum over the same activations.
    #[test]
    fn taught_layers_give_two_outputs_in_a_word() {
        let (places, bytes, second) = taught_twice();
        let read = || Taught::new(places.clone(), &bytes).unwrap();
        let (one, two) = (read(), read().with_second(&second).unwrap());
        let network = network();
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/1P4pp/8/2pP4/8/8/p5PP/R3K2R b KQkq - 0 1",
            "8/1p4pp/2pk4/8/P6P/7B/1PP5/6K1 w - - 1 20",
        ] {
            let pos: Position = from_fen(fen).unwrap();
            let mut accumulator = Accumulator::default();
            network.refresh(&pos, &mut accumulator);
            let mut transformed = Transformed::default();
            network.transform_at(&accumulator, &pos, &mut transformed);
            for defends in [false, true] {
                let small = |number: i32| number.clamp(i16::MIN.into(), i16::MAX.into());
                let output = two.evaluate(network, &pos, defends);
                let value = one.evaluate(network, &pos, defends);
                assert_eq!(one.value_of(value), value);
                assert_eq!(two.value_of(output), small(value), "{fen}");
                let place = places[Taught::stack(&accumulator, pos.turn(), defends)].unwrap();
                let (stack, own) = (&two.stacks[usize::from(place)], usize::from(place) * 132);
                let mut sums = stack.b0;
                first_layer(&stack.w0, &transformed, &mut sums);
                let (bias, weights) = second[own..own + 132].split_at(4);
                let weights: Vec<i8> = weights.iter().map(|&w| w as i8).collect();
                let sum = i32::from_le_bytes(bias.try_into().unwrap())
                    + dot(&weights, &hidden(stack, &sums, dot));
                assert_eq!(
                    i32::from(Taught::second_of(output)),
                    small(sum / 16),
                    "{fen}"
                );
            }
        }
        assert!(read().with_second(&second[1..]).is_err());
        assert!(
            read()
                .with_second(&[&second[..], &[0; 132]].concat())
                .is_err()
        );
        let (places, bytes) = taught();
        let some = Taught::new(places, &bytes).unwrap();
        assert!(some.with_second(&second).is_err());
    }

    /// The test network, read once.
    pub(crate) fn network() -> &'static Network {
        whole::<Atom>()
    }

    /// The test network as a game's, read once.
    pub(crate) fn whole<K: Inputs>() -> &'static Network<K> {
        static READ: Mutex<Vec<&(dyn Any + Send + Sync)>> = Mutex::new(Vec::new());
        let mut read = READ.lock().unwrap();
        if let Some(network) = read.iter().find_map(|network| network.downcast_ref()) {
            return network;
        }
        let network: &Network<K> =
            Box::leak(Box::new(Network::from_bytes(&file_of::<K>()).unwrap()));
        read.push(network);
        network
    }

    /// Evaluations as varifish gives them, a line for each: `VALUE LAYER`,
    /// the first layer in hexadecimal. How many, and the lines' FNV-1a hash.
    pub(crate) struct Evaluations(pub(crate) usize, pub(crate) u64);

    impl Evaluations {
        pub(crate) fn new() -> Evaluations {
            Evaluations(0, 0xcbf2_9ce4_8422_2325)
        }

        pub(crate) fn add(&mut self, value: i32, layer: &[u8; INPUTS]) {
            let mut line = format!("{value} ").into_bytes();
            for byte in layer {
                let digits = [byte >> 4, byte & 15];
                line.extend(digits.map(|digit| b"0123456789abcdef"[usize::from(digit)]));
            }
            line.push(b'\n');
            for byte in line {
                self.1 = (self.1 ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
            }
            self.0 += 1;
        }
    }

    /// Writes, into the directory `PROVARI_TEST_FILES` names, the test
    /// network as Atomic's file and as chess's, and the positions of each
    /// game's test, a FEN a line, for varifish to evaluate:
    /// `matches_the_engine`'s and `chess_matches_the_engine`'s values are
    /// its own.
    #[test]
    #[ignore]
    fn writes_the_test_files() {
        let directory = std::path::PathBuf::from(std::env::var("PROVARI_TEST_FILES").unwrap());
        std::fs::write(directory.join("atomic.nnue"), file()).unwrap();
        std::fs::write(directory.join("chess.nnue"), file_of::<Standard>()).unwrap();
        let mut fens = String::new();
        games(0x1234_5678_9abc_def1, 30, |_, pos, _| {
            fens += &(fen(pos) + "\n")
        });
        std::fs::write(directory.join("atomic.fens"), fens).unwrap();
        let mut fens = String::new();
        chess_games(0x1234_5678_9abc_def1, 30, |_, pos| {
            fens += &(fen(pos) + "\n")
        });
        std::fs::write(directory.join("chess.fens"), fens).unwrap();
        let write = |name: &str, file: Vec<u8>, fens: String| {
            std::fs::write(directory.join(format!("{name}.nnue")), file).unwrap();
            std::fs::write(directory.join(format!("{name}.fens")), fens).unwrap();
        };
        let mut fens = String::new();
        walks(
            THREE_CHECK_STARTS,
            |_, pos: &shakmaty::variant::ThreeCheck| fens += &(crate::chess::fen(pos) + "\n"),
        );
        write("3check", file_of::<ThreeChecks>(), fens);
        let mut fens = String::new();
        walks(
            CRAZYHOUSE_STARTS,
            |_, pos: &shakmaty::variant::Crazyhouse| fens += &(crate::chess::fen(pos) + "\n"),
        );
        write("crazyhouse", file_of::<Crazy>(), fens);
    }

    /// Starts of Three-check's random games: with every count of checks
    /// left, and pieces that give many.
    const THREE_CHECK_STARTS: &[&str] = &[
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 3+3 0 1",
        "r3k2r/1P4pp/8/2pP4/8/8/p5PP/R3K2R w KQkq c6 1+2 0 1",
        "4k3/8/nbrqrbnn/NBRQRBNN/8/8/8/4K3 w - - 2+1 0 1",
        "1k6/2qqq3/2rbr3/8/8/3RBR2/3QQQ2/6K1 w - - 3+3 0 1",
        "8/8/8/8/8/5k2/N1N5/1K6 w - - 1+1 0 1",
        "4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 b - - 3+2 0 1",
    ];

    /// Starts of Crazyhouse's random games: empty hands and full ones, more
    /// pieces of a role held than have a vector, and promotions.
    const CRAZYHOUSE_STARTS: &[&str] = &[
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] w KQkq - 0 1",
        "r3k2r/1P4pp/8/2pP4/8/8/p5PP/R3K2R[QRBNPqrbnp] w KQkq c6 0 1",
        "4k3/8/nbrqrbnn/NBRQRBNN/8/8/8/4K3[] w - - 0 1",
        "4k3/8/8/8/8/8/8/4K3[QQQNNNNNPPPPPPPPqqqrrrrrbbbbb] w - - 0 1",
        "1k6/2qqq3/2rbr3/8/8/3RBR2/3QQQ2/6K1[Pp] b - - 0 1",
        "4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3[NNnn] w - - 0 1",
    ];

    /// Random games of one of shakmaty's games, 30 from each start: `seen`
    /// gets each position after a move that does not end the game, with its
    /// parent.
    pub(crate) fn walks<P: crate::chess::Game>(starts: &[&str], mut seen: impl FnMut(&P, &P)) {
        let mut random = Random(0x1234_5678_9abc_def1);
        for start in starts {
            for _ in 0..30 {
                let mut pos: P = crate::chess::parse_fen(start).unwrap();
                for _ in 0..120 {
                    let moves = crate::chess::listed(&pos);
                    if moves.is_empty() {
                        break;
                    }
                    let mut next = pos.clone();
                    next.play_unchecked(moves[(random.next() % moves.len() as u64) as usize]);
                    if next.is_game_over() {
                        break;
                    }
                    seen(&pos, &next);
                    pos = next;
                }
            }
        }
    }

    /// varifish's own evaluations of the test network as the file of a game
    /// with vectors and layer stacks of its own, read whole: of a few
    /// positions, and `all`, the count and the hash, of every position of
    /// the game's random games, as `matches_the_engine`'s. Each position's
    /// first layer from its parent's gives them too.
    fn own_matches_the_engine<K: Inputs>(
        starts: &[&str],
        expected: &[(&str, i32)],
        all: (usize, u64),
    ) where
        K::Shakmaty: shakmaty::FromSetup + Clone,
    {
        let network = whole::<K>();
        for &(fen, value) in expected {
            let pos = crate::chess::position::Position::<K>::of(
                &crate::chess::parse_fen::<K::Shakmaty>(fen).unwrap(),
            );
            assert_eq!(network.evaluate(&pos), value, "{fen}");
        }
        let mut evaluations = Evaluations::new();
        let mut cache = RefreshCache::new(network);
        let (mut parent, mut updated) = (Accumulator::default(), Accumulator::default());
        walks(starts, |before: &K::Shakmaty, pos: &K::Shakmaty| {
            let before = crate::chess::position::Position::<K>::of(before);
            let pos = crate::chess::position::Position::<K>::of(pos);
            let (value, layer) = (network.evaluate(&pos), network.evaluate_layer(&pos));
            network.refresh(&before, &mut parent);
            network.update(&parent, &pos, &mut updated, &mut cache);
            let mut transformed = Transformed::default();
            network.transform_at(&updated, &pos, &mut transformed);
            assert_eq!(network.output_at(&transformed, &updated, &pos), value);
            assert!(transformed.values == layer);
            evaluations.add(value, &layer);
        });
        assert_eq!((evaluations.0, evaluations.1), all);
    }

    #[test]
    fn three_check_stacks_cover_every_board_size() {
        // Both queens and three checks each select the last stack of a band.
        for pieces in 1..=64 {
            let stack = ThreeChecks::stack(pieces, [true; 2], &[3; 2], Color::White);
            assert!(stack < ThreeChecks::STACKS, "{pieces} pieces");
            if pieces >= 25 {
                assert_eq!(stack, ThreeChecks::STACKS - 1, "{pieces} pieces");
            }
        }
    }

    #[test]
    fn three_check_matches_the_engine() {
        let expected = [
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 3+3 0 1",
                -1684,
            ),
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 1+3 0 1",
                2213,
            ),
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 3+1 0 1",
                -760,
            ),
            ("r3k2r/1P4pp/8/2pP4/8/8/p5PP/R3K2R w KQkq c6 1+2 0 1", -5301),
            ("4k3/8/nbrqrbnn/NBRQRBNN/8/8/8/4K3 w - - 2+1 0 1", 3302),
            ("8/8/8/8/8/5k2/N1N5/1K6 w - - 1+1 0 1", 2184),
            ("4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 b - - 3+2 0 1", -1610),
        ];
        let all = (7_858, 0x27f5_e1b0_8e5a_6b1c);
        own_matches_the_engine::<ThreeChecks>(THREE_CHECK_STARTS, &expected, all);
    }

    #[test]
    fn crazyhouse_matches_the_engine() {
        let expected = [
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] w KQkq - 0 1",
                -2420,
            ),
            (
                "r3k2r/1P4pp/8/2pP4/8/8/p5PP/R3K2R[QRBNPqrbnp] w KQkq c6 0 1",
                3929,
            ),
            ("4k3/8/nbrqrbnn/NBRQRBNN/8/8/8/4K3[] w - - 0 1", -774),
            (
                "4k3/8/8/8/8/8/8/4K3[QQQNNNNNPPPPPPPPqqqrrrrrbbbbb] w - - 0 1",
                -448,
            ),
            ("1k6/2qqq3/2rbr3/8/8/3RBR2/3QQQ2/6K1[Pp] b - - 0 1", 285),
            ("4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3[NNnn] w - - 0 1", -4493),
            ("4k3/8/8/8/8/8/8/4K3[Q] b - - 0 1", -747),
        ];
        let all = (19_138, 0xda71_c7ec_444f_3a22);
        own_matches_the_engine::<Crazy>(CRAZYHOUSE_STARTS, &expected, all);
    }

    /// A position as far as a network reads it, in FEN: its pieces and the
    /// side to move.
    fn fen<K: Kind>(pos: &crate::chess::position::Position<K>) -> String {
        let setup = shakmaty::Setup {
            board: pos.board(),
            turn: pos.turn(),
            ..shakmaty::Setup::empty()
        };
        let Ok(fen) = shakmaty::fen::Fen::try_from_setup(setup) else {
            panic!("a board and a side make a FEN")
        };
        fen.to_string()
    }

    /// Random games of chess, from starts that reach castling, en passant,
    /// promotions, kings that walk and endings. `seen` gets each position
    /// after a move, with its parent.
    fn chess_games(seed: u64, rounds: usize, mut seen: impl FnMut(&Chess, &Chess)) {
        let starts = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rn2k2r/pp3ppp/2p5/3pP3/8/2N5/PPP2PPP/R3K2R w KQkq d6 0 1",
            "r3k2r/1P4pp/8/2pP4/8/8/p5PP/R3K2R w KQkq c6 0 1",
            "4k3/8/nbrqrbnn/NBRQRBNN/8/8/8/4K3 w - - 0 1",
            "1k6/2qqq3/2rbr3/8/8/3RBR2/3QQQ2/6K1 w - - 0 1",
            "8/8/8/8/8/5k2/N1N5/1K6 w - - 0 1",
            "4K1R1/RR6/8/8/8/8/qqq3p1/7k b - - 0 1",
            "4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 w - - 0 1",
        ];
        let mut random = Random(seed);
        for start in starts {
            for _ in 0..rounds {
                let mut pos = Chess::of(&crate::chess::parse_fen(start).unwrap());
                for _ in 0..120 {
                    let moves = pos.moves();
                    let moves = moves.as_slice();
                    if moves.is_empty() {
                        break;
                    }
                    let next = pos.play(moves[(random.next() % moves.len() as u64) as usize]);
                    seen(&pos, &next);
                    pos = next;
                }
            }
        }
    }

    /// Random games from starts that reach what updates must handle:
    /// captures that blow up many pieces, promotions, en passant, castling,
    /// kings that walk and endings. `seen` gets each position after a move,
    /// with its parent and the move.
    fn games(
        seed: u64,
        rounds: usize,
        mut seen: impl FnMut(&Position, &Position, crate::board::Move),
    ) {
        let starts = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rn2k2r/pp3ppp/2p5/3pP3/8/2N5/PPP2PPP/R3K2R w KQkq d6 0 1",
            "r3k2r/1P4pp/8/2pP4/8/8/p5PP/R3K2R w KQkq c6 0 1",
            "r1bqBb2/pp1pk3/8/4P1pp/8/2P5/PP3P2/R1BK3R b - - 1 11",
            // Pieces side by side, which a capture blows up together.
            "4k3/8/nbrqrbnn/NBRQRBNN/8/8/8/4K3 w - - 0 1",
            "4k3/8/1nqrbn2/1rnbqr2/1NQRBN2/1RNBQR2/8/4K3 b - - 0 1",
            // Kings that walk, among knights, heavy pieces and pawns.
            "8/8/8/8/8/8/NkN5/1K6 w - - 0 1",
            "4K1R1/RR6/8/8/8/8/qqq3p1/7k b - - 0 1",
            "1k6/2qqq3/2rbr3/8/8/3RBR2/3QQQ2/6K1 w - - 0 1",
            "4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 w - - 0 1",
        ];
        let mut random = Random(seed);
        for start in starts {
            for _ in 0..rounds {
                let mut pos: Position = from_fen(start).unwrap();
                for _ in 0..120 {
                    let moves: Vec<_> = pos
                        .pseudo_legal()
                        .as_slice()
                        .iter()
                        .copied()
                        .filter(|&m| pos.legal(m))
                        .collect();
                    if moves.is_empty() {
                        break;
                    }
                    let m = moves[(random.next() % moves.len() as u64) as usize];
                    let next = pos.play(m);
                    // A position without a king has ended.
                    if Color::ALL.iter().any(|&side| next.king(side).is_none()) {
                        break;
                    }
                    seen(&pos, &next, m);
                    pos = next;
                }
            }
        }
    }

    /// The network's value, in varifish's units, and first layer for the
    /// side to move, from scratch.
    fn evaluate(network: &Network, pos: &Position) -> (i32, [u8; INPUTS]) {
        let mut accumulator = Accumulator::default();
        network.refresh(pos, &mut accumulator);
        let mut transformed = Transformed::default();
        network.transform_for(&accumulator, pos.turn(), &mut transformed);
        let stack = accumulator.board.stack(pos.turn() as usize);
        let value = network.value_of(stack, &transformed);
        // The search counts in units of its own.
        assert_eq!(
            network.output_for(&transformed, &accumulator, pos.turn()),
            value * 3 / 4
        );
        (value, transformed.values)
    }

    /// varifish's own evaluations of the test network: of a few positions,
    /// and of every position of random games, the values and first layers
    /// as one FNV-1a hash of their lines, `VALUE LAYER` with the layer in
    /// hexadecimal. They come from varifish's library reading the file
    /// `writes_the_test_files` writes (`Network::read` and `evaluate`, and
    /// its feature transformer's `transform` for the layer).
    #[test]
    fn matches_the_engine() {
        let network = network();
        let expected = [
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                1928,
            ),
            (
                "r1bqBb2/pp1pk3/8/4P1pp/8/2P5/PP3P2/R1BK3R b - - 1 11",
                -3551,
            ),
            ("4k3/8/nbrqrbnn/NBRQRBNN/8/8/8/4K3 w - - 0 1", 413),
            ("8/8/8/8/8/8/NkN5/1K6 w - - 0 1", 609),
            ("4K1R1/RR6/8/8/8/8/qqq3p1/7k b - - 0 1", 544),
            ("4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 b - - 0 1", 1500),
        ];
        for (fen, value) in expected {
            assert_eq!(evaluate(network, &from_fen(fen).unwrap()).0, value, "{fen}");
        }
        let mut evaluations = Evaluations::new();
        games(0x1234_5678_9abc_def1, 30, |_, pos, _| {
            let (value, layer) = evaluate(network, pos);
            evaluations.add(value, &layer);
        });
        let all = (23_299, 0xfcef_0425_287d_0f40);
        assert_eq!((evaluations.0, evaluations.1), all);
    }

    /// varifish's own evaluations of the test network as chess's, read
    /// whole: of a few positions and of every position of random games of
    /// chess, as `matches_the_engine`'s. Each position's first layer from
    /// its parent's gives them too.
    #[test]
    fn chess_matches_the_engine() {
        let network = whole::<Standard>();
        let evaluate = |pos: &Chess| (network.evaluate(pos), network.evaluate_layer(pos));
        let expected = [
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                1928,
            ),
            ("r3k2r/1P4pp/8/2pP4/8/8/p5PP/R3K2R w KQkq c6 0 1", 3036),
            ("4k3/8/nbrqrbnn/NBRQRBNN/8/8/8/4K3 w - - 0 1", 413),
            ("8/8/8/8/8/5k2/N1N5/1K6 w - - 0 1", 657),
            ("4K1R1/RR6/8/8/8/8/qqq3p1/7k b - - 0 1", 544),
            ("4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 b - - 0 1", 1500),
        ];
        for (fen, value) in expected {
            let pos = Chess::of(&crate::chess::parse_fen(fen).unwrap());
            assert_eq!(evaluate(&pos).0, value, "{fen}");
        }
        let mut evaluations = Evaluations::new();
        let mut cache = RefreshCache::new(network);
        let (mut parent, mut updated) = (Accumulator::default(), Accumulator::default());
        chess_games(0x1234_5678_9abc_def1, 30, |before, pos| {
            let (value, layer) = evaluate(pos);
            network.refresh(before, &mut parent);
            network.update(&parent, pos, &mut updated, &mut cache);
            let mut transformed = Transformed::default();
            network.transform_for(&updated, pos.turn(), &mut transformed);
            assert_eq!(
                network.output_for(&transformed, &updated, pos.turn()),
                value
            );
            assert!(transformed.values == layer);
            evaluations.add(value, &layer);
        });
        let all = (27_333, 0x2921_aa5a_08b9_823b);
        assert_eq!((evaluations.0, evaluations.1), all);
    }

    /// Every game but its own refuses a file, by what its start says.
    #[test]
    fn files_are_one_games() {
        fn refuses<K: Inputs>(file: &[u8]) -> bool {
            let refusal = format!("not an SFNNv20 {} network", K::NAME);
            Network::<K>::from_bytes(file).is_err_and(|error| error.starts_with(&refusal))
        }
        let files = [
            start_of::<Standard>(),
            start_of::<Atom>(),
            start_of::<ThreeChecks>(),
            start_of::<Crazy>(),
        ];
        for (game, file) in files.iter().enumerate() {
            let refused = [
                refuses::<Standard>(file),
                refuses::<Atom>(file),
                refuses::<ThreeChecks>(file),
                refuses::<Crazy>(file),
            ];
            assert_eq!(refused, std::array::from_fn(|reader| reader != game));
        }
    }

    /// A position's first layer by its definition: for each side the biases
    /// and the rows of its inputs, added one at a time and wrapping. The
    /// threats are every attack of a piece on another that has an input.
    fn defined(network: &Network, pos: &Position) -> [[i16; HALF]; 2] {
        let board = Board::of(pos);
        let mut values = [*network.biases; 2];
        for (side, values) in values.iter_mut().enumerate() {
            let mut add = |weights: &[i8], row: usize| {
                for (value, &weight) in values.iter_mut().zip(&weights[row * HALF..]) {
                    *value = value.wrapping_add(i16::from(weight));
                }
            };
            let king = board.king(side);
            let orient = orientation(side, king);
            for from in squares(board.occupied()) {
                let code = board.squares[from];
                let row = piece_square(side, king, from, code) as usize;
                add(&network.piece_squares, board.block(side) * BLOCK + row);
                let (role, at) = (usize::from(code & 7), Square::new(from as u32));
                let reached = match role {
                    PAWN => attacks::pawn_attacks(Color::from_white(code & 8 != 0), at),
                    KNIGHT => attacks::knight_attacks(at),
                    BISHOP => attacks::bishop_attacks(at, pos.occupied()),
                    ROOK => attacks::rook_attacks(at, pos.occupied()),
                    QUEEN => attacks::queen_attacks(at, pos.occupied()),
                    _ => Bitboard(0),
                };
                for to in squares(reached.0 & board.occupied()) {
                    let row = threat(side, orient, code, from, to, board.squares[to]) as usize;
                    if row < THREATS {
                        add(&network.threats, row);
                    }
                }
            }
            // Every two pawns on the same file or on files side by side.
            let pawns: Vec<usize> = squares(board.roles[PAWN]).collect();
            for (index, &first) in pawns.iter().enumerate() {
                for &second in &pawns[index + 1..] {
                    if (first & 7).abs_diff(second & 7) > 1 {
                        continue;
                    }
                    let id = |square: usize| {
                        let white = board.white >> square & 1 != 0;
                        48 * usize::from(white != (side == WHITE)) + (square ^ orient) - 8
                    };
                    let (low, high) = (id(first).min(id(second)), id(first).max(id(second)));
                    add(&network.threats, THREATS + high * (high - 1) / 2 + low);
                }
            }
        }
        values
    }

    /// A first layer's two parts, added.
    fn sums(accumulator: &Accumulator) -> [[i16; HALF]; 2] {
        [0, 1].map(|side| {
            std::array::from_fn(|index| {
                accumulator.piece_squares[side][index]
                    .wrapping_add(accumulator.threats[side][index])
            })
        })
    }

    /// The first layers a line updates, and those computed from scratch,
    /// match the definition over random games: after plain moves, captures
    /// that blow up many pieces, moves of a king within its half of the
    /// board and across it, and changes of a side's block.
    #[test]
    fn updates_match_refreshes() {
        let network = network();
        let mut cache = RefreshCache::new(network);
        let mut parent = Accumulator::default();
        // Positions, and those among them after a capture that changed eight
        // squares or more, after a king's move, after one that crossed the
        // middle, after a change of block, and plain moves without their
        // positions.
        let mut seen = [0; 6];
        let mut most = 0;
        let mut last: Option<Position> = None;
        let mut check = |pos: &Position, next: &Position, m: crate::board::Move| {
            if last.as_ref().is_none_or(|last| last.hash() != pos.hash()) {
                network.refresh(pos, &mut parent);
            }
            let expected = defined(network, next);
            let mut updated = Accumulator::default();
            network.update(&parent, next, &mut updated, &mut cache);
            assert_eq!(sums(&updated), expected);
            let mut refreshed = Accumulator::default();
            network.refresh(next, &mut refreshed);
            assert_eq!(sums(&refreshed), expected);
            // Each part, too, and the rows of attacked squares.
            assert_eq!(updated.piece_squares, refreshed.piece_squares);
            assert_eq!(updated.threats, refreshed.threats);
            assert_eq!(updated.rows, refreshed.rows);
            let changed = changed_squares(pos.squares(), next.squares()).count_ones();
            let (before, after) = (Board::of(pos), Board::of(next));
            let mover = pos.turn() as usize;
            seen[0] += 1;
            most = most.max(changed);
            seen[1] += usize::from(changed >= 8);
            seen[2] += usize::from(pos.role_at(m.from()) == Some(Role::King));
            seen[3] += usize::from(
                orientation(mover, before.king(mover)) != orientation(mover, after.king(mover)),
            );
            seen[4] += usize::from((0..2).any(|side| before.block(side) != after.block(side)));
            // A plain move's first layer without the position.
            for &other in pos.pseudo_legal().as_slice().iter().take(8) {
                let (from, to) = (other.from(), other.to());
                let plain = pos.legal(other)
                    && pos.role_at(from) != Some(Role::King)
                    && pos.role_at(to).is_none()
                    && other.promotion().is_none()
                    && !other.is_en_passant()
                    && !other.is_castle();
                if plain {
                    let mut quiet = Accumulator::default();
                    network.update_quiet(&parent, from, to, &mut quiet);
                    assert_eq!(sums(&quiet), defined(network, &pos.play(other)));
                    let them = !pos.turn();
                    let mut transformed = Transformed::default();
                    network.transform_for(&quiet, them, &mut transformed);
                    let (value, layer) = evaluate(network, &pos.play(other));
                    assert_eq!(
                        network.output_for(&transformed, &quiet, them),
                        value * 3 / 4
                    );
                    assert!(transformed.values == layer);
                    seen[5] += 1;
                }
            }
            last = Some(*next);
            parent = updated;
        };
        games(0x9e37_79b9_7f4a_7c15, 4, &mut check);
        // The most squares a move changes: a knight from afar captures a
        // piece with eight around it.
        let pos = from_fen("4k3/8/1nqrbn2/1rnbqr2/1NQRBN2/1RNBQR2/8/4K3 b - - 0 1").unwrap();
        let capture = *pos
            .pseudo_legal()
            .as_slice()
            .iter()
            .find(|m| (m.from(), m.to()) == (Square::B6, Square::C4))
            .unwrap();
        check(&pos, &pos.play(capture), capture);
        assert!(
            seen[0] > 2500
                && seen[1] >= 3
                && seen[2] > 500
                && seen[3] > 50
                && seen[4] > 20
                && seen[5] > 5000,
            "{seen:?}"
        );
        assert_eq!(most as usize, MOVED);
    }

    /// A position that is not a move from its parent, as a search's root
    /// after another's, starts over.
    #[test]
    fn updates_from_any_position() {
        let network = network();
        let mut cache = RefreshCache::new(network);
        let mut accumulator = Accumulator::default();
        let first = from_fen("4k3/8/nbrqrbnn/NBRQRBNN/8/8/8/4K3 w - - 0 1").unwrap();
        network.refresh(&first, &mut accumulator);
        let mut positions = 0;
        games(0x2545_f491_4f6c_dd1d, 1, |_, pos, _| {
            if positions % 7 == 0 {
                let mut updated = Accumulator::default();
                network.update(&accumulator, pos, &mut updated, &mut cache);
                assert_eq!(sums(&updated), defined(network, pos));
                assert_eq!(updated.pieces(), pos.occupied().count() as u32);
                accumulator = updated;
            }
            positions += 1;
        });
        assert!(positions > 300);
    }

    /// Every attack of a piece on another has an input of its own or none,
    /// 59,808 in all with those left out as twins, and every two pawns have
    /// a pair.
    #[test]
    fn inputs_are_distinct() {
        let code = |white: bool, role: usize| (role | if white { 8 } else { 0 }) as u8;
        let mut seen = vec![0u8; THREATS];
        for (attacker_white, attacked_white) in
            [(true, true), (true, false), (false, true), (false, false)]
        {
            for attacker in PAWN..=KING {
                for attacked in PAWN..=KING {
                    for from in 0..64 {
                        if attacker == PAWN && !(8..56).contains(&from) {
                            continue;
                        }
                        for to in squares(reach(attacker, attacker_white, from)) {
                            let (attacker, attacked) = (
                                code(attacker_white, attacker),
                                code(attacked_white, attacked),
                            );
                            // White's side with its king on e1.
                            let row = threat(WHITE, 0, attacker, from, to, attacked) as usize;
                            if row < THREATS {
                                seen[row] += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(seen.iter().all(|&count| count <= 1));
        // Pieces of one type attack each other alike, so only attacks from
        // the higher square have inputs: half of the attacks of knights,
        // bishops, rooks and queens on their like, of either color.
        let twins: u32 = [KNIGHT, BISHOP, ROOK, QUEEN]
            .iter()
            .map(|&role| {
                (0..64)
                    .map(|from| reach(role, true, from).count_ones())
                    .sum::<u32>()
            })
            .sum();
        let used = seen.iter().filter(|&&count| count == 1).count();
        assert_eq!(used + 2 * twins as usize, THREATS);

        let mut seen = vec![false; PAIRS];
        for (first_white, second_white) in [(true, true), (true, false), (false, false)] {
            for first in 8..56usize {
                for second in 8..56usize {
                    if first_white == second_white && second <= first {
                        continue;
                    }
                    if (first & 7).abs_diff(second & 7) > 1 {
                        continue;
                    }
                    let (mut white, mut black) = (0u64, 0u64);
                    for (square, is_white) in [(first, first_white), (second, second_white)] {
                        *(if is_white { &mut white } else { &mut black }) |= 1 << square;
                    }
                    if white & black != 0 {
                        continue;
                    }
                    let mut rows = List::new();
                    pairs(WHITE, 0, white | black, white, black, THREATS, &mut rows);
                    let &[row] = rows.as_slice() else {
                        panic!("{first} {second}: {:?}", rows.as_slice());
                    };
                    let row = row as usize - THREATS;
                    assert!(!seen[row], "{first} {second}");
                    seen[row] = true;
                    // The same pair from Black's side with the colors
                    // swapped and the board flipped.
                    let flip = |bits: u64| bits.swap_bytes();
                    let mut rows = List::new();
                    pairs(
                        0,
                        56,
                        flip(white | black),
                        flip(black),
                        flip(white),
                        THREATS,
                        &mut rows,
                    );
                    assert_eq!(rows.as_slice(), [(row + THREATS) as u32]);
                }
            }
        }
    }

    /// A file is read whole or refused: cut short, with bytes left over,
    /// of another architecture, or with a table that names a stack the file
    /// does not store.
    #[test]
    fn files_are_read_whole_or_refused() {
        let file = file();
        let read = Network::<Atom>::from_bytes;
        let refused = |bytes: &[u8]| read(bytes).is_err();
        assert!(refused(&file[..file.len() - 1]));
        assert!(refused(&[&file[..], &[0]].concat()));
        assert!(refused(&file[..2_000_000]));
        let mut other = file[..2_000_000].to_vec();
        other[4] ^= 1;
        assert!(read(&other).is_err_and(|error| error.starts_with("not an SFNNv20")));
        // The table follows the description: its hash, the 192, the stored
        // count, then each stack's.
        let table = 12 + u32::from_le_bytes(file[8..12].try_into().unwrap()) as usize;
        let mut other = file.clone();
        other[table + 12 + 2 * 50] = 49;
        assert!(read(&other).is_err_and(|error| error.contains("table")));
        let mut other = file.clone();
        other[table + 8] += 1;
        assert!(read(&other).is_err_and(|error| error.contains("table")));
        // The stacks a position chooses among: every third is stored.
        let network = network();
        assert_eq!(network.stacks.len(), STACKS / 3);
        assert!((0..STACKS).all(|stack| usize::from(network.stored[stack]) == stack / 3));
    }

    /// Each kernel gives, with the processor's vectors, what the plain code
    /// gives: rows of weights taken away and added, the products of the
    /// first layer's values in and out of their clipped range, and the dense
    /// layers over inputs of any sparsity and sums of any size.
    #[test]
    fn kernels_as_portable() {
        let mut random = Random(0x2545_f491_4f6c_dd1d);
        first_layer_kernels::<256>(&mut random);
        first_layer_kernels::<384>(&mut random);
        first_layer_kernels::<512>(&mut random);
        first_layer_kernels::<HALF>(&mut random);
        dense_kernels(&mut random);
    }

    fn first_layer_kernels<const H: usize>(random: &mut Random) {
        let rows = 96;
        let weights: Vec<i8> = (0..rows * H).map(|_| random.next() as i8).collect();
        for trial in 0..300 {
            let from: [i16; H] = std::array::from_fn(|_| random.next() as i16);
            let mut list = |most: u64| -> Vec<u32> {
                let count = random.next() % (most + 1);
                (0..count)
                    .map(|_| (random.next() % rows as u64) as u32)
                    .collect()
            };
            let (removed, added) = (list(trial % 50), list(trial % 70));
            let (mut vector, mut plain) = ([0; H], [0; H]);
            // SAFETY: `removed` and `added` only contain row indices below `rows`.
            unsafe { change_rows(&weights, &from, &mut vector, &removed, &added) };
            change_rows_portable(&weights, &from, &mut plain, &removed, &added);
            assert_eq!(vector, plain, "trial {trial}");
        }
        for trial in 0..2000 {
            // Sums around the clipped range, far from it, and wrapping.
            let spread = [600, 3000, 70_000][trial % 3];
            let mut part = || -> [i16; H] {
                std::array::from_fn(|_| {
                    ((random.next() % spread) as i64 - spread as i64 / 2) as i16
                })
            };
            let (piece_squares, threats) = (part(), part());
            let (other_ps, other_th) = (part(), part());
            let (mut pair_vec, mut pair_plain) = (Transformed::default(), Transformed::default());
            pair_vec.values.fill(0xa5);
            pair_plain.values.fill(0x5a);
            transform_pair(
                [(&piece_squares, &threats), (&other_ps, &other_th)],
                &mut pair_vec,
            );
            transform_pair_portable(
                [(&piece_squares, &threats), (&other_ps, &other_th)],
                &mut pair_plain,
            );
            assert_eq!(pair_vec.values, pair_plain.values, "pair trial {trial}");
            if H < INPUTS {
                for half in 0..2 {
                    assert!(
                        pair_vec.values[half * (INPUTS / 2) + H / 2..(half + 1) * (INPUTS / 2)]
                            .iter()
                            .all(|&byte| byte == 0),
                        "pair padding {trial} half {half}"
                    );
                }
            }
            assert_eq!(
                pair_vec.nonzero(),
                pair_plain.nonzero(),
                "pair nonzero {trial}"
            );
            let (mut single_vec, mut single_plain) =
                (Transformed::default(), Transformed::default());
            single_vec.values.fill(0xa5);
            single_plain.values.fill(0x5a);
            transform_single([&piece_squares, &threats], &mut single_vec);
            transform_single_portable([&piece_squares, &threats], &mut single_plain);
            assert_eq!(
                single_vec.values, single_plain.values,
                "single trial {trial}"
            );
            if H < INPUTS {
                for half in 0..2 {
                    assert!(
                        single_vec.values[half * (INPUTS / 2) + H / 2..(half + 1) * (INPUTS / 2)]
                            .iter()
                            .all(|&byte| byte == 0),
                        "single padding {trial} half {half}"
                    );
                }
            }
            assert_eq!(
                single_vec.nonzero(),
                single_plain.nonzero(),
                "single nonzero {trial}"
            );
        }
    }

    fn dense_kernels(random: &mut Random) {
        let stack = Stack {
            b0: [0; FC0],
            w0: (0..FC0 * INPUTS).map(|_| random.next() as i8).collect(),
            b1: std::array::from_fn(|_| (random.next() % 20_001) as i32 - 10_000),
            w1: (0..FC1 * 2 * FC0).map(|_| random.next() as i8).collect(),
            b2: -1234,
            w2: std::array::from_fn(|_| random.next() as i8),
        };
        for trial in 0..3000 {
            // Outputs of the first layer, at most 127, a chunk of four in
            // `trial % 9 + 1` not zero.
            let mut transformed = Transformed::default();
            for chunk in transformed.values.as_chunks_mut::<4>().0 {
                if random.next().is_multiple_of(trial % 9 + 1) {
                    *chunk = (random.next() as u32 & 0x7f7f_7f7f).to_le_bytes();
                }
            }
            transformed.list();
            let biases: [i32; FC0] = std::array::from_fn(|_| random.next() as i32 >> 12);
            let (mut vector, mut plain) = (biases, biases);
            first_layer(&stack.w0, &transformed, &mut vector);
            first_layer_portable(&stack.w0, &transformed, &mut plain);
            assert_eq!(vector, plain, "trial {trial}");
            // Sums as the first layer gives them, small ones, and any.
            let sums = match trial % 3 {
                0 => plain,
                1 => plain.map(|sum| sum >> 9),
                _ => std::array::from_fn(|_| random.next() as i32),
            };
            let expected = later_layers_portable(&stack, &sums);
            assert_eq!(later_layers(&stack, &sums), expected, "trial {trial}");
            let (first, second) = read_outputs(&stack, &sums, |values| dot(&stack.w2, values));
            assert_eq!(first, expected);
            assert_eq!(second, dot(&stack.w2, &hidden(&stack, &sums, dot)));
        }
        // Boundary sums around saturation thresholds of `squared` and `clipped`.
        const EDGES: [i32; 16] = [
            i32::MIN,
            -100_000,
            -32_768,
            -32_767,
            -16_320,
            -16_319,
            -8_160,
            -128,
            -1,
            0,
            1,
            127,
            8_160,
            16_319,
            32_767,
            i32::MAX,
        ];
        let mut edge_sums = [0i32; FC0];
        for (i, slot) in edge_sums.iter_mut().enumerate() {
            *slot = EDGES[i % EDGES.len()];
        }
        assert_eq!(
            later_layers(&stack, &edge_sums),
            later_layers_portable(&stack, &edge_sums),
            "edge sums"
        );
    }

    /// The stack of a position, by its pieces, queens, pawns and officers.
    #[test]
    fn stacks_as_defined() {
        for (fen, stack) in [
            // 32 pieces, both queens, pawns on both halves, officers.
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                ((28 + 3) * 3) * 2 + 1,
            ),
            // Two kings: no queens, no pawns, no officers.
            ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", 4),
            // Five pieces, the side to move's queen, pawns on one half.
            ("4k3/8/8/8/8/8/5PP1/3QK3 w - - 0 1", ((4 + 2) * 3 + 1) * 2),
            ("4k3/8/8/8/8/8/5PP1/3QK3 b - - 0 1", ((4 + 1) * 3 + 1) * 2),
            // Four pieces, the other side's queen and its two officers.
            ("4k3/8/8/8/8/8/8/2NQK3 b - - 0 1", (3 + 2) * 2 + 1),
        ] {
            let pos = from_fen(fen).unwrap();
            assert_eq!(Board::of(&pos).stack(pos.turn() as usize), stack, "{fen}");
        }
    }
}
