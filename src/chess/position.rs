//! Chess's position as the search plays it: provari's own, in place of
//! shakmaty's, built the way varifish builds its position and lists its
//! moves, which are Stockfish's. Bitboards with a mailbox, and with each
//! position what its moves depend on: the pieces giving check and the pieces
//! that stand alone between the king and an enemy slider. From those the
//! legal moves are listed without playing any, and counted without listing
//! them (`count`), which is all the search asks of most positions.
//!
//! The position is compiled for a game (`Kind`): standard chess, or a game
//! played with chess's moves that holds more in a position, as Three-check
//! does with the checks each side has left, which end the game, and
//! Crazyhouse with the pieces in hand, which are dropped as moves; or a game
//! with moves of its own for chess's pieces, as Antichess, whose kings are
//! pieces like the others and whose captures must be made (`Kind::ANTI`),
//! and Atomic, whose captures blow up what stands around them and which
//! lists and plays its moves itself (`Kind::OWN_MOVES`, `crate::board`).
//!
//! A position is played on a copy, as the search keeps the positions of its
//! line. Its key is shakmaty's (`chess::key`), kept up to date by each move,
//! and its moves come in the order of `chess::listed`, so that the search is
//! the same search on shakmaty's board, node for node: the tests check both
//! against shakmaty's rules. Castling is standard, the kings on the e-file and the
//! rooks in the corners, but in Chess960 (`Chess960`), which castles from
//! wherever the king and its rook stand on their first rank
//! (`Kind::CHESS960`); the other games pay nothing for it. Antichess has no
//! castling.
//!
//! After varifish's `position.rs` and `movegen.rs`, translations into Rust of
//! Stockfish's: Stockfish, a UCI chess playing engine derived from Glaurung
//! 2.1, Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS), under
//! the GNU General Public License, version 3 or later.

use shakmaty::{
    Bitboard, ByColor, ByRole, CastlingMode, CastlingSide, Chess, Color, File, FromSetup, Piece,
    Position as _, PositionError, Rank, RemainingChecks, Role, Setup, Square, attacks,
    fen::{Fen, LossyFenError},
    variant::{Antichess, Crazyhouse, ThreeCheck},
    zobrist::{Zobrist64, ZobristValue},
};

use std::mem::MaybeUninit;

use super::{Ending, Take};
use crate::antichess::{last_king::Kept, walls};
use crate::board::Move;

/// Shakmaty's bounds are 271 legal moves in chess with arbitrary material
/// and 462 in Crazyhouse including drops.
const MOST_MOVES: usize = 512;

/// Moves of one position, on the stack, `N` at most. Only the moves pushed
/// are written, so the list is not zeroed each time.
pub struct Moves<const N: usize = MOST_MOVES> {
    moves: [MaybeUninit<Move>; N],
    len: usize,
}

impl<const N: usize> Moves<N> {
    pub(crate) fn new() -> Moves<N> {
        Moves {
            moves: [const { MaybeUninit::uninit() }; N],
            len: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, m: Move) {
        self.moves[self.len].write(m);
        self.len += 1;
    }

    pub fn as_slice(&self) -> &[Move] {
        // SAFETY: the first `len` moves were written by `push`, and a
        // `MaybeUninit<Move>` has a `Move`'s layout.
        unsafe { std::slice::from_raw_parts(self.moves.as_ptr().cast(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [Move] {
        // SAFETY: the first `len` moves were written by `push`, and a
        // `MaybeUninit<Move>` has a `Move`'s layout.
        unsafe { std::slice::from_raw_parts_mut(self.moves.as_mut_ptr().cast(), self.len) }
    }
}

/// Castling rights as bits: the white king side, the white queen side, then
/// the black ones.
pub(crate) const RIGHTS: [(Color, CastlingSide); 4] = [
    (Color::White, CastlingSide::KingSide),
    (Color::White, CastlingSide::QueenSide),
    (Color::Black, CastlingSide::KingSide),
    (Color::Black, CastlingSide::QueenSide),
];

/// The corners the rooks castle from, in a game that castles as standard
/// chess does, in the order of `RIGHTS`.
pub(crate) const CORNERS: [Square; 4] = [Square::H1, Square::A1, Square::H8, Square::A8];

/// The files of the rooks each right castles with, three bits each in the
/// order of `RIGHTS`, on their side's first rank: standard chess's h, a, h
/// and a.
pub(crate) const STANDARD_ROOKS: u16 = 7 | (7 << 6);

/// The square of the rook right `bit` castles with, of a position's `rooks`.
#[inline(always)]
pub(crate) fn rook_square(rooks: u16, bit: usize) -> Square {
    let file = u32::from(rooks >> (3 * bit)) & 7;
    Square::new(file + if bit < 2 { 0 } else { 56 })
}

/// The rooks' files of shakmaty's castling rights, as `STANDARD_ROOKS`
/// holds them, and those rights as bits.
pub(crate) fn rights_of(castles: &shakmaty::Castles) -> (u8, u16) {
    let (mut rights, mut rooks) = (0, STANDARD_ROOKS);
    for (bit, (color, castling_side)) in RIGHTS.iter().enumerate() {
        if let Some(rook) = castles.rook(*color, *castling_side) {
            rights |= 1 << bit;
            rooks = rooks & !(7 << (3 * bit)) | (rook.file() as u16) << (3 * bit);
        }
    }
    (rights, rooks)
}

/// Rights as shakmaty's setups hold them: the squares of their rooks.
pub(crate) fn rights_setup(rights: u8, rooks: u16) -> Bitboard {
    let mut squares = Bitboard::EMPTY;
    for bit in 0..RIGHTS.len() {
        if rights & (1 << bit) != 0 {
            squares.add(rook_square(rooks, bit));
        }
    }
    squares
}

/// The rights a move from or to each square leaves, castling from the
/// corners: all but those of a king that leaves its square and of a rook
/// that leaves its corner or is taken there.
const KEEPS: [u8; 64] = {
    let mut keeps = [0b1111; 64];
    keeps[Square::H1 as usize] = 0b1110;
    keeps[Square::A1 as usize] = 0b1101;
    keeps[Square::E1 as usize] = 0b1100;
    keeps[Square::H8 as usize] = 0b1011;
    keeps[Square::A8 as usize] = 0b0111;
    keeps[Square::E8 as usize] = 0b0011;
    keeps
};

/// The rights of `rights` a move from or to `square` leaves, castling by
/// Chess960's rule: all but that of a rook that leaves its square or is
/// taken there. A king that moves loses its side's too (`color_rights`).
#[inline]
pub(crate) fn keeps(rights: u8, rooks: u16, square: Square) -> u8 {
    let mut kept = rights;
    let mut left = rights;
    while left != 0 {
        let bit = left.trailing_zeros() as usize;
        left &= left - 1;
        if rook_square(rooks, bit) == square {
            kept &= !(1 << bit);
        }
    }
    kept
}

/// A side's castling rights, as bits.
pub(crate) fn color_rights(color: Color) -> u8 {
    if color.is_white() { 0b0011 } else { 0b1100 }
}

const PAWN: u8 = Role::Pawn as u8;

fn right(color: Color, castling_side: CastlingSide) -> u8 {
    let bit = usize::from(castling_side == CastlingSide::QueenSide);
    1 << (bit + if color.is_white() { 0 } else { 2 })
}

/// The part of a key of these castling rights.
pub(crate) fn castling_hash(rights: u8) -> u64 {
    let mut hash = 0;
    for (bit, (color, castling_side)) in RIGHTS.iter().enumerate() {
        if rights & (1 << bit) != 0 {
            hash ^= Zobrist64::zobrist_for_castling_right(*color, *castling_side).0;
        }
    }
    hash
}

pub(crate) fn file_hash(square: Square) -> u64 {
    Zobrist64::zobrist_for_en_passant_file(square.file()).0
}

pub(crate) fn side(color: Color) -> usize {
    color.is_white() as usize
}

/// A piece as a square's code: its role, plus 8 for a white one.
pub(crate) fn code(piece: Piece) -> u8 {
    piece.role as u8 | if piece.color.is_white() { 8 } else { 0 }
}

/// The piece of a square's code, none for an empty square's.
fn piece(code: u8) -> Option<Piece> {
    let role = match code & 7 {
        1 => Role::Pawn,
        2 => Role::Knight,
        3 => Role::Bishop,
        4 => Role::Rook,
        5 => Role::Queen,
        6 => Role::King,
        _ => return None,
    };
    let color = Color::from_white(code & 8 != 0);
    Some(Piece { color, role })
}

/// The part of a key of a piece, by its code, on a square.
pub(crate) fn piece_hash(square: Square, piece: Piece) -> u64 {
    Zobrist64::zobrist_for_piece(square, piece).0
}

/// One side's pieces: where they stand and what they are, each as one key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Placement {
    pub squares: u64,
    pub material: u64,
}

/// What the search tells Antichess's positions apart by to learn
/// (`dfpn::learned`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sides {
    /// Each side's placement, Black's first.
    pub placements: [Placement; 2],
    /// The move that led there, as a siege's.
    pub last: u64,
}

/// How the defender stands, as far as the search tells its positions apart by
/// it to learn (`dfpn::learned`), in so many cells: each part one key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Siege<const CELLS: usize = 3> {
    /// The move that led there: its piece, its square and whether it took one.
    /// 0 at a root.
    pub last: u64,
    /// The defender's king and every piece next to it, of either side.
    pub around: u64,
    /// The defender's pieces but its pawns.
    pub pieces: u64,
    /// The attacker's pieces and pawns, where there is a fourth cell for them.
    pub army: u64,
}

/// The part of a siege's keys of a piece, by its code, on a square.
#[inline(always)]
fn part(code: u8, square: Square) -> u64 {
    // Four bits for the piece and its colour, one for a capture in `arrival`.
    static PARTS: [u64; 32 * 64] = {
        let mut parts = [0; 32 * 64];
        let mut i = 0;
        while i < parts.len() {
            let mixed = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            parts[i] = (mixed ^ mixed >> 32).wrapping_mul(0xD6E8_FEB8_6659_FD93);
            i += 1;
        }
        parts
    };
    debug_assert!(code < 32);
    PARTS[usize::from(code & 31) << 6 | square as usize]
}

/// The key of a move that brings a piece, by its code, to a square.
#[inline(always)]
fn arrival(code: u8, to: Square, takes: bool) -> u64 {
    part(code | u8::from(takes) << 4, to).rotate_left(32)
}

/// The square of a king and those next to it.
fn next_to(king: Option<Square>) -> Bitboard {
    king.map_or(Bitboard::EMPTY, |king| {
        attacks::king_attacks(king).with(king)
    })
}

/// A piece's part of its side's material.
fn material(code: u8) -> u64 {
    // An odd factor, so that no count of one role is another's.
    0xA076_1D64_78BD_642Fu64.rotate_left(u32::from(code & 7) * 9) | 1
}

const fn rook_ray(sq: usize) -> u64 {
    let file = 0x0101_0101_0101_0101u64 << (sq & 7);
    let rank = 0xFFu64 << (sq & 56);
    (file | rank) ^ (1u64 << sq)
}

const fn bishop_ray(sq: usize) -> u64 {
    let file = (sq & 7) as i32;
    let rank = (sq >> 3) as i32;
    let d1 = rank - file;
    let rise = if d1 >= 0 {
        0x8040_2010_0804_0201u64 << (8 * d1)
    } else {
        0x8040_2010_0804_0201u64 >> (-8 * d1)
    };
    let d2 = rank + file - 7;
    let fall = if d2 >= 0 {
        0x0102_0408_1020_4080u64 << (8 * d2)
    } else {
        0x0102_0408_1020_4080u64 >> (-8 * d2)
    };
    (rise | fall) ^ (1u64 << sq)
}

const fn king_adj(sq: usize) -> u64 {
    let f = (sq & 7) as i32;
    let r = (sq >> 3) as i32;
    let mut mask = 0u64;
    let mut dr = -1;
    while dr <= 1 {
        let mut df = -1;
        while df <= 1 {
            if dr != 0 || df != 0 {
                let nf = f + df;
                let nr = r + dr;
                if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
                    mask |= 1u64 << ((nr * 8 + nf) as usize);
                }
            }
            df += 1;
        }
        dr += 1;
    }
    mask
}

const fn knight_adj(sq: usize) -> u64 {
    let f = (sq & 7) as i32;
    let r = (sq >> 3) as i32;
    let deltas = [
        (-2, -1),
        (-2, 1),
        (-1, -2),
        (-1, 2),
        (1, -2),
        (1, 2),
        (2, -1),
        (2, 1),
    ];
    let mut mask = 0u64;
    let mut i = 0;
    while i < 8 {
        let nf = f + deltas[i].0;
        let nr = r + deltas[i].1;
        if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
            mask |= 1u64 << ((nr * 8 + nf) as usize);
        }
        i += 1;
    }
    mask
}

const ROOK_RAYS: [Bitboard; 64] = {
    let mut table = [Bitboard::EMPTY; 64];
    let mut sq = 0;
    while sq < 64 {
        table[sq] = Bitboard(rook_ray(sq));
        sq += 1;
    }
    table
};

const BISHOP_RAYS: [Bitboard; 64] = {
    let mut table = [Bitboard::EMPTY; 64];
    let mut sq = 0;
    while sq < 64 {
        table[sq] = Bitboard(bishop_ray(sq));
        sq += 1;
    }
    table
};

const ROOK_BOX: [Bitboard; 64] = {
    let mut table = [Bitboard::EMPTY; 64];
    let mut king = 0;
    while king < 64 {
        let mut adj = king_adj(king);
        let mut mask = 0u64;
        while adj != 0 {
            let sq = adj.trailing_zeros() as usize;
            mask |= rook_ray(sq);
            adj &= adj - 1;
        }
        table[king] = Bitboard(mask);
        king += 1;
    }
    table
};

const BISHOP_BOX: [Bitboard; 64] = {
    let mut table = [Bitboard::EMPTY; 64];
    let mut king = 0;
    while king < 64 {
        let mut adj = king_adj(king);
        let mut mask = 0u64;
        while adj != 0 {
            let sq = adj.trailing_zeros() as usize;
            mask |= bishop_ray(sq);
            adj &= adj - 1;
        }
        table[king] = Bitboard(mask);
        king += 1;
    }
    table
};

const KNIGHT_BOX: [Bitboard; 64] = {
    let mut table = [Bitboard::EMPTY; 64];
    let mut king = 0;
    while king < 64 {
        let mut adj = king_adj(king);
        let mut mask = 0u64;
        while adj != 0 {
            let sq = adj.trailing_zeros() as usize;
            mask |= knight_adj(sq);
            adj &= adj - 1;
        }
        table[king] = Bitboard(mask);
        king += 1;
    }
    table
};

/// The squares of the diagonal through a square that climbs toward the
/// h-file, and of the one that climbs toward the a-file.
fn diagonals(square: Square) -> (Bitboard, Bitboard) {
    let (file, rank) = (square.file() as i32, square.rank() as i32);
    let shifted = |line: u64, ranks: i32| {
        if ranks >= 0 {
            line << (8 * ranks)
        } else {
            line >> (-8 * ranks)
        }
    };
    (
        Bitboard(shifted(0x8040_2010_0804_0201, rank - file)),
        Bitboard(shifted(0x0102_0408_1020_4080, rank + file - 7)),
    )
}

/// What a position's legal moves are handed to, in their order, in groups
/// that can be counted without telling their moves apart.
trait Sink {
    fn one(&mut self, m: Move);
    /// A piece's moves from its square to each of these.
    fn piece(&mut self, from: Square, to: Bitboard);
    /// Pawn moves to each of these squares from `offset` before it, none of
    /// them a promotion.
    fn pawns(&mut self, to: Bitboard, offset: i32);
    /// Pawn moves that promote, to the queen first, on each of these squares
    /// from `offset` before it.
    fn promotions(&mut self, to: Bitboard, offset: i32);
    /// Drops of a piece of each of these roles on each of these squares,
    /// square by square.
    fn drops(&mut self, roles: &[Role], to: Bitboard);
    /// Pawn moves that promote to a king, on each of these squares from
    /// `offset` before it.
    fn crowns(&mut self, to: Bitboard, offset: i32);
    /// Whether it was handed a move.
    fn any(&self) -> bool;
}

fn before(to: Square, offset: i32) -> Square {
    Square::new((to as i32 - offset) as u32)
}

impl Sink for Moves {
    #[inline(always)]
    fn drops(&mut self, roles: &[Role], to: Bitboard) {
        for to in to {
            for &role in roles {
                self.push(Move::drop(role, to));
            }
        }
    }

    #[inline(always)]
    fn crowns(&mut self, to: Bitboard, offset: i32) {
        for to in to {
            self.push(Move::promote(before(to, offset), to, Role::King));
        }
    }

    #[inline(always)]
    fn any(&self) -> bool {
        self.len > 0
    }

    #[inline(always)]
    fn one(&mut self, m: Move) {
        self.push(m);
    }

    #[inline(always)]
    fn piece(&mut self, from: Square, to: Bitboard) {
        for to in to {
            self.push(Move::normal(from, to));
        }
    }

    #[inline(always)]
    fn pawns(&mut self, to: Bitboard, offset: i32) {
        for to in to {
            self.push(Move::normal(before(to, offset), to));
        }
    }

    #[inline(always)]
    fn promotions(&mut self, to: Bitboard, offset: i32) {
        for to in to {
            for role in [Role::Queen, Role::Rook, Role::Bishop, Role::Knight] {
                self.push(Move::promote(before(to, offset), to, role));
            }
        }
    }
}

/// The moves handed to it, counted, also tracking the side-to-move king's
/// non-castling legal move count (`king_moves`).
struct CountWithKing {
    total: usize,
    king: Square,
    king_moves: u32,
}

impl Sink for CountWithKing {
    #[inline(always)]
    fn drops(&mut self, roles: &[Role], to: Bitboard) {
        self.total += roles.len() * to.count();
    }

    #[inline(always)]
    fn crowns(&mut self, to: Bitboard, _: i32) {
        self.total += to.count();
    }

    #[inline(always)]
    fn any(&self) -> bool {
        self.total > 0
    }

    #[inline(always)]
    fn one(&mut self, _: Move) {
        self.total += 1;
    }

    #[inline(always)]
    fn piece(&mut self, from: Square, to: Bitboard) {
        let n = to.count();
        self.total += n;
        if from == self.king {
            self.king_moves = n as u32;
        }
    }

    #[inline(always)]
    fn pawns(&mut self, to: Bitboard, _: i32) {
        self.total += to.count();
    }

    #[inline(always)]
    fn promotions(&mut self, to: Bitboard, _: i32) {
        self.total += 4 * to.count();
    }
}

/// The moves handed to it, counted.
struct Count(usize);

impl Sink for Count {
    #[inline(always)]
    fn drops(&mut self, roles: &[Role], to: Bitboard) {
        self.0 += roles.len() * to.count();
    }

    #[inline(always)]
    fn crowns(&mut self, to: Bitboard, _: i32) {
        self.0 += to.count();
    }

    #[inline(always)]
    fn any(&self) -> bool {
        self.0 > 0
    }

    #[inline(always)]
    fn one(&mut self, _: Move) {
        self.0 += 1;
    }

    #[inline(always)]
    fn piece(&mut self, _: Square, to: Bitboard) {
        self.0 += to.count();
    }

    #[inline(always)]
    fn pawns(&mut self, to: Bitboard, _: i32) {
        self.0 += to.count();
    }

    #[inline(always)]
    fn promotions(&mut self, to: Bitboard, _: i32) {
        self.0 += 4 * to.count();
    }
}

/// What a position keeps of the checks on the king of the side to move and
/// of the pins to it. A game that reads neither keeps nothing, so that its
/// positions are 16 bytes smaller to copy.
pub trait Pins: Copy + Send + Sync + 'static {
    fn of(checkers: Bitboard, blockers: Bitboard) -> Self;
    /// The pieces that check the king.
    fn checkers(self) -> Bitboard;
    /// The pieces, of either side, that stand alone between the king and an
    /// enemy slider on its line: one of its own may move only along that
    /// line.
    fn blockers(self) -> Bitboard;
}

/// The checkers and the blockers.
#[derive(Clone, Copy)]
pub struct Lines(Bitboard, Bitboard);

impl Pins for Lines {
    #[inline]
    fn of(checkers: Bitboard, blockers: Bitboard) -> Lines {
        Lines(checkers, blockers)
    }

    #[inline]
    fn checkers(self) -> Bitboard {
        self.0
    }

    #[inline]
    fn blockers(self) -> Bitboard {
        self.1
    }
}

impl Pins for () {
    #[inline]
    fn of(_: Bitboard, _: Bitboard) {}

    #[inline]
    fn checkers(self) -> Bitboard {
        Bitboard::EMPTY
    }

    #[inline]
    fn blockers(self) -> Bitboard {
        Bitboard::EMPTY
    }
}

/// A move as a position lists it, with what its kind worked out to list
/// it (`Kind::Effect`). The effect comes first, in this order in memory:
/// with the move first, unused bytes lay between the two, and the search's
/// copy of a listed move into its list went through a second copy on the
/// stack.
#[repr(C)]
pub struct Listed<K: Kind> {
    pub effect: K::Effect,
    pub m: Move,
}

impl<K: Kind> Clone for Listed<K> {
    fn clone(&self) -> Listed<K> {
        *self
    }
}

impl<K: Kind> Copy for Listed<K> {}

/// What a game works out once for all of a position's moves (`Kind::Mover`).
pub trait Movers<'a, K: Kind>: Sized {
    fn of(pos: &'a Position<K>) -> Self;

    /// Builds a mover knowing whether the attacker is to move and whether
    /// `plain` will be queried for this node (`SHORTCUT` or `GROUP`), letting
    /// per-node masks stay lazy when unneeded.
    #[inline(always)]
    fn of_for(pos: &'a Position<K>, _attacking: bool, _need_plain: bool) -> Self {
        Self::of(pos)
    }

    #[inline(always)]
    fn key_after(&self, pos: &Position<K>, m: Move) -> u64 {
        pos.key_after(m, &pos.aim())
    }
}

/// Enemy-attack masks computed once per expanded attacker node in Antichess,
/// classifying non-offering quiet moves as `plain` for `Rules::GROUP`.
/// Whenever `!pos.has_capture()` and `(enemy & ours).is_empty()`, moving a
/// piece off `from` cannot unmask any enemy slider attack onto `ours`, so any
/// non-double-push move landing outside `enemy` guarantees the opponent has no
/// capture reply.
pub struct AntiMover<'a> {
    pos: &'a Position<Anti>,
    offers: Bitboard,
    active: bool,
    /// The attacker's moves that do not lose at once, against a king alone.
    kept: Option<Kept>,
}

impl<'a> Movers<'a, Anti> for AntiMover<'a> {
    #[inline(always)]
    fn of(pos: &'a Position<Anti>) -> AntiMover<'a> {
        AntiMover {
            pos,
            offers: Bitboard::EMPTY,
            active: false,
            kept: None,
        }
    }

    #[inline(always)]
    fn of_for(pos: &'a Position<Anti>, attacking: bool, need_plain: bool) -> AntiMover<'a> {
        let mut mover = Self::of(pos);
        if !attacking {
            return mover;
        }
        mover.kept = Kept::of(pos);
        if !need_plain || pos.has_capture() {
            return mover;
        }
        let us = pos.turn;
        let ours = pos.colors[side(us)];
        let enemy = pos.pseudo_attacks(!us);
        if (enemy & ours).is_empty() {
            mover.offers = enemy;
            mover.active = true;
        }
        mover
    }
}

impl AntiMover<'_> {
    #[inline(always)]
    fn loses(&self, m: Move) -> bool {
        self.kept.as_ref().is_some_and(|kept| !kept.contains(m))
    }

    #[inline(always)]
    fn is_plain(&self, m: Move) -> bool {
        self.active && !self.offers.contains(m.to()) && self.pos.passed(m).is_none()
    }
}

/// Nothing, in a game whose moves are Antichess's.
impl<'a, K: Kind> Movers<'a, K> for () {
    #[inline(always)]
    fn of(_: &'a Position<K>) {}
}

/// Enemy-king check masks computed once per expanded node for chess-like games
/// (`Standard`, `Chess960`, `ThreeChecks`, `Crazy`), shared between `plain`
/// move classification (`SHORTCUT`/`GROUP`) and `ThreeChecks` check counting.
pub struct CheckMover<'a, K: Kind> {
    pos: &'a Position<K>,
    aim: Aim,
}

impl<'a, K: Kind> Movers<'a, K> for CheckMover<'a, K> {
    #[inline(always)]
    fn of(pos: &'a Position<K>) -> CheckMover<'a, K> {
        CheckMover {
            pos,
            aim: pos.check_aim(),
        }
    }

    #[inline(always)]
    fn of_for(pos: &'a Position<K>, _attacking: bool, need_plain: bool) -> CheckMover<'a, K> {
        let aim = if need_plain || K::COUNTS_CHECKS {
            pos.check_aim()
        } else {
            Aim {
                king: pos.king,
                from: [Bitboard::EMPTY; 7],
                screens: Bitboard::EMPTY,
            }
        };
        CheckMover { pos, aim }
    }

    #[inline(always)]
    fn key_after(&self, pos: &Position<K>, m: Move) -> u64 {
        pos.key_after(m, &self.aim)
    }
}

impl<K: Kind> CheckMover<'_, K> {
    /// Whether `m` is provably a non-checking move: castling, en passant, and
    /// promotions return `false` so they are never skipped by `SHORTCUT` or
    /// held back by `GROUP`.
    #[inline(always)]
    fn is_plain(&self, m: Move) -> bool {
        if let Some(role) = Position::<K>::dropped(m) {
            return !self.aim.from[role as usize].contains(m.to());
        }
        if m.is_castle() || m.is_en_passant() || m.promotion().is_some() {
            return false;
        }
        let (from, to) = (m.from(), m.to());
        let role = usize::from(self.pos.squares[from as usize] & 7);
        !(self.aim.from[role].contains(to)
            || (self.aim.screens.contains(from) && !attacks::aligned(from, to, self.aim.king)))
    }
}

/// A game played on chess's board with chess's pieces: what its positions
/// hold beyond chess's and what its rules say beyond chess's, as a type the
/// position is compiled for, so that standard chess pays for none of it.
pub trait Kind: Clone + Send + Sync + Sized + 'static {
    /// shakmaty's position of the game.
    type Shakmaty: super::Game;
    /// What a position holds beyond chess's.
    type More: Copy + Send + Sync + 'static;
    /// What a position keeps of the checks and pins on its king: `Lines` in
    /// a game whose king is checked as chess's is, nothing in the others.
    type Pins: Pins;
    /// Whether a check changes what the position after a move holds: then
    /// the key after a move tells whether the move gives check.
    const COUNTS_CHECKS: bool = false;
    /// Whether the 50-move rule draws the game (`chess::Game::FIFTY`).
    const FIFTY: bool = <Self::Shakmaty as super::Game>::FIFTY;
    /// Whether the game is played with Antichess's moves in place of
    /// chess's: a king is a piece like the others, with no check to answer
    /// and no castling, a pawn promotes to one too, and a side that can take
    /// must. The side to move that has no move has won, and the game is
    /// drawn where nothing can ever be taken (`Position::locked`).
    const ANTI: bool = false;
    /// Whether the game has drops (`hand`): in the others no move is asked
    /// whether it is one.
    const DROPS: bool = false;
    /// Whether the game castles by Chess960's rule, from the king's and its
    /// rook's own squares (`Kind::rooks`): Chess960 alone, whose positions
    /// hold their rooks' files as what they hold beyond chess's. The others
    /// castle from the corners, with the king on the e-file.
    const CHESS960: bool = false;
    /// Fewest pieces on the board at which delayed quiet-move grouping and
    /// network guidance activate (`0` disables the endgame cutoff, e.g. for
    /// variants with pieces in hand or check counters). A standard chess search
    /// without a bound needs one more for its network.
    const MIN_ENDGAME_PIECES: u32 = 0;
    /// Whether the game accepts standard chess Syzygy tables (`.rtbw`/`.rtbz`).
    const SYZYGY: bool = false;

    /// The files of the rooks the castling rights castle with, in a game
    /// that castles by Chess960's rule (`STANDARD_ROOKS`).
    fn rooks(_: &Self::More) -> u16 {
        STANDARD_ROOKS
    }

    fn more(pos: &Self::Shakmaty) -> Self::More;

    /// The part of a key of what a position holds beyond chess's.
    fn zobrist<Z: ZobristValue>(_more: &Self::More) -> Z {
        Z::default()
    }

    fn hash(more: &Self::More) -> u64 {
        Self::zobrist::<Zobrist64>(more).0
    }

    /// What the position after a legal move holds, but for what a check
    /// changes, and the change to the key's part of it.
    fn moved(pos: &Position<Self>, _: Move) -> (Self::More, u64) {
        (pos.more, 0)
    }

    /// What the position after `mover`'s move holds, the move giving check
    /// or not.
    fn after(more: Self::More, _mover: Color, _check: bool) -> Self::More {
        more
    }

    /// The pieces `color` holds to drop, by role, in a game with drops.
    fn hand(_: &Self::More, _: Color) -> Option<[u8; 7]> {
        None
    }

    /// The pieces on the board that were promoted, in a game with drops.
    fn promoted(_: &Self::More) -> Bitboard {
        Bitboard::EMPTY
    }

    /// The checks `color` has left to give, in a game that counts them.
    fn checks(_: &Self::More, _: Color) -> Option<u8> {
        None
    }

    /// The side that has won by the game's own rules, where the game has
    /// ended by them.
    fn won(_: &Self::More) -> Option<Color> {
        None
    }

    /// Whether `color` can no longer win, whatever is played.
    fn cannot_win(pos: &Position<Self>, color: Color) -> bool;

    /// Whether the game's moves are its own and neither chess's nor
    /// Antichess's, as Atomic's are, whose captures blow up what stands
    /// around them. Such a game lists its moves, plays them and tells how
    /// it stands itself, by the functions below, and its positions keep
    /// nothing of chess's checks.
    const OWN_MOVES: bool = false;

    /// What listing a move works out beyond its child's key, kept for the
    /// game's scoring of the move: Atomic's blast, nothing in the others.
    type Effect: Copy + Send + Sync + Default + 'static;

    /// What the game works out once for all of a position's moves, to list
    /// them and to tell them apart: Atomic's `Mover`, nothing in the others.
    type Mover<'a>: Movers<'a, Self>;

    /// Each legal move that `take` lists (`Play::each_move`), in the game's
    /// order, with what listing it worked out, the key of the position
    /// after it and whether it starts the 50-move counter again. Returns
    /// how many legal moves `take` counted.
    fn children(
        _: &Position<Self>,
        _: &Self::Mover<'_>,
        _take: impl FnMut(Move) -> Take,
        _each: impl FnMut(Move, Self::Effect, u64, bool),
    ) -> u32 {
        unreachable!("chess's moves")
    }

    /// Whether a move is plain (`Play::plain`).
    fn plain(_: &Self::Mover<'_>, _: Move) -> bool {
        false
    }

    /// Whether a move is known to lose (`Play::loses`).
    #[inline(always)]
    fn loses(_: &Self::Mover<'_>, _: Move) -> bool {
        false
    }

    /// The squares that a legal move but castling empties, and whether it takes
    /// a piece.
    fn emptied(pos: &Position<Self>, m: Move) -> (Bitboard, bool) {
        if Position::<Self>::dropped(m).is_some() {
            return (Bitboard::EMPTY, false);
        }
        let (from, to) = (m.from(), m.to());
        let taken = if m.is_en_passant() {
            Bitboard::from_square(Square::from_coords(to.file(), from.rank()))
        } else {
            pos.occupied & Bitboard::from_square(to)
        };
        (taken.with(from), taken.any())
    }

    /// How many legal moves a position has.
    fn count(_: &Position<Self>) -> usize {
        unreachable!("chess's moves")
    }

    /// Legal moves without computing full child effects (for fast Syzygy probes).
    fn legal_moves(_: &Position<Self>) -> Moves {
        unreachable!("chess's moves")
    }

    /// Legal capture moves without computing full child effects.
    fn legal_captures(_: &Position<Self>) -> Moves {
        unreachable!("chess's moves")
    }

    /// Whether a move that is legal but for where it leaves the kings is
    /// legal: asked of a capture in passing.
    fn legal(_: &Position<Self>, _: Move) -> bool {
        unreachable!("chess's moves")
    }

    /// The position after a legal move.
    fn played(_: &Position<Self>, _: Move) -> Position<Self> {
        unreachable!("chess's moves")
    }

    /// Whether the side to move is in check.
    fn in_check(_: &Position<Self>) -> bool {
        unreachable!("chess's moves")
    }

    /// How the game stands in a position with `moves` legal moves.
    fn ending(_: &Position<Self>, _moves: usize) -> Ending {
        unreachable!("chess's moves")
    }
}

/// Standard chess.
#[derive(Clone)]
pub enum Standard {}

impl Kind for Standard {
    type Shakmaty = Chess;
    type More = ();
    type Pins = Lines;
    type Effect = ();
    type Mover<'a> = CheckMover<'a, Standard>;
    const MIN_ENDGAME_PIECES: u32 = 7;
    const SYZYGY: bool = true;

    fn more(_: &Chess) {}

    fn cannot_win(pos: &Position, color: Color) -> bool {
        pos.cannot_mate(color)
    }

    #[inline(always)]
    fn plain(mover: &CheckMover<'_, Standard>, m: Move) -> bool {
        mover.is_plain(m)
    }
}

/// Chess960: standard chess but for castling, which goes from the king's
/// and its rook's own squares on their first rank. Its positions hold the
/// files of the rooks their castling rights castle with, which stay as the
/// root's were: a rook with a right to castle loses it once it moves. They
/// are no part of the key, as no game reaches two positions told apart by
/// them alone.
#[derive(Clone)]
pub enum Chess960 {}

impl Kind for Chess960 {
    type Shakmaty = Chess;
    type More = u16;
    type Pins = Lines;
    type Effect = ();
    type Mover<'a> = CheckMover<'a, Chess960>;
    const CHESS960: bool = true;
    const MIN_ENDGAME_PIECES: u32 = 7;
    const SYZYGY: bool = true;

    fn more(pos: &Chess) -> u16 {
        rights_of(pos.castles()).1
    }

    #[inline(always)]
    fn rooks(rooks: &u16) -> u16 {
        *rooks
    }

    fn cannot_win(pos: &Position<Chess960>, color: Color) -> bool {
        pos.cannot_mate(color)
    }

    #[inline(always)]
    fn plain(mover: &CheckMover<'_, Chess960>, m: Move) -> bool {
        mover.is_plain(m)
    }
}

/// Three-check: a position holds the checks each side has left to give,
/// Black's and then White's, and the side that has none left has won.
#[derive(Clone)]
pub enum ThreeChecks {}

impl Kind for ThreeChecks {
    type Shakmaty = ThreeCheck;
    type More = [u8; 2];
    type Pins = Lines;
    type Effect = ();
    type Mover<'a> = CheckMover<'a, ThreeChecks>;
    const COUNTS_CHECKS: bool = true;

    fn more(pos: &ThreeCheck) -> [u8; 2] {
        let left = pos.remaining_checks().expect("Three-check counts checks");
        [u32::from(left.black) as u8, u32::from(left.white) as u8]
    }

    fn zobrist<Z: ZobristValue>(more: &[u8; 2]) -> Z {
        let mut key = Z::default();
        for color in Color::ALL {
            let left = RemainingChecks::new(u32::from(more[side(color)]));
            key ^= Z::zobrist_for_remaining_checks(color, left);
        }
        key
    }

    fn after(mut more: [u8; 2], mover: Color, check: bool) -> [u8; 2] {
        if check {
            more[side(mover)] = more[side(mover)].saturating_sub(1);
        }
        more
    }

    fn checks(more: &[u8; 2], color: Color) -> Option<u8> {
        Some(more[side(color)])
    }

    fn won(more: &[u8; 2]) -> Option<Color> {
        if more[side(Color::White)] == 0 {
            Some(Color::White)
        } else if more[side(Color::Black)] == 0 {
            Some(Color::Black)
        } else {
            None
        }
    }

    /// Any piece left can give check.
    fn cannot_win(pos: &Position<ThreeChecks>, color: Color) -> bool {
        (pos.colors[side(color)] & !pos.roles[Role::King as usize]).is_empty()
    }

    #[inline(always)]
    fn plain(mover: &CheckMover<'_, ThreeChecks>, m: Move) -> bool {
        mover.is_plain(m)
    }
}

/// What a Crazyhouse position holds beyond chess's: the pieces each side
/// holds to drop, Black's and then White's, by role, and the pieces on the
/// board that were promoted, which go to a hand as pawns.
#[derive(Clone, Copy)]
pub struct Hands {
    held: [[u8; 7]; 2],
    promoted: Bitboard,
}

fn held_hash(color: Color, role: usize, held: u8) -> u64 {
    Zobrist64::zobrist_for_pocket(color, Role::ALL[role - 1], held).0
}

pub(crate) fn promoted_hash(square: Square) -> u64 {
    Zobrist64::zobrist_for_promoted(square).0
}

/// Crazyhouse by Lichess's rules: a piece taken goes to the taker's hand, to
/// be dropped on an empty square in place of a move, a pawn not on the first
/// or the last rank. It has no 50-move rule.
#[derive(Clone)]
pub enum Crazy {}

impl Kind for Crazy {
    type Shakmaty = Crazyhouse;
    type More = Hands;
    type Pins = Lines;
    type Effect = ();
    type Mover<'a> = CheckMover<'a, Crazy>;
    const DROPS: bool = true;

    fn more(pos: &Crazyhouse) -> Hands {
        let pockets = pos.pockets().expect("Crazyhouse has hands");
        let mut held = [[0; 7]; 2];
        for color in Color::ALL {
            for role in Role::ALL {
                held[side(color)][role as usize] = *pockets.get(color).get(role);
            }
        }
        Hands {
            held,
            promoted: pos.promoted(),
        }
    }

    fn zobrist<Z: ZobristValue>(more: &Hands) -> Z {
        let mut key = Z::default();
        for color in Color::ALL {
            for (role, &held) in more.held[side(color)].iter().enumerate().skip(1) {
                key ^= Z::zobrist_for_pocket(color, Role::ALL[role - 1], held);
            }
        }
        for square in more.promoted {
            key ^= Z::zobrist_for_promoted(square);
        }
        key
    }

    fn moved(pos: &Position<Crazy>, m: Move) -> (Hands, u64) {
        let us = pos.turn;
        let mut more = pos.more;
        let mut delta = 0;
        // A piece into the mover's hand or out of it.
        let mut hold = |more: &mut Hands, role: usize, taken: bool| {
            let held = &mut more.held[side(us)][role];
            delta ^= held_hash(us, role, *held);
            *held = if taken { *held + 1 } else { *held - 1 };
            delta ^= held_hash(us, role, *held);
        };
        if let Some(role) = m.dropped() {
            hold(&mut more, role as usize, false);
        } else if m.is_en_passant() {
            hold(&mut more, Role::Pawn as usize, true);
        } else if !m.is_castle() {
            let (from, to) = (m.from(), m.to());
            let captured = pos.squares[to as usize];
            if captured != 0 {
                let role = if more.promoted.contains(to) {
                    Role::Pawn as usize
                } else {
                    usize::from(captured & 7)
                };
                hold(&mut more, role, true);
            }
            // The mark of a promoted piece goes with it, off the piece it
            // takes.
            let promoted = more.promoted.contains(from) || m.promotion().is_some();
            for (square, marked) in [(from, false), (to, promoted)] {
                if more.promoted.contains(square) != marked {
                    more.promoted.toggle(square);
                    delta ^= promoted_hash(square);
                }
            }
        }
        (more, delta)
    }

    fn hand(more: &Hands, color: Color) -> Option<[u8; 7]> {
        Some(more.held[side(color)])
    }

    fn promoted(more: &Hands) -> Bitboard {
        more.promoted
    }

    /// As shakmaty tells it: three pieces at most on the board and in the
    /// hands, none of them a pawn, a rook, a queen or a promoted piece.
    fn cannot_win(pos: &Position<Crazy>, _: Color) -> bool {
        let roles = &pos.roles;
        let held = &pos.more.held;
        let in_hands: usize = held.iter().flatten().map(|&held| usize::from(held)).sum();
        let heavy =
            roles[Role::Pawn as usize] | roles[Role::Rook as usize] | roles[Role::Queen as usize];
        pos.occupied.count() + in_hands <= 3
            && pos.more.promoted.is_empty()
            && heavy.is_empty()
            && [Role::Pawn, Role::Rook, Role::Queen]
                .into_iter()
                .all(|role| held[0][role as usize] == 0 && held[1][role as usize] == 0)
    }

    #[inline(always)]
    fn plain(mover: &CheckMover<'_, Crazy>, m: Move) -> bool {
        mover.is_plain(m)
    }
}

/// Antichess by Lichess's rules: its positions hold nothing beyond chess's,
/// without castling rights, and its moves are its own (`Kind::ANTI`).
#[derive(Clone)]
pub enum Anti {}

impl Kind for Anti {
    type Shakmaty = Antichess;
    type More = ();
    type Pins = ();
    type Effect = ();
    type Mover<'a> = AntiMover<'a>;
    const ANTI: bool = true;

    fn more(_: &Antichess) {}

    /// The search asks only whether the game is drawn (`Position::locked`).
    fn cannot_win(_: &Position<Anti>, _: Color) -> bool {
        false
    }

    #[inline(always)]
    fn plain(mover: &AntiMover<'_>, m: Move) -> bool {
        mover.is_plain(m)
    }

    #[inline(always)]
    fn loses(mover: &AntiMover<'_>, m: Move) -> bool {
        mover.loses(m)
    }
}

impl<K: Kind> Position<K> {
    /// Squares attacked by any piece of `color` on `self.occupied`.
    #[inline]
    pub(crate) fn pseudo_attacks(&self, color: Color) -> Bitboard {
        let theirs = self.colors[side(color)];
        let pawns = self.roles[Role::Pawn as usize] & theirs;
        let (west, east) = if color.is_white() { (7, 9) } else { (-9, -7) };
        let mut att = (pawns & !Bitboard::from_file(File::A)).shift(west)
            | (pawns & !Bitboard::from_file(File::H)).shift(east);
        for sq in self.roles[Role::Knight as usize] & theirs {
            att |= attacks::knight_attacks(sq);
        }
        for sq in self.roles[Role::King as usize] & theirs {
            att |= attacks::king_attacks(sq);
        }
        for sq in (self.roles[Role::Bishop as usize] | self.roles[Role::Queen as usize]) & theirs {
            att |= attacks::bishop_attacks(sq, self.occupied);
        }
        for sq in (self.roles[Role::Rook as usize] | self.roles[Role::Queen as usize]) & theirs {
            att |= attacks::rook_attacks(sq, self.occupied);
        }
        att
    }
}

impl Position<Anti> {
    /// Whether the side to move has at least one legal Antichess capture.
    #[inline]
    pub fn has_capture(&self) -> bool {
        self.anti_has_capture()
    }
}

/// From where the side to move checks the other king: the squares each of
/// its pieces would check it from, by role, and its own pieces that stand
/// alone between that king and a slider of its side, which check by leaving
/// the line.
struct Aim {
    king: Square,
    from: [Bitboard; 7],
    screens: Bitboard,
}

/// Its fields are the crate's, for a game that plays moves of its own on it
/// (`Kind::OWN_MOVES`, `crate::board`).
pub struct Position<K: Kind = Standard> {
    /// The piece on each square: 0 for none, else the role plus 8 for white.
    pub(crate) squares: [u8; 64],
    pub(crate) roles: [Bitboard; 7],
    pub(crate) colors: [Bitboard; 2],
    pub(crate) occupied: Bitboard,
    pub(crate) turn: Color,
    pub(crate) castling: u8,
    /// The square a pawn passed over moving two squares, if one just did and
    /// taking it there is legal.
    pub(crate) ep: Option<Square>,
    pub(crate) halfmoves: u32,
    pub(crate) key: u64,
    /// The king of the side to move, in a game whose king is checked as
    /// chess's is (`Kind::ANTI`'s and `Kind::OWN_MOVES`'s are not, and have
    /// neither this nor the next).
    king: Square,
    /// The checks on it and the pins to it.
    pins: K::Pins,
    /// What the game's positions hold beyond chess's.
    pub(crate) more: K::More,
}

/// A position is copied whole, as one block.
impl<K: Kind> Copy for Position<K> {}

impl<K: Kind> Clone for Position<K> {
    fn clone(&self) -> Position<K> {
        *self
    }
}

impl<K: Kind> Position<K> {
    /// The position shakmaty holds, with its key.
    pub fn of(pos: &K::Shakmaty) -> Position<K> {
        let mut squares = [0; 64];
        let mut roles = [Bitboard::EMPTY; 7];
        let mut colors = [Bitboard::EMPTY; 2];
        for (square, piece) in pos.board().iter() {
            squares[square as usize] = code(piece);
            roles[piece.role as usize].add(square);
            colors[side(piece.color)].add(square);
        }
        let (castling, _) = rights_of(pos.castles());
        let mut position = Position {
            squares,
            roles,
            colors,
            occupied: pos.board().occupied(),
            turn: pos.turn(),
            castling,
            ep: None,
            halfmoves: pos.halfmoves(),
            key: 0,
            king: Square::A1,
            pins: K::Pins::of(Bitboard::EMPTY, Bitboard::EMPTY),
            more: K::more(pos),
        };
        position.look();
        position.ep = pos
            .maybe_ep_square()
            .filter(|&passed| position.takes_in_passing(passed));
        position.key = position.zobrist::<Zobrist64>().0;
        position
    }

    /// The position's key from scratch, in as many bits as asked for. It reads
    /// the bitboards alone, which a light child has too (`play_for_start`).
    fn zobrist<Z: ZobristValue>(&self) -> Z {
        let mut key = K::zobrist::<Z>(&self.more);
        for (bit, (color, castling_side)) in RIGHTS.iter().enumerate() {
            if self.castling & (1 << bit) != 0 {
                key ^= Z::zobrist_for_castling_right(*color, *castling_side);
            }
        }
        if let Some(passed) = self.ep {
            key ^= Z::zobrist_for_en_passant_file(passed.file());
        }
        for role in Role::ALL {
            for square in self.roles[role as usize] {
                let color = Color::from_white(self.colors[side(Color::White)].contains(square));
                key ^= Z::zobrist_for_piece(square, Piece { color, role });
            }
        }
        if self.turn.is_white() {
            key ^= Z::zobrist_for_white_turn();
        }
        key
    }

    pub fn turn(&self) -> Color {
        self.turn
    }

    /// The 50-move counter.
    pub fn halfmoves(&self) -> u32 {
        self.halfmoves
    }

    /// The same, but 0 throughout a game without the rule.
    #[inline(always)]
    pub fn counter(&self) -> u32 {
        if K::FIFTY { self.halfmoves } else { 0 }
    }

    /// The position's key, shakmaty's (`chess::key`).
    pub fn key(&self) -> u64 {
        self.key
    }

    /// How many pieces stand on the board.
    #[inline(always)]
    pub fn pieces(&self) -> u32 {
        self.occupied.count() as u32
    }

    /// Whether either side still holds any castling right.
    #[inline(always)]
    pub fn has_castling(&self) -> bool {
        self.castling != 0
    }

    /// Whether a legal en passant capture is currently available.
    #[inline(always)]
    pub fn has_ep(&self) -> bool {
        self.ep.is_some()
    }

    /// The legal en passant destination square, if one is currently available.
    #[inline(always)]
    pub fn ep(&self) -> Option<Square> {
        self.ep
    }

    /// Per-side 24-bit material counts `(white, black)`, four bits per role
    /// `(P, N, B, R, Q, K)`, for `<= 7`-piece positions.
    #[inline(always)]
    pub fn side_material_keys(&self) -> (u32, u32) {
        let side_code = |color: Color| -> u32 {
            let ours = self.colors[side(color)];
            (self.roles[Role::Pawn as usize] & ours).count() as u32
                | (((self.roles[Role::Knight as usize] & ours).count() as u32) << 4)
                | (((self.roles[Role::Bishop as usize] & ours).count() as u32) << 8)
                | (((self.roles[Role::Rook as usize] & ours).count() as u32) << 12)
                | (((self.roles[Role::Queen as usize] & ours).count() as u32) << 16)
                | (((self.roles[Role::King as usize] & ours).count() as u32) << 20)
        };
        (side_code(Color::White), side_code(Color::Black))
    }

    /// Canonical color-symmetric material signature for `<= 7`-piece positions:
    /// four bits per role `(P, N, B, R, Q, K)` for each side, ordered high/low.
    #[inline(always)]
    pub fn material_key(&self) -> u64 {
        let (white, black) = self.side_material_keys();
        let (hi, lo) = if white >= black {
            (white, black)
        } else {
            (black, white)
        };
        (u64::from(hi) << 24) | u64::from(lo)
    }

    /// Whether a legal move captures a piece (including en passant).
    #[inline(always)]
    pub fn is_capture(&self, m: Move) -> bool {
        if Self::dropped(m).is_some() {
            return false;
        }
        m.is_en_passant() || (!Self::castles(m) && self.squares[m.to() as usize] != 0)
    }

    /// Fast sound check for whether the side to move might have any capture
    /// (including en passant). May have false positives when a piece is pinned
    /// or a king cannot capture safely, never false negatives.
    #[inline]
    pub fn has_pseudo_capture(&self) -> bool {
        if self.ep.is_some() {
            return true;
        }
        let us = self.turn;
        let ours = self.colors[side(us)];
        let theirs = self.colors[side(!us)];
        if theirs.is_empty() {
            return false;
        }
        let role = |r: Role| self.roles[r as usize] & ours;
        let pawns = role(Role::Pawn);
        if pawns.any() {
            let (west, east) = if us.is_white() { (7, 9) } else { (-9, -7) };
            if (((pawns & !Bitboard::from_file(File::A)).shift(west)
                | (pawns & !Bitboard::from_file(File::H)).shift(east))
                & theirs)
                .any()
            {
                return true;
            }
        }
        for from in role(Role::Knight) {
            if (attacks::knight_attacks(from) & theirs).any() {
                return true;
            }
        }
        for from in role(Role::Bishop) | role(Role::Queen) {
            if (attacks::bishop_attacks(from, self.occupied) & theirs).any() {
                return true;
            }
        }
        for from in role(Role::Rook) | role(Role::Queen) {
            if (attacks::rook_attacks(from, self.occupied) & theirs).any() {
                return true;
            }
        }
        if !K::OWN_MOVES {
            for from in role(Role::King) {
                if (attacks::king_attacks(from) & theirs).any() {
                    return true;
                }
            }
        }
        false
    }

    /// Whether the side to move has at least one non-capturing pseudo-legal
    /// move (exact for Antichess when no capture is available).
    #[inline]
    pub fn has_quiet_move(&self) -> bool {
        self.quiet_square_but(Bitboard::EMPTY).is_some()
    }

    /// Where the side to move can go without a capture, but for these squares.
    #[inline(always)]
    fn quiet_square_but(&self, squares: Bitboard) -> Option<Square> {
        let us = self.turn;
        let ours = self.colors[side(us)];
        let empty = !(self.occupied | squares);
        let role = |r: Role| self.roles[r as usize] & ours;
        let step = if us.is_white() { 8 } else { -8 };
        if let Some(to) = (role(Role::Pawn).shift(step) & empty).first() {
            return Some(to);
        }
        for from in role(Role::Knight) {
            if let Some(to) = (attacks::knight_attacks(from) & empty).first() {
                return Some(to);
            }
        }
        for from in role(Role::Bishop) | role(Role::Queen) {
            if let Some(to) = (attacks::bishop_attacks(from, self.occupied) & empty).first() {
                return Some(to);
            }
        }
        for from in role(Role::Rook) | role(Role::Queen) {
            if let Some(to) = (attacks::rook_attacks(from, self.occupied) & empty).first() {
                return Some(to);
            }
        }
        for from in role(Role::King) {
            if let Some(to) = (attacks::king_attacks(from) & empty).first() {
                return Some(to);
            }
        }
        None
    }

    /// Whether a side has at least one piece left on the board.
    #[inline(always)]
    pub fn has_pieces(&self, color: Color) -> bool {
        self.colors[side(color)].any()
    }

    /// Legal moves without computing full child effects (faster than `moves()`
    /// for Atomic tablebase probes).
    pub fn legal_moves_only(&self) -> Moves {
        if K::OWN_MOVES {
            K::legal_moves(self)
        } else {
            self.moves()
        }
    }

    /// Legal capture moves only.
    pub fn legal_captures(&self) -> Moves {
        if K::OWN_MOVES {
            K::legal_captures(self)
        } else {
            let mut out = Moves::new();
            for &m in self.moves().as_slice() {
                if self.is_capture(m) {
                    out.push(m);
                }
            }
            out
        }
    }

    /// The position as shakmaty sets one up.
    pub fn to_setup(&self) -> Setup {
        let more = &self.more;
        let held = |color| {
            let hand = K::hand(more, color)?;
            Some(ByRole::new_with(|role| hand[role as usize]))
        };
        let checks = |color| K::checks(more, color).map(|left| RemainingChecks::new(left.into()));
        let mut setup = Setup::empty();
        setup.board = self.board();
        setup.promoted = K::promoted(more);
        setup.pockets = held(Color::White)
            .zip(held(Color::Black))
            .map(|(white, black)| ByColor { black, white });
        setup.turn = self.turn;
        setup.castling_rights = rights_setup(self.castling, K::rooks(more));
        setup.ep_square = self.ep;
        setup.remaining_checks = checks(Color::White)
            .zip(checks(Color::Black))
            .map(|(white, black)| ByColor { black, white });
        setup.halfmoves = self.halfmoves;
        setup
    }

    /// shakmaty's position of this one, for what reads shakmaty's, as the
    /// tables do: none where shakmaty would not hold it.
    pub fn to_game(&self) -> Option<K::Shakmaty> {
        let mode = CastlingMode::from_chess960(K::CHESS960);
        K::Shakmaty::from_setup(self.to_setup(), mode)
            .or_else(PositionError::ignore_too_much_material)
            .ok()
    }

    pub fn fen(&self) -> String {
        let fen = Fen::try_from_setup(self.to_setup());
        fen.unwrap_or_else(LossyFenError::ignore).to_string()
    }

    /// Whether the side to move is in check.
    pub fn is_check(&self) -> bool {
        if K::OWN_MOVES {
            return K::in_check(self);
        }
        self.pins.checkers().any()
    }

    /// The piece on each square, as a code: 0 for none, else the role plus
    /// 8 for white.
    pub fn squares(&self) -> &[u8; 64] {
        &self.squares
    }

    pub fn occupied(&self) -> Bitboard {
        self.occupied
    }

    pub fn by_color(&self, color: Color) -> Bitboard {
        self.colors[side(color)]
    }

    pub fn by_role(&self, role: Role) -> Bitboard {
        self.roles[role as usize]
    }

    pub fn by_piece(&self, piece: Piece) -> Bitboard {
        self.roles[piece.role as usize] & self.colors[side(piece.color)]
    }

    pub fn piece_at(&self, square: Square) -> Option<Piece> {
        piece(self.squares[square as usize])
    }

    pub fn role_at(&self, square: Square) -> Option<Role> {
        self.piece_at(square).map(|piece| piece.role)
    }

    /// The pieces on their squares, as shakmaty holds them.
    pub fn board(&self) -> shakmaty::Board {
        let roles = ByRole {
            pawn: self.roles[Role::Pawn as usize],
            knight: self.roles[Role::Knight as usize],
            bishop: self.roles[Role::Bishop as usize],
            rook: self.roles[Role::Rook as usize],
            queen: self.roles[Role::Queen as usize],
            king: self.roles[Role::King as usize],
        };
        let colors = ByColor {
            black: self.colors[side(Color::Black)],
            white: self.colors[side(Color::White)],
        };
        shakmaty::Board::try_from_bitboards(roles, colors).expect("a piece a square")
    }

    fn by(&self, color: Color, role: Role) -> Bitboard {
        self.roles[role as usize] & self.colors[side(color)]
    }

    /// The pieces of a color that attack a square, sliders seeing through
    /// `occupied`.
    fn attackers(&self, square: Square, color: Color, occupied: Bitboard) -> Bitboard {
        let roles = &self.roles;
        let diagonal = roles[Role::Bishop as usize] | roles[Role::Queen as usize];
        let straight = roles[Role::Rook as usize] | roles[Role::Queen as usize];
        self.colors[side(color)]
            & ((attacks::rook_attacks(square, occupied) & straight)
                | (attacks::bishop_attacks(square, occupied) & diagonal)
                | (attacks::knight_attacks(square) & roles[Role::Knight as usize])
                | (attacks::king_attacks(square) & roles[Role::King as usize])
                | (attacks::pawn_attacks(!color, square) & roles[Role::Pawn as usize]))
    }

    /// Whether any piece of `color` attacks `square` with `occupied`, short-
    /// circuiting cheap non-slider checks before slider magic lookups.
    #[inline(always)]
    fn is_attacked(&self, square: Square, color: Color, occupied: Bitboard) -> bool {
        let theirs = self.colors[side(color)];
        let roles = &self.roles;
        if (theirs
            & ((attacks::pawn_attacks(!color, square) & roles[Role::Pawn as usize])
                | (attacks::knight_attacks(square) & roles[Role::Knight as usize])
                | (attacks::king_attacks(square) & roles[Role::King as usize])))
            .any()
        {
            return true;
        }
        let diagonal = theirs & (roles[Role::Bishop as usize] | roles[Role::Queen as usize]);
        if diagonal.any() && (attacks::bishop_attacks(square, occupied) & diagonal).any() {
            return true;
        }
        let straight = theirs & (roles[Role::Rook as usize] | roles[Role::Queen as usize]);
        straight.any() && (attacks::rook_attacks(square, occupied) & straight).any()
    }

    /// Subset of `candidates` (adjacent to `king`) not attacked by `!defender`
    /// with `occupied`, eliminating pawn/king/knight attacks in bulk and
    /// checking only the smaller of remaining candidates vs box-aligned sliders.
    #[inline(always)]
    fn safe_king_squares(
        &self,
        king: Square,
        defender: Color,
        mut candidates: Bitboard,
        occupied: Bitboard,
    ) -> Bitboard {
        if candidates.is_empty() {
            return Bitboard::EMPTY;
        }
        let attacker = !defender;
        let theirs = self.colors[side(attacker)];
        let roles = &self.roles;
        if let Some(enemy_king) = (theirs & roles[Role::King as usize]).first() {
            candidates &= !attacks::king_attacks(enemy_king);
        }
        let pawns = theirs & roles[Role::Pawn as usize];
        if pawns.any() {
            let a_file = Bitboard::from_file(File::A);
            let h_file = Bitboard::from_file(File::H);
            let pawn_attacks = if attacker.is_white() {
                (pawns & !a_file).shift(7) | (pawns & !h_file).shift(9)
            } else {
                (pawns & !a_file).shift(-9) | (pawns & !h_file).shift(-7)
            };
            candidates &= !pawn_attacks;
        }
        if candidates.is_empty() {
            return Bitboard::EMPTY;
        }
        let ki = king as usize;
        for sq in theirs & roles[Role::Knight as usize] & KNIGHT_BOX[ki] {
            candidates &= !attacks::knight_attacks(sq);
        }
        if candidates.is_empty() {
            return Bitboard::EMPTY;
        }
        let queens = theirs & roles[Role::Queen as usize];
        let rooks = ((theirs & roles[Role::Rook as usize]) | queens) & ROOK_BOX[ki];
        if rooks.any() {
            if candidates.count() < rooks.count() {
                let mut keep = candidates;
                for sq in candidates {
                    if (attacks::rook_attacks(sq, occupied) & rooks).any() {
                        keep.discard(sq);
                    }
                }
                candidates = keep;
            } else {
                for sq in rooks {
                    if (ROOK_RAYS[sq as usize] & candidates).any() {
                        candidates &= !attacks::rook_attacks(sq, occupied);
                        if candidates.is_empty() {
                            return Bitboard::EMPTY;
                        }
                    }
                }
            }
            if candidates.is_empty() {
                return Bitboard::EMPTY;
            }
        }
        let bishops = ((theirs & roles[Role::Bishop as usize]) | queens) & BISHOP_BOX[ki];
        if bishops.any() {
            if candidates.count() < bishops.count() {
                let mut keep = candidates;
                for sq in candidates {
                    if (attacks::bishop_attacks(sq, occupied) & bishops).any() {
                        keep.discard(sq);
                    }
                }
                candidates = keep;
            } else {
                for sq in bishops {
                    if (BISHOP_RAYS[sq as usize] & candidates).any() {
                        candidates &= !attacks::bishop_attacks(sq, occupied);
                        if candidates.is_empty() {
                            return Bitboard::EMPTY;
                        }
                    }
                }
            }
        }
        candidates
    }

    /// Safe flight squares for `defender`'s king: adjacent squares not occupied
    /// by `defender` and not attacked by `!defender` (sliders X-raying the king).
    #[inline]
    pub fn king_flights(&self, defender: Color) -> u32 {
        let Some(king) = self.by(defender, Role::King).first() else {
            return 0;
        };
        let candidates = attacks::king_attacks(king) & !self.colors[side(defender)];
        self.safe_king_squares(king, defender, candidates, self.occupied.without(king))
            .count() as u32
    }

    /// Works out what the moves of the side to move depend on: its king, the
    /// checks on it and the blockers of its lines.
    fn look(&mut self) {
        if K::ANTI || K::OWN_MOVES {
            return;
        }
        let us = self.turn;
        let king = self
            .by(us, Role::King)
            .first()
            .expect("a king in a game with checks");
        let roles = &self.roles;
        let theirs = self.colors[side(!us)];
        let diagonal = roles[Role::Bishop as usize] | roles[Role::Queen as usize];
        let straight = roles[Role::Rook as usize] | roles[Role::Queen as usize];
        let ki = king as usize;
        let snipers = theirs & ((ROOK_RAYS[ki] & straight) | (BISHOP_RAYS[ki] & diagonal));
        let mut blockers = Bitboard::EMPTY;
        let mut checkers = theirs
            & ((attacks::knight_attacks(king) & roles[Role::Knight as usize])
                | (attacks::pawn_attacks(us, king) & roles[Role::Pawn as usize])
                | (attacks::king_attacks(king) & roles[Role::King as usize]));
        for sniper in snipers {
            let between = attacks::between(king, sniper) & self.occupied;
            if between.is_empty() {
                checkers.add(sniper);
            } else if !between.more_than_one() {
                blockers |= between;
            }
        }
        self.king = king;
        self.pins = K::Pins::of(checkers, blockers);
    }

    /// Whether taking en passant from a square leaves the king safe.
    fn passes_safely(&self, from: Square, to: Square) -> bool {
        if K::ANTI {
            return true;
        }
        if K::OWN_MOVES {
            return K::legal(self, Move::en_passant(from, to));
        }
        let taken = Square::from_coords(to.file(), from.rank());
        let occupied = self.occupied.toggled(from).toggled(taken).with(to);
        self.attackers(self.king, !self.turn, occupied)
            .without(taken)
            .is_empty()
    }

    /// Whether the side to move can take a pawn that passed over `passed`:
    /// not in a game that has ended, which has no move.
    pub(crate) fn takes_in_passing(&self, passed: Square) -> bool {
        let us = self.turn;
        K::won(&self.more).is_none()
            && (self.by(us, Role::Pawn) & attacks::pawn_attacks(!us, passed))
                .into_iter()
                .any(|from| self.passes_safely(from, passed))
    }

    /// The legal moves, in the order of `chess::listed`.
    pub fn moves(&self) -> Moves {
        let mut moves = Moves::new();
        self.generate(&mut moves);
        moves
    }

    /// How many legal moves there are, plus the side-to-move king's safe
    /// adjacent flight squares (`king_flights(self.turn)`), or in Antichess
    /// `u32::from(has_capture)`, computed in one pass.
    pub fn count_with_king(&self) -> (usize, u32) {
        if K::OWN_MOVES {
            return (K::count(self), 0);
        }
        if K::ANTI {
            let (count, has_capture) = self.count_unbound_with_capture();
            return (count, u32::from(has_capture));
        }
        let mut count = CountWithKing {
            total: 0,
            king: self.king,
            king_moves: 0,
        };
        self.generate(&mut count);
        debug_assert!(
            K::won(&self.more).is_some() || count.king_moves == self.king_flights(self.turn)
        );
        (count.total, count.king_moves)
    }

    /// How many legal moves there are, without listing them.
    pub fn count(&self) -> usize {
        if K::OWN_MOVES {
            return K::count(self);
        }
        if K::ANTI {
            return self.count_unbound();
        }
        let mut count = Count(0);
        self.generate(&mut count);
        count.0
    }

    /// Whether the side to move has at least one legal move, returning on the
    /// first move found instead of enumerating the full move count.
    pub fn has_legal_move(&self) -> bool {
        if K::OWN_MOVES {
            return K::count(self) > 0;
        }
        if K::ANTI {
            return self.has_anti_move();
        }
        if K::won(&self.more).is_some() {
            return false;
        }
        let us = self.turn;
        let ours = self.colors[side(us)];
        let checkers = self.pins.checkers();
        let blockers = self.pins.blockers();
        let free = ours & !blockers;
        if checkers.is_empty() {
            let empty = !self.occupied;
            let theirs = self.colors[side(!us)];
            let free_pawns = self.roles[Role::Pawn as usize] & free;
            if free_pawns.any() {
                let (west, east, forward) = if us.is_white() {
                    (7, 9, 8)
                } else {
                    (-9, -7, -8)
                };
                if (free_pawns.shift(forward) & empty).any()
                    || (((free_pawns & !Bitboard::from_file(File::A)).shift(west)
                        | (free_pawns & !Bitboard::from_file(File::H)).shift(east))
                        & theirs)
                        .any()
                {
                    return true;
                }
            }
            for from in self.roles[Role::Knight as usize] & free {
                if (attacks::knight_attacks(from) & !ours).any() {
                    return true;
                }
            }
            for from in
                (self.roles[Role::Bishop as usize] | self.roles[Role::Queen as usize]) & free
            {
                if (attacks::bishop_attacks(from, self.occupied) & !ours).any() {
                    return true;
                }
            }
            for from in (self.roles[Role::Rook as usize] | self.roles[Role::Queen as usize]) & free
            {
                if (attacks::rook_attacks(from, self.occupied) & !ours).any() {
                    return true;
                }
            }
            for to in attacks::king_attacks(self.king) & !ours {
                if !self.is_attacked(to, !us, self.occupied) {
                    return true;
                }
            }
            if (blockers & ours).any()
                || self.ep.is_some()
                || K::DROPS
                || (K::CHESS960 && self.castling != 0)
            {
                return self.count() > 0;
            }
            return false;
        }
        let sliders = checkers
            & (self.roles[Role::Bishop as usize]
                | self.roles[Role::Rook as usize]
                | self.roles[Role::Queen as usize]);
        let mut attacked = Bitboard::EMPTY;
        for checker in sliders {
            attacked |= attacks::ray(checker, self.king) ^ checker;
        }
        for to in attacks::king_attacks(self.king) & !ours & !attacked {
            if !self.is_attacked(to, !us, self.occupied) {
                return true;
            }
        }
        let Some(checker) = checkers.single_square() else {
            return false;
        };
        let between = attacks::between(self.king, checker);
        let target = between.with(checker);
        for from in self.roles[Role::Knight as usize] & free {
            if (attacks::knight_attacks(from) & target).any() {
                return true;
            }
        }
        for from in (self.roles[Role::Bishop as usize] | self.roles[Role::Queen as usize]) & free {
            if (attacks::bishop_attacks(from, self.occupied) & target).any() {
                return true;
            }
        }
        for from in (self.roles[Role::Rook as usize] | self.roles[Role::Queen as usize]) & free {
            if (attacks::rook_attacks(from, self.occupied) & target).any() {
                return true;
            }
        }
        let free_pawns = self.roles[Role::Pawn as usize] & free;
        if free_pawns.any() {
            if (free_pawns & attacks::pawn_attacks(!us, checker)).any() {
                return true;
            }
            if between.any() {
                let forward = if us.is_white() { 8 } else { -8 };
                let single = free_pawns.shift(forward) & !self.occupied;
                if (single & between).any() {
                    return true;
                }
                let fourth = if us.is_white() {
                    Bitboard::SOUTH
                } else {
                    Bitboard::NORTH
                };
                if (single.shift(forward) & fourth & !self.occupied & between).any() {
                    return true;
                }
            }
        }
        if let Some(to) = self.ep {
            for from in self.by(us, Role::Pawn) & attacks::pawn_attacks(!us, to) {
                if self.passes_safely(from, to) {
                    return true;
                }
            }
        }
        if let Some(hand) = K::hand(&self.more, us)
            && between.any()
        {
            if hand[Role::Knight as usize] > 0
                || hand[Role::Bishop as usize] > 0
                || hand[Role::Rook as usize] > 0
                || hand[Role::Queen as usize] > 0
            {
                return true;
            }
            if hand[Role::Pawn as usize] > 0 && (between & !Bitboard::BACKRANKS).any() {
                return true;
            }
        }
        false
    }

    /// The legal moves in their order: taking en passant; then, out of
    /// check, the pawns', the knights', the bishops', the rooks', the
    /// queens' and the king's, and castling to the king's side and to the
    /// queen's; in check, the king's first and then the others' that take
    /// the checker or step in its way. Inline, as in a game searched both
    /// with its network and without the compiler made it a call.
    #[inline(always)]
    fn generate<S: Sink>(&self, sink: &mut S) {
        if K::OWN_MOVES {
            let mover = K::Mover::of(self);
            K::children(self, &mover, |_| Take::List, |m, _, _, _| sink.one(m));
            return;
        }
        if K::ANTI {
            return self.takes_or_moves(sink);
        }
        // A game that has ended by its own rules has no move.
        if K::won(&self.more).is_some() {
            return;
        }
        let us = self.turn;
        let ours = self.colors[side(us)];
        if let Some(to) = self.ep {
            for from in self.by(us, Role::Pawn) & attacks::pawn_attacks(!us, to) {
                if self.passes_safely(from, to) {
                    sink.one(Move::en_passant(from, to));
                }
            }
        }
        if self.pins.checkers().is_empty() {
            self.others(!ours, sink);
            self.kings(!ours, sink);
            self.castle(CastlingSide::KingSide, sink);
            self.castle(CastlingSide::QueenSide, sink);
        } else {
            // A checking slider attacks along its line behind the king too.
            let sliders = self.pins.checkers()
                & (self.roles[Role::Bishop as usize]
                    | self.roles[Role::Rook as usize]
                    | self.roles[Role::Queen as usize]);
            let mut attacked = Bitboard::EMPTY;
            for checker in sliders {
                attacked |= attacks::ray(checker, self.king) ^ checker;
            }
            self.kings(!ours & !attacked, sink);
            if let Some(checker) = self.pins.checkers().single_square() {
                self.others(attacks::between(self.king, checker).with(checker), sink);
            }
        }
        // Drops, on any empty square or in a single checker's way: of each
        // piece held but pawns, square by square, and then of a pawn.
        if let Some(hand) = K::hand(&self.more, us) {
            let to = if self.pins.checkers().is_empty() {
                !self.occupied
            } else if let Some(checker) = self.pins.checkers().single_square() {
                attacks::between(checker, self.king)
            } else {
                Bitboard::EMPTY
            };
            let mut roles = [Role::Knight; 4];
            let mut held = 0;
            for role in [Role::Knight, Role::Bishop, Role::Rook, Role::Queen] {
                if hand[role as usize] > 0 {
                    roles[held] = role;
                    held += 1;
                }
            }
            sink.drops(&roles[..held], to);
            if hand[Role::Pawn as usize] > 0 {
                sink.drops(&[Role::Pawn], to & !Bitboard::BACKRANKS);
            }
        }
    }

    /// Antichess's moves in their order: the captures if there is one,
    /// those in passing first, and else the moves to empty squares.
    fn takes_or_moves<S: Sink>(&self, sink: &mut S) {
        let us = self.turn;
        if let Some(to) = self.ep {
            for from in self.by(us, Role::Pawn) & attacks::pawn_attacks(!us, to) {
                sink.one(Move::en_passant(from, to));
            }
        }
        self.unbound(self.colors[side(!us)], sink);
        if !sink.any() {
            self.unbound(!self.occupied, sink);
        }
    }

    /// How many moves Antichess has, as `takes_or_moves` hands them: each
    /// piece's attacks once, for its captures and for its other moves, which
    /// count only where nothing can be taken.
    fn count_unbound(&self) -> usize {
        self.count_unbound_with_capture().0
    }

    /// Counts Antichess legal moves and reports whether any capture exists.
    fn count_unbound_with_capture(&self) -> (usize, bool) {
        let us = self.turn;
        let ours = self.colors[side(us)];
        let theirs = self.colors[side(!us)];
        let empty = !self.occupied;
        let role = |role: Role| self.roles[role as usize] & ours;
        // A pawn that reaches the last rank becomes one of five pieces.
        let reaching = |to: Bitboard| to.count() + 4 * (to & Bitboard::BACKRANKS).count();
        let pawns = role(Role::Pawn);
        let (west, east, forward) = if us.is_white() {
            (7, 9, 8)
        } else {
            (-9, -7, -8)
        };
        let mut takes = reaching((pawns & !Bitboard::from_file(File::A)).shift(west) & theirs)
            + reaching((pawns & !Bitboard::from_file(File::H)).shift(east) & theirs);
        if let Some(to) = self.ep {
            takes += (pawns & attacks::pawn_attacks(!us, to)).count();
        }
        if takes > 0 {
            for from in role(Role::Knight) {
                takes += (attacks::knight_attacks(from) & theirs).count();
            }
            for from in role(Role::Bishop) | role(Role::Queen) {
                takes += (attacks::bishop_attacks(from, self.occupied) & theirs).count();
            }
            for from in role(Role::Rook) | role(Role::Queen) {
                takes += (attacks::rook_attacks(from, self.occupied) & theirs).count();
            }
            for from in role(Role::King) {
                takes += (attacks::king_attacks(from) & theirs).count();
            }
            return (takes, true);
        }
        let mut quiet = 0;
        let mut add = |attacked: Bitboard| {
            takes += (attacked & theirs).count();
            quiet += (attacked & empty).count();
        };
        for from in role(Role::Knight) {
            add(attacks::knight_attacks(from));
        }
        // A queen's as a bishop's and a rook's.
        for from in role(Role::Bishop) | role(Role::Queen) {
            add(attacks::bishop_attacks(from, self.occupied));
        }
        for from in role(Role::Rook) | role(Role::Queen) {
            add(attacks::rook_attacks(from, self.occupied));
        }
        for from in role(Role::King) {
            add(attacks::king_attacks(from));
        }
        if takes > 0 {
            return (takes, true);
        }
        let single = pawns.shift(forward) & empty;
        let fourth = if us.is_white() {
            Bitboard::SOUTH
        } else {
            Bitboard::NORTH
        };
        (
            quiet + reaching(single) + (single.shift(forward) & fourth & empty).count(),
            false,
        )
    }

    /// Antichess's moves to `target`: every piece's but the kings', then the
    /// promotions to a king, in the order of those to a queen, then the
    /// kings', each to any square beside it.
    fn unbound<S: Sink>(&self, target: Bitboard, sink: &mut S) {
        let us = self.turn;
        self.others(target, sink);
        let pawns = self.by(us, Role::Pawn);
        let last = target & Bitboard::BACKRANKS;
        let (west, east, forward) = if us.is_white() {
            (7, 9, 8)
        } else {
            (-9, -7, -8)
        };
        let theirs = self.colors[side(!us)];
        let a_file = Bitboard::from_file(File::A);
        let h_file = Bitboard::from_file(File::H);
        sink.crowns((pawns & !a_file).shift(west) & theirs & last, west);
        sink.crowns((pawns & !h_file).shift(east) & theirs & last, east);
        sink.crowns(pawns.shift(forward) & !self.occupied & last, forward);
        for from in self.by(us, Role::King) {
            sink.piece(from, attacks::king_attacks(from) & target);
        }
    }

    /// The moves to `target` of every piece but the king, a blocker of the
    /// king's lines moving only along its line.
    fn others<S: Sink>(&self, target: Bitboard, sink: &mut S) {
        let us = self.turn;
        let ours = self.colors[side(us)];
        let theirs = self.colors[side(!us)];
        let pawns = self.roles[Role::Pawn as usize] & ours;
        let blockers = self.pins.blockers();
        if pawns.any() {
            // The pawns that may push, take toward the h-file as they climb the
            // board (White's to the east, Black's to the west) and take the
            // other way.
            let (pushing, rising, falling) = if (blockers & pawns).any() {
                let free = !blockers;
                let (rise, fall) = diagonals(self.king);
                (
                    pawns & (free | Bitboard::from_file(self.king.file())),
                    pawns & (free | rise),
                    pawns & (free | fall),
                )
            } else {
                (pawns, pawns, pawns)
            };
            let a_file = Bitboard::from_file(File::A);
            let h_file = Bitboard::from_file(File::H);
            // Captures toward the a-file, then toward the h-file.
            let (west, east, forward) = if us.is_white() {
                (7, 9, 8)
            } else {
                (-9, -7, -8)
            };
            let (west_pawns, east_pawns) = if us.is_white() {
                (falling, rising)
            } else {
                (rising, falling)
            };
            for (takers, edge, offset) in [(west_pawns, a_file, west), (east_pawns, h_file, east)] {
                let captures = (takers & !edge).shift(offset) & theirs & target;
                sink.pawns(captures & !Bitboard::BACKRANKS, offset);
                sink.promotions(captures & Bitboard::BACKRANKS, offset);
            }
            let single = pushing.shift(forward) & !self.occupied;
            sink.pawns(single & target & !Bitboard::BACKRANKS, forward);
            sink.promotions(single & target & Bitboard::BACKRANKS, forward);
            let fourth = if us.is_white() {
                Bitboard::SOUTH
            } else {
                Bitboard::NORTH
            };
            let double = single.shift(forward) & fourth & !self.occupied;
            sink.pawns(double & target, 2 * forward);
        }

        // A pinned knight can never stay on its pin ray.
        for from in self.roles[Role::Knight as usize] & ours & !blockers {
            sink.piece(from, attacks::knight_attacks(from) & target);
        }
        let has_pins = (blockers & ours).any();
        for role in [Role::Bishop, Role::Rook, Role::Queen] {
            for from in self.roles[role as usize] & ours {
                let mut to = match role {
                    Role::Bishop => attacks::bishop_attacks(from, self.occupied),
                    Role::Rook => attacks::rook_attacks(from, self.occupied),
                    _ => attacks::queen_attacks(from, self.occupied),
                } & target;
                if has_pins && blockers.contains(from) {
                    to &= attacks::ray(self.king, from);
                }
                sink.piece(from, to);
            }
        }
    }

    /// The king's moves to the squares of `target` that are not attacked.
    fn kings<S: Sink>(&self, target: Bitboard, sink: &mut S) {
        let candidates = attacks::king_attacks(self.king) & target;
        let safe = self.safe_king_squares(self.king, self.turn, candidates, self.occupied);
        sink.piece(self.king, safe);
    }

    /// Castling to a side, with the right to, nothing on the squares the
    /// king and the rook cross or reach but themselves, and no square the
    /// king crosses or reaches attacked.
    fn castle<S: Sink>(&self, castling_side: CastlingSide, sink: &mut S) {
        let us = self.turn;
        let right = right(us, castling_side);
        if self.castling & right == 0 {
            return;
        }
        let king = self.king;
        let king_to = castling_side.king_to(us);
        let rook = if K::CHESS960 {
            let rook = rook_square(K::rooks(&self.more), right.trailing_zeros() as usize);
            let rook_to = castling_side.rook_to(us);
            let path = (attacks::between(rook, rook_to).with(rook_to)
                | attacks::between(king, king_to).with(king_to))
            .without(king)
            .without(rook);
            if (path & self.occupied).any() {
                return;
            }
            rook
        } else {
            let rook = Square::from_coords(
                if castling_side == CastlingSide::KingSide {
                    File::H
                } else {
                    File::A
                },
                king.rank(),
            );
            if (attacks::between(king, rook) & self.occupied).any() {
                return;
            }
            rook
        };
        let after = self.occupied ^ king ^ rook ^ castling_side.rook_to(us);
        if self.is_attacked(king_to, !us, after) {
            return;
        }
        for square in attacks::between(king, king_to).with(king) {
            if self.is_attacked(square, !us, self.occupied ^ king) {
                return;
            }
        }
        sink.one(Move::castle(king, rook));
    }

    /// The castling rights left after `moved` goes from `from` to `to`,
    /// taking what stands there, castling aside.
    #[inline(always)]
    fn rights_after(&self, moved: Piece, from: Square, to: Square) -> u8 {
        if !K::CHESS960 {
            return self.castling & KEEPS[from as usize] & KEEPS[to as usize];
        }
        if self.castling == 0 {
            return 0;
        }
        let rooks = K::rooks(&self.more);
        let mut rights = keeps(keeps(self.castling, rooks, from), rooks, to);
        if moved.role == Role::King {
            rights &= !color_rights(moved.color);
        }
        rights
    }

    /// The piece a legal move drops, in a game with drops.
    #[inline(always)]
    fn dropped(m: Move) -> Option<Role> {
        if K::DROPS { m.dropped() } else { None }
    }

    /// Whether a legal move castles, in a game with castling.
    #[inline(always)]
    fn castles(m: Move) -> bool {
        !K::ANTI && m.is_castle()
    }

    /// Whether a legal move takes a piece or moves a pawn, which starts the
    /// 50-move counter again.
    pub fn zeroes(&self, m: Move) -> bool {
        if let Some(role) = Self::dropped(m) {
            return role == Role::Pawn;
        }
        !Self::castles(m)
            && (self.squares[m.to() as usize] != 0 || self.squares[m.from() as usize] & 7 == PAWN)
    }

    /// The key of the position after a legal move, but for an en passant
    /// file and for what a check changes, and the square a pawn passes over
    /// where a pawn stands to take it: the key counts the file only if
    /// taking is legal, which the child tells.
    fn keyed(&self, m: Move) -> (u64, Option<Square>, K::More) {
        let (key, passed) = self.board_effect(m);
        let (more, delta) = K::moved(self, m);
        (key ^ delta, passed, more)
    }

    /// The part of a move's `effect` that is the board's, as in chess.
    fn board_effect(&self, m: Move) -> (u64, Option<Square>) {
        let us = self.turn;
        let (from, to) = (m.from(), m.to());
        let mut key =
            self.key ^ Zobrist64::zobrist_for_white_turn().0 ^ self.ep.map_or(0, file_hash);
        if let Some(role) = Self::dropped(m) {
            return (key ^ piece_hash(to, role.of(us)), None);
        }
        if Self::castles(m) {
            let castling_side = CastlingSide::from_queen_side(to < from);
            let (king, rook) = (us.king(), us.rook());
            key ^= piece_hash(from, king)
                ^ piece_hash(to, rook)
                ^ piece_hash(castling_side.king_to(us), king)
                ^ piece_hash(castling_side.rook_to(us), rook);
            let rights = self.castling & !color_rights(us);
            return (key ^ castling_hash(self.castling ^ rights), None);
        }
        if m.is_en_passant() {
            let taken = Square::from_coords(to.file(), from.rank());
            key ^= piece_hash(from, us.pawn())
                ^ piece_hash(to, us.pawn())
                ^ piece_hash(taken, (!us).pawn());
            return (key, None);
        }
        let moved = self.piece_at(from).expect("a piece to move");
        let placed = m.promotion().map_or(moved, |role| role.of(us));
        key ^= piece_hash(from, moved) ^ piece_hash(to, placed);
        if let Some(captured) = self.piece_at(to) {
            key ^= piece_hash(to, captured);
        }
        // Antichess has no castling rights to lose.
        if !K::ANTI {
            let rights = self.rights_after(moved, from, to);
            if rights != self.castling {
                key ^= castling_hash(self.castling ^ rights);
            }
        }
        (key, self.passed(m))
    }

    /// Each side's placement, Black's first.
    pub fn placements(&self) -> [Placement; 2] {
        let mut sides = [Placement::default(); 2];
        for square in self.occupied {
            let code = self.squares[square as usize];
            let side = &mut sides[usize::from(code >> 3)];
            side.squares ^= piece_hash(square, piece(code).expect("a piece"));
            side.material = side.material.wrapping_add(material(code));
        }
        sides
    }

    /// Each side's placement after a legal move, from their placements before
    /// it.
    #[inline(always)]
    pub fn placements_after(&self, before: &[Placement; 2], m: Move) -> [Placement; 2] {
        if K::OWN_MOVES || Self::dropped(m).is_some() || Self::castles(m) {
            return self.play(m).placements();
        }
        let mut sides = *before;
        let (from, to) = (m.from(), m.to());
        let us = side(self.turn);
        let moved = self.squares[from as usize];
        let moved = piece(moved).expect("a piece to move");
        let placed = if let Some(role) = m.promotion() {
            let placed = role.of(self.turn);
            sides[us].material = sides[us]
                .material
                .wrapping_sub(material(code(moved)))
                .wrapping_add(material(code(placed)));
            placed
        } else {
            moved
        };
        sides[us].squares ^= piece_hash(from, moved) ^ piece_hash(to, placed);
        let taken = if m.is_en_passant() {
            Square::from_coords(to.file(), from.rank())
        } else {
            to
        };
        if let Some(captured) = piece(self.squares[taken as usize]) {
            sides[1 - us].squares ^= piece_hash(taken, captured);
            sides[1 - us].material = sides[1 - us]
                .material
                .wrapping_sub(material(code(captured)));
        }
        sides
    }

    /// Each side's placement, the move that led here not known.
    pub fn sides(&self) -> Sides {
        Sides {
            placements: self.placements(),
            last: 0,
        }
    }

    /// The same after a legal move that drops nothing.
    #[inline(always)]
    pub fn sides_after(&self, before: &Sides, m: Move) -> Sides {
        let placed = match m.promotion() {
            Some(role) => code(role.of(self.turn)),
            None => self.squares[m.from() as usize],
        };
        let takes = self.occupied.contains(m.to()) || m.is_en_passant();
        Sides {
            placements: self.placements_after(&before.placements, m),
            last: arrival(placed, m.to(), takes),
        }
    }

    /// How `defender` stands, the move that led here not known.
    pub fn siege<const CELLS: usize>(&self, defender: Color) -> Siege<CELLS> {
        Siege {
            last: 0,
            around: self.parts(self.occupied & next_to(self.king_of(defender))),
            pieces: self.parts(self.but_pawns(defender)),
            army: self.parts(self.army::<CELLS>(defender)),
        }
    }

    /// The attacker's pieces and pawns, where they have a cell.
    fn army<const CELLS: usize>(&self, defender: Color) -> Bitboard {
        if CELLS > 3 {
            self.colors[side(!defender)]
        } else {
            Bitboard::EMPTY
        }
    }

    fn king_of(&self, color: Color) -> Option<Square> {
        self.by(color, Role::King).first()
    }

    fn but_pawns(&self, color: Color) -> Bitboard {
        self.colors[side(color)] & !self.roles[PAWN as usize]
    }

    /// The key of the pieces on these squares, none of them empty.
    fn parts(&self, squares: Bitboard) -> u64 {
        squares.into_iter().fold(0, |key, square| {
            key ^ part(self.squares[square as usize], square)
        })
    }

    /// How `defender` stands after each legal move that leaves it its king,
    /// from how it stands now.
    #[inline(always)]
    pub fn siege_after<const CELLS: usize>(
        &self,
        defender: Color,
        before: Siege<CELLS>,
    ) -> impl Fn(Move) -> Siege<CELLS> {
        let king = self.king_of(defender);
        let (near, own) = (next_to(king), self.but_pawns(defender));
        let army = self.army::<CELLS>(defender);
        move |m| {
            let (from, to) = (m.from(), m.to());
            if !m.is_normal() || self.occupied.contains(to) || king == Some(from) {
                return self.siege_after_other(defender, &before, m);
            }
            // Only one piece moves.
            let moved = self.squares[from as usize];
            let (leaves, arrives) = (part(moved, from), part(moved, to));
            let among = |squares: Bitboard, square, part| {
                if squares.contains(square) { part } else { 0 }
            };
            Siege {
                last: arrives.rotate_left(32),
                around: before.around ^ among(near, from, leaves) ^ among(near, to, arrives),
                pieces: before.pieces ^ among(own, from, leaves ^ arrives),
                army: before.army ^ among(army, from, leaves ^ arrives),
            }
        }
    }

    /// The same after a move that takes, castles, promotes or drops a piece, or
    /// of the king.
    #[inline(never)]
    fn siege_after_other<const CELLS: usize>(
        &self,
        defender: Color,
        before: &Siege<CELLS>,
        m: Move,
    ) -> Siege<CELLS> {
        let king = self.king_of(defender);
        let (near, own) = (next_to(king), self.but_pawns(defender));
        let attackers = self.army::<CELLS>(defender);
        let (to, dropped) = (m.to(), Self::dropped(m));
        let placed = match dropped.or(m.promotion()) {
            Some(role) => code(role.of(self.turn)),
            None => self.squares[m.from() as usize],
        };
        if dropped.is_none() && Self::castles(m) {
            let siege = self.play(m).siege(defender);
            return Siege {
                last: arrival(placed, to, false),
                ..siege
            };
        }
        let (emptied, takes) = K::emptied(self, m);
        let (mut around, mut pieces, mut army) = (before.around, before.pieces, before.army);
        for square in emptied & (near | own | attackers) {
            let gone = part(self.squares[square as usize], square);
            around ^= if near.contains(square) { gone } else { 0 };
            pieces ^= if own.contains(square) { gone } else { 0 };
            army ^= if attackers.contains(square) { gone } else { 0 };
        }
        // What takes a piece in Atomic is gone itself.
        if !(K::OWN_MOVES && takes) {
            let stands = part(placed, to);
            around ^= if near.contains(to) { stands } else { 0 };
            if self.turn == defender && placed & 7 != PAWN {
                pieces ^= stands;
            }
            if CELLS > 3 && self.turn != defender {
                army ^= stands;
            }
            if king == Some(m.from()) && dropped.is_none() {
                let left = self.occupied & !emptied & !Bitboard::from_square(to);
                around = stands ^ self.parts(left & next_to(Some(to)));
            }
        }
        Siege {
            last: arrival(placed, to, takes),
            around,
            pieces,
            army,
        }
    }

    /// The square a pawn passes over in a legal move of two squares, where a
    /// pawn stands to take it.
    #[inline(always)]
    pub(crate) fn passed(&self, m: Move) -> Option<Square> {
        if Self::dropped(m).is_some() {
            return None;
        }
        let us = self.turn;
        let (from, to) = (m.from(), m.to());
        if self.squares[from as usize] & 7 != PAWN || (to as i32 - from as i32).abs() != 16 {
            return None;
        }
        let over = Square::new((from as u32 + to as u32) / 2);
        (attacks::pawn_attacks(us, over) & self.by(!us, Role::Pawn))
            .any()
            .then_some(over)
    }

    /// From where the side to move checks the other king, in any game with
    /// chess-style checks. Inline, as `generate` is.
    #[inline(always)]
    fn check_aim(&self) -> Aim {
        let us = self.turn;
        let mut aim = Aim {
            king: self.king,
            from: [Bitboard::EMPTY; 7],
            screens: Bitboard::EMPTY,
        };
        let Some(king) = self
            .by(!us, Role::King)
            .first()
            .filter(|_| !K::ANTI && !K::OWN_MOVES)
        else {
            return aim;
        };
        let diagonal = attacks::bishop_attacks(king, self.occupied);
        let straight = attacks::rook_attacks(king, self.occupied);
        aim.king = king;
        aim.from[Role::Pawn as usize] = attacks::pawn_attacks(!us, king);
        aim.from[Role::Knight as usize] = attacks::knight_attacks(king);
        aim.from[Role::Bishop as usize] = diagonal;
        aim.from[Role::Rook as usize] = straight;
        aim.from[Role::Queen as usize] = diagonal | straight;
        let roles = &self.roles;
        let bishops = roles[Role::Bishop as usize] | roles[Role::Queen as usize];
        let rooks = roles[Role::Rook as usize] | roles[Role::Queen as usize];
        let snipers = self.colors[side(us)]
            & ((attacks::rook_attacks(king, Bitboard::EMPTY) & rooks)
                | (attacks::bishop_attacks(king, Bitboard::EMPTY) & bishops));
        for sniper in snipers {
            let between = attacks::between(king, sniper) & self.occupied;
            if !between.more_than_one() {
                aim.screens |= between;
            }
        }
        aim
    }

    /// From where the side to move checks the other king, in a game whose
    /// keys count the checks; in the others nothing asks. Inline, as
    /// `generate` is.
    #[inline(always)]
    fn aim(&self) -> Aim {
        if K::COUNTS_CHECKS {
            self.check_aim()
        } else {
            Aim {
                king: self.king,
                from: [Bitboard::EMPTY; 7],
                screens: Bitboard::EMPTY,
            }
        }
    }

    /// Whether a legal move gives check, by the piece moved or by a slider
    /// behind it: none for castling, en passant and promotions, which the
    /// position after them tells.
    fn gives_check(&self, m: Move, aim: &Aim) -> Option<bool> {
        if m.is_castle()
            || m.is_en_passant()
            || m.promotion().is_some()
            || Self::dropped(m).is_some()
        {
            return None;
        }
        let (from, to) = (m.from(), m.to());
        let role = usize::from(self.squares[from as usize] & 7);
        Some(
            aim.from[role].contains(to)
                || (aim.screens.contains(from) && !attacks::aligned(from, to, aim.king)),
        )
    }

    /// The key of the position after a legal move, without playing it but
    /// where a pawn passes a pawn that might take it, or where the key
    /// counts a check that only the position after the move tells. Inline,
    /// as `generate` is.
    #[inline(always)]
    fn key_after(&self, m: Move, aim: &Aim) -> u64 {
        let (key, passed, more) = self.keyed(m);
        if let Some(passed) = passed {
            // In Antichess a pawn that stands to take in passing can.
            return if K::ANTI {
                key ^ file_hash(passed)
            } else {
                self.play(m).key
            };
        }
        if !K::COUNTS_CHECKS {
            return key;
        }
        match self.gives_check(m, aim) {
            Some(check) => key ^ K::hash(&more) ^ K::hash(&K::after(more, self.turn, check)),
            None => self.play(m).key,
        }
    }

    /// The key of the position after a legal move.
    pub fn child_key(&self, m: Move) -> u64 {
        if K::OWN_MOVES {
            return self.play(m).key;
        }
        self.key_after(m, &self.aim())
    }

    /// Each legal move in the order of `moves`, with the key of the position
    /// after it and whether it starts the 50-move counter again.
    pub fn each_child(&self, mut each: impl FnMut(Move, u64, bool)) {
        let mover = K::Mover::of(self);
        self.each_listed(
            &mover,
            |_| Take::List,
            |m, _, key, zeroes| each(m, key, zeroes),
        );
    }

    /// Each legal move that `take` lists (`Play::each_move`), with what
    /// listing it worked out, the key of the position after it and whether
    /// it starts the 50-move counter again. Returns how many legal moves
    /// `take` counted.
    #[inline(always)]
    pub fn each_listed(
        &self,
        mover: &K::Mover<'_>,
        mut take: impl FnMut(Move) -> Take,
        mut each: impl FnMut(Move, K::Effect, u64, bool),
    ) -> u32 {
        if K::OWN_MOVES {
            return K::children(self, mover, take, each);
        }
        // Listed in place: a list handed back whole is copied, a thousand
        // bytes for each position the search expands.
        let mut moves = Moves::new();
        self.generate(&mut moves);
        let mut counted = 0;
        for &m in moves.as_slice() {
            match take(m) {
                Take::List => each(
                    m,
                    K::Effect::default(),
                    mover.key_after(self, m),
                    self.zeroes(m),
                ),
                Take::Count => counted += 1,
                Take::Skip => {}
            }
        }
        counted
    }

    /// The position after a null move (passing the turn), used by threat replay
    /// on non-check chess positions.
    pub fn null_move(&self) -> Position<K> {
        debug_assert!(!K::ANTI && !K::OWN_MOVES && !self.is_check());
        let mut next = *self;
        next.turn = !self.turn;
        next.halfmoves = self.halfmoves.saturating_add(1);
        next.key ^= Zobrist64::zobrist_for_white_turn().0 ^ self.ep.map_or(0, file_hash);
        next.ep = None;
        next.look();
        next
    }

    /// Whether the side to move has at least one legal Antichess capture.
    #[inline]
    fn anti_has_capture(&self) -> bool {
        let us = self.turn;
        let ours = self.colors[side(us)];
        let theirs = self.colors[side(!us)];
        let role = |r: Role| self.roles[r as usize] & ours;
        let pawns = role(Role::Pawn);
        let (west, east) = if us.is_white() { (7, 9) } else { (-9, -7) };
        if (((pawns & !Bitboard::from_file(File::A)).shift(west)
            | (pawns & !Bitboard::from_file(File::H)).shift(east))
            & theirs)
            .any()
        {
            return true;
        }
        if let Some(to) = self.ep
            && (pawns & attacks::pawn_attacks(!us, to)).any()
        {
            return true;
        }
        for from in role(Role::Knight) {
            if (attacks::knight_attacks(from) & theirs).any() {
                return true;
            }
        }
        for from in role(Role::Bishop) | role(Role::Queen) {
            if (attacks::bishop_attacks(from, self.occupied) & theirs).any() {
                return true;
            }
        }
        for from in role(Role::Rook) | role(Role::Queen) {
            if (attacks::rook_attacks(from, self.occupied) & theirs).any() {
                return true;
            }
        }
        for from in role(Role::King) {
            if (attacks::king_attacks(from) & theirs).any() {
                return true;
            }
        }
        false
    }

    /// Whether a packed move `m` (from a similar position's proof) is legal
    /// here, checking normal moves via bitboards without full move generation.
    pub fn is_legal(&self, m: Move) -> bool {
        if K::OWN_MOVES {
            return self.moves().as_slice().contains(&m);
        }
        if K::ANTI {
            if Self::dropped(m).is_some() || m.is_castle() {
                return false;
            }
            let us = self.turn;
            let (from, to) = (m.from(), m.to());
            let Some(moved) = self.piece_at(from) else {
                return false;
            };
            if moved.color != us {
                return false;
            }
            if m.is_en_passant() {
                return moved.role == Role::Pawn
                    && self.ep == Some(to)
                    && attacks::pawn_attacks(us, from).contains(to);
            }
            if self.colors[side(us)].contains(to) {
                return false;
            }
            let promo = m.promotion();
            let is_cap = self.colors[side(!us)].contains(to);
            let pseudo = match moved.role {
                Role::King => promo.is_none() && attacks::king_attacks(from).contains(to),
                Role::Knight => promo.is_none() && attacks::knight_attacks(from).contains(to),
                Role::Bishop => {
                    promo.is_none() && attacks::bishop_attacks(from, self.occupied).contains(to)
                }
                Role::Rook => {
                    promo.is_none() && attacks::rook_attacks(from, self.occupied).contains(to)
                }
                Role::Queen => {
                    promo.is_none() && attacks::queen_attacks(from, self.occupied).contains(to)
                }
                Role::Pawn => {
                    let back = if us.is_white() {
                        Rank::Eighth
                    } else {
                        Rank::First
                    };
                    if (to.rank() == back) != promo.is_some() {
                        false
                    } else if is_cap {
                        attacks::pawn_attacks(us, from).contains(to)
                    } else {
                        let step = if us.is_white() { 8i32 } else { -8i32 };
                        let diff = i32::from(to) - i32::from(from);
                        if diff == step {
                            true
                        } else if diff == 2 * step {
                            let start_rank = if us.is_white() {
                                Rank::Second
                            } else {
                                Rank::Seventh
                            };
                            from.rank() == start_rank
                                && !self
                                    .occupied
                                    .contains(Square::new((i32::from(from) + step) as u32))
                        } else {
                            false
                        }
                    }
                }
            };
            return pseudo && (is_cap || !self.anti_has_capture());
        }
        if K::won(&self.more).is_some() {
            return false;
        }
        if Self::dropped(m).is_some() || Self::castles(m) || m.is_en_passant() {
            return self.moves().as_slice().contains(&m);
        }
        let us = self.turn;
        let (from, to) = (m.from(), m.to());
        let Some(moved) = self.piece_at(from) else {
            return false;
        };
        if moved.color != us || self.colors[side(us)].contains(to) {
            return false;
        }
        let promo = m.promotion();
        if moved.role == Role::King {
            return promo.is_none()
                && attacks::king_attacks(from).contains(to)
                && !self.is_attacked(to, !us, self.occupied.without(from));
        }
        let checkers = self.pins.checkers();
        if let Some(checker) = checkers.single_square() {
            if !attacks::between(self.king, checker)
                .with(checker)
                .contains(to)
            {
                return false;
            }
        } else if checkers.any() {
            return false;
        }
        if self.pins.blockers().contains(from) && !attacks::ray(self.king, from).contains(to) {
            return false;
        }
        match moved.role {
            Role::Knight => promo.is_none() && attacks::knight_attacks(from).contains(to),
            Role::Bishop => {
                promo.is_none() && attacks::bishop_attacks(from, self.occupied).contains(to)
            }
            Role::Rook => {
                promo.is_none() && attacks::rook_attacks(from, self.occupied).contains(to)
            }
            Role::Queen => {
                promo.is_none() && attacks::queen_attacks(from, self.occupied).contains(to)
            }
            Role::Pawn => {
                let back = if us.is_white() {
                    Rank::Eighth
                } else {
                    Rank::First
                };
                if (to.rank() == back) != promo.is_some() || promo == Some(Role::King) {
                    return false;
                }
                if self.colors[side(!us)].contains(to) {
                    attacks::pawn_attacks(us, from).contains(to)
                } else {
                    let step = if us.is_white() { 8i32 } else { -8i32 };
                    let diff = i32::from(to) - i32::from(from);
                    if diff == step {
                        true
                    } else if diff == 2 * step {
                        let start_rank = if us.is_white() {
                            Rank::Second
                        } else {
                            Rank::Seventh
                        };
                        from.rank() == start_rank
                            && !self
                                .occupied
                                .contains(Square::new((i32::from(from) + step) as u32))
                    } else {
                        false
                    }
                }
            }
            Role::King => unreachable!(),
        }
    }

    /// The position after a legal move.
    pub fn play(&self, m: Move) -> Position<K> {
        if K::OWN_MOVES {
            return K::played(self, m);
        }
        // What the move changes is read from this position and not from the
        // copy: bytes read back out of a copy just written wait for its wide
        // stores. The copy comes first, to settle while the effect is read:
        // made after it, chess searched 2.8% slower on an M2.
        let mut next = *self;
        let effect = self.keyed(m);
        let zeroes = self.zeroes(m);
        next.apply(self, m, effect, zeroes);
        next
    }

    /// The position after a legal move, whose key is known (`child_key`) and
    /// is not worked out again.
    pub fn play_to(&self, m: Move, key: u64) -> Position<K> {
        if K::OWN_MOVES {
            return self.play(m);
        }
        let mut next = *self;
        let (more, _) = K::moved(self, m);
        let effect = (key, self.passed(m), more);
        let zeroes = self.zeroes(m);
        next.apply(self, m, effect, zeroes);
        // What a check or an en passant file adds, `key` already counts.
        next.key = key;
        next
    }

    /// Lightweight play for scoring a fresh Antichess child (`Play::after`):
    /// updates bitboards, `turn`, `ep`, and `key` without recomputing Zobrist
    /// hashes, `halfmoves`, castling, pins/checks, or `squares`.
    /// Callers must only invoke bitboard-based queries (`count_unbound`,
    /// `count_unbound_with_capture`, `has_anti_move`, `ending`, `cannot_win`,
    /// `cannot_win_within`, `has_capture`, `placed_position`) on the returned
    /// position, or materialize `squares` via `with_squares()`.
    #[inline(always)]
    pub(crate) fn play_for_start_anti(&self, m: Move, key: u64) -> Position<K> {
        debug_assert!(K::ANTI);
        let us = self.turn;
        let (from, to) = (m.from(), m.to());
        let mut next: Position<K> = Position {
            squares: [0; 64],
            roles: self.roles,
            colors: self.colors,
            occupied: self.occupied,
            turn: !us,
            castling: 0,
            ep: None,
            halfmoves: 0,
            key,
            king: Square::A1,
            pins: self.pins,
            more: self.more,
        };
        if m.is_en_passant() {
            next.take_bits(from, us.pawn());
            next.take_bits(Square::from_coords(to.file(), from.rank()), (!us).pawn());
            next.put_bits(to, us.pawn());
        } else {
            let moved = self.piece_at(from).expect("a piece to move");
            next.take_bits(from, moved);
            if let Some(captured) = self.piece_at(to) {
                next.take_bits(to, captured);
            }
            next.put_bits(to, m.promotion().map_or(moved, |role| role.of(us)));
            if moved.role == Role::Pawn && (to as i32 - from as i32).abs() == 16 {
                let over = Square::new((from as u32 + to as u32) / 2);
                if (attacks::pawn_attacks(us, over) & self.by(!us, Role::Pawn)).any() {
                    next.ep = Some(over);
                }
            }
        }
        next
    }

    /// Populates `squares` from bitboards (`roles` and `colors`), for cold
    /// paths receiving a `play_for_start*` position before calling `play()`.
    #[inline]
    pub(crate) fn with_squares(&self) -> Position<K> {
        let mut full = *self;
        full.squares = [0; 64];
        for color in Color::ALL {
            let side_bb = self.by_color(color);
            for role in Role::ALL {
                let c = code(role.of(color));
                for sq in side_bb & self.by_role(role) {
                    full.squares[sq as usize] = c;
                }
            }
        }
        full
    }

    /// Lightweight play for scoring a fresh child (`Play::after`): updates
    /// bitboards, castling, pins/checks, `more` and `ep` using the known `key`
    /// without recomputing Zobrist hashes, `halfmoves` or `squares`.
    /// Callers must only invoke bitboard-based queries (`count`,
    /// `count_with_king`, `has_legal_move`, `ending`, `cannot_win`,
    /// `king_flights`, `board`) on the returned position.
    #[inline(always)]
    pub(crate) fn play_for_start(&self, m: Move, key: u64) -> Position<K> {
        debug_assert!(!K::OWN_MOVES && !K::ANTI);
        let us = self.turn;
        let (from, to) = (m.from(), m.to());
        let (more, _) = K::moved(self, m);
        let mut next: Position<K> = Position {
            squares: [0; 64],
            roles: self.roles,
            colors: self.colors,
            occupied: self.occupied,
            turn: !us,
            castling: self.castling,
            ep: None,
            halfmoves: 0,
            key,
            king: self.king,
            pins: self.pins,
            more,
        };
        let mut passed = None;
        if let Some(role) = Self::dropped(m) {
            next.put_bits(to, role.of(us));
        } else if Self::castles(m) {
            let castling_side = CastlingSide::from_queen_side(to < from);
            next.take_bits(from, us.king());
            next.take_bits(to, us.rook());
            next.put_bits(castling_side.rook_to(us), us.rook());
            next.put_bits(castling_side.king_to(us), us.king());
            next.castling = self.castling & !color_rights(us);
        } else if m.is_en_passant() {
            next.take_bits(from, us.pawn());
            next.take_bits(Square::from_coords(to.file(), from.rank()), (!us).pawn());
            next.put_bits(to, us.pawn());
        } else {
            let moved = self.piece_at(from).expect("a piece to move");
            next.take_bits(from, moved);
            if let Some(captured) = self.piece_at(to) {
                next.take_bits(to, captured);
            }
            next.put_bits(to, m.promotion().map_or(moved, |role| role.of(us)));
            next.castling = self.rights_after(moved, from, to);
            if moved.role == Role::Pawn && (to as i32 - from as i32).abs() == 16 {
                let over = Square::new((from as u32 + to as u32) / 2);
                if (attacks::pawn_attacks(us, over) & self.by(!us, Role::Pawn)).any() {
                    passed = Some(over);
                }
            }
        }
        next.look();
        if K::COUNTS_CHECKS {
            next.more = K::after(next.more, us, next.pins.checkers().any());
        }
        if let Some(over) = passed
            && next.takes_in_passing(over)
        {
            next.ep = Some(over);
        }
        next
    }

    #[inline(always)]
    fn take_bits(&mut self, square: Square, piece: Piece) {
        self.roles[piece.role as usize].discard(square);
        self.colors[side(piece.color)].discard(square);
        self.occupied.discard(square);
    }

    #[inline(always)]
    fn put_bits(&mut self, square: Square, piece: Piece) {
        self.roles[piece.role as usize].add(square);
        self.colors[side(piece.color)].add(square);
        self.occupied.add(square);
    }

    /// Makes of a copy of `before` the position after its legal move `m`,
    /// by the move's `effect` and `zeroes` there. The pieces it moves and
    /// takes are read from `before` too, as all a move changes is (`play`).
    fn apply(
        &mut self,
        before: &Position<K>,
        m: Move,
        effect: (u64, Option<Square>, K::More),
        zeroes: bool,
    ) {
        let us = before.turn;
        let (from, to) = (m.from(), m.to());
        let (key, passed, more) = effect;
        self.halfmoves = if zeroes {
            0
        } else {
            before.halfmoves.saturating_add(1)
        };
        self.more = more;
        if let Some(role) = Self::dropped(m) {
            self.put(to, role.of(us));
        } else if Self::castles(m) {
            let castling_side = CastlingSide::from_queen_side(to < from);
            self.take(from, us.king());
            self.take(to, us.rook());
            self.put(castling_side.rook_to(us), us.rook());
            self.put(castling_side.king_to(us), us.king());
            self.castling = before.castling & !color_rights(us);
        } else if m.is_en_passant() {
            self.take(from, us.pawn());
            self.take(Square::from_coords(to.file(), from.rank()), (!us).pawn());
            self.put(to, us.pawn());
        } else {
            let moved = before.piece_at(from).expect("a piece to move");
            self.take(from, moved);
            if let Some(captured) = before.piece_at(to) {
                self.take(to, captured);
            }
            self.put(to, m.promotion().map_or(moved, |role| role.of(us)));
            if !K::ANTI {
                self.castling = before.rights_after(moved, from, to);
            }
        }
        self.turn = !us;
        self.ep = None;
        self.key = key;
        self.look();
        if K::COUNTS_CHECKS {
            let more = K::after(self.more, us, self.pins.checkers().any());
            self.key ^= K::hash(&self.more) ^ K::hash(&more);
            self.more = more;
        }
        if let Some(passed) = passed.filter(|&passed| self.takes_in_passing(passed)) {
            self.ep = Some(passed);
            self.key ^= file_hash(passed);
        }
    }

    /// Takes off a square the piece that stands on it. By the piece, as
    /// `put`, and not by the square's code: a role is one of six and a
    /// colour one of two, so no index is checked; and the caller reads the
    /// piece in the position the move is played in, not in the copy this
    /// changes.
    pub(crate) fn take(&mut self, square: Square, piece: Piece) {
        self.squares[square as usize] = 0;
        self.roles[piece.role as usize].discard(square);
        self.colors[side(piece.color)].discard(square);
        self.occupied.discard(square);
    }

    /// Puts a piece on an empty square.
    pub(crate) fn put(&mut self, square: Square, piece: Piece) {
        self.squares[square as usize] = code(piece);
        self.roles[piece.role as usize].add(square);
        self.colors[side(piece.color)].add(square);
        self.occupied.add(square);
    }

    /// How the game stands with `moves` legal moves: ended as its own rules
    /// say, by mate or by stalemate, or open.
    pub fn ending(&self, moves: usize) -> Ending {
        if K::OWN_MOVES {
            return K::ending(self, moves);
        }
        if K::ANTI {
            return if moves == 0 {
                Ending::Won(self.turn)
            } else if self.locked() {
                Ending::Drawn
            } else {
                Ending::Open
            };
        }
        if let Some(winner) = K::won(&self.more) {
            Ending::Won(winner)
        } else if moves > 0 {
            Ending::Open
        } else if self.is_check() {
            Ending::Won(!self.turn)
        } else {
            Ending::Drawn
        }
    }

    /// Whether `color` can no longer win, whatever is played.
    pub fn cannot_win(&self, color: Color) -> bool {
        K::cannot_win(self, color)
    }

    /// Branchless 1-step legal-move existence check for Antichess: a slider can
    /// move or capture iff at least one adjacent square along its ray is outside
    /// `ours`, so no magic bitboards or loops are needed.
    #[inline]
    fn has_anti_move(&self) -> bool {
        let us = self.turn;
        let ours = self.colors[side(us)];
        if ours.is_empty() {
            return false;
        }
        let not_ours = !ours;
        let empty = !self.occupied;
        let theirs = self.colors[side(!us)];
        let pawns = self.roles[Role::Pawn as usize] & ours;
        if pawns.any() {
            let (west, east, forward) = if us.is_white() {
                (7, 9, 8)
            } else {
                (-9, -7, -8)
            };
            if (pawns.shift(forward) & empty).any()
                || (((pawns & !Bitboard::from_file(File::A)).shift(west)
                    | (pawns & !Bitboard::from_file(File::H)).shift(east))
                    & theirs)
                    .any()
                || self
                    .ep
                    .is_some_and(|to| (pawns & attacks::pawn_attacks(!us, to)).any())
            {
                return true;
            }
        }
        const NOT_A: u64 = !0x0101_0101_0101_0101;
        const NOT_H: u64 = !0x8080_8080_8080_8080;
        const NOT_AB: u64 = !0x0303_0303_0303_0303;
        const NOT_GH: u64 = !0xC0C0_C0C0_C0C0_C0C0;
        let qk = (self.roles[Role::Queen as usize] | self.roles[Role::King as usize]) & ours;
        let o = ((self.roles[Role::Rook as usize] & ours) | qk).0;
        let d = ((self.roles[Role::Bishop as usize] & ours) | qk).0;
        let n = (self.roles[Role::Knight as usize] & ours).0;
        let reach = ((o & NOT_A) >> 1)
            | ((o & NOT_H) << 1)
            | (o << 8)
            | (o >> 8)
            | ((d & NOT_A) << 7)
            | ((d & NOT_H) << 9)
            | ((d & NOT_A) >> 9)
            | ((d & NOT_H) >> 7)
            | ((n & NOT_A) << 15)
            | ((n & NOT_H) << 17)
            | ((n & NOT_AB) << 6)
            | ((n & NOT_GH) << 10)
            | ((n & NOT_AB) >> 10)
            | ((n & NOT_GH) >> 6)
            | ((n & NOT_A) >> 17)
            | ((n & NOT_H) >> 15);
        (reach & not_ours.0) != 0
    }

    /// Exact Antichess horizon pruning: returns `true` only when `attacker` is
    /// mathematically guaranteed to retain at least one mobile piece (so cannot
    /// win by losing all pieces or by self-stalemate) within `left` remaining
    /// attacker moves.
    #[inline]
    pub fn cannot_win_within(&self, attacker: Color, left: u32) -> bool {
        if !K::ANTI || left >= 16 {
            return false;
        }
        let ours = self.colors[side(attacker)];
        if ours.is_empty() {
            return false;
        }
        let attacking = self.turn == attacker;
        if left == 0 && attacking {
            return false;
        }
        let pawns = self.roles[Role::Pawn as usize] & ours;
        let non_pawns = ours ^ pawns;
        let w = ours.count() as u32;
        let p_cnt = pawns.count() as u32;
        let mut def_cap_cache: Option<u32> = None;
        let mut def_cap = || -> u32 {
            if attacking {
                return 0;
            }
            *def_cap_cache.get_or_insert_with(|| u32::from(self.has_pseudo_capture()))
        };
        // Combinatorial stalemate bound on an 8x8 board (|ours| <= 16):
        // 0 pawns cannot stalemate any non-empty subset of non-pawns; 1 pawn
        // (ranks 2..7) can stalemate at most 1 non-pawn, and only a corner
        // bishop behind a b2/g2/b7/g7 pawn. When the defender is to move with
        // no capture available, this ply cannot capture an attacker piece, so
        // at most `left` captures remain.
        if p_cnt <= 1 && w <= 16 {
            let trap = if p_cnt == 0 {
                0
            } else {
                u32::from((non_pawns & self.roles[Role::Bishop as usize]).any())
            };
            let non_p = w - p_cnt;
            let bound = left + trap;
            if non_p > bound + u32::from(!attacking)
                || (!attacking && non_p == bound + 1 && def_cap() == 0)
            {
                return true;
            }
        }
        if left > 7 {
            return false;
        }
        if left == 0 {
            let not_ours = !ours;
            let m1 = self.count_imm_non_pawns(non_pawns, not_ours, 1, 2);
            if m1 >= 2 {
                return true;
            }
            let fwd = if attacker.is_white() { 8 } else { -8 };
            let p1 = (pawns.shift(fwd) & !self.occupied).count() as u32;
            if m1 == 0 && p1 < 2 {
                return false;
            }
            if self.ep.is_none() && m1 + p1 >= 2 {
                return true;
            }
            if m1 + p1 >= 3 {
                return true;
            }
            return (m1 >= 1 || p1 >= 2) && def_cap() == 0;
        }
        if w <= 3 && left <= 2 {
            let kq =
                non_pawns & (self.roles[Role::King as usize] | self.roles[Role::Queen as usize]);
            let untrap = if w <= 2 {
                (kq | (non_pawns
                    & (self.roles[Role::Rook as usize] | self.roles[Role::Knight as usize])))
                    .count() as u32
            } else {
                kq.count() as u32
            };
            if untrap > left + u32::from(!attacking)
                || (!attacking && untrap == left + 1 && def_cap() == 0)
            {
                return true;
            }
        }
        let np_count = w - p_cnt;
        // For any `1 <= left <= 7`: each of the attacker's `left` moves can
        // move at most 1 piece and block at most 1 pushable pawn (`<= 2` items
        // from `m_{left+1} + p1`); each defender move can capture at most 1
        // piece or block at most 1 pushable pawn (`<= 1` item, plus `<= 1`
        // extra on ply 1 if an initial en passant capture exists). Thus
        // `m_{left+1} + p1 >= 3 * left + 1 + !attacking + (!attacking && ep)`
        // guarantees at least one piece stays mobile at the horizon.
        let quiet_need = 2 * left + 1;
        let max_need = quiet_need + u32::from(!attacking);
        let p_need =
            3 * left + 1 + u32::from(!attacking) + u32::from(!attacking && self.ep.is_some());
        let p1 = if left <= 5 && pawns.any() && w >= p_need {
            let fwd = if attacker.is_white() { 8 } else { -8 };
            (pawns.shift(fwd) & !self.occupied).count() as u32
        } else {
            0
        };
        if p1 >= p_need {
            return true;
        }
        let need_for_p = p_need - p1;
        let check_np = np_count >= quiet_need;
        let check_mix = p1 > 0 && np_count >= need_for_p;
        if !check_np && !check_mix {
            return false;
        }
        let limit = match (check_np, check_mix) {
            (true, true) => max_need.min(need_for_p),
            (true, false) => max_need,
            (false, true) => need_for_p,
            (false, false) => unreachable!(),
        };
        let m = self.count_imm_non_pawns(non_pawns, !ours, left + 1, limit);
        m >= max_need
            || (p1 > 0 && m + p1 >= p_need)
            || (!attacking && m == quiet_need && def_cap() == 0)
    }

    /// Whether an Antichess attacker certainly has too few moves left to win,
    /// where at most `walls::MOST` are left.
    ///
    /// At the end every piece other than a pawn has been taken or is walled in
    /// by its own side (`walls`), one that a pawn became like any other, and
    /// every pawn has been taken or has a piece ahead of it. Each of the
    /// defender's replies takes one piece or steps ahead of one pawn. Each of
    /// the attacker's moves brings at most one open pawn behind a piece: it
    /// steps ahead of one, or it is that pawn's own. A pawn that takes comes to
    /// where a piece already stood ahead of the pawn below. And where no single
    /// move could do it as the board stands, an open pawn takes two.
    #[inline]
    pub fn cannot_finish_within(&self, attacker: Color, left: u32) -> bool {
        let (ours, theirs) = (self.colors[side(attacker)], self.colors[side(!attacker)]);
        let attacking = self.turn == attacker;
        let over = left == 0 && attacking;
        if !K::ANTI || over || left as usize > walls::MOST || ours.count() as u32 <= left {
            return false;
        }
        // Seen from the attacker's end of the board, and back.
        let seen = |b: Bitboard| {
            if attacker.is_white() {
                b
            } else {
                b.flip_vertical()
            }
        };
        let role = |role: Role| seen(self.roles[role as usize] & ours).0;
        let (pawns, occupied) = (role(Role::Pawn), seen(self.occupied).0);
        let mut men = walls::Men {
            pawns,
            open: pawns & !(occupied >> 8),
            kinds: [
                role(Role::Knight),
                role(Role::Bishop),
                role(Role::Rook),
                role(Role::King) | role(Role::Queen),
            ],
            queens: role(Role::Queen),
            takes: theirs.count() > 1,
            occupied,
        };
        // The open pawns that one move of their own could serve.
        let mut near = men.near(left);
        // With the defender to move, after the reply that does least for the
        // attacker.
        if !attacking && self.has_pseudo_capture() {
            // It takes a pawn that was no trouble, one that a move could serve, one
            // that takes two, or another piece.
            let taken = |pieces: u64| {
                let mut squares = seen(Bitboard(pieces)).into_iter();
                squares.find(|&square| self.is_attacked(square, !attacker, self.occupied))
            };
            let all = [men.pawns & !men.open, near, men.open & !near, men.others()];
            let Some(square) = all.into_iter().find_map(taken) else {
                // Only in passing.
                return false;
            };
            let square = seen(Bitboard::from_square(square)).0;
            men = men.without(square);
            near &= !square;
        } else if !attacking {
            // Where no open pawn may come to stand behind it or take it, it
            // changes nothing.
            let zone = men.opened(left);
            let zone = seen(Bitboard(zone | zone << 8));
            if self.quiet_square_but(zone).is_none() {
                let fronts = seen(Bitboard(men.open << 8));
                let to = self.quiet_square_but(fronts);
                let Some(to) = to.or_else(|| self.quiet_square_but(Bitboard::EMPTY)) else {
                    // Without a move it has won.
                    return true;
                };
                men.occupied |= seen(Bitboard::from_square(to)).0;
                men.open &= !(men.occupied >> 8);
                near = men.near(left);
            }
        }
        // How many pieces have to be walled in at least, and how many moves may
        // serve no pawn, less the pieces walled in.
        let (moves, far) = (left as i32, men.open & !near);
        let count = |set: u64| set.count_ones() as i32;
        let (others, open) = (count(men.others()), count(men.open));
        let ones = count(near) + men.steps_ahead(far);
        let served = ones.min(moves);
        let served = served + (open - ones).min((moves - served) / 2);
        let least = others + open - served - moves;
        // With none walled in, pawns stay on as many files at most as the
        // defender has pieces to stand ahead of them.
        let go = count(men.pawns) - blockable(Bitboard(men.pawns), theirs.count() as u32) as i32;
        let least = least.max(i32::from(others + go > moves));
        least > 0 && !walls::may_wall_in(&men, left, least, 2 * moves - others - open)
    }

    /// How many of its `left` moves an Antichess attacker has to spare, at
    /// least `enough` once it has that many: the defender takes at most one
    /// piece after each, and one now if it must, and every piece has to go but
    /// the pawns that the defender can block, those of as many files as it has
    /// pieces. An estimate, as pieces may also be walled in by their own.
    pub fn spare_moves(&self, attacker: Color, left: u32, enough: i32) -> i32 {
        let ours = self.colors[side(attacker)];
        let takes = left as i32 + i32::from(self.turn != attacker && self.has_pseudo_capture());
        let spare = takes - ours.count() as i32;
        let pawns = self.roles[Role::Pawn as usize] & ours;
        if spare >= enough || pawns.is_empty() {
            return spare;
        }
        let blockers = self.colors[side(!attacker)].count() as u32;
        spare + blockable(pawns, blockers) as i32
    }

    /// Counts attacker non-pawns with at least `need_targets` 1-step adjacent
    /// target squares outside `ours`, stopping once `limit` are found.
    #[inline(always)]
    fn count_imm_non_pawns(
        &self,
        non_pawns: Bitboard,
        not_ours: Bitboard,
        need_targets: u32,
        limit: u32,
    ) -> u32 {
        let mut count = 0u32;
        for sq in non_pawns & self.roles[Role::Knight as usize] {
            if (attacks::knight_attacks(sq) & not_ours).count() as u32 >= need_targets {
                count += 1;
                if count >= limit {
                    return count;
                }
            }
        }
        for sq in non_pawns & (self.roles[Role::King as usize] | self.roles[Role::Queen as usize]) {
            if (attacks::king_attacks(sq) & not_ours).count() as u32 >= need_targets {
                count += 1;
                if count >= limit {
                    return count;
                }
            }
        }
        if need_targets <= 4 {
            for sq in non_pawns & self.roles[Role::Bishop as usize] {
                if (diag_step(sq) & not_ours).count() as u32 >= need_targets {
                    count += 1;
                    if count >= limit {
                        return count;
                    }
                }
            }
            for sq in non_pawns & self.roles[Role::Rook as usize] {
                if (ortho_step(sq) & not_ours).count() as u32 >= need_targets {
                    count += 1;
                    if count >= limit {
                        return count;
                    }
                }
            }
        }
        count
    }

    /// Whether nothing can ever be taken, which draws Antichess by Lichess's
    /// rules (`chess::Game::dead`): only bishops and pawns, each side's
    /// bishops on one color of square and the two colors different, and
    /// every pawn stuck behind a pawn, on its own bishops' color, with none
    /// to take in passing.
    fn locked(&self) -> bool {
        let pawns = self.roles[Role::Pawn as usize];
        let bishops = self.roles[Role::Bishop as usize];
        if self.occupied != bishops | pawns {
            return false;
        }
        // The color of square all of a side's bishops stand on.
        let shade = |color: Color| {
            let bishops = bishops & self.colors[side(color)];
            [Bitboard::LIGHT_SQUARES, Bitboard::DARK_SQUARES]
                .into_iter()
                .find(|&squares| bishops.any() && bishops.is_subset(squares))
        };
        let (Some(white), Some(black)) = (shade(Color::White), shade(Color::Black)) else {
            return false;
        };
        let white_pawns = pawns & self.colors[side(Color::White)];
        let black_pawns = pawns & self.colors[side(Color::Black)];
        white != black
            && white_pawns.is_subset(white)
            && black_pawns.is_subset(black)
            && white_pawns.shift(8).is_subset(pawns)
            && black_pawns.shift(-8).is_subset(pawns)
            && self.ep.is_none()
    }

    /// Whether a side's material can mate no more, whatever is played, as
    /// shakmaty tells it: a lone king; a king and a knight against queens
    /// alone; bishops of one shade of square with no knight or pawn on the
    /// board to block a king in.
    fn cannot_mate(&self, color: Color) -> bool {
        let roles = &self.roles;
        let ours = self.colors[side(color)];
        let theirs = self.colors[side(!color)];
        let heavy =
            roles[Role::Pawn as usize] | roles[Role::Rook as usize] | roles[Role::Queen as usize];
        if (ours & heavy).any() {
            return false;
        }
        if (ours & roles[Role::Knight as usize]).any() {
            return ours.count() <= 2
                && (theirs & !roles[Role::King as usize] & !roles[Role::Queen as usize])
                    .is_empty();
        }
        let bishops = roles[Role::Bishop as usize];
        if (ours & bishops).any() {
            let one_shade = (bishops & Bitboard::DARK_SQUARES).is_empty()
                || (bishops & Bitboard::LIGHT_SQUARES).is_empty();
            return one_shade
                && roles[Role::Knight as usize].is_empty()
                && roles[Role::Pawn as usize].is_empty();
        }
        true
    }

    /// The shakmaty move a legal 16-bit one stands for.
    pub fn to_shakmaty(&self, m: Move) -> shakmaty::Move {
        let (from, to) = (m.from(), m.to());
        if let Some(role) = m.dropped() {
            return shakmaty::Move::Put { role, to };
        }
        if m.is_en_passant() {
            return shakmaty::Move::EnPassant { from, to };
        }
        if m.is_castle() {
            return shakmaty::Move::Castle {
                king: from,
                rook: to,
            };
        }
        let role = |square: Square| self.role_at(square);
        shakmaty::Move::Normal {
            role: role(from).unwrap_or(Role::Pawn),
            from,
            capture: role(to),
            to,
            promotion: m.promotion(),
        }
    }
}

impl<K: Kind> crate::dfpn::Board for Position<K> {
    fn hash(&self) -> u64 {
        self.key
    }

    #[cfg(feature = "known")]
    fn tag(&self) -> u32 {
        (self.zobrist::<shakmaty::zobrist::Zobrist128>().0 >> 64) as u32
    }

    fn halfmoves(&self) -> u32 {
        self.counter()
    }

    fn turn(&self) -> Color {
        self.turn
    }

    fn play(&self, m: Move) -> Position<K> {
        Position::play(self, m)
    }

    fn play_known(&self, m: Move, hash: u64) -> Position<K> {
        Position::play_to(self, m, hash)
    }

    fn pieces(&self) -> u32 {
        Position::pieces(self)
    }

    fn uci(&self, m: Move) -> String {
        super::move_to_uci(self.to_shakmaty(m), K::CHESS960)
    }

    #[inline(always)]
    fn piece_to(&self, m: Move) -> usize {
        let dropped = if K::DROPS { m.dropped() } else { None };
        let role = dropped
            .or_else(|| self.role_at(m.from()))
            .map_or(0, |role| role as usize);
        role * 64 + m.to() as usize
    }
}

/// How many of these pawns so many pieces can block: those of the fullest
/// files, without sorting them. That is so many of the files that hold a pawn,
/// so many of those that hold a second, and so on.
fn blockable(pawns: Bitboard, blockers: u32) -> u32 {
    let (mut pawns, mut blocked) = (pawns.0, 0);
    while pawns != 0 {
        let files = [32, 16, 8].iter().fold(pawns, |at, by| at | at >> by) as u8;
        blocked += blockers.min(files.count_ones());
        pawns &= [8, 16, 32].iter().fold(pawns << 8, |at, by| at | at << by);
    }
    blocked
}

#[inline(always)]
fn ortho_step(sq: Square) -> Bitboard {
    const NOT_A: u64 = !0x0101_0101_0101_0101;
    const NOT_H: u64 = !0x8080_8080_8080_8080;
    let b = 1u64 << (sq as u32);
    Bitboard(((b & NOT_A) >> 1) | ((b & NOT_H) << 1) | (b << 8) | (b >> 8))
}

#[inline(always)]
fn diag_step(sq: Square) -> Bitboard {
    const NOT_A: u64 = !0x0101_0101_0101_0101;
    const NOT_H: u64 = !0x8080_8080_8080_8080;
    let b = 1u64 << (sq as u32);
    Bitboard(((b & NOT_A) << 7) | ((b & NOT_H) << 9) | ((b & NOT_A) >> 9) | ((b & NOT_H) >> 7))
}

#[cfg(test)]
pub(crate) mod tests {
    use shakmaty::variant::{Antichess, Crazyhouse, ThreeCheck};
    use shakmaty::zobrist::Zobrist128;
    use shakmaty::{
        Bitboard, CastlingMode, Chess, Color, EnPassantMode, Position as _, PositionError, Role,
    };

    use super::{Anti, Chess960, Crazy, Kind, Movers, Pins as _, Position, Standard, ThreeChecks};
    use crate::chess::{Ending, Game, ending, fen, key, listed, packed, parse_fen, parse_fen_as};

    const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    /// Perft's usual positions; others with castling either way, pins,
    /// promotions and en passant within reach, some of it pinned; and last
    /// those that random games seldom meet, where the only legal moves are a
    /// capture in passing and a pawn's step that end a check, and a pinned
    /// piece's.
    pub(crate) const STARTS: [&str; 15] = [
        START,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/8/3k4/8/2pPp3/8/B5B1/4K2R b K d3 0 1",
        "4k3/8/8/K2pP2r/8/8/8/8 w - d6 0 1",
        "4k3/8/8/3pP2r/2K5/8/8/8 w - d6 0 1",
        "6k1/8/8/8/1pPp4/8/8/R3K2R b KQ c3 0 1",
        "3k4/3pp3/8/2P2P2/8/8/q7/4K2R b K - 0 1",
        "8/p7/n1k2b2/Ppp3pR/2K3p1/6pP/8/1q4N1 w - b6 0 58",
        "8/3r4/2B5/5Qp1/3Pp3/PnB3Pk/3R3P/6K1 b - - 10 67",
        "5R2/2Q5/3b2R1/4k3/4Pp2/2P2K2/8/B2N4 b - - 8 78",
    ];

    /// A position's moves, picked by a seed from one playout to the next.
    /// Chess960's starts are read as its own (`chess960`).
    pub(crate) fn playout<P: Game>(
        start: &str,
        chess960: bool,
        seed: u64,
        plies: usize,
        mut visit: impl FnMut(&P),
    ) {
        let mut pos: P = parse_fen_as(start, chess960).unwrap();
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        for _ in 0..plies {
            visit(&pos);
            let legal = listed(&pos);
            if legal.is_empty() {
                break;
            }
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            pos.play_unchecked(legal[(state % legal.len() as u64) as usize]);
        }
    }

    /// Starts without a pawn, and the last two with one to come from a hand.
    pub(crate) const PAWNLESS: [&str; 8] = [
        "4k3/8/2n5/8/8/2B1N3/8/4K3 w - - 0 1",
        "3qk3/8/8/8/8/8/8/R2QK3 w - - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "8/8/8/3k4/8/3K4/4R3/8 w - - 70 1",
        "4k3/8/8/8/8/8/8/R3K3[Qn] w - - 0 1",
        "4k3/8/8/8/8/8/8/R3K3[] w - - 0 1",
        "3Q~k3/8/8/8/8/8/q~7/4K3[] b - - 0 1",
        "4k3/8/8/8/8/8/8/R3K3[Pp] w - - 0 1",
    ];

    /// A position on its board mirrored left to right (1 in `way`), then up and
    /// down (2), then along the diagonal (4), with no castling rights but in its
    /// own place (0): none where the rules allow no such position.
    pub(crate) fn turned<P: Game>(pos: &P, way: u8) -> Option<P> {
        let mut setup = pos.to_setup(EnPassantMode::Legal);
        if way != 0 {
            setup.castling_rights = Bitboard::EMPTY;
        }
        let mut passed = setup.ep_square.map_or(Bitboard::EMPTY, Bitboard::from);
        for squares in [&mut setup.promoted, &mut passed] {
            for (step, turn) in [
                (1, Bitboard::flip_horizontal as fn(Bitboard) -> Bitboard),
                (2, Bitboard::flip_vertical),
                (4, Bitboard::flip_diagonal),
            ] {
                if way & step != 0 {
                    *squares = turn(*squares);
                }
            }
        }
        setup.ep_square = passed.first();
        if way & 1 != 0 {
            setup.board.flip_horizontal();
        }
        if way & 2 != 0 {
            setup.board.flip_vertical();
        }
        if way & 4 != 0 {
            setup.board.flip_diagonal();
        }
        P::from_setup(setup, CastlingMode::Standard)
            .or_else(PositionError::ignore_too_much_material)
            .ok()
    }

    /// The ways to turn a position on which it is won alike, by the words of
    /// `FORMAT.md`.
    pub(crate) fn alike<P: Game>(pos: &P) -> std::ops::Range<u8> {
        let setup = pos.to_setup(EnPassantMode::Legal);
        let held = setup.pockets.unwrap_or_default();
        if setup.castling_rights.any() {
            0..1
        } else if setup.board.pawns().any()
            || setup.promoted.any()
            || held.white.pawn + held.black.pawn > 0
        {
            0..2
        } else {
            0..8
        }
    }

    /// Along random games from these starts, the position of a game against
    /// shakmaty's: its moves in their order (`listed`), their count without the
    /// list, where the search's history counts each, its keys before and
    /// after each move, its checks, counters, endings and material. Returns
    /// how often it met castling, en passant, promotions, a pawn to take in
    /// passing, checks, finished games, material that cannot win, castling
    /// rights lost, and drops.
    fn plays_as<K: Kind>(starts: &[&str]) -> [u32; 9] {
        use super::Siege;
        use crate::dfpn::Board as _;

        let mut seen = [0u32; 9];
        for (index, start) in starts.iter().enumerate() {
            for seed in 1..=20 {
                playout(
                    start,
                    K::CHESS960,
                    seed + 100 * index as u64,
                    160,
                    |pos: &K::Shakmaty| {
                        let own: Position<K> = Position::of(pos);
                        let at = fen(pos);
                        assert_eq!(own.key(), key(pos), "{at}");
                        assert_eq!(own.is_check(), pos.is_check(), "{at}");
                        assert_eq!(own.halfmoves(), pos.halfmoves(), "{at}");
                        assert_eq!(own.turn(), pos.turn(), "{at}");
                        assert_eq!(own.pieces() as usize, pos.board().occupied().count());
                        let legal = listed(pos);
                        let moves = own.moves();
                        let packed: Vec<_> = legal.iter().map(|&m| packed(m)).collect();
                        assert_eq!(moves.as_slice(), &packed[..], "{at}");
                        assert_eq!(own.count(), legal.len(), "{at}");
                        assert_eq!(own.has_legal_move(), !legal.is_empty(), "{at}");
                        assert_eq!(own.ending(legal.len()), ending(pos, legal.len()), "{at}");
                        for color in Color::ALL {
                            let cannot = Game::cannot_win(pos, color);
                            assert_eq!(own.cannot_win(color), cannot, "{at}");
                            seen[6] += u32::from(cannot);
                        }
                        let mut children = Vec::new();
                        own.each_child(|m, key, zeroes| children.push((m, key, zeroes)));
                        assert_eq!(children.len(), legal.len(), "{at}");
                        for ((&m, &short), child) in
                            legal.iter().zip(moves.as_slice()).zip(children)
                        {
                            assert_eq!(own.to_shakmaty(short), m, "{at}");
                            let place = m.role() as usize * 64 + short.to() as usize;
                            assert_eq!(own.piece_to(short), place, "{at} {m:?}");
                            let mut after = pos.clone();
                            after.play_unchecked(m);
                            let after_key = key(&after);
                            assert_eq!(child, (short, after_key, m.is_zeroing()), "{at} {m:?}");
                            let child = own.play(short);
                            // Played to its known key, it is the same position.
                            let keyed = own.play_to(short, after_key);
                            assert_eq!(keyed.key, child.key, "{at} {m:?}");
                            assert_eq!(keyed.squares, child.squares, "{at} {m:?}");
                            assert_eq!(keyed.roles, child.roles, "{at} {m:?}");
                            assert_eq!(keyed.colors, child.colors, "{at} {m:?}");
                            assert_eq!(keyed.ep, child.ep, "{at} {m:?}");
                            assert_eq!(keyed.halfmoves, child.halfmoves, "{at} {m:?}");
                            assert_eq!(keyed.castling, child.castling, "{at} {m:?}");
                            assert_eq!(keyed.pins.checkers(), child.pins.checkers(), "{at} {m:?}");
                            assert_eq!(keyed.pins.blockers(), child.pins.blockers(), "{at} {m:?}");
                            assert_eq!(K::hash(&keyed.more), K::hash(&child.more), "{at}");
                            assert_eq!(child.key(), after_key, "{at} {m:?}");
                            let whole: Zobrist128 = after.zobrist_hash(EnPassantMode::Legal);
                            assert_eq!(child.zobrist::<Zobrist128>(), whole, "{at} {m:?}");
                            assert_eq!(own.child_key(short), after_key, "{at} {m:?}");
                            assert_eq!(child.halfmoves(), after.halfmoves(), "{at} {m:?}");
                            assert_eq!(child.is_check(), after.is_check(), "{at} {m:?}");
                            let placements = own.placements_after(&own.placements(), short);
                            assert_eq!(placements, child.placements(), "{at} {m:?}");
                            for defender in Color::ALL {
                                // Antichess has none, one or several kings.
                                if K::ANTI || child.by(defender, Role::King).is_empty() {
                                    continue;
                                }
                                let siege =
                                    own.siege_after(defender, own.siege::<4>(defender))(short);
                                let stands = Siege { last: 0, ..siege };
                                assert_eq!(stands, child.siege(defender), "{at} {m:?}");
                            }
                            // The child played is the child read afresh.
                            let afresh: Position<K> = Position::of(&after);
                            assert_eq!(child.count(), afresh.count(), "{at} {m:?}");
                            assert_eq!(child.squares, afresh.squares, "{at} {m:?}");
                            assert_eq!(child.castling, afresh.castling, "{at} {m:?}");
                            assert_eq!(
                                super::rights_setup(child.castling, K::rooks(&child.more)),
                                super::rights_setup(afresh.castling, K::rooks(&afresh.more)),
                                "{at} {m:?}"
                            );
                            assert_eq!(child.ep, afresh.ep, "{at} {m:?}");
                            assert_eq!(child.pins.blockers(), afresh.pins.blockers(), "{at} {m:?}");
                            seen[0] += u32::from(short.is_castle());
                            seen[1] += u32::from(short.is_en_passant());
                            seen[2] += u32::from(short.promotion().is_some());
                            seen[3] += u32::from(child.ep.is_some());
                            seen[4] += u32::from(after.is_check());
                            seen[7] += u32::from(child.castling != own.castling);
                            seen[8] += u32::from(short.dropped().is_some());
                        }
                        seen[5] += u32::from(legal.is_empty());
                    },
                );
            }
        }
        seen
    }

    /// A side's placement tells its squares and its material apart, and
    /// leaves out the other side and the one to move.
    #[test]
    fn placements_tell_each_side_apart() {
        let placements = |fen: &str| {
            let pos: Antichess = parse_fen(fen).unwrap();
            Position::<Anti>::of(&pos).placements()
        };
        let [black, white] = placements("8/4r3/8/8/8/2N5/7P/8 w - - 0 1");
        let [same, moved] = placements("8/4r3/8/8/8/5N2/7P/8 b - - 0 1");
        assert_eq!(same, black);
        assert_eq!(moved.material, white.material);
        assert_ne!(moved.squares, white.squares);
        let [_, other] = placements("8/4r3/8/8/8/2B5/7P/8 w - - 0 1");
        assert_ne!(other.material, white.material);
        assert_ne!(other.squares, white.squares);
    }

    #[test]
    fn plays_as_shakmaty() {
        let seen = plays_as::<super::Standard>(&STARTS);
        assert!(seen[..8].iter().all(|&times| times > 20), "{seen:?}");
    }

    /// Chess960's positions, read as Chess960's (`parse_fen_as`), with their
    /// castling rights as Shredder-FEN and X-FEN write them: from the ninth
    /// moves of perft's Chess960 games, and kings beside their rooks, on
    /// the rooks' squares after castling, or on the b- and g-files; and a
    /// rook that castling would take from between its king and another rook.
    const CHESS960: [&str; 13] = [
        "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
        "2nnrbkr/p1qppppp/8/1ppb4/6PP/3PP3/PPP2P2/BQNNRBKR w HEhe - 1 9",
        "b1q1rrkb/pppppppp/3nn3/8/P7/1PPP4/4PPPP/BQNNRKRB w GE - 1 9",
        "qbbnnrkr/2pp2pp/p7/1p2pp2/8/P3PP2/1PPP1KPP/QBBNNR1R w hf - 0 9",
        "1nbbnrkr/p1p1ppp1/3p4/1p3P1p/3Pq2P/8/PPP1P1P1/QNBBNRKR w HFhf - 0 9",
        "qnbnr1kr/ppp1b1pp/4p3/3p1p2/8/2NPP3/PPP1BPPP/QNB1R1KR w HEhe - 1 9",
        "q1bnrkr1/ppppp2p/2n2p2/4b1p1/2NP4/8/PPP1PPPP/QNB1RRKB w ge - 1 9",
        "qbn1brkr/ppp1p1p1/2n4p/3p1p2/P7/6PP/QPPPPP2/1BNNBRKR w HFhf - 0 9",
        "rk5r/pppppppp/8/8/8/8/PPPPPPPP/RK5R w KQkq - 0 1",
        "1r3kr1/pppppppp/8/8/8/8/PPPPPPPP/1R3KR1 w GBgb - 0 1",
        "r5kr/1p4p1/2b5/5B2/8/8/1P4P1/R5KR b KQkq - 0 1",
        "2r1kr2/8/8/8/8/8/8/2R1KR2 w FCfc - 0 1",
        "4k3/8/8/8/8/8/8/rRK5 w B - 0 1",
    ];

    /// Chess960 castles by its rule: from its positions it plays as
    /// shakmaty's Chess960 does, rights and keys too, and from standard
    /// chess's as standard chess.
    #[test]
    fn chess960_plays_as_shakmaty() {
        for start in CHESS960 {
            let pos: Chess = parse_fen_as(start, true).unwrap();
            assert!(pos.castles().any(), "{start}");
        }
        let seen = plays_as::<super::Chess960>(&CHESS960);
        assert!(seen[..8].iter().all(|&times| times > 20), "{seen:?}");
        let seen = plays_as::<super::Chess960>(&STARTS);
        assert!(seen[..8].iter().all(|&times| times > 20), "{seen:?}");
    }

    #[test]
    fn orthodox_castles_follow_the_selected_game() {
        use crate::dfpn::Board as _;

        let pos: Chess = parse_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
        let chess = Position::<Standard>::of(&pos);
        let chess960 = Position::<Chess960>::of(&pos);
        for (king, rook) in [("e1g1", "e1h1"), ("e1c1", "e1a1")] {
            let m = packed(crate::chess::parse_uci(&pos, king).unwrap());
            assert_eq!(chess.uci(m), king);
            assert_eq!(chess960.uci(m), rook);
        }
    }

    /// Every game but Chess960 castles from the corners alone: it reads a
    /// Chess960 FEN's rights as standard chess's, which drops the others.
    #[test]
    fn only_chess960_reads_chess960() {
        let fen = "1r3kr1/pppppppp/8/8/8/8/PPPPPPPP/1R3KR1 w GBgb - 0 1";
        let chess960: Chess = parse_fen_as(fen, true).unwrap();
        assert!(chess960.castles().any());
        let chess: Chess = parse_fen(fen).unwrap();
        assert!(!chess.castles().any());
        let three: ThreeCheck = parse_fen(fen).unwrap();
        assert!(!three.castles().any());
        let crazy: Crazyhouse = parse_fen(fen).unwrap();
        assert!(!crazy.castles().any());
        let atomic: shakmaty::variant::Atomic = parse_fen(fen).unwrap();
        assert!(!atomic.castles().any());
    }

    /// Atomic, from the same starts: a game with moves of its own
    /// (`crate::board::Atom`) lists them in the same order, with
    /// shakmaty's keys, and ends where shakmaty's rules end it.
    #[test]
    fn atomic_plays_as_shakmaty() {
        let seen = plays_as::<crate::board::Atom>(&STARTS);
        assert!(seen[..8].iter().all(|&times| times > 20), "{seen:?}");
    }

    /// Three-check, from the same starts with three checks each to give and
    /// from starts with fewer: the checks left are in the keys, a game ends
    /// at the third, and a side with a piece can always win.
    #[test]
    fn three_check_plays_as_shakmaty() {
        let seen = plays_as::<ThreeChecks>(&STARTS);
        assert!(seen[..6].iter().all(|&times| times > 20), "{seen:?}");
        let fewer = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 1+1 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 2+1 1 8",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 1+2 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 2+2 0 1",
        ];
        let seen = plays_as::<ThreeChecks>(&fewer);
        assert!(seen[4] > 20 && seen[5] > 20, "{seen:?}");
        // The third check wins, whatever the checked side could play.
        let third: ThreeCheck = parse_fen("4k3/8/8/8/8/8/8/R3K3 w - - 1+3 0 1").unwrap();
        let own: Position<ThreeChecks> = Position::of(&third);
        let check = *own
            .moves()
            .as_slice()
            .iter()
            .find(|m| m.to() as u32 == 56)
            .unwrap();
        let after = own.play(check);
        assert_eq!(
            (after.count(), after.ending(0)),
            (0, Ending::Won(Color::White))
        );
        assert_eq!(own.child_key(check), after.key());
    }

    /// Crazyhouse, from the same starts and from starts with pieces in hand
    /// and promoted pieces on the board, the last in a check that only a
    /// pawn put in its way ends: drops in their order, in check
    /// only in a single checker's way, the hands and the promoted pieces in
    /// the keys, and a promoted piece taken as a pawn.
    #[test]
    fn crazyhouse_plays_as_shakmaty() {
        let seen = plays_as::<Crazy>(&STARTS);
        assert!(seen[..6].iter().all(|&times| times > 20), "{seen:?}");
        assert!(seen[8] > 1_000, "{seen:?}");
        let held = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R[QRBNPqrbnp] w KQkq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R[Pp] w KQ - 1 8",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1[NNbb] w kq - 0 1",
            "4k3/8/8/8/8/8/8/4K3[QRBNPPqrbnpp] w - - 0 1",
            "3Q~k3/8/8/8/8/8/q~7/4K3[Rr] b - - 0 1",
            "r1b2bnr/pp2k1pp/2pp1p1n/3R2p1/2PKP1Pq/5Pn1/P2q1P1P/1R4NB[Pb] w - - 0 37",
        ];
        let seen = plays_as::<Crazy>(&held);
        assert!(seen[8] > 1_000 && seen[2] > 20 && seen[4] > 20, "{seen:?}");
        // A promoted queen is taken as a pawn.
        let pos: Crazyhouse = parse_fen("3Q~k3/8/8/8/8/8/8/4K3 b - - 0 1").unwrap();
        let own: Position<Crazy> = Position::of(&pos);
        let takes = *own
            .moves()
            .as_slice()
            .iter()
            .find(|m| m.to() as u32 == 59)
            .unwrap();
        let after = own.play(takes);
        assert_eq!(after.more.held[0][super::PAWN as usize], 1);
        // With a pawn to drop, either side may still win.
        assert!(after.more.promoted.is_empty() && !after.cannot_win(Color::White));
    }

    /// Antichess, from the same starts, whose kings are then pieces like the
    /// others, and from starts of its own: captures that must be made, in
    /// passing too, promotions to a king after the others', several kings
    /// or none, and the game's endings, with no move left or nothing left
    /// to take.
    #[test]
    fn antichess_plays_as_shakmaty() {
        let seen = plays_as::<Anti>(&STARTS);
        assert!(seen[1] > 20 && seen[2] > 20 && seen[3] > 20, "{seen:?}");
        assert!(seen[5] > 20 && seen[0] + seen[4] + seen[7] == 0, "{seen:?}");
        let own = [
            "8/1P4P1/8/2k5/5K2/8/1p4p1/8 w - - 0 1",
            "1n2k1n1/P1P2P1P/8/8/8/8/p1p2p1p/1N2K1N1 w - - 0 1",
            "8/8/8/1pP1pP2/1Pp1Pp2/8/8/B6b w - - 0 1",
            "8/2p2p2/8/1P1PP1P1/1p1pp1p1/8/2P2P2/8 w - - 0 1",
            "k1K5/8/8/8/8/8/8/5k1K b - - 0 1",
            "8/8/5b2/4p3/8/3BP3/8/8 w - - 0 1",
        ];
        let seen = plays_as::<Anti>(&own);
        assert!(seen[1] > 20 && seen[2] > 500 && seen[5] > 20, "{seen:?}");
        let at = |text: &str| Position::<Anti>::of(&parse_fen::<Antichess>(text).unwrap());
        let stands = |text: &str| {
            let pos: Antichess = parse_fen(text).unwrap();
            let own = at(text);
            let stands = own.ending(own.count());
            assert_eq!(stands, ending(&pos, pos.legal_moves().len()), "{text}");
            stands
        };
        // The side to move wins with no pieces or no legal moves.
        assert_eq!(
            stands("8/8/8/8/8/8/8/k7 w - - 0 1"),
            Ending::Won(Color::White)
        );
        assert_eq!(
            stands("8/8/8/8/8/p7/P7/8 b - - 0 1"),
            Ending::Won(Color::Black)
        );
        // After Black takes White's last piece, it must be White's turn.
        assert!(parse_fen::<Antichess>("8/8/8/8/8/8/8/k7 b - - 0 1").is_err());
        // Locked pawns and bishops on the two shades: nothing can be taken.
        assert_eq!(stands("8/8/5b2/4p3/4P3/3B4/8/8 w - - 0 1"), Ending::Drawn);
        assert_eq!(stands("8/8/4b3/4p3/4P3/3B4/8/8 w - - 0 1"), Ending::Open);
        assert_eq!(stands("8/8/5b2/4p3/8/3BP3/8/8 w - - 0 1"), Ending::Open);
        // A capture is the only move where there is one, and a pawn promotes
        // to a king after every other piece's moves and before the kings'.
        let takes = at("1n6/P7/8/8/8/8/8/K7 w - - 0 1");
        let moves = takes.moves();
        let moves = moves.as_slice();
        assert_eq!((moves.len(), takes.count()), (5, 5));
        assert!(moves.iter().all(|m| m.to() as u32 == 57));
        assert_eq!(moves[4].promotion(), Some(Role::King));
        let quiet = at("4k3/P7/8/8/8/8/8/KN6 w - - 0 1");
        let moves = quiet.moves();
        let moves = moves.as_slice();
        assert_eq!(moves.len(), 3 + 4 + 1 + 2);
        assert_eq!(moves[3 + 4].promotion(), Some(Role::King));
        assert!(!takes.cannot_win(Color::White) && !takes.is_check());
    }

    fn perft(pos: &Position, depth: u32) -> u64 {
        if depth == 1 {
            return pos.count() as u64;
        }
        pos.moves()
            .as_slice()
            .iter()
            .map(|&m| perft(&pos.play(m), depth - 1))
            .sum()
    }

    /// Perft's known values, the last ply counted without its list.
    #[test]
    fn counts_perfts_leaves() {
        for (start, depth, leaves) in [
            (STARTS[0], 4, 197_281),
            (STARTS[1], 3, 97_862),
            (STARTS[2], 5, 674_624),
            (STARTS[3], 4, 422_333),
            (STARTS[4], 3, 62_379),
        ] {
            let pos = Position::of(&parse_fen::<Chess>(start).unwrap());
            assert_eq!(perft(&pos, depth), leaves, "{start}");
        }
    }

    /// A FEN can ask for more moves than a game's material allows.
    #[test]
    fn lists_more_moves_than_a_game_has() {
        for (fen, count) in [
            ("kBQQQQQQ/BR5Q/Q6Q/Q6Q/Q6Q/Q6Q/Q6Q/KQQQQQQQ w - - 0 1", 270),
            ("kBQQQQQQ/BR5Q/Q6Q/Q6Q/Q6Q/Q6Q/Q6Q/BQQQQQQK w - - 0 1", 271),
        ] {
            let queens: Chess = parse_fen(fen).unwrap();
            let own: Position = Position::of(&queens);
            let moves: Vec<_> = listed(&queens).into_iter().map(packed).collect();
            assert_eq!(own.moves().as_slice(), &moves[..], "{fen}");
            assert_eq!((own.count(), moves.len()), (count, count), "{fen}");
        }
    }

    /// A pawn that passed counts in the key only when taking it is legal.
    #[test]
    fn a_pinned_pawn_takes_nothing_in_passing() {
        // The rook on h5 would check the king on a5 down the emptied rank.
        let pinned: Chess = parse_fen("4k3/8/8/K2pP2r/8/8/8/8 w - d6 0 1").unwrap();
        let free: Chess = parse_fen("4k3/8/8/3pP2r/8/1K6/8/8 w - d6 0 1").unwrap();
        let own: Position = Position::of(&pinned);
        assert_eq!((own.ep, own.count()), (None, 6));
        let free: Position = Position::of(&free);
        assert!(free.ep.is_some());
        // A double push beside a pawn pinned to its king.
        let before: Chess = parse_fen("4k3/3p4/8/K3P2r/8/8/8/8 b - - 0 1").unwrap();
        let own: Position = Position::of(&before);
        let push = *own
            .moves()
            .as_slice()
            .iter()
            .find(|m| m.from() as i32 - m.to() as i32 == 16)
            .unwrap();
        assert_eq!(own.play(push).ep, None);
        assert_eq!(own.play(push).key(), own.child_key(push));
        assert_eq!(own.ending(0), Ending::Drawn);
    }

    /// `CheckMover::plain` matches `!after.is_check()` on every normal move and
    /// Crazyhouse drop across Chess, Chess960, Three-check, and Crazyhouse, and
    /// never classifies a checking move (including castling, en passant, or
    /// promotion) as plain.
    #[test]
    fn check_mover_plain_agrees_with_shakmaty_checks() {
        fn check_kind<K: Kind>(starts: &[&str]) {
            let (mut checked, mut checks, mut drops) = (0usize, 0usize, 0usize);
            for &start in starts {
                for seed in 1..=20 {
                    let mut pos: K::Shakmaty = parse_fen_as(start, K::CHESS960).unwrap();
                    let mut state = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                    for _ in 0..80 {
                        let own = Position::<K>::of(&pos);
                        let mover = K::Mover::of_for(&own, true, true);
                        let legal = listed(&pos);
                        if legal.is_empty() {
                            break;
                        }
                        for &m in &legal {
                            let short = packed(m);
                            let mut after = pos.clone();
                            after.play_unchecked(m);
                            let gives_check = after.is_check();
                            let plain = K::plain(&mover, short);
                            if gives_check {
                                assert!(!plain, "missed check {} at {}", m, fen(&pos));
                                checks += 1;
                            }
                            if short.dropped().is_some()
                                || (!short.is_castle()
                                    && !short.is_en_passant()
                                    && short.promotion().is_none())
                            {
                                assert_eq!(
                                    plain,
                                    !gives_check,
                                    "plain mismatch for {} at {}",
                                    m,
                                    fen(&pos)
                                );
                                if short.dropped().is_some() {
                                    drops += 1;
                                }
                            }
                            checked += 1;
                        }
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        pos.play_unchecked(legal[(state % legal.len() as u64) as usize]);
                    }
                }
            }
            assert!(checked > 10_000 && checks > 100, "{checked} {checks}");
            if K::DROPS {
                assert!(drops > 500, "{drops}");
            }
        }
        check_kind::<Standard>(&[
            START,
            "r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        ]);
        check_kind::<Chess960>(&["rk2r1nb/pppppppp/8/8/8/8/PPPPPPPP/RK2R1NB w AEae - 0 1"]);
        check_kind::<ThreeChecks>(&[
            START,
            "r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 3+3 0 1",
        ]);
        check_kind::<Crazy>(&[
            START,
            "r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R[QNqn] w KQkq - 0 1",
        ]);
    }

    #[test]
    fn antichess_has_capture_matches_shakmaty() {
        let mut checked = 0usize;
        let mut with_cap = 0usize;
        let mut without_cap = 0usize;
        let mut state = 0x517c_c1b7_2722_0a95u64;
        for fen in [
            START,
            "8/8/8/3pP3/8/8/8/8 w - d6 0 1",
            "8/8/8/8/3kK3/8/8/8 w - - 0 1",
            "8/1P6/2n5/8/8/5N2/6p1/8 w - - 0 1",
            "7k/8/8/8/8/8/p7/7K b - - 0 1",
        ] {
            let start = parse_fen::<Antichess>(fen).unwrap();
            for _ in 0..80 {
                let mut pos = start.clone();
                for _ in 0..60 {
                    let legal = pos.legal_moves();
                    if legal.is_empty() {
                        break;
                    }
                    let fast = Position::<Anti>::of(&pos);
                    let expected = !pos.capture_moves().is_empty();
                    assert_eq!(fast.has_capture(), expected, "fen={:?}", pos.board());
                    if !expected {
                        assert!(fast.has_quiet_move(), "fen={:?}", pos.board());
                    }
                    checked += 1;
                    if expected {
                        with_cap += 1;
                    } else {
                        without_cap += 1;
                    }
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    pos.play_unchecked(legal[(state % legal.len() as u64) as usize]);
                }
            }
        }
        assert!(checked > 2_000 && with_cap > 400 && without_cap > 400);
        // Stalemate: blocked White pawn has neither captures nor quiet moves.
        let stalemate = parse_fen::<Antichess>("8/8/8/8/4p3/4P3/8/8 w - - 0 1").unwrap();
        let fast = Position::<Anti>::of(&stalemate);
        assert!(!fast.has_capture());
        assert!(!fast.has_quiet_move());
    }

    #[test]
    fn null_move_matches_shakmaty_key_and_clears_ep() {
        for fen in [
            START,
            "r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1",
            "r3k2r/8/8/3pP3/8/8/8/R3K2R b KQkq - 42 25",
            "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 98 60",
        ] {
            let pos = parse_fen::<Chess>(fen).unwrap();
            let fast = Position::<Standard>::of(&pos);
            let passed = fast.null_move();
            let mut setup = pos.to_setup(shakmaty::EnPassantMode::Legal);
            setup.turn = !setup.turn;
            setup.ep_square = None;
            setup.halfmoves = setup.halfmoves.saturating_add(1);
            let expected: Chess = setup
                .position(shakmaty::CastlingMode::Standard)
                .or_else(shakmaty::PositionError::ignore_too_much_material)
                .unwrap();
            assert_eq!(passed.key(), key(&expected), "{fen}");
            assert_eq!(passed.turn(), expected.turn(), "{fen}");
            assert_eq!(passed.ep, None, "{fen}");
            assert_eq!(passed.halfmoves(), expected.halfmoves(), "{fen}");
            assert_eq!(passed.is_check(), expected.is_check(), "{fen}");
            assert_eq!(passed.count(), expected.legal_moves().len(), "{fen}");
        }
    }

    #[test]
    fn is_legal_matches_legal_moves_across_positions() {
        use crate::board::Move;
        let fens = [
            START,
            "r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1",
            // Single check with pin and capture/block/evasion options.
            "4k3/8/8/1b6/2N5/3B4/4r3/4K2R w K - 0 1",
            // Double check (only king moves legal).
            "4k3/8/8/8/4b3/5n2/8/4K2R w K - 0 1",
            // Promotions on rank 7 (capture + push + pinned pawn).
            "2n1r3/1P1P4/8/8/8/8/6k1/3RK3 w - - 0 1",
        ];
        let mut corpus: Vec<Move> = Vec::new();
        for fen in fens {
            let pos = parse_fen::<Chess>(fen).unwrap();
            let fast = Position::<Standard>::of(&pos);
            corpus.extend_from_slice(fast.moves().as_slice());
        }
        // Also probe every normal (from, to) and promotion combination across the positions.
        for fen in fens {
            let pos = parse_fen::<Chess>(fen).unwrap();
            let fast = Position::<Standard>::of(&pos);
            let legal = fast.moves();
            let legal = legal.as_slice();
            for &m in legal {
                assert!(fast.is_legal(m), "missed legal move {m:?} in {fen}");
            }
            for &m in &corpus {
                assert_eq!(fast.is_legal(m), legal.contains(&m), "{m:?} in {fen}");
            }
            for from in shakmaty::Square::ALL {
                for to in shakmaty::Square::ALL {
                    if from == to {
                        continue;
                    }
                    let normal = Move::normal(from, to);
                    assert_eq!(
                        fast.is_legal(normal),
                        legal.contains(&normal),
                        "{normal:?} in {fen}"
                    );
                    for role in [
                        Role::Knight,
                        Role::Bishop,
                        Role::Rook,
                        Role::Queen,
                        Role::King,
                    ] {
                        let promo = Move::promote(from, to, role);
                        assert_eq!(
                            fast.is_legal(promo),
                            legal.contains(&promo),
                            "{promo:?} in {fen}"
                        );
                    }
                }
            }
        }
        // Exhaustively verify Antichess bitboard `is_legal` (mandatory captures,
        // en passant, king promotions, quiet positions).
        let anti_fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w - d6 0 2",
            "2n5/1P6/8/8/8/8/6k1/3RK3 w - - 0 1",
            "8/1P6/8/8/4p3/3P4/8/4K3 w - - 0 1",
            "8/1P6/8/8/8/8/2p5/4K3 w - - 0 1",
            "4k3/8/8/3p4/4P3/8/8/4K3 b - - 0 1",
        ];
        let mut anti_corpus: Vec<Move> = Vec::new();
        for fen in anti_fens {
            let pos = parse_fen::<Antichess>(fen).unwrap();
            let fast = Position::<Anti>::of(&pos);
            anti_corpus.extend_from_slice(fast.moves().as_slice());
        }
        for fen in anti_fens {
            let pos = parse_fen::<Antichess>(fen).unwrap();
            let fast = Position::<Anti>::of(&pos);
            let legal = fast.moves();
            let legal = legal.as_slice();
            for &m in legal {
                assert!(fast.is_legal(m), "anti missed legal move {m:?} in {fen}");
            }
            for &m in &anti_corpus {
                assert_eq!(fast.is_legal(m), legal.contains(&m), "anti {m:?} in {fen}");
            }
            for from in shakmaty::Square::ALL {
                for to in shakmaty::Square::ALL {
                    if from == to {
                        continue;
                    }
                    let normal = Move::normal(from, to);
                    assert_eq!(
                        fast.is_legal(normal),
                        legal.contains(&normal),
                        "anti normal {normal:?} in {fen}"
                    );
                    for role in [
                        Role::Knight,
                        Role::Bishop,
                        Role::Rook,
                        Role::Queen,
                        Role::King,
                    ] {
                        let promo = Move::promote(from, to, role);
                        assert_eq!(
                            fast.is_legal(promo),
                            legal.contains(&promo),
                            "anti {promo:?} in {fen}"
                        );
                    }
                }
            }
        }
        // Chess960 castling + normal moves.
        let pos960 = parse_fen_as::<Chess>(
            "rk2r1nb/pppppppp/8/8/8/8/PPPPPPPP/RK2R1NB w AEae - 0 1",
            true,
        )
        .unwrap();
        let fast960 = Position::<Chess960>::of(&pos960);
        let legal960 = fast960.moves();
        let legal960 = legal960.as_slice();
        for &m in legal960 {
            assert!(fast960.is_legal(m), "missed 960 legal move {m:?}");
        }
        for &m in &corpus {
            assert_eq!(fast960.is_legal(m), legal960.contains(&m));
        }
    }

    #[test]
    fn king_flights_matches_count_with_king() {
        for fen in [
            START,
            "r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "4k3/8/8/1b6/2N5/3B4/4r3/4K2R w K - 0 1",
            "4k3/8/8/8/4b3/5n2/8/4K2R w K - 0 1",
            "2K5/5k2/8/8/5B2/7N/8/8 b - - 0 1",
            "b7/rp4K1/1p6/1p2BB2/rp6/qp5p/pp5P/k7 b - - 0 1",
            "8/8/8/3k4/8/8/8/4K2R b - - 0 1",
            "3qk3/3rQ3/8/8/8/8/8/4K3 b - - 0 1",
        ] {
            let pos = parse_fen::<Chess>(fen).unwrap();
            let fast = Position::<Standard>::of(&pos);
            let (total, king_moves) = fast.count_with_king();
            assert_eq!(total, fast.count(), "{fen}");
            assert_eq!(king_moves, fast.king_flights(fast.turn()), "{fen}");
            for color in Color::ALL {
                let king = fast.by(color, Role::King).first().unwrap();
                let cand = super::attacks::king_attacks(king) & !fast.colors[super::side(color)];
                let occ = fast.occupied.without(king);
                let mut naive = super::Bitboard::EMPTY;
                for sq in cand {
                    if !fast.is_attacked(sq, !color, occ) {
                        naive.add(sq);
                    }
                }
                assert_eq!(
                    fast.safe_king_squares(king, color, cand, occ),
                    naive,
                    "{fen}"
                );
                assert_eq!(fast.king_flights(color), naive.count() as u32, "{fen}");
            }
        }
    }

    #[test]
    fn play_for_start_matches_play() {
        fn check_kind<K: Kind>(fast: &Position<K>, label: &str) {
            for &m in fast.moves().as_slice() {
                let full = fast.play(m);
                let lite = fast.play_for_start(m, full.key());
                assert_eq!(lite.turn(), full.turn(), "{label} {m:?}");
                assert_eq!(lite.key(), full.key(), "{label} {m:?}");
                assert!(
                    lite.zobrist::<Zobrist128>() == full.zobrist(),
                    "{label} {m:?}"
                );
                assert_eq!(lite.is_check(), full.is_check(), "{label} {m:?}");
                assert_eq!(
                    lite.has_legal_move(),
                    full.has_legal_move(),
                    "{label} {m:?}"
                );
                assert_eq!(lite.count(), full.count(), "{label} {m:?}");
                assert_eq!(
                    lite.count_with_king(),
                    full.count_with_king(),
                    "{label} {m:?}"
                );
                let n = full.count();
                assert_eq!(lite.ending(n), full.ending(n), "{label} {m:?}");
                assert_eq!(lite.board(), full.board(), "{label} {m:?}");
                for color in Color::ALL {
                    assert_eq!(
                        lite.cannot_win(color),
                        full.cannot_win(color),
                        "{label} {m:?}"
                    );
                    assert_eq!(
                        lite.king_flights(color),
                        full.king_flights(color),
                        "{label} {m:?}"
                    );
                }
            }
        }

        for fen in [
            START,
            "r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1",
            "4k3/2P5/8/8/8/8/p7/4K3 w - - 0 1",
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
        ] {
            let pos = parse_fen::<Chess>(fen).unwrap();
            check_kind(&Position::<Standard>::of(&pos), fen);
            let tc = parse_fen::<ThreeCheck>(fen).unwrap();
            check_kind(&Position::<ThreeChecks>::of(&tc), fen);
        }
        let pos960 = parse_fen_as::<Chess>(
            "rk2r1nb/pppppppp/8/8/8/8/PPPPPPPP/RK2R1NB w AEae - 0 1",
            true,
        )
        .unwrap();
        check_kind(&Position::<Chess960>::of(&pos960), "chess960");
        let zh = parse_fen::<Crazyhouse>(
            "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R[PN] w KQkq - 4 4",
        )
        .unwrap();
        check_kind(&Position::<Crazy>::of(&zh), "crazyhouse");
    }

    #[test]
    fn play_for_start_anti_matches_play() {
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w - d6 0 2",
            "7k/2P5/8/8/3p4/8/2P5/4K3 w - - 0 1",
            "8/1P5k/8/8/8/8/p7/7K w - - 0 1",
            "3R4/4R1P1/5K2/8/5N2/8/7P/k7 w - - 1 40",
            "r1k5/7N/8/8/p4KP1/8/8/7R w - - 0 32",
        ] {
            let pos = parse_fen::<Antichess>(fen).unwrap();
            let fast = Position::<Anti>::of(&pos);
            for &m in fast.moves().as_slice() {
                let full = fast.play(m);
                let lite = fast.play_for_start_anti(m, full.key());
                assert_eq!(lite.turn(), full.turn(), "{fen} {m:?}");
                assert_eq!(lite.key(), full.key(), "{fen} {m:?}");
                assert_eq!(lite.ep(), full.ep(), "{fen} {m:?}");
                assert_eq!(lite.has_capture(), full.has_capture(), "{fen} {m:?}");
                assert_eq!(lite.has_legal_move(), full.has_legal_move(), "{fen} {m:?}");
                assert_eq!(lite.count(), full.count(), "{fen} {m:?}");
                assert_eq!(
                    lite.count_with_king(),
                    full.count_with_king(),
                    "{fen} {m:?}"
                );
                let n = full.count();
                assert_eq!(lite.ending(n), full.ending(n), "{fen} {m:?}");
                assert_eq!(lite.board(), full.board(), "{fen} {m:?}");
                assert_eq!(lite.with_squares().squares, full.squares, "{fen} {m:?}");
                assert!(
                    lite.zobrist::<Zobrist128>() == full.zobrist(),
                    "{fen} {m:?}"
                );
                for color in Color::ALL {
                    for left in [0, 1, 2, 5, 10] {
                        assert_eq!(
                            lite.cannot_win_within(color, left),
                            full.cannot_win_within(color, left),
                            "{fen} {m:?} {color:?} {left}"
                        );
                    }
                }
            }
        }
    }

    /// Every piece has to go but the pawns the defender can block, in as many
    /// files as it has pieces, at one a move and one more for a capture now.
    #[test]
    fn spare_moves_counts_what_has_to_go() {
        let spare = |fen: &str, left| {
            let root: Antichess = crate::chess::parse_fen(fen).unwrap();
            Position::<Anti>::of(&root).spare_moves(Color::White, left, 3)
        };
        assert_eq!(spare("7k/8/8/8/8/8/NN6/8 w - - 0 1", 2), 0);
        assert_eq!(spare("7k/8/8/8/8/8/NN6/8 w - - 0 1", 4), 2);
        // Three pawns on two files: the king can block the two on one.
        assert_eq!(spare("7k/8/8/8/8/P7/P1P5/N7 w - - 0 1", 2), 0);
        assert_eq!(spare("7k/p7/8/8/8/P7/P1P5/N7 w - - 0 1", 2), 1);
        // Counted no further than enough.
        assert_eq!(spare("7k/8/8/8/8/P7/P1P5/N7 w - - 0 1", 7), 3);
        // Black takes one at once if it must capture.
        assert_eq!(spare("7k/8/8/8/8/8/NN6/8 b - - 0 1", 1), -1);
        assert_eq!(spare("7k/6N1/8/8/8/8/N7/8 b - - 0 1", 1), 0);
        // Of files with three, two, two and one, the fullest go first, however
        // far apart their pawns stand.
        for (black, blocked) in [("7k", 3), ("6kk", 5), ("5kkk", 7), ("3kkkkk", 8)] {
            let fen = format!("{black}/P7/8/2P5/8/P4P2/P1P2P1P/8 w - - 0 1");
            assert_eq!(spare(&fen, 0), blocked - 8, "{fen}");
        }
    }

    #[test]
    fn antichess_cannot_win_within_is_sound() {
        use super::{diag_step, ortho_step};
        use shakmaty::{Bitboard, CastlingMode, Rank, Square, attacks};

        for sq in Square::ALL {
            assert_eq!(ortho_step(sq), attacks::rook_attacks(sq, Bitboard::FULL));
            assert_eq!(diag_step(sq), attacks::bishop_attacks(sq, Bitboard::FULL));
        }

        fn exact_wins(pos: &Position<Anti>, attacker: Color, left: u32) -> bool {
            let moves = pos.moves();
            match pos.ending(moves.len) {
                Ending::Won(w) => return w == attacker,
                Ending::Drawn => return false,
                Ending::Open => {}
            }
            let attacking = pos.turn() == attacker;
            if left == 0 && attacking {
                return false;
            }
            let next_left = left - u32::from(attacking);
            if attacking {
                moves
                    .as_slice()
                    .iter()
                    .any(|&m| exact_wins(&pos.play(m), attacker, next_left))
            } else {
                moves
                    .as_slice()
                    .iter()
                    .all(|&m| exact_wins(&pos.play(m), attacker, next_left))
            }
        }

        let mut rng = 0x517cc1b727220a95u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let roles = [
            Role::Pawn,
            Role::Knight,
            Role::Bishop,
            Role::Rook,
            Role::Queen,
            Role::King,
        ];
        let mut pruned = [0u32; 3];
        for trial in 0..1500 {
            let mut setup = shakmaty::Setup::empty();
            setup.turn = if trial % 2 == 0 {
                Color::White
            } else {
                Color::Black
            };
            let n_white = if trial % 5 == 0 {
                2 + (next() % 2) as usize
            } else {
                1 + (next() % 6) as usize
            };
            let n_black = 1 + (next() % 4) as usize;
            let mut used = Bitboard::EMPTY;
            for (color, count) in [(Color::White, n_white), (Color::Black, n_black)] {
                for _ in 0..count {
                    let role = if trial % 4 == 0 && next() % 2 == 0 {
                        Role::Pawn
                    } else {
                        roles[(next() % 6) as usize]
                    };
                    for _ in 0..16 {
                        let sq = if trial % 3 == 0 {
                            let f = (next() % 3) as u32;
                            let r = (next() % 3) as u32;
                            Square::from_coords(shakmaty::File::new(f), shakmaty::Rank::new(r))
                        } else {
                            Square::new((next() % 64) as u32)
                        };
                        if used.contains(sq)
                            || (role == Role::Pawn
                                && matches!(sq.rank(), Rank::First | Rank::Eighth))
                        {
                            continue;
                        }
                        used.add(sq);
                        setup.board.set_piece_at(sq, role.of(color));
                        break;
                    }
                }
            }
            let Ok(anti) = setup.position::<Antichess>(CastlingMode::Standard) else {
                continue;
            };
            let pos = Position::<Anti>::of(&anti);
            assert_eq!(
                pos.has_legal_move(),
                pos.count() > 0,
                "has_legal_move mismatch: {}",
                fen(&anti)
            );
            assert_eq!(
                pos.count_with_king(),
                (pos.count(), u32::from(pos.has_capture())),
                "count_with_king mismatch: {}",
                fen(&anti)
            );
            let mover = <Anti as Kind>::Mover::of_for(&pos, true, true);
            for &m in pos.moves().as_slice() {
                let child = pos.play(m);
                if Anti::plain(&mover, m) {
                    assert!(
                        !child.has_capture(),
                        "AntiMover marked capture-offering move as plain: {m:?} at {}",
                        fen(&anti)
                    );
                }
            }
            for attacker in Color::ALL {
                for left in 0..=2u32 {
                    if pos.cannot_win_within(attacker, left) {
                        pruned[left as usize] += 1;
                        assert!(
                            !exact_wins(&pos, attacker, left),
                            "FALSE PRUNE at left={left} attacker={attacker:?} fen={}",
                            fen(&anti)
                        );
                    }
                }
            }
            for &m in pos.moves().as_slice() {
                let child = pos.play(m);
                assert_eq!(child.has_legal_move(), child.count() > 0);
                assert_eq!(
                    child.count_with_king(),
                    (child.count(), u32::from(child.has_capture()))
                );
                if child.ep.is_some() {
                    for attacker in Color::ALL {
                        for left in 0..=1u32 {
                            if child.cannot_win_within(attacker, left) {
                                pruned[left as usize] += 1;
                                assert!(
                                    !exact_wins(&child, attacker, left),
                                    "FALSE EP PRUNE at left={left} attacker={attacker:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
        // Explicit 1-pawn corner-bishop stalemate edge case: White is ALREADY stalemated!
        let trapped: Antichess = parse_fen("8/8/8/8/8/1k6/1P6/B7 w - - 0 1").unwrap();
        let trapped_pos = Position::<Anti>::of(&trapped);
        assert!(!trapped_pos.has_legal_move());
        assert!(!trapped_pos.cannot_win_within(Color::White, 0));
        assert!(!trapped_pos.cannot_win_within(Color::White, 1));
        // Explicit 2-pawn counterexample: 3 non-pawns (Ra1, Bb1, Ba2) stalemated by 2 pawns!
        let trapped2: Antichess = parse_fen("8/8/8/8/1p6/1Pp5/B1P5/RB6 w - - 0 1").unwrap();
        let trapped2_pos = Position::<Anti>::of(&trapped2);
        assert!(!trapped2_pos.has_legal_move());
        for left in 0..=3 {
            assert!(!trapped2_pos.cannot_win_within(Color::White, left));
        }
        // Quiet-defender tightening: defender has no capture so max_caps = left, not left + 1.
        let q0: Antichess = parse_fen("8/8/8/4k3/8/8/8/R7 b - - 0 1").unwrap();
        let c0: Antichess = parse_fen("8/8/8/8/8/8/1k6/R7 b - - 0 1").unwrap();
        assert!(Position::<Anti>::of(&q0).cannot_win_within(Color::White, 0));
        assert!(!Position::<Anti>::of(&c0).cannot_win_within(Color::White, 0));
        let q2: Antichess = parse_fen("7k/8/8/8/8/8/8/R1N1B3 b - - 0 1").unwrap();
        let c2: Antichess = parse_fen("8/8/8/8/8/8/1k6/R1N1B3 b - - 0 1").unwrap();
        assert!(Position::<Anti>::of(&q2).cannot_win_within(Color::White, 2));
        assert!(!Position::<Anti>::of(&c2).cannot_win_within(Color::White, 2));
        // Quiet-defender `m == 2 * left + 1` with >= 2 blocked pawns (`p_cnt > 1`, `p1 == 0`).
        let qm: Antichess = parse_fen("7k/8/8/8/8/p1p5/P1P5/1N3N1R b - - 0 1").unwrap();
        let cm: Antichess = parse_fen("7k/7r/8/8/8/p1p5/P1P5/1N3N1R b - - 0 1").unwrap();
        assert!(Position::<Anti>::of(&qm).cannot_win_within(Color::White, 1));
        assert!(!Position::<Anti>::of(&cm).cannot_win_within(Color::White, 1));
        // Unified multi-pawn `m_{left+1} + p1 >= 3 * left + 1` at `left = 2` (attacking).
        let mix_ok: Antichess = parse_fen("7k/8/8/8/8/8/P1P1P1P1/1N1N1N2 w - - 0 1").unwrap();
        let mix_no: Antichess = parse_fen("7k/8/8/8/8/8/P1P1P1P1/1N1N4 w - - 0 1").unwrap();
        assert!(Position::<Anti>::of(&mix_ok).cannot_win_within(Color::White, 2));
        assert!(!Position::<Anti>::of(&mix_no).cannot_win_within(Color::White, 2));
        assert!(
            pruned[0] > 300 && pruned[1] > 100 && pruned[2] > 5,
            "pruned counts: {pruned:?}"
        );
    }

    /// Wherever both sides together can bring an attacker to a win in time, it
    /// isn't ruled out, and with the defender to move not where they can after
    /// each reply. Crowded corners and edges, where pieces wall one another in.
    #[test]
    fn cannot_finish_within_rules_out_no_win() {
        use shakmaty::{CastlingMode, File, Rank, Setup, Square};

        fn helped(pos: &Position<Anti>, attacker: Color, left: u32, budget: &mut u32) -> bool {
            let moves = pos.moves();
            match pos.ending(moves.len) {
                Ending::Won(winner) => return winner == attacker,
                Ending::Drawn => return false,
                Ending::Open => {}
            }
            let attacking = pos.turn() == attacker;
            if *budget == 0 || (left == 0 && attacking) {
                return false;
            }
            *budget -= 1;
            let left = left - u32::from(attacking);
            let mut replies = moves.as_slice().iter();
            replies.any(|&m| helped(&pos.play(m), attacker, left, budget))
        }

        let mut rng = 0x517c_c1b7_2722_0a95_u64;
        let mut below = |most: u32| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 40) as u32 % most
        };
        let mut told = [0; 5];
        for _ in 0..3_000 {
            let attacker = Color::from_white(below(2) == 0);
            let mut setup = Setup::empty();
            setup.turn = Color::from_white(below(2) == 0);
            // A block of the attacker's, then some of the other side's, most of
            // them ahead of it.
            let (wide, high) = (2 + below(3), 2 + below(3));
            let west = [0, 8 - wide, below(9 - wide)][below(3) as usize];
            let south = [0, 8 - high, below(9 - high)][below(3) as usize];
            let (share, pawned, others) = (2 + below(7), 2 + below(7), 1 + below(4));
            let mut places = Vec::new();
            for square in 0..wide * high {
                let (file, rank) = (west + square % wide, south + square / wide);
                if below(10) < share {
                    places.push((file, rank, attacker, below(10) < pawned));
                }
            }
            for _ in 0..others {
                let file = west + below(wide);
                let (file, rank) = [(file, below(8)), (below(8), below(8))][below(2) as usize];
                places.push((file, rank, !attacker, below(3) == 0));
            }
            for (file, rank, color, pawn) in places {
                let square = Square::from_coords(File::new(file), Rank::new(rank));
                let role = if pawn && !matches!(rank, 0 | 7) {
                    Role::Pawn
                } else {
                    Role::ALL[1 + below(5) as usize]
                };
                if setup.board.piece_at(square).is_none() {
                    setup.board.set_piece_at(square, role.of(color));
                }
            }
            let Ok(root) = setup.position::<Antichess>(CastlingMode::Standard) else {
                continue;
            };
            let root = Position::<Anti>::of(&root);
            let moves = root.moves();
            // A double step may leave a pawn to take in passing.
            let children = moves.as_slice().iter().map(|&m| root.play(m));
            for pos in std::iter::once(root).chain(children.filter(|pos| pos.ep.is_some())) {
                for left in 0..=4 {
                    if !pos.cannot_finish_within(attacker, left) {
                        continue;
                    }
                    let (mut budget, moves) = (3_000, pos.moves());
                    let over = !matches!(pos.ending(moves.len), Ending::Open);
                    let won = if over || pos.turn() == attacker {
                        helped(&pos, attacker, left, &mut budget)
                    } else {
                        let mut replies = moves.as_slice().iter();
                        replies.all(|&m| helped(&pos.play(m), attacker, left, &mut budget))
                    };
                    let board = pos.board();
                    assert!(!won, "{board} {:?} {attacker:?} {left}", pos.turn());
                    told[left as usize] += u32::from(budget > 0);
                }
            }
        }
        assert!(told.iter().all(|&n| n > 100), "{told:?}");
    }

    /// Nor is a win that ends where an attacker is stuck, looked at from some
    /// moves before, by taking back moves of both sides.
    #[test]
    fn cannot_finish_within_knows_the_way_to_each_end() {
        use shakmaty::{CastlingMode, Setup, Square, attacks};

        fn back(
            pos: &Position<Anti>,
            below: &mut impl FnMut(u32) -> u32,
        ) -> Option<Position<Anti>> {
            let (mover, now) = (!pos.turn(), pos.board());
            let men: Vec<Square> = now.by_color(mover).into_iter().collect();
            let to = men[below(men.len() as u32) as usize];
            let from = Square::new(below(64));
            let mut board = now.clone();
            let mut piece = board.remove_piece_at(to)?;
            if below(2) == 0
                && to.rank() == mover.fold_wb(shakmaty::Rank::Eighth, shakmaty::Rank::First)
            {
                piece.role = Role::Pawn;
            }
            let reaches = if piece.role == Role::Pawn {
                from.distance(to) <= 2
            } else {
                attacks::attacks(to, piece, now.occupied()).contains(from)
            };
            if !reaches || now.piece_at(from).is_some() {
                return None;
            }
            board.set_piece_at(from, piece);
            if below(4) > 0 {
                board.set_piece_at(to, Role::ALL[below(6) as usize].of(!mover));
            }
            let setup = Setup {
                board,
                turn: mover,
                ..Setup::empty()
            };
            let before = setup.position::<Antichess>(CastlingMode::Standard).ok()?;
            let before = Position::<Anti>::of(&before);
            let moves = before.moves();
            let leads = moves.as_slice().iter().any(|&m| {
                let after = before.play(m);
                after.ep.is_none() && after.board() == now
            });
            leads.then_some(before)
        }

        let mut rng = 0x2545_F491_4F6C_DD1D_u64;
        let mut below = |most: u32| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 40) as u32 % most
        };
        // White has no move: pawns behind pieces, and walled in a bishop, a
        // knight, a rook, a king, some of them on the last rank.
        let mut ruled_out = 0;
        for end in [
            "8/p7/P7/8/3n4/3P4/8/8",
            "Br6/1P6/8/8/8/8/8/8",
            "N1b5/1bP5/1P6/8/8/8/8/8",
            "KN1b4/PPnP4/P1P5/8/8/8/8/8",
            "8/8/8/7q/6rP/6PR/7P/8",
            "8/8/8/8/1p6/1Pp5/B1P5/RB6",
        ] {
            let end: Antichess = parse_fen(&format!("{end} w - - 0 1")).unwrap();
            let end = Position::<Anti>::of(&end);
            assert_eq!(end.ending(end.moves().len), Ending::Won(Color::White));
            for _ in 0..200 {
                let mut pos = end;
                for moves in 1..=4 {
                    for _ in 0..2 {
                        let Some(before) = (0..500).find_map(|_| back(&pos, &mut below)) else {
                            break;
                        };
                        pos = before;
                    }
                    if pos.turn() != Color::White {
                        break;
                    }
                    for left in moves..=4 {
                        let board = pos.board();
                        assert!(
                            !pos.cannot_finish_within(Color::White, left),
                            "{board} {left}"
                        );
                    }
                    ruled_out += u32::from(pos.cannot_finish_within(Color::White, moves - 1));
                }
            }
        }
        assert!(ruled_out > 300, "{ruled_out}");
    }

    /// What an Antichess attacker needs to win: a reply for each piece that has
    /// to go, a piece ahead of each pawn that stays, or its pieces walled in.
    #[test]
    fn cannot_finish_within_counts_what_has_to_go() {
        for (fen, least) in [
            // A reply takes one piece, with the first before White's first move
            // only if Black has to take now.
            ("7k/8/8/8/8/8/8/R1N1B3 b - - 0 1", 3),
            ("8/8/8/8/8/8/1k6/R1N1B3 b - - 0 1", 2),
            ("7k/8/8/8/8/8/8/R1N1B3 w - - 0 1", 3),
            // Here it has to take the pawn, which was no trouble.
            ("7k/6b1/8/3p4/3P4/8/8/N6N b - - 0 1", 2),
            ("7k/6b1/8/3p4/8/8/8/N6N b - - 0 1", 1),
            // A move and a reply see to two open pawns. Those of one file can all
            // stay behind the king.
            ("6kk/8/8/8/8/8/P1P1P3/8 b - - 0 1", 2),
            ("7k/8/8/8/8/8/P1P1P1PP/8 b - - 0 1", 4),
            ("7k/8/8/8/P7/P7/P7/8 b - - 0 1", 1),
            // White has no move now, with one piece walled in and with three.
            ("7k/8/8/8/8/1p6/1P6/B7 b - - 0 1", 0),
            ("7k/8/8/8/1p6/1Pp5/B1P5/RB6 b - - 0 1", 0),
            // The b-pawn walls in what the a-pawn becomes.
            ("1N6/P7/1P6/8/5P2/8/3b4/8 w - - 0 1", 2),
            // White has to see to one pawn. It takes two moves, unless it can come
            // behind a piece with the first.
            ("7k/8/8/8/8/8/P1P5/8 w - - 0 1", 2),
            ("7k/8/8/2p5/8/8/P1P5/8 w - - 0 1", 1),
            // Here to two, one of them by a knight that can step ahead of it.
            ("kbn5/8/8/8/P1P1P1P1/1N6/8/8 w - - 0 1", 3),
            ("kbn5/8/8/8/P1P1P1P1/8/8/7N w - - 0 1", 4),
        ] {
            let root: Antichess = parse_fen(fen).unwrap();
            let pos = Position::<Anti>::of(&root);
            let least = if pos.turn() == Color::White {
                1..least
            } else {
                0..least
            };
            for left in 0..=4 {
                let cannot = pos.cannot_finish_within(Color::White, left);
                assert_eq!(cannot, least.contains(&left), "{fen} {left}");
            }
        }
    }
}
