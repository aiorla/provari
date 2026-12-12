//! varifish's Antichess networks, read whole, as its releases carry them:
//! Stockfish's design, SFNNv20, with inputs of Antichess's own, whose game
//! has no king to anchor them. Three sets feed the first layer's 1024 values
//! a side: each piece by its square, in one of four blocks by the pieces on
//! the board; each attack of a piece on another, by the two pieces and
//! their squares; and each pair of pawns on the same or adjacent files
//! (PP_3Wide). A side sees the board from its own end, flipped for Black and
//! never mirrored. The dense layers are every game's (`nnue`): one of 144
//! layer stacks, by how many pieces each side has and which sides have
//! pawns.
//!
//! The inputs are varifish's as its networks were trained on them. An
//! attack's input tells what is attacked in one of eight ways, six for an
//! enemy piece by its role and two for one's own pawn or other piece. The
//! reader repeats varifish's tables (`Tables`): other inputs in varifish are
//! another reader here. Its networks before "Foes" in their hash
//! (`antichess-64def68f336c.nnue`, which provari 0.6.0 read) told an enemy
//! piece by its role only where that was the attacker's own, and as one's
//! own otherwise; they are not read.
//!
//! It guides Antichess's search (`aid::Guide`). A position's first layer
//! follows from its parent's as the other games' do (`nnue`), whose code it
//! shares where the inputs are alike: the attacks that may differ are those
//! of the squares that changed and of the pieces that attacked one, each
//! piece's attacks kept by square; the pawn pairs are the other games'; and
//! the rows are added and taken away by their vector code.

use std::sync::OnceLock;

use shakmaty::{Bitboard, Board, Color, Role, Square, attacks};

use crate::chess::position::{Anti, Position, code as square_code, side as pos_side};
use crate::nnue::{
    Dense, List, PRUNED, Transformed, VERSION, change_and_transform, change_rows, changed_squares,
    pairs, squares, transform_single,
};

/// The first layer's values a side in unpruned varifish Antichess networks.
pub(crate) const WHOLE: usize = 1024;
/// Supported pruned widths (values a side, twice the kept outputs a side).
const HALF: usize = 512;
const THREE_EIGHTHS: usize = 384;
const QUARTER: usize = 256;
/// "Anti", which the hash of its inputs carries.
const WORD: u32 = 0x416E_7469;
/// "Foes", which the hash of the inputs that tell every enemy piece by its
/// role carries.
const FOES: u32 = 0x466F_6573;
/// The attacks' inputs, then the pawn pairs', whose rows follow theirs.
const ATTACKS: usize = 60_032;
const PAIRS: usize = 96 * 95 / 2;
/// Where piece-square rows begin in the combined first-layer weight table.
const SQUARE_BASE: u32 = (ATTACKS + PAIRS) as u32;
/// The piece-square inputs of a block, twelve kinds of piece on each square,
/// and the blocks, by the pieces on the board, eight to a block.
const BLOCK: usize = 12 * 64;
const BLOCKS: usize = 4;
/// The layer stacks a position chooses among: six bands of each side's
/// count of pieces, and which sides have pawns.
const STACKS: usize = 6 * 6 * 4;

/// The hash of the inputs for a first layer of `half` values a side, as
/// varifish combines its three parts.
const fn first_hash(half: usize) -> u32 {
    let parts = [
        WORD,
        FOES,
        (ATTACKS + PAIRS) as u32,
        (BLOCKS * BLOCK) as u32,
    ];
    let mut hash = 0u32;
    let mut part = 0;
    while part < parts.len() {
        hash = hash.rotate_left(1) ^ parts[part];
        part += 1;
    }
    hash ^ half as u32
}

/// The hash of an unpruned varifish Antichess file's first layer.
const FIRST: u32 = first_hash(WHOLE);

/// A side as the inputs see it: White first (0), Black second (1).
fn seen_of(color: Color) -> usize {
    usize::from(color.is_black())
}

/// Where an attack's input is: for the attacker and what it attacks, the
/// first input of the pair's, and for the attacker's role and the two
/// squares, the attack's place among that role's.
struct Tables {
    first: [[u32; 16]; 16],
    place: Box<[[[u16; 64]; 64]; 7]>,
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        // A role's attacks from a square of an empty board; a pawn's are
        // White's upwards and Black's downwards.
        let reach = |role: Role, from: Square, down: bool| match role {
            Role::Pawn => attacks::pawn_attacks(Color::from_white(!down), from),
            _ => attacks::attacks(from, role.of(Color::White), Bitboard::EMPTY),
        };
        let mut place = Box::new([[[0u16; 64]; 64]; 7]);
        let mut spans = [0u32; 7];
        for role in Role::ALL {
            let mut span = 0u32;
            for from in Square::ALL {
                for to in Square::ALL {
                    let before = Bitboard((1u64 << to as u32) - 1);
                    let earlier = (reach(role, from, to < from) & before).count() as u32;
                    place[role as usize][from as usize][to as usize] = (span + earlier) as u16;
                }
                // A pawn stands on the second rank to the seventh.
                if role != Role::Pawn || (8..56).contains(&(from as usize)) {
                    span += reach(role, from, false).count() as u32;
                }
            }
            spans[role as usize] = span;
        }
        // Eight ways to tell what is attacked, for each attacker in turn,
        // White's then Black's: an enemy piece by its role, and one's own as
        // a pawn or as another piece.
        let pieces = || {
            [Color::White, Color::Black]
                .into_iter()
                .flat_map(|color| Role::ALL.map(|role| role.of(color)))
        };
        let mut first = [[0u32; 16]; 16];
        let mut next = 0;
        for attacker in pieces() {
            let span = spans[attacker.role as usize];
            for attacked in pieces() {
                let way = if attacker.color != attacked.color {
                    attacked.role as u32 - 1
                } else if attacked.role == Role::Pawn {
                    6
                } else {
                    7
                };
                first[usize::from(square_code(attacker))][usize::from(square_code(attacked))] =
                    next + way * span;
            }
            next += 8 * span;
        }
        assert_eq!(next as usize, ATTACKS);
        Tables { first, place }
    })
}

/// Like varifish, use the last block for setups with extra material.
fn block(pieces: u32) -> usize {
    ((pieces.max(1) as usize - 1) / 8).min(BLOCKS - 1)
}

/// A piece's row in its block as a side sees it, by its `Position` code
/// (role plus 8 for White): its own pieces first, each role's 64 squares.
fn piece_square(seen: usize, square: usize, code: u8) -> u32 {
    let (role, theirs) = (usize::from(code & 7), usize::from(code >> 3) ^ (seen ^ 1));
    ((theirs * 6 + role - 1) * 64 + (square ^ (56 * seen))) as u32
}

/// The band of a side's count of pieces.
fn band(pieces: usize) -> usize {
    match pieces {
        0..=1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=7 => 3,
        8..=11 => 4,
        _ => 5,
    }
}

/// The pieces a first layer was computed from, in `Position`'s layout: codes
/// by square (0 for none, else role plus 8 for White), role and color
/// bitboards, occupied squares, and the squares each piece attacks among the
/// others.
#[derive(Clone)]
struct Pieces {
    codes: [u8; 64],
    roles: [u64; 7],
    colors: [u64; 2],
    occupied: u64,
    attacks: [u64; 64],
}

/// The pieces on `occupied` that the piece with `code` on `square` attacks.
#[inline(always)]
fn attacked_by(code: u8, square: usize, occupied: u64) -> u64 {
    let at = Square::new(square as u32);
    let occ = Bitboard(occupied);
    match usize::from(code & 7) {
        1 => attacks::pawn_attacks(Color::from_white(code & 8 != 0), at).0 & occupied,
        2 => attacks::knight_attacks(at).0 & occupied,
        3 => attacks::bishop_attacks(at, occ).0 & occupied,
        4 => attacks::rook_attacks(at, occ).0 & occupied,
        5 => attacks::queen_attacks(at, occ).0 & occupied,
        6 => attacks::king_attacks(at).0 & occupied,
        _ => 0,
    }
}

impl Pieces {
    fn empty() -> Pieces {
        Pieces {
            codes: [0; 64],
            roles: [0; 7],
            colors: [0; 2],
            occupied: 0,
            attacks: [0; 64],
        }
    }

    /// Sets the codes and bitboards to `board`'s, the attacks unchanged.
    fn set_board(&mut self, board: &Board) {
        self.codes = [0; 64];
        self.roles = [0; 7];
        self.colors = [board.black().0, board.white().0];
        self.occupied = board.occupied().0;
        for role in Role::ALL {
            self.roles[role as usize] = board.by_role(role).0;
        }
        for (square, piece) in board.iter() {
            self.codes[square as usize] = square_code(piece);
        }
    }

    /// Copies the codes and bitboards from `pos`, the attacks unchanged.
    fn set_position(&mut self, pos: &Position<Anti>) {
        self.codes = pos.squares;
        for (dst, &src) in self.roles.iter_mut().zip(&pos.roles) {
            *dst = src.0;
        }
        self.colors = [pos.colors[0].0, pos.colors[1].0];
        self.occupied = pos.occupied.0;
    }

    fn pawns(&self) -> (u64, u64) {
        let pawns = self.roles[Role::Pawn as usize];
        (
            pawns & self.colors[pos_side(Color::White)],
            pawns & self.colors[pos_side(Color::Black)],
        )
    }

    /// The pieces that the piece on `square`, if any, attacks.
    #[inline(always)]
    fn attacked(&self, square: usize, occupied: u64) -> u64 {
        attacked_by(self.codes[square], square, occupied)
    }

    /// Every piece that attacks one of `targets`, a piece there or not.
    #[inline(always)]
    fn attackers(&self, targets: u64, occupied: u64) -> u64 {
        let occ = Bitboard(occupied);
        let diagonal = self.roles[Role::Bishop as usize] | self.roles[Role::Queen as usize];
        let straight = self.roles[Role::Rook as usize] | self.roles[Role::Queen as usize];
        let knights = self.roles[Role::Knight as usize];
        let kings = self.roles[Role::King as usize];
        let (white_pawns, black_pawns) = self.pawns();
        let mut attackers = 0;
        for target in squares(targets) {
            let at = Square::new(target as u32);
            if knights != 0 {
                attackers |= attacks::knight_attacks(at).0 & knights;
            }
            if kings != 0 {
                attackers |= attacks::king_attacks(at).0 & kings;
            }
            if black_pawns != 0 {
                attackers |= attacks::pawn_attacks(Color::White, at).0 & black_pawns;
            }
            if white_pawns != 0 {
                attackers |= attacks::pawn_attacks(Color::Black, at).0 & white_pawns;
            }
            if diagonal != 0 {
                attackers |= attacks::bishop_attacks(at, occ).0 & diagonal;
            }
            if straight != 0 {
                attackers |= attacks::rook_attacks(at, occ).0 & straight;
            }
        }
        attackers
    }
}

/// A side as the shared reader's pawn pairs name it (`nnue::pairs`).
fn pairs_side(seen: usize) -> usize {
    [Color::White, Color::Black][seen] as usize
}

/// An attack's row for a side, `seen`: none (`ATTACKS` or more) never.
#[inline(always)]
fn attack(tables: &Tables, seen: usize, attacker: u8, from: usize, to: usize, attacked: u8) -> u32 {
    let swap = 8 * seen;
    let flip = 56 * seen;
    tables.first[usize::from(attacker) ^ swap][usize::from(attacked) ^ swap]
        + u32::from(tables.place[usize::from(attacker & 7)][from ^ flip][to ^ flip])
}

/// One of varifish's Antichess networks (read whole at 1024 values a side, or
/// pruned for provari to 512, 384 or 256 values a side).
pub struct Network(Kind);

enum Kind {
    Whole(Inner<WHOLE>),
    Half(Inner<HALF>),
    ThreeEighths(Inner<THREE_EIGHTHS>),
    Quarter(Inner<QUARTER>),
}

struct Inner<const H: usize> {
    biases: Box<[i16; H]>,
    /// The attacks' rows, then the pawn pairs', then the piece-square rows
    /// block after block, H weights each (matching the file layout directly).
    weights: Vec<i8>,
    dense: Dense,
}

/// A position's combined first layer, for White's side and Black's, with
/// the pieces it was computed from.
pub struct Accumulator(AccKind);

enum AccKind {
    Whole(Box<Acc<WHOLE>>),
    Half(Box<Acc<HALF>>),
    ThreeEighths(Box<Acc<THREE_EIGHTHS>>),
    Quarter(Box<Acc<QUARTER>>),
}

#[derive(Clone)]
struct Acc<const H: usize> {
    /// Combined biases, piece-square, attack, and pawn-pair sums.
    values: [[i16; H]; 2],
    pieces: Pieces,
}

impl Clone for Accumulator {
    fn clone(&self) -> Accumulator {
        Accumulator(match &self.0 {
            AccKind::Whole(acc) => AccKind::Whole(acc.clone()),
            AccKind::Half(acc) => AccKind::Half(acc.clone()),
            AccKind::ThreeEighths(acc) => AccKind::ThreeEighths(acc.clone()),
            AccKind::Quarter(acc) => AccKind::Quarter(acc.clone()),
        })
    }

    fn clone_from(&mut self, source: &Accumulator) {
        match (&mut self.0, &source.0) {
            (AccKind::Whole(dst), AccKind::Whole(src)) => dst.as_mut().clone_from(src),
            (AccKind::Half(dst), AccKind::Half(src)) => dst.as_mut().clone_from(src),
            (AccKind::ThreeEighths(dst), AccKind::ThreeEighths(src)) => {
                dst.as_mut().clone_from(src);
            }
            (AccKind::Quarter(dst), AccKind::Quarter(src)) => dst.as_mut().clone_from(src),
            _ => *self = source.clone(),
        }
    }
}

impl<const H: usize> Acc<H> {
    fn empty() -> Box<Acc<H>> {
        Box::new(Acc {
            values: [[0; H]; 2],
            pieces: Pieces::empty(),
        })
    }
}

impl AccKind {
    fn pieces(&self) -> &Pieces {
        match self {
            AccKind::Whole(acc) => &acc.pieces,
            AccKind::Half(acc) => &acc.pieces,
            AccKind::ThreeEighths(acc) => &acc.pieces,
            AccKind::Quarter(acc) => &acc.pieces,
        }
    }
}

impl Accumulator {
    /// Whether this first layer was computed from `pos`'s board.
    #[cfg(any(feature = "antichess", test))]
    pub(crate) fn matches(&self, pos: &Position<Anti>) -> bool {
        self.0.pieces().codes == pos.squares
    }
}

/// Computes the removed and added first-layer rows (attacks, pawn pairs,
/// and piece-squares) between `before` and the child board described by
/// `after_codes`/`after_pawns`/`after_occupied`. When `out_attacks` is
/// `Some`, copies and updates per-square attack bitboards into it.
#[inline(always)]
fn diff_rows(
    before: &Pieces,
    after_codes: &[u8; 64],
    after_pawns: (u64, u64),
    after_occupied: u64,
    mut out_attacks: Option<&mut [u64; 64]>,
    removed: &mut [List; 2],
    added: &mut [List; 2],
) {
    let changed = changed_squares(&before.codes, after_codes);
    let (old, new) = (before.occupied, after_occupied);
    let tables = tables();
    if let Some(attacks) = out_attacks.as_deref_mut() {
        *attacks = before.attacks;
    }
    let occ_changed = old ^ new;
    let same_occ_changed = changed & !occ_changed;
    let recompute = changed
        | if occ_changed != 0 {
            before.attackers(occ_changed, old)
        } else {
            0
        };
    for from in squares(recompute) {
        let was = before.attacks[from];
        let is = attacked_by(after_codes[from], from, new);
        if let Some(attacks) = out_attacks.as_deref_mut() {
            attacks[from] = is;
        }
        // An attack stays if neither of its squares changed.
        let stays = if changed >> from & 1 != 0 {
            0
        } else {
            was & is & !changed
        };
        let rem = was & !stays;
        if rem != 0 {
            let attacker = before.codes[from];
            let first_w = &tables.first[usize::from(attacker)];
            let first_b = &tables.first[usize::from(attacker) ^ 8];
            let place = &tables.place[usize::from(attacker & 7)];
            let place_w = &place[from];
            let place_b = &place[from ^ 56];
            for to in squares(rem) {
                let target = usize::from(before.codes[to]);
                removed[0].push_if(first_w[target] + u32::from(place_w[to]), true);
                removed[1].push_if(first_b[target ^ 8] + u32::from(place_b[to ^ 56]), true);
            }
        }
        let add = is & !stays;
        if add != 0 {
            let attacker = after_codes[from];
            let first_w = &tables.first[usize::from(attacker)];
            let first_b = &tables.first[usize::from(attacker) ^ 8];
            let place = &tables.place[usize::from(attacker & 7)];
            let place_w = &place[from];
            let place_b = &place[from ^ 56];
            for to in squares(add) {
                let target = usize::from(after_codes[to]);
                added[0].push_if(first_w[target] + u32::from(place_w[to]), true);
                added[1].push_if(first_b[target ^ 8] + u32::from(place_b[to ^ 56]), true);
            }
        }
    }
    // Pieces whose rays saw no occupancy change keep `is == was`: only their
    // target codes on `same_occ_changed` (e.g. capture destinations) differ.
    if same_occ_changed != 0 {
        for from in squares(before.attackers(same_occ_changed, old) & !recompute) {
            let affected = before.attacks[from] & same_occ_changed;
            let attacker = before.codes[from];
            let first_w = &tables.first[usize::from(attacker)];
            let first_b = &tables.first[usize::from(attacker) ^ 8];
            let place = &tables.place[usize::from(attacker & 7)];
            let place_w = &place[from];
            let place_b = &place[from ^ 56];
            for to in squares(affected) {
                let old_target = usize::from(before.codes[to]);
                let new_target = usize::from(after_codes[to]);
                let pw = u32::from(place_w[to]);
                let pb = u32::from(place_b[to ^ 56]);
                removed[0].push_if(first_w[old_target] + pw, true);
                removed[1].push_if(first_b[old_target ^ 8] + pb, true);
                added[0].push_if(first_w[new_target] + pw, true);
                added[1].push_if(first_b[new_target ^ 8] + pb, true);
            }
        }
    }
    let pawns_before = before.pawns();
    if pawns_before != after_pawns {
        let gone = (pawns_before.0 & !after_pawns.0) | (pawns_before.1 & !after_pawns.1);
        let come = (after_pawns.0 & !pawns_before.0) | (after_pawns.1 & !pawns_before.1);
        for seen in [0, 1] {
            let (white, black) = pawns_before;
            pairs(
                pairs_side(seen),
                56 * seen,
                gone,
                white,
                black,
                ATTACKS,
                &mut removed[seen],
            );
            let (white, black) = after_pawns;
            pairs(
                pairs_side(seen),
                56 * seen,
                come,
                white,
                black,
                ATTACKS,
                &mut added[seen],
            );
        }
    }
    // The pieces' rows: of the changed squares, or of every piece where
    // the block changes, folded into the same `change_rows` pass.
    let (from, to) = (block(old.count_ones()), block(new.count_ones()));
    let squares_changed = if from == to { changed } else { old | new };
    let (old_start, new_start) = (
        SQUARE_BASE + (from * BLOCK) as u32,
        SQUARE_BASE + (to * BLOCK) as u32,
    );
    for seen in [0, 1] {
        for square in squares(squares_changed) {
            let (was, is) = (before.codes[square], after_codes[square]);
            removed[seen].push_if(old_start + piece_square(seen, square, was.max(1)), was != 0);
            added[seen].push_if(new_start + piece_square(seen, square, is.max(1)), is != 0);
        }
    }
}

impl<const H: usize> Inner<H> {
    fn from_bytes(bytes: &[u8], version: u32) -> Result<Inner<H>, String> {
        let ((biases, weights), dense) = Dense::read(
            bytes,
            "Antichess",
            version,
            H,
            first_hash(H),
            STACKS,
            |file| {
                let biases = file.many(H, i16::from_le_bytes)?;
                let weights =
                    file.many((ATTACKS + PAIRS + BLOCKS * BLOCK) * H, i8::from_le_bytes)?;
                Ok((biases, weights))
            },
        )?;
        Ok(Inner {
            biases: biases.into_boxed_slice().try_into().expect("H biases"),
            weights,
            dense,
        })
    }

    fn refresh_board(&self, board: &Board) -> Box<Acc<H>> {
        let mut acc = Acc::empty();
        acc.pieces.set_board(board);
        self.refresh_core(&mut acc);
        acc
    }

    fn refresh_position(&self, pos: &Position<Anti>) -> Box<Acc<H>> {
        let mut acc = Acc::empty();
        acc.pieces.set_position(pos);
        self.refresh_core(&mut acc);
        acc
    }

    fn refresh_position_into(&self, pos: &Position<Anti>, out: &mut Acc<H>) {
        out.pieces.set_position(pos);
        self.refresh_core(out);
    }

    fn refresh_core(&self, acc: &mut Acc<H>) {
        let occupied = acc.pieces.occupied;
        acc.pieces.attacks = [0; 64];
        for square in squares(occupied) {
            acc.pieces.attacks[square] = acc.pieces.attacked(square, occupied);
        }
        let pieces = &acc.pieces;
        let tables = tables();
        let start = SQUARE_BASE + (block(occupied.count_ones()) * BLOCK) as u32;
        let (white, black) = pieces.pawns();
        for seen in [0, 1] {
            let mut rows = List::new();
            for square in squares(occupied) {
                rows.push_if(
                    start + piece_square(seen, square, pieces.codes[square]),
                    true,
                );
            }
            for from in squares(occupied) {
                let attacker = pieces.codes[from];
                for to in squares(pieces.attacks[from]) {
                    let row = attack(tables, seen, attacker, from, to, pieces.codes[to]);
                    rows.push_if(row, true);
                }
            }
            pairs(
                pairs_side(seen),
                56 * seen,
                white | black,
                white,
                black,
                ATTACKS,
                &mut rows,
            );
            // SAFETY: `piece_square`, `attack()`, and `pairs()` only push rows
            // below `ATTACKS + PAIRS + BLOCKS * BLOCK`, matching `self.weights`.
            unsafe {
                change_rows(
                    &self.weights,
                    &self.biases,
                    &mut acc.values[seen],
                    &[],
                    rows.as_slice(),
                );
            }
        }
    }

    fn update_board(&self, acc: &Acc<H>, child: &Board) -> Box<Acc<H>> {
        let mut out = Acc::empty();
        self.update_into(acc, child, &mut out);
        out
    }

    fn update_into(&self, acc: &Acc<H>, child: &Board, out: &mut Acc<H>) {
        out.pieces.set_board(child);
        self.update_core(acc, out);
    }

    fn update_position(&self, acc: &Acc<H>, child: &Position<Anti>, out: &mut Acc<H>) {
        out.pieces.set_position(child);
        self.update_core(acc, out);
    }

    /// Incremental first-layer update from `acc` into `out` once `out.pieces`
    /// holds the child's codes and bitboards. Applies changed attacks, pawn
    /// pairs, and piece-squares in one `change_rows` pass per side.
    fn update_core(&self, acc: &Acc<H>, out: &mut Acc<H>) {
        let mut removed = [List::new(), List::new()];
        let mut added = [List::new(), List::new()];
        let after_pawns = out.pieces.pawns();
        let after_occupied = out.pieces.occupied;
        diff_rows(
            &acc.pieces,
            &out.pieces.codes,
            after_pawns,
            after_occupied,
            Some(&mut out.pieces.attacks),
            &mut removed,
            &mut added,
        );
        for seen in [0, 1] {
            // SAFETY: every row in `removed` and `added` lies below
            // `ATTACKS + PAIRS + BLOCKS * BLOCK`, matching `self.weights`.
            unsafe {
                change_rows(
                    &self.weights,
                    &acc.values[seen],
                    &mut out.values[seen],
                    removed[seen].as_slice(),
                    added[seen].as_slice(),
                );
            }
        }
    }

    fn layer_into(&self, acc: &Acc<H>, turn: Color, out: &mut Transformed) {
        let us = seen_of(turn);
        let them = us ^ 1;
        transform_single([&acc.values[us], &acc.values[them]], out);
    }

    /// Applies precomputed row diffs from `acc` directly into `transformed`
    /// and runs the dense layers without building a child `Accumulator` or
    /// scratch buffer.
    fn apply_and_eval(
        &self,
        acc: &Acc<H>,
        turn: Color,
        stack: usize,
        removed: &[List; 2],
        added: &[List; 2],
        transformed: &mut Transformed,
    ) -> i32 {
        let us = seen_of(turn);
        let them = us ^ 1;
        // SAFETY: every row lies below `ATTACKS + PAIRS + BLOCKS * BLOCK`.
        unsafe {
            change_and_transform(
                &self.weights,
                [&acc.values[us], &acc.values[them]],
                [removed[us].as_slice(), removed[them].as_slice()],
                [added[us].as_slice(), added[them].as_slice()],
                transformed,
            );
        }
        self.dense.output(stack, transformed)
    }

    fn stack_of(acc: &Acc<H>, turn: Color) -> usize {
        let (us, them) = (pos_side(turn), pos_side(!turn));
        let pieces = &acc.pieces;
        let count = |side: usize| pieces.colors[side].count_ones() as usize;
        let pawns = |side: usize| (pieces.roles[Role::Pawn as usize] & pieces.colors[side]) != 0;
        (band(count(us)) * 6 + band(count(them))) * 4
            + 2 * usize::from(pawns(us))
            + usize::from(pawns(them))
    }

    fn evaluate_into(&self, acc: &Acc<H>, turn: Color, transformed: &mut Transformed) -> i32 {
        let stack = Self::stack_of(acc, turn);
        self.layer_into(acc, turn, transformed);
        self.dense.output(stack, transformed)
    }

    fn accumulate_impact(
        &self,
        acc: &Acc<H>,
        turn: Color,
        transformed: &mut Transformed,
        impact: &mut [u64; 512],
    ) {
        let stack = Self::stack_of(acc, turn);
        self.layer_into(acc, turn, transformed);
        self.dense.accumulate_impact(stack, transformed, impact);
    }
}

/// Prunes an unpruned varifish Antichess network (512 outputs a side) to the
/// kept outputs in `keep` (256, 192 or 128 distinct outputs below 512).
pub fn prune(bytes: &[u8], keep: &[usize], description: &str) -> Result<Vec<u8>, String> {
    let half = keep.len() * 2;
    if !matches!(half, HALF | THREE_EIGHTHS | QUARTER) {
        return Err("keep 128, 192 or 256 outputs of 512".into());
    }
    Dense::prune_file(
        bytes,
        "Antichess",
        FIRST,
        first_hash(half),
        STACKS,
        ATTACKS + PAIRS + BLOCKS * BLOCK,
        keep,
        (1, 1),
        description,
    )
}

impl Network {
    pub fn from_bytes(bytes: &[u8]) -> Result<Network, String> {
        let Some((version, hash)) = Dense::file_header(bytes) else {
            return Err("the network file ends early".into());
        };
        if version == PRUNED {
            if hash == Dense::file_hash(first_hash(HALF), HALF) {
                return Ok(Network(Kind::Half(Inner::from_bytes(bytes, PRUNED)?)));
            }
            if hash == Dense::file_hash(first_hash(THREE_EIGHTHS), THREE_EIGHTHS) {
                return Ok(Network(Kind::ThreeEighths(Inner::from_bytes(
                    bytes, PRUNED,
                )?)));
            }
            if hash == Dense::file_hash(first_hash(QUARTER), QUARTER) {
                return Ok(Network(Kind::Quarter(Inner::from_bytes(bytes, PRUNED)?)));
            }
            return Err("not an SFNNv20 Antichess network pruned for provari".into());
        }
        Ok(Network(Kind::Whole(Inner::from_bytes(bytes, VERSION)?)))
    }

    /// An empty first layer of this network's width, for reuse as an output
    /// buffer.
    pub(crate) fn empty_accumulator(&self) -> Accumulator {
        Accumulator(match &self.0 {
            Kind::Whole(_) => AccKind::Whole(Acc::empty()),
            Kind::Half(_) => AccKind::Half(Acc::empty()),
            Kind::ThreeEighths(_) => AccKind::ThreeEighths(Acc::empty()),
            Kind::Quarter(_) => AccKind::Quarter(Acc::empty()),
        })
    }

    /// A board's first layer, computed afresh.
    pub fn refresh_board(&self, board: &Board) -> Accumulator {
        Accumulator(match &self.0 {
            Kind::Whole(net) => AccKind::Whole(net.refresh_board(board)),
            Kind::Half(net) => AccKind::Half(net.refresh_board(board)),
            Kind::ThreeEighths(net) => AccKind::ThreeEighths(net.refresh_board(board)),
            Kind::Quarter(net) => AccKind::Quarter(net.refresh_board(board)),
        })
    }

    /// A position's first layer, computed afresh directly from `Position<Anti>`.
    pub(crate) fn refresh_position(&self, pos: &Position<Anti>) -> Accumulator {
        Accumulator(match &self.0 {
            Kind::Whole(net) => AccKind::Whole(net.refresh_position(pos)),
            Kind::Half(net) => AccKind::Half(net.refresh_position(pos)),
            Kind::ThreeEighths(net) => AccKind::ThreeEighths(net.refresh_position(pos)),
            Kind::Quarter(net) => AccKind::Quarter(net.refresh_position(pos)),
        })
    }

    /// A position's first layer, computed afresh into `out`.
    pub(crate) fn refresh_position_into(&self, pos: &Position<Anti>, out: &mut Accumulator) {
        match (&self.0, &mut out.0) {
            (Kind::Whole(net), AccKind::Whole(out)) => net.refresh_position_into(pos, out),
            (Kind::Half(net), AccKind::Half(out)) => net.refresh_position_into(pos, out),
            (Kind::ThreeEighths(net), AccKind::ThreeEighths(out)) => {
                net.refresh_position_into(pos, out);
            }
            (Kind::Quarter(net), AccKind::Quarter(out)) => net.refresh_position_into(pos, out),
            _ => *out = self.refresh_position(pos),
        }
    }

    /// The first layer of `child`, a board after a move from the board of
    /// `acc`: the rows of the pieces, attacks and pawn pairs that differ,
    /// the pieces' all of them where the move changes their block.
    pub fn update_board(&self, acc: &Accumulator, child: &Board) -> Accumulator {
        Accumulator(match (&self.0, &acc.0) {
            (Kind::Whole(net), AccKind::Whole(acc)) => AccKind::Whole(net.update_board(acc, child)),
            (Kind::Half(net), AccKind::Half(acc)) => AccKind::Half(net.update_board(acc, child)),
            (Kind::ThreeEighths(net), AccKind::ThreeEighths(acc)) => {
                AccKind::ThreeEighths(net.update_board(acc, child))
            }
            (Kind::Quarter(net), AccKind::Quarter(acc)) => {
                AccKind::Quarter(net.update_board(acc, child))
            }
            _ => unreachable!("an accumulator of this network's width"),
        })
    }

    /// `update_board` into `out`.
    pub fn update_into(&self, acc: &Accumulator, child: &Board, out: &mut Accumulator) {
        match (&self.0, &acc.0, &mut out.0) {
            (Kind::Whole(net), AccKind::Whole(acc), AccKind::Whole(out)) => {
                net.update_into(acc, child, out);
            }
            (Kind::Half(net), AccKind::Half(acc), AccKind::Half(out)) => {
                net.update_into(acc, child, out);
            }
            (Kind::ThreeEighths(net), AccKind::ThreeEighths(acc), AccKind::ThreeEighths(out)) => {
                net.update_into(acc, child, out);
            }
            (Kind::Quarter(net), AccKind::Quarter(acc), AccKind::Quarter(out)) => {
                net.update_into(acc, child, out);
            }
            _ => *out = self.update_board(acc, child),
        }
    }

    /// Updates `acc` to `child` directly from `Position<Anti>`, into `out`.
    pub(crate) fn update_position(
        &self,
        acc: &Accumulator,
        child: &Position<Anti>,
        out: &mut Accumulator,
    ) {
        match (&self.0, &acc.0, &mut out.0) {
            (Kind::Whole(net), AccKind::Whole(acc), AccKind::Whole(out)) => {
                net.update_position(acc, child, out);
            }
            (Kind::Half(net), AccKind::Half(acc), AccKind::Half(out)) => {
                net.update_position(acc, child, out);
            }
            (Kind::ThreeEighths(net), AccKind::ThreeEighths(acc), AccKind::ThreeEighths(out)) => {
                net.update_position(acc, child, out);
            }
            (Kind::Quarter(net), AccKind::Quarter(acc), AccKind::Quarter(out)) => {
                net.update_position(acc, child, out);
            }
            _ => unreachable!("an accumulator of this network's width"),
        }
    }

    /// The first layer as the dense layers read it, into `out`, with `turn`
    /// to move.
    pub(crate) fn layer_into(&self, acc: &Accumulator, turn: Color, out: &mut Transformed) {
        match (&self.0, &acc.0) {
            (Kind::Whole(net), AccKind::Whole(acc)) => net.layer_into(acc, turn, out),
            (Kind::Half(net), AccKind::Half(acc)) => net.layer_into(acc, turn, out),
            (Kind::ThreeEighths(net), AccKind::ThreeEighths(acc)) => net.layer_into(acc, turn, out),
            (Kind::Quarter(net), AccKind::Quarter(acc)) => net.layer_into(acc, turn, out),
            _ => unreachable!("an accumulator of this network's width"),
        }
    }

    /// The first layer as the dense layers read it, with `turn` to move.
    pub fn layer_for(&self, acc: &Accumulator, turn: Color) -> Transformed {
        let mut transformed = Transformed::default();
        self.layer_into(acc, turn, &mut transformed);
        transformed
    }

    /// Evaluates `child` directly from `parent`'s accumulator without building
    /// a child `Accumulator` (no `Pieces`, `attacks`, or scratch buffer copy).
    pub(crate) fn evaluate_child(
        &self,
        parent: &Accumulator,
        child: &Position<Anti>,
        transformed: &mut Transformed,
    ) -> i32 {
        let mut removed = [List::new(), List::new()];
        let mut added = [List::new(), List::new()];
        let child_pawns = child.roles[Role::Pawn as usize].0;
        let pawns_after = (
            child_pawns & child.colors[pos_side(Color::White)].0,
            child_pawns & child.colors[pos_side(Color::Black)].0,
        );
        diff_rows(
            parent.0.pieces(),
            &child.squares,
            pawns_after,
            child.occupied.0,
            None,
            &mut removed,
            &mut added,
        );
        let (us, them) = (pos_side(child.turn), pos_side(!child.turn));
        let count = |side: usize| child.colors[side].0.count_ones() as usize;
        let has_pawns = |side: usize| (child_pawns & child.colors[side].0) != 0;
        let stack = (band(count(us)) * 6 + band(count(them))) * 4
            + 2 * usize::from(has_pawns(us))
            + usize::from(has_pawns(them));
        match (&self.0, &parent.0) {
            (Kind::Whole(net), AccKind::Whole(acc)) => {
                net.apply_and_eval(acc, child.turn, stack, &removed, &added, transformed)
            }
            (Kind::Half(net), AccKind::Half(acc)) => {
                net.apply_and_eval(acc, child.turn, stack, &removed, &added, transformed)
            }
            (Kind::ThreeEighths(net), AccKind::ThreeEighths(acc)) => {
                net.apply_and_eval(acc, child.turn, stack, &removed, &added, transformed)
            }
            (Kind::Quarter(net), AccKind::Quarter(acc)) => {
                net.apply_and_eval(acc, child.turn, stack, &removed, &added, transformed)
            }
            _ => unreachable!("an accumulator of this network's width"),
        }
    }

    /// The evaluation for the side to move, from its first layer, reusing
    /// `transformed`, in varifish's units.
    pub(crate) fn evaluate_into(
        &self,
        acc: &Accumulator,
        turn: Color,
        transformed: &mut Transformed,
    ) -> i32 {
        match (&self.0, &acc.0) {
            (Kind::Whole(net), AccKind::Whole(acc)) => net.evaluate_into(acc, turn, transformed),
            (Kind::Half(net), AccKind::Half(acc)) => net.evaluate_into(acc, turn, transformed),
            (Kind::ThreeEighths(net), AccKind::ThreeEighths(acc)) => {
                net.evaluate_into(acc, turn, transformed)
            }
            (Kind::Quarter(net), AccKind::Quarter(acc)) => {
                net.evaluate_into(acc, turn, transformed)
            }
            _ => unreachable!("an accumulator of this network's width"),
        }
    }

    /// The evaluation for the side to move, from its first layer, in
    /// varifish's units.
    pub fn evaluate_for(&self, acc: &Accumulator, turn: Color) -> i32 {
        let mut transformed = Transformed::default();
        self.evaluate_into(acc, turn, &mut transformed)
    }

    /// Accumulates each output's L1 contribution to the first dense layer
    /// (`activation * ||w0[:, o]||_1`) into `impact`, for pruning selection.
    pub fn accumulate_impact(&self, acc: &Accumulator, turn: Color, impact: &mut [u64; 512]) {
        let mut transformed = Transformed::default();
        match (&self.0, &acc.0) {
            (Kind::Whole(net), AccKind::Whole(acc)) => {
                net.accumulate_impact(acc, turn, &mut transformed, impact);
            }
            (Kind::Half(net), AccKind::Half(acc)) => {
                net.accumulate_impact(acc, turn, &mut transformed, impact);
            }
            (Kind::ThreeEighths(net), AccKind::ThreeEighths(acc)) => {
                net.accumulate_impact(acc, turn, &mut transformed, impact);
            }
            (Kind::Quarter(net), AccKind::Quarter(acc)) => {
                net.accumulate_impact(acc, turn, &mut transformed, impact);
            }
            _ => unreachable!("an accumulator of this network's width"),
        }
    }
}

/// Networks for tests.
#[doc(hidden)]
pub mod testing {
    use super::{ATTACKS, BLOCK, BLOCKS, FIRST, PAIRS, STACKS};

    /// A network of generated weights in varifish's format for Antichess.
    pub fn sample_network() -> Vec<u8> {
        crate::nnue::file_with(FIRST, STACKS, ATTACKS + PAIRS + BLOCKS * BLOCK, None)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use shakmaty::Position as _;
    use shakmaty::variant::Antichess;

    use super::*;
    use crate::nnue::tests::walks;

    /// A network of generated weights in varifish's format for Antichess.
    pub(crate) fn file() -> Vec<u8> {
        testing::sample_network()
    }

    #[test]
    fn piece_square_blocks_cover_every_board_size() {
        for pieces in 0..=64 {
            let expected = match pieces {
                0..=8 => 0,
                9..=16 => 1,
                17..=24 => 2,
                _ => 3,
            };
            assert_eq!(block(pieces), expected, "{pieces} pieces");
        }
    }

    #[test]
    fn extra_material_updates_match_a_full_refresh() {
        let network = Network::from_bytes(&file()).unwrap();
        let start = Board::new();
        let mut extra = start.clone();
        extra.set_piece_at(Square::A3, Role::Knight.of(Color::White));
        let parent = network.refresh_board(&extra);
        let updated = network.update_board(&parent, &start);
        assert!(same_accumulator(&updated, &network.refresh_board(&start)));
        assert!(same_accumulator(
            &network.update_board(&updated, &extra),
            &parent
        ));
    }

    /// Starts of Antichess's random games: the game's start, positions
    /// with every block's count of pieces, pawns about to promote and
    /// none, and several kings.
    const STARTS: &[&str] = &[
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
        "r3k2r/1P4pp/8/2pP4/8/8/p5PP/R3K2R w - c6 0 1",
        "4k3/8/nbrqrbnn/NBRQRBNN/8/8/8/4K3 w - - 0 1",
        "8/pppppppp/8/8/8/8/PPPPPPPP/8 b - - 0 1",
        "kkk5/8/8/8/8/8/8/5KKK w - - 0 1",
        "8/5P2/8/2n5/8/3B4/1p6/8 w - - 0 1",
    ];

    /// Writes, into the directory `PROVARI_TEST_FILES` names, the test
    /// network as Antichess's file and the positions of its test, a FEN a
    /// line, for varifish to evaluate: `matches_the_engine`'s values are its
    /// own.
    #[test]
    #[ignore]
    fn writes_the_test_files() {
        let directory = std::path::PathBuf::from(std::env::var("PROVARI_TEST_FILES").unwrap());
        std::fs::write(directory.join("antichess.nnue"), file()).unwrap();
        let mut fens = String::new();
        walks(STARTS, |_, pos: &Antichess| {
            fens += &(crate::chess::fen(pos) + "\n")
        });
        std::fs::write(directory.join("antichess.fens"), fens).unwrap();
    }

    /// varifish's own evaluations of the test network as Antichess's file:
    /// of a few positions, and of every position of random games, the
    /// values and the first layers, hashed as the other games' are. Each
    /// position's first layer from its parent's gives them too. The file
    /// is not chess's.
    #[test]
    fn matches_the_engine() {
        let bytes = file();
        let network = Network::from_bytes(&bytes).unwrap();
        let evaluate = |pos: &Antichess| {
            let acc = network.refresh_board(pos.board());
            network.evaluate_for(&acc, pos.turn())
        };
        for (fen, value) in EXPECTED {
            let pos: Antichess = crate::chess::parse_fen(fen).unwrap();
            assert_eq!(evaluate(&pos), value, "{fen}");
        }
        let (mut hash, mut positions) = (0xcbf2_9ce4_8422_2325u64, 0);
        let mut scratch = network.empty_accumulator();
        let mut transformed = Transformed::default();
        walks(STARTS, |before: &Antichess, pos: &Antichess| {
            let parent = network.refresh_board(before.board());
            let updated = network.update_board(&parent, pos.board());
            let fresh = network.refresh_board(pos.board());
            assert!(
                same_accumulator(&updated, &fresh),
                "{}",
                crate::chess::fen(pos)
            );
            let before_pos = Position::<Anti>::of(before);
            let child_pos = Position::<Anti>::of(pos);
            let parent_pos = network.refresh_position(&before_pos);
            network.update_position(&parent_pos, &child_pos, &mut scratch);
            assert!(
                same_accumulator(&scratch, &fresh),
                "{}",
                crate::chess::fen(pos)
            );
            assert!(scratch.matches(&child_pos));
            let value = network.evaluate_for(&updated, pos.turn());
            assert_eq!(value, evaluate(pos));
            assert_eq!(
                network.evaluate_child(&parent_pos, &child_pos, &mut transformed),
                value
            );
            assert_eq!(
                network.evaluate_into(&scratch, child_pos.turn(), &mut transformed),
                value
            );
            let layer = network.layer_for(&updated, pos.turn()).values;
            assert_eq!(transformed.values, layer);
            let layer: String = layer.iter().map(|value| format!("{value:02x}")).collect();
            for byte in format!("{value} {layer}\n").bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
            }
            positions += 1;
        });
        assert_eq!((positions, hash), ALL);
        assert!(
            crate::nnue::Network::<crate::chess::position::Standard, 1024>::from_bytes(&bytes)
                .is_err()
        );
        let chess = crate::nnue::tests::file_of::<crate::chess::position::Standard>();
        assert!(Network::from_bytes(&chess).is_err_and(|error| error.contains("Antichess")));
    }

    fn same_accumulator(a: &Accumulator, b: &Accumulator) -> bool {
        match (&a.0, &b.0) {
            (AccKind::Whole(a), AccKind::Whole(b)) => {
                a.values == b.values && a.pieces.attacks == b.pieces.attacks
            }
            (AccKind::Half(a), AccKind::Half(b)) => {
                a.values == b.values && a.pieces.attacks == b.pieces.attacks
            }
            (AccKind::ThreeEighths(a), AccKind::ThreeEighths(b)) => {
                a.values == b.values && a.pieces.attacks == b.pieces.attacks
            }
            (AccKind::Quarter(a), AccKind::Quarter(b)) => {
                a.values == b.values && a.pieces.attacks == b.pieces.attacks
            }
            _ => false,
        }
    }

    /// Pruned Antichess networks (256, 192 and 128 outputs a side) produce the
    /// exact kept first-layer outputs of the whole network, leave dropped
    /// slots zero, and update incrementally as from scratch.
    #[test]
    fn pruned_networks_match_kept_outputs_and_update_incrementally() {
        let bytes = file();
        let whole = Network::from_bytes(&bytes).unwrap();
        let cases: [Vec<usize>; 3] = [
            (0..256).map(|i| (i * 2 + 1) % 512).collect(),
            (0..192).map(|i| (i * 3 + 7) % 512).collect(),
            (0..128).map(|i| (i * 5 + 3) % 512).collect(),
        ];
        assert!(prune(&bytes, &[0; 100], "bad count").is_err());
        for keep in &cases {
            let pruned_bytes = prune(&bytes, keep, "test pruned").unwrap();
            let pruned = Network::from_bytes(&pruned_bytes).unwrap();
            let mut scratch = pruned.empty_accumulator();
            let mut transformed = Transformed::default();
            let mut checked = 0;
            walks(&STARTS[..3], |before: &Antichess, pos: &Antichess| {
                if checked >= 80 {
                    return;
                }
                checked += 1;
                let before_pos = Position::<Anti>::of(before);
                let child_pos = Position::<Anti>::of(pos);
                let whole_parent = whole.refresh_position(&before_pos);
                let whole_acc = whole.refresh_position(&child_pos);
                let whole_layer = whole.layer_for(&whole_acc, pos.turn()).values;
                assert_eq!(
                    whole.evaluate_child(&whole_parent, &child_pos, &mut transformed),
                    whole.evaluate_for(&whole_acc, child_pos.turn()),
                );

                let parent_acc = pruned.refresh_position(&before_pos);
                pruned.update_position(&parent_acc, &child_pos, &mut scratch);
                let fresh_acc = pruned.refresh_position(&child_pos);
                assert!(same_accumulator(&scratch, &fresh_acc));

                let direct = pruned.evaluate_child(&parent_acc, &child_pos, &mut transformed);
                let value = pruned.evaluate_into(&scratch, child_pos.turn(), &mut transformed);
                assert_eq!(direct, value);
                assert_eq!(value, pruned.evaluate_for(&fresh_acc, child_pos.turn()));
                let kept_len = keep.len();
                for (place, &output) in keep.iter().enumerate() {
                    assert_eq!(transformed.values[place], whole_layer[output]);
                    assert_eq!(transformed.values[512 + place], whole_layer[512 + output]);
                }
                assert!(transformed.values[kept_len..512].iter().all(|&v| v == 0));
                assert!(
                    transformed.values[512 + kept_len..1024]
                        .iter()
                        .all(|&v| v == 0)
                );
            });
            assert_eq!(checked, 80);
        }
    }

    /// varifish's values of a few positions, and the count and the hash of
    /// all those of the random games.
    const EXPECTED: [(&str, i32); 8] = [
        (
            "rnbqkbnr/pppppppp/8/8/P7/8/1PPPPPPP/RNBQKBNR b - - 0 1",
            -1839,
        ),
        ("rnbk4/6p1/p7/3p4/8/4B3/2P1PK2/5B2 w - - 4 21", 1122),
        (
            "rnb1kb1r/ppppnpp1/8/6Np/4Pp2/7P/PPPPK3/RNBQ3R w - - 0 8",
            -2354,
        ),
        (
            "r3k1nr/1p5p/2p5/2p3p1/4P3/1PP4B/3K1P2/1N1Q2N1 b - - 0 18",
            5,
        ),
        ("4k3/8/nbrqNbnn/NBRQRB1N/8/8/8/4K3 b - - 0 1", -3563),
        ("8/1p6/3pP1pp/p7/1pP2P2/6P1/P3P3/8 b - - 0 12", 298),
        ("3k4/1kk5/8/4K3/8/8/6KK/8 w - - 56 29", -4116),
        ("6K1/8/8/8/8/3k4/8/5n2 w - - 22 15", 1362),
    ];
    const ALL: (usize, u64) = (8326, 0x9f3b_e3a1_ffc8_2310);
}
