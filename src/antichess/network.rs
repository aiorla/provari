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
//! another reader here. Its networks before "Foes" in their hash (network D,
//! `antichess-64def68f336c.nnue`) told an enemy piece by its role only where
//! that was the attacker's own, and as one's own otherwise; they are not
//! read, and varifish's trainer puts them under today's inputs (`foes`).
//!
//! It guides Antichess's search (`aid::Guide`). A position's first layer
//! follows from its parent's as the other games' do (`nnue`), whose code it
//! shares where the inputs are alike: the attacks that may differ are those
//! of the squares that changed and of the pieces that attacked one, each
//! piece's attacks kept by square; the pawn pairs are the other games'; and
//! the rows are added and taken away by their vector code.

use std::path::Path;
use std::sync::OnceLock;

use shakmaty::{Bitboard, Board, Color, Piece, Role, Square, attacks};

use crate::nnue::{Dense, List, Transformed, change_rows, pairs, squares, transform_whole};

/// The first layer's values a side.
const HALF: usize = 1024;
/// "Anti", which the hash of its inputs carries.
const WORD: u32 = 0x416E_7469;
/// "Foes", which the hash of the inputs that tell every enemy piece by its
/// role carries.
const FOES: u32 = 0x466F_6573;
/// The attacks' inputs, then the pawn pairs', whose rows follow theirs.
const ATTACKS: usize = 60_032;
const PAIRS: usize = 96 * 95 / 2;
/// The piece-square inputs of a block, twelve kinds of piece on each square,
/// and the blocks, by the pieces on the board, eight to a block.
const BLOCK: usize = 12 * 64;
const BLOCKS: usize = 4;
/// The layer stacks a position chooses among: six bands of each side's
/// count of pieces, and which sides have pawns.
const STACKS: usize = 6 * 6 * 4;

/// The hash of the inputs, as varifish combines its three parts.
const FIRST: u32 = {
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
    hash ^ HALF as u32
};

/// A side as the inputs count it: White first.
fn side(color: Color) -> usize {
    usize::from(color.is_black())
}

/// A piece as the tables count it: its role, from the pawn's 1 to the
/// king's 6, plus 8 for Black's.
fn code(piece: Piece) -> usize {
    piece.role as usize + 8 * side(piece.color)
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
                first[code(attacker)][code(attacked)] = next + way * span;
            }
            next += 8 * span;
        }
        assert_eq!(next as usize, ATTACKS);
        Tables { first, place }
    })
}

/// The block of a board's piece-square inputs, by its count of pieces.
fn block(pieces: u32) -> usize {
    (pieces.max(1) as usize - 1) / 8
}

/// A piece's row in its block as a side sees it, by its code: its own
/// pieces first, each role's 64 squares.
fn piece_square(seen: usize, square: usize, code: u8) -> u32 {
    let (role, theirs) = (usize::from(code & 7), usize::from(code >> 3) ^ seen);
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

/// The pieces a first layer was computed from: by square, as codes (0 for
/// none, else `code`'s), as bitboards by code, and the squares that each
/// square's piece attacks among the others.
#[derive(Clone)]
struct Pieces {
    codes: [u8; 64],
    by_code: [u64; 16],
    attacks: [u64; 64],
}

impl Pieces {
    fn of(board: &Board) -> Pieces {
        let mut pieces = Pieces {
            codes: [0; 64],
            by_code: [0; 16],
            attacks: [0; 64],
        };
        pieces.set(board);
        pieces
    }

    /// Sets the codes and bitboards to `board`'s, the attacks unchanged.
    fn set(&mut self, board: &Board) {
        self.codes = [0; 64];
        self.by_code = [0; 16];
        for color in Color::ALL {
            for role in Role::ALL {
                let piece = Piece { color, role };
                let code = code(piece);
                let bits = board.by_piece(piece).0;
                self.by_code[code] = bits;
                for square in squares(bits) {
                    self.codes[square] = code as u8;
                }
            }
        }
    }

    fn occupied(&self) -> u64 {
        self.by_code.iter().fold(0, |all, bits| all | bits)
    }

    fn of_side(&self, side: usize) -> u64 {
        self.by_code[8 * side..8 * side + 8]
            .iter()
            .fold(0, |all, bits| all | bits)
    }

    fn pawns(&self) -> (u64, u64) {
        (self.by_code[1], self.by_code[9])
    }

    /// The pieces that the piece on `square`, if any, attacks.
    fn attacked(&self, square: usize, occupied: u64) -> u64 {
        let code = self.codes[square];
        if code == 0 {
            return 0;
        }
        let at = Square::new(square as u32);
        let role = Role::ALL[usize::from(code & 7) - 1];
        let color = Color::from_white(code < 8);
        attacks::attacks(at, role.of(color), Bitboard(occupied)).0 & occupied
    }

    /// Every piece that attacks one of `targets`, a piece there or not.
    fn attackers(&self, targets: u64, occupied: u64) -> u64 {
        let roles = |role: usize| self.by_code[role] | self.by_code[8 + role];
        let diagonal = roles(3) | roles(5);
        let straight = roles(4) | roles(5);
        let mut attackers = 0;
        for target in squares(targets) {
            let at = Square::new(target as u32);
            attackers |= attacks::knight_attacks(at).0 & roles(2)
                | attacks::king_attacks(at).0 & roles(6)
                | attacks::pawn_attacks(Color::White, at).0 & self.by_code[9]
                | attacks::pawn_attacks(Color::Black, at).0 & self.by_code[1]
                | attacks::bishop_attacks(at, Bitboard(occupied)).0 & diagonal
                | attacks::rook_attacks(at, Bitboard(occupied)).0 & straight;
        }
        attackers
    }
}

/// A side as the shared reader's pawn pairs name it (`nnue::pairs`).
fn pairs_side(seen: usize) -> usize {
    [Color::White, Color::Black][seen] as usize
}

/// An attack's row for a side, `seen`: none (`ATTACKS` or more) never.
fn attack(seen: usize, attacker: u8, from: usize, to: usize, attacked: u8) -> u32 {
    let tables = tables();
    let swap = 8 * seen;
    let flip = 56 * seen;
    tables.first[usize::from(attacker) ^ swap][usize::from(attacked) ^ swap]
        + u32::from(tables.place[usize::from(attacker & 7)][from ^ flip][to ^ flip])
}

/// One of varifish's Antichess networks.
pub struct Network {
    biases: Box<[i16; HALF]>,
    /// The attacks' rows, then the pawn pairs', HALF weights each.
    attacks: Vec<i8>,
    /// The piece-square rows, block after block.
    squares: Vec<i8>,
    dense: Dense,
}

/// A position's first layer, for White's side and Black's, in its two
/// parts, with the pieces it was computed from.
#[derive(Clone)]
pub struct Accumulator {
    /// The biases and the pieces' rows.
    squares: [[i16; HALF]; 2],
    /// The attacks' and the pawn pairs' rows.
    attacks: [[i16; HALF]; 2],
    pieces: Pieces,
}

impl Network {
    pub fn load(path: &Path) -> Result<Network, String> {
        let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
        Network::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Network, String> {
        let ((biases, attacks, squares), dense) =
            Dense::read(bytes, "Antichess", FIRST, STACKS, |file| {
                let biases = file.many(HALF, i16::from_le_bytes)?;
                let attacks = file.many((ATTACKS + PAIRS) * HALF, i8::from_le_bytes)?;
                let squares = file.many(BLOCKS * BLOCK * HALF, i8::from_le_bytes)?;
                Ok((biases, attacks, squares))
            })?;
        Ok(Network {
            biases: biases.into_boxed_slice().try_into().expect("HALF biases"),
            attacks,
            squares,
            dense,
        })
    }

    /// A board's first layer, computed afresh.
    pub fn refresh_board(&self, board: &Board) -> Accumulator {
        let mut pieces = Pieces::of(board);
        let occupied = pieces.occupied();
        for square in 0..64 {
            pieces.attacks[square] = pieces.attacked(square, occupied);
        }
        let mut acc = Accumulator {
            squares: [[0; HALF]; 2],
            attacks: [[0; HALF]; 2],
            pieces,
        };
        let pieces = &acc.pieces;
        let start = (block(occupied.count_ones()) * BLOCK) as u32;
        let (white, black) = pieces.pawns();
        for seen in [0, 1] {
            let mut rows = List::new();
            for square in squares(occupied) {
                rows.push_if(
                    start + piece_square(seen, square, pieces.codes[square]),
                    true,
                );
            }
            change_rows(
                &self.squares,
                &self.biases,
                &mut acc.squares[seen],
                &[],
                rows.as_slice(),
            );
            let mut rows = List::new();
            for from in squares(occupied) {
                for to in squares(pieces.attacks[from]) {
                    let row = attack(seen, pieces.codes[from], from, to, pieces.codes[to]);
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
            change_rows(
                &self.attacks,
                &[0; HALF],
                &mut acc.attacks[seen],
                &[],
                rows.as_slice(),
            );
        }
        acc
    }

    /// The first layer of `child`, a board after a move from the board of
    /// `acc`: the rows of the pieces, attacks and pawn pairs that differ,
    /// the pieces' all of them where the move changes their block.
    pub fn update_board(&self, acc: &Accumulator, child: &Board) -> Accumulator {
        let mut out = acc.clone();
        self.update_into(acc, child, &mut out);
        out
    }

    /// `update_board` into `out`. The attacks that may differ are those of
    /// the squares that changed and of the pieces that attacked one: a
    /// piece that attacks one only after the move attacked another before
    /// it, the one that stood in its way or the one it left.
    pub fn update_into(&self, acc: &Accumulator, child: &Board, out: &mut Accumulator) {
        let before = &acc.pieces;
        out.pieces.set(child);
        let after = &mut out.pieces;
        let mut changed = 0u64;
        for code in 0..16 {
            changed |= before.by_code[code] ^ after.by_code[code];
        }
        let (old, new) = (before.occupied(), after.occupied());
        let mut removed = [List::new(), List::new()];
        let mut added = [List::new(), List::new()];
        after.attacks = before.attacks;
        for from in squares(changed | before.attackers(changed, old)) {
            let (was, is) = (before.attacks[from], after.attacked(from, new));
            after.attacks[from] = is;
            // An attack stays if neither of its squares changed.
            let stays = if changed >> from & 1 != 0 {
                0
            } else {
                was & is & !changed
            };
            for (lists, pieces, attacked) in [
                (&mut removed, before, was & !stays),
                (&mut added, &*after, is & !stays),
            ] {
                let attacker = pieces.codes[from];
                for to in squares(attacked) {
                    for (seen, list) in lists.iter_mut().enumerate() {
                        list.push_if(attack(seen, attacker, from, to, pieces.codes[to]), true);
                    }
                }
            }
        }
        let (pawns_before, pawns_after) = (before.pawns(), after.pawns());
        if pawns_before != pawns_after {
            let gone = (pawns_before.0 & !pawns_after.0) | (pawns_before.1 & !pawns_after.1);
            let come = (pawns_after.0 & !pawns_before.0) | (pawns_after.1 & !pawns_before.1);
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
                let (white, black) = pawns_after;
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
        for seen in [0, 1] {
            change_rows(
                &self.attacks,
                &acc.attacks[seen],
                &mut out.attacks[seen],
                removed[seen].as_slice(),
                added[seen].as_slice(),
            );
        }
        // The pieces' rows: of the changed squares, or of every piece where
        // the block changes.
        let (from, to) = (block(old.count_ones()), block(new.count_ones()));
        let squares_changed = if from == to { changed } else { old | new };
        let pieces = &out.pieces;
        for seen in [0, 1] {
            let (mut removed, mut added) = (List::new(), List::new());
            for square in squares(squares_changed) {
                let (was, is) = (before.codes[square], pieces.codes[square]);
                let (old_start, new_start) = ((from * BLOCK) as u32, (to * BLOCK) as u32);
                removed.push_if(old_start + piece_square(seen, square, was.max(1)), was != 0);
                added.push_if(new_start + piece_square(seen, square, is.max(1)), is != 0);
            }
            change_rows(
                &self.squares,
                &acc.squares[seen],
                &mut out.squares[seen],
                removed.as_slice(),
                added.as_slice(),
            );
        }
    }

    /// The first layer as the dense layers read it, with `turn` to move.
    pub fn layer_for(&self, acc: &Accumulator, turn: Color) -> Transformed {
        let mut transformed = Transformed::default();
        let sum = |seen: usize| {
            let mut values = acc.squares[seen];
            for (value, &attack) in values.iter_mut().zip(&acc.attacks[seen]) {
                *value = value.wrapping_add(attack);
            }
            values
        };
        let us = side(turn);
        transform_whole([&sum(us), &sum(us ^ 1)], &mut transformed);
        transformed
    }

    /// The evaluation for the side to move, from its first layer, in
    /// varifish's units.
    pub fn evaluate_for(&self, acc: &Accumulator, turn: Color) -> i32 {
        let (us, them) = (side(turn), side(turn) ^ 1);
        let pieces = &acc.pieces;
        let count = |side: usize| pieces.of_side(side).count_ones() as usize;
        let pawns = |side: usize| pieces.by_code[8 * side + 1] != 0;
        let stack = (band(count(us)) * 6 + band(count(them))) * 4
            + 2 * usize::from(pawns(us))
            + usize::from(pawns(them));
        self.dense.output(stack, &self.layer_for(acc, turn))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use shakmaty::Position;
    use shakmaty::variant::Antichess;

    use super::*;
    use crate::nnue::tests::{file_with, walks};

    /// A network of generated weights in varifish's format for Antichess.
    pub(crate) fn file() -> Vec<u8> {
        file_with(FIRST, STACKS, ATTACKS + PAIRS + BLOCKS * BLOCK, None)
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
        walks(STARTS, |before: &Antichess, pos: &Antichess| {
            let parent = network.refresh_board(before.board());
            let updated = network.update_board(&parent, pos.board());
            let fresh = network.refresh_board(pos.board());
            assert!(
                updated.squares == fresh.squares && updated.attacks == fresh.attacks,
                "{}",
                crate::chess::fen(pos)
            );
            assert!(updated.pieces.attacks == fresh.pieces.attacks);
            let value = network.evaluate_for(&updated, pos.turn());
            assert_eq!(value, evaluate(pos));
            let layer = network.layer_for(&updated, pos.turn()).values;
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
