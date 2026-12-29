//! A position's images on a board turned or mirrored, which a proof's walk
//! takes as one position where they win alike (`FORMAT.md`, "Images"): all
//! eight without a pawn, the two that keep the ranks with one, and the position
//! alone while a side may castle.
//!
//! The walk knows a position by the least of its images' keys. Each piece adds
//! its part to all eight keys at once, so that the key of a position after a
//! move mostly comes from those of the position before it.

use std::sync::LazyLock;

use shakmaty::{Color, Role, Square};

use crate::board::Move;
use crate::chess::position::{Kind, Position, code, file_hash, piece_hash, promoted_hash};

/// The ways to turn and mirror a board, each the sum of its steps: 1 swaps left
/// and right, 2 the two sides' ends, and 4 then the files and the ranks.
const WAYS: usize = 8;

/// The way that a pawn's moves allow.
const MIRROR: u8 = 1;

const SQUARES: [[u8; 64]; WAYS] = {
    let mut squares = [[0; 64]; WAYS];
    let mut at = 0;
    while at < 64 * WAYS {
        let (way, square) = (at / 64, at % 64);
        let square = square ^ ((way & 1) * 7) ^ ((way >> 1 & 1) * 56);
        let square = if way & 4 == 0 {
            square
        } else {
            square >> 3 | (square & 7) << 3
        };
        squares[way][at % 64] = square as u8;
        at += 1;
    }
    squares
};

fn turned(square: Square, way: u8) -> Square {
    Square::new(SQUARES[usize::from(way)][square as usize].into())
}

/// The way back.
fn back(way: u8) -> u8 {
    if way & 4 == 0 {
        way
    } else {
        4 | (way & 1) << 1 | (way & 2) >> 1
    }
}

/// How a walk knows a position: its key, and the way to the image that has it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Image {
    pub key: u64,
    pub way: u8,
}

impl Image {
    /// The position as no other's image.
    pub fn alone(key: u64) -> Image {
        Image { key, way: 0 }
    }

    /// A move of the position, in the image that has the key.
    pub fn there(self, m: Move) -> Move {
        m.moved(|square| turned(square, self.way))
    }

    /// The position's move for one of the image that has the key.
    pub fn back(self, m: Move) -> Move {
        m.moved(|square| turned(square, back(self.way)))
    }
}

/// The part that a piece adds to the key of each image, by the piece's code and
/// its square: 0 for none.
type Parts = [[u64; WAYS]; 16 * 64];

pub(super) struct Images(Box<Parts>);

/// The keys of a board's images, without what a key counts beyond the pieces.
type Boards = [u64; WAYS];

impl Images {
    pub fn get() -> &'static Images {
        static IMAGES: LazyLock<Images> = LazyLock::new(|| {
            let mut parts = Box::new([[0; WAYS]; 16 * 64]);
            for piece in Color::ALL
                .into_iter()
                .flat_map(|color| Role::ALL.map(|role| role.of(color)))
            {
                for square in Square::ALL {
                    parts[usize::from(code(piece)) << 6 | square as usize] =
                        std::array::from_fn(|way| piece_hash(turned(square, way as u8), piece));
                }
            }
            Images(parts)
        });
        &IMAGES
    }

    #[inline(always)]
    fn part(&self, code: u8, square: Square) -> &Boards {
        &self.0[usize::from(code & 15) << 6 | square as usize]
    }

    #[inline(always)]
    fn boards<K: Kind>(&self, pos: &Position<K>) -> Boards {
        let mut keys = [0; WAYS];
        for square in pos.occupied {
            let part = self.part(pos.squares[square as usize], square);
            for (key, part) in keys.iter_mut().zip(part) {
                *key ^= part;
            }
        }
        keys
    }

    /// A position by its class of images.
    pub fn of<K: Kind>(&self, pos: &Position<K>) -> Image {
        if pos.has_castling() {
            return Image::alone(pos.key());
        }
        let promoted = K::promoted(&pos.more);
        let held = |color| K::hand(&pos.more, color).is_some_and(|hand| hand[PAWN] > 0);
        // A promoted piece is a pawn again in the hand that takes it.
        let pawns = pos.by_role(Role::Pawn).any()
            || K::DROPS && (promoted.any() || held(Color::White) || held(Color::Black));
        let mut keys = keyed(self.boards(pos), pos.key());
        if pawns {
            let mirrored =
                |hash: fn(Square) -> u64, square| hash(square) ^ hash(turned(square, MIRROR));
            if let Some(square) = pos.ep() {
                keys[usize::from(MIRROR)] ^= mirrored(file_hash, square);
            }
            for square in promoted {
                keys[usize::from(MIRROR)] ^= mirrored(promoted_hash, square);
            }
        }
        least(&keys, pawns)
    }

    /// The images of the positions after a position's moves, told from its own: in
    /// the games where a piece's step changes only its squares, once no side may
    /// castle.
    pub fn beside<'p, K: Kind>(&'static self, pos: &'p Position<K>) -> Option<Beside<'p, K>> {
        let steps = !K::DROPS && !pos.has_castling();
        steps.then(|| Beside {
            images: self,
            pos,
            boards: self.boards(pos),
        })
    }
}

/// `Images::beside`.
pub(super) struct Beside<'p, K: Kind> {
    images: &'static Images,
    pos: &'p Position<K>,
    boards: Boards,
}

impl<K: Kind> Beside<'_, K> {
    /// The image of the position after a legal move, whose key is known: none where
    /// the move does more than one piece's step.
    #[inline(always)]
    pub fn after(&self, m: Move, key: u64) -> Option<Image> {
        let pos = self.pos;
        let (from, to) = (m.from(), m.to());
        let (moved, taken) = (pos.squares[from as usize], pos.squares[to as usize]);
        if m.is_en_passant() || K::OWN_MOVES && taken != 0 || pos.passed(m).is_some() {
            return None;
        }
        let placed = m.promotion().map_or(moved, |role| moved & 8 | role as u8);
        let mut keys = self.boards;
        for (code, square) in [(moved, from), (taken, to), (placed, to)] {
            for (key, part) in keys.iter_mut().zip(self.images.part(code, square)) {
                *key ^= part;
            }
        }
        let others = pos.by_role(Role::Pawn).without(from).without(to);
        let pawns = others.any() || usize::from(placed & 7) == PAWN;
        Some(least(&keyed(keys, key), pawns))
    }
}

const PAWN: usize = Role::Pawn as usize;

/// The images' whole keys, from the position's own: what a key counts beyond the
/// pieces is the same for each, but for what stands on a square.
#[inline(always)]
fn keyed(boards: Boards, key: u64) -> Boards {
    let beyond = key ^ boards[0];
    boards.map(|board| board ^ beyond)
}

#[inline(always)]
fn least(keys: &Boards, pawns: bool) -> Image {
    let ways = if pawns { 2 } else { WAYS };
    let mut least = Image::alone(keys[0]);
    for (way, &key) in keys.iter().enumerate().take(ways).skip(1) {
        if key < least.key {
            least = Image {
                key,
                way: way as u8,
            };
        }
    }
    least
}

#[cfg(test)]
mod tests {
    use super::{Images, Kind, Position};
    use crate::board::Atom;
    use crate::chess::position::tests::{PAWNLESS, STARTS, alike, playout, turned};
    use crate::chess::position::{Anti, Chess960, Crazy, Standard, ThreeChecks};

    /// Along random games, each position has the key of all its images and of no
    /// other position turned, its moves are theirs, and a move's image comes out
    /// the same from the position before it. Returns how often a position had two
    /// and eight images, how many moves went the quick way, and how many did not.
    fn images<K: Kind>() -> [u32; 4] {
        let images = Images::get();
        let mut met = [0; 4];
        for (start, seed) in STARTS.iter().chain(&PAWNLESS).zip(1..) {
            playout(start, K::CHESS960, seed, 160, |pos: &K::Shakmaty| {
                let own = Position::<K>::of(pos);
                let (at, image) = (own.fen(), images.of(&own));
                let ways = alike(pos);
                met[0] += u32::from(ways.end == 2);
                met[1] += u32::from(ways.end == 8);
                let turned = |way| Some(Position::<K>::of(&turned(pos, way)?));
                let same: Vec<u64> = ways.filter_map(turned).map(|pos| pos.key()).collect();
                for other in (0..8).filter_map(turned) {
                    let alike = same.contains(&other.key());
                    let other_key = images.of(&other).key;
                    assert_eq!(other_key == image.key, alike, "{at}: {}", other.fen());
                }
                let there = turned(image.way).unwrap();
                assert_eq!(there.key(), image.key, "{at}");
                let (moves, legal) = (own.moves(), there.moves());
                assert_eq!(moves.as_slice().len(), legal.as_slice().len(), "{at}");
                let beside = images.beside(&own);
                for &m in moves.as_slice() {
                    let turned = image.there(m);
                    assert_eq!(image.back(turned), m, "{at}");
                    assert!(legal.as_slice().contains(&turned), "{at}");
                    let after = images.of(&own.play(m));
                    assert_eq!(after.key, images.of(&there.play(turned)).key, "{at}");
                    let quick = beside
                        .as_ref()
                        .and_then(|beside| beside.after(m, own.child_key(m)));
                    assert!(quick.is_none_or(|quick| quick == after), "{at}: {m:?}");
                    met[if quick.is_some() { 2 } else { 3 }] += 1;
                }
            });
        }
        met
    }

    #[test]
    fn a_position_is_known_by_its_images() {
        for met in [
            images::<Standard>(),
            images::<Chess960>(),
            images::<ThreeChecks>(),
            images::<Anti>(),
            images::<Atom>(),
        ] {
            let [mirrored, turned, quick, slow] = met;
            assert!(mirrored > 100 && turned > 100 && slow > 10, "{met:?}");
            assert!(quick > 5 * slow, "{met:?}");
        }
        let met = images::<Crazy>();
        assert!(met[0] > 100 && met[1] > 100 && met[2] == 0, "{met:?}");
    }
}
