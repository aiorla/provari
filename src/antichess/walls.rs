//! Whether an Antichess attacker could end with pieces walled in: pieces other
//! than pawns that its own side keeps from moving. With too few moves left to
//! lose every piece but the pawns that stand behind another, it can win in no
//! other way (`Position::cannot_finish_within`).
//!
//! A piece that is walled in has every square beside it, the first on each of
//! its ways, held by its own side: by a pawn, or by another piece that is
//! walled in. So this looks for squares where some could end like that, and
//! for what brings pieces there and pawns beside them. Nothing that stands in
//! the way counts, nor what the defender has to do for it, so the answer may be
//! yes where no such end exists, but never no where one does.
//!
//! Moves are short, and so are those that may be wasted. A pawn that is open
//! now, with nothing ahead of it, and stays on is served by one move of either
//! side: the last one after which it stays put with a piece ahead. No move
//! serves two. The defender's replies can't take and serve all that there is,
//! so most of the attacker's moves have to serve a pawn. Of the moves that bring
//! a piece to its square only the last one may, if a pawn stands behind it, and
//! of a pawn's own only the last one, if something is ahead of it by then.

use shakmaty::{Bitboard, Square, attacks};

/// The most moves left at which this is asked. One more takes more time than it
/// saves, and would let a pawn that starts with two squares become a piece
/// sooner than `promotes` says.
pub const MOST: usize = 4;

/// One side's pieces, seen from its own end of the board: its pawns go up.
pub struct Men {
    pub pawns: u64,
    /// Those with nothing ahead of them.
    pub open: u64,
    /// The others by the squares beside them: knights, bishops, rooks, and
    /// kings with queens.
    pub kinds: [u64; KINDS],
    pub queens: u64,
    /// Whether it may take a piece: never the other side's last, which loses.
    pub takes: bool,
    /// The squares with a piece of either side on them.
    pub occupied: u64,
}

impl Men {
    /// Its pieces other than pawns.
    pub fn others(&self) -> u64 {
        union(&self.kinds)
    }

    /// The same without what stood on this square.
    pub fn without(self, square: u64) -> Self {
        Self {
            pawns: self.pawns & !square,
            open: self.open & !square,
            kinds: self.kinds.map(|set| set & !square),
            queens: self.queens & !square,
            ..self
        }
    }

    /// Where its open pawns may have come after so many moves.
    pub fn opened(&self, moves: u32) -> u64 {
        reach(self.open, moves, self.takes)
    }

    /// Its open pawns that one move of their own may serve, with this side to
    /// move and so many moves left. The piece that they come to stand behind is
    /// there now, and so is one that they take, unless it comes with a reply that
    /// serves an open pawn itself.
    pub fn near(&self, left: u32) -> u64 {
        let behind = self.occupied >> 8;
        let takes = |to: u64| {
            let from = (to & !A) >> 9 | (to & !H) >> 7;
            if self.takes { self.open & from } else { 0 }
        };
        let steps = self.open & (behind >> 8 | behind >> 16 & SECOND);
        let near = steps | takes(behind & self.occupied);
        let later = behind & !self.occupied;
        if left < 2 || takes(later) & !near == 0 {
            return near;
        }
        near | takes(later & self.opened(left - 1) << 8)
    }

    /// How many of these pawns its other pieces may step ahead of at most, with
    /// one move each.
    pub fn steps_ahead(&self, pawns: u64) -> i32 {
        let (mut count, mut pieces) = (0, 0);
        for front in each(pawns << 8) {
            let by = (0..KINDS).fold(0, |all, kind| all | self.movers(kind, front));
            count += i32::from(by != 0);
            pieces |= by;
        }
        count.min(pieces.count_ones() as i32)
    }

    /// Its pieces of this kind that may come to a square in one move, with
    /// nothing in the way.
    #[inline(always)]
    fn movers(&self, kind: usize, to: u64) -> u64 {
        let on = Square::new(to.trailing_zeros());
        let pieces = self.kinds[kind];
        match kind {
            KNIGHT => around(KNIGHT, to) & pieces,
            BISHOP => attacks::bishop_attacks(on, Bitboard::EMPTY).0 & pieces,
            ROOK => attacks::rook_attacks(on, Bitboard::EMPTY).0 & pieces,
            _ => {
                around(ROYAL, to) & pieces
                    | attacks::queen_attacks(on, Bitboard::EMPTY).0 & self.queens
            }
        }
    }

    /// The squares beside this one by which a piece of this kind may come in one
    /// move. Its own may be one of them.
    #[inline(always)]
    fn entries(&self, kind: usize, to: u64) -> u64 {
        let on = Square::new(to.trailing_zeros());
        let from = Bitboard(self.movers(kind, to)).into_iter();
        let ways = from.fold(0, |all, from| {
            all | 1 << from as u32 | attacks::between(on, from).0
        });
        ways & around(kind, to)
    }

    /// Where a piece of this kind may stand after one move, or after two or more.
    #[inline(always)]
    fn arrivals(&self, kind: usize, moves: usize) -> u64 {
        const LIGHT: u64 = 0x55AA_55AA_55AA_55AA;
        let any = |squares: u64| if squares == 0 { 0 } else { !0 };
        let pieces = self.kinds[kind];
        let slides = |pieces: u64, attacks: fn(Square, Bitboard) -> Bitboard| {
            let from = Bitboard(pieces).into_iter();
            from.fold(0, |all, from| all | attacks(from, Bitboard::EMPTY).0)
        };
        match (kind, moves) {
            (BISHOP, 2) => any(pieces & LIGHT) & LIGHT | any(pieces & !LIGHT) & !LIGHT,
            (_, 2) => any(pieces),
            (KNIGHT, _) => beside(KNIGHT, pieces),
            (BISHOP, _) => slides(pieces, attacks::bishop_attacks),
            (ROOK, _) => slides(pieces, attacks::rook_attacks),
            _ => beside(ROYAL, pieces) | slides(self.queens, attacks::queen_attacks),
        }
    }
}

const KINDS: usize = 4;
const KNIGHT: usize = 0;
const BISHOP: usize = 1;
const ROOK: usize = 2;
const ROYAL: usize = 3;

const A: u64 = 0x0101_0101_0101_0101;
const H: u64 = A << 7;
const LAST: u64 = 0xFF << 56;
const SECOND: u64 = 0xFF << 8;

/// Whether at least `least` of this side's pieces other than pawns, one or
/// more, could be walled in after at most `left` of its moves, no more than
/// `MOST`. What a pawn becomes by then counts as well. With `n` of them walled
/// in, `idle + n` of those moves may be wasted.
pub fn may_wall_in(men: &Men, left: u32, least: i32, idle: i32) -> bool {
    let (pawns, pieces, moves) = (men.pawns, men.others(), left as i32);
    // Without a pawn it takes a bishop on every square of one color.
    if pawns == 0 {
        return pieces.count_ones() >= 32;
    }

    // Where pawns may have come, and how soon one can become a piece.
    let reach = [1, 2, left].map(|n| reach(pawns, n, men.takes));
    let becomes = reach[2] & LAST;
    let reach = reach.map(|squares| squares & !LAST);
    let opened = [1, 2, 3].map(|n| men.opened(n) & !LAST);
    let promotes = (pawns.leading_zeros() / 8) as i32;
    let comes = [1, 2].map(|n| std::array::from_fn(|kind| men.arrivals(kind, n)));

    // Where a piece of each kind may be walled in: one that stays, that comes
    // in one move or in more, and one that was a pawn. The squares beside it
    // that are empty now take a move each.
    let mut at = [0; KINDS];
    for (kind, at) in at.iter_mut().enumerate() {
        if men.kinds[kind] == 0 && promotes > moves {
            continue;
        }
        let more = beside_by_count(kind, !(pawns | pieces));
        let few = |n: i32| {
            if n > moves {
                0
            } else {
                !more[(moves - n) as usize]
            }
        };
        *at = men.kinds[kind] & few(0)
            | comes[0][kind] & few(1)
            | comes[1][kind] & few(2)
            | becomes & few(promotes)
            | few(promotes + 1);
    }
    // None of those squares is out of reach.
    loop {
        let never = !(reach[2] | union(&at));
        let before = at;
        for (kind, at) in at.iter_mut().enumerate() {
            *at &= !beside(kind, never);
        }
        if at == before {
            break;
        }
    }

    let counts = men.kinds.map(|set| set.count_ones() as i32);
    let most = |at: &[u64; KINDS]| {
        let pieces = |kind: usize| counts[kind].min(at[kind].count_ones() as i32);
        (0..KINDS).map(pieces).sum::<i32>() + moves / promotes
    };
    if most(&at) < least {
        return false;
    }
    if moves == 0 {
        return true;
    }
    // Then what each square takes at least leaves out more of them.
    let by_pawns = Price {
        moves: [!pawns, !reach[0], !reach[1]],
        waste: [
            !(pawns | opened[0]),
            !(reach[0] | opened[1]),
            !(reach[1] | opened[2]),
        ],
    };
    // Where the last move of a piece that comes may serve a pawn.
    let serves = men.open << 8;
    let (price, limit) = loop {
        if most(&at) < least {
            return false;
        }
        let limit = moves.min(idle + most(&at));
        let of = |sets: &[u64; KINDS]| (0..KINDS).fold(0, |all, kind| all | sets[kind] & at[kind]);
        let [stay, one, two] = [of(&men.kinds), of(&comes[0]), of(&comes[1])];
        let new = |n: i32| if n >= promotes { union(&at) } else { 0 };
        let price = by_pawns.or(
            [stay, one | new(1) & LAST, two | new(1) | new(2) & LAST],
            [
                stay | one & serves,
                one | two & serves | new(1),
                two | new(2),
            ],
        );
        let before = at;
        for (kind, at) in at.iter_mut().enumerate() {
            for square in each(*at) {
                let (need, waste) = price.of(around(kind, square));
                let (left, spare) = (moves - need, limit - waste);
                // One that comes does so by a square that a move fills later.
                let later = left - i32::from(need == 0);
                let serves = i32::from(square & serves != 0);
                let fits = square & men.kinds[kind] != 0 && left >= 0 && spare >= 0
                    || square & comes[0][kind] != 0 && later >= 1 && spare >= 1 - serves
                    || square & comes[1][kind] != 0 && later >= 2 && spare >= 2 - serves
                    || square & LAST != 0 && left >= promotes && spare >= promotes
                    || later > promotes && spare >= promotes;
                if !fits {
                    *at ^= square;
                }
            }
        }
        if at == before {
            break (price, limit);
        }
    };

    let mut order = [KNIGHT, BISHOP, ROOK, ROYAL];
    order.sort_unstable_by_key(|&kind| at[kind].count_ones());
    let search = Search {
        men,
        least,
        idle,
        moves,
        comes,
        promotes,
        price,
        order,
    };
    search.grows(Wall {
        need: 0,
        done: 0,
        came: 0,
        served: 0,
        pawns,
        at,
        pieces: counts,
        left: moves,
        wasted: 0,
        limit,
        walled: 0,
        entries: [0; MOST],
        comers: 0,
    })
}

/// What each square takes at least to be filled, in moves and in wasted ones:
/// the squares that take more than none, than one, and than two.
#[derive(Clone, Copy)]
struct Price {
    moves: [u64; 3],
    waste: [u64; 3],
}

impl Price {
    /// The same where these squares can be filled for none, one, or two as well.
    #[inline(always)]
    fn or(&self, moves: [u64; 3], waste: [u64; 3]) -> Self {
        let less = |more: [u64; 3], [none, one, two]: [u64; 3]| {
            [
                more[0] & !none,
                more[1] & !(none | one),
                more[2] & !(none | one | two),
            ]
        };
        Self {
            moves: less(self.moves, moves),
            waste: less(self.waste, waste),
        }
    }

    /// What all of these squares take.
    #[inline(always)]
    fn of(&self, squares: u64) -> (i32, i32) {
        let sum = |more: &[u64; 3]| -> i32 {
            more.iter()
                .map(|set| (set & squares).count_ones() as i32)
                .sum()
        };
        (sum(&self.moves), sum(&self.waste))
    }
}

/// What a wall can be built of.
struct Search<'a> {
    men: &'a Men,
    least: i32,
    idle: i32,
    moves: i32,
    /// Where a piece of each kind may come in one move, and in more.
    comes: [[u64; KINDS]; 2],
    /// How soon a pawn can become a piece.
    promotes: i32,
    price: Price,
    /// Kinds with few squares first.
    order: [usize; KINDS],
}

/// A wall as far as it is built.
#[derive(Clone, Copy)]
struct Wall {
    /// The squares that are still to be filled. One with a pawn on it is, while
    /// the pawn stays there.
    need: u64,
    /// The squares of pieces that are walled in, and those that a pawn came to.
    done: u64,
    /// Those of them that a move filled.
    came: u64,
    /// The squares of pawns that are served.
    served: u64,
    /// The pawns that stay where they are.
    pawns: u64,
    /// Where pieces of each kind may still be walled in, and how many there are.
    at: [u64; KINDS],
    pieces: [i32; KINDS],
    left: i32,
    wasted: i32,
    /// The most that may be wasted, whatever else is walled in.
    limit: i32,
    walled: i32,
    /// The squares by which each piece came. One of them is filled later.
    entries: [u64; MOST],
    comers: usize,
}

impl Search<'_> {
    /// How many more pieces may be walled in at most.
    #[inline(always)]
    fn room(&self, wall: &Wall) -> i32 {
        let free = |kind: usize| (wall.at[kind] & !wall.done).count_ones() as i32;
        let pieces = (0..KINDS).map(|kind| wall.pieces[kind].min(free(kind)));
        pieces.sum::<i32>() + wall.left / self.promotes
    }

    /// Whether the wall can be finished, with more pieces walled in or not.
    fn finishes(&self, mut wall: Wall) -> bool {
        let room = self.room(&wall);
        wall.limit = self.moves.min(self.idle + wall.walled + room);
        let (moves, waste) = self.price.of(wall.need);
        if wall.walled + room < self.least || moves > wall.left || wall.wasted + waste > wall.limit
        {
            return false;
        }
        let standing = self.men.others() & !wall.done;
        let empty = wall.need & !(wall.pawns | standing);
        if empty != 0 {
            return self.fills(empty.isolate_lowest_one(), &wall);
        }
        let held = wall.need & standing;
        if held != 0 {
            let square = held.isolate_lowest_one();
            let kind = (0..KINDS).find(|&kind| self.men.kinds[kind] & square != 0);
            return kind.is_some_and(|kind| self.stays(kind, square, &wall))
                || self.fills(square, &wall);
        }
        let entries = wall.entries[..wall.comers].iter();
        let entries = entries.filter(|&squares| squares & wall.came == 0);
        let entries = entries.fold(0, |all, squares| all | squares);
        if entries != 0 {
            return each(entries & wall.need).any(|square| self.fills(square, &wall));
        }
        wall.walled >= self.least && wall.wasted <= self.moves.min(self.idle + wall.walled)
            || room > 0 && self.grows(wall)
    }

    /// Whether the wall can be finished with one more piece or more.
    fn grows(&self, mut wall: Wall) -> bool {
        for kind in self.order {
            for square in each(wall.at[kind] & !wall.done) {
                if self.stays(kind, square, &wall) || self.comes(kind, square, &wall) {
                    return true;
                }
                // None of this kind is walled in here.
                wall.at[kind] ^= square;
            }
        }
        false
    }

    /// The wall with a piece of this kind walled in here as well, after so many
    /// moves, some of them wasted, unless there are too few for the squares
    /// beside it.
    #[inline(always)]
    fn with(&self, kind: usize, square: u64, moves: i32, waste: i32, wall: &Wall) -> Option<Wall> {
        let done = wall.done | square;
        let need = (wall.need | around(kind, square)) & !done;
        let (left, wasted) = (wall.left - moves, wall.wasted + waste);
        let (moves, waste) = self.price.of(need);
        (moves <= left && wasted + waste <= wall.limit).then(|| Wall {
            need,
            done,
            left,
            wasted,
            walled: wall.walled + 1,
            ..*wall
        })
    }

    /// Whether it can be finished with the piece that is here walled in.
    fn stays(&self, kind: usize, square: u64, wall: &Wall) -> bool {
        if self.men.kinds[kind] & wall.at[kind] & square == 0 || wall.pieces[kind] == 0 {
            return false;
        }
        self.with(kind, square, 0, 0, wall).is_some_and(|mut wall| {
            wall.pieces[kind] -= 1;
            self.finishes(wall)
        })
    }

    /// Whether it can be finished with a piece of this kind that comes here and
    /// is walled in.
    fn comes(&self, kind: usize, square: u64, wall: &Wall) -> bool {
        let men = self.men;
        for n in 1..=2 {
            if self.comes[n as usize - 1][kind] & square == 0 || wall.pieces[kind] == 0 {
                continue;
            }
            // Its last move may serve the pawn behind it. One that comes there as
            // well has its own last move for that.
            let served = square >> 8 & men.open & !wall.served;
            let waste = n - i32::from(served != 0);
            let next = self.with(kind, square, n, waste, wall).map(|mut next| {
                next.served |= served;
                next.pieces[kind] -= 1;
                let by = if n == 1 {
                    men.entries(kind, square)
                } else {
                    around(kind, square)
                };
                next.came_by(square, by)
            });
            if next.is_some_and(|next| self.finishes(next)) {
                return true;
            }
        }
        if self.promotes > wall.left {
            return false;
        }
        // What a pawn becomes stays on the last rank, or goes on to anywhere. Its
        // moves as a pawn serve none.
        square & LAST != 0
            && self.walks(square, wall.pawns, wall.left, |pawn, n| {
                self.with(kind, square, n, n, wall).is_some_and(|mut next| {
                    next.pawns ^= pawn;
                    next.came |= square;
                    self.finishes(next)
                })
            })
            || (self.with(kind, square, self.promotes + 1, self.promotes, wall))
                .is_some_and(|next| self.finishes(next.came_by(square, around(kind, square))))
    }

    /// Whether it can be finished with this square filled by a move.
    fn fills(&self, square: u64, wall: &Wall) -> bool {
        let men = self.men;
        // As many moves as the other squares leave.
        let need = wall.need & !square;
        let (moves, waste) = self.price.of(need);
        let most = (wall.left - moves).min(wall.limit - wall.wasted - waste + 1);
        square & LAST == 0
            && self.walks(square, wall.pawns, most, |pawn, n| {
                // An open pawn's last move may serve it.
                let served = pawn & men.open != 0 && square & wall.served == 0;
                self.finishes(Wall {
                    need,
                    done: wall.done | square,
                    came: wall.came | square,
                    served: wall.served | if served { square } else { 0 },
                    pawns: wall.pawns ^ pawn,
                    left: wall.left - n,
                    wasted: wall.wasted + n - i32::from(served),
                    ..*wall
                })
            })
            || (0..KINDS).any(|kind| wall.at[kind] & square != 0 && self.comes(kind, square, wall))
    }

    /// Whether this holds of any of these pawns that can come here within so
    /// many moves, and of how many it takes.
    #[inline(always)]
    fn walks(&self, square: u64, pawns: u64, most: i32, holds: impl Fn(u64, i32) -> bool) -> bool {
        let mut seen = square;
        for n in 1..=most {
            let from = pawns_before(seen, self.men.takes) & !seen;
            if each(from & pawns).any(|pawn| holds(pawn, n)) {
                return true;
            }
            seen |= from;
        }
        false
    }
}

impl Wall {
    /// The same after a piece came to this square by one of those.
    #[inline(always)]
    fn came_by(mut self, square: u64, entries: u64) -> Self {
        self.came |= square;
        self.entries[self.comers] = entries;
        self.comers += 1;
        self
    }
}

/// The squares that have one of `held` beside them, one way after the other.
#[inline(always)]
const fn ways(kind: usize, held: u64) -> [u64; 8] {
    const AB: u64 = A | A << 1;
    const GH: u64 = H | H >> 1;
    let b = held;
    let [n, s, e, w] = [b << 8, b >> 8, (b << 1) & !A, (b >> 1) & !H];
    let [ne, nw, se, sw] = [(b << 9) & !A, (b << 7) & !H, (b >> 7) & !A, (b >> 9) & !H];
    match kind {
        KNIGHT => [
            (b << 17) & !A,
            (b << 15) & !H,
            (b >> 15) & !A,
            (b >> 17) & !H,
            (b << 10) & !AB,
            (b << 6) & !GH,
            (b >> 6) & !AB,
            (b >> 10) & !GH,
        ],
        BISHOP => [ne, nw, se, sw, 0, 0, 0, 0],
        ROOK => [n, s, e, w, 0, 0, 0, 0],
        _ => [n, s, e, w, ne, nw, se, sw],
    }
}

/// The squares beside these, for a piece of this kind.
#[inline(always)]
const fn beside(kind: usize, held: u64) -> u64 {
    let [a, b, c, d, e, f, g, h] = ways(kind, held);
    a | b | c | d | e | f | g | h
}

/// The squares beside each one.
static BESIDE: [[u64; 64]; KINDS] = {
    let mut all = [[0; 64]; KINDS];
    let mut n = 0;
    while n < KINDS * 64 {
        all[n / 64][n % 64] = beside(n / 64, 1 << (n % 64));
        n += 1;
    }
    all
};

#[inline(always)]
fn around(kind: usize, square: u64) -> u64 {
    BESIDE[kind][square.trailing_zeros() as usize & 63]
}

/// The squares with more than none of `held` beside them, than one, and so on.
#[inline(always)]
fn beside_by_count(kind: usize, held: u64) -> [u64; MOST + 1] {
    let mut more = [0; MOST + 1];
    for way in ways(kind, held) {
        for n in (1..more.len()).rev() {
            more[n] |= more[n - 1] & way;
        }
        more[0] |= way;
    }
    more
}

/// Where pawns that stand on these squares may have come after so many moves.
#[inline(always)]
fn reach(from: u64, moves: u32, takes: bool) -> u64 {
    (0..moves).fold(from, |at, _| {
        let aside = (at << 9) & !A | (at << 7) & !H;
        at | at << 8 | (at & SECOND) << 16 | if takes { aside } else { 0 }
    })
}

/// Where pawns that come to these squares in one move may stand.
#[inline(always)]
fn pawns_before(to: u64, takes: bool) -> u64 {
    let aside = (to & !A) >> 9 | (to & !H) >> 7;
    to >> 8 | (to & 0xFF00_0000) >> 16 | if takes { aside } else { 0 }
}

/// Each square of a set, as a set of its own.
#[inline(always)]
fn each(mut squares: u64) -> impl Iterator<Item = u64> {
    std::iter::from_fn(move || {
        let one = squares.isolate_lowest_one();
        squares ^= one;
        (one != 0).then_some(one)
    })
}

#[inline(always)]
fn union(sets: &[u64; KINDS]) -> u64 {
    sets.iter().fold(0, |all, set| all | set)
}

#[cfg(test)]
mod tests {
    use super::{MOST, Men, may_wall_in};
    use shakmaty::{Bitboard, Board, Color};

    fn men(board: &str) -> Men {
        let board: Board = Board::from_ascii_board_fen(board.as_bytes()).unwrap();
        let of = |set: Bitboard| (set & board.by_color(Color::White)).0;
        let (pawns, occupied) = (of(board.pawns()), board.occupied().0);
        let royals = board.kings() | board.queens();
        Men {
            pawns,
            open: pawns & !(occupied >> 8),
            kinds: [board.knights(), board.bishops(), board.rooks(), royals].map(of),
            queens: of(board.queens()),
            takes: true,
            occupied,
        }
    }

    /// A piece is walled in once each square beside it is held, by pawns that
    /// come there too, by pieces that are walled in themselves, and by what a
    /// pawn becomes.
    #[test]
    fn each_square_beside_a_piece_has_to_be_held() {
        for (board, least) in [
            ("8/8/8/8/8/8/1P6/B7", Some(0)),
            ("8/8/8/8/8/8/P7/B7", None),
            ("8/8/8/8/8/8/1PP5/N7", Some(1)),
            // The knight goes first, and leaves the square to the pawn.
            ("8/8/8/8/8/1N6/1PP5/8", Some(2)),
            ("8/8/8/8/8/8/PP1P4/KRB5", Some(0)),
            // The bishop comes to a3 by b4, and then the a-pawn by b3 to b4.
            ("8/8/8/8/8/8/PP6/KRB5", Some(4)),
            ("R7/PPP5/8/8/8/8/8/8", Some(1)),
            ("8/PP6/8/8/8/8/8/8", Some(1)),
        ] {
            let (men, most) = (men(board), MOST as u32);
            let soonest = (0..=most).find(|&left| may_wall_in(&men, left, 1, most as i32));
            assert_eq!(soonest, least, "{board}");
        }
    }

    /// The moves that it takes serve a pawn that is open now if they are the
    /// pawn's last or come ahead of it. Any other is wasted.
    #[test]
    fn a_wall_takes_moves_that_serve_no_pawn() {
        for (board, left, wasted) in [
            ("8/8/8/8/8/8/1PP5/N7", 1, 0),
            ("8/8/8/8/8/1n6/1PP5/N7", 1, 1),
            ("8/8/8/8/B7/1PP5/8/8", 2, 1),
            ("5B2/8/8/8/8/2P5/1P6/8", 2, 1),
            ("5B2/8/8/8/8/2P5/PP6/8", 2, 0),
            ("8/PP6/8/8/8/8/8/8", 1, 1),
        ] {
            let men = men(board);
            // One may be wasted for the piece that is walled in, and `idle` more.
            let may = |wasted: i32| may_wall_in(&men, left, 1, wasted - 1);
            assert!(may(wasted) && !may(wasted - 1), "{board}");
        }
    }
}
