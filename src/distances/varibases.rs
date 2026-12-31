// This file is under the MIT license, unlike the rest of varibases, so that any
// engine can take it over.
//
// Copyright (c) 2026 aiorla
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Reads a table of varibases, which tells in how many moves a side wins an
//! endgame, only who wins, or how soon the winner can begin the 50-move rule's
//! count anew.
//!
//! This file needs the standard library alone and knows no game's rules, so
//! that an engine can take it over as it is. The engine maps a table's file and
//! hands over its bytes, once to open it (`Table::open`) and then for each
//! lookup (`Side::get`), which tells what to read ahead from the disk. Which
//! positions a table tells, and what follows for the others, depends on the
//! game. The format is described in varibases' `docs/FORMAT.md`.

use std::cmp::Ordering;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// The version of the format.
pub const VERSION: &str = "1";
/// The most pieces of an ending.
pub const MOST_PIECES: usize = 6;
/// So many positions, one after the other, are a part of a table, packed by
/// itself.
pub const PART: usize = 1 << 26;

/// How many pieces each side has of each kind: pawns, knights, bishops, rooks,
/// queens and kings.
pub type Counts = [[u8; 6]; 2];

/// The kind of pawns.
pub const PAWN: usize = 0;
const LETTERS: [u8; 6] = *b"PNBRQK";

/// What a table tells of its positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    /// The distance to a win: see `Dtw`.
    Dtw,
    /// Win, draw or loss: see `Wdl`.
    Wdl,
    /// How soon the 50-move rule's count begins anew: see `Table::dtz`.
    Dtz,
}

impl Kind {
    pub const ALL: [Kind; 3] = [Kind::Dtw, Kind::Wdl, Kind::Dtz];

    /// Its word in a table and in the name of the file.
    pub fn word(self) -> &'static str {
        match self {
            Kind::Dtw => "dtw",
            Kind::Wdl => "wdl",
            Kind::Dtz => "dtz",
        }
    }
}

/// What a `dtw` table says of a position, for the side to move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtw {
    /// It wins, in so many moves of its own.
    Win(u32),
    Draw,
    /// It loses. The other side wins in so many moves of its own.
    Loss(u32),
}

impl Dtw {
    /// What a value of the table stands for.
    #[inline]
    pub fn of(value: u16) -> Dtw {
        let moves = u32::from(value.wrapping_sub(1) / 2);
        match value {
            0 => Dtw::Draw,
            _ if value % 2 == 1 => Dtw::Win(moves),
            _ => Dtw::Loss(moves),
        }
    }
}

/// What a `wdl` table says of a position, for the side to move, the better the
/// greater. It goes by the 50-move rule, whose count begins at the position. The
/// rule makes a draw of a blessed loss and of a cursed win.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Wdl {
    Loss,
    BlessedLoss,
    Draw,
    CursedWin,
    Win,
}

impl Wdl {
    /// What a value of the table stands for.
    #[inline]
    pub fn of(value: u16) -> Wdl {
        match value {
            0 => Wdl::Draw,
            1 => Wdl::Win,
            2 => Wdl::Loss,
            3 => Wdl::CursedWin,
            _ => Wdl::BlessedLoss,
        }
    }
}

/// The name of an ending, such as `KRPvK`.
pub fn name(counts: &Counts) -> String {
    let side = |counts: &[u8; 6]| -> String {
        let kinds = LETTERS.iter().zip(counts).rev();
        kinds
            .flat_map(|(&letter, &count)| (0..count).map(move |_| char::from(letter)))
            .collect()
    };
    format!("{}v{}", side(&counts[0]), side(&counts[1]))
}

/// The pieces of an ending from its name, the sides in the order given.
pub fn counts(name: &str) -> Option<Counts> {
    let mut counts = [[0; 6]; 2];
    let (first, second) = name.split_once('v')?;
    if first.len() + second.len() > MOST_PIECES || first.is_empty() || second.is_empty() {
        return None;
    }
    for (counts, side) in counts.iter_mut().zip([first, second]) {
        for piece in side.bytes() {
            counts[LETTERS.iter().position(|&letter| letter == piece)?] += 1;
        }
    }
    Some(counts)
}

/// The name of a table's file, such as `KRPvK.antichess.dtw.vbt`.
pub fn file_name(game: &str, counts: &Counts, kind: Kind) -> String {
    format!("{}.{game}.{}.vbt", name(counts), kind.word())
}

/// How an ending's first side compares with the second. A table has the greater
/// one first: the one with more pieces, or among as many the greater ones.
pub fn compare(counts: &Counts) -> Ordering {
    let [first, second] = counts.map(|mut kinds| {
        kinds.reverse();
        (kinds.iter().sum::<u8>(), kinds)
    });
    first.cmp(&second)
}

/// The ending as a table has it, the side to move there, and whether that swaps
/// the sides. Where both have the same pieces, the side to move is the first.
pub fn upright(counts: &Counts, to_move: usize) -> (Counts, usize, bool) {
    let swap = match compare(counts) {
        Ordering::Less => true,
        Ordering::Equal => to_move == 1,
        Ordering::Greater => false,
    };
    let [first, second] = *counts;
    let upright = if swap { [second, first] } else { *counts };
    (upright, to_move ^ usize::from(swap), swap)
}

/// The most pieces of one kind and side, as the other side has one too.
const MOST_ALIKE: usize = MOST_PIECES - 1;

/// `CHOOSE[k][n]`: in how many ways `k` of `n` squares can be chosen.
const CHOOSE: [[u32; 65]; MOST_ALIKE + 1] = {
    let mut all = [[0; 65]; MOST_ALIKE + 1];
    all[0] = [1; 65];
    let mut k = 1;
    while k <= MOST_ALIKE {
        let mut n = 1;
        while n <= 64 {
            all[k][n] = all[k][n - 1] + all[k - 1][n - 1];
            n += 1;
        }
        k += 1;
    }
    all
};

/// The symmetry that turns the board over, ranks and all.
pub const OVER: usize = 2;

/// Where each symmetry takes each square: its first bit mirrors the files, its
/// second the ranks, and its third then makes files of ranks.
pub const TURNED: [[u8; 64]; 8] = {
    let mut all = [[0; 64]; 8];
    let mut at = 0;
    while at < 8 * 64 {
        let (symmetry, square) = (at / 64, at % 64);
        let file = if symmetry & 1 != 0 { 7 } else { 0 } ^ (square % 8);
        let rank = if symmetry & 2 != 0 { 7 } else { 0 } ^ (square / 8);
        all[symmetry][square] = if symmetry & 4 != 0 {
            8 * file + rank
        } else {
            8 * rank + file
        } as u8;
        at += 1;
    }
    all
};

/// The squares of a set, a bit for each with a1 the lowest and b1 the next.
#[inline]
fn squares(mut set: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let square = set.trailing_zeros() as usize;
        set &= set.wrapping_sub(1);
        (square < 64).then_some(square)
    })
}

/// The squares that a symmetry takes a set to.
#[inline]
pub fn turn(symmetry: usize, set: u64) -> u64 {
    let turned = &TURNED[symmetry];
    squares(set).fold(0, |all, square| all | 1 << turned[square])
}

/// The pieces of one side and kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    pub side: u8,
    pub kind: u8,
    pub count: u8,
}

impl Group {
    /// Every group of an ending.
    pub fn all(counts: &Counts) -> Vec<Group> {
        let mut all = Vec::new();
        for side in 0..2 {
            for kind in 0..6 {
                let count = counts[usize::from(side)][usize::from(kind)];
                if count > 0 {
                    all.push(Group { side, kind, count });
                }
            }
        }
        all
    }

    /// Its letter, a capital one for the first side.
    pub fn letter(self) -> u8 {
        let letter = LETTERS[usize::from(self.kind)];
        if self.side == 0 {
            letter
        } else {
            letter.to_ascii_lowercase()
        }
    }

    pub fn is_pawns(self) -> bool {
        usize::from(self.kind) == PAWN
    }

    /// The squares that its pieces may stand on, in their natural order: a
    /// pawn's lie between the first rank and the last.
    pub fn board(self) -> std::ops::Range<u8> {
        if self.is_pawns() { 8..56 } else { 0..64 }
    }

    /// In how many ways its pieces may stand.
    pub fn ways(self) -> usize {
        CHOOSE[usize::from(self.count)][self.board().len()] as usize
    }

    /// The number of the way that its pieces stand in, from 0. The set has the
    /// places of their squares, in the natural order or another.
    #[inline]
    pub fn way(self, places: u64) -> usize {
        let each = squares(places).zip(&CHOOSE[1..]);
        each.map(|(place, choose)| choose[place] as usize).sum()
    }

    /// The places for each way, in order.
    pub fn sets(self) -> Vec<u64> {
        let mut all = vec![0];
        for choose in &CHOOSE[..usize::from(self.count)] {
            let last = 0..self.board().len();
            all = last
                .flat_map(|last| {
                    all[..choose[last] as usize]
                        .iter()
                        .map(move |set| set | 1 << last)
                })
                .collect();
        }
        all
    }
}

/// The ways that a table's first group stands in. Of those that the symmetries
/// make of each other, the first stands for all.
pub struct Leaders {
    /// By way, the number of the one that stands for it, and the symmetries
    /// that take it there, a bit each.
    pub to: Vec<(u32, u8)>,
    /// Those that stand for others, in order.
    pub kept: Vec<u32>,
}

impl Leaders {
    fn new(group: Group) -> Leaders {
        let first = group.board().start;
        // Pawns only allow the mirror image.
        let symmetries = if group.is_pawns() { 2 } else { 8 };
        let (mut to, mut kept) = (Vec::with_capacity(group.ways()), Vec::new());
        for (way, set) in group.sets().into_iter().enumerate() {
            let images: [usize; 8] = std::array::from_fn(|symmetry| {
                if symmetry < symmetries {
                    group.way(turn(symmetry, set << first) >> first)
                } else {
                    usize::MAX
                }
            });
            let least = images.into_iter().min().expect("the way itself");
            if least == way {
                to.push((kept.len() as u32, 0));
                kept.push(way as u32);
            } else {
                to.push(to[least]);
            }
            to[way].1 = (0..8).fold(0, |all, i| all | u8::from(images[i] == least) << i);
        }
        Leaders { to, kept }
    }

    /// Those of a group, worked out when they are first asked for.
    pub fn of(group: Group) -> &'static Leaders {
        static ALL: [[OnceLock<Leaders>; MOST_ALIKE]; 2] =
            [const { [const { OnceLock::new() }; MOST_ALIKE] }; 2];
        let all = &ALL[usize::from(group.is_pawns())];
        all[usize::from(group.count) - 1].get_or_init(|| Leaders::new(group))
    }
}

/// By square, its place in an order of a group's squares.
pub type Places = [u8; 64];

/// A group in a table's order.
#[derive(Clone, Copy)]
pub struct Placed {
    pub places: Places,
    pub ways: u32,
    pub group: Group,
}

impl Placed {
    /// The number of the way that its pieces stand in, by these places of its
    /// squares, once a symmetry has turned them.
    #[inline(always)]
    pub fn way_by(&self, places: &Places, symmetry: usize, set: u64) -> usize {
        let turned = &TURNED[symmetry];
        let place = |square: usize| places[usize::from(turned[square]) & 63];
        if self.group.count == 1 {
            return place(set.trailing_zeros() as usize & 63).into();
        }
        let places = squares(set).fold(0, |all, square| all | 1 << place(square));
        self.group.way(places)
    }
}

/// The places of squares that are given in their order. None if they aren't
/// those of the group.
fn places(group: Group, order: &[u8]) -> Option<Places> {
    let mut sorted = order.to_vec();
    sorted.sort_unstable();
    let mut places = [0; 64];
    for (at, &square) in order.iter().enumerate() {
        *places.get_mut(usize::from(square))? = at as u8;
    }
    sorted.into_iter().eq(group.board()).then_some(places)
}

/// What the order of a table's last group depends on.
#[derive(Clone)]
pub struct Near {
    /// The place in the order of another group, a single piece.
    pub to: usize,
    /// By that piece's square, the places of the last group's.
    pub places: Box<[Places; 64]>,
}

impl Near {
    /// The places once a symmetry has turned the other piece.
    #[inline(always)]
    pub fn places(&self, symmetry: usize, set: u64) -> &Places {
        let square = set.trailing_zeros() as usize & 63;
        &self.places[usize::from(TURNED[symmetry][square]) & 63]
    }
}

/// The order that a table's positions stand in.
#[derive(Clone)]
pub struct Order {
    all: [Placed; MOST_PIECES],
    count: usize,
    /// None if the last group has the same order everywhere.
    pub near: Option<Near>,
    pub leaders: &'static Leaders,
    /// How many positions there are for each way of the first group.
    pub rest: usize,
}

impl Order {
    /// The groups in their order, each with that of its squares. The first has
    /// the natural one. With a group for the last to be `near`, that has one for
    /// each of its squares, one after the other. None if this is no order of an
    /// ending, or if it has more positions than this machine can count.
    pub fn new(groups: &[(Group, Vec<u8>)], near: Option<usize>) -> Option<Order> {
        let &(first, ref natural) = groups.first()?;
        let mut all = Vec::new();
        for (group, order) in groups {
            if group.is_pawns() && !first.is_pawns() {
                return None;
            }
            all.push(Placed {
                places: places(*group, order.get(..group.board().len())?)?,
                ways: group.ways() as u32,
                group: *group,
            });
        }
        if !natural.is_sorted() || all.len() > MOST_PIECES {
            return None;
        }
        let near = match near {
            None => None,
            Some(to) => {
                let (last, orders) = groups.last()?;
                let other = groups[..groups.len() - 1].get(to)?.0;
                let mut near = Near {
                    to,
                    places: Box::new([[0; 64]; 64]),
                };
                if other.count != 1 {
                    return None;
                }
                let mut orders = orders.chunks(last.board().len());
                for square in other.board() {
                    near.places[usize::from(square)] = places(*last, orders.next()?)?;
                }
                Some(near)
            }
        };
        let leaders = Leaders::of(first);
        let each = all[1..].iter().map(|own| own.ways as usize);
        let rest = each.clone().try_fold(1, usize::checked_mul)?;
        rest.checked_mul(leaders.kept.len())?;
        Some(Order {
            all: std::array::from_fn(|i| all[i.min(all.len() - 1)]),
            count: all.len(),
            near,
            leaders,
            rest,
        })
    }

    #[inline]
    pub fn groups(&self) -> &[Placed] {
        &self.all[..self.count]
    }

    /// How many positions it numbers. Some have two pieces on one square, or
    /// have the same number as another once a symmetry turns them.
    pub fn positions(&self) -> usize {
        self.leaders.kept.len() * self.rest
    }

    /// The places of a group's squares, once a symmetry has turned the piece that
    /// its order may depend on. `set` gives the squares of each group.
    #[inline(always)]
    pub fn places(&self, i: usize, symmetry: usize, set: impl Fn(usize) -> u64) -> &Places {
        match &self.near {
            Some(near) if i + 1 == self.count => near.places(symmetry, set(near.to)),
            _ => &self.all[i].places,
        }
    }

    /// The number of the way that a group stands in, once a symmetry has turned
    /// all of them.
    #[inline(always)]
    pub fn way(&self, i: usize, symmetry: usize, set: impl Fn(usize) -> u64) -> usize {
        let places = self.places(i, symmetry, &set);
        self.all[i].way_by(places, symmetry, set(i))
    }

    /// The number of a position. `set` gives the squares of a side's pieces of
    /// a kind, a bit each. `swapped`: the table's first side is Black.
    #[inline]
    pub fn number(&self, swapped: bool, set: impl Fn(usize, usize) -> u64) -> usize {
        let of = |i: usize| {
            let group = self.all[i].group;
            set(group.side.into(), group.kind.into())
        };
        let over = if swapped { OVER } else { 0 };
        let (leader, mut symmetries) = self.leaders.to[self.way(0, over, of)];
        // Where several symmetries lead to the same way of the first group, the
        // least number counts.
        let mut least = usize::MAX;
        while symmetries != 0 {
            let symmetry = symmetries.trailing_zeros() as usize ^ over;
            symmetries &= symmetries - 1;
            let number = (1..self.count).fold(0, |number, i| {
                number * self.all[i].ways as usize + self.way(i, symmetry, of)
            });
            least = least.min(number);
        }
        leader as usize * self.rest + least
    }
}

/// The bits of a position within its span, from whose first code the index
/// counts.
pub const SPAN: u32 = 20;
/// The most symbols of a part, whose numbers take 12 bits. One more is none.
pub const MOST_SYMBOLS: usize = 4095;
pub const NONE: u32 = MOST_SYMBOLS as u32;
/// The most values that a symbol covers.
pub const MOST_COVERED: usize = 4096;
/// The most bytes to read ahead at once. Linux may cut a request for more than
/// 128 KB.
pub const MOST_AHEAD: usize = 64 << 10;

/// Where the pieces of a part begin in the file.
pub struct Part {
    /// How many bits of a position its entry of the index leaves out.
    index_bits: u32,
    /// Its last position.
    pub last: usize,
    spans: usize,
    index: usize,
    covers: usize,
    rules: usize,
    codes: usize,
    end: usize,
    /// Whether a lookup has come here yet.
    reached: AtomicBool,
}

/// `N` bytes of a file. Past its end, where only a damaged one leads, all are 0.
#[inline(always)]
fn bytes_at<const N: usize>(bytes: &[u8], at: usize) -> [u8; N] {
    let found = bytes.get(at..).and_then(|bytes| bytes.first_chunk());
    found.copied().unwrap_or([0; N])
}

#[inline(always)]
fn number_at(bytes: &[u8], at: usize) -> usize {
    u32::from_le_bytes(bytes_at(bytes, at)) as usize
}

impl Part {
    /// A part that begins at `start` and has `count` codes.
    fn new(start: usize, positions: usize, count: usize, symbols: usize, index_bits: u32) -> Part {
        let index = start + 4 * positions.div_ceil(1 << SPAN);
        let covers = index + 4 * positions.div_ceil(1 << index_bits);
        let rules = covers + 2 * symbols;
        let codes = rules + 5 * symbols;
        Part {
            index_bits,
            last: positions - 1,
            spans: start,
            index,
            covers,
            rules,
            codes,
            end: codes + (3 * count).div_ceil(2),
            reached: AtomicBool::new(false),
        }
    }

    /// The bytes to read ahead: the part's beginning if that holds all symbols, or
    /// else the symbols alone. Each lookup goes back and forth in these.
    #[cold]
    fn ahead(&self) -> Range<usize> {
        let most = self.spans + MOST_AHEAD;
        if self.codes <= most {
            self.spans..self.end.min(most)
        } else {
            self.covers..self.codes
        }
    }

    /// The symbol that a code is.
    #[inline(always)]
    pub fn symbol(&self, bytes: &[u8], at: usize) -> usize {
        let two = u16::from_le_bytes(bytes_at(bytes, self.codes + at.wrapping_mul(3) / 2));
        usize::from(two >> (4 * (at % 2)) & 4095)
    }

    /// How many values a symbol covers, less one.
    #[inline(always)]
    pub fn covers(&self, bytes: &[u8], symbol: usize) -> isize {
        u16::from_le_bytes(bytes_at(bytes, self.covers + 2 * symbol)) as isize
    }

    /// The two symbols that make one, and how many values the first covers,
    /// less one. Or the value that it stands for, however often, and `NONE`.
    #[inline(always)]
    pub fn rule(&self, bytes: &[u8], symbol: usize) -> (u32, u32, isize) {
        let rule = u64::from_le_bytes(bytes_at(bytes, self.rules + 5 * symbol));
        let twelve = |from: u32| (rule >> from) as u32 & 4095;
        (twelve(0), twelve(12), twelve(24) as isize)
    }

    /// The value of a position.
    #[inline]
    fn get(&self, bytes: &[u8], position: usize) -> u16 {
        // The index tells the code of the position in the middle of a range,
        // and how many of the code's values come before that one.
        let range = position >> self.index_bits;
        let middle = (range << self.index_bits | 1 << self.index_bits >> 1).min(self.last);
        let entry = number_at(bytes, self.index + 4 * range);
        let span = number_at(bytes, self.spans + 4 * (position >> SPAN));
        let mut at = span.wrapping_add(entry & ((1 << SPAN) - 1));
        // How far on the position is from the code's first value.
        let mut left = (entry >> SPAN) as isize + position as isize - middle as isize;
        while left < 0 {
            at = at.wrapping_sub(1);
            left += self.covers(bytes, self.symbol(bytes, at)) + 1;
        }
        let mut symbol = loop {
            let symbol = self.symbol(bytes, at);
            let covers = self.covers(bytes, symbol);
            if left <= covers {
                break symbol;
            }
            left -= covers + 1;
            at = at.wrapping_add(1);
        };
        // No symbol takes more steps than it covers values, so that this ends
        // in a damaged file too.
        for _ in 0..MOST_COVERED {
            let (one, two, covers) = self.rule(bytes, symbol);
            if two == NONE {
                return one as u16;
            }
            let second = left > covers;
            symbol = if second { two } else { one } as usize;
            left -= if second { covers + 1 } else { 0 };
        }
        0
    }
}

/// A table's positions with one side to move.
pub struct Side {
    pub order: Order,
    pub parts: Vec<Part>,
}

impl Side {
    /// The value of a position in the file that these bytes are: see
    /// `Order::number`, and `Dtw::of`, `Wdl::of` or `Table::dtz` by the table's kind.
    ///
    /// The first lookup in each part tells `ahead` which bytes of the file to read
    /// ahead. An engine that maps its files can ask the system for these by `madvise`
    /// with `MADV_WILLNEED`. Without that, a lookup from the disk waits for one page
    /// after another.
    #[inline]
    pub fn get(
        &self,
        bytes: &[u8],
        swapped: bool,
        set: impl Fn(usize, usize) -> u64,
        ahead: impl FnOnce(Range<usize>),
    ) -> u16 {
        let number = self.order.number(swapped, set);
        let part = &self.parts[number / PART];
        if !part.reached.load(Relaxed) {
            part.reached.store(true, Relaxed);
            ahead(part.ahead());
        }
        part.get(bytes, number % PART)
    }
}

/// The table of an ending, without the bytes of its file.
pub struct Table {
    pub game: String,
    pub counts: Counts,
    pub kind: Kind,
    /// By the side to move. Where both sides have the same pieces, the one to
    /// move is the first, and there is no other. In a `dtz` table they are those
    /// that `Table::dtz` finds.
    pub sides: Vec<Side>,
    /// Which ones a `dtz` table has, a bit for each: from the lowest, the first side to
    /// move and it wins, the same and it loses, and both with the second side to move.
    pub has: u8,
}

/// The bytes at the end of a file, a SHA-256 of all before.
pub const CHECKSUM: usize = 32;
/// Each part begins at a multiple of so many bytes, as the checksum does.
pub const ALIGNED: usize = 64;

impl Table {
    /// Opens a table from the bytes of its file. The error says what is wrong.
    /// This reads only the file's beginning, so that damage further on shows in
    /// wrong values alone.
    pub fn open(bytes: &[u8]) -> Result<Table, String> {
        let line = bytes.iter().take(100).position(|&byte| byte == b'\n');
        let line = line.and_then(|end| std::str::from_utf8(&bytes[..end]).ok());
        let line = line.ok_or("not a table of varibases")?;
        let words: Vec<&str> = line.split(' ').collect();
        let known = match words[..] {
            ["varibases", VERSION, game, ending, word] => {
                let kind = Kind::ALL.into_iter().find(|kind| kind.word() == word);
                kind.map(|kind| (game, ending, kind))
            }
            ["varibases", ..] => None,
            _ => return Err("not a table of varibases".into()),
        };
        let new = || format!("{line:?} is new to this program");
        let (game, ending, kind) = known.ok_or_else(new)?;
        let counts = counts(ending).filter(|counts| compare(counts).is_ge());
        let counts = counts.ok_or_else(|| format!("no ending is {ending}"))?;
        let sides = Table::sides(&counts, kind, bytes, line.len() + 1);
        let (has, sides) = sides.ok_or("the table is damaged")?;
        Ok(Table {
            game: game.into(),
            counts,
            kind,
            sides,
            has,
        })
    }

    /// The positions of a `dtz` table that this side to move wins, or those that it
    /// loses. A value is itself the number of half-moves within which the winner can force
    /// a capture, a pawn's move or the game's end, and win from there. If these and the
    /// 50-move rule's count come to 100 at most, the win stands.
    ///
    /// None if the table doesn't have them. Of a side's wins it has only these or the
    /// other side's losses, as the rest follow from the moves. If it has neither, all do.
    pub fn dtz(&self, to_move: usize, wins: bool) -> Option<&Side> {
        let bit = 1 << (2 * to_move + usize::from(!wins));
        let before = (self.has & (bit - 1)).count_ones();
        (self.has & bit != 0).then(|| &self.sides[before as usize])
    }

    fn sides(counts: &Counts, kind: Kind, bytes: &[u8], mut at: usize) -> Option<(u8, Vec<Side>)> {
        let mut take = |count: usize| {
            let taken = bytes.get(at..at + count);
            at += count;
            taken
        };
        let all = Group::all(counts);
        let named = |name: &[u8]| all.iter().find(|own| own.letter() == name[0]).copied();
        let mut sides = Vec::new();
        let mut end = 0;
        let to_move = if counts[0] == counts[1] { 1 } else { 2 };
        let (has, count) = match kind {
            Kind::Dtz => take(1).map(|has| (has[0], has[0].count_ones()))?,
            _ => (0, to_move),
        };
        // Nobody writes both of the two that tell a side's wins.
        let both: &[u8] = if to_move == 1 {
            &[0b11]
        } else {
            &[0b1001, 0b0110]
        };
        if has >> (2 * to_move) != 0 || both.iter().any(|both| has & both == *both) {
            return None;
        }
        for _ in 0..count {
            let mut groups: Vec<(Group, Vec<u8>)> = Vec::new();
            let mut near = None;
            for i in 0..all.len() {
                let mut group = named(take(1)?)?;
                let listed = |group| groups.iter().position(|&(other, _)| other == group);
                if i + 1 == all.len() {
                    // Before the last group may stand the one that it is near to.
                    near = listed(group);
                    if near.is_some() {
                        group = named(take(1)?)?;
                    }
                }
                if listed(group).is_some() {
                    return None;
                }
                let orders = near.map_or(1, |to: usize| groups[to].0.board().len());
                let order = if groups.is_empty() {
                    group.board().collect()
                } else {
                    take(orders * group.board().len())?.into()
                };
                groups.push((group, order));
            }
            let order = Order::new(&groups, near)?;
            let mut parts = Vec::new();
            for from in (0..order.positions()).step_by(PART) {
                let own = take(16)?;
                let start = usize::try_from(u64::from_le_bytes(bytes_at(own, 0))).ok()?;
                let codes = number_at(own, 8);
                let symbols = usize::from(u16::from_le_bytes(bytes_at(own, 12)));
                let index_bits = u32::from(own[14]);
                let positions = PART.min(order.positions() - from);
                let sound = (1..=MOST_SYMBOLS).contains(&symbols) && index_bits <= SPAN;
                if !sound || codes > positions || start > bytes.len() {
                    return None;
                }
                let part = Part::new(start, positions, codes, symbols, index_bits);
                end = part.end;
                parts.push(part);
                if end > bytes.len() {
                    return None;
                }
            }
            sides.push(Side { order, parts });
        }
        let end = end.max(at).next_multiple_of(ALIGNED);
        (end + CHECKSUM == bytes.len()).then_some((has, sides))
    }
}
