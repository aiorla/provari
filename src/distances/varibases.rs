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
//! endgame, only who wins, how soon the winner can begin the 50-move rule's
//! count anew, or how much longer a win takes where that rule leaves little time.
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
pub const VERSION: &str = "2";
/// The most pieces of an ending.
pub const MOST_PIECES: usize = 6;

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
    /// How much longer a win takes, the less time that rule leaves: see
    /// `Table::dtw50`.
    Dtw50,
}

impl Kind {
    pub const ALL: [Kind; 4] = [Kind::Dtw, Kind::Wdl, Kind::Dtz, Kind::Dtw50];

    /// Its word in a table and in the name of the file.
    pub fn word(self) -> &'static str {
        match self {
            Kind::Dtw => "dtw",
            Kind::Wdl => "wdl",
            Kind::Dtz => "dtz",
            Kind::Dtw50 => "dtw50",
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

    /// In how many moves the side that wins does so.
    #[inline]
    pub fn moves(self) -> u32 {
        match self {
            Dtw::Win(moves) | Dtw::Loss(moves) => moves,
            Dtw::Draw => 0,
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

/// The square of a piece that is alone in a set, once a symmetry has turned it.
#[inline(always)]
fn lowest(symmetry: usize, set: u64) -> usize {
    TURNED[symmetry][set.trailing_zeros() as usize & 63].into()
}

/// The squares of two pieces, the lower one first, once a symmetry has turned them.
#[inline(always)]
fn two(symmetry: usize, set: u64) -> [usize; 2] {
    let turned = &TURNED[symmetry];
    let one = usize::from(turned[set.trailing_zeros() as usize & 63]);
    let two = usize::from(turned[(63 - set.leading_zeros() as usize) & 63]);
    [one.min(two), one.max(two)]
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

    /// The same once a symmetry has turned the board, from the squares of the pieces.
    #[inline(always)]
    pub fn turned_way(self, symmetry: usize, set: u64) -> usize {
        let first = usize::from(self.board().start);
        match self.count {
            1 => lowest(symmetry, set).saturating_sub(first),
            2 => {
                let [low, high] = two(symmetry, set);
                let (low, high) = (low.saturating_sub(first), high.saturating_sub(first));
                low + high * high.saturating_sub(1) / 2
            }
            _ => self.way(turn(symmetry, set) >> first),
        }
    }

    /// The same where the lowest piece makes a row: its square, and before that the way of
    /// the others.
    #[inline(always)]
    pub fn turned_row(self, symmetry: usize, set: u64) -> usize {
        let first = usize::from(self.board().start);
        match self.count {
            1 => lowest(symmetry, set),
            2 => {
                let [low, high] = two(symmetry, set);
                high.saturating_sub(first) * ROW + low
            }
            _ => {
                let set = turn(symmetry, set);
                let others = set & set.wrapping_sub(1);
                self.way(others >> first) * ROW + (set.trailing_zeros() as usize & 63)
            }
        }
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

/// So many positions are a row in all tables but `dtw50`: they only differ in the square of
/// one piece.
pub const ROW: usize = 64;

/// A group in a table's order.
#[derive(Clone, Copy)]
pub struct Placed {
    pub group: Group,
    /// How many numbers there are for it.
    pub ways: u32,
}

/// The order that a table's positions stand in.
#[derive(Clone)]
pub struct Order {
    all: [Placed; MOST_PIECES],
    count: usize,
    /// Whether the last group's lowest piece makes rows.
    rows: bool,
    pub leaders: &'static Leaders,
    /// How many positions there are for each way of the first group.
    pub rest: usize,
}

impl Order {
    /// The groups in their order, the last one with the piece that makes `rows` or as the
    /// others. None if this is no order of an ending, or if it has more positions than this
    /// machine can count.
    pub fn new(groups: &[Group], rows: bool) -> Option<Order> {
        let (&first, others) = groups.split_first()?;
        let &last = others.last()?;
        if others.iter().any(|group| group.is_pawns()) && !first.is_pawns()
            || groups.len() > MOST_PIECES
        {
            return None;
        }
        let mut all = [last; MOST_PIECES].map(|group| Placed {
            group,
            ways: if rows {
                CHOOSE[usize::from(group.count) - 1][group.board().len()] * ROW as u32
            } else {
                group.ways() as u32
            },
        });
        for (own, &group) in all.iter_mut().zip(&groups[..groups.len() - 1]) {
            let ways = group.ways() as u32;
            *own = Placed { group, ways };
        }
        let leaders = Leaders::of(first);
        let each = all[1..groups.len()].iter().map(|own| own.ways as usize);
        let rest = each.clone().try_fold(1, usize::checked_mul)?;
        rest.checked_mul(leaders.kept.len())?;
        Some(Order {
            all,
            count: groups.len(),
            rows,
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

    /// The number of a group's way but the first one's, once a symmetry has turned it.
    #[inline(always)]
    pub fn way(&self, i: usize, symmetry: usize, set: u64) -> usize {
        let group = self.all[i].group;
        if self.rows && i + 1 == self.count {
            group.turned_row(symmetry, set)
        } else {
            group.turned_way(symmetry, set)
        }
    }

    /// The number of a position. `set` gives the squares of a side's pieces of
    /// a kind, a bit each. `swapped`: the table's first side is Black.
    #[inline]
    pub fn number(&self, swapped: bool, set: impl Fn(usize, usize) -> u64) -> usize {
        let of = |group: Group| set(group.side.into(), group.kind.into());
        let over = if swapped { OVER } else { 0 };
        let first = self.all[0].group;
        let (leader, mut symmetries) = self.leaders.to[first.turned_way(over, of(first))];
        // Where several symmetries lead to the same way of the first group, the
        // least number counts.
        let mut least = usize::MAX;
        while symmetries != 0 {
            let symmetry = symmetries.trailing_zeros() as usize ^ over;
            symmetries &= symmetries - 1;
            let number = (1..self.count).fold(0, |number, i| {
                let Placed { group, ways } = self.all[i];
                number * ways as usize + self.way(i, symmetry, of(group))
            });
            least = least.min(number);
        }
        leader as usize * self.rest + least
    }
}

/// The most bytes to read ahead for a side, and the most to ask for at once, as Linux may cut a
/// longer request.
pub const MOST_AHEAD: usize = 4 << 20;
pub const AT_ONCE: usize = 128 << 10;

/// Reads these bytes ahead, or the first ones.
#[cold]
fn read_ahead(bytes: Range<usize>, mut ahead: impl FnMut(Range<usize>)) {
    let end = bytes.end.min(bytes.start.saturating_add(MOST_AHEAD));
    for from in (bytes.start..end).step_by(AT_ONCE) {
        ahead(from..end.min(from + AT_ONCE));
    }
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

/// The values of a table's positions with one side to move, packed. Each row of positions has
/// one of a few thousand patterns, which gives a code for each of its squares, and the
/// position's own bits by that code are the value.
///
/// A few bits at first are hints: if any of them is 1, the row has the first pattern, or the
/// position the code's hinted value. Only without that a string follows. So what is there the
/// most often takes next to nothing.
///
/// No position and no row has a place of its own for its bits. A hash finds seven runs of bits
/// in a block, and what is wanted is their sum without a carry. So a position that the table
/// doesn't tell takes no room.
pub struct Rows {
    /// Which of a row's bits are hints. Without any, its string stands among the hints of the
    /// positions, as a few of these alone would waste room.
    hints: u32,
    /// By how many bits a pattern's string has, less one: the last string that has no more
    /// bits, and what to add to the number that a string's bits are to find the pattern.
    past: [i16; 16],
    from: [u16; 16],
    /// A block has the positions whose numbers only differ in so many of their lowest bits.
    pub shift: u32,
    /// The bits of the number of a code.
    pub cell: u32,
    /// How many patterns there are.
    pub patterns: usize,
    /// Where in the file the pieces begin.
    codes: usize,
    cells: usize,
    index: usize,
    blocks: usize,
    /// Whether a lookup has come here yet.
    reached: AtomicBool,
}

/// A string has so many bits at most.
pub const LONGEST: u32 = 15;
/// The bytes of a code. It has the strings of `SYMBOLS` at most: first the last one of each
/// symbol but one, then the values that they stand for, and at the end the hinted value.
pub const CODE: usize = 128;
pub const SYMBOLS: usize = 33;
const VALUES: usize = 64;
const HINTED: usize = CODE - 2;
/// The bits of a value. This one says that the value comes after the string.
pub const VALUE_BITS: u32 = 12;
pub const OTHER: u16 = (1 << VALUE_BITS) - 1;
/// The pieces of a block begin at multiples of so many bytes.
pub const UNIT: usize = 4;
/// What the index has for a block, from the lowest bit on: which hash it takes, how many units
/// it has for hints, how many for strings, and in the rest the unit where these begin.
pub const TURNS: u32 = 2;
pub const FIRST_BITS: u32 = 12;
pub const SECOND_BITS: u32 = 14;
/// Two runs that follow each other begin up to so many bytes apart.
const STEP: usize = 16;
/// The bytes from the first run on that a position's bits may be in.
const REACH: usize = 6 * STEP + 5;
/// The fewest bytes that hold any bits.
pub const LEAST: usize = REACH.next_multiple_of(UNIT);
/// What sets the number of a row apart from that of a position.
const OF_ROW: u64 = 1 << 60;

/// A block, as the index tells it.
#[derive(Clone, Copy)]
pub struct Block {
    /// By how many bits the keys are turned.
    pub turn: u32,
    /// Where in the file it begins, how many bytes it has for hints, and how many for strings
    /// after these.
    begin: usize,
    first: usize,
    second: usize,
}

impl Block {
    /// The hints of a position, and its string.
    #[inline(always)]
    pub fn bits(&self, bytes: &[u8], key: u64) -> [u32; 2] {
        [self.first(bytes, key), self.second(bytes, key)]
    }

    #[inline(always)]
    fn first(&self, bytes: &[u8], key: u64) -> u32 {
        sum(bytes, self.begin, self.first, key)
    }

    #[inline(always)]
    fn second(&self, bytes: &[u8], key: u64) -> u32 {
        let begin = self.begin.wrapping_add(self.first);
        sum(bytes, begin, self.second, key)
    }
}

/// A number that goes by all bits of another one.
#[inline(always)]
fn mix(number: u64) -> u64 {
    let mut own = number.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for _ in 0..2 {
        own = (own ^ (own >> 32)).wrapping_mul(0xd6e8_feb8_6659_fd93);
    }
    own ^ (own >> 32)
}

/// The key of a position, and that of a row.
#[inline(always)]
pub fn position_key(number: usize, turn: u32) -> u64 {
    mix(number as u64).rotate_left(turn)
}

#[inline(always)]
pub fn row_key(row: usize, turn: u32) -> u64 {
    mix(row as u64 | OF_ROW).rotate_left(turn)
}

/// Where the runs of a key begin among so many bytes: the byte of the first one, how many
/// bytes later each of the others does, and by how many bits the first four and the other
/// three come after that.
#[inline(always)]
pub fn spread(key: u64, bytes: usize) -> (usize, [usize; 7], [u32; 2]) {
    let last = bytes - REACH;
    // More of them begin at either end than elsewhere, as fewer others reach there.
    let over = 2 * STEP;
    let first = ((key >> 32) * (last + 1 + 2 * over) as u64) >> 32;
    let first = (first as usize).saturating_sub(over).min(last);
    let mut runs = [0; 7];
    let mut i = 0;
    while i < 6 {
        runs[i + 1] = i * STEP + 1 + (key >> (4 * i)) as usize % STEP;
        i += 1;
    }
    (first, runs, [24, 27].map(|at| (key >> at) as u32 & 7))
}

/// At least 32 bits of a key among so many bytes of a file, the first one the lowest. Bits of
/// the key itself are added, so that the bytes look like chance whatever is wanted.
#[inline(always)]
pub fn sum(bytes: &[u8], begin: usize, count: usize, key: u64) -> u32 {
    if count < LEAST {
        return 0;
    }
    let (first, runs, [one, two]) = spread(key, count);
    let begin = begin.wrapping_add(first);
    let own = bytes
        .get(begin..)
        .and_then(|own| own.first_chunk::<{ 6 * STEP + 8 }>());
    let Some(own) = own else {
        return 0;
    };
    let eight = |i: usize| {
        let eight = own[runs[i]..].first_chunk().expect("within the reach");
        u64::from_le_bytes(*eight)
    };
    let four = eight(0) ^ eight(1) ^ (eight(2) ^ eight(3));
    let three = eight(4) ^ eight(5) ^ eight(6);
    ((four >> one) ^ (three >> two)) as u32 ^ (key >> 32) as u32
}

impl Rows {
    /// Reads ahead all that comes before the blocks, and where that is little, the first of
    /// these too. The word of this position's block goes before the rest, as the lookup can't
    /// go on without it.
    #[cold]
    fn ahead(&self, bytes: &[u8], number: usize, mut ahead: impl FnMut(Range<usize>)) {
        let word = self.index + 8 * (number >> self.shift);
        ahead(word..word + 8);
        let end = self.blocks.max(bytes.len().min(self.codes + AT_ONCE));
        read_ahead(self.codes..end, ahead);
    }

    /// The block that a position is in.
    #[inline(always)]
    pub fn block(&self, bytes: &[u8], number: usize) -> Block {
        let word = u64::from_le_bytes(bytes_at(bytes, self.index + 8 * (number >> self.shift)));
        let units = |from: u32, bits: u32| UNIT * ((word >> from) as usize & ((1 << bits) - 1));
        let begin = (word >> (TURNS + FIRST_BITS + SECOND_BITS)) as usize;
        Block {
            turn: 16 * (word as u32 & ((1 << TURNS) - 1)),
            begin: self.blocks.wrapping_add(begin.wrapping_mul(UNIT)),
            first: units(TURNS, FIRST_BITS),
            second: units(TURNS + FIRST_BITS, SECOND_BITS),
        }
    }

    /// The pattern of a row.
    #[inline(always)]
    pub fn pattern(&self, bytes: &[u8], block: Block, row: usize) -> usize {
        let key = row_key(row, block.turn);
        let mut string = block.first(bytes, key);
        if self.hints > 0 {
            if string & self.hints != 0 {
                return 0;
            }
            string = block.second(bytes, key);
        }
        let string = (string & ((1 << LONGEST) - 1)) as i16;
        let longer: i16 = self.past.iter().map(|&past| i16::from(string > past)).sum();
        let longer = longer as usize & 15;
        let own = string as u16 >> (14 - longer.min(14));
        own.wrapping_add(self.from[longer]).into()
    }

    /// Where in the file the code begins that a pattern has for a square.
    #[inline(always)]
    pub fn code(&self, bytes: &[u8], pattern: usize, square: usize) -> usize {
        let bit = (pattern * ROW + square) * self.cell as usize;
        let code = number_at(bytes, self.cells + bit / 8) >> (bit % 8) & ((1 << self.cell) - 1);
        self.codes + CODE * code
    }

    /// The value of a position in the file that these bytes are, by its number.
    #[inline]
    pub fn get(&self, bytes: &[u8], number: usize) -> u16 {
        let block = self.block(bytes, number);
        // Often the hints are enough. But both come from the memory at the same time.
        let [hints, bits] = block.bits(bytes, position_key(number, block.turn));
        let pattern = self.pattern(bytes, block, number / ROW);
        let code = self.code(bytes, pattern, number % ROW);
        let code = bytes.get(code..).and_then(|code| code.first_chunk());
        code.map_or(0, |code| value(code, hints, bits))
    }
}

/// The value that a position has by a code, its hints and its bits.
#[inline(always)]
pub fn value(code: &[u8; CODE], hints: u32, bits: u32) -> u16 {
    let two = |at: usize| u16::from_le_bytes(bytes_at(code, at));
    let hinted = two(HINTED);
    if hints & ((1 << (hinted >> VALUE_BITS)) - 1) != 0 {
        return hinted & OTHER;
    }
    let string = (bits & ((1 << LONGEST) - 1)) as i16;
    let (lasts, _) = code[..VALUES].as_chunks();
    let which: i16 = lasts
        .iter()
        .map(|&last| i16::from(string > i16::from_le_bytes(last)))
        .sum();
    let which = which as usize;
    match two(VALUES + which * 3 / 2) >> (4 * (which % 2)) & OTHER {
        OTHER => (bits >> LONGEST) as u16 & OTHER,
        value => value,
    }
}

/// A table's positions with one side to move.
pub struct Side {
    pub order: Order,
    pub rows: Rows,
}

impl Side {
    /// The value of a position in the file that these bytes are: see
    /// `Order::number`, and `Dtw::of`, `Wdl::of` or `Table::dtz` by the table's kind.
    ///
    /// The first lookup tells `ahead` which bytes of the file to read ahead, some at a time:
    /// what it waits for itself, and then all that comes before the blocks. An engine that maps
    /// its files can ask the system for these by `madvise` with `MADV_WILLNEED`. Most lookups
    /// then read a single page from the disk.
    #[inline]
    pub fn get(
        &self,
        bytes: &[u8],
        swapped: bool,
        set: impl Fn(usize, usize) -> u64,
        ahead: impl FnMut(Range<usize>),
    ) -> u16 {
        let number = self.order.number(swapped, set);
        if !self.rows.reached.load(Relaxed) {
            self.rows.reached.store(true, Relaxed);
            self.rows.ahead(bytes, number, ahead);
        }
        self.rows.get(bytes, number)
    }
}

/// What a reader knows of a position before it comes to its steps.
#[derive(Clone, Copy, Debug)]
pub struct Known {
    /// In how many moves the win comes without the 50-move rule.
    pub dtw: u32,
    /// The half-moves of its `dtz`.
    pub dtz: u32,
    /// How many half-moves more than that the `dtw` takes.
    pub fits: u32,
    /// How many moves more than its `dtw` it takes with just as many half-moves left as its
    /// `dtz`, if a look at the moves finds that: see `Table::dtw50`. Else 0.
    pub look: u32,
}

/// Bits for each of many positions, as many as it needs, of two kinds: hints, and those of
/// codes. No position has a place of its own. Its bits are the sums of some that a hash finds
/// in a bucket, each without a carry.
pub struct Bits {
    /// The positions whose numbers only differ in so many of their lowest bits are a range
    /// together.
    pub shift: u32,
    /// By kind, the most that `segment` gives.
    pub most: [u32; 2],
    /// Where in the file its words of eight bytes begin: an entry for each range first, and
    /// then the buckets.
    pub begin: usize,
}

/// What an entry of `Bits` has in its lowest bits: by kind, which hash to take, and above
/// these how many words the range's bucket has. The rest is the word where these begin, those
/// of the hints first.
pub const HASH_BITS: u32 = 2;
pub const WORDS_BITS: u32 = 14;
pub const ENTRY_BITS: u32 = 2 * (HASH_BITS + WORDS_BITS);

/// The bits of one kind that a range of positions has together.
#[derive(Clone, Copy)]
pub struct Bucket {
    pub hash: u64,
    /// Where in the file they begin, and how many words of eight bytes they are.
    pub begin: usize,
    pub words: usize,
    pub segment: u32,
}

/// So many runs of bits make up those of a position.
pub const RUNS: usize = 7;
/// And so many bits are in each.
pub const RUN: u32 = 32;
/// The most that a segment can be.
pub const LARGEST_SEGMENT: u32 = 8;

/// The first run is anywhere in a bucket, and each of the others in the next segment of so
/// many bits, given by a logarithm. It follows from how many words the bucket has.
#[inline(always)]
pub fn segment(words: usize, most: u32) -> u32 {
    (words.max(1).ilog2() + 1).min(most)
}

/// Where the runs for a part of a position's bits begin in a bucket with so many, and what
/// else to add to these.
#[inline(always)]
pub fn runs(
    number: usize,
    part: u32,
    hash: u64,
    segment: u32,
    bits: usize,
) -> ([usize; RUNS], u32) {
    const ODD: u64 = 0x9e37_79b9_7f4a_7c15;
    let which = (u64::from(part) << HASH_BITS) + hash + 1;
    let mut own = (number as u64).wrapping_add(which.wrapping_mul(ODD));
    for _ in 0..2 {
        own = (own ^ (own >> 32)).wrapping_mul(0xd6e8_feb8_6659_fd93);
    }
    own ^= own >> 32;
    let last = bits.saturating_sub(((RUNS - 1) << segment) + RUN as usize);
    // More of them begin at either end than elsewhere, as fewer others reach there.
    let over = 2 << segment;
    let first = (u128::from(own) * (last + 1 + 2 * over) as u128) >> 64;
    let first = (first as usize).saturating_sub(over).min(last);
    let mut all = [first; RUNS];
    for (i, run) in all[1..].iter_mut().enumerate() {
        let within = (own >> (i as u32 * segment)) as usize & ((1 << segment) - 1);
        *run += (i << segment) + within + 1;
    }
    (all, (own.wrapping_mul(ODD) >> 32) as u32)
}

impl Bits {
    /// The hints' bucket of a position, and that of the codes.
    #[inline]
    pub fn of(&self, bytes: &[u8], number: usize) -> [Bucket; 2] {
        let place = |word: usize| self.begin.wrapping_add(word.wrapping_mul(8));
        let entry = |at: usize| {
            let entry = u64::from_le_bytes(bytes_at(bytes, place(at)));
            (entry % (1 << ENTRY_BITS), (entry >> ENTRY_BITS) as usize)
        };
        let mut shift = self.shift;
        let (mut own, mut begin) = entry(number >> shift);
        // Where a range has many bits, it is divided into others, each with an entry there:
        // then this has no words, and says how many others by a logarithm.
        while own > 0 && own >> (2 * HASH_BITS) == 0 {
            if own as u32 > shift {
                own = 0; // Only in a damaged file
                break;
            }
            shift -= own as u32;
            (own, begin) = entry(begin.wrapping_add(number >> shift & ((1 << own) - 1)));
        }
        let mut next = begin;
        [0, 1].map(|kind| {
            let words = own >> (2 * HASH_BITS + kind * WORDS_BITS) & ((1 << WORDS_BITS) - 1);
            let begin = place(next);
            next = next.wrapping_add(words as usize);
            Bucket {
                hash: own >> (kind * HASH_BITS) & ((1 << HASH_BITS) - 1),
                begin,
                words: words as usize,
                segment: segment(words as usize, self.most[kind as usize]),
            }
        })
    }
}

impl Bucket {
    /// The first 32 bits of a position, or the next ones for a later part.
    #[inline]
    pub fn get(&self, bytes: &[u8], number: usize, part: u32) -> u32 {
        // Nothing is wanted of any that the hints don't point to the symbol of.
        if self.words == 0 {
            return u32::MAX;
        }
        let (runs, other) = runs(number, part, self.hash, self.segment, 64 * self.words);
        runs.iter().fold(other, |all, &run| {
            let eight = u64::from_be_bytes(bytes_at(bytes, self.begin.wrapping_add(run / 8)));
            all ^ (eight << (run % 8) >> 32) as u32
        })
    }
}

/// The bits of a position, one after another.
struct Taken<'a> {
    from: Bucket,
    bytes: &'a [u8],
    number: usize,
    part: u32,
    /// Those at hand, the next one the highest, and how many these are.
    next: u64,
    count: u32,
}

impl Taken<'_> {
    #[inline(always)]
    fn new(from: Bucket, bytes: &[u8], number: usize) -> Taken<'_> {
        Taken {
            from,
            bytes,
            number,
            part: 0,
            next: 0,
            count: 0,
        }
    }

    /// Has so many at hand, 32 at most.
    #[inline(always)]
    fn need(&mut self, count: u32) {
        if self.count < count {
            let more = self.from.get(self.bytes, self.number, self.part);
            self.next |= u64::from(more) << (RUN - self.count);
            self.count += RUN;
            self.part += 1;
        }
    }

    #[inline(always)]
    fn skip(&mut self, count: u32) {
        self.next <<= count;
        self.count -= count;
    }
}

/// What a `dtw50` table tells of positions with one side to move, which it wins or loses.
pub struct Steps {
    /// The first group's way is what a code may go by.
    pub order: Order,
    /// Where in the file the nodes of the tree begin that leads to a code, where the codes
    /// do, and where these end.
    nodes: usize,
    codes: usize,
    end: usize,
    bits: Bits,
    /// Whether a lookup has come here yet.
    reached: AtomicBool,
}

/// What a code may go by: how many moves more than the `dtw` a win takes so far, or 0 as
/// long as that isn't known, how many half-moves more could change that, the way that the
/// first group stands in, the `dtw` and the `dtz`.
pub const BY: usize = 5;
/// A node of the tree has in its lowest three bits what the next one goes by, from 1 on, or
/// 0 if it leads to a code.
pub const NODE_BITS: u32 = 3;
/// The bits of a symbol: how many half-moves later a win takes fewer moves, and above
/// these how many fewer. The first symbol of a position is how many more it takes at
/// first.
pub const LATER_BITS: u32 = 7;
pub const SYMBOL_BITS: u32 = 14;
/// A symbol with so many moves fewer has another one that adds to it.
pub const MOST_FEWER: u32 = (1 << (SYMBOL_BITS - LATER_BITS)) - 1;
/// No code is longer.
pub const LONGEST_CODE: u32 = 15;

impl Steps {
    /// How many moves more than its `dtw` a win takes in the file that these bytes are, if
    /// the 50-move rule leaves so many half-moves more than its `dtz`: see
    /// `Table::dtw50`, and `Side::get` for the rest.
    #[inline]
    pub fn get(
        &self,
        bytes: &[u8],
        swapped: bool,
        set: impl Fn(usize, usize) -> u64,
        known: Known,
        spare: u32,
        ahead: impl FnMut(Range<usize>),
    ) -> u32 {
        if !self.reached.load(Relaxed) {
            self.reached.store(true, Relaxed);
            read_ahead(self.nodes..self.end, ahead);
        }
        let number = self.order.number(swapped, set);
        let place = (number / self.order.rest) as u32;
        let own = self.bits.of(bytes, number);
        let [mut hints, mut bits] = own.map(|own| Taken::new(own, bytes, number));
        // The `dtw` fits in after one more than these.
        let left = |from: u32| known.fits.saturating_sub(from + 1);
        let mut symbol = |more: u32, left: u32| {
            let by = [more, left, place, known.dtw, known.dtz];
            self.symbol(bytes, by, &mut hints, &mut bits)
        };
        let mut more = match known.look {
            0 => symbol(0, left(0)),
            look => look,
        };
        // Each step from here on comes later, or adds to the one before.
        let (mut from, mut adds) = (0, false);
        while more > 0 && (adds || from < spare && left(from) > 0) {
            let step = symbol(more, left(from));
            let (later, fewer) = (step % (1 << LATER_BITS), step >> LATER_BITS);
            from += later;
            if step == 0 || from > spare {
                break;
            }
            more = more.saturating_sub(fewer);
            adds = fewer == MOST_FEWER;
        }
        more
    }

    /// The next symbol of a position, by what a code may go by.
    #[inline]
    fn symbol(&self, bytes: &[u8], by: [u32; BY], hints: &mut Taken, bits: &mut Taken) -> u32 {
        // The tree leads to where the code is, among pairs of bytes.
        let (mut kind, mut number) = (NODE_BITS, 0);
        for _ in 0..=BY {
            let node = number_at(bytes, self.nodes + 4 * number as usize) as u32;
            (kind, number) = (node % (1 << NODE_BITS), node >> NODE_BITS);
            if kind == 0 {
                break;
            }
            let own = by[(kind as usize - 1).min(BY - 1)];
            number = number.wrapping_add(own) << NODE_BITS >> NODE_BITS;
        }
        if kind != 0 {
            return 0;
        }
        let mut at = self.codes + 2 * number as usize;
        let two = |at: usize| u32::from(u16::from_le_bytes(bytes_at(bytes, at)));
        let head = two(at);
        let (mut length, hinted) = (head & 15, head >> 4 & 15);
        if hinted > 0 {
            at += 2;
            hints.need(hinted);
            let any = hints.next >> (64 - hinted) != 0;
            hints.skip(hinted);
            if any {
                return two(at);
            }
        }
        // Each symbol's code is one more than that of the one before, with bits added below
        // where it is longer. The last one has only ones.
        let mut after = 0u64;
        loop {
            at += 2;
            let own = two(at);
            let symbol = own % (1 << SYMBOL_BITS);
            if length == 0 {
                return symbol;
            }
            bits.need(length);
            after = after.wrapping_add(1 << (64 - length));
            if bits.next < after || after == 0 {
                bits.skip(length);
                return symbol;
            }
            length += own >> SYMBOL_BITS;
            if length > LONGEST_CODE {
                return 0;
            }
        }
    }
}

/// The table of an ending, without the bytes of its file.
pub struct Table {
    pub game: String,
    pub counts: Counts,
    pub kind: Kind,
    /// By the side to move. Where both sides have the same pieces, the one to
    /// move is the first, and there is no other. In a `dtz` table they are those
    /// that `Table::dtz` finds, and in `dtw50` there are none.
    pub sides: Vec<Side>,
    /// In a `dtw50` table those that `Table::dtw50` finds.
    pub steps: Vec<Steps>,
    /// Which ones a `dtz` or `dtw50` table has, a bit for each: from the lowest, the first
    /// side to move and it wins, the same and it loses, and both with the second side to
    /// move.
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
            ["varibases", version, ..] if version != VERSION => {
                let other = format!("its format is version {version}");
                return Err(format!("{other}, and this program reads version {VERSION}"));
            }
            ["varibases", ..] => None,
            _ => return Err("not a table of varibases".into()),
        };
        let new = || format!("{line:?} is new to this program");
        let (game, ending, kind) = known.ok_or_else(new)?;
        let counts = counts(ending).filter(|counts| compare(counts).is_ge());
        let counts = counts.ok_or_else(|| format!("no ending is {ending}"))?;
        let beginning = Beginning {
            bytes,
            at: line.len() + 1,
            end: 0,
        };
        let read = Table::read(&counts, kind, beginning);
        let (has, sides, steps) = read.ok_or("the table is damaged")?;
        Ok(Table {
            game: game.into(),
            counts,
            kind,
            sides,
            steps,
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
        self.sides.get(self.place(to_move, wins)?)
    }

    /// The positions of a `dtw50` table that this side to move wins, or those that it
    /// loses. With them `Steps::get` tells how many moves the win takes with best play, if
    /// the 50-move rule's count is so high that it leaves enough half-moves for the `dtz`
    /// of the position, but not for as many moves as `dtw` says. With enough for those it
    /// takes just as many, and with fewer than the `dtz` it is a draw.
    ///
    /// None if the table doesn't have them. As with `Table::dtz`, the rest follow from the
    /// moves then. If it doesn't have the other side's either (`Table::has_wins`), each of
    /// these wins takes as many moves as `dtw` says for as long as it stands.
    pub fn dtw50(&self, to_move: usize, wins: bool) -> Option<&Steps> {
        self.steps.get(self.place(to_move, wins)?)
    }

    /// Whether a `dtz` or `dtw50` table has the wins of the side that wins where this one
    /// is to move and wins or loses: with either side to move.
    pub fn has_wins(&self, to_move: usize, wins: bool) -> bool {
        // Where both sides have the same pieces, the other one is the first too, once it is
        // to move.
        let other = if self.counts[0] == self.counts[1] {
            to_move
        } else {
            1 - to_move
        };
        let places = [self.place(to_move, wins), self.place(other, !wins)];
        places.iter().any(Option::is_some)
    }

    /// The place of these among those that a table has.
    fn place(&self, to_move: usize, wins: bool) -> Option<usize> {
        let bit = 1 << (2 * to_move + usize::from(!wins));
        let before = (self.has & (bit - 1)).count_ones();
        (self.has & bit != 0).then_some(before as usize)
    }

    /// What the rest of a file's beginning tells.
    fn read(
        counts: &Counts,
        kind: Kind,
        mut beginning: Beginning,
    ) -> Option<(u8, Vec<Side>, Vec<Steps>)> {
        let (mut sides, mut steps) = (Vec::new(), Vec::new());
        let to_move = if counts[0] == counts[1] { 1 } else { 2 };
        let (has, count) = match kind {
            Kind::Dtz | Kind::Dtw50 => {
                let has = beginning.take(1)?[0];
                (has, has.count_ones())
            }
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
            match kind {
                Kind::Dtw50 => steps.push(beginning.steps(counts)?),
                _ => sides.push(beginning.side(counts)?),
            }
        }
        beginning.is_all().then_some((has, sides, steps))
    }
}

/// A file from a place in its beginning on.
struct Beginning<'a> {
    bytes: &'a [u8],
    at: usize,
    /// Where what it has told so far ends.
    end: usize,
}

impl<'a> Beginning<'a> {
    fn take(&mut self, count: usize) -> Option<&'a [u8]> {
        let taken = self.bytes.get(self.at..self.at + count);
        self.at += count;
        taken
    }

    /// An order, by a letter for each group.
    fn order(&mut self, counts: &Counts, rows: bool) -> Option<Order> {
        let mut all = Group::all(counts);
        let mut groups = Vec::new();
        for &letter in self.take(all.len())? {
            let own = all.iter().position(|own| own.letter() == letter)?;
            groups.push(all.remove(own));
        }
        Order::new(&groups, rows)
    }

    /// The order of some positions, and where the pieces are that tell their values.
    fn side(&mut self, counts: &Counts) -> Option<Side> {
        let order = self.order(counts, true)?;
        let own = self.take(20 + 2 * LONGEST as usize)?;
        let [codes, units] = [0, 8].map(|at| u64::from_le_bytes(bytes_at(own, at)));
        let count = usize::from(u16::from_le_bytes(bytes_at(own, 16)));
        let [shift, hints] = [own[18], own[19]].map(u32::from);
        // Each string is one more than that before it, with bits added below where it is
        // longer.
        let (mut past, mut from) = ([i16::MAX; 16], [0; 16]);
        let (mut next, mut patterns) = (0u32, 0usize);
        for bits in 1..=LONGEST as usize {
            let below = LONGEST as usize - bits;
            let own = u16::from_le_bytes(bytes_at(own, 18 + 2 * bits));
            from[bits - 1] = (patterns as u16).wrapping_sub((next >> below) as u16);
            next += u32::from(own) << below;
            patterns += usize::from(own);
            if next > 1 << LONGEST {
                return None;
            }
            past[bits - 1] = (next as i32 - 1) as i16;
        }
        if count == 0 || patterns == 0 || shift >= usize::BITS || hints > LONGEST {
            return None;
        }
        let cell = usize::BITS - (count - 1).leading_zeros();
        let codes = usize::try_from(codes).ok()?;
        let cells = codes.checked_add(CODE * count)?;
        let index = cells.checked_add(patterns * ROW / 8 * cell as usize)?;
        let blocks = ((order.positions() - 1) >> shift) + 1;
        let blocks = index.checked_add(blocks.checked_mul(8)?)?;
        let units = usize::try_from(units).ok()?;
        self.end = blocks.checked_add(units.checked_mul(UNIT)?)?;
        let sound = codes >= self.at && self.end <= self.bytes.len();
        sound.then_some(Side {
            order,
            rows: Rows {
                hints: (1 << hints) - 1,
                past,
                from,
                shift,
                cell,
                patterns,
                codes,
                cells,
                index,
                blocks,
                reached: AtomicBool::new(false),
            },
        })
    }

    /// The order of some positions that a `dtw50` table tells, and where the pieces are that
    /// tell these.
    fn steps(&mut self, counts: &Counts) -> Option<Steps> {
        let order = self.order(counts, false)?;
        let own = self.take(27)?;
        let [begin, words] = [0, 8].map(|at| u64::from_le_bytes(bytes_at(own, at)));
        let nodes = usize::try_from(begin).ok()?;
        let codes = nodes.checked_add(4 * number_at(own, 16))?;
        let end = codes.checked_add(2 * number_at(own, 20))?;
        let [shift, most @ ..] = [own[24], own[25], own[26]].map(u32::from);
        let words = usize::try_from(words).ok()?;
        self.end = end.checked_add(words.checked_mul(8)?)?;
        // Each range of positions has an entry.
        let sound = shift < usize::BITS
            && (order.positions() - 1) >> shift < words
            && most.iter().all(|&most| most <= LARGEST_SEGMENT)
            && self.end <= self.bytes.len();
        sound.then_some(Steps {
            order,
            nodes,
            codes,
            end,
            bits: Bits {
                shift,
                most,
                begin: end,
            },
            reached: AtomicBool::new(false),
        })
    }

    /// Whether the file ends with what it has told, and a checksum.
    fn is_all(&self) -> bool {
        let end = self.end.max(self.at).next_multiple_of(ALIGNED);
        end + CHECKSUM == self.bytes.len()
    }
}
