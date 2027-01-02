//! What a search learns of its own starting numbers, for a game that says by
//! what (`Rules::Marks`).
//!
//! A new position starts from the numbers its rules and its guide give it,
//! and the search then finds how far off they were. Positions that are alike
//! in one respect tend to be off the same way. So each time the search returns
//! from a position, how far its balance has moved since it was new, its proof
//! number over its disproof number, teaches a few cells, one for each respect.
//! A new position then starts with its balance moved as its own cells together
//! say. Chess engines correct their evaluations by the pawn structure, by each
//! side's pieces and by the last moves in the same way.
//!
//! - *Antichess* has three cells for a position: for the attacker's
//!   placement and the defender's material, for the reverse, and for the last
//!   two moves.
//! - *Atomic* and *chess* have three too: for the last two moves, for the last
//!   move and what stands around the defender's king, and for the defender's
//!   pieces. Atomic has a fourth, for the last move and where the attacker's
//!   pieces and pawns stand.
//!
//! In chess the first lessons mislead, so a search only learns at first and
//! acts on it later (`Rules::LEARNS_AFTER`). It also makes no new position look
//! much harder than it starts (`Rules::HARDER`).
//!
//! The cells hold what moved beyond what is usual for a move of its kind, so
//! that what was not seen yet changes nothing. Threads that search together
//! share them. A long search meets more than there are cells for: each names
//! what it is of, and gives way once others have come to it as often as it was
//! taught. The arithmetic is exact, so that a search learns the same on every
//! machine. A lesson uses the sum before any cell changes. When two places
//! name the same cell the second update sees the first.

use std::collections::TryReserveError;
#[cfg(not(target_arch = "wasm32"))]
use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use super::{Child, Dfpn, Numbers, Value};
use crate::board::Move;
use crate::chess::Rules;
use crate::chess::position::{Sides, Siege};
use crate::table::{large, prefetch, zero};

/// The cells are 2 to this many, 4 MB. After 60M nodes an Antichess search
/// finds 62% of the placements it asks for in them, and in a quarter as many
/// cells 56%. In searches of a million nodes the number makes no difference.
const BITS: u32 = 20;

/// The same for a small search's (`Cells::few`).
const FEW: u32 = 14;

/// How far a settled position's balance counts as moved, in 1024ths of an
/// octave: a factor of 2^20.
const SETTLED: i32 = 20 << 10;

/// The most each number is moved by, in 1024ths of an octave: 20 times. A game
/// may make new positions look harder by less (`Rules::HARDER`).
const MOST: i32 = 4426;

/// The first lesson moves a position's cells by the `Marks::FIRST`th part of
/// what they missed together, in equal shares, the next by the part after it,
/// and so on down to a 20th.
const LAST: i32 = 20;

/// How far a balance usually moves is a mean of this many lessons, at most,
/// in 256ths of the 1024ths.
const USUAL: i32 = 4096;
const FINE: i32 = 256;

/// The kinds of moves that lead to a position, each with cells of its own:
/// the defender's, the attacker's, and those the attacker holds back.
#[derive(Clone, Copy)]
pub enum Kind {
    Defence = 0,
    Attack = 1,
    Plain = 2,
}

impl Kind {
    /// The kind of a move, the attacker's or not, held back or not.
    #[inline(always)]
    pub(super) fn of(attacking: bool, plain: bool) -> Kind {
        match (attacking, plain) {
            (false, _) => Kind::Defence,
            (true, false) => Kind::Attack,
            (true, true) => Kind::Plain,
        }
    }
}

/// What a game tells its positions apart by to learn (`Rules::Marks`). A line
/// keeps the marks of its positions, and a new one's come from its parent's.
pub trait Marks: Copy + Default + Send {
    /// The places of a position's cells: a cell's number, and below it the
    /// byte that names what the cell is of.
    type Places: AsRef<[u32]> + AsMut<[u32]> + Copy + Send;
    /// How many cells a position has.
    const CELLS: i32 = (size_of::<Self::Places>() / size_of::<u32>()) as i32;
    /// A place often shared by consecutive children. In a siege, quiet
    /// attacks all leave the defender's pieces where they stood.
    const SHARED: Option<usize> = None;
    /// What the first lesson divides by (`LAST`): the fewer, the faster cells
    /// learn, and the more they follow chance.
    const FIRST: i32;

    /// The places of a position's cells after a move of this kind, from its
    /// marks and those of the position before.
    fn places(&self, before: &Self, kind: Kind) -> Self::Places;
}

/// The marks of a game that does not learn.
impl Marks for () {
    type Places = [u32; 0];
    const FIRST: i32 = LAST;

    fn places(&self, _: &(), _: Kind) -> [u32; 0] {
        []
    }
}

/// The place that a key mixed well finds a cell by.
#[inline(always)]
fn place(key: u64) -> u32 {
    (key >> (64 - 8 - BITS)) as u32
}

/// The key of the last two moves, for a kind that is mixed already.
#[inline(always)]
fn moves(last: u64, before: u64, kind: u64) -> u64 {
    last ^ before.rotate_left(16) ^ kind
}

/// Antichess: each side's placement, Black's first, with the other's material,
/// and the last two moves.
impl Marks for Sides {
    type Places = [u32; 3];
    const FIRST: i32 = 3;

    #[inline(always)]
    fn places(&self, before: &Sides, kind: Kind) -> [u32; 3] {
        let [black, white] = [0, 1].map(|side| {
            let (own, other) = (&self.placements[side], &self.placements[1 - side]);
            let which = (2 * kind as usize + side) as u64;
            let material = other
                .material
                .wrapping_add(which)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mixed =
                (own.squares ^ material ^ material >> 32).wrapping_mul(0xD6E8_FEB8_6659_FD93);
            place(mixed)
        });
        let kind = (kind as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        [black, white, place(moves(self.last, before.last, kind))]
    }
}

/// Atomic and chess: the last two moves, the last move with what stands
/// around the defender's king, the defender's pieces and, with a fourth cell,
/// the last move with where the attacker stands.
impl<const CELLS: usize> Marks for Siege<CELLS> {
    type Places = [u32; CELLS];
    const SHARED: Option<usize> = Some(2);
    const FIRST: i32 = 2;

    #[inline(always)]
    fn places(&self, before: &Siege<CELLS>, kind: Kind) -> [u32; CELLS] {
        // The keys are mixed already: this only keeps the kinds apart.
        let kind = (kind as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let keys = [
            moves(self.last, before.last, kind),
            self.last ^ self.around ^ kind.rotate_left(21),
            self.pieces ^ kind.rotate_left(42),
            self.last.rotate_left(8) ^ self.army ^ kind.rotate_left(53),
        ];
        std::array::from_fn(|cell| place(keys[cell]))
    }
}

/// Align the full table so both halves can get huge pages from `large`.
/// The small table of a search beside another needs no alignment.
#[cfg_attr(
    all(
        target_os = "linux",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ),
    repr(align(2097152))
)]
struct Full([AtomicU32; 1 << BITS]);

impl Default for Full {
    fn default() -> Self {
        Self([const { AtomicU32::new(0) }; 1 << BITS])
    }
}

// SAFETY: the array is all atomic integers whose default is zero.
unsafe impl crate::table::Zeroed for Full {}

enum Storage {
    Full(Vec<Full>),
    Few(Vec<AtomicU32>),
}

/// What the positions searched have taught. A cell holds the mean of its
/// lessons in its low half, in 1024ths of an octave, how many they are in the
/// next byte, and the last byte of the hash of what it is of above them.
pub(super) struct Cells(Storage);

impl Cells {
    /// The cells of a game that learns, all untaught, and none for another.
    pub(super) fn new(learns: bool) -> Result<Cells, TryReserveError> {
        Ok(Cells(if learns {
            Storage::Full(large(1)?)
        } else {
            Storage::Few(Vec::new())
        }))
    }

    /// Few cells, for a search of a few hundred nodes, which take no time to
    /// clear.
    pub(super) fn few() -> Result<Cells, TryReserveError> {
        Ok(Cells(Storage::Few(large(1 << FEW)?)))
    }

    fn slice(&self) -> &[AtomicU32] {
        match &self.0 {
            Storage::Full(table) => &table[0].0,
            Storage::Few(cells) => cells,
        }
    }

    fn slice_mut(&mut self) -> &mut [AtomicU32] {
        match &mut self.0 {
            Storage::Full(table) => &mut table[0].0,
            Storage::Few(cells) => cells,
        }
    }

    pub(super) fn clear(&mut self) {
        zero(self.slice_mut());
    }

    /// Writes every cell to a checkpoint stream.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn write(&self, out: &mut impl Write) -> io::Result<()> {
        for cells in self.slice().chunks(1024) {
            let bytes: Vec<u8> = cells
                .iter()
                .flat_map(|cell| cell.load(Relaxed).to_le_bytes())
                .collect();
            out.write_all(&bytes)?;
        }
        Ok(())
    }

    /// Reads the cells `write` wrote.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn read_from(&mut self, input: &mut impl Read) -> Result<(), String> {
        let mut bytes = [0; 4096];
        for cells in self.slice_mut().chunks_mut(1024) {
            let bytes = &mut bytes[..4 * cells.len()];
            input
                .read_exact(bytes)
                .map_err(|error| format!("damaged checkpoint cells: {error}"))?;
            for (cell, bytes) in cells.iter_mut().zip(bytes.as_chunks().0) {
                *cell.get_mut() = u32::from_le_bytes(*bytes);
            }
        }
        Ok(())
    }

    /// The mean of what a place was taught, and how many lessons.
    #[cfg(test)]
    fn read(&self, place: u32) -> (i32, i32) {
        let cell = at(self.slice(), place).load(Relaxed);
        let own = matching(cell, place);
        (i32::from(own as i16), (own >> 16 & 0xff) as i32)
    }

    #[cfg(test)]
    fn say<M: Marks>(&self, places: &M::Places) -> i32 {
        places
            .as_ref()
            .iter()
            .map(|&place| self.read(place).0)
            .sum()
    }

    #[cfg(test)]
    fn teach<M: Marks>(&self, place: u32, miss: i32) {
        let cell = at(self.slice(), place);
        cell.store(
            lesson::<M>(cell.load(Relaxed), place, miss / M::CELLS),
            Relaxed,
        );
    }

    /// Read all cells before teaching any. Two places can address the same
    /// cell even with different tags, especially in a small table.
    #[inline(always)]
    fn teach_all<M: Marks>(&self, places: M::Places, moved: i32) {
        let cells = self.slice();
        let mut old = places;
        let places = places.as_ref();
        let mut miss = moved;
        for (word, &place) in old.as_mut().iter_mut().zip(places) {
            *word = at(cells, place).load(Relaxed);
            miss -= i32::from(matching(*word, place) as i16);
        }
        // Truncating twice towards zero gives the same share as dividing
        // by the product. Only the second divisor depends on the cell.
        let share = miss / M::CELLS;
        for (i, (&word, &place)) in old.as_ref().iter().zip(places).enumerate() {
            let cell = at(cells, place);
            let same = |&other| std::ptr::eq(at(cells, other), cell);
            let word = if places[..i].iter().any(same) {
                cell.load(Relaxed)
            } else {
                word
            };
            cell.store(lesson::<M>(word, place, share), Relaxed);
        }
    }
}

#[inline(always)]
fn at(cells: &[AtomicU32], place: u32) -> &AtomicU32 {
    assert!(!cells.is_empty());
    let index = (place >> 8) as usize & (cells.len() - 1);
    // SAFETY: a bitwise AND cannot exceed the last index of this nonempty slice.
    unsafe { cells.get_unchecked(index) }
}

#[inline(always)]
fn matching(cell: u32, place: u32) -> u32 {
    if cell >> 24 == place & 0xff { cell } else { 0 }
}

/// Divide each cell's share by FIRST plus its lesson count. Round the
/// reciprocal strictly up. The share is under 2^23 even for a checkpoint's
/// largest possible usual move, so the error is less than 1/512, smaller
/// than one part of any divisor. For a negative share add one after the
/// shift to truncate towards zero. Cover every possible count byte.
#[inline(always)]
fn change<M: Marks>(share: i32, count: u8) -> i32 {
    let factors = &const {
        let mut factors = [0; 256];
        let mut i = 0;
        while i < factors.len() {
            factors[i] = ((1u64 << 32) / (M::FIRST as u64 + i as u64) + 1) as u32;
            i += 1;
        }
        factors
    };
    let product = i64::from(share) * i64::from(factors[count as usize]);
    (product >> 32) as i32 - (share >> 31)
}

/// A place moves by its share. Another place's cell loses a lesson instead
/// until none is left.
#[inline(always)]
fn lesson<M: Marks>(word: u32, place: u32, share: i32) -> u32 {
    let own = matching(word, place);
    let count = (own >> 16) as u8;
    let mean = i32::from(own as i16) + change::<M>(share, count);
    let mean = mean.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as u16;
    let lessons = (u32::from(count) + 1).min((LAST - M::FIRST) as u32);
    let taught = place << 24 | lessons << 16 | u32::from(mean);
    // The count's upper seven bits tell whether at least two lessons
    // belong to another place (then `own` is zero).
    if (word ^ own) & 0xfe_0000 != 0 {
        word - (1 << 16)
    } else {
        taught
    }
}

/// A position on the search's line: its marks, and the balance it started
/// from (`began`), or 0 if not known.
struct Level<M> {
    marks: M,
    began: u8,
}

/// What a thread keeps to teach the cells: its line, the cells of the new
/// positions it scores, and how far a balance usually moves, by kind.
pub(super) struct Lessons<M: Marks> {
    line: Vec<Level<M>>,
    places: Vec<(usize, M::Places)>,
    usual: [i32; 3],
    given: [i32; 3],
}

impl<M: Marks> Default for Lessons<M> {
    fn default() -> Lessons<M> {
        Lessons {
            line: Vec::new(),
            places: Vec::new(),
            usual: [0; 3],
            given: [0; 3],
        }
    }
}

impl<M: Marks> Lessons<M> {
    pub(super) fn clear(&mut self) {
        *self = Lessons::default();
    }

    /// Writes how far a balance usually moves to a checkpoint stream: the
    /// lessons themselves end with the search that stopped.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn write(&self, out: &mut dyn Write) -> io::Result<()> {
        for number in self.usual.iter().chain(&self.given) {
            out.write_all(&number.to_le_bytes())?;
        }
        Ok(())
    }

    /// Reads what `write` wrote.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn read(&mut self, input: &mut dyn Read) -> Result<(), String> {
        let mut raw = [0; 4];
        for number in self.usual.iter_mut().chain(&mut self.given) {
            input
                .read_exact(&mut raw)
                .map_err(|error| format!("damaged checkpoint lessons: {error}"))?;
            *number = i32::from_le_bytes(raw);
        }
        // `teach` divides by the count after the next lesson.
        if self.given.iter().any(|given| !(0..=USUAL).contains(given)) {
            return Err("damaged checkpoint lessons".into());
        }
        Ok(())
    }
}

/// A number's logarithm in 1024ths of an octave, straight between powers of
/// two: the first bits of its float.
fn log(number: u32) -> i32 {
    // Both numbers fit in i32, so the pair can use one signed conversion.
    debug_assert!(number <= super::INFINITY);
    ((number as i32 as f32).to_bits() >> 13) as i32
}

/// The number of a logarithm, from 1 to 2^24.
fn number(log: i32) -> u32 {
    let log = log.clamp(127 << 10, (127 + 24) << 10);
    let rounded = f32::from_bits((log as u32) << 13) + 0.5;
    // SAFETY: the clamp above makes this finite and in 1..=2^24.
    unsafe { rounded.to_int_unchecked::<i32>() as u32 }
}

fn balance(numbers: Numbers) -> i32 {
    log(numbers.proof) - log(numbers.disproof)
}

/// A balance a position started from in one byte, which its entry in the
/// table keeps: in quarters of an octave, and never 0.
fn began(balance: i32) -> u8 {
    (((balance + 128) >> 8).clamp(-127, 127) + 128) as u8
}

/// The balance of such a byte.
fn start(began: u8) -> i32 {
    (i32::from(began) - 128) << 8
}

impl<R: Rules> Dfpn<'_, R> {
    /// Starts the line at the root.
    pub(super) fn embark(&mut self, root: &R::Board) {
        let attacker = self.attacker;
        let line = &mut self.var.lessons.line;
        line.clear();
        line.push(Level {
            marks: R::marks(root, attacker),
            began: 0,
        });
    }

    /// Takes the line on from `pos`, at `level`, by a move to a position that
    /// began so.
    #[inline(always)]
    pub(super) fn descend(&mut self, pos: &R::Board, level: usize, m: Move, began: u8) {
        let attacker = self.attacker;
        let line = &mut self.var.lessons.line;
        line.truncate(level + 1);
        let marks = R::marks_after(pos, attacker, line[level].marks)(m);
        line.push(Level { marks, began });
    }

    /// How the position at `level` began.
    #[inline(always)]
    pub(super) fn began(&self, level: usize) -> u8 {
        self.var.lessons.line[level].began
    }

    /// Finds the cells of the new children of `pos`, the last on the line, and
    /// starts loading them for `foresee`: evaluating the position in between
    /// hides the wait.
    #[inline(never)]
    pub(super) fn recall(&mut self, pos: &R::Board, kind: Kind, children: &[Child]) {
        let attacker = self.attacker;
        let lessons = &mut self.var.lessons;
        lessons.places.clear();
        if self.nodes < R::LEARNS_AFTER {
            return;
        }
        let marks = lessons.line[self.path.len()].marks;
        let after = R::marks_after(pos, attacker, marks);
        let cells = self.store.cells.slice();
        let mut last = u32::MAX; // Outside the 28 bits of a place.
        for (index, child) in children.iter().enumerate() {
            if !child.fresh {
                continue;
            }
            let places = after(child.m).places(&marks, kind);
            for (i, &place) in places.as_ref().iter().enumerate() {
                if R::Marks::SHARED == Some(i) {
                    if last == place {
                        continue;
                    }
                    last = place;
                }
                prefetch(at(cells, place));
            }
            lessons.places.push((index, places));
        }
    }

    /// Notes how the new children begin, and moves their starting numbers as
    /// the cells say that `recall` found, if the search acts on them yet.
    #[inline(always)]
    pub(super) fn foresee(&mut self, children: &mut [Child]) {
        let places = &self.var.lessons.places;
        if places.is_empty() {
            for child in children.iter_mut().filter(|child| child.fresh) {
                child.value.began = began(balance(child.value.numbers));
            }
            return;
        }
        let cells = self.store.cells.slice();
        // `scale` can change the numbers, never which children are new.
        let mut last = (u32::MAX, 0);
        for &(index, places) in places {
            let mut sum = 0;
            for (i, &place) in places.as_ref().iter().enumerate() {
                if R::Marks::SHARED == Some(i) && last.0 == place {
                    sum += last.1;
                    continue;
                }
                let word = at(cells, place).load(Relaxed);
                let mean = i32::from(matching(word, place) as i16);
                if R::Marks::SHARED == Some(i) {
                    last = (place, mean);
                }
                sum += mean;
            }
            let Value { numbers, began, .. } = &mut children[index].value;
            let (proof, disproof) = (log(numbers.proof), log(numbers.disproof));
            *began = self::began(proof - disproof);
            let by = (sum / 2).clamp(-MOST, MOST.min(R::HARDER));
            numbers.proof = number(proof + by);
            numbers.disproof = number(disproof - by);
        }
    }

    /// Teaches the cells of the position below `level`, where the search was
    /// for so many nodes, how far its balance has moved since it began.
    #[inline(always)]
    pub(super) fn learn(&mut self, level: usize, kind: Kind, nodes: u64, value: Value) {
        if nodes >= R::TEACHES_FROM && value.began != 0 && !self.stopped {
            self.teach(level, kind, value);
        }
    }

    #[inline(never)]
    fn teach(&mut self, level: usize, kind: Kind, value: Value) {
        let lessons = &mut self.var.lessons;
        let moved = if value.numbers.proof == 0 {
            -SETTLED
        } else if value.numbers.disproof == 0 {
            SETTLED
        } else {
            balance(value.numbers) - start(value.began)
        };
        let usual = &mut lessons.usual[kind as usize];
        let given = &mut lessons.given[kind as usize];
        let difference = moved * FINE - *usual;
        *usual += if *given == USUAL {
            difference / USUAL
        } else {
            *given += 1;
            difference / *given
        };
        let cells = &self.store.cells;
        let [before, after] = [level, level + 1].map(|level| &lessons.line[level].marks);
        let places = after.places(before, kind);
        cells.teach_all::<R::Marks>(places, moved - *usual / FINE);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::atomic::Ordering::Relaxed;

    use shakmaty::Color;

    use super::super::{Board as _, Child, Dfpn, Numbers, Value};
    use super::{
        Cells, Kind, LAST, Lessons, MOST, Marks, SETTLED, USUAL, began, log, number, start,
    };
    use crate::board::{Move, from_fen};
    use crate::chess::position::Siege;
    use crate::chess::position::{Anti, Position, Sides};
    use crate::chess::{Play as _, Rules, Take, parse_fen};
    use crate::variant;

    /// Antichess's marks, whose cells the tests of a cell's lessons teach.
    const CELLS: i32 = <Sides as Marks>::CELLS;
    const FIRST: i32 = <Sides as Marks>::FIRST;

    /// Small numbers come back from their logarithms as they were, large
    /// ones within a thousandth, and none leaves the range a search keeps.
    #[test]
    fn numbers_come_back_from_their_logarithms() {
        for n in 1..=2048 {
            assert_eq!(number(log(n)), n);
        }
        for n in [3001, 65_537, 1_234_567, 16_000_001] {
            assert!(number(log(n)).abs_diff(n) <= n / 1000, "{n}");
            assert!(log(n) > log(n - n / 500));
        }
        assert_eq!(log(1 << 11) - log(1 << 10), 1 << 10);
        assert_eq!(number(log(1) - MOST), 1);
        assert_eq!(number(log(1 << 24) + MOST), 1 << 24);
    }

    /// A start comes back from its byte within an eighth of an octave, up to
    /// the largest balance of a search's numbers, and the byte is never the
    /// one of a start not known.
    #[test]
    fn a_start_comes_back_from_its_byte() {
        for balance in -(24 << 10)..=24 << 10 {
            assert!((start(began(balance)) - balance).abs() <= 128, "{balance}");
        }
        assert_eq!((began(i32::MIN / 2), began(40 << 10)), (1, 255));
    }

    /// A cell goes towards what its lessons say, by less each time, and the
    /// same lesson again and again brings a position's cells to say it
    /// together.
    #[test]
    fn cells_learn_what_they_are_taught() {
        let cells = Cells::new(true).unwrap();
        let places = [5 << 8 | 1, 9 << 8 | 7, 11 << 8 | 7];
        let one = places[0];
        assert_eq!(cells.read(one), (0, 0));
        cells.teach::<Sides>(one, 8000);
        assert_eq!(cells.read(one), (8000 / (CELLS * FIRST), 1));
        for _ in 0..200 {
            let told = cells.say::<Sides>(&places);
            for place in places {
                cells.teach::<Sides>(place, -6000 - told);
            }
        }
        let told = cells.say::<Sides>(&places);
        assert!((told + 6000).abs() <= CELLS * LAST, "{told}");
        assert_eq!(cells.read(one).1, LAST - FIRST);
        // What a cell holds is bounded.
        for _ in 0..1000 {
            cells.teach::<Sides>(one, 40 * SETTLED);
        }
        assert_eq!(cells.read(one).0, i32::from(i16::MAX));
        assert!(Cells::new(false).unwrap().slice().is_empty());
    }

    /// A placement that shares another's cell reads nothing there, and takes
    /// the cell once it has come as often as the other was taught.
    #[test]
    fn a_cell_gives_way_to_a_placement_that_comes_more_often() {
        let cells = Cells::new(true).unwrap();
        let (held, comes) = (5 << 8 | 1, 5 << 8 | 2);
        for _ in 0..3 {
            cells.teach::<Sides>(held, 800);
        }
        let mean = cells.read(held).0;
        for left in [2, 1] {
            cells.teach::<Sides>(comes, -8000);
            assert_eq!(cells.read(comes), (0, 0));
            assert_eq!(cells.read(held), (mean, left));
        }
        cells.teach::<Sides>(comes, -8000);
        assert_eq!(cells.read(comes), (-8000 / (CELLS * FIRST), 1));
        assert_eq!(cells.read(held), (0, 0));
    }

    fn random() -> impl FnMut() -> u32 {
        let mut seed = 123_456_789u32;
        move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        }
    }

    /// The original one-place-at-a-time rule, including division and the
    /// order of lessons when places coincide, compared with a whole lesson.
    #[test]
    fn lessons_match_individual_divisions() {
        fn check<M: Marks>(mut places: M::Places) {
            let cells = Cells::few().unwrap();
            let mut next = random();
            // Eight slots force collisions, both with and without a tag match.
            for _ in 0..10_000 {
                let mut words = [0; 8].map(|_| next());
                for (cell, &word) in cells.slice().iter().zip(&words) {
                    cell.store(word, Relaxed);
                }
                let slot = |place: u32| (place >> 8) as usize & 7;
                let moved = next() as i32 >> 14;
                let mut miss = moved;
                for place in places.as_mut() {
                    // Vary a bit that the small table masks off, too.
                    *place = (next() & (7 | 1 << super::FEW)) << 8;
                    let word = words[slot(*place)];
                    if next() & 1 == 0 {
                        *place |= word >> 24;
                        miss -= i32::from(word as i16);
                    } else {
                        *place |= (word >> 24) ^ 1;
                    }
                }
                for &place in places.as_ref() {
                    let word = &mut words[slot(place)];
                    let count = (*word >> 16 & 0xff) as i32;
                    let own = *word >> 24 == place & 0xff;
                    if !own && count > 1 {
                        *word -= 1 << 16;
                        continue;
                    }
                    let count = if own { count } else { 0 };
                    let mean = if own { i32::from(*word as i16) } else { 0 };
                    let mean = mean + miss / (M::CELLS * (M::FIRST + count));
                    let mean = mean.clamp(i16::MIN.into(), i16::MAX.into()) as u16;
                    let count = (count + 1).min(LAST - M::FIRST);
                    *word = place << 24 | (count as u32) << 16 | u32::from(mean);
                }
                cells.teach_all::<M>(places, moved);
                for (cell, &word) in cells.slice().iter().zip(&words) {
                    assert_eq!(cell.load(Relaxed), word);
                }
            }
        }
        check::<Sides>([0; 3]);
        check::<Siege<3>>([0; 3]);
        check::<Siege<4>>([0; 4]);
    }

    #[test]
    fn new_children_match_the_plain_rule() {
        let root = from_fen("rn2k3/3p4/8/8/8/8/P6P/1N2K2R w - - 0 1").unwrap();
        let mut search = Dfpn::<variant::Atomic>::for_rules(Color::White, (1, 1), 1).unwrap();
        let mut children = foreseen(&mut search, &root, Kind::Attack);
        let before = root.siege::<4>(Color::Black);
        let after = root.siege_after(Color::Black, before);
        let mut next = random();
        let log = |n: u32| ((n as f32).to_bits() >> 13) as i32;
        let number = |n: i32| {
            let bits = n.clamp(127 << 10, 151 << 10) as u32;
            (f32::from_bits(bits << 13) + 0.5) as u32
        };
        for _ in 0..1000 {
            for child in &mut children {
                child.fresh = next() >> 30 != 0;
                let mut n = || 1 + (next() & ((1 << (1 + next() % 24)) - 1));
                child.value.numbers = Numbers {
                    proof: n(),
                    disproof: n(),
                };
            }
            search.recall(&root, Kind::Attack, &children);
            let cells = &search.store.cells;
            for (_, places) in &search.var.lessons.places {
                for &place in places {
                    let word = if next() & 4 != 0 {
                        place << 24 | (next() & 0xff_ffff)
                    } else {
                        next()
                    };
                    super::at(cells.slice(), place).store(word, Relaxed);
                }
            }
            let mut plain = children.clone();
            for child in plain.iter_mut().filter(|child| child.fresh) {
                let places = after(child.m).places(&before, Kind::Attack);
                let value = &mut child.value;
                let (a, b) = (log(value.numbers.proof), log(value.numbers.disproof));
                value.began = began(a - b);
                let by = (cells.say::<Siege<4>>(&places) / 2).clamp(-MOST, MOST);
                value.numbers.proof = number(a + by);
                value.numbers.disproof = number(b - by);
            }
            search.foresee(&mut children);
            assert_eq!(numbers(&children), numbers(&plain));
            for (child, expected) in children.iter().zip(plain) {
                assert_eq!(child.value.began, expected.value.began);
            }
        }
    }

    /// The proof and disproof number the children in the next tests start with.
    const GIVEN: (u32, u32) = (40, 60);
    /// The nodes of a visit in them that just teaches.
    const WORTH: u64 = <variant::Antichess as Rules>::TEACHES_FROM;

    /// The new children of the attacker's position `pos` after moves of this
    /// kind.
    fn foreseen<R: Rules>(search: &mut Dfpn<R>, pos: &R::Board, kind: Kind) -> Vec<Child> {
        let mover = pos.mover_for(true, true);
        let mut listed = Vec::new();
        search.list(pos, &mover, u32::MAX, &mut listed, |_| Take::List);
        let mut children: Vec<Child> = listed
            .iter()
            .map(|entry| search.child(pos, entry, true, u32::MAX))
            .collect();
        for child in &mut children {
            assert!(child.fresh);
            (child.value.numbers.proof, child.value.numbers.disproof) = GIVEN;
        }
        search.embark(pos);
        search.recall(pos, kind, &children);
        search.foresee(&mut children);
        children
    }

    fn numbers(children: &[Child]) -> Vec<(u32, u32)> {
        let numbers = children.iter().map(|child| child.value.numbers);
        numbers.map(|n| (n.proof, n.disproof)).collect()
    }

    /// A visit of so many nodes to a child of the attacker's position `pos`,
    /// which began so and is left at these numbers.
    fn visit<R: Rules>(
        search: &mut Dfpn<R>,
        pos: &R::Board,
        (m, began): (Move, u8),
        nodes: u64,
        (proof, disproof): (u32, u32),
    ) {
        search.descend(pos, 0, m, began);
        assert_eq!(search.began(1), began);
        let value = Value {
            began,
            ..Value::open(Numbers { proof, disproof })
        };
        search.learn(0, Kind::Attack, nodes, value);
    }

    /// A position's new children start as they are given while nothing is
    /// taught. Once visits say that one is harder to win than it was at first,
    /// those with its placements start harder too, wherever they come up, and
    /// in no other kind of move.
    #[test]
    fn a_lesson_moves_the_placements_it_taught() {
        let root: <variant::Antichess as Rules>::Pos =
            parse_fen("8/4r3/8/8/8/2N5/7P/8 w - - 0 1").unwrap();
        let pos = Position::<Anti>::of(&root);
        let mut search = Dfpn::<variant::Antichess>::for_rules(Color::White, (1, 1), 1).unwrap();
        let untaught = foreseen(&mut search, &pos, Kind::Attack);
        assert!(numbers(&untaught).iter().all(|&numbers| numbers == GIVEN));
        let (first, start) = (untaught[0].m, untaught[0].value.began);
        // The first lesson sets what is usual.
        visit(&mut search, &pos, (first, start), WORTH, (80, 60));
        // Too short a visit teaches nothing, nor one to a position whose start
        // is not known.
        visit(&mut search, &pos, (first, start), WORTH - 1, (1200, 30));
        visit(&mut search, &pos, (first, 0), WORTH, (1200, 30));
        let untaught = numbers(&foreseen(&mut search, &pos, Kind::Attack));
        assert!(untaught.iter().all(|&numbers| numbers == GIVEN));
        visit(&mut search, &pos, (first, start), WORTH, (1200, 30));
        let taught = foreseen(&mut search, &pos, Kind::Attack);
        // They still began with what they were given.
        assert!(taught.iter().all(|child| child.value.began == start));
        let taught = numbers(&taught);
        assert!(taught[0].0 > 40 && taught[0].1 < 60, "{taught:?}");
        // The others share Black's placement alone, and move by less.
        for other in &taught[1..] {
            assert!(other.0 > 40 && other.0 < taught[0].0, "{taught:?}");
        }
        // A later visit teaches the whole change again.
        visit(&mut search, &pos, (first, start), WORTH, (1200, 30));
        let again = numbers(&foreseen(&mut search, &pos, Kind::Attack));
        assert!(again[0].0 > taught[0].0, "{again:?} {taught:?}");
        let plain = numbers(&foreseen(&mut search, &pos, Kind::Plain));
        assert!(plain.iter().all(|&numbers| numbers == GIVEN));
        search.clear();
        let cleared = numbers(&foreseen(&mut search, &pos, Kind::Attack));
        assert!(cleared.iter().all(|&numbers| numbers == GIVEN));
    }

    /// A chess search notes how its positions begin and learns from the first
    /// node on, but starts them as they are given until it has gone on for a
    /// while.
    #[test]
    fn chess_learns_before_it_acts_on_it() {
        type Chess = variant::Chess;
        const AFTER: u64 = <Chess as Rules>::LEARNS_AFTER;
        let root = parse_fen("4k3/8/8/8/8/2N5/7P/4K3 w - - 0 1").unwrap();
        let pos = <Chess as Rules>::Board::of(&root);
        let mut search = Dfpn::<Chess>::for_rules(Color::White, (1, 1), 1).unwrap();
        let children = foreseen(&mut search, &pos, Kind::Attack);
        let taught = (children[0].m, children[0].value.began);
        assert_ne!(taught.1, 0);
        visit(&mut search, &pos, taught, WORTH, (80, 60));
        visit(&mut search, &pos, taught, WORTH, (1200, 30));
        search.nodes = AFTER - 1;
        let early = foreseen(&mut search, &pos, Kind::Attack);
        assert!(numbers(&early).iter().all(|&numbers| numbers == GIVEN));
        search.nodes = AFTER;
        let late = foreseen(&mut search, &pos, Kind::Attack);
        assert!(late.iter().all(|child| child.value.began == taught.1));
        assert!(numbers(&late)[0].0 > 40 && numbers(&late)[0].1 < 60);
        // However hard its positions prove, new ones look at most twice as
        // hard. Easier ones have only the limit of all games.
        for _ in 0..3 {
            visit(&mut search, &pos, taught, WORTH, (1 << 20, 1));
        }
        let hard = foreseen(&mut search, &pos, Kind::Attack);
        assert_eq!(numbers(&hard)[0], (80, 30));
        for _ in 0..6 {
            visit(&mut search, &pos, taught, WORTH, (1, 1 << 20));
        }
        let easy = foreseen(&mut search, &pos, Kind::Attack);
        assert!(numbers(&easy)[0].0 <= 40 / 8, "{:?}", numbers(&easy));
    }

    /// A checkpoint's lessons come back as they were, and are refused with a
    /// count that no search keeps.
    #[test]
    fn a_checkpoint_keeps_the_lessons_counts_in_range() {
        let kept: Lessons<Sides> = Lessons {
            usual: [-3, 0, 70_000],
            given: [1, 0, USUAL],
            ..Lessons::default()
        };
        let mut written = Vec::new();
        kept.write(&mut written).unwrap();
        let mut read: Lessons<Sides> = Lessons::default();
        read.read(&mut written.as_slice()).unwrap();
        assert_eq!((read.usual, read.given), (kept.usual, kept.given));
        for given in [-1, USUAL + 1] {
            written[12..16].copy_from_slice(&given.to_le_bytes());
            assert!(read.read(&mut written.as_slice()).is_err(), "{given}");
        }
    }

    /// Antichess's cells: each side's placement with the other's material, and
    /// the last two moves, wherever the rest stands. Each kind of move has cells
    /// of its own.
    #[test]
    fn antichess_tells_its_positions_apart() {
        let places = |board: &str, line: &str, kind| {
            let root: <variant::Antichess as Rules>::Pos =
                parse_fen(&format!("{board} w - - 0 1")).unwrap();
            let mut pos = Position::<Anti>::of(&root);
            let (mut before, mut sides) = (Sides::default(), pos.sides());
            for uci in line.split(' ') {
                let square = |at: &str| at.parse().unwrap();
                let m = Move::normal(square(&uci[..2]), square(&uci[2..]));
                (before, sides) = (sides, pos.sides_after(&sides, m));
                pos = pos.play(m);
            }
            sides.places(&before, kind)
        };
        let board = "1n6/3p4/8/8/8/8/P6P/6N1";
        let told = places(board, "a2a3 b8c6 g1h3", Kind::Attack);
        let same = |board, line| {
            let other = places(board, line, Kind::Attack);
            [0, 1, 2].map(|cell| other[cell] == told[cell])
        };
        assert_eq!(same(board, "a2a4 b8c6 g1h3"), [true, false, true]);
        assert_eq!(same(board, "a2a3 b8a6 g1h3"), [false, true, false]);
        assert_eq!(same(board, "g1h3 b8c6 a2a3"), [true, true, false]);
        // A move that takes is another one, and so is what is left.
        let taken = "1n6/3p4/8/8/8/7p/P6P/6N1";
        assert_eq!(same(taken, "a2a3 b8c6 g1h3"), [true, true, false]);
        let kinds = [Kind::Defence, Kind::Attack, Kind::Plain];
        let all = kinds.map(|kind| places(board, "a2a3 b8c6 g1h3", kind));
        let all = all.concat().into_iter().collect::<HashSet<_>>();
        assert_eq!(all.len(), 9);
    }

    /// Atomic's cells: the last two moves, the last move with what stands
    /// around the defender's king, the defender's pieces, and the last move
    /// with where the attacker stands, wherever the rest stands. Each kind of
    /// move has cells of its own.
    #[test]
    fn atomic_tells_its_positions_apart() {
        let places = |line: &str, kind| {
            let mut pos = from_fen("rn2k3/3p4/8/8/8/8/P6P/1N2K2R w - - 0 1").unwrap();
            let (mut before, mut siege) = (Siege::<4>::default(), pos.siege(Color::Black));
            for uci in line.split(' ') {
                let square = |at: &str| at.parse().unwrap();
                let m = Move::normal(square(&uci[..2]), square(&uci[2..]));
                (before, siege) = (siege, pos.siege_after(Color::Black, siege)(m));
                pos = pos.play(m);
            }
            siege.places(&before, kind)
        };
        let told = places("a2a3 b8c6 h2h3", Kind::Attack);
        let same = |line| {
            let other = places(line, Kind::Attack);
            [0, 1, 2, 3].map(|cell| other[cell] == told[cell])
        };
        assert_eq!(same("a2a4 b8c6 h2h3"), [true, true, true, false]);
        assert_eq!(same("a2a3 b8a6 h2h3"), [false, true, false, true]);
        assert_eq!(same("a2a3 b8c6 h2h4"), [false, false, true, false]);
        assert_eq!(same("a2a3 d7d5 h1g1 b8c6 h2h3"), [true, false, true, false]);
        let kinds = [Kind::Defence, Kind::Attack, Kind::Plain];
        let all = kinds.map(|kind| places("a2a3 b8c6 h2h3", kind)).concat();
        assert_eq!(all.into_iter().collect::<HashSet<_>>().len(), 12);
    }

    /// A position that a search visits keeps the balance it began at, and has
    /// taught its cells, by the kind of its last move.
    fn teaches<R: Rules>(fen: &str) {
        let root: R::Pos = parse_fen(fen).unwrap();
        let mut search = Dfpn::<R>::for_rules(Color::White, (1, 1), 1).unwrap();
        search.set_limit(4000);
        assert_eq!(search.solve(&root), None);
        let root = R::Board::of(&root);
        let marks = R::marks(&root, Color::White);
        let (mut taught, mut seen) = ([0; 3], HashSet::new());
        let mut lines = vec![(root, marks, true)];
        while let Some((pos, before, attacking)) = lines.pop() {
            let mover = pos.mover_for(attacking, true);
            let marks_after = R::marks_after(&pos, Color::White, before);
            let mut listed = Vec::new();
            search.list(&pos, &mover, u32::MAX, &mut listed, |_| Take::List);
            for entry in &listed {
                let child = search.child(&pos, entry, attacking, u32::MAX);
                if child.fresh || !child.is_open() || !seen.insert(child.hash) {
                    continue;
                }
                assert_ne!(child.value.began, 0);
                let plain = attacking && R::Board::plain(&mover, child.m);
                let kind = Kind::of(attacking, plain);
                let marks = marks_after(child.m);
                let places = marks.places(&before, kind);
                let taught_there = |&place: &u32| search.store.cells.read(place).1 > 0;
                taught[kind as usize] += usize::from(places.as_ref().iter().any(taught_there));
                lines.push((pos.play(child.m), marks, !attacking));
            }
        }
        assert!(
            taught.iter().all(|&count| count > 100),
            "{}: {taught:?}",
            R::NAME
        );
    }

    #[test]
    fn a_search_teaches_the_positions_it_visits() {
        teaches::<variant::Antichess>("8/1p4k1/8/8/8/8/P4R2/3N4 w - - 0 1");
        let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        teaches::<variant::Atomic>(start);
        teaches::<variant::Chess>(start);
    }
}
