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
//! machine.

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
    type Places: AsRef<[u32]> + Copy + Send;
    /// How many cells a position has.
    const CELLS: i32 = (size_of::<Self::Places>() / size_of::<u32>()) as i32;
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

/// What the positions searched have taught. A cell holds the mean of its
/// lessons in its low half, in 1024ths of an octave, how many they are in the
/// next byte, and the last byte of the hash of what it is of above them. With
/// them, the mask that a place's hash finds its cell by.
pub(super) struct Cells(Vec<AtomicU32>, usize);

impl Cells {
    /// The cells of a game that learns, all untaught, and none for another.
    pub(super) fn new(learns: bool) -> Result<Cells, TryReserveError> {
        let cells = large(if learns { 1 << BITS } else { 0 })?;
        Ok(Cells(cells, (1 << BITS) - 1))
    }

    /// Few cells, for a search of a few hundred nodes, which take no time to
    /// clear.
    pub(super) fn few() -> Result<Cells, TryReserveError> {
        Ok(Cells(large(1 << FEW)?, (1 << FEW) - 1))
    }

    pub(super) fn clear(&mut self) {
        zero(&mut self.0);
    }

    /// Writes every cell to a checkpoint stream.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn write(&self, out: &mut impl Write) -> io::Result<()> {
        for cells in self.0.chunks(1024) {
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
        for cells in self.0.chunks_mut(1024) {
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

    /// The cell of a place: the last byte of its hash tells it from the others
    /// that share the cell.
    fn at(&self, place: u32) -> &AtomicU32 {
        &self.0[(place >> 8) as usize & self.1]
    }

    /// The mean of what a place was taught, and how many lessons.
    fn read(&self, place: u32) -> (i32, i32) {
        let cell = self.at(place).load(Relaxed);
        if cell >> 24 != place & 0xff {
            return (0, 0);
        }
        (i32::from(cell as i16), (cell >> 16 & 0xff) as i32)
    }

    /// The sum of what a position's places were taught.
    #[inline(always)]
    fn say<M: Marks>(&self, places: &M::Places) -> i32 {
        let means = places.as_ref().iter().map(|&place| self.read(place).0);
        means.sum()
    }

    /// Moves a place's cell by its share of what a position's cells together
    /// missed. Another place's cell loses a lesson instead, until none is
    /// left.
    fn teach<M: Marks>(&self, place: u32, miss: i32) {
        let at = self.at(place);
        let cell = at.load(Relaxed);
        let others = cell >> 16 & 0xff;
        if cell >> 24 != place & 0xff && others > 1 {
            at.store(cell - (1 << 16), Relaxed);
            return;
        }
        let (mean, lessons) = self.read(place);
        let mean = mean + miss / (M::CELLS * (M::FIRST + lessons));
        let mean = mean.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        let lessons = (lessons + 1).min(LAST - M::FIRST) as u32;
        let cell = (place & 0xff) << 24 | lessons << 16 | u32::from(mean as u16);
        at.store(cell, Relaxed);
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
    places: Vec<M::Places>,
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
    ((number as f32).to_bits() >> 13) as i32
}

/// The number of a logarithm, from 1 to 2^24.
fn number(log: i32) -> u32 {
    let log = log.clamp(127 << 10, (127 + 24) << 10);
    (f32::from_bits((log as u32) << 13) + 0.5) as u32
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
        let fresh = children.iter().filter(|child| child.fresh);
        let places = fresh.map(|child| after(child.m).places(&marks, kind));
        lessons.places.extend(places);
        let cells = &self.store.cells;
        for places in &lessons.places {
            for &place in places.as_ref() {
                prefetch(cells.at(place));
            }
        }
    }

    /// Notes how the new children begin, and moves their starting numbers as
    /// the cells say that `recall` found, if the search acts on them yet.
    #[inline(always)]
    pub(super) fn foresee(&mut self, children: &mut [Child]) {
        let (cells, places) = (&self.store.cells, &self.var.lessons.places);
        let fresh = children.iter_mut().filter(|child| child.fresh);
        if places.is_empty() {
            for child in fresh {
                child.value.began = began(balance(child.value.numbers));
            }
            return;
        }
        for (child, places) in fresh.zip(places) {
            let Value { numbers, began, .. } = &mut child.value;
            let (proof, disproof) = (log(numbers.proof), log(numbers.disproof));
            *began = self::began(proof - disproof);
            let by = (cells.say::<R::Marks>(places) / 2).clamp(-MOST, MOST.min(R::HARDER));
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
        *given = (*given + 1).min(USUAL);
        *usual += (moved * FINE - *usual) / *given;
        let cells = &self.store.cells;
        let [before, after] = [level, level + 1].map(|level| &lessons.line[level].marks);
        let places = after.places(before, kind);
        let miss = moved - *usual / FINE - cells.say::<R::Marks>(&places);
        for &place in places.as_ref() {
            cells.teach::<R::Marks>(place, miss);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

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
        assert!(Cells::new(false).unwrap().0.is_empty());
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
