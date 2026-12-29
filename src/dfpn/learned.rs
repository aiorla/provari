//! What a search learns of its own starting numbers, for a game that asks
//! for it (`Rules::LEARNS`).
//!
//! A new position starts from the numbers its rules and its guide give it,
//! and the search then finds how far off they were. Positions that share one
//! side's placement, wherever the other side stands, tend to be off the same
//! way. So each time the search returns from a position, how far its balance
//! has moved since it was new, its proof number over its disproof number,
//! teaches two cells: one for the attacker's placement and the defender's
//! material, one for the reverse. A new position then starts with its balance
//! moved as its own two cells together say. Chess engines correct their
//! evaluations by the pawn structure and by each side's pieces in the same
//! way.
//!
//! The cells hold what moved beyond what is usual for a move of its kind, so
//! that a placement not seen yet changes nothing. Threads that search
//! together share them. A long search meets more placements than there are
//! cells: each names the one it is of, and gives way once others have come to
//! it as often as it was taught. The arithmetic is exact, so that a search
//! learns the same on every machine.

use std::collections::TryReserveError;
#[cfg(not(target_arch = "wasm32"))]
use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use super::{Child, Dfpn, Numbers, Value};
use crate::board::Move;
use crate::chess::Rules;
use crate::chess::position::Placement;
use crate::table::{large, prefetch, zero};

/// The cells are 2 to this many, 4 MB. After 60M nodes a search finds 62% of
/// the placements it asks for in them, and in a quarter as many cells 56%. In
/// searches of a million nodes the number makes no difference.
const BITS: u32 = 20;

/// The nodes a visit to a position takes, at least, to teach.
const WORTH: u64 = 8;

/// How far a settled position's balance counts as moved, in 1024ths of an
/// octave: a factor of 2^20.
const SETTLED: i32 = 20 << 10;

/// The most each number is moved by, in 1024ths of an octave: 20 times.
const MOST: i32 = 4426;

/// The first lesson moves a placement's two cells by a 4th of what they
/// missed together, half each, the next by a 5th, and so on down to a 20th.
const FIRST: i32 = 4;
const LAST: i32 = 20;

/// How far a balance usually moves is a mean of this many lessons, at most,
/// in 256ths of the 1024ths.
const USUAL: i32 = 4096;
const FINE: i32 = 256;

/// The kinds of moves that lead to a position, each with cells of its own:
/// the defender's, the attacker's, and those the attacker holds back.
#[derive(Clone, Copy)]
pub(super) enum Kind {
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

/// What the placements have taught. A cell holds the mean of its lessons in
/// its low half, in 1024ths of an octave, how many they are in the next byte,
/// and the last byte of its placement's hash above them.
pub(super) struct Cells(Vec<AtomicU32>);

impl Cells {
    /// The cells of a game that learns, all untaught, and none for another.
    pub(super) fn new(learns: bool) -> Result<Cells, TryReserveError> {
        Ok(Cells(large(if learns { 1 << BITS } else { 0 })?))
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

    /// The cell of a placement: the last byte of its hash tells it from the
    /// others that share the cell.
    fn at(&self, place: u32) -> &AtomicU32 {
        &self.0[(place >> 8) as usize]
    }

    /// The mean of what a placement was taught, and how many lessons.
    fn read(&self, place: u32) -> (i32, i32) {
        let cell = self.at(place).load(Relaxed);
        if cell >> 24 != place & 0xff {
            return (0, 0);
        }
        (i32::from(cell as i16), (cell >> 16 & 0xff) as i32)
    }

    /// Moves a placement's cell by its share of what the two together missed.
    /// Another placement's cell loses a lesson instead, until none is left.
    fn teach(&self, place: u32, miss: i32) {
        let at = self.at(place);
        let cell = at.load(Relaxed);
        let others = cell >> 16 & 0xff;
        if cell >> 24 != place & 0xff && others > 1 {
            at.store(cell - (1 << 16), Relaxed);
            return;
        }
        let (mean, lessons) = self.read(place);
        let mean = mean + miss / (2 * (FIRST + lessons));
        let mean = mean.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        let lessons = (lessons + 1).min(LAST - FIRST) as u32;
        let cell = (place & 0xff) << 24 | lessons << 16 | u32::from(mean as u16);
        at.store(cell, Relaxed);
    }
}

/// A position on the search's line: each side's placement, and the balance
/// it started from (`began`), or 0 if not known.
struct Level {
    sides: [Placement; 2],
    began: u8,
}

/// What a thread keeps to teach the cells: its line, the cells of the new
/// positions it scores, and how far a balance usually moves, by kind.
#[derive(Default)]
pub(super) struct Lessons {
    line: Vec<Level>,
    places: Vec<[u32; 2]>,
    usual: [i32; 3],
    given: [i32; 3],
}

impl Lessons {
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

/// The cells of a position after a move of this kind, from each side's
/// placement.
fn places(sides: &[Placement; 2], kind: Kind) -> [u32; 2] {
    [0, 1].map(|side| place(side, &sides[side], &sides[1 - side], kind))
}

/// The hash of one side's placement, with the other's material: a cell's
/// number and the byte that names the placement there.
fn place(side: usize, own: &Placement, other: &Placement, kind: Kind) -> u32 {
    let which = (2 * kind as usize + side) as u64;
    let material = other
        .material
        .wrapping_add(which)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mixed = (own.squares ^ material ^ material >> 32).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    (mixed >> (64 - 8 - BITS)) as u32
}

impl<R: Rules> Dfpn<'_, R> {
    /// Starts the line at the root.
    pub(super) fn embark(&mut self, root: &R::Board) {
        let line = &mut self.var.lessons.line;
        line.clear();
        line.push(Level {
            sides: R::placements(root),
            began: 0,
        });
    }

    /// Takes the line on from `pos`, at `level`, by a move to a position that
    /// began so.
    #[inline(always)]
    pub(super) fn descend(&mut self, pos: &R::Board, level: usize, m: Move, began: u8) {
        let line = &mut self.var.lessons.line;
        line.truncate(level + 1);
        let sides = R::placements_after(pos, &line[level].sides, m);
        line.push(Level { sides, began });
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
        let lessons = &mut self.var.lessons;
        let sides = &lessons.line[self.path.len()].sides;
        debug_assert_eq!(*sides, R::placements(pos));
        let cells = &self.store.cells;
        lessons.places.clear();
        for child in children.iter().filter(|child| child.fresh) {
            let places = places(&R::placements_after(pos, sides, child.m), kind);
            for place in places {
                prefetch(cells.at(place));
            }
            lessons.places.push(places);
        }
    }

    /// Notes how the new children that `recall` found the cells of begin, and
    /// moves their starting numbers as the cells say.
    #[inline(always)]
    pub(super) fn foresee(&mut self, children: &mut [Child]) {
        let cells = &self.store.cells;
        let fresh = children.iter_mut().filter(|child| child.fresh);
        for (child, places) in fresh.zip(&self.var.lessons.places) {
            let Value { numbers, began, .. } = &mut child.value;
            let (proof, disproof) = (log(numbers.proof), log(numbers.disproof));
            *began = self::began(proof - disproof);
            let [one, two] = places.map(|place| cells.read(place).0);
            let by = ((one + two) / 2).clamp(-MOST, MOST);
            numbers.proof = number(proof + by);
            numbers.disproof = number(disproof - by);
        }
    }

    /// Teaches the cells of the position below `level`, where the search was
    /// for so many nodes, how far its balance has moved since it began.
    #[inline(always)]
    pub(super) fn learn(&mut self, level: usize, kind: Kind, nodes: u64, value: Value) {
        if nodes >= WORTH && value.began != 0 && !self.stopped {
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
        let places = places(&lessons.line[level + 1].sides, kind);
        let [one, two] = places.map(|place| cells.read(place).0);
        let miss = moved - *usual / FINE - (one + two);
        for place in places {
            cells.teach(place, miss);
        }
    }
}

#[cfg(test)]
mod tests {
    use shakmaty::Color;
    use shakmaty::variant::Antichess;

    use super::super::{Child, Dfpn, Numbers, Value};
    use super::{
        Cells, FIRST, Kind, LAST, Lessons, MOST, SETTLED, USUAL, WORTH, began, log, number, places,
        start,
    };
    use crate::chess::position::{Anti, Position};
    use crate::chess::{Play as _, Rules as _, Take, parse_fen};
    use crate::variant;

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
    /// same lesson again and again brings two cells to say it together.
    #[test]
    fn cells_learn_what_they_are_taught() {
        let cells = Cells::new(true).unwrap();
        let (one, two) = (5 << 8 | 1, 9 << 8 | 7);
        assert_eq!(cells.read(one), (0, 0));
        cells.teach(one, 8000);
        assert_eq!(cells.read(one), (8000 / (2 * FIRST), 1));
        for _ in 0..200 {
            let told = cells.read(one).0 + cells.read(two).0;
            for place in [one, two] {
                cells.teach(place, -6000 - told);
            }
        }
        let told = cells.read(one).0 + cells.read(two).0;
        assert!((told + 6000).abs() <= 2 * LAST, "{told}");
        assert_eq!(cells.read(one).1, LAST - FIRST);
        // What a cell holds is bounded.
        for _ in 0..1000 {
            cells.teach(one, 40 * SETTLED);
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
            cells.teach(held, 800);
        }
        let mean = cells.read(held).0;
        for left in [2, 1] {
            cells.teach(comes, -8000);
            assert_eq!(cells.read(comes), (0, 0));
            assert_eq!(cells.read(held), (mean, left));
        }
        cells.teach(comes, -8000);
        assert_eq!(cells.read(comes), (-8000 / (2 * FIRST), 1));
        assert_eq!(cells.read(held), (0, 0));
    }

    /// A position's new children start as they are given while nothing is
    /// taught. Once visits say that one is harder to win than it was at first,
    /// those with its placements start harder too, wherever they come up, and
    /// in no other kind of move.
    #[test]
    fn a_lesson_moves_the_placements_it_taught() {
        const GIVEN: (u32, u32) = (40, 60);
        let root: Antichess = parse_fen("8/4r3/8/8/8/2N5/7P/8 w - - 0 1").unwrap();
        let pos = Position::<Anti>::of(&root);
        let mut search = Dfpn::<variant::Antichess>::for_rules(Color::White, (1, 1), 1).unwrap();
        // The new children of `pos` after a move of this kind.
        let foreseen = |search: &mut Dfpn<variant::Antichess>, kind| -> Vec<Child> {
            let mover = pos.mover_for(true, true);
            let mut listed = Vec::new();
            search.list(&pos, &mover, u32::MAX, &mut listed, |_| Take::List);
            let mut children: Vec<Child> = listed
                .iter()
                .map(|entry| search.child(&pos, entry, true, u32::MAX))
                .collect();
            for child in &mut children {
                assert!(child.fresh);
                (child.value.numbers.proof, child.value.numbers.disproof) = GIVEN;
            }
            search.embark(&pos);
            search.recall(&pos, kind, &children);
            search.foresee(&mut children);
            children
        };
        let numbers = |children: &[Child]| -> Vec<(u32, u32)> {
            let numbers = children.iter().map(|child| child.value.numbers);
            numbers.map(|n| (n.proof, n.disproof)).collect()
        };
        let untaught = foreseen(&mut search, Kind::Attack);
        assert!(numbers(&untaught).iter().all(|&numbers| numbers == GIVEN));
        // A visit of so many nodes to the first child, which began so and is
        // left at these numbers.
        let (first, start) = (untaught[0].m, untaught[0].value.began);
        let visit = |search: &mut Dfpn<variant::Antichess>, began, nodes, proof, disproof| {
            search.descend(&pos, 0, first, began);
            assert_eq!(search.began(1), began);
            let value = Value {
                began,
                ..Value::open(Numbers { proof, disproof })
            };
            search.learn(0, Kind::Attack, nodes, value);
        };
        // The first lesson sets what is usual.
        visit(&mut search, start, WORTH, 80, 60);
        // Too short a visit teaches nothing, nor one to a position whose start
        // is not known.
        visit(&mut search, start, WORTH - 1, 1200, 30);
        visit(&mut search, 0, WORTH, 1200, 30);
        let untaught = numbers(&foreseen(&mut search, Kind::Attack));
        assert!(untaught.iter().all(|&numbers| numbers == GIVEN));
        visit(&mut search, start, WORTH, 1200, 30);
        let taught = foreseen(&mut search, Kind::Attack);
        // They still began with what they were given.
        assert!(taught.iter().all(|child| child.value.began == start));
        let taught = numbers(&taught);
        assert!(taught[0].0 > 40 && taught[0].1 < 60, "{taught:?}");
        // The others share Black's placement alone, and move by less.
        for other in &taught[1..] {
            assert!(other.0 > 40 && other.0 < taught[0].0, "{taught:?}");
        }
        // A later visit teaches the whole change again.
        visit(&mut search, start, WORTH, 1200, 30);
        let again = numbers(&foreseen(&mut search, Kind::Attack));
        assert!(again[0].0 > taught[0].0, "{again:?} {taught:?}");
        let plain = numbers(&foreseen(&mut search, Kind::Plain));
        assert!(plain.iter().all(|&numbers| numbers == GIVEN));
        search.clear();
        let cleared = numbers(&foreseen(&mut search, Kind::Attack));
        assert!(cleared.iter().all(|&numbers| numbers == GIVEN));
    }

    /// A checkpoint's lessons come back as they were, and are refused with a
    /// count that no search keeps.
    #[test]
    fn a_checkpoint_keeps_the_lessons_counts_in_range() {
        let kept = Lessons {
            usual: [-3, 0, 70_000],
            given: [1, 0, USUAL],
            ..Lessons::default()
        };
        let mut written = Vec::new();
        kept.write(&mut written).unwrap();
        let mut read = Lessons::default();
        read.read(&mut written.as_slice()).unwrap();
        assert_eq!((read.usual, read.given), (kept.usual, kept.given));
        for given in [-1, USUAL + 1] {
            written[12..16].copy_from_slice(&given.to_le_bytes());
            assert!(read.read(&mut written.as_slice()).is_err(), "{given}");
        }
    }

    /// A position that a search visits keeps the balance it began at, and has
    /// taught the cells of its own placements, by the kind of its last move.
    #[test]
    fn a_search_teaches_the_positions_it_visits() {
        let root: Antichess = parse_fen("8/1p4k1/8/8/8/8/P4R2/3N4 w - - 0 1").unwrap();
        let mut search = Dfpn::<variant::Antichess>::for_rules(Color::White, (1, 1), 1).unwrap();
        search.set_limit(4000);
        assert_eq!(search.solve(&root), None);
        let (mut taught, mut seen) = ([0; 3], std::collections::HashSet::new());
        let mut lines = vec![(Position::<Anti>::of(&root), true)];
        while let Some((pos, attacking)) = lines.pop() {
            let mover = pos.mover_for(attacking, true);
            let mut listed = Vec::new();
            search.list(&pos, &mover, u32::MAX, &mut listed, |_| Take::List);
            for entry in &listed {
                let child = search.child(&pos, entry, attacking, u32::MAX);
                if child.fresh || !child.is_open() || !seen.insert(child.hash) {
                    continue;
                }
                assert_ne!(child.value.began, 0);
                let plain = attacking && Position::<Anti>::plain(&mover, child.m);
                let kind = Kind::of(attacking, plain);
                let after = pos.play(child.m);
                let sides = variant::Antichess::placements(&after);
                let read = |place| search.store.cells.read(place).1;
                taught[kind as usize] += usize::from(places(&sides, kind).map(read) != [0, 0]);
                lines.push((after, !attacking));
            }
        }
        assert!(taught.iter().all(|&count| count > 100), "{taught:?}");
    }
}
