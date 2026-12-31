//! Distances to a win from tables: in how many moves a side wins with best play,
//! as the game goes without the 50-move rule.
//!
//! The searches of Antichess and Atomic settle positions by them (`settle`), and
//! a proof's writer plays the wins they give out (`chess::format`), so that a proof
//! needs none to be checked.
//!
//! A table is a file for one ending, such as `KRPvK.antichess.dtw.vbt`. Its
//! format is that of varibases, whose reader `varibases` is, unchanged. Its
//! tables that only tell who wins (`wdl`) are no use here. A table leaves out
//! what some moves settle, captures above all, and a lookup asks what each of
//! those leads to (`Tabled::value`).

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::marker::PhantomData;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::chess::LAST_COUNTER;
use crate::chess::position::{self, Position};

use varibases::{Counts, Kind, MOST_PIECES, file_name, name, upright};

mod antichess;
mod atomic;
pub mod varibases;

/// A game that has such tables, on provari's own board: what they leave to a
/// lookup, and how its games end.
pub trait Tabled: position::Kind {
    /// The game in a table's name.
    const GAME: &'static str;
    /// Whether each side has one king, always.
    const ROYAL: bool;
    /// Whether it is the winner who makes a game's last move.
    const WINNER_ENDS: bool;

    /// Whether the tables could tell a position, by its pieces.
    fn holds(set: &Set, pos: &Position<Self>) -> bool;

    /// The value of a position that the tables could tell: from its own, and
    /// from those of the moves that this leaves out.
    fn value(set: &Set, pos: &Position<Self>) -> Option<u8>;

    /// The endings that one's captures and promotions lead to. Some come more
    /// than once, and with their sides in any order.
    fn next(counts: &Counts) -> Vec<Counts>;
}

/// The value of a position is in how many moves its side to move wins, up to
/// `LONGEST`, or `DRAW`, or 255 less the moves in which it loses: the least is
/// the best.
const DRAW: u8 = 128;
/// This win stands for all longer ones too.
const LONGEST: u8 = 126;

/// The value that one of varibases stands for.
#[inline]
fn value(told: u16) -> u8 {
    let moves = (told.wrapping_sub(1) / 2).min(LONGEST.into()) as u8;
    match told {
        0 => DRAW,
        _ if told % 2 == 1 => moves,
        _ => !moves,
    }
}

/// What a value is worth to the side that moves to it.
#[inline]
fn before(value: u8) -> u8 {
    !value + u8::from(value >= DRAW && value != !LONGEST)
}

/// What the tables say of a position, for the side to move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entry {
    /// The side to move wins in so many plies.
    Win(u32),
    /// The side to move loses in so many plies.
    Loss(u32),
    Draw,
}

impl Entry {
    /// What a value stands for, whose moves are those of the side that wins.
    fn of<K: Tabled>(value: u8) -> Entry {
        let less = u32::from(K::WINNER_ENDS);
        match value.cmp(&DRAW) {
            Ordering::Less => Entry::Win((2 * u32::from(value)).saturating_sub(less)),
            Ordering::Equal => Entry::Draw,
            Ordering::Greater => Entry::Loss(2 * u32::from(!value) + 1 - less),
        }
    }
}

/// What a table's entry settles for the attacker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Settled {
    /// Won within `need` attacker moves at 50-move counters up to `limit`.
    Won { need: u32, limit: u32 },
    /// Not won within the moves left, at any counter.
    Refuted,
}

/// What a table's entry for a position settles for the attacker, to move or not,
/// with `budget` attacker moves left and the position's 50-move `counter`:
/// nothing when the search must go on.
pub fn settle(entry: Entry, attacking: bool, counter: u32, budget: u32) -> Option<Settled> {
    // The plies to the attacker's win. A draw or a loss without the 50-move rule
    // is no win with it.
    let plies = match (entry, attacking) {
        (Entry::Win(plies), true) | (Entry::Loss(plies), false) => plies,
        _ => return Some(Settled::Refuted),
    };
    // The attacker's moves in so many plies, the first of them where it is to
    // move.
    let moves = |plies: u32| {
        if attacking {
            plies.div_ceil(2)
        } else {
            plies / 2
        }
    };
    // No win is quicker. Up to 100 plies the tables' depth is the quickest
    // win's, whether they count it within the 50-move rule from counter 0 or
    // without it; beyond, it shows only that every win takes more than 100.
    if moves(plies.min(101)) > budget {
        return Some(Settled::Refuted);
    }
    // Every line then ends before the 50-move rule could draw it, and none
    // repeats a position, as the depth falls with every ply. Further, the
    // search goes on: a win may reset the counter on its way.
    let last = LAST_COUNTER + 1;
    (counter + plies <= last).then(|| Settled::Won {
        need: moves(plies),
        limit: last - plies,
    })
}

/// A game's tables, open for the whole process, which every thread reads at once.
pub struct Tablebases<K>(&'static Set, PhantomData<K>);

impl<K> Copy for Tablebases<K> {}

impl<K> Clone for Tablebases<K> {
    fn clone(&self) -> Self {
        *self
    }
}

pub struct Set {
    /// By `slot`, a key of the pieces and the side to move, and the place in
    /// `sides` with whether to turn the board over for it, or 0.
    slots: Vec<u64>,
    /// Each table's positions with one side to move, with the bytes of its file.
    sides: Vec<Side>,
    /// The endings that have a table.
    names: BTreeSet<String>,
    /// The most pieces that a table holds, and up to how many pieces every
    /// ending has one.
    most: u32,
    whole: u32,
}

type Side = (varibases::Side, &'static Bytes);

/// A table's file, mapped or read into memory.
#[cfg(any(unix, windows))]
type Bytes = memmap2::Mmap;
#[cfg(not(any(unix, windows)))]
type Bytes = Box<[u8]>;

/// The sets this process has opened, each once: a game, its folders and the set.
static OPENED: Mutex<Vec<(&str, Vec<PathBuf>, &Set)>> = Mutex::new(Vec::new());

impl<K: Tabled> Tablebases<K> {
    /// Opens the tables in some folders. To open the same ones again is free.
    pub fn open(dirs: &[PathBuf]) -> Result<Tablebases<K>, String> {
        let mut opened = OPENED.lock().unwrap_or_else(|poison| poison.into_inner());
        let known = |(game, paths, _): &&(&str, Vec<PathBuf>, _)| *game == K::GAME && paths == dirs;
        if let Some(&(_, _, set)) = opened.iter().find(known) {
            return Ok(Tablebases(set, PhantomData));
        }
        let set = Box::leak(Box::new(Set::open::<K>(dirs)?));
        opened.push((K::GAME, dirs.into(), set));
        Ok(Tablebases(set, PhantomData))
    }

    /// The endings that have a table.
    pub fn names(self) -> &'static BTreeSet<String> {
        &self.0.names
    }

    /// Up to how many pieces the tables hold every ending.
    pub fn whole(self) -> u32 {
        self.0.whole
    }

    /// The most pieces that a table holds.
    #[inline]
    pub(crate) fn most(self) -> u32 {
        self.0.most
    }

    /// What the tables say of a position, if they hold it and what the moves
    /// that its own leaves out lead to.
    pub fn probe(self, pos: &K::Shakmaty) -> Option<Entry> {
        self.probe_position(&Position::of(pos))
    }

    /// `probe` for provari's own board.
    #[inline]
    pub fn probe_position(self, pos: &Position<K>) -> Option<Entry> {
        if !K::holds(self.0, pos) {
            return None;
        }
        K::value(self.0, pos).map(Entry::of::<K>)
    }
}

/// Whether a folder holds any of a game's tables.
pub fn dir_has_files<K: Tabled>(dir: &Path) -> std::io::Result<bool> {
    Ok(!files::<K>(dir)?.is_empty())
}

/// The files of a game's tables in a folder.
fn files<K: Tabled>(dir: &Path) -> std::io::Result<Vec<PathBuf>> {
    let end = file_name(K::GAME, &[[0; 6]; 2], Kind::Dtw).split_off(1);
    let ours = |path: &PathBuf| {
        let name = path.file_name().and_then(|name| name.to_str());
        name.is_some_and(|name| name.ends_with(&end))
    };
    let paths = std::fs::read_dir(dir)?.map(|entry| Ok(entry?.path()));
    let files = paths.filter(|path| path.as_ref().map_or(true, ours));
    files.collect()
}

/// The fewest pieces of an ending that has a table.
fn fewest<K: Tabled>() -> u32 {
    if K::ROYAL { 3 } else { 2 }
}

/// How many endings there are of so many pieces.
fn endings<K: Tabled>(pieces: u32) -> usize {
    // The kings aside that each side always has, a side may have none.
    let (pieces, kinds, least) = if K::ROYAL {
        (pieces - 2, 5, 0)
    } else {
        (pieces, 6, 1)
    };
    // In how many ways a side has so many.
    let ways = |count: u32| (1..kinds).fold(1, |ways, kind| ways * (count + kind) / kind) as usize;
    let split = |less: u32| {
        if 2 * less == pieces {
            ways(less) * (ways(less) + 1) / 2
        } else {
            ways(less) * ways(pieces - less)
        }
    };
    (least..=pieces / 2).map(split).sum()
}

/// The place where the search for a key begins, among `1 << bits`.
#[inline]
fn slot(key: u64, bits: u32) -> usize {
    (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - bits)) as usize
}

/// The bits of a slot below its key.
const PLACE: u32 = 26;

impl Set {
    fn open<K: Tabled>(dirs: &[PathBuf]) -> Result<Set, String> {
        let mut set = Set {
            slots: Vec::new(),
            sides: Vec::new(),
            names: BTreeSet::new(),
            most: 0,
            whole: 0,
        };
        let (mut places, mut all, mut by_pieces) = (Vec::new(), Vec::new(), [0; MOST_PIECES + 1]);
        for dir in dirs {
            let files = files::<K>(dir).map_err(|error| format!("{}: {error}", dir.display()))?;
            if files.is_empty() {
                return Err(format!("{} holds no {} tables", dir.display(), K::GAME));
            }
            for path in files {
                let (counts, sides) = open(&path)?;
                // An ending that has two is read from the first.
                if !set.names.insert(name(&counts)) {
                    continue;
                }
                // Each side to move with the first side White, and with it
                // Black.
                let first = set.sides.len();
                for turned in 0..2 {
                    for black in 0..2 {
                        let side = first + (turned ^ black) % sides.len();
                        if sides.len() == 1 && turned != black {
                            continue;
                        }
                        let of = |side: usize| counts[side ^ turned].map(u64::from);
                        places.push((key([of(0), of(1)], black as u64), side << 1 | turned));
                    }
                }
                set.sides.extend(sides);
                let pieces = counts.as_flattened().iter().map(|&count| u32::from(count));
                let pieces = pieces.sum::<u32>();
                all.push((pieces, counts));
                by_pieces[pieces as usize] += 1;
                set.most = set.most.max(pieces);
            }
        }
        let holds_all = |&pieces: &u32| by_pieces[pieces as usize] == endings::<K>(pieces);
        let held = (fewest::<K>()..=set.most).take_while(holds_all);
        set.whole = held.last().unwrap_or(fewest::<K>() - 1);
        // A win that one table tells may go on in any ending that this leads to,
        // and so has its proof.
        for (_, counts) in all.iter().filter(|(pieces, _)| *pieces > set.whole) {
            for next in K::next(counts) {
                let next = name(&upright(&next, 0).0);
                if !set.names.contains(&next) {
                    let name = name(counts);
                    return Err(format!("the table of {name} needs that of {next} too"));
                }
            }
        }
        set.slots = vec![0; (4 * places.len()).next_power_of_two()];
        for (key, place) in places {
            let mut at = slot(key, set.slots.len().ilog2());
            while set.slots[at] != 0 {
                at = (at + 1) % set.slots.len();
            }
            set.slots[at] = key << PLACE | place as u64;
        }
        Ok(set)
    }

    /// What the table of a position says by itself.
    #[inline]
    fn read<K: Tabled>(&self, pos: &Position<K>) -> Option<u8> {
        // White's pieces have the second place in `colors`, a pawn the second
        // in `roles`.
        let of = |side: usize| {
            std::array::from_fn(|kind| {
                let set = pos.roles[kind + 1] & pos.colors[1 - side];
                set.count() as u64
            })
        };
        let key = key([of(0), of(1)], u64::from(pos.turn().is_black()));
        let mut at = slot(key, self.slots.len().ilog2());
        while self.slots[at] >> PLACE != key {
            if self.slots[at] == 0 {
                return None;
            }
            at = (at + 1) % self.slots.len();
        }
        let place = self.slots[at] as usize & ((1 << PLACE) - 1);
        let turned = place & 1;
        let (side, bytes) = &self.sides[place >> 1];
        let told = side.get(
            bytes,
            turned == 1,
            |side, kind| (pos.roles[kind + 1] & pos.colors[1 ^ side ^ turned]).0,
            |range| read_ahead(bytes, range),
        );
        Some(value(told))
    }
}

/// The key of White's and Black's pieces, up to seven of a kind, and whether
/// Black is to move.
#[inline]
fn key(counts: [[u64; 6]; 2], black: u64) -> u64 {
    let pieces = counts.as_flattened().iter();
    pieces.fold(0, |key, count| key << 3 | count) << 1 | black
}

/// Asks the system to read a range of a file at once, without waiting for it. As
/// `map` advises random access, it reads no more than the page that is touched
/// otherwise. Does nothing on Windows.
fn read_ahead(bytes: &Bytes, range: Range<usize>) {
    // Without it, lookups only take longer.
    #[cfg(unix)]
    let _ = bytes.advise_range(memmap2::Advice::WillNeed, range.start, range.len());
    #[cfg(not(unix))]
    let _ = (bytes, range);
}

/// A file's bytes, for as long as the process lives.
fn map(path: &Path) -> std::io::Result<&'static Bytes> {
    #[cfg(any(unix, windows))]
    {
        let file = std::fs::File::open(path)?;
        // SAFETY: a table gets its name once it is whole, and isn't written to
        // after.
        let map = unsafe { memmap2::Mmap::map(&file) }?;
        #[cfg(unix)]
        map.advise(memmap2::Advice::Random)?;
        Ok(Box::leak(Box::new(map)))
    }
    #[cfg(not(any(unix, windows)))]
    Ok(Box::leak(Box::new(std::fs::read(path)?.into_boxed_slice())))
}

/// Opens a table, whose file has the name of its ending: that, and the
/// positions by the side to move, only the first where the sides are alike.
fn open(path: &Path) -> Result<(Counts, Vec<Side>), String> {
    let failed = |error: String| format!("{}: {error}", path.display());
    let bytes = map(path).map_err(|error| failed(error.to_string()))?;
    let table = varibases::Table::open(bytes).map_err(failed)?;
    let own = file_name(&table.game, &table.counts, table.kind);
    if path.file_name() != Some(own.as_ref()) {
        return Err(failed(format!("this is the table {own}")));
    }
    let sides = table.sides.into_iter().map(|side| (side, bytes));
    Ok((table.counts, sides.collect()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Atom;
    use crate::chess::position::Anti;

    /// Wins of `LONGEST` moves and more all have its value, and so do losses.
    #[test]
    fn long_wins_stay_wins() {
        let win = |moves: u16| value(2 * moves + 1);
        let loss = |moves: u16| value(2 * moves + 2);
        assert_eq!([0, 125, 126, 2047].map(win), [0, 125, LONGEST, LONGEST]);
        assert_eq!(
            [0, 125, 126, 2046].map(loss),
            [255, 130, !LONGEST, !LONGEST]
        );
        assert_eq!(value(0), DRAW);
        let moves = [255, 130, !LONGEST, DRAW, LONGEST].map(before);
        assert_eq!(moves, [1, 126, LONGEST, DRAW, !LONGEST]);
    }

    /// A distance settles a position by the attacker moves left and the 50-move
    /// counter.
    #[test]
    fn settles_by_moves_left_and_counter() {
        let proven = |need, limit| Some(Settled::Won { need, limit });
        let refuted = Some(Settled::Refuted);
        // In Antichess the attacker, to move, wins in ten plies, five moves of
        // its own, and the 50-move rule draws first above counter 90.
        assert_eq!(settle(Entry::Win(10), true, 0, 5), proven(5, 90));
        assert_eq!(settle(Entry::Win(10), true, 90, 9), proven(5, 90));
        assert_eq!(settle(Entry::Win(10), true, 91, 9), None);
        assert_eq!(settle(Entry::Win(10), true, 91, 4), refuted);
        // The defender, to move, loses in nine: four attacker moves.
        assert_eq!(settle(Entry::Loss(9), false, 91, 4), proven(4, 91));
        assert_eq!(settle(Entry::Loss(9), false, 0, 3), refuted);
        assert_eq!(settle(Entry::Loss(1), false, 99, 0), proven(0, 99));
        // In Atomic a win in five moves takes nine plies, and a loss ten.
        let (win, loss) = (Entry::of::<Atom>(5), Entry::of::<Atom>(!5));
        assert_eq!([win, loss], [Entry::Win(9), Entry::Loss(10)]);
        assert_eq!(settle(win, true, 91, 5), proven(5, 91));
        assert_eq!(settle(win, true, 92, 5), None);
        assert_eq!(settle(win, true, 0, 4), refuted);
        assert_eq!(settle(loss, false, 90, 5), proven(5, 90));
        assert_eq!(settle(loss, false, 0, 4), refuted);
        // Mated.
        assert_eq!(settle(Entry::of::<Atom>(!0), false, 100, 0), proven(0, 100));
        // Draws, and wins for the defender, are no wins at any counter.
        for (entry, attacking) in [
            (Entry::Draw, true),
            (Entry::Draw, false),
            (Entry::Loss(4), true),
            (Entry::Win(3), false),
        ] {
            assert_eq!(settle(entry, attacking, 0, 50), refuted);
        }
        // Beyond 100 plies, a distance shows only that every win takes more.
        assert_eq!(settle(Entry::Win(148), true, 0, 50), refuted);
        assert_eq!(settle(Entry::Win(148), true, 0, 51), None);
        assert_eq!(settle(Entry::Loss(161), false, 0, 49), refuted);
        assert_eq!(settle(Entry::Loss(161), false, 0, 50), None);
    }

    /// Antichess has 21 endings of two pieces, and Atomic's have 5 of three, 30
    /// of four and 110 of five.
    #[test]
    fn counts_the_endings() {
        assert_eq!([2, 3, 4].map(endings::<Anti>), [21, 126, 567]);
        assert_eq!([3, 4, 5].map(endings::<Atom>), [5, 30, 110]);
    }
}
