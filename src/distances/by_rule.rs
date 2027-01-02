//! What becomes of a win that takes longer than the 50-move rule leaves without it.
//!
//! Varibases has three more kinds of tables for that. `wdl` tells who wins by the
//! rule, `dtz` within how many plies the winner can force a capture or a pawn's move
//! and win from there, and `dtw50` how many moves more than without the rule a win
//! takes the less time it leaves. Few lookups need them, as the capture that leads a
//! search into the tables starts the rule's count again. So files are opened once a
//! lookup asks for them, and moves are played without haste.
//!
//! A win may go on in any ending that its own leads to, and so has its proof. So an
//! ending is told by the rule only with the tables of all those.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::OnceLock;

use super::varibases::{Counts, Kind, Known, Side, Table, Wdl, counts, name, upright};
use super::{Bytes, DRAW, Entry, Set, Tablebases, Tabled, Values, leads_to, open, read_ahead};
use crate::board::Move;
use crate::chess::LAST_COUNTER;
use crate::chess::position::Position;

/// The plies that the rule allows.
const ALL: u32 = LAST_COUNTER + 1;
/// For how soon a win can start the count again: too late at any count.
const LATE: u32 = ALL + 1;

/// Within how many plies a look at the moves tells of a win, and no `dtz` table.
const fn at_once<K: Tabled>() -> u32 {
    if K::ROYAL { 1 } else { 2 }
}

/// The tables of these kinds, by their endings.
#[derive(Default)]
pub(super) struct Tables(BTreeMap<String, Ending>);

#[derive(Default)]
struct Ending {
    /// The files, by `Kind::ALL` from its second on. They are of use together.
    paths: [Option<PathBuf>; 3],
    /// With the bytes of each. None if one can't be read, or one of an ending that this
    /// leads to.
    opened: OnceLock<Option<Vec<(Table, &'static Bytes)>>>,
}

impl Tables {
    /// Adds a folder's files. An ending that has two of a kind is read from the first.
    pub(super) fn add(&mut self, files: [Vec<PathBuf>; 3]) {
        for (kind, paths) in files.into_iter().enumerate() {
            for path in paths {
                let name = path.file_name().and_then(|name| name.to_str());
                let ending = name.and_then(|name| name.split('.').next());
                let ending = self.0.entry(ending.unwrap_or_default().into());
                ending.or_default().paths[kind].get_or_insert(path);
            }
        }
    }

    /// Keeps the endings that have all kinds, as have all that they lead to. Those of `names`
    /// have a table of distances.
    pub(super) fn keep<K: Tabled>(&mut self, names: &BTreeSet<String>) {
        let complete = |ending: &Ending| ending.paths.iter().all(Option::is_some);
        self.0
            .retain(|name, ending| names.contains(name) && complete(ending));
        // Each of `names` leads only to others of them.
        if self.0.len() == names.len() {
            return;
        }
        let mut all: Vec<_> = std::mem::take(&mut self.0).into_iter().collect();
        // An ending leads to those of fewer pieces, and of fewer pawns.
        all.sort_by_key(|(name, _)| (name.len(), name.matches('P').count()));
        for (name, ending) in all {
            let counts = counts(&name).expect("the name of an ending");
            if leads_to::<K>(&counts).all(|next| self.0.contains_key(&next)) {
                self.0.insert(name, ending);
            }
        }
    }

    pub(super) fn names(&self) -> impl Iterator<Item = &str> {
        self.0.keys().map(String::as_str)
    }

    fn get<K: Tabled>(&self, counts: &Counts, kind: Kind) -> Option<&(Table, &'static Bytes)> {
        self.opened::<K>(&name(counts))?.get(kind as usize - 1)
    }

    /// An ending's tables, if they and those of all that it leads to can be read.
    fn opened<K: Tabled>(&self, name: &str) -> Option<&Vec<(Table, &'static Bytes)>> {
        let ending = self.0.get(name)?;
        let opened = ending.opened.get_or_init(|| {
            let files = ending.paths.iter().flatten().map(|path| open(path));
            let files = files.collect::<Result<Vec<_>, _>>();
            let files = files.inspect_err(|error| {
                eprintln!("provari: {error} (nothing that needs it goes by the 50-move rule)");
            });
            let mut next = leads_to::<K>(&counts(name)?);
            files
                .ok()
                .filter(|_| next.all(|next| self.opened::<K>(&next).is_some()))
        });
        opened.as_ref()
    }
}

/// A position in its table of a kind.
struct Found<'a, K: Tabled> {
    pos: &'a Position<K>,
    table: &'a Table,
    bytes: &'static Bytes,
    /// Which of the table's sides is to move, and whether its first is Black.
    to_move: usize,
    swapped: bool,
}

impl<K: Tabled> Found<'_, K> {
    fn squares(&self, side: usize, kind: usize) -> u64 {
        let color = 1 ^ side ^ usize::from(self.swapped);
        (self.pos.roles[kind + 1] & self.pos.colors[color]).0
    }

    fn told(&self, side: &Side) -> u16 {
        let squares = |side, kind| self.squares(side, kind);
        let ahead = |range| read_ahead(self.bytes, range);
        side.get(self.bytes, self.swapped, squares, ahead)
    }
}

/// Who wins when the rule's count starts at a position, by the `wdl` tables. A win has a
/// value up to `WON`, and a loss one from `!WON` on. A win that the rule draws comes after
/// it, and so before a draw.
struct Outcomes<'a>(&'a Set);

const WON: u16 = 1;

impl Values for Outcomes<'_> {
    fn read<K: Tabled>(&self, pos: &Position<K>) -> Option<u16> {
        let found = self.0.find(pos, Kind::Wdl)?;
        Some(
            match Wdl::of(found.told(&found.table.sides[found.to_move])) {
                Wdl::Win => WON,
                Wdl::CursedWin => WON + 1,
                Wdl::Draw => DRAW,
                Wdl::BlessedLoss => !(WON + 1),
                Wdl::Loss => !WON,
            },
        )
    }

    fn before(value: u16) -> u16 {
        if value == DRAW { DRAW } else { !value }
    }
}

/// What tells who wins: the lengths, or the outcomes alone.
trait Winners: Values {
    const LENGTHS: bool;

    /// Whether a position's win or loss of this value stands when the rule's count starts
    /// there.
    fn stands<K: Tabled>(&self, pos: &Position<K>, value: u16) -> Option<bool>;
}

impl Winners for Set {
    const LENGTHS: bool = true;

    fn stands<K: Tabled>(&self, pos: &Position<K>, value: u16) -> Option<bool> {
        let outcomes = Outcomes(self);
        Some(plies::<K>(value) <= ALL || outcomes.stands(pos, K::value(&outcomes, pos)?)?)
    }
}

impl Winners for Outcomes<'_> {
    const LENGTHS: bool = false;

    fn stands<K: Tabled>(&self, _: &Position<K>, value: u16) -> Option<bool> {
        Some(value <= WON || value >= !WON)
    }
}

impl<K: Tabled> Tablebases<K> {
    /// What the tables say of a position by the 50-move rule, from its own counter on: in
    /// how many plies a side wins then, or that none does. None if a table is missing.
    #[cold]
    pub fn by_rule(self, pos: &Position<K>) -> Option<Entry> {
        let value = K::holds(self.0, pos).then(|| self.0.by_rule(pos))?;
        value.map(Entry::of::<K>)
    }
}

/// Whether a position with these moves ends the game.
fn is_over<K: Tabled>(pos: &Position<K>, moves: &[Move]) -> bool {
    moves.is_empty() || K::ROYAL && pos.by_piece(pos.turn().king()).is_empty()
}

/// The plies of a win or a loss.
fn plies<K: Tabled>(value: u16) -> u32 {
    match Entry::of::<K>(value) {
        Entry::Win(plies) | Entry::Loss(plies) => plies,
        Entry::Draw => LATE,
    }
}

impl Set {
    fn find<'a, K: Tabled>(&'a self, pos: &'a Position<K>, kind: Kind) -> Option<Found<'a, K>> {
        // White's pieces have the second place in `colors`, a pawn the second in `roles`.
        let of = |color: usize| {
            std::array::from_fn(|kind| (pos.roles[kind + 1] & pos.colors[color]).count() as u8)
        };
        let black = usize::from(pos.turn().is_black());
        let (counts, to_move, swapped) = upright(&[of(1), of(0)], black);
        let &(ref table, bytes) = self.by_rule.get::<K>(&counts, kind)?;
        Some(Found {
            pos,
            table,
            bytes,
            to_move,
            swapped,
        })
    }

    /// The value of a position by the rule.
    fn by_rule<K: Tabled>(&self, pos: &Position<K>) -> Option<u16> {
        self.by_rule_from(pos, K::value(self, pos)?)
    }

    /// The same for one that has this value without the rule.
    fn by_rule_from<K: Tabled>(&self, pos: &Position<K>, value: u16) -> Option<u16> {
        let left = ALL.saturating_sub(pos.counter());
        // No win is sooner by the rule.
        if value == DRAW || plies::<K>(value) <= left {
            return Some(value);
        }
        if left == 0 {
            return Some(DRAW);
        }
        let moves = pos.legal_moves_only();
        let moves = moves.as_slice();
        // No table knows of a capture in passing, and Antichess's of none at all.
        let by_moves = |&m: &Move| m.is_en_passant() || !K::ROYAL && pos.is_capture(m);
        if !moves.iter().any(by_moves)
            && let Some(told) = self.told_by_rule(pos, moves, value, left)?
        {
            return Some(told);
        }
        if value > DRAW {
            let mut best = u16::MAX;
            for &m in moves {
                best = best.min(Self::before(self.by_rule(&pos.play(m))?));
                if best == DRAW {
                    break;
                }
            }
            return Some(best);
        }
        // The moves that win soonest without the rule come first, and the others only as long
        // as they may be sooner by it.
        let mut wins = Vec::with_capacity(moves.len());
        for &m in moves {
            let next = pos.play(m);
            let then = K::value(self, &next)?;
            if then > DRAW {
                wins.push((then, next));
            }
        }
        wins.sort_by_key(|&(then, _)| !then);
        let mut best = DRAW;
        for (then, next) in wins {
            if Self::before(then) >= best {
                break;
            }
            best = best.min(Self::before(self.by_rule_from(&next, then)?));
        }
        Some(best)
    }

    /// The same for a win or a loss that takes more plies than are left without the rule, but
    /// for one with a capture in passing. The inner one is none where it follows from the
    /// moves, as the tables have it at the other side's turns.
    fn told_by_rule<K: Tabled>(
        &self,
        pos: &Position<K>,
        moves: &[Move],
        value: u16,
        left: u32,
    ) -> Option<Option<u16>> {
        let wins = value < DRAW;
        let found = self.find(pos, Kind::Dtw50)?;
        let steps = found.table.dtw50(found.to_move, wins);
        let told = steps.is_some() || !found.table.has_wins(found.to_move, wins);
        // A draw shows by the plies to a capture or a pawn's move, which are quick to find at a
        // table's own turns.
        if !told {
            let found = self.find(pos, Kind::Dtz)?;
            if found.table.dtz(found.to_move, wins).is_none() {
                return Some(None);
            }
        }
        if !self.stands(pos, value)? {
            return Some(Some(DRAW));
        }
        let (soonest, first) = self.soonest(self, pos, moves, value)?;
        let Some(spare) = left.checked_sub(soonest) else {
            return Some(Some(DRAW));
        };
        if !told {
            return Some(None);
        }
        let Some(steps) = steps else {
            return Some(Some(value));
        };
        let length = |value: u16| u32::from(value.min(!value));
        let dtw = length(value);
        // If the rule can matter once the count starts again, the moves don't tell.
        let first = first.filter(|&first| plies::<K>(first) <= ALL);
        let look = first.and_then(|first| length(first).checked_sub(dtw));
        if look == Some(0) {
            return Some(Some(value));
        }
        let known = Known {
            dtw,
            dtz: soonest,
            fits: plies::<K>(value).saturating_sub(soonest),
            look: look.unwrap_or(0),
        };
        let squares = |side, kind| found.squares(side, kind);
        let ahead = |range| read_ahead(found.bytes, range);
        let more = steps.get(found.bytes, found.swapped, squares, known, spare, ahead) as u16;
        Some(Some(if wins { value + more } else { value - more }))
    }

    /// Within how many plies the winner of a position can force a capture, a pawn's move or the
    /// game's end and win from there, for a win or a loss that stands and has this value by
    /// these tables. Where a look at the moves shows it, also what the position is worth with
    /// just as many plies left.
    fn soonest<K: Tabled, V: Winners>(
        &self,
        tables: &V,
        pos: &Position<K>,
        moves: &[Move],
        value: u16,
    ) -> Option<(u32, Option<u16>)> {
        let wins = value < DRAW;
        let least = if wins { V::before(value) } else { value };
        if let Some((plies, first)) = Self::at_once(tables, pos, moves, wins, least)? {
            return Some((plies, Some(first)));
        }
        let stored = |pos: &Position<K>, wins| {
            let found = self.find(pos, Kind::Dtz)?;
            let side = found.table.dtz(found.to_move, wins);
            Some(side.map(|side| u32::from(found.told(side))))
        };
        if let Some(plies) = stored(pos, wins)? {
            return Some((plies, None));
        }
        // The tables tell it at the other side's turns.
        let outcomes = Outcomes(self);
        let mut all = Vec::new();
        for &m in moves.iter().filter(|&&m| !pos.zeroes(m)) {
            let next = pos.play(m);
            if !wins || K::value(&outcomes, &next)? >= !WON {
                let replies = next.legal_moves_only();
                let found = Self::at_once(&outcomes, &next, replies.as_slice(), !wins, !WON)?;
                all.push(1 + found.map_or_else(|| stored(&next, !wins)?, |own| Some(own.0))?);
            }
        }
        let all = all.into_iter();
        Some((if wins { all.min() } else { all.max() }?, None))
    }

    /// `soonest` where the winner needs no more than a move that starts the count again or ends
    /// the game, or in Antichess leaves only such moves, once it is to move. The tables don't
    /// tell these. What leaves the loser no more than `least` counts as worth that.
    fn at_once<K: Tabled, V: Winners>(
        tables: &V,
        pos: &Position<K>,
        moves: &[Move],
        wins: bool,
        least: u16,
    ) -> Option<Option<(u32, u16)>> {
        if is_over(pos, moves) {
            return Some(Some((0, K::value(tables, pos)?)));
        }
        if wins {
            Self::wins_at_once(tables, pos, moves, least)
        } else {
            Self::loses_at_once(tables, pos, moves, least)
        }
    }

    fn wins_at_once<K: Tabled, V: Winners>(
        tables: &V,
        pos: &Position<K>,
        moves: &[Move],
        least: u16,
    ) -> Option<Option<(u32, u16)>> {
        let (mut best, mut stands) = (DRAW, false);
        for &m in moves.iter().filter(|&&m| pos.zeroes(m)) {
            let next = pos.play(m);
            let then = K::value(tables, &next)?;
            if then > DRAW {
                best = best.min(V::before(then));
                stands = stands || tables.stands(&next, then)?;
                if stands && V::before(best) >= least {
                    return Some(Some((1, best)));
                }
            }
        }
        if stands {
            // A mate takes no more plies in Atomic.
            if K::ROYAL {
                best = best.min(Self::forced(tables, pos, moves, least)?);
            }
            return Some(Some((1, best)));
        }
        best = Self::forced(tables, pos, moves, least)?;
        Some((best < DRAW).then_some((at_once::<K>(), best)))
    }

    fn loses_at_once<K: Tabled, V: Winners>(
        tables: &V,
        pos: &Position<K>,
        moves: &[Move],
        least: u16,
    ) -> Option<Option<(u32, u16)>> {
        let (mut best, mut most) = (least, 1);
        let mut sooner = Vec::new();
        for &m in moves.iter().filter(|&&m| !pos.zeroes(m)) {
            let next = pos.play(m);
            let replies = next.legal_moves_only();
            let found = Self::at_once(tables, &next, replies.as_slice(), true, best)?;
            let Some((plies, then)) = found else {
                return Some(None);
            };
            most = most.max(plies + 1);
            if plies == 1 && at_once::<K>() > 1 {
                sooner.push((next, then));
            } else {
                best = best.min(V::before(then));
            }
        }
        // An outcome is no better by what follows.
        if !V::LENGTHS {
            return Some(Some((most, best)));
        }
        for (next, mut then) in sooner {
            // If another move leaves the winner a ply more, so does this one.
            if most > 2 && V::before(then) < best {
                let replies = next.legal_moves_only();
                then = then.min(Self::forced(tables, &next, replies.as_slice(), best)?);
            }
            best = best.min(V::before(then));
        }
        for &m in moves.iter().filter(|&&m| pos.zeroes(m)) {
            best = best.min(V::before(K::value(tables, &pos.play(m))?));
        }
        Some(Some((most, best)))
    }

    /// What a win is worth by a move that doesn't start the count again, but that the other side
    /// has to do so after, or by one that ends the game. `DRAW` if there is none.
    fn forced<K: Tabled, V: Winners>(
        tables: &V,
        pos: &Position<K>,
        moves: &[Move],
        least: u16,
    ) -> Option<u16> {
        let mut best = DRAW;
        for &m in moves.iter().filter(|&&m| !pos.zeroes(m)) {
            let next = pos.play(m);
            // A move that ends the game takes a check in Atomic. In Antichess a side without a
            // move has won, so one leaves moves that start the count again.
            if K::ROYAL && !next.is_check() {
                continue;
            }
            let replies = next.legal_moves_only();
            let mut replies = replies.as_slice().iter();
            if !replies.all(|&m| !K::ROYAL && next.zeroes(m)) {
                continue;
            }
            let then = K::value(tables, &next)?;
            if then > DRAW && tables.stands(&next, then)? {
                best = best.min(V::before(then));
                if V::before(best) >= least {
                    break;
                }
            }
        }
        Some(best)
    }
}
