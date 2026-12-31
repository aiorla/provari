//! What a proof leaves unwritten in each game, because the position tells it: a
//! move that wins at once, a check that wins in two, and the only legal move
//! (`FORMAT.md`, "The walk").

use super::walk::{Decided, Ends, Win};
use crate::antichess::last_king::Kept;
use crate::board::{Atom, Move};
use crate::chess::position::{
    Anti, Chess960, Crazy, Kind, Movers, Position, Standard, ThreeChecks,
};
use crate::chess::{Ending, LAST_COUNTER};
use crate::moves::{self, Mover};

/// A game whose proofs are written: with checks as chess's, unless it says
/// otherwise.
pub trait Walked: Kind {
    /// The game's name in a proof's header.
    const NAME: &'static str;

    /// How the game stands with the attacker to move. One without any move is
    /// open here, and `settled` lists none.
    fn stands(pos: &Position<Self>) -> Ending {
        pos.ending(1)
    }

    /// A move that wins at once. Without one, every legal move by `rank`.
    fn listed(pos: &Position<Self>, ranked: &mut Vec<u64>) -> Option<Move> {
        let mover = Self::Mover::of(pos);
        for &m in pos.moves().as_slice() {
            let mut check = !Self::plain(&mover, m);
            if check {
                let next = pos.play(m);
                if mated(&next) {
                    return Some(m);
                }
                check = next.is_check();
            }
            ranked.push(rank(m, !check));
        }
        None
    }

    fn wins_at_once(pos: &Position<Self>) -> bool {
        let (mover, moves) = (Self::Mover::of(pos), pos.moves());
        let mut moves = moves.as_slice().iter();
        moves.any(|&m| !Self::plain(&mover, m) && mated(&pos.play(m)))
    }

    /// Which moves can win at all, where the position shows it faster than the
    /// tables of distances tell.
    fn may_win(_: &Position<Self>) -> impl Fn(Move) -> bool {
        |_| true
    }
}

/// Whether a move, reaching `next`, won by mate or by a last check.
fn mated<K: Kind>(next: &Position<K>) -> bool {
    next.is_check() && next.ending(usize::from(next.has_legal_move())) == Ending::Won(!next.turn())
}

/// A move's number in square order: the square it leaves, the square it reaches,
/// and the piece it promotes to (0 for none, then knight, bishop, rook, queen,
/// king). Castling leaves the king's square for its rook's. A drop leaves no
/// square, which counts as 64, so drops come last, by their square and then their
/// piece (pawn 0, then knight, bishop, rook, queen).
#[inline(always)]
fn number(m: Move) -> u32 {
    let (from, piece) = match m.dropped() {
        Some(role) => (64, Some(role)),
        None => (m.from() as u32, m.promotion()),
    };
    (from * 64 + m.to() as u32) * 8 + piece.map_or(0, |role| role as u32 - 1)
}

/// A move under its number, and that under whether it comes `late`, after the
/// checks: moves so ranked are in the format's order, an attacker position's as a
/// defender's, where none does.
#[inline(always)]
pub(super) fn rank(m: Move, late: bool) -> u64 {
    u64::from(late) << 32 | u64::from(number(m)) << 16 | u64::from(m.bits())
}

const LATE: u64 = 1 << 32;

#[inline(always)]
pub(super) fn ranked_move(rank: u64) -> Move {
    Move::from_bits(rank as u16)
}

impl Walked for Standard {
    const NAME: &'static str = "chess";
}

impl Walked for Chess960 {
    const NAME: &'static str = "chess960";
}

impl Walked for ThreeChecks {
    const NAME: &'static str = "3check";
}

impl Walked for Crazy {
    const NAME: &'static str = "crazyhouse";
}

/// Antichess has no checks, and no move of its own wins it.
impl Walked for Anti {
    const NAME: &'static str = "antichess";

    fn stands(pos: &Position<Anti>) -> Ending {
        pos.ending(usize::from(pos.has_legal_move()))
    }

    fn listed(pos: &Position<Anti>, ranked: &mut Vec<u64>) -> Option<Move> {
        ranked.extend(pos.moves().as_slice().iter().map(|&m| rank(m, true)));
        None
    }

    fn wins_at_once(_: &Position<Anti>) -> bool {
        false
    }

    /// Against a king alone few do.
    fn may_win(pos: &Position<Anti>) -> impl Fn(Move) -> bool {
        let kept = Kept::of(pos);
        move |m| kept.as_ref().is_none_or(|kept| kept.contains(m))
    }
}

/// Atomic's king explodes too, which its board tells without playing the move.
impl Walked for Atom {
    const NAME: &'static str = "atomic";

    fn listed(pos: &Position<Atom>, ranked: &mut Vec<u64>) -> Option<Move> {
        if let Some(m) = moves::exploding_capture(pos, pos.turn()) {
            return Some(m);
        }
        let mover = Mover::for_mate(pos);
        for &m in pos.pseudo_legal().as_slice() {
            let Some((occupied, capture)) = mover.legal_occupied(m) else {
                continue;
            };
            // A pawn taken in passing can do it too.
            if mover.explodes_them_after(occupied, capture) {
                return Some(m);
            }
            let check = mover.gives_check_after(m, occupied, capture);
            if check && !moves::has_legal_move(&pos.play(m)) {
                return Some(m);
            }
            ranked.push(rank(m, !check));
        }
        None
    }

    fn wins_at_once(pos: &Position<Atom>) -> bool {
        if moves::exploding_capture(pos, pos.turn()).is_some() {
            return true;
        }
        let mover = Mover::for_mate(pos);
        pos.pseudo_legal().as_slice().iter().any(|&m| {
            mover.might_check(m)
                && mover.legal_occupied(m).is_some_and(|(occupied, capture)| {
                    mover.explodes_them_after(occupied, capture)
                        || mover.gives_check_after(m, occupied, capture)
                            && !moves::has_legal_move(&pos.play(m))
                })
        })
    }
}

/// A win that needs no move written.
pub(super) struct Settled {
    pub win: Win,
    /// The tables it takes.
    pub ends: Ends,
    /// None where the tables win the position itself.
    pub m: Option<Move>,
}

/// A win of a position within `budget`, without the tables' own, that needs no
/// move written. Otherwise its legal moves by `rank`, in order. A check is looked
/// into only if it `may` win in two, by the position it reaches.
pub(super) fn settled<K: Walked>(
    pos: &Position<K>,
    budget: u32,
    verdict: impl Fn(&Position<K>) -> Option<Decided>,
    may: impl Fn(&Position<K>) -> bool,
    ranked: &mut Vec<u64>,
) -> Option<Settled> {
    if let Some(m) = K::listed(pos, ranked) {
        let win = Win {
            length: 1,
            holds: LAST_COUNTER,
        };
        return Some(Settled {
            win,
            ends: Ends::default(),
            m: Some(m),
        });
    }
    ranked.sort_unstable();
    let checks = ranked.iter().take_while(|&&rank| rank < LATE);
    checks.map(|&rank| ranked_move(rank)).find_map(|m| {
        let after = pos.play(m);
        if !may(&after) {
            return None;
        }
        let (win, ends) = wins_in_two(&after, &verdict)?;
        (win.length <= budget).then(|| Settled {
            win: win.before(after.counter()),
            ends,
            m: Some(m),
        })
    })
}

/// Whether a check that does not win, reaching `pos`, leaves the defender lost at
/// once whatever it does: to the tables, or every defence to them or to a move
/// that wins at once. The win counts the check, and holds from after it. With the
/// tables it takes.
fn wins_in_two<K: Walked>(
    pos: &Position<K>,
    verdict: &impl Fn(&Position<K>) -> Option<Decided>,
) -> Option<(Win, Ends)> {
    if pos.counter() > LAST_COUNTER {
        return None;
    }
    if let Some(Decided { win: false, ends }) = verdict(pos) {
        let win = Win {
            length: 1,
            holds: 0,
        };
        return Some((win, ends));
    }
    let (mut length, mut holds) = (1, LAST_COUNTER);
    let mut ends = Ends::default();
    for &reply in pos.legal_moves_only().as_slice() {
        let next = pos.play(reply);
        if next.counter() > LAST_COUNTER || next.ending(1) != Ending::Open {
            return None;
        }
        if let Some(Decided {
            win: true,
            ends: more,
        }) = verdict(&next)
            && next.has_legal_move()
        {
            ends.join(&more);
            continue;
        }
        if !K::wins_at_once(&next) {
            return None;
        }
        length = 2;
        let win = Win {
            length: 1,
            holds: LAST_COUNTER,
        };
        holds = holds.min(win.before(next.counter()).holds);
    }
    Some((Win { length, holds }, ends))
}

#[cfg(test)]
mod tests {
    use shakmaty::{Move, Position as _};

    use super::{Decided, Ends, Walked, ranked_move, settled};
    use crate::board::Atom;
    use crate::chess::format::ordered;
    use crate::chess::position::tests::{PAWNLESS, STARTS, playout};
    use crate::chess::position::{Anti, Chess960, Crazy, Position, Standard, ThreeChecks};
    use crate::chess::{Ending, LAST_COUNTER, ending, packed};

    /// The game as `FORMAT.md` tells it, on shakmaty's positions, with verdicts of
    /// tables that there are not.
    struct Told<'a, K: Walked> {
        pos: &'a K::Shakmaty,
        verdict: &'a dyn Fn(&K::Shakmaty) -> Option<bool>,
    }

    fn after<P: shakmaty::Position + Clone>(pos: &P, m: Move) -> P {
        let mut next = pos.clone();
        next.play_unchecked(m);
        next
    }

    impl<K: Walked> Told<'_, K> {
        fn counter(pos: &K::Shakmaty) -> u32 {
            if K::FIFTY { pos.halfmoves() } else { 0 }
        }

        fn won(&self, next: &K::Shakmaty) -> bool {
            ending(next, next.legal_moves().len()) == Ending::Won(self.pos.turn())
        }

        fn open(pos: &K::Shakmaty) -> bool {
            ending(pos, pos.legal_moves().len()) == Ending::Open
                && Self::counter(pos) <= LAST_COUNTER
        }

        fn through(next: &K::Shakmaty, holds: u32) -> u32 {
            if Self::counter(next) == 0 {
                LAST_COUNTER
            } else {
                holds - 1
            }
        }

        /// A check's length and how far it holds, where it wins in two.
        fn wins_in_two(&self, check: &K::Shakmaty) -> Option<(u32, u32)> {
            if !Self::open(check) {
                return None;
            }
            if (self.verdict)(check) == Some(false) {
                return Some((1, 0));
            }
            let (mut length, mut holds) = (1, LAST_COUNTER);
            for reply in check.legal_moves() {
                let next = after(check, reply);
                if !Self::open(&next) {
                    return None;
                }
                if (self.verdict)(&next) == Some(true) {
                    continue;
                }
                let mut answers = next.legal_moves().into_iter();
                answers.find(|&m| self.won(&after(&next, m)))?;
                length = 2;
                holds = holds.min(Self::through(&next, LAST_COUNTER));
            }
            Some((length, holds))
        }

        /// How it is won without a move written, or its moves in order.
        fn settled(&self, budget: u32) -> Result<(u32, u32), Vec<Move>> {
            let moves = ordered(&self.pos.legal_moves());
            if moves.iter().any(|&m| self.won(&after(self.pos, m))) {
                return Ok((1, LAST_COUNTER));
            }
            let checks = |&m: &Move| after(self.pos, m).is_check();
            let (mut first, rest): (Vec<Move>, Vec<Move>) = moves.into_iter().partition(checks);
            for &m in &first {
                let next = after(self.pos, m);
                if let Some((length, holds)) = self.wins_in_two(&next)
                    && length <= budget
                {
                    return Ok((length, Self::through(&next, holds)));
                }
            }
            first.extend(rest);
            Err(first)
        }
    }

    /// Along random games, what `settled` tells of each open position, with and
    /// without verdicts and within one move and more. Returns how often a move won at
    /// once or a check to tables that lose there, how often a check won in one whose
    /// every defence loses to tables, how often in two, and how often none did.
    fn settles<K: Walked>() -> [u32; 4] {
        let mut met = [0; 4];
        for (start, index) in STARTS.iter().chain(&PAWNLESS).zip(0..) {
            for seed in 1..=2 {
                let seed = seed + 100 * index;
                playout(start, K::CHESS960, seed, 160, |pos: &K::Shakmaty| {
                    let own = Position::<K>::of(pos);
                    if !Told::<K>::open(pos) {
                        return;
                    }
                    assert_eq!(K::stands(&own), Ending::Open, "{}", own.fen());
                    // A verdict on one key in four, half of them wins.
                    let of_key = |key: u64| (key >> 7 & 3 == 0).then_some(key >> 9 & 1 == 0);
                    let zeroed = |pos: &Position<K>| pos.counter() == 0 && !pos.has_castling();
                    let own_verdict = |pos: &Position<K>| {
                        let win = of_key(pos.key()).filter(|_| zeroed(pos));
                        win.map(|win| Decided {
                            win,
                            ends: Ends::default(),
                        })
                    };
                    let verdict = |pos: &K::Shakmaty| Some(own_verdict(&Position::of(pos))?.win);
                    for (tables, budget) in [(false, 1), (false, 2), (true, 1), (true, 3)] {
                        let verdict = |pos: &K::Shakmaty| verdict(pos).filter(|_| tables);
                        let told = Told::<K> {
                            pos,
                            verdict: &verdict,
                        };
                        let mut ranked = Vec::new();
                        let own_verdict = |pos: &Position<K>| own_verdict(pos).filter(|_| tables);
                        let won = settled(&own, budget, own_verdict, |_| true, &mut ranked);
                        let won = won.map(|won| (won.win.length, won.win.holds));
                        let at = format!("{} within {budget}", own.fen());
                        match told.settled(budget) {
                            Ok(win) => {
                                assert_eq!(won, Some(win), "{at}");
                                let kind = if win == (1, LAST_COUNTER) { 0 } else { win.0 };
                                met[kind as usize] += 1;
                            }
                            Err(moves) => {
                                assert_eq!(won, None, "{at}");
                                let listed = ranked.iter().map(|&rank| ranked_move(rank));
                                assert!(listed.eq(moves.into_iter().map(packed)), "{at}");
                                met[3] += 1;
                            }
                        }
                    }
                });
            }
        }
        met
    }

    #[test]
    fn unwritten_wins_are_those_of_the_format() {
        let mut to_tables = 0;
        for met in [
            settles::<Standard>(),
            settles::<Chess960>(),
            settles::<ThreeChecks>(),
            settles::<Crazy>(),
            settles::<Atom>(),
        ] {
            let [at_once, one, two, none] = met;
            assert!(at_once > 100 && two > 20 && none > 100, "{met:?}");
            to_tables += one;
        }
        assert!(to_tables > 20);
        // In Antichess no side gives check, and no move of its own wins.
        let [at_once, one, two, none] = settles::<Anti>();
        assert_eq!([at_once, one, two], [0; 3]);
        assert!(none > 100);
    }
}
