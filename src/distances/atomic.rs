//! Atomic's tables. They leave out what captures lead to, which blow up all but
//! pawns around them, and promotions to a queen. What they hold where the side to
//! move could blow up the other king means nothing.

use shakmaty::{Bitboard, Rank, Role};

use super::varibases::{Counts, PAWN};
use super::{DRAW, Entry, Set, Tablebases, Tabled, Values};
use crate::board::{Atom, Move, Position};
use crate::chess::LAST_COUNTER;
use crate::moves::exploding_capture;

/// The number of a king among the kinds of pieces.
const KING: usize = 5;

impl Tabled for Atom {
    const GAME: &'static str = "atomic";
    const ROYAL: bool = true;
    const WINNER_ENDS: bool = true;

    /// No table knows of castling.
    #[inline]
    fn holds(set: &Set, pos: &Position) -> bool {
        pos.pieces() <= set.most && !pos.has_castling()
    }

    /// The side to move may have lost its king, or both all other pieces.
    fn value<V: Values>(tables: &V, pos: &Position) -> Option<u16> {
        let us = pos.turn();
        if pos.king(us).is_none() {
            return Some(u16::MAX);
        }
        if pos.pieces() == 2 {
            return Some(DRAW);
        }
        let last = us.fold_wb(Rank::Seventh, Rank::Second);
        let promotes = (pos.by_piece(us.pawn()) & Bitboard::from_rank(last)).any();
        if !promotes && !pos.has_pseudo_capture() {
            return tables.read(pos);
        }
        if exploding_capture(pos, us).is_some() {
            return Some(1);
        }
        // The table tells what the other moves lead to, and without any move how
        // the game has ended.
        let (mut best, mut others, mut any) = (u16::MAX, false, false);
        for &m in pos.pseudo_legal().as_slice() {
            let left_out = Self::leaves_out(pos, m);
            if !left_out && others || !pos.legal(m) {
                continue;
            }
            any = true;
            if left_out {
                best = best.min(V::before(Self::value(tables, &pos.play(m))?));
            } else {
                others = true;
            }
        }
        if others || !any {
            best = best.min(tables.read(pos)?);
        }
        Some(best)
    }

    fn leaves_out(pos: &Position, m: Move) -> bool {
        pos.is_capture(m) || m.promotion() == Some(Role::Queen)
    }

    fn next(counts: &Counts) -> Vec<Counts> {
        let mut all = left_by_a_capture(counts);
        for side in 0..2 {
            for kind in PAWN + 1..KING {
                let mut after = *counts;
                if after[side][PAWN] > 0 {
                    after[side][PAWN] -= 1;
                    after[side][kind] += 1;
                    all.push(after);
                }
            }
        }
        all
    }
}

impl Tablebases<Atom> {
    /// The first of the moves that win soonest in a position, where the game then
    /// ends before the 50-move rule could draw it, and how many the winner makes.
    /// Only a proof whose lines may end at Syzygy's wins can be shorter. The tables
    /// tell each position after it too, so that a proof plays their win out to its
    /// end.
    pub(crate) fn quickest(self, pos: &Position) -> Option<(u32, Move)> {
        let moves = pos.legal_moves_only();
        [false, true].into_iter().find_map(|by_rule| {
            let Entry::Win(plies) = self.entry(pos, by_rule)? else {
                return None;
            };
            let quickest = moves.as_slice().iter().copied().find(|&m| {
                let next = pos.play(m);
                (by_rule || next.halfmoves() + plies - 1 <= LAST_COUNTER + 1)
                    && self.entry(&next, by_rule) == Some(Entry::Loss(plies - 1))
            });
            quickest.map(|m| (plies.div_ceil(2), m))
        })
    }
}

/// The endings that a capture can lead to. Each side loses a piece by it, and any
/// others that stand around but pawns. Both kings stay, or it ends the game, and
/// so do the bare kings.
fn left_by_a_capture(counts: &Counts) -> Vec<Counts> {
    let mut all = vec![*counts];
    for side in 0..2 {
        for kind in PAWN..KING {
            let count = counts[side][kind];
            let most = if kind == PAWN { count.min(1) } else { count };
            let without = |left: Counts| {
                (0..=most).map(move |lost| {
                    let mut left = left;
                    left[side][kind] -= lost;
                    left
                })
            };
            all = all.into_iter().flat_map(without).collect();
        }
    }
    let pieces = |left: &Counts| left.as_flattened().iter().sum::<u8>();
    all.retain(|left| left[0] != counts[0] && left[1] != counts[1] && pieces(left) > 2);
    all
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::distances::varibases::{counts, name, upright};

    /// The endings that need to be there for one.
    #[test]
    fn an_ending_needs_those_it_leads_to() {
        let needs = |ending: &str| {
            let next = Atom::next(&counts(ending).unwrap());
            let names = next.iter().map(|next| name(&upright(next, 0).0));
            names
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>()
        };
        assert_eq!(needs("KQvK"), [""; 0]);
        assert_eq!(needs("KPvK"), ["KBvK", "KNvK", "KQvK", "KRvK"]);
        // One pawn stays, whatever blows up.
        assert_eq!(
            needs("KPPvKN"),
            ["KBPvKN", "KNPvKN", "KPvK", "KQPvKN", "KRPvKN"]
        );
        // The rook may go with the queen or stay.
        assert_eq!(needs("KQRvKB"), ["KQvK", "KRvK"]);
    }
}
