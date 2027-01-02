//! Antichess's tables. A capture has to be made where there is one, so they have
//! no position with any, and a lookup asks what each leads to.

use shakmaty::Color;

use super::varibases::{Counts, PAWN};
use super::{Set, Tablebases, Tabled, Values};
use crate::antichess::last_king::last_king;
use crate::board::Move;
use crate::chess::position::{Anti, Position};

impl Tabled for Anti {
    const GAME: &'static str = "antichess";
    const ROYAL: bool = false;
    const WINNER_ENDS: bool = false;

    /// A capture leaves one piece less.
    #[inline]
    fn holds(set: &Set, pos: &Position<Anti>) -> bool {
        pos.pieces() <= set.most + 1
    }

    /// The side to move may have pieces no more.
    fn value<V: Values>(tables: &V, pos: &Position<Anti>) -> Option<u16> {
        if !pos.has_pieces(pos.turn()) {
            return Some(0);
        }
        if !pos.has_capture() {
            return tables.read(pos);
        }
        let mut best = u16::MAX;
        for &m in pos.legal_captures().as_slice() {
            best = best.min(V::before(Self::value(tables, &pos.play(m))?));
        }
        Some(best)
    }

    fn leaves_out(pos: &Position<Anti>, m: Move) -> bool {
        pos.is_capture(m)
    }

    fn next(counts: &Counts) -> Vec<Counts> {
        let mut all = Vec::new();
        for side in 0..2 {
            let other = 1 - side;
            for taken in (0..6).map(Some).chain([None]) {
                for promoted in (1..6).map(Some).chain([None]) {
                    let mut after = *counts;
                    if let Some(kind) = taken {
                        if after[other][kind] == 0 || kind == PAWN && promoted.is_some() {
                            continue;
                        }
                        after[other][kind] -= 1;
                    }
                    if let Some(kind) = promoted {
                        if after[side][PAWN] == 0 {
                            continue;
                        }
                        after[side][PAWN] -= 1;
                        after[side][kind] += 1;
                    }
                    if after != *counts && after[other] != [0; 6] {
                        all.push(after);
                    }
                }
            }
        }
        all
    }
}

impl Tablebases<Anti> {
    /// Whether a search is to ask for a position. The tables hold every ending
    /// of so many pieces, or against a king alone of some more, and a capture
    /// that must be made leaves one piece less. Any other position they are
    /// unlikely to tell, and to find that out takes time.
    #[inline]
    pub(crate) fn reach(self, pos: &Position<Anti>) -> bool {
        let Set { whole, most, .. } = *self.0;
        let pieces = pos.pieces();
        let within = |most| pieces <= most || pieces == most + 1 && pos.has_capture();
        within(whole)
            || within(most)
                && Color::ALL
                    .iter()
                    .any(|&side| last_king(pos, side).is_some())
    }
}
