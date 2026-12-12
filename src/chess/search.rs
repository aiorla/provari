//! Helpers shared by provari's chess-variant drivers: validating a move-limit
//! bound (`most`) and classifying an already-ended root position (`over`).

use shakmaty::Color;

use crate::chess::{Ending, Game, LAST_COUNTER, counter, ending};

/// The most attacker moves a proof may need: what its 10 bits hold.
pub const MOST_NEED: u32 = (1 << 10) - 1;

/// A bound on a win's attacker moves, as long as a proof can record.
pub fn most(most: u32) -> Result<u32, String> {
    if most <= MOST_NEED {
        Ok(most)
    } else {
        Err(format!("a win may take at most {MOST_NEED} attacker moves"))
    }
}

/// How a game has ended at `pos`, if it has: the winner, none for a draw, and
/// why, in the words Atomic's results use.
pub fn over<P: Game>(pos: &P) -> Option<(Option<Color>, &'static str)> {
    let moves = pos.legal_moves().len();
    match ending(pos, moves) {
        // Only a mate is a win that the variant's own rules do not call.
        Ending::Won(winner) if pos.is_variant_end() || !pos.is_check() => {
            Some((Some(winner), "variant_loss"))
        }
        Ending::Won(winner) => Some((Some(winner), "checkmate")),
        Ending::Drawn if moves == 0 => Some((None, "stalemate")),
        Ending::Drawn if pos.dead() => Some((None, "insufficient_material")),
        Ending::Drawn => Some((None, "variant_draw")),
        Ending::Open if Color::ALL.into_iter().all(|color| pos.cannot_win(color)) => {
            Some((None, "insufficient_material"))
        }
        Ending::Open if counter(pos) > LAST_COUNTER => Some((None, "fifty_moves")),
        Ending::Open => None,
    }
}
