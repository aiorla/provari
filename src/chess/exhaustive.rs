//! Exhaustive search for the fewest attacker moves that force a win, one
//! length at a time: the baseline that the proof-number search must agree
//! with. Only small lengths are within its reach.
//!
//! It ignores repetitions, which the search counts as draws: a win within so
//! many attacker moves exists exactly when one exists that never repeats a
//! position, as the moves left shrink along every line of it.

use std::collections::HashMap;

use shakmaty::Color;

use crate::chess::{Ending, Game, LAST_COUNTER, counter, ending, key};

/// The fewest attacker moves, up to `most`, in which `attacker` forces a win
/// from `root`, whoever is to move there.
pub fn fewest<P: Game>(root: &P, attacker: Color, most: u32) -> Option<u32> {
    let mut known = HashMap::new();
    (0..=most).find(|&moves| {
        if root.turn() == attacker {
            attacker_wins(root, attacker, moves, &mut known)
        } else {
            defender_loses(root, attacker, moves, &mut known)
        }
    })
}

/// What is known of the attacker's positions: by key, 50-move counter and
/// moves left.
type Known = HashMap<(u64, u32, u32), bool>;

/// The attacker, to move, wins within `moves`.
fn attacker_wins<P: Game>(pos: &P, attacker: Color, moves: u32, known: &mut Known) -> bool {
    let legal = pos.legal_moves();
    match ending(pos, legal.len()) {
        Ending::Won(winner) => return winner == attacker,
        Ending::Drawn => return false,
        Ending::Open => {}
    }
    if moves == 0 || counter(pos) > LAST_COUNTER {
        return false;
    }
    let entry = (key(pos), counter(pos), moves);
    if let Some(&won) = known.get(&entry) {
        return won;
    }
    let won = legal.iter().any(|&m| {
        let mut after = pos.clone();
        after.play_unchecked(m);
        defender_loses(&after, attacker, moves - 1, known)
    });
    known.insert(entry, won);
    won
}

/// The defender, to move, has lost or loses whatever it plays, the attacker
/// then winning within `moves`.
fn defender_loses<P: Game>(pos: &P, attacker: Color, moves: u32, known: &mut Known) -> bool {
    let legal = pos.legal_moves();
    match ending(pos, legal.len()) {
        Ending::Won(winner) => return winner == attacker,
        Ending::Drawn => return false,
        Ending::Open => {}
    }
    if counter(pos) > LAST_COUNTER {
        return false;
    }
    legal.iter().all(|&m| {
        let mut after = pos.clone();
        after.play_unchecked(m);
        attacker_wins(&after, attacker, moves, known)
    })
}

#[cfg(test)]
mod tests {
    use shakmaty::{Chess, Color};

    use super::fewest;
    use crate::chess::parse_fen;

    fn mate(fen: &str, attacker: Color, most: u32) -> Option<u32> {
        fewest(&parse_fen::<Chess>(fen).unwrap(), attacker, most)
    }

    #[test]
    fn finds_the_fewest_moves() {
        // The back rank: Ra8.
        let back = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1";
        assert_eq!(mate(back, Color::White, 3), Some(1));
        assert_eq!(mate(back, Color::Black, 2), None);
        // Mated already, for the side that mated only.
        let mated = "R5k1/5ppp/8/8/8/8/8/6K1 b - - 1 1";
        assert_eq!(mate(mated, Color::White, 0), Some(0));
        assert_eq!(mate(mated, Color::Black, 2), None);
        // King and queen against king, the king cut off on the edge.
        assert_eq!(
            mate("7k/8/5K2/8/8/8/8/Q7 w - - 0 1", Color::White, 3),
            Some(2)
        );
        // The defender to move: Black's only move is Kg8, and Qb8 mates.
        let forced = "7k/8/6K1/8/8/8/8/1Q6 b - - 0 1";
        assert_eq!(mate(forced, Color::White, 3), Some(1));
        assert_eq!(mate(forced, Color::White, 0), None);
    }

    #[test]
    fn the_fifty_move_rule_draws_unless_the_move_mates() {
        // Ra8 mates and is no capture: it counts at counter 99, and nothing
        // does once the counter has reached 100.
        assert_eq!(
            mate("6k1/5ppp/8/8/8/8/8/R5K1 w - - 99 80", Color::White, 2),
            Some(1)
        );
        assert_eq!(
            mate("6k1/5ppp/8/8/8/8/8/R5K1 w - - 100 80", Color::White, 2),
            None
        );
        // A mate in two that makes no capture or pawn move needs counter 97.
        let two = "7k/8/5K2/8/8/8/8/Q7 w - - 97 80";
        assert_eq!(mate(two, Color::White, 3), Some(2));
        let late = "7k/8/5K2/8/8/8/8/Q7 w - - 98 80";
        assert_eq!(mate(late, Color::White, 3), None);
    }
}
