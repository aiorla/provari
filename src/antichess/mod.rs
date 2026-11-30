//! Antichess under Lichess's rules, as provari proves it on chess's layer
//! (`chess::Rules`): its rules on shakmaty's (`rules`), varifish's network
//! for the game (`network`) and tolius's depth-to-win tables
//! (`tablebases`), which aid its search (`aid`), and the prover that runs
//! it for White's wins within a number of moves (`search`), with its proof
//! format (`format`). Fairy-Stockfish's network (`nnue`), which guided the
//! search before varifish's, is read where the program has the `antichess`
//! feature.

pub mod aid;
pub mod exhaustive;
pub mod format;
pub mod network;
#[cfg(feature = "antichess")]
pub mod nnue;
pub mod rules;
pub mod search;
pub mod tablebases;

use shakmaty::Square;

use crate::board::Move;

/// The 16-bit move of a shakmaty Antichess move: no castling, no drops.
pub fn packed(m: shakmaty::Move) -> Move {
    let from = m.from().unwrap_or(Square::A1);
    match m {
        shakmaty::Move::EnPassant { .. } => Move::en_passant(from, m.to()),
        _ => match m.promotion() {
            Some(role) => Move::promote(from, m.to(), role),
            None => Move::normal(from, m.to()),
        },
    }
}
