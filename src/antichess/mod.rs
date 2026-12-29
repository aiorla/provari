//! Antichess under Lichess's rules, as provari proves it on chess's layer
//! (`chess::Rules`): its rules on shakmaty's (`rules`), varifish's network
//! for the game (`network`), which aids its search (`aid`) as tables do
//! (`distances`, `syzygy`), and the prover that runs
//! it for White's wins within a number of moves (`search`), with its proof
//! format (`format`). Fairy-Stockfish's network (`nnue`), which guided the
//! search before varifish's, is read where the program has the `antichess`
//! feature.

pub mod aid;
pub mod format;
pub mod last_king;
pub mod network;
#[cfg(feature = "antichess")]
pub mod nnue;
pub mod rules;
pub mod search;
pub mod syzygy;
