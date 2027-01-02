//! Antichess under Lichess's rules, as provari proves it on chess's layer
//! (`chess::Rules`): its rules on shakmaty's (`rules`), varifish's network
//! for the game (`network`), which aids its search (`aid`) as tables do
//! (`distances`, `syzygy`), and the prover that runs
//! it for White's wins within a number of moves (`search`), with its proof
//! format (`format`).

pub mod aid;
pub mod format;
pub mod last_king;
pub mod network;
pub mod rules;
pub mod search;
pub mod syzygy;
pub mod walls;
