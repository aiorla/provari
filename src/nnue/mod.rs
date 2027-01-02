//! The network that guides a game's search: varifish's for chess, Three-check
//! or Crazyhouse, and one made from varifish's for Atomic, all in Stockfish's
//! design, SFNNv20 (`sfnnv20`). It gives the dense layers, and Atomic's
//! provability model, a first layer of 1024 values, the side to move's half
//! first (`layer`). A network is a local input, as the tablebases are.

mod layer;
mod sfnnv20;

pub use layer::Transformed;
pub use sfnnv20::{
    Accumulator, Evaluated, Inputs, Network, ROWS, RefreshCache, Taught, inputs, sum_rows,
};
pub(crate) use sfnnv20::{
    Dense, List, PRUNED, VERSION, change_rows, changed_squares, file_with, pairs, squares,
    transform_single,
};

#[cfg(test)]
pub(crate) mod tests {
    pub(crate) use super::layer::tests::Random;
    pub(crate) use super::sfnnv20::tests::{
        Evaluations, file_of, network, start_of, taught, taught_twice, walks, whole,
    };
}
