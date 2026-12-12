//! The network that guides a game's search: one of varifish's networks for
//! the game in Stockfish's design, SFNNv20 (`sfnnv20`), Atomic's pruned for
//! provari (its `prune` makes them from varifish's files) and chess's,
//! Three-check's and Crazyhouse's read whole. It gives the dense layers, and
//! Atomic's provability model, a first layer of 1024 values, the side to
//! move's half first (`layer`). A network is a local input, as the
//! tablebases are.

mod layer;
mod sfnnv20;

pub use layer::Transformed;
pub use sfnnv20::{Accumulator, Evaluated, Inputs, KEPT, Network, RefreshCache, WHOLE, prune};
pub(crate) use sfnnv20::{
    Dense, List, PRUNED, VERSION, change_and_transform, change_rows, changed_squares, file_with,
    pairs, squares, transform_single,
};

#[cfg(test)]
pub(crate) mod tests {
    pub(crate) use super::layer::tests::Random;
    pub(crate) use super::sfnnv20::tests::{file_of, walks};

    /// A network in varifish's format, of generated weights.
    pub(crate) fn sfnnv20() -> super::Network {
        super::Network::from_bytes(&super::sfnnv20::tests::pruned()).unwrap()
    }

    /// The same weights as a game's network, whole, as varifish writes it.
    pub(crate) fn whole<K: super::Inputs>() -> super::Network<K, { super::WHOLE }> {
        super::Network::from_bytes(&super::sfnnv20::tests::file_of::<K>()).unwrap()
    }
}
