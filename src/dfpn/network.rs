//! A game's network in its search (`nnue`). The first layers along a
//! thread's line, each computed from its parent's as the search goes down,
//! are every game's alike (`Frames`): Atomic's guide reads them, with its
//! model and its grading of moves (`dfpn::atomic`), and so does the guide of
//! a game that has its network and nothing more (`Networked`: chess,
//! Three-check and Crazyhouse searched as `variant::Guided` of the game),
//! which calls a position decided at five pawns, as EF-PN does.

use std::marker::PhantomData;

use super::{Child, Dfpn};
use crate::chess::position::Position;
use crate::chess::{Aid, Rules};
use crate::nnue::{Accumulator, Inputs, Network, RefreshCache, Transformed, WHOLE};

/// The evaluation that decides a position for a network of varifish's own:
/// five pawns, of 208 each.
const DECISIVE: i32 = 5 * 208;

/// What a thread keeps of a network whose first layer has H values a side.
pub struct Frames<const H: usize> {
    /// The first layer at each depth of the line, each computed from its
    /// parent's.
    pub(super) line: Vec<Accumulator<H>>,
    /// The first layer at each king square, for the network's refreshes.
    cache: Option<RefreshCache<H>>,
    /// The expanded position's first layer as the dense layers and a model
    /// read it.
    pub(super) transformed: Box<Transformed>,
}

impl<const H: usize> Default for Frames<H> {
    fn default() -> Frames<H> {
        Frames {
            line: Vec::new(),
            cache: None,
            transformed: Box::default(),
        }
    }
}

impl<const H: usize> Frames<H> {
    /// The network's evaluation for the side to move of the position the
    /// search expands `level` moves below its root, with its first layer
    /// transformed into `transformed`. The line's first layers follow the
    /// search down: this depth's from its parent's, which the parent
    /// computed when it expanded.
    #[inline(always)]
    pub(super) fn value<K: Inputs>(
        &mut self,
        network: &Network<K, H>,
        level: usize,
        pos: &Position<K>,
    ) -> i32 {
        if self.line.len() <= level {
            self.line.resize_with(level + 1, Accumulator::default);
        }
        let (parents, frames) = self.line.split_at_mut(level);
        let frame = &mut frames[0];
        match parents.last() {
            Some(parent) => {
                let cache = self.cache.get_or_insert_with(|| RefreshCache::new(network));
                network.update(parent, pos, frame, cache);
            }
            None => network.refresh(pos, frame),
        }
        network.transform_at(frame, pos, &mut self.transformed);
        let value = network.output_at(&self.transformed, frame, pos);
        debug_assert_eq!(value, network.evaluate(pos));
        debug_assert!(self.transformed.values == network.evaluate_layer(pos));
        value
    }
}

/// The guide of a game by its network alone, one of varifish's own for the
/// game `K`, read whole: the aid of `variant::Guided` of the game. None
/// unless a search is given one (`Guided::set_network`), and then the
/// search is the game's plain one, move for move.
pub struct Networked<K>(PhantomData<K>);

/// What each thread of such a game's search keeps: the network and its
/// first layers along the line.
pub struct Guided<'a, K: Inputs> {
    network: Option<&'a Network<K, WHOLE>>,
    frames: Frames<WHOLE>,
}

impl<'a, K: Inputs> Guided<'a, K> {
    /// Has the network guide the searches that follow.
    pub fn set_network(&mut self, network: &'a Network<K, WHOLE>) {
        self.network = Some(network);
    }
}

impl<K: Inputs, R: Rules<Board = Position<K>, Aid = Networked<K>>> Aid<R> for Networked<K> {
    type Shared<'a> = Option<&'a Network<K, WHOLE>>;
    type State<'a> = Guided<'a, K>;
    type Memo = ();
    const STEPS: bool = true;

    fn state(network: Self::Shared<'_>) -> Guided<'_, K> {
        Guided {
            network,
            frames: Frames::default(),
        }
    }

    fn shared<'a>(state: &Self::State<'a>) -> Self::Shared<'a> {
        state.network
    }

    /// The band of the network's evaluation, where the search has one.
    #[inline]
    fn step(
        search: &mut Dfpn<'_, R>,
        pos: &Position<K>,
        attacking: bool,
        _: &[Child],
        _held: u32,
    ) -> Option<f32> {
        let network = search.var.aid.network?;
        Some(band(search, network, pos, attacking))
    }
}

/// 2 where the network has the attacker five pawns ahead, 0 where it has the
/// defender so, and 1 between. A function of its own, out of `score`: a
/// call beside an evaluation.
#[inline(never)]
fn band<K: Inputs, R: Rules<Board = Position<K>, Aid = Networked<K>>>(
    search: &mut Dfpn<'_, R>,
    network: &Network<K, WHOLE>,
    pos: &Position<K>,
    attacking: bool,
) -> f32 {
    let level = search.path.len();
    let value = search.var.aid.frames.value(network, level, pos);
    let value = if attacking { value } else { -value };
    if value >= DECISIVE {
        2.0
    } else if value <= -DECISIVE {
        0.0
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use shakmaty::{Color, FromSetup};

    use super::super::Dfpn;
    use crate::chess::{Networks, parse_fen};
    use crate::nnue;
    use crate::variant::{self, Guided};

    /// A game's search with its network finds, within four moves, the wins
    /// the plain search finds, through other nodes, on one thread and on
    /// two; given no network, the guided search is the plain one node for
    /// node; and in a build that asserts, each first layer it carried down
    /// its line is the position's own (`Frames::value`).
    fn guides<G: Networks>(fens: &[&str])
    where
        G::Pos: FromSetup,
    {
        let network = nnue::tests::whole::<G::Kind>();
        let mut guides = false;
        for fen in fens {
            let root: G::Pos = parse_fen(fen).unwrap();
            let plain_search = |threads| {
                let mut search = Dfpn::<G>::for_rules(Color::White, (16, 8), threads).unwrap();
                search.set_bound(Some(4));
                search
            };
            let guided_search = |threads| {
                let mut search =
                    Dfpn::<Guided<G>>::for_rules(Color::White, (16, 8), threads).unwrap();
                search.set_bound(Some(4));
                search
            };
            let mut plain = plain_search(1);
            let found = plain.solve(&root).is_some();
            let mut unset = guided_search(1);
            assert_eq!(unset.solve(&root).is_some(), found, "{fen}");
            assert_eq!(unset.nodes, plain.nodes, "{fen}");
            for threads in [1, 2] {
                let mut guided = guided_search(threads);
                guided.aid().set_network(&network);
                assert_eq!(guided.solve(&root).is_some(), found, "{fen} {threads}");
                guides |= threads == 1 && guided.nodes != plain.nodes;
            }
        }
        assert!(guides);
    }

    #[test]
    fn a_network_guides_chess_without_changing_what_is_won() {
        guides::<variant::Chess>(&[
            "8/8/8/3k4/8/8/8/R3K3 w - - 0 1",
            "r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1",
            "kbK5/pp6/1P6/8/8/8/8/R7 w - - 0 1",
            "2r3k1/5ppp/8/8/3N4/8/5PPP/3RR1K1 w - - 0 1",
        ]);
    }

    #[test]
    fn a_network_guides_three_check_without_changing_what_is_won() {
        guides::<variant::ThreeCheck>(&[
            "8/8/8/3k4/8/8/8/R3K3 w - - 3+3 0 1",
            "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 1+3 4 4",
            "4k3/8/8/8/8/8/8/R3K2R w KQ - 2+3 0 1",
            "6k1/5ppp/8/8/8/8/5PPP/3RR1K1 w - - 2+3 0 1",
        ]);
    }

    #[test]
    fn a_network_guides_crazyhouse_without_changing_what_is_won() {
        guides::<variant::Crazyhouse>(&[
            "6k1/5ppp/8/8/8/8/8/4K3[QR] w - - 0 1",
            "r5rk/5p1p/5R2/4B3/8/8/7P/7K[Nn] w - - 0 1",
            "r4rk1/ppp2ppp/8/8/8/8/PPP2PPP/R4RK1[QRNNBPqrbbnp] w - - 0 20",
        ]);
    }
}
