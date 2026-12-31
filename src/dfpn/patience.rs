//! Which of the attacker's moves an Antichess search goes on with
//! (`Rules::PATIENCE`).
//!
//! A proof number counts what is still open below a move, not what it takes to
//! settle it. A move that leads nowhere can keep the same number for tens of
//! millions of nodes, while the line below it only gets longer, and by its
//! number alone no other move ever looks cheaper. Two more things tell how
//! soon a move will be won, as the wins inside long searches show. A move
//! whose number has fallen from its highest is close: often one defence is
//! left. And nodes tell against a move once they are more than usual for
//! its highest number. From there on, the longer it has taken, the longer it
//! will take.
//!
//! So a position picks the move with the least of all three taken together
//! (`Tried::worth`), and goes on with it until it could count as much as the
//! next best. The position's own number stays the proof number of the move it
//! picks: nodes compare the moves of one position, and added to its number they
//! would add up along a line.

use super::INFINITY;

/// The first bits of the nodes that a table's entry keeps (`Spent::pack`),
/// and of the number.
const NODES_BITS: u32 = 10;
const NUMBER_BITS: u32 = 4;

/// What a position after one of the attacker's moves has taken so far.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Spent {
    /// The nodes used below it, over all its visits.
    pub nodes: u64,
    /// Its highest proof number.
    pub highest: u32,
}

impl Spent {
    /// Both in 24 bits, which a table's entry has for the work behind it: the
    /// first bits of each, rounded for the nodes, and by how many more it is
    /// longer. The nodes come first, so that entries stay in their order.
    pub fn pack(self) -> u64 {
        let short = |number: u64, bits: u32| {
            let longer = (u64::BITS - number.leading_zeros()).saturating_sub(bits);
            (longer, number >> longer)
        };
        let nodes = self.nodes.min((1 << 40) - 1);
        let (longer, _) = short(nodes, NODES_BITS);
        // Rounded up it may be one bit longer.
        let (longer, first) = short(nodes + (1 << longer >> 1), NODES_BITS);
        let (above, start) = short(u64::from(self.highest), NUMBER_BITS);
        (u64::from(longer) << NODES_BITS | first) << 9 | u64::from(above) << NUMBER_BITS | start
    }

    /// What `pack` kept.
    pub fn unpack(packed: u64) -> Spent {
        let long = |packed: u64, bits: u32| (packed & ((1 << bits) - 1)) << (packed >> bits);
        Spent {
            nodes: long(packed >> 9, NODES_BITS),
            highest: long(packed & 0x1ff, NUMBER_BITS) as u32,
        }
    }
}

/// One of the attacker's moves as its position weighs it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Tried {
    pub spent: Spent,
    number: u32,
    /// What it counts as beside the other moves.
    pub worth: u32,
}

impl Tried {
    /// A move with its proof number, where each unit of a number usually takes
    /// up to `patience` nodes. It counts as its number, times the square root
    /// of how far that has fallen, times how many more nodes than usual it has
    /// used.
    pub fn new(mut spent: Spent, number: u32, patience: u64) -> Tried {
        spent.highest = spent.highest.max(number);
        let mut worth = number;
        // Most moves are at their highest with few nodes, and count as they are.
        let plain = number == spent.highest && spent.nodes <= patience * u64::from(number);
        if !plain && (1..INFINITY).contains(&number) {
            let fallen = f64::from(number) / f64::from(spent.highest);
            let counts = f64::from(number) * fallen.sqrt() * excess(spent, patience);
            worth = (counts as u32).clamp(1, INFINITY - 1);
        }
        Tried {
            spent,
            number,
            worth,
        }
    }

    /// How far its proof number may rise and how many more nodes it may use
    /// before it could count as `limit`. Once its nodes tell, it may come
    /// half the way with each, so that both together stay below the limit.
    pub fn turn(self, limit: u32, patience: u64) -> (u32, u64) {
        if limit >= INFINITY {
            return (INFINITY, u64::MAX);
        }
        let highest = f64::from(self.spent.highest);
        let nodes = self.spent.nodes as f64;
        let usual = patience as f64 * highest;
        let (counts, more) = if nodes * 1.25 <= usual {
            (f64::from(limit), usual - nodes)
        } else {
            let half = (f64::from(limit) / f64::from(self.worth)).max(1.0).sqrt();
            (
                f64::from(self.worth) * half,
                nodes.max(usual) * half - nodes,
            )
        };
        // The proof number with which it counts as so much.
        let alone = counts / excess(self.spent, patience);
        let most = if alone >= highest {
            alone
        } else {
            highest * (alone / highest).powf(2.0 / 3.0)
        };
        let most = (most.min(f64::from(INFINITY - 1)) as u32).max(self.number.saturating_add(1));
        (most.min(INFINITY), (more as u64).max(64))
    }
}

/// How many times the usual nodes for its highest number a move has used, 1 up
/// to those.
fn excess(spent: Spent, patience: u64) -> f64 {
    let usual = patience as f64 * f64::from(spent.highest);
    (spent.nodes as f64 / usual).max(1.0)
}

#[cfg(test)]
mod tests {
    use super::{INFINITY, Spent, Tried};

    const USUAL: u64 = 32;

    fn worth(number: u32, highest: u32, nodes: u64) -> u32 {
        Tried::new(Spent { nodes, highest }, number, USUAL).worth
    }

    /// A move counts as its number up to the usual nodes for its highest one, as
    /// harder beyond them, and as easier the further its number has fallen.
    #[test]
    fn nodes_count_against_a_move_and_a_fall_for_it() {
        assert_eq!(worth(7, 0, 0), 7);
        assert_eq!(worth(1_000, 1_000, 32_000), 1_000);
        assert_eq!(worth(1_000, 1_000, 96_000), 3_000);
        assert_eq!(worth(250, 1_000, 32_000), 125);
        assert_eq!(worth(250, 1_000, 96_000), 375);
        // Settled moves stay so, and no open one ever counts as settled.
        assert_eq!(worth(0, 1_000, 64_000), 0);
        assert_eq!(worth(INFINITY, 1_000, 64_000), INFINITY);
        assert_eq!(worth(INFINITY - 1, INFINITY - 1, u64::MAX), INFINITY - 1);
        assert_eq!(worth(1, INFINITY - 1, 0), 1);
    }

    /// A move that stays within its turn doesn't count as more than the limit,
    /// and each turn gives it something to use.
    #[test]
    fn a_turn_ends_before_the_limit() {
        for (number, highest, nodes, limit) in [
            (1, 1, 0, 2),
            (100, 100, 1_000, 125),
            (100, 100, 3_000, 125),
            (100, 100, 40_000, 1_800),
            (300, 1_000, 5_000, 400),
            (300, 1_000, 900_000, 5_000),
            (700_000, 900_000, 80_000_000, 1_900_000),
        ] {
            let tried = Tried::new(Spent { nodes, highest }, number, USUAL);
            assert!(tried.worth <= limit);
            let (most, more) = tried.turn(limit, USUAL);
            assert!(most > number && more >= 64);
            // One unit and one node are lost to rounding.
            let end = Spent {
                nodes: nodes + more - 1,
                highest,
            };
            let end = Tried::new(end, most - 1, USUAL);
            assert!(
                end.worth <= limit.max(number + 1),
                "{tried:?} {limit}: {end:?}"
            );
        }
        let alone = Tried::new(Spent::default(), 5, USUAL);
        assert_eq!(alone.turn(INFINITY, USUAL), (INFINITY, u64::MAX));
    }

    /// A table's entry keeps the nodes to one part in a thousand and the number
    /// to one in eight, never too high, and two entries in the order of their nodes.
    #[test]
    fn an_entry_keeps_nodes_and_number() {
        let steps = |bits| {
            (0..bits).flat_map(|bit| [1_u64 << bit, (1 << bit) + (1 << bit) / 3, (2 << bit) - 1])
        };
        let mut last = 0;
        for nodes in std::iter::once(0).chain(steps(39)) {
            for highest in std::iter::once(0).chain(steps(29)) {
                let packed = Spent {
                    nodes,
                    highest: highest as u32,
                }
                .pack();
                let kept = Spent::unpack(packed);
                assert!(packed < 1 << 24);
                assert!(
                    kept.nodes.abs_diff(nodes) <= nodes >> 10,
                    "{nodes}: {kept:?}"
                );
                assert!(
                    u64::from(kept.highest) <= highest
                        && highest - u64::from(kept.highest) <= highest >> 3,
                    "{highest}: {kept:?}"
                );
                assert!(packed >> 9 >= last >> 9);
                last = packed;
            }
        }
    }
}
