//! An estimate of what a search still needs (`Dfpn::keep_estimate`): the
//! nodes until it ends, how wide the range is, and how likely it is to win at
//! all with many times the nodes.
//!
//! The estimate reads signs of how the search goes (`SIGNS`):
//!
//! - the root's proof and disproof numbers, and how they grow;
//! - of the positions that took many nodes, the share won and the share
//!   refuted: a search that settles none of its large parts is far from
//!   settling the whole;
//! - what the guide thinks of the positions that the search expands;
//! - the pieces on the board, and the limit on the moves, if there is one;
//! - how many of the pieces still stand where they began, and what the
//!   network thinks of the root, where the game tells (`Rules::view`);
//! - for how long the guide has thought the attacker's positions won: a search
//!   that has looked nearly done for a while is one of the slow ones.
//!
//! The numbers of one moment jump about, so those that change are averaged
//! over the last doubling of the nodes. How much a sign counts can depend on
//! the pieces on the board: with few of them most signs tell less.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use super::Numbers;
use super::guide::GuideStep;

/// The parts of a doubling of the nodes that are averaged apart, so that the
/// last ones make up the last doubling at any moment.
const PARTS: usize = 4;

/// The positions followed are those that took one node in so many, or more,
/// in a visit.
const FOLLOWED: u32 = 12;

/// The sizes, in doublings below the search's own, whose shares won and
/// refuted are signs.
const SIZES: std::ops::Range<usize> = 4..10;

/// As far as an estimate looks: to so many nodes in all, or in a long search
/// to so many times its own.
const HORIZON: f64 = 1e10;
const TIMES: f64 = 4.0;

/// The doublings ahead that a model tells apart: the searches that it learnt
/// from went no farther.
const FARTHEST: usize = 12;

/// The nodes from which a search's signs tell enough.
const FROM: u64 = 1 << 18;

/// What the signs are, in their order (`Signs::now`).
pub(super) const SIGNS: [&str; 12] = [
    "proof",
    "disproof",
    "proof_growth",
    "won",
    "refuted",
    "guide_attacking",
    "guide_defending",
    "pieces",
    "most",
    "home",
    "value",
    "hoped",
];

/// The place of the pieces among the signs.
const PIECES: usize = 7;

/// The most that the network's view of the root counts, in centipawns.
const DECIDED: i32 = 1500;

/// The guide thinks the attacker's positions won where the logarithm of their
/// odds is above this, on the average of a doubling of the nodes.
const HOPED: f64 = 3.0;

/// A search's root, as far as its signs go.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Root {
    pub(super) hash: u64,
    /// The pieces on the board, and those that stand where such a piece
    /// begins.
    pub(super) pieces: u32,
    pub(super) home: u32,
    /// What the network thinks of it for the attacker, in centipawns.
    pub(super) value: i32,
    /// The limit on the moves, if any.
    pub(super) most: Option<u32>,
}

/// What a search showed over a part of a doubling of its nodes.
#[derive(Clone, Copy, Default)]
struct Span {
    /// How often the root was looked at, and the sums of its proof and
    /// disproof numbers' logarithms.
    seen: f64,
    numbers: [f64; 2],
    /// How many positions the guide judged with the defender to move and with
    /// the attacker, and the sums of what it thought of them.
    judged: [f64; 2],
    logits: [f64; 2],
}

/// Positions' hashes are as good as random already.
#[derive(Default)]
struct Hashed(u64);

impl Hasher for Hashed {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(byte);
        }
    }

    fn write_u64(&mut self, hash: u64) {
        self.0 = hash;
    }
}

/// What a search keeps to tell its signs.
#[derive(Default)]
pub(super) struct Signs {
    root: Option<Root>,
    /// The nodes searched before the signs began (from a checkpoint), and
    /// when they were last told of the search.
    from: u64,
    nodes: u64,
    /// By the part of a doubling at which the search was.
    spans: Vec<Span>,
    /// The nodes that the positions followed took, by hash.
    followed: HashMap<u64, u64, BuildHasherDefault<Hashed>>,
    /// The nodes at which `followed` drops the positions that are small now.
    sweep: u64,
    /// By the logarithm of a position's nodes.
    sizes: [Size; 32],
}

/// The positions that took 2^n nodes or more, and of those that took less
/// than twice as many the ones won and the ones refuted.
#[derive(Clone, Copy, Default)]
struct Size {
    reached: u32,
    won: u32,
    refuted: u32,
}

impl Signs {
    /// Starts afresh at `nodes` for a root, or goes on if it is the last
    /// search's.
    pub(super) fn begin(&mut self, nodes: u64, root: Root) {
        if self.root != Some(root) {
            *self = Signs {
                root: Some(root),
                from: nodes,
                ..Signs::default()
            };
        }
    }

    /// The least nodes of a visit that count, at `nodes`.
    pub(super) fn least(nodes: u64) -> u64 {
        (nodes >> FOLLOWED).max(16)
    }

    fn span(&mut self, nodes: u64) -> &mut Span {
        let part = part(nodes);
        if self.spans.len() <= part {
            self.spans.resize(part + 1, Span::default());
        }
        &mut self.spans[part]
    }

    /// Sees the root's numbers at `nodes`.
    pub(super) fn see(&mut self, nodes: u64, (proof, disproof): (u32, u32)) {
        self.nodes = nodes;
        let span = self.span(nodes);
        span.seen += 1.0;
        span.numbers[0] += f64::from(proof.max(1)).log2();
        span.numbers[1] += f64::from(disproof.max(1)).log2();
        if nodes >= self.sweep {
            self.sweep = 2 * nodes;
            let small = nodes >> (FOLLOWED - 1);
            self.followed.retain(|_, taken| *taken >= small);
        }
    }

    /// Hears what the guide thinks of a position expanded at `nodes`.
    pub(super) fn judge(&mut self, nodes: u64, attacking: bool, step: GuideStep) {
        let span = self.span(nodes);
        span.judged[usize::from(attacking)] += 1.0;
        span.logits[usize::from(attacking)] += f64::from(step.logit());
    }

    /// Follows a position whose visit took `nodes` and left it with these
    /// numbers.
    pub(super) fn visit(&mut self, hash: u64, nodes: u64, least: u64, numbers: Numbers) {
        let before = match self.followed.get_mut(&hash) {
            Some(taken) => {
                let before = *taken;
                *taken += nodes;
                before
            }
            None if nodes < least => return,
            None => {
                self.followed.insert(hash, nodes);
                0
            }
        };
        let taken = before + nodes;
        let place = |nodes: u64| bits(nodes).min(self.sizes.len());
        let (from, to) = (place(before), place(taken));
        for size in &mut self.sizes[from..to] {
            size.reached += 1;
        }
        let size = &mut self.sizes[to - 1];
        if numbers.proof == 0 {
            size.won += 1;
        } else if numbers.disproof == 0 {
            size.refuted += 1;
        }
    }

    /// The signs now: none before they saw a whole doubling, nor where nothing
    /// guides the search.
    pub(super) fn now(&self) -> Option<[f64; SIGNS.len()]> {
        let root = self.root?;
        if self.nodes < FROM.max(2 * self.from) {
            return None;
        }
        // The parts before `end`, summed.
        let sum = |end: usize, parts: usize| {
            let mut sum = Span::default();
            for span in &self.spans[end.saturating_sub(parts)..end] {
                sum.seen += span.seen;
                for i in 0..2 {
                    sum.numbers[i] += span.numbers[i];
                    sum.judged[i] += span.judged[i];
                    sum.logits[i] += span.logits[i];
                }
            }
            sum
        };
        // The last doubling, with the part that has just begun, and the one
        // two doublings before it.
        let last = self.spans.len();
        let now = sum(last, PARTS + 1);
        let then = sum(last.saturating_sub(2 * PARTS + 1), PARTS);
        if now.judged == [0.0; 2] {
            return None;
        }
        let numbers = now.numbers.map(|sum| sum / now.seen.max(1.0));
        let before = match then.seen {
            0.0 => numbers[0],
            seen => then.numbers[0] / seen,
        };
        let logits = |i: usize| now.logits[i] / now.judged[i].max(1.0);
        let size = bits(self.nodes) - 1;
        // The doublings before this one, each as it looked when it began, and
        // the part of this one.
        let hoped = |size: usize| {
            let before = sum(size * PARTS, PARTS);
            match before.judged[1] {
                0.0 => 0.0,
                judged => 1.0 / (1.0 + (HOPED - before.logits[1] / judged).exp()),
            }
        };
        let begun = (self.nodes as f64).log2() - size as f64;
        let whole: f64 = (bits(FROM) - 1..size).map(hoped).sum();
        let below = |doublings: usize| size.saturating_sub(doublings).min(self.sizes.len());
        let sizes = &self.sizes[below(SIZES.end)..below(SIZES.start)];
        let reached: u32 = sizes.iter().map(|size| size.reached).sum();
        let share = |settled: fn(&Size) -> u32| {
            let settled: u32 = sizes.iter().map(settled).sum();
            ((f64::from(settled) + 0.5) / (f64::from(reached) + 1.0)).log2()
        };
        Some([
            numbers[0],
            numbers[1],
            numbers[0] - before,
            share(|size| size.won),
            share(|size| size.refuted),
            logits(1),
            logits(0),
            f64::from(root.pieces),
            f64::from(root.most.unwrap_or(0)),
            f64::from(root.home),
            f64::from(root.value.clamp(-DECIDED, DECIDED)),
            whole + begun * hoped(size),
        ])
    }
}

/// What a search still needs, as far as its signs tell (`Dfpn::estimate`).
#[derive(Clone, Debug, PartialEq)]
pub struct Estimate {
    /// The nodes until a tenth of the searches with such signs have ended,
    /// won or refuted, half of them, and nine tenths. None if that takes them
    /// over the horizon.
    pub low: Option<u64>,
    pub left: Option<u64>,
    pub high: Option<u64>,
    /// The nodes from here to as far as the estimate looks.
    pub horizon: u64,
    /// How likely the search is won within them, and how likely it is
    /// refuted.
    pub won: f64,
    pub refuted: f64,
    /// How likely it is won by the time that its nodes have doubled once,
    /// twice and so on, the last time as far as the estimate looks: from
    /// these a page tells how likely a win is within a time.
    pub wins: Vec<f64>,
}

impl Estimate {
    /// As the program reports it.
    pub fn json(&self) -> serde_json::Value {
        let round = |chance: f64| (chance * 1000.0).round() / 1000.0;
        serde_json::json!({
            "low": self.low,
            "left": self.left,
            "high": self.high,
            "horizon": self.horizon,
            "won": round(self.won),
            "refuted": round(self.refuted),
            "wins": self.wins.iter().map(|&chance| round(chance)).collect::<Vec<_>>(),
        })
    }
}

/// The weights of a logistic model that reads the signs.
pub(super) struct Weights {
    /// Of one, of how near the doubling is that the model tells of (`near`),
    /// of how far off it is in doublings, over 4, and of its square, of the
    /// search's size, and of that by how far off.
    pub(super) base: [f64; 6],
    /// Of each sign, of it by how near the doubling is, and of it by the
    /// pieces on the board.
    pub(super) signs: [[f64; 3]; SIGNS.len()],
}

impl Weights {
    fn chance(&self, signs: &[f64; SIGNS.len()], size: f64, ahead: usize) -> f64 {
        let far = ahead.min(FARTHEST) as f64 / 4.0;
        let near = 1.0 / (1.0 + far);
        let size = (size - 20.0) / 4.0;
        let base = [1.0, near, far, far * far, size, size * far];
        let mut logit: f64 = base
            .iter()
            .zip(self.base)
            .map(|(x, weight)| x * weight)
            .sum();
        for (sign, [always, soon, pieces]) in signs.iter().zip(self.signs) {
            logit += sign * (always + soon * near + pieces * signs[PIECES]);
        }
        // Never none, nor all.
        1.0 / (1.0 + (-logit.clamp(-20.0, 20.0)).exp())
    }
}

/// A game's model of how its searches end. It learnt from two kinds of
/// positions: some whose wins are known, or as good as sure, and ordinary
/// ones out of games, hopeless ones too. The first are won sooner or later,
/// while a search of the others that has gone on for a while may never end.
pub(super) struct Model {
    /// How likely the search is one of an ordinary position.
    pub(super) ordinary: Weights,
    /// How likely a search still going is won in its next doubling but some
    /// (`ahead`), if the position is one of the first kind.
    pub(super) known: Weights,
    /// If it is an ordinary one, how likely it is won then, and refuted.
    pub(super) won: Weights,
    pub(super) refuted: Weights,
}

impl Model {
    /// What a search with these signs at `nodes` still needs.
    pub(super) fn estimate(&self, signs: &[f64; SIGNS.len()], nodes: u64) -> Estimate {
        let now = nodes.max(1) as f64;
        let size = now.log2();
        let doublings = (HORIZON / now).max(TIMES).log2();
        let left = |doublings: f64| (now * (doublings.exp2() - 1.0)).round() as u64;
        let mut ends = [(0.9, None), (0.5, None), (0.1, None)];
        // The searches of either kind that still go on.
        let ordinary = self.ordinary.chance(signs, size, 0);
        let (mut first, mut second) = (1.0 - ordinary, ordinary);
        let (mut won, mut refuted) = (0.0, 0.0);
        let mut wins = Vec::new();
        let mut ahead = 0;
        while (ahead as f64) < doublings {
            let width = (doublings - ahead as f64).min(1.0);
            // Every way to end wears them down at a steady rate.
            let rate = |weights: &Weights| -(-weights.chance(signs, size, ahead)).ln_1p() * width;
            let (known, win, lose) = (rate(&self.known), rate(&self.won), rate(&self.refuted));
            let going = first + second;
            let ended = -second * (-win - lose).exp_m1();
            won -= first * (-known).exp_m1();
            won += ended * win / (win + lose);
            refuted += ended * lose / (win + lose);
            wins.push(won);
            first *= (-known).exp();
            second -= ended;
            for (share, end) in &mut ends {
                if end.is_none() && first + second <= *share {
                    let part = (going / *share).ln() / (going / (first + second)).ln();
                    *end = Some(left(ahead as f64 + part * width));
                }
            }
            ahead += 1;
        }
        Estimate {
            low: ends[0].1,
            left: ends[1].1,
            high: ends[2].1,
            horizon: left(doublings),
            won,
            refuted,
            wins,
        }
    }
}

/// The bits of a number: one more than its logarithm, rounded down.
fn bits(number: u64) -> usize {
    (u64::BITS - number.leading_zeros()) as usize
}

/// The part of a doubling in which a search is at `nodes`.
fn part(nodes: u64) -> usize {
    ((nodes.max(1) as f64).log2() * PARTS as f64) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dfpn::{LOST, WON};

    /// A search's signs average the last doubling of its nodes, and tell how
    /// far the numbers grew over two and what became of the larger positions.
    /// None come before a whole doubling was seen, or without a guide.
    #[test]
    fn signs_tell_how_a_search_goes() {
        let run = |from: u64, guided: bool| {
            let mut signs = Signs::default();
            let root = Root {
                hash: 7,
                pieces: 12,
                home: 5,
                value: -2_000,
                most: Some(9),
            };
            signs.begin(from, root);
            let mut told = None;
            for nodes in (from..=1 << 20).step_by(1024).skip(1) {
                signs.see(nodes, (nodes as u32, 8));
                if guided && nodes.is_multiple_of(1 << 14) {
                    signs.judge(nodes, true, GuideStep::Band(1.5));
                    signs.judge(nodes, false, GuideStep::Band(0.5));
                }
                told = told.or(signs.now().map(|_| nodes));
            }
            for i in 0..100 {
                let numbers = match i {
                    0..25 => WON,
                    25..35 => LOST,
                    _ => Numbers {
                        proof: 5,
                        disproof: 5,
                    },
                };
                signs.visit(i, 5_000, 256, numbers);
            }
            (told, signs.now())
        };
        let (told, signs) = run(0, true);
        assert_eq!(told, Some(FROM));
        // The mean of a logarithm over its last doubling is 0.44 below its
        // end. The 100 positions grew through three of the sizes that count.
        let logit = 3f64.ln();
        let expected = [
            19.557,
            3.0,
            2.0,
            (25.5f64 / 301.0).log2(),
            (10.5f64 / 301.0).log2(),
            logit,
            -logit,
            12.0,
            9.0,
            5.0,
            -1500.0,
            // For two doublings
            2.0 / (1.0 + (HOPED - logit).exp()),
        ];
        for ((sign, expected), name) in signs.unwrap().iter().zip(expected).zip(SIGNS) {
            assert!((sign - expected).abs() < 0.02, "{name}: {sign}");
        }
        assert_eq!(run(1 << 18, true).0, Some(1 << 19));
        assert_eq!(run(0, false), (None, None));
    }

    /// A position counts at every size it grew through, over all its visits,
    /// and is won or refuted at its size then. A small one doesn't count.
    #[test]
    fn positions_count_by_all_their_nodes() {
        let mut signs = Signs::default();
        let open = Numbers {
            proof: 2,
            disproof: 3,
        };
        signs.visit(1, 1_000, 512, open);
        signs.visit(1, 100, 512, open);
        signs.visit(1, 3_000, 512, WON);
        signs.visit(2, 400, 512, WON);
        let sizes: Vec<_> = (9..13)
            .map(|size| (signs.sizes[size].reached, signs.sizes[size].won))
            .collect();
        assert_eq!(sizes, [(1, 0), (1, 0), (1, 0), (1, 1)]);
        assert_eq!(signs.sizes.iter().map(|size| size.reached).sum::<u32>(), 13);
        assert_eq!(signs.sizes.iter().map(|size| size.refuted).sum::<u32>(), 0);
    }

    /// A model that gives every search the same chances in each doubling.
    fn steady(ordinary: f64, known: f64, won: f64, refuted: f64) -> Model {
        let weights = |chance: f64| Weights {
            base: [(chance / (1.0 - chance)).ln(), 0.0, 0.0, 0.0, 0.0, 0.0],
            signs: [[0.0; 3]; SIGNS.len()],
        };
        Model {
            ordinary: weights(ordinary),
            known: weights(known),
            won: weights(won),
            refuted: weights(refuted),
        }
    }

    /// The range tells when a tenth of the searches, half and nine tenths have
    /// ended, and the chances how, up to where the estimate looks.
    #[test]
    fn tells_when_such_searches_end() {
        let near = |a: Option<u64>, b: f64| {
            let a = a.unwrap() as f64;
            assert!((a / b - 1.0).abs() < 1e-3, "{a} for {b}");
        };
        let signs = [1.0; SIGNS.len()];
        let nodes = 1 << 20;
        let n = nodes as f64;
        // Half of them win in each doubling.
        let none = 1e-8;
        let half = steady(none, 0.5, none, none);
        let estimate = half.estimate(&signs, nodes);
        near(estimate.low, n * (1.0 / 0.9 - 1.0));
        near(estimate.left, n);
        near(estimate.high, 9.0 * n);
        near(Some(estimate.horizon), HORIZON - n);
        assert!((estimate.won - (1.0 - n / HORIZON)).abs() < 1e-6);
        assert!(estimate.refuted < 1e-6);
        // The nodes double 13 times and a bit until the horizon.
        assert_eq!(estimate.wins.len(), 14);
        for (won, doublings) in estimate.wins[..13].iter().zip(1..) {
            assert!((won - (1.0 - 0.5f64.powi(doublings))).abs() < 1e-6);
        }
        assert_eq!(estimate.wins.last(), Some(&estimate.won));
        // Ordinary ones: a quarter go on after each, as many won as refuted.
        let estimate = steady(1.0 - none, none, 0.5, 0.5).estimate(&signs, nodes);
        near(estimate.left, n * (2f64.sqrt() - 1.0));
        assert!((estimate.won - estimate.refuted).abs() < 1e-6);
        // Most are ordinary, and hardly any of those ends.
        let estimate = steady(0.8, 0.5, none, none).estimate(&signs, nodes);
        near(estimate.low, n);
        assert_eq!((estimate.left, estimate.high), (None, None));
        assert!((estimate.won - 0.2).abs() < 1e-3);
        // A long search looks as far as four times its nodes.
        let nodes = 8_000_000_000;
        let estimate = half.estimate(&signs, nodes);
        assert_eq!(estimate.horizon, 3 * nodes);
        near(estimate.left, nodes as f64);
        assert_eq!(estimate.high, None);
        assert_eq!(estimate.wins.len(), 2);
        assert!((estimate.won - 0.75).abs() < 1e-6);
    }

    /// A game's own model gives chances for any signs, however odd.
    #[test]
    fn every_model_gives_chances() {
        use crate::dfpn::fitted::model;
        assert!(model("suicide", false).is_none());
        for game in ["atomic", "chess", "antichess"] {
            let model = model(game, false).unwrap();
            for sign in [-1e4, -1.0, 0.0, 1.0, 1e4] {
                for nodes in [1 << 18, 1 << 30, 1 << 40] {
                    let estimate = model.estimate(&[sign; SIGNS.len()], nodes);
                    let (won, refuted) = (estimate.won, estimate.refuted);
                    assert!(won >= 0.0 && refuted >= 0.0, "{estimate:?}");
                    assert!(won + refuted <= 1.0 + 1e-9, "{estimate:?}");
                    let end = |end: Option<u64>| end.unwrap_or(u64::MAX);
                    assert!(end(estimate.low) <= end(estimate.left), "{estimate:?}");
                    assert!(end(estimate.left) <= end(estimate.high), "{estimate:?}");
                    assert!(estimate.wins.is_sorted(), "{estimate:?}");
                    assert_eq!(estimate.wins.last(), Some(&won), "{estimate:?}");
                }
            }
        }
    }
}
