//! Test driver wrapping `Dfpn<R>` with per-search `Limits` and `Outcome`
//! across chess, Chess960, Three-check, Crazyhouse, Antichess, and Atomic.

#![allow(dead_code)]

use std::time::Duration;

use shakmaty::Color;

use provari::chess::{Aid, Rules};
use provari::clock::Instant;
use provari::dfpn::Dfpn;
use provari::proofs::Proof;
use provari::variant;

/// A time no search reaches: a deadline so far off stands for none.
const FAR: Duration = Duration::from_secs(100 * 365 * 86_400);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    Nodes,
    Time,
    /// The proofs filled their memory.
    Memory,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The attacker wins within `need` moves.
    Won { need: u32 },
    /// The attacker has no forced win, or none within the moves given.
    Refuted,
    /// The search stopped first.
    Unknown(Stop),
}

/// What bounds one search: the most attacker moves a win may take, the nodes
/// it may expand, and when it must stop.
#[derive(Clone, Copy, Debug, Default)]
pub struct Limits {
    pub most: Option<u32>,
    pub nodes: Option<u64>,
    pub deadline: Option<Instant>,
}

/// A search and what it has learned, which later searches of the same
/// attacker's wins share until `clear`.
pub struct Prover<R: Rules = variant::Chess> {
    search: Dfpn<'static, R>,
    /// The side whose wins the kept proofs are.
    attacker: Color,
    /// The threads that search together.
    pub threads: usize,
    /// Positions expanded, over every search and thread.
    pub nodes: u64,
}

impl<R: Rules> Prover<R> {
    /// A search with a table and proofs of these megabytes, run by `threads`
    /// threads that share them (`provari::dfpn`'s threads).
    pub fn new(memory: (usize, usize), threads: usize) -> Result<Prover<R>, String> {
        let search = Dfpn::for_rules(Color::White, memory, threads)
            .map_err(|error| format!("no memory for the search: {error}"))?;
        Ok(Prover {
            search,
            attacker: Color::White,
            threads: threads.max(1),
            nodes: 0,
        })
    }

    /// What the game's search is given beyond its rules (`chess::Aid`), to
    /// set it for later searches and to read what it counted.
    pub fn aid(&mut self) -> &mut <R::Aid as Aid<R>>::State<'static> {
        self.search.aid()
    }

    /// The search itself, for what reads its proofs (`format::from_search`).
    pub fn search(&self) -> &Dfpn<'static, R> {
        &self.search
    }

    /// The proofs kept.
    pub fn proofs_len(&self) -> usize {
        self.search.proofs_kept().0
    }

    /// Forgets everything learned, to start afresh.
    pub fn clear(&mut self) {
        self.search.clear();
    }

    /// The shortest proof kept of a position, by its key (`chess::key`), that
    /// holds at `counter`: none for a mated position, which is not kept.
    pub fn proof(&self, key: u64, counter: u32) -> Option<Proof> {
        self.search.proof(key, counter)
    }

    /// The root's proof and disproof numbers where the last search left them.
    pub fn root_numbers(&self) -> Option<(u32, u32)> {
        self.search.root_numbers
    }

    /// Whether `attacker` forces a win from `root`, whoever is to move there,
    /// within these limits counted from now. What was learned of the other
    /// side's wins is forgotten first.
    pub fn solve(&mut self, root: &R::Pos, attacker: Color, limits: Limits) -> Outcome {
        if attacker != self.attacker {
            if self.nodes > 0 {
                self.search.clear();
            }
            self.attacker = attacker;
            self.search.set_attacker(attacker);
        }
        self.search.set_bound(limits.most);
        let found = self.run(root, limits);
        self.outcome(found)
    }

    /// After a win in `length` moves, looks for shorter ones within what is
    /// left of the same budget, and returns the shortest found, the passes
    /// that took, and whether no shorter win exists. `most` is the bound later
    /// searches keep, as the passes set their own.
    pub fn shorten(&mut self, root: &R::Pos, length: u32, most: Option<u32>) -> (u32, u32, bool) {
        let shortening = self.search.shorten(root, length, |_, _| {});
        self.nodes = self.search.nodes;
        self.search.set_bound(most);
        (shortening.length, shortening.passes, shortening.shortest)
    }

    fn budget(&mut self, limits: Limits) -> u64 {
        let search = &mut self.search;
        let limit = limits
            .nodes
            .map_or(u64::MAX, |nodes| search.nodes.saturating_add(nodes));
        search.set_limit(limit);
        search.stopped = false;
        // A deadline far off stands for none.
        let far = Instant::now() + FAR;
        search.set_deadline(limits.deadline.unwrap_or(far));
        limit
    }

    fn run(&mut self, root: &R::Pos, limits: Limits) -> (Option<u32>, u64) {
        let limit = self.budget(limits);
        let found = self.search.solve(root);
        self.nodes = self.search.nodes;
        (found, limit)
    }

    fn outcome(&self, (found, limit): (Option<u32>, u64)) -> Outcome {
        let search = &self.search;
        if let Some(need) = found {
            return Outcome::Won { need };
        }
        // Only a root whose disproof number is 0 is refuted, whatever else
        // ended the search.
        let refuted = search
            .root_numbers
            .is_some_and(|(_, disproof)| disproof == 0);
        if search.proofs_full() {
            Outcome::Unknown(Stop::Memory)
        } else if refuted {
            Outcome::Refuted
        } else if search.nodes >= limit {
            Outcome::Unknown(Stop::Nodes)
        } else {
            Outcome::Unknown(Stop::Time)
        }
    }
}
