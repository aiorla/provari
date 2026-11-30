//! The search for White wins within a number of White moves, as a prover
//! runs it: the depth-first proof-number search (`crate::dfpn`) on chess's
//! layer (`crate::dfpn::chess`) with Antichess's rules, network and tables
//! (`aid`), with a node budget and a deadline for each search and its
//! outcome in Antichess's terms.
//!
//! The White moves left are part of what is searched: a position with `k`
//! left is a different problem from the same one with more, and the table
//! keeps them apart. Positions are keyed without the 50-move counter, so that
//! move orders share their work: a proof records the highest counter it holds
//! at, and a refutation that relies on the 50-move rule the counter it holds
//! from. Repetitions need no handling (`rules`).

use std::time::Duration;

use crate::clock::Instant;

use serde_json::{Value as Json, json};
use shakmaty::{CastlingMode, Color, EnPassantMode, FromSetup, Position, variant::Antichess};

use crate::antichess::aid;
use crate::antichess::aid::Guide;
use crate::antichess::rules;
use crate::antichess::tablebases::{self, Tablebases};
use crate::chess::Rules;
use crate::chess::format::Written;
use crate::dfpn::Dfpn as Search;
use crate::proofs::Proof;
use crate::variant;

pub use crate::antichess::aid::{Settled, settle};

/// The most White moves a proof may need: what its 10 bits hold.
pub const MOST_NEED: u32 = (1 << 10) - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    Nodes,
    Time,
    /// The proofs filled their memory.
    Memory,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// White wins within `need` moves.
    Won { need: u32 },
    /// White does not win within the moves given.
    NotWithin,
    /// The search stopped first.
    Unknown(Stop),
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Limits {
    pub nodes: Option<u64>,
    pub deadline: Option<Instant>,
}

/// Rules that chess's search searches with Antichess's network and tables
/// (`aid`): Antichess's on provari's board (`variant::AntichessLayer`). A
/// prover is made for the rules named (`Dfpn::new`), so that a program
/// compiles the search for them once, where its other commands use it, and
/// this library holds no second copy of it.
pub trait Aided: Rules<Pos = Antichess> {
    /// The network and tables of a search, to set them.
    fn aids<'s>(search: &'s mut Search<'static, Self>) -> &'s mut aid::State<'static>;

    /// The same, to read what they counted.
    fn aids_kept<'s>(search: &'s Search<'static, Self>) -> &'s aid::State<'static>;
}

impl Aided for variant::AntichessLayer {
    fn aids<'s>(search: &'s mut Search<'static, Self>) -> &'s mut aid::State<'static> {
        search.aid()
    }

    fn aids_kept<'s>(search: &'s Search<'static, Self>) -> &'s aid::State<'static> {
        search.aid_kept()
    }
}

/// What a prover asks of the search underneath it.
trait Engine {
    fn aids(&mut self) -> &mut aid::State<'static>;
    fn aids_kept(&self) -> &aid::State<'static>;
    fn proofs_kept(&self) -> (usize, usize);
    fn clear(&mut self);
    fn proof(&self, key: u64, counter: u32) -> Option<Proof>;
    /// Searches `root` for a win within `most` White moves, with at most
    /// `nodes` nodes more and until `deadline`.
    fn run(&mut self, root: &Antichess, most: u32, nodes: Option<u64>, deadline: Instant) -> Run;
}

impl<R: Aided> Engine for Search<'static, R> {
    fn aids(&mut self) -> &mut aid::State<'static> {
        R::aids(self)
    }

    fn aids_kept(&self) -> &aid::State<'static> {
        R::aids_kept(self)
    }

    fn proofs_kept(&self) -> (usize, usize) {
        Search::proofs_kept(self)
    }

    fn clear(&mut self) {
        Search::clear(self);
    }

    fn proof(&self, key: u64, counter: u32) -> Option<Proof> {
        Search::<'static, R>::proof(self, key, counter)
    }

    fn run(&mut self, root: &Antichess, most: u32, nodes: Option<u64>, deadline: Instant) -> Run {
        self.set_most(most);
        let limit = nodes.map_or(u64::MAX, |nodes| self.nodes.saturating_add(nodes));
        self.set_limit(limit);
        self.stopped = false;
        self.set_deadline(deadline);
        let found = self.solve(root);
        Run {
            found,
            nodes: self.nodes,
            limit,
            stopped: self.stopped,
            full: self.proofs_full(),
        }
    }
}

/// How one search ended.
struct Run {
    /// The White moves the win found takes.
    found: Option<u32>,
    /// The search's nodes when it stopped, over every search before it too.
    nodes: u64,
    /// The node it had to stop at.
    limit: u64,
    /// Whether it stopped before its end.
    stopped: bool,
    /// Whether its proofs are full.
    full: bool,
}

pub struct Dfpn {
    search: Box<dyn Engine>,
    /// The threads that search together.
    pub threads: usize,
    /// Positions expanded, over every search and thread.
    pub nodes: u64,
    /// Positions expanded by their count of pieces, over every search and
    /// thread.
    pub by_pieces: [u64; 33],
}

impl Dfpn {
    /// A search by the rules `R` (`variant::AntichessLayer`) with a table of
    /// `table_mb` and proofs of `proofs_mb`, which later searches share until
    /// `clear`. Panics if the memory cannot be had.
    pub fn new<R: Aided>(table_mb: usize, proofs_mb: usize) -> Dfpn {
        Dfpn::with_threads::<R>(table_mb, proofs_mb, 1)
    }

    /// `new`'s search, run by `threads` threads that share its table and
    /// proofs (`crate::dfpn`'s threads): one is `new`'s, node for node.
    pub fn with_threads<R: Aided>(table_mb: usize, proofs_mb: usize, threads: usize) -> Dfpn {
        let search = Search::<R>::for_rules(Color::White, (table_mb, proofs_mb), threads)
            .unwrap_or_else(|error| panic!("no memory for the search: {error}"));
        Dfpn {
            search: Box::new(search),
            threads: threads.max(1),
            nodes: 0,
            by_pieces: [0; 33],
        }
    }

    /// Guides later searches by an Antichess network (`aid::Guide`), loaded
    /// for the whole process.
    pub fn set_network(&mut self, network: &'static Guide) {
        self.search.aids().set_network(network);
    }

    /// The fewest White moves left at which the network guides the search.
    pub fn set_guide_from(&mut self, moves: u32) {
        self.search.aids().set_guide_from(moves);
    }

    /// Settles later searches' positions of four pieces or fewer from
    /// tolius's tables where they can (`settle`).
    pub fn set_tablebases(&mut self, tables: Tablebases) {
        self.search.aids().set_tablebases(tables);
    }

    /// The tables the search reads, if any.
    pub fn tablebases(&self) -> Option<Tablebases> {
        self.search.aids_kept().tablebases()
    }

    /// The positions the tables have settled, over every search and thread.
    pub fn tablebase_hits(&self) -> u64 {
        self.search.aids_kept().hits
    }

    /// The proofs kept.
    pub fn proofs_len(&self) -> usize {
        self.search.proofs_kept().0
    }

    /// The most proofs the memory takes.
    pub fn proofs_capacity(&self) -> usize {
        self.search.proofs_kept().1
    }

    /// Forgets everything learned, to start afresh.
    pub fn clear(&mut self) {
        self.search.clear();
    }

    /// The shortest proof kept of a position, by its key (`rules::key`), that
    /// holds at `counter` within `budget` White moves: none for a finished
    /// game or one the tables settled, which are not kept.
    pub fn proof(&self, key: u64, counter: u32, budget: u32) -> Option<Proof> {
        self.search
            .proof(key, counter)
            .filter(|proof| proof.length <= budget)
    }

    /// Whether White, to move in `root`, wins within `most` White moves, with
    /// these limits counted from now.
    pub fn solve(&mut self, root: &Antichess, most: u32, limits: Limits) -> Outcome {
        assert_eq!(root.turn(), Color::White, "the prover proves White wins");
        // A deadline far off stands for none.
        let far = Instant::now() + Duration::from_secs(100 * 365 * 86_400);
        let deadline = limits.deadline.unwrap_or(far);
        let ran = self.search.run(root, most, limits.nodes, deadline);
        self.nodes = ran.nodes;
        self.by_pieces = self.search.aids_kept().by_pieces;
        if let Some(need) = ran.found {
            return Outcome::Won { need };
        }
        if ran.full {
            Outcome::Unknown(Stop::Memory)
        } else if !ran.stopped {
            Outcome::NotWithin
        } else if ran.nodes >= ran.limit {
            Outcome::Unknown(Stop::Nodes)
        } else {
            Outcome::Unknown(Stop::Time)
        }
    }
}

/// The most White moves a win may take when nothing says.
pub const DEFAULT_MOST: u32 = 100;
/// A search's memory, its table and its proofs, when nothing says.
pub const DEFAULT_MEMORY_MB: usize = 256;

/// A budget of nodes and seconds, counted from now; one too long to reach is
/// none.
pub fn limits(nodes: Option<u64>, seconds: Option<f64>) -> Limits {
    Limits {
        nodes,
        deadline: seconds.and_then(|seconds| {
            Instant::now().checked_add(Duration::try_from_secs_f64(seconds).ok()?)
        }),
    }
}

/// A bound on a win's White moves, as long as a proof can record.
pub fn most(most: u32) -> Result<u32, String> {
    if most <= MOST_NEED {
        Ok(most)
    } else {
        Err(format!("a win may take at most {MOST_NEED} White moves"))
    }
}

/// A position to search, from its FEN: White must be to move.
pub fn root(fen: &str) -> Result<Antichess, String> {
    let pos = crate::antichess::rules::parse_fen(fen)?;
    if pos.turn() != Color::White {
        return Err(format!(
            "{fen}: the prover proves White wins, so White must be to move"
        ));
    }
    Ok(pos)
}

/// Searches one position for a win within `most` White moves, and on a win
/// writes its proof: the result as a JSON object, with the nodes, time,
/// threads and tables' work of this search alone, and the proof.
pub fn search(
    dfpn: &mut Dfpn,
    pos: &Antichess,
    most: u32,
    limits: Limits,
) -> (Json, Option<Written>) {
    let started = Instant::now();
    let (before, hits, by_pieces) = (dfpn.nodes, dfpn.tablebase_hits(), dfpn.by_pieces);
    let outcome = dfpn.solve(pos, most, limits);
    // No position below the root has more pieces than it.
    let pieces = pos.board().occupied().count();
    let mut result = json!({
        "most": most,
        "nodes": dfpn.nodes - before,
        "ms": started.elapsed().as_millis() as u64,
        "proofs_kept": dfpn.proofs_len(),
        "nodes_by_pieces": (0..=pieces)
            .map(|n| dfpn.by_pieces[n] - by_pieces[n])
            .collect::<Vec<u64>>(),
    });
    if dfpn.threads > 1 {
        result["threads"] = json!(dfpn.threads);
    }
    if let Some(tables) = dfpn.tablebases() {
        result["tablebase_hits"] = json!(dfpn.tablebase_hits() - hits);
        // For the whole process, over its searches so far.
        result["tablebase_memory_mb"] = json!(tables.kept() >> 20);
    }
    let mut written = None;
    match outcome {
        Outcome::Won { need } => match write(dfpn, pos, most) {
            Ok(proof) => {
                result["found"] = json!(true);
                result["need"] = json!(need);
                // The highest 50-move counter the root's proof holds at, or
                // null for any.
                let root = dfpn.proof(rules::key(pos), pos.halfmoves(), most);
                result["limit"] = match root.map(|root| root.limit) {
                    Some(limit) if limit <= rules::LAST_COUNTER => json!(limit),
                    _ => Json::Null,
                };
                result["proof_positions"] = json!(proof.walked);
                written = Some(proof);
            }
            Err(error) => {
                result["found"] = json!(false);
                result["error"] = json!(error);
            }
        },
        Outcome::NotWithin => {
            result["found"] = json!(false);
            result["refuted"] = json!(true);
        }
        Outcome::Unknown(stop) => {
            result["found"] = json!(false);
            result["stopped"] = json!(match stop {
                Stop::Nodes => "nodes",
                Stop::Time => "time",
                Stop::Memory => "memory",
            });
        }
    }
    (result, written)
}

/// The proof that White, to move in `root`, wins within `most` moves, as the
/// search left it in its proofs and with its tables, in the format every
/// game shares (`chess::format`, `.pvr`): from the highest counter the
/// root's proof holds at, the tables' quickest win where they give one
/// (`tablebases::quickest`), otherwise each position's shortest proof at its
/// counter.
pub fn write(search: &Dfpn, root: &Antichess, most: u32) -> Result<Written, String> {
    let tables = search.tablebases();
    let counter = root.halfmoves();
    let (top, need) = match search.proof(rules::key(root), counter, most) {
        Some(proof) if proof.limit > counter && proof.limit <= rules::LAST_COUNTER => {
            (at_counter(root, proof.limit)?, proof.length)
        }
        Some(proof) => (root.clone(), proof.length),
        // A root already won needs no proof, and the search keeps none.
        None => (root.clone(), 0),
    };
    let mut answers = std::collections::HashMap::new();
    crate::chess::format::write(
        "antichess",
        &top,
        Color::White,
        need,
        None,
        |pos, _, budget, ordered| {
            if let Some(tables) = tables
                && let Some(m) = tablebases::quickest(tables, &mut answers, pos, budget, ordered)
            {
                return Some(m);
            }
            let m = search
                .proof(rules::key(pos), pos.halfmoves(), MOST_NEED)?
                .m?;
            ordered
                .iter()
                .copied()
                .find(|&legal| crate::antichess::packed(legal) == m)
        },
    )
}

/// The same position at another 50-move counter.
fn at_counter(pos: &Antichess, counter: u32) -> Result<Antichess, String> {
    let mut setup = pos.to_setup(EnPassantMode::Legal);
    setup.halfmoves = counter;
    Antichess::from_setup(setup, CastlingMode::Standard)
        .map_err(|error| format!("{}: {error}", rules::fen(pos)))
}

/// `search` of a position from nothing: what the search learned from earlier
/// positions is forgotten first, so that no search depends on those before.
/// With `share` it is kept instead, its proofs and table guiding this search
/// too, until the proofs fill half their room. `limits` gives the search its
/// budget once it starts.
pub fn search_next(
    dfpn: &mut Dfpn,
    pos: &Antichess,
    most: u32,
    share: bool,
    limits: impl FnOnce() -> Limits,
) -> (Json, Option<Written>) {
    let half_full = dfpn.proofs_len() > dfpn.proofs_capacity() / 2;
    if dfpn.nodes > 0 && (!share || half_full) {
        dfpn.clear();
    }
    let before = dfpn.proofs_len();
    let (mut result, proof) = search(dfpn, pos, most, limits());
    if share {
        result["proofs_before"] = json!(before);
    }
    (result, proof)
}

#[cfg(test)]
mod tests {
    use super::{Dfpn, Limits, Outcome, root, search};
    use crate::variant::AntichessLayer;

    /// After 1. e3 d6, which White wins in 14 moves and not in 8.
    const D6: &str = "rnbqkbnr/ppp1pppp/3p4/8/8/4P3/PPPP1PPP/RNBQKBNR w - - 0 2";

    /// Threads that search together win and refute where one thread does,
    /// write proofs that read back, and count every thread's nodes.
    #[test]
    fn threads_prove_and_refute_what_one_does() {
        let pos = root(D6).unwrap();
        for threads in [1, 2, 4] {
            let mut dfpn = Dfpn::with_threads::<AntichessLayer>(4, 12, threads);
            let (result, proof) = search(&mut dfpn, &pos, 14, Limits::default());
            assert_eq!(result["found"], true, "{threads} threads");
            let proof = proof.unwrap();
            let line = crate::chess::check::check_proof("proof", &proof.bytes, None);
            assert_eq!(line["valid"], true, "{threads} threads: {line}");
            assert!(proof.header.moves <= 14);
            assert!(proof.header.positions > 0);
            let by_pieces: u64 = result["nodes_by_pieces"]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| n.as_u64().unwrap())
                .sum();
            assert_eq!(by_pieces, result["nodes"].as_u64().unwrap());
            assert_eq!(result.get("threads").is_some(), threads > 1);
            dfpn.clear();
            assert_eq!(dfpn.solve(&pos, 8, Limits::default()), Outcome::NotWithin);
        }
    }

    /// varifish's network guides the search, one of generated weights
    /// steering it from the last move on: it proves and refutes what the
    /// unguided search does, through other nodes, on one thread and on
    /// two, and its proofs check. A network file of chess's guides nothing.
    #[test]
    fn varifish_network_guides_without_changing_what_is_won() {
        use crate::antichess::aid::Guide;
        let bytes = crate::antichess::network::tests::file();
        let network: &'static Guide = Box::leak(Box::new(Guide::from_bytes(&bytes).unwrap()));
        assert!(matches!(network, Guide::Varifish(_)));
        let chess = crate::nnue::tests::file_of::<crate::chess::position::Standard>();
        assert!(Guide::from_bytes(&chess).is_err());
        let pos = root(D6).unwrap();
        let mut plain = Dfpn::with_threads::<AntichessLayer>(4, 12, 1);
        let (unguided, _) = search(&mut plain, &pos, 14, Limits::default());
        for threads in [1, 2] {
            let mut dfpn = Dfpn::with_threads::<AntichessLayer>(4, 12, threads);
            dfpn.set_network(network);
            dfpn.set_guide_from(1);
            let (result, proof) = search(&mut dfpn, &pos, 14, Limits::default());
            assert_eq!(result["found"], true, "{threads} threads");
            let proof = proof.unwrap();
            let line = crate::chess::check::check_proof("proof", &proof.bytes, None);
            assert_eq!(line["valid"], true, "{threads} threads: {line}");
            if threads == 1 {
                assert_ne!(result["nodes"], unguided["nodes"]);
            }
            dfpn.clear();
            assert_eq!(dfpn.solve(&pos, 8, Limits::default()), Outcome::NotWithin);
        }
    }

    /// A search's proof in the format every game shares is one that
    /// Antichess's walk reads as its own, with the moves the format's checker
    /// accepts: the same length, and a White position for each one walked.
    #[test]
    fn writes_what_antichess_walk_reads() {
        use crate::antichess::format;
        // After 1. e3 d6, and two harder positions of the opening.
        let roots = [
            (D6, 14),
            (
                "1nbqkbnr/1ppppppp/r7/8/8/4P3/PPPP1PPP/RNBQK1NR w - - 0 1",
                16,
            ),
            (
                "rnbq1bn1/p1pppk2/p5pr/8/8/3P4/PPP2PPP/RN1QK1NR w - - 0 1",
                16,
            ),
        ];
        for (fen, most) in roots {
            let pos = root(fen).unwrap();
            let mut dfpn = Dfpn::with_threads::<AntichessLayer>(4, 12, 1);
            let (result, proof) = search(&mut dfpn, &pos, most, Limits::default());
            assert_eq!(result["found"], true, "{fen}");
            let written = proof.unwrap();
            let line = crate::chess::check::check_proof(fen, &written.bytes, None);
            assert_eq!(line["valid"], true, "{line}");
            let (header, indices) = format::decode(&written.bytes).unwrap();
            assert_eq!(header.moves, written.header.moves);
            assert_eq!(line["moves"], header.moves);
            assert_eq!(
                format::steps(&header, &indices).unwrap().len() as u64,
                written.walked,
                "{fen}"
            );
        }
    }
}
