//! `provari refine`: a proof made smaller by trying other moves. Where its
//! subproofs are largest first, each attacker position's other moves are
//! searched with a budget in proportion to its subproof, and a move whose
//! proof comes out smaller replaces it, if the whole proof then still holds
//! and shrinks. It tries harder rather than claiming the smallest proof.
//! Proofs are maps from attacker positions to their winning moves, measured
//! by the proof's walk (`walk`), in every game: the game's search comes from
//! the caller, which knows its guide and tables. Shorter wins are
//! `--shorten`'s, which does that better within the search.

use std::collections::HashSet;
use std::path::Path;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use shakmaty::{Color, Move};

use crate::chess::format::{self, Walked, Written};
use crate::chess::position::Position;
use crate::chess::{Game, key, listed, packed};
use crate::lines::Verdicts;
use crate::walk::{Measure, Moves, Status, Walk, measure, measure_after, status, winning};

/// What a refinement makes smaller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Objective {
    /// The proof's tree, its attacker positions counted along every line.
    Size,
    /// The distinct attacker positions it lists, which follow a search's
    /// work best.
    Positions,
}

/// A refinement's settings.
#[derive(Clone, Copy)]
pub struct Settings {
    pub objective: Objective,
    /// The budget of all its searches together, whichever comes first: one
    /// at least. Nodes alone repeat a run exactly.
    pub nodes: Option<u64>,
    pub seconds: Option<f64>,
}

/// A search for the attacker's win from a position, within a node budget
/// and a deadline: the nodes it took, and the proof it found as moves.
pub type Search<'a, P> = dyn FnMut(&P, u64, Instant) -> Result<(u64, Option<Moves>), String> + 'a;

/// Passes of tries, each from the largest subproof down: the 16 largest
/// with four times their subtree's nodes, where a smaller proof saves most,
/// within half the budget; then every one with as many nodes as its subtree,
/// where cheap gains lie; then every one with four and sixteen times as
/// many. Each: the budget's factor, the most positions, and the share of the
/// budget spent by its end, in percent.
const PASSES: [(u64, usize, u64); 4] = [
    (4, 16, 50),
    (1, usize::MAX, 100),
    (4, usize::MAX, 100),
    (16, usize::MAX, 100),
];

/// Makes the proof of `attacker`'s win from `root`, either side to move
/// there, smaller within the budget: the refined proof's moves, and what
/// changed as JSON. The refined proof is for the checker like any other.
/// `holds` tells whether moves make a proof by the 50-move rule too (`written`),
/// whose counter the walk here leaves out.
pub fn refine<P: Game>(
    root: &P,
    attacker: Color,
    mut moves: Moves,
    tables: &impl Verdicts<P>,
    settings: &Settings,
    search: &mut Search<'_, P>,
    holds: &dyn Fn(&Moves) -> bool,
) -> Result<(Moves, Value), String> {
    if settings.nodes.is_none() && settings.seconds.is_none() {
        return Err("refine needs --nodes or --seconds, the budget of all its tries".into());
    }
    let started = Instant::now();
    // From a defender's root, as a sampled position's proof starts, the
    // measures of its replies' subproofs.
    let walk_from_root = |moves: &Moves| -> Result<(Walk<P>, Measure), String> {
        let mut walk = Walk::default();
        let measure = if root.turn() == attacker {
            measure(root, attacker, moves, tables, &mut walk)?
        } else {
            measure_after(root, attacker, moves, tables, &mut walk)?
        };
        Ok((walk, measure))
    };
    let (mut walk, before) = walk_from_root(&moves)?;
    let mut now = before;
    let listed_before = size(root, attacker, &moves, tables);
    let mut listed_now = listed_before;
    let distinct = settings.objective == Objective::Positions;
    if let Some(seconds) = settings.seconds
        && !(0.0..=1e9).contains(&seconds)
    {
        return Err("bad seconds".into());
    }
    let deadline = started + Duration::from_secs_f64(settings.seconds.unwrap_or(3.2e7));
    let total = settings.nodes;
    // A pass's end: its share of each budget given, of the nodes and of the
    // time, and whether nodes are left at all.
    let pass_cap = |share: u64| total.map_or(u64::MAX, |total| total / 100 * share);
    let pass_end = |share: u64| match settings.seconds {
        Some(seconds) => {
            deadline.min(started + Duration::from_secs_f64(seconds * share as f64 / 100.0))
        }
        None => deadline,
    };
    let left = |nodes: u64| total.is_none_or(|total| nodes < total);
    let mut tried = HashSet::new();
    let (mut pass, mut in_pass) = (0, 0);
    let (mut tries, mut replaced, mut nodes) = (0u64, 0u64, 0u64);
    'positions: while Instant::now() < deadline && left(nodes) {
        let (factor, most, share) = PASSES[pass];
        let (cap, end) = (pass_cap(share), pass_end(share));
        // The attacker position with the largest subproof now, untried with
        // this budget.
        let next_candidate = (in_pass < most && nodes < cap && Instant::now() < end)
            .then(|| {
                walk.measures
                    .iter()
                    .filter(|(key, measure)| measure.tree >= 2 && !tried.contains(&(**key, factor)))
                    .max_by_key(|(key, measure)| (measure.tree, **key))
                    .map(|(key, measure)| (*key, *measure))
            })
            .flatten();
        let Some((here, current)) = next_candidate else {
            if pass + 1 == PASSES.len() {
                break;
            }
            (pass, in_pass) = (pass + 1, 0);
            continue;
        };
        in_pass += 1;
        tried.insert((here, factor));
        let Some(pos) = walk.positions.get(&here).cloned() else {
            continue;
        };
        let Some(Some(chosen)) = moves.get(&here).copied() else {
            continue;
        };
        let mut best: Option<(Move, Moves, u64)> = None;
        let current_size = if distinct {
            size(&pos, attacker, &moves, tables) as u64
        } else {
            current.tree
        };
        let mut spent = false;
        for m in listed(&pos) {
            if m == chosen {
                continue;
            }
            let mut next = pos.clone();
            next.play_unchecked(m);
            if status(&next, attacker) != Status::Open {
                continue;
            }
            if Instant::now() >= deadline || !left(nodes) {
                spent = true;
                break;
            }
            if nodes >= cap || Instant::now() >= end {
                break;
            }
            let budget = current
                .tree
                .saturating_mul(factor)
                .max(4096)
                .min(cap - nodes);
            let (spent_nodes, found) = search(&next, budget, end)?;
            tries += 1;
            nodes += spent_nodes;
            let Some(found_moves) = found else {
                continue;
            };
            let size = if distinct {
                let mut local = found_moves.clone();
                local.insert(here, Some(m));
                size(&pos, attacker, &local, tables) as u64
            } else {
                let mut alone = Walk::<P>::default();
                measure_after(&next, attacker, &found_moves, tables, &mut alone)?.tree + 1
            };
            if size < current_size && best.as_ref().is_none_or(|best| size < best.2) {
                best = Some((m, found_moves, size));
            }
        }
        if spent {
            break 'positions;
        }
        if let Some((m, found_moves, _)) = best {
            let mut trial = moves.clone();
            for (key, found) in found_moves {
                trial.entry(key).or_insert(found);
            }
            trial.insert(here, Some(m));
            // Kept only if the whole proof still holds and shrinks: positions
            // it shares keep their old moves, and a repetition voids it, or a
            // higher 50-move counter than those moves win at.
            let trial_listed = if distinct {
                size(root, attacker, &trial, tables)
            } else {
                0
            };
            if let Ok((trial_walk, measure)) = walk_from_root(&trial)
                && if distinct {
                    trial_listed < listed_now
                } else {
                    measure.tree < now.tree
                }
                && holds(&trial)
            {
                moves = trial;
                walk = trial_walk;
                now = measure;
                if distinct {
                    listed_now = trial_listed;
                }
                replaced += 1;
            }
        }
    }
    // The positions the proof lists, as JSON lines would: the same measure
    // as before refining, whatever the format written.
    let listed = size(root, attacker, &moves, tables);
    let mut result = json!({
        "objective": match settings.objective {
            Objective::Size => "size",
            Objective::Positions => "positions",
        },
        "positions_before": listed_before,
        "positions_after": listed,
        "tree_before": before.tree,
        "tree_after": now.tree,
        "length_before": before.length,
        "length_after": now.length,
        "tries": tries,
        "replaced": replaced,
        "nodes": nodes,
        "ms": started.elapsed().as_millis() as u64,
    });
    if let Some(total) = total {
        result["node_limit"] = json!(total);
    }
    if let Some(seconds) = settings.seconds {
        result["seconds"] = json!(seconds);
    }
    Ok((moves, result))
}

/// A proof of `attacker`'s win by its moves, in the proof format
/// (`chess::format`), with lines ended by the tables' verdicts where given.
pub fn written<K: Walked>(
    root: &K::Shakmaty,
    attacker: Color,
    tables: Option<format::Verdicts<'_, K>>,
    moves: &Moves,
) -> Result<Written, String> {
    let played = |pos: &Position<K>, _, listed: &[_]| {
        // Before version 4 the tables could also win a position, or lose the one before
        // it, by a capture alone, whose proof holds no move for it then.
        let wins = |&m: &_| {
            let lost = |told: format::Decided| !told.win;
            pos.is_capture(m) && tables.is_some_and(|tables| tables(&pos.play(m)).is_some_and(lost))
        };
        let m = moves.get(&pos.key()).and_then(|m| m.map(packed));
        m.or_else(|| listed.iter().copied().find(wins))
    };
    format::write(root, attacker, crate::format::MOST, tables, played)
}

/// Writes that proof into a file.
pub fn write<K: Walked>(
    root: &K::Shakmaty,
    attacker: Color,
    tables: Option<format::Verdicts<'_, K>>,
    path: &Path,
    moves: &Moves,
) -> Result<(), String> {
    format::save(path, &written(root, attacker, tables, moves)?.bytes)
}

/// The distinct attacker positions a proof lists from its root: tablebase
/// wins included, wins at once left out. From a defender's root, those its
/// replies' subproofs list.
pub fn size<P: Game>(root: &P, attacker: Color, moves: &Moves, tables: &impl Verdicts<P>) -> usize {
    let mut seen = HashSet::new();
    let mut listed = 0;
    let mut pending = Vec::new();
    if root.turn() == attacker {
        pending.push(root.clone());
    } else {
        replies(root, attacker, tables, &mut pending);
    }
    while let Some(pos) = pending.pop() {
        if !seen.insert(key(&pos)) || winning(&pos, attacker).is_some() {
            continue;
        }
        listed += 1;
        if tables.verdict(&pos) == Some(true) {
            continue;
        }
        let Some(Some(m)) = moves.get(&key(&pos)) else {
            continue;
        };
        let mut after = pos.clone();
        after.play_unchecked(*m);
        replies(&after, attacker, tables, &mut pending);
    }
    listed
}

/// A defender position's replies, each an attacker position to prove: none
/// once the game is over or the tables have the defender lost.
fn replies<P: Game>(after: &P, attacker: Color, tables: &impl Verdicts<P>, pending: &mut Vec<P>) {
    if status(after, attacker) != Status::Open || tables.verdict(after) == Some(false) {
        return;
    }
    for reply in listed(after) {
        let mut next = after.clone();
        next.play_unchecked(reply);
        if status(&next, attacker) == Status::Open {
            pending.push(next);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    use serde_json::Value;
    use shakmaty::{Color, EnPassantMode, Position as _, fen::Fen, variant::Atomic};

    use super::{Objective, Settings, refine, write, written};
    use crate::board::{Atom, Position};
    use crate::dfpn::{Dfpn, Guide};
    use crate::walk::{Moves, strategy};

    /// A win in four that the search proves in some 70 nodes.
    const WIN_IN_FOUR: &str =
        "r1bqkbnr/1p1p2pp/p1n2p2/1B2p3/3PP3/2P2N2/PP3PPP/R1BQK2R w KQkq - 0 1";

    /// A small budget.
    fn settings(objective: Objective) -> Settings {
        Settings {
            objective,
            nodes: Some(20_000),
            seconds: None,
        }
    }

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("provari-refine-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The moves of a search's proof of `attacker`'s win from `root`, read
    /// back from the proof as written.
    fn moves_of(search: &Dfpn, root: &Atomic, attacker: Color, length: u32) -> Moves {
        assert_eq!(search.attacker(), attacker);
        let proof = crate::format::from_search(search, root, length, None, 1).unwrap();
        let (header, indices) = crate::chess::format::decode(&proof.bytes).unwrap();
        strategy::<Atom>(&header, &indices, &()).unwrap().2
    }

    /// Atomic's search with the hand-crafted guide, as refine's tries run it.
    fn tries(
        attacker: Color,
    ) -> impl FnMut(&Atomic, u64, Instant) -> Result<(u64, Option<Moves>), String> {
        move |next, budget, end| {
            let mut search = Dfpn::new(next, None, Guide::Hand, end, (16, 8));
            search.set_limit(budget);
            search.set_attacker(attacker);
            let found = search.solve(next);
            let moves = found.map(|length| moves_of(&search, next, attacker, length));
            Ok((search.nodes, moves))
        }
    }

    /// The search's proof of `pos`'s win for `attacker`, as moves.
    fn found_from(pos: &Atomic, attacker: Color) -> Moves {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut search = Dfpn::new(pos, None, Guide::None, deadline, (16, 8));
        search.set_attacker(attacker);
        let length = search.solve(pos).unwrap();
        moves_of(&search, pos, attacker, length)
    }

    fn found(fen: &str) -> (Atomic, Moves) {
        let root: Atomic = crate::position(fen).unwrap();
        let moves = found_from(&root, root.turn());
        (root, moves)
    }

    /// The win in four refined by each objective with a small budget into
    /// proofs that the checker accepts, no worse by the objective's own
    /// measure.
    #[test]
    fn refines_into_proofs_that_check() {
        let dir = scratch("objectives");
        let (root, moves) = found(WIN_IN_FOUR);
        for (objective, measure) in [
            (Objective::Size, "tree"),
            (Objective::Positions, "positions"),
        ] {
            let (refined, result) = refine(
                &root,
                root.turn(),
                moves.clone(),
                &(),
                &settings(objective),
                &mut tries(root.turn()),
                &|moves| written::<Atom>(&root, root.turn(), None, moves).is_ok(),
            )
            .unwrap();
            let number = |when: &str| result[format!("{measure}_{when}")].as_u64().unwrap();
            assert!(number("after") <= number("before"), "{result}");
            assert!(result["tries"].as_u64().unwrap() > 0, "{result}");
            let out = dir.join(format!("{measure}.pvr"));
            write::<Atom>(&root, root.turn(), None, &out, &refined).unwrap();
            assert!(crate::chess::check::run(&[out.display().to_string()]).unwrap());
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A proof from the defender's move, as a sampled position's starts, is
    /// refined as any other into a proof the checker accepts, no larger by
    /// its objective, still rooted there.
    #[test]
    fn refines_from_a_defender_position() {
        let root: Atomic = crate::position(WIN_IN_FOUR).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut search = Dfpn::new(&root, None, Guide::None, deadline, (16, 8));
        assert!(search.solve(&root).is_some());
        let board = Position::of(&root);
        let m = search.proof_move(&board).unwrap();
        let mut after = root.clone();
        after.play_unchecked(board.to_shakmaty(m));
        let moves = found_from(&after, Color::White);
        let dir = scratch("defender");
        for (objective, measure) in [
            (Objective::Size, "tree"),
            (Objective::Positions, "positions"),
        ] {
            let (refined, result) = refine(
                &after,
                Color::White,
                moves.clone(),
                &(),
                &settings(objective),
                &mut tries(Color::White),
                &|moves| written::<Atom>(&after, Color::White, None, moves).is_ok(),
            )
            .unwrap();
            let (before, after_refining) = (
                result[format!("{measure}_before")].as_u64().unwrap(),
                result[format!("{measure}_after")].as_u64().unwrap(),
            );
            assert!(after_refining <= before, "{result}");
            let out = dir.join(format!("{measure}.pvr"));
            write::<Atom>(&after, Color::White, None, &out, &refined).unwrap();
            let bytes = fs::read(&out).unwrap();
            let checked = crate::chess::check::check_proof(measure, &bytes, None);
            assert_eq!(checked["valid"], true, "{checked}");
            let header = bytes.split(|&b| b == b'\n').next().unwrap();
            let header: Value = serde_json::from_slice(header).unwrap();
            let fen = Fen::from_position(&after, EnPassantMode::Legal).to_string();
            assert_eq!(header["root"], fen);
            assert_eq!(header["attacker"], "white");
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn needs_a_budget() {
        let (root, moves) = found(WIN_IN_FOUR);
        let mut settings = settings(Objective::Size);
        settings.nodes = None;
        let mut tries = tries(root.turn());
        let attacker = root.turn();
        assert!(
            refine(&root, attacker, moves, &(), &settings, &mut tries, &|_| {
                true
            })
            .is_err()
        );
    }

    #[test]
    fn refuses_invalid_seconds() {
        let (root, moves) = found(WIN_IN_FOUR);
        for bad in [-1.0, f64::NAN, f64::INFINITY, 2e9] {
            let mut settings = settings(Objective::Size);
            settings.seconds = Some(bad);
            let mut tries = tries(root.turn());
            assert!(
                refine(
                    &root,
                    root.turn(),
                    moves.clone(),
                    &(),
                    &settings,
                    &mut tries,
                    &|_| true,
                )
                .is_err(),
                "accepted {bad}"
            );
        }
    }
}
