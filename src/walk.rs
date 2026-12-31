//! A proof's walk, in every game: a proof here is a map from attacker
//! positions to their winning moves, one move a position whatever its
//! 50-move counter, and walking it measures each attacker position's
//! subproof, its tree and its length. A position met again at another
//! counter is the same position for a repetition, so the walk catches a
//! repetition as a cycle. A tree counts the attacker positions of the
//! strategy tree, a position reached along two lines twice, as proof numbers
//! count leaves. `refine` works on proofs so kept, and writes them in the
//! proof format, whose own walk then tells them apart by counter again.

use std::collections::{HashMap, HashSet};

use shakmaty::{Color, Move};

use crate::chess::format::{Header, Walked, read};
use crate::chess::position::Position;
use crate::chess::{Ending, Game, LAST_COUNTER, counter, ending, key, listed};
use crate::lines::Verdicts;

/// Attacker positions, by key (`chess::key`), and their winning moves; none
/// for a tablebase win.
pub type Moves = HashMap<u64, Option<Move>>;

/// A subproof's tree size and length in attacker moves.
pub use crate::lines::Measure;

/// How a position stands for the attacker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Open,
    Won,
    Over,
}

/// How `pos` stands for `attacker`: won, open within the 50-move limit, or
/// over otherwise.
pub fn status<P: Game>(pos: &P, attacker: Color) -> Status {
    match ending(pos, pos.legal_moves().len()) {
        Ending::Won(winner) if winner == attacker => Status::Won,
        Ending::Open if counter(pos) <= LAST_COUNTER => Status::Open,
        _ => Status::Over,
    }
}

/// A move of the attacker's that wins at once, which the proof format
/// settles without a move written: the first listed.
pub fn winning<P: Game>(pos: &P, attacker: Color) -> Option<Move> {
    listed(pos).into_iter().find(|&m| {
        let mut next = pos.clone();
        next.play_unchecked(m);
        status(&next, attacker) == Status::Won
    })
}

/// The tables' verdict for the side to move, as `Verdicts` gives it.
fn verdict<P>(tables: &impl Verdicts<P>, pos: &P) -> Option<bool> {
    tables.verdict(pos)
}

/// What a walk of a proof learns: each attacker position's subproof and the
/// position itself, and the line being walked, to catch a repetition.
pub struct Walk<P> {
    pub measures: HashMap<u64, Measure>,
    pub positions: HashMap<u64, P>,
    active: HashSet<u64>,
}

impl<P> Default for Walk<P> {
    fn default() -> Self {
        Walk {
            measures: HashMap::new(),
            positions: HashMap::new(),
            active: HashSet::new(),
        }
    }
}

/// Measures the subproof of an attacker position, memoised by position; an
/// error for a missing move or a cycle.
pub fn measure<P: Game>(
    pos: &P,
    attacker: Color,
    moves: &Moves,
    tables: &impl Verdicts<P>,
    walk: &mut Walk<P>,
) -> Result<Measure, String> {
    let here = key(pos);
    if walk.active.contains(&here) {
        return Err("the proof repeats a position".into());
    }
    if let Some(measure) = walk.measures.get(&here) {
        return Ok(*measure);
    }
    let measure = if verdict(tables, pos) == Some(true) {
        Measure { tree: 1, length: 0 }
    } else if winning(pos, attacker).is_some() {
        Measure { tree: 0, length: 1 }
    } else {
        let m = moves
            .get(&here)
            .copied()
            .flatten()
            .ok_or("a position of the proof has no winning move")?;
        walk.active.insert(here);
        let mut after = pos.clone();
        after.play_unchecked(m);
        let replies = measure_after(&after, attacker, moves, tables, walk);
        // Off the line whether or not it failed, so that the walk can go on.
        walk.active.remove(&here);
        let replies = replies?;
        walk.positions.insert(here, pos.clone());
        Measure {
            tree: replies.tree.saturating_add(1),
            length: replies.length + 1,
        }
    };
    walk.measures.insert(here, measure);
    Ok(measure)
}

/// The replies' subproofs after an attacker's move: their tree sizes summed
/// and their longest length.
pub fn measure_after<P: Game>(
    after: &P,
    attacker: Color,
    moves: &Moves,
    tables: &impl Verdicts<P>,
    walk: &mut Walk<P>,
) -> Result<Measure, String> {
    let mut total = Measure { tree: 0, length: 0 };
    if status(after, attacker) != Status::Open || verdict(tables, after) == Some(false) {
        return Ok(total);
    }
    for reply in listed(after) {
        let mut next = after.clone();
        next.play_unchecked(reply);
        if status(&next, attacker) == Status::Open {
            let child = measure(&next, attacker, moves, tables, walk)?;
            total.tree = total.tree.saturating_add(child.tree);
            total.length = total.length.max(child.length);
        }
    }
    Ok(total)
}

/// The root, attacker and moves of a proof, one move a position: of each, the
/// proof's at the highest counter that the position is met at, which wins at every
/// counter below; none for a tablebase win.
pub fn strategy<K: Walked>(
    header: &Header,
    indices: &[u32],
    tables: &impl Verdicts<K::Shakmaty>,
) -> Result<(K::Shakmaty, Color, Moves), String> {
    let (root, wins) = read::<K>(header, indices, tables)?;
    let mut moves = Moves::new();
    let mut met: HashMap<u64, u32> = HashMap::new();
    let mut pending = vec![Position::<K>::of(&root)];
    while let Some(pos) = pending.pop() {
        let ending = pos.ending(usize::from(pos.has_legal_move()));
        if ending != Ending::Open {
            continue;
        }
        if pos.turn() != header.attacker {
            if wins.verdict(&pos, tables) == Some(false) {
                continue;
            }
            let replies = pos.legal_moves_only();
            pending.extend(replies.as_slice().iter().map(|&m| pos.play(m)));
            continue;
        }
        let (key, counter) = (pos.key(), pos.counter());
        if met.get(&key).is_some_and(|&met| met >= counter) {
            continue;
        }
        // The proof's walk only looks at the tables after a check that wins in two.
        let m = if wins.verdict(&pos, tables) == Some(true) {
            None
        } else {
            let missing = || format!("the proof has no move for {}", pos.fen());
            wins.of(&pos).ok_or_else(missing)?.1
        };
        met.insert(key, counter);
        moves.insert(key, m.map(|m| pos.to_shakmaty(m)));
        pending.extend(m.map(|m| pos.play(m)));
    }
    Ok((root, header.attacker, moves))
}
