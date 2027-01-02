//! Bounds supplied by the caller, and the part of a proof above those bounds.
//! These proofs depend on the caller's evidence. Use `harvest` to check and
//! extend it, not a standalone proof writer.

use super::{Board, Dfpn, Value};
use crate::chess::{self, Play, Rules};
use crate::proofs::Proof;
use crate::search::Status;
use shakmaty::{Move, Position};
use std::sync::Arc;

/// Attacker moves from a fresh counter. A missing upper bound means no known win.
#[derive(Clone, Copy)]
pub struct Bounds {
    pub least: u32,
    pub win: Option<u32>,
    /// Bits 64 to 95 of the position's 128-bit Zobrist key. Among a billion
    /// positions the search's 64 bits alone meet a wrong one now and then.
    pub tag: u32,
}

/// Answers must remain valid throughout the search. Bounds may tighten.
pub trait Known: Sync {
    /// Start loading a possible answer before the child is scored.
    fn prefetch(&self, _key: u64) {}
    fn bounds(&self, key: u64) -> Option<Bounds>;
}

// The caller certifies a win from counter zero, including any necessary
// resets. At a higher counter allow only lengths safe even without a reset.
fn proof(length: u32, counter: u32) -> Option<Proof> {
    let limit = 100u32.saturating_sub(length.checked_mul(2)?);
    (counter <= limit).then_some(Proof {
        m: None,
        length,
        limit,
    })
}

impl Bounds {
    #[inline]
    pub(super) fn value(self, counter: u32, left: u32) -> Option<Value> {
        if left < self.least {
            return Some(Value::DRAWN);
        }
        let win = self.win?;
        (win <= left && proof(win, counter).is_some()).then_some(Value::WON)
    }
}

impl<'a, V: Rules> Dfpn<'a, V> {
    /// Supply positions for this attacker before searching. A caller may keep
    /// what a search refutes, so each refutation counts for its own key alone.
    pub fn set_known(&mut self, known: &'a dyn Known) {
        self.bounds = Some(known);
        Arc::get_mut(&mut self.store)
            .expect("no thread searches yet")
            .table
            .keep_whole_keys();
    }

    /// Before a search from another root: clears as `clear_but_lessons` once
    /// the proofs take half of their room. Until then the next search goes on
    /// with the table and the proofs, which hold whatever the root.
    pub fn clear_if_crowded(&mut self) {
        let (taken, room) = self.proofs_kept();
        if self.full || 2 * taken > room {
            return self.clear_but_lessons();
        }
        self.forget_root();
    }

    /// Have the next searches leave out these moves of the root. A search
    /// then speaks for the other moves alone, whatever win of the root the
    /// caller knows. It never comes back to the root: no shortest win does, so
    /// its refutations hold. But its table rests on that, so clear it before
    /// a search of another root.
    pub fn set_without(&mut self, moves: &[Move]) {
        self.without = moves.iter().map(|&m| chess::packed(m)).collect();
    }

    /// What the caller's bounds settle, `tag` being the position's own.
    #[inline]
    pub(super) fn external(
        &self,
        hash: u64,
        counter: u32,
        left: u32,
        tag: impl FnOnce() -> u32,
    ) -> Option<Value> {
        if self.avoided == Some(hash) {
            return Some(Value::DRAWN);
        }
        let bounds = self.bounds?.bounds(hash)?;
        let value = bounds.value(counter, left)?;
        (bounds.tag == tag()).then_some(value)
    }

    fn external_proof(&self, pos: &V::Board) -> Option<Proof> {
        if pos.turn() != self.attacker || self.avoided == Some(pos.hash()) {
            return None;
        }
        let bounds = self.bounds?.bounds(pos.hash())?;
        let proof = proof(bounds.win?, pos.halfmoves())?;
        (bounds.tag == pos.tag()).then_some(proof)
    }

    /// The shorter of a proof and the caller's win. The caller may only know a
    /// longer win than the one by which the tables settle a position.
    pub(super) fn or_external(&self, pos: &V::Board, proof: Option<Proof>) -> Option<Proof> {
        let known = self.external_proof(pos).into_iter();
        known.chain(proof).min_by_key(|proof| proof.length)
    }

    /// Visit new attacker positions children first, stopping at the caller's
    /// verified wins and the tables. A distance without a stored move (for
    /// example a forced capture into the tables) needs a lookup by the caller.
    /// The visitor can add each checked win immediately, cutting transpositions.
    pub fn harvest(
        &self,
        root: &V::Pos,
        left: u32,
        known: &impl Fn(&V::Pos, u32) -> bool,
        visit: &mut impl FnMut(&V::Pos, Option<Move>, u32) -> Result<(), String>,
    ) -> Result<(), String> {
        let error = || {
            format!(
                "missing or invalid proof at {} with {left} left",
                chess::fen(root)
            )
        };
        match V::status(root, self.attacker) {
            Status::Won => return Ok(()),
            Status::Over => return Err(error()),
            Status::Open => {}
        }
        if root.turn() != self.attacker || left == 0 {
            return Err(error());
        }
        if known(root, left) {
            return Ok(());
        }
        let board = V::Board::of(root);
        let kept = self
            .proof_within(board.hash(), board.halfmoves(), left)
            .or_else(|| V::recomputed(self, &board));
        if kept.is_none_or(|p| p.m.is_none()) && self.distance(&board, false).is_some() {
            return visit(root, None, left);
        }
        let legal = root.legal_moves();
        let m = if let Some(m) = kept.and_then(|p| p.m) {
            legal.iter().copied().find(|&mv| chess::packed(mv) == m)
        } else {
            // A mate in one need not have been kept.
            legal.iter().copied().find(|&m| {
                let mut after = root.clone();
                after.play_unchecked(m);
                match V::status(&after, self.attacker) {
                    Status::Won => true,
                    Status::Over => false,
                    Status::Open => {
                        let answers = after.legal_moves();
                        !answers.is_empty()
                            && answers.into_iter().all(|r| {
                                let mut child = after.clone();
                                child.play_unchecked(r);
                                matches!(V::status(&child, self.attacker), Status::Won)
                            })
                    }
                }
            })
        }
        .ok_or_else(error)?;
        let mut after = root.clone();
        after.play_unchecked(m);
        match V::status(&after, self.attacker) {
            Status::Won => (),
            Status::Over => return Err(error()),
            Status::Open => {
                let answers = after.legal_moves();
                if answers.is_empty() {
                    return Err(error());
                }
                for reply in answers {
                    let mut child = after.clone();
                    child.play_unchecked(reply);
                    self.harvest(&child, left - 1, known, visit)?;
                }
            }
        }
        visit(root, Some(m), left)
    }
}
