//! Chess's part of the search, for standard chess and the variants on its
//! board (`chess::Rules`): the attacker's forced wins, by mate or as the
//! variant says, with or without a limit on the attacker's moves.
//!
//! A position after the attacker's move starts with as many proof numbers as
//! the defender has replies, and one after the defender's with as many
//! disproof numbers as the attacker has moves, so that forcing lines, checks
//! above all, are tried first. A game that has ended is settled where its
//! move is scored, as are a position past the 50-move limit, one that repeats
//! a position of the line, and one whose material cannot mate.
//!
//! Proofs of mated positions are not kept: the walk of a proof works them out
//! again (`recomputed`). Short proofs are kept until the proofs fill
//! (`DROPS_SHORT`), when the search stops.

use std::collections::TryReserveError;
use std::time::Duration;

use shakmaty::Color;

use super::guide::{GuideStep, scale};
use super::learned::{Kind, Lessons};
use super::{
    Board as _, Child, Dfpn, GROUP, LAST, Numbers, PIECE_TO, Value, before, proof_through,
};
use crate::board::Move;
use crate::chess::position::{self, Position};
use crate::chess::{self, Aid, Ending, Entry, Listed, Mover, Play, Rules, Start, Started, Take};
use crate::clock::Instant;
use crate::proofs::Proof;

/// Nodes a single proof-simulation replay may spend before giving up.
const SIMULATION: u32 = 64;

/// Attacker nodes a DTZ playout may spend before falling back to df-pn.
/// Each game decides when to try one. All allow more work at the root
/// and in small endings such as KBNvK.
#[inline(always)]
pub(super) const fn dtz_playout_budget(level: usize, pieces: u32) -> u32 {
    match (level == 0, pieces <= 4) {
        (true, true) => 16_384,
        (true, false) => 1_024,
        (false, true) => 256,
        (false, false) => 32,
    }
}

/// Attacker moves remaining after a move from a node with `remaining` left,
/// preserving the `u32::MAX` unbounded sentinel.
#[inline(always)]
const fn remaining_after(remaining: u32, attacking: bool) -> u32 {
    if remaining == u32::MAX {
        u32::MAX
    } else {
        remaining.saturating_sub(attacking as u32)
    }
}

/// Whether `score` computed the position's guide step, or deferred it because
/// no child started from fresh numbers when scoring.
#[derive(Clone, Copy)]
pub(crate) enum Step {
    Skipped,
    Done(Option<GuideStep>),
}

/// What each thread of a game's search keeps.
pub struct State<'a, R: Rules> {
    /// The legal moves being scored (`Dfpn::list`).
    pub(super) scratch: Vec<Entry<R>>,
    /// The history of moves, for a game that keeps it (`Rules::HISTORY`):
    /// how often each move, by its piece and destination, refuted a position
    /// for the defender, and how often each proved one for the attacker.
    history: [Vec<u32>; 2],
    /// What the game's search is given beyond its rules (`chess::Aid`).
    pub(super) aid: <R::Aid as Aid<R>>::State<'a>,
    /// Reusable line of position keys visited during Kawano proof simulation.
    line: Vec<u64>,
    /// What the thread keeps to teach by, in a game that learns
    /// (`Rules::LEARNS`).
    pub(super) lessons: Lessons<R::Marks>,
}

/// What every thread of a game's search shares and reads.
pub type Shared<'a, R> = <<R as Rules>::Aid as Aid<R>>::Shared<'a>;

impl<'a, R: Rules> State<'a, R> {
    /// A thread's state, from what the threads share.
    pub(super) fn new(shared: Shared<'a, R>) -> State<'a, R> {
        let places = if R::HISTORY { PIECE_TO } else { 0 };
        State {
            scratch: Vec::new(),
            history: [vec![0; places], vec![0; places]],
            aid: R::Aid::state(shared),
            line: Vec::new(),
            lessons: Lessons::default(),
        }
    }

    /// What the threads share, from a thread's state.
    pub(super) fn shared(&self) -> Shared<'a, R> {
        R::Aid::shared(&self.aid)
    }

    /// Takes in a helper thread's state once its part of a search together
    /// ends (`search_together`), into the state of the thread that started
    /// it: for what the game counts over every thread.
    #[inline(always)]
    pub(super) fn gather(&mut self, helper: State<'a, R>) {
        R::Aid::gather(&mut self.aid, helper.aid);
    }

    /// Resets the game's per-thread search state when `Dfpn::clear` forgets
    /// the search's tables between solves.
    #[inline(always)]
    pub(super) fn clear(&mut self) {
        for history in &mut self.history {
            history.fill(0);
        }
        R::Aid::clear(&mut self.aid);
        self.line.clear();
        self.lessons.clear();
    }

    /// Writes move history and any persistent aid caches to a checkpoint
    /// stream.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn write_checkpoint(&self, out: &mut dyn std::io::Write) -> std::io::Result<()> {
        let len = self.history[0].len() as u32;
        out.write_all(&len.to_le_bytes())?;
        for table in &self.history {
            for &count in table {
                out.write_all(&count.to_le_bytes())?;
            }
        }
        if R::LEARNS {
            self.lessons.write(out)?;
        }
        R::Aid::write_checkpoint(&self.aid, out)
    }

    /// Reads move history and persistent aid caches written by
    /// `write_checkpoint`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn read_checkpoint(&mut self, input: &mut dyn std::io::Read) -> Result<(), String> {
        let damaged = |error: std::io::Error| format!("damaged checkpoint state: {error}");
        let mut raw = [0u8; 4];
        input.read_exact(&mut raw).map_err(damaged)?;
        let len = u32::from_le_bytes(raw) as usize;
        if len != self.history[0].len() {
            return Err(format!(
                "damaged checkpoint state: history length {len}, expected {}",
                self.history[0].len()
            ));
        }
        for table in &mut self.history {
            for slot in table.iter_mut() {
                input.read_exact(&mut raw).map_err(damaged)?;
                *slot = u32::from_le_bytes(raw);
            }
        }
        if R::LEARNS {
            self.lessons.read(input)?;
        }
        R::Aid::read_checkpoint(&mut self.aid, input)
    }
}

impl<'a, R: Rules> Dfpn<'a, R> {
    /// A search for `attacker`'s forced mates, with a table and proofs of
    /// these megabytes, for `threads` threads that search together
    /// (`with_threads`). Unless the memory cannot be had.
    pub fn for_rules(
        attacker: Color,
        memory: (usize, usize),
        threads: usize,
    ) -> Result<Dfpn<'a, R>, TryReserveError> {
        // No deadline until one is set.
        let deadline = Instant::now() + Duration::from_secs(100 * 365 * 86_400);
        Dfpn::with_threads(attacker, Default::default(), deadline, memory, threads)
    }

    /// As `for_rules`, sizing the table and proofs by exact cluster and place
    /// counts (for resuming a checkpoint).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn for_rules_exact(
        attacker: Color,
        table_clusters: usize,
        proofs_places: usize,
        threads: usize,
    ) -> Result<Dfpn<'a, R>, TryReserveError> {
        let deadline = Instant::now() + Duration::from_secs(100 * 365 * 86_400);
        Dfpn::with_threads_exact(
            attacker,
            Default::default(),
            deadline,
            table_clusters,
            proofs_places,
            threads,
        )
    }

    /// What this thread keeps of what the game's search is given beyond its
    /// rules (`chess::Aid`): to set it for later searches, and to read what
    /// it counted.
    pub fn aid(&mut self) -> &mut <R::Aid as Aid<R>>::State<'a> {
        &mut self.var.aid
    }

    /// The same, to read.
    pub fn aid_kept(&self) -> &<R::Aid as Aid<R>>::State<'a> {
        &self.var.aid
    }

    /// What the search's tables of distances tell of a position, for its side to
    /// move, without the 50-move rule or by it.
    pub fn distance(&self, pos: &R::Board, by_rule: bool) -> Option<crate::distances::Entry> {
        R::Aid::distance(&self.var.aid, pos, by_rule)
    }

    /// Accepts only wins in at most `most` attacker moves, or of any length.
    pub fn set_bound(&mut self, most: Option<u32>) {
        self.most = most;
    }

    /// The shortest proof kept of a position, by its key (`chess::key`), that
    /// holds at this 50-move counter: none for a mated one, which is not
    /// kept.
    pub fn proof(&self, key: u64, counter: u32) -> Option<Proof> {
        self.proofs().get(key, counter)
    }

    /// A move's history in `pos`: how often it proved a position, the
    /// attacker's, or refuted one, the defender's. In a game that keeps the
    /// history of moves (`Rules::HISTORY`).
    #[inline(always)]
    pub(super) fn history(&self, pos: &R::Board, m: Move, attacking: bool) -> u32 {
        self.var.history[usize::from(attacking)][pos.piece_to(m)]
    }

    /// Adds to a move's history: it proved `pos`, the attacker's, or refuted
    /// it, the defender's.
    #[inline(always)]
    pub(super) fn credit(&mut self, pos: &R::Board, m: Move, attacking: bool) {
        let count = &mut self.var.history[usize::from(attacking)][pos.piece_to(m)];
        *count = count.saturating_add(1);
    }

    /// Whether the search leaves out this move of its root (`set_without`).
    #[inline(always)]
    fn left_out(&self, level: usize, m: Move) -> bool {
        #[cfg(feature = "known")]
        return level == 0 && self.without.contains(&m);
        #[cfg(not(feature = "known"))]
        {
            let _ = (level, m);
            false
        }
    }

    /// Scores a position's moves into `children`, with `remaining` attacker
    /// moves left, as `mid` reads them (`child`), and returns the step the
    /// game's evaluation scaled their starting numbers by, if it has one.
    /// The attacker's plain moves wait as one child, in a game that holds
    /// them back (`Rules::GROUP`), and with one attacker move left they are
    /// left out, in a game that takes the shortcut (`Rules::SHORTCUT`). Out
    /// of line, as `open` is: within `mid` they change its loop for every
    /// game.
    #[inline(never)]
    pub(crate) fn score(
        &mut self,
        pos: &R::Board,
        attacking: bool,
        remaining: u32,
        children: &mut Vec<Child>,
    ) -> Step {
        let left = remaining_after(remaining, attacking);
        let level = self.path.len();
        R::Aid::expands(&mut self.var.aid, pos, level, remaining);
        if R::LEARNS && level == 0 {
            self.embark(pos);
        }
        // With one move left, skip plain moves unless the tables can
        // settle them. Recording root features still needs every move.
        let last = R::SHORTCUT && attacking && left == 0 && !self.record;
        let group = R::GROUP.is_some() && attacking && !last && R::Aid::groups(self, pos);
        let mover = pos.mover_for(attacking, last || group);
        let mut scratch = std::mem::take(&mut self.var.scratch);
        let held = self.list(pos, &mover, left, &mut scratch, |m| {
            if R::Board::loses(&mover, m) || self.left_out(level, m) {
                Take::Skip
            } else if !((last || group) && R::Board::plain(&mover, m)) {
                Take::List
            } else if group {
                Take::Count
            } else if R::Aid::last_keeps(self, pos, m) {
                Take::List
            } else {
                Take::Skip
            }
        });
        // Marked once the children's reads are under way, which gives them
        // that much longer to arrive.
        self.mark(pos);
        children.clear();
        for listed in &scratch {
            let child = R::child(self, pos, &mover, listed, attacking, left);
            let stop = R::EARLY_REFUTATION
                && !attacking
                && self.most.is_some()
                && !self.record
                && child.is_unconditional_refutation();
            children.push(child);
            if stop {
                break;
            }
        }
        self.var.scratch = scratch;
        if last {
            // A final defence can still reach a tablebase win.
            if !self.exact {
                R::Aid::defer(&mut self.var.aid, pos, level);
            }
            return Step::Done(None);
        }
        let listed = children.len();
        if let Some(base) = R::GROUP
            && held > 0
        {
            let key = self.key(pos.hash(), remaining) ^ GROUP;
            let counter = pos.halfmoves();
            let known = self
                .known(pos.hash() ^ GROUP, counter, remaining)
                .filter(|value| value.numbers.disproof != 0);
            let disproof = held;
            children.push(Child {
                m: Move::default(),
                hash: key,
                counter,
                value: known.unwrap_or_else(|| {
                    let proof = R::Aid::group_proof(&self.var.aid, pos, left, base);
                    Value::open(Numbers { proof, disproof })
                }),
                exploded: false,
                winning: false,
                score: 0,
                simulated: 0,
                fresh: known.is_none(),
                group: true,
                weight: 1,
            });
        }
        let guided = <R::Aid as Aid<R>>::STEPS && R::Aid::active(&self.var.aid);
        if !guided && !R::LEARNS {
            return Step::Done(None);
        }
        let (mut settled, mut any_fresh) = (false, false);
        for child in children.iter() {
            let numbers = child.value.numbers;
            settled |= if attacking {
                numbers.proof == 0
            } else {
                numbers.disproof == 0
            };
            any_fresh |= child.fresh;
        }
        let kind = Kind::of(attacking, false);
        if !guided {
            if any_fresh && !settled {
                self.recall(pos, kind, &children[..listed]);
                self.foresee(&mut children[..listed]);
            }
            return Step::Done(None);
        }
        if settled && !self.record {
            return Step::Skipped;
        }
        let need_step = self.record
            || any_fresh
            || (R::GROUP.is_some() && held > 0 && R::Aid::step_before_group(self));
        if !need_step {
            R::Aid::defer(&mut self.var.aid, pos, level);
            return Step::Skipped;
        }
        if R::LEARNS {
            self.recall(pos, kind, &children[..listed]);
        }
        let step = R::Aid::step(self, pos, attacking, children, held);
        scale(children, attacking, step);
        if R::LEARNS {
            self.foresee(&mut children[..listed]);
        }
        Step::Done(step)
    }

    /// Scores the plain moves a group held back into `children`, after the
    /// others, as `score` would have, with the step it returned.
    #[inline(never)]
    pub(crate) fn open(
        &mut self,
        pos: &R::Board,
        remaining: u32,
        children: &mut Vec<Child>,
        step: Step,
    ) {
        let first = children.len();
        let left = remaining_after(remaining, true);
        let mover = pos.mover_for(true, true);
        let mut scratch = std::mem::take(&mut self.var.scratch);
        self.list(pos, &mover, left, &mut scratch, |m| {
            if R::Board::plain(&mover, m)
                && !R::Board::loses(&mover, m)
                && !self.left_out(self.path.len(), m)
            {
                Take::List
            } else {
                Take::Skip
            }
        });
        self.mark(pos);
        for listed in &scratch {
            children.push(R::child(self, pos, &mover, listed, true, left));
        }
        self.var.scratch = scratch;
        let plain = &mut children[first..];
        if R::LEARNS {
            self.recall(pos, Kind::Plain, plain);
        }
        let step = match step {
            Step::Done(step) => step,
            Step::Skipped => {
                if plain.iter().any(|child| child.fresh) {
                    R::Aid::step(self, pos, true, plain, 0)
                } else {
                    None
                }
            }
        };
        scale(plain, true, step);
        if R::LEARNS {
            self.foresee(plain);
        }
        R::Aid::grade(self, pos, plain);
    }

    /// Marks what the moves of `pos` could repeat of the line, for
    /// `repeated`, where the search cuts a line that repeats (`cuts`).
    #[inline(always)]
    fn mark(&mut self, pos: &R::Board) {
        // A line repeats only what came since its last capture or pawn move,
        // but in a game without the 50-move rule, where nothing counts them:
        // in Crazyhouse a piece taken is dropped back, and a line may repeat
        // any of its positions.
        if self.cuts() {
            let fifty = <R::Pos as chess::Game>::FIFTY;
            self.mark_repetitions(if fifty { pos.halfmoves() } else { u32::MAX - 1 });
        }
    }

    /// Whether a line that repeats a position is cut: under a limit some
    /// games cut none (`CUTS_REPEATS`).
    #[inline(always)]
    fn cuts(&self) -> bool {
        <R::Pos as chess::Game>::CUTS_REPEATS || self.most.is_none()
    }

    /// Lists into `listed` the legal moves of `pos` that `take` lists, each
    /// with its child's key and 50-move counter and whether the table's
    /// filter may hold the child, and returns how many `take` counted.
    /// First every child's key, starting the reads of the filter or of what
    /// the table and the proofs hold of it; then the filter's bits and the
    /// reads of the children it may hold: the reads do not wait on one
    /// another, so their latencies overlap.
    #[inline(always)]
    pub(super) fn list(
        &self,
        pos: &R::Board,
        mover: &Mover<'_, R>,
        left: u32,
        listed: &mut Vec<Entry<R>>,
        take: impl FnMut(Move) -> Take,
    ) -> u32 {
        let fifty = <R::Pos as chess::Game>::FIFTY;
        let filtering = self.filtering;
        let next = pos.halfmoves() + 1;
        listed.clear();
        let counted = pos.each_move(mover, take, |m, hash, zeroes| {
            let counter = if !fifty || zeroes { 0 } else { next };
            self.prefetch_child(hash, left, filtering);
            listed.push((m, hash, counter, !filtering));
        });
        if filtering {
            for (_, hash, _, seen) in listed.iter_mut() {
                let key = self.key(*hash, left);
                *seen = self.seen(*hash, key);
                if *seen {
                    self.table().prefetch(key);
                    self.proofs().prefetch(*hash);
                }
            }
        }
        counted
    }

    /// What the search knows of the position after a listed move, with
    /// `left` attacker moves there, before it searches it: a repetition of
    /// the line, what the proofs and the table hold of it, and otherwise its
    /// game's end or its starting numbers.
    #[inline(always)]
    pub(crate) fn child(
        &mut self,
        pos: &R::Board,
        &(m, hash, counter, seen): &Entry<R>,
        attacking: bool,
        left: u32,
    ) -> Child {
        let fifty = <R::Pos as chess::Game>::FIFTY;
        let back = if fifty { counter } else { u32::MAX };
        let repeated = if self.cuts() {
            self.repeated(hash, back)
        } else {
            None
        };
        let mut fresh = false;
        let value = if let Some(depth) = repeated {
            Value {
                cycle: depth,
                ..Value::DRAWN
            }
        } else {
            let known = if seen && counter <= LAST {
                if self.proof_within(hash, counter, left).is_some() {
                    Some(Value::WON)
                } else {
                    self.known(hash, counter, left)
                }
            } else {
                None
            };
            match known {
                Some(value) => value,
                None => {
                    let value = self.start(pos, m, hash, counter, left);
                    // Starting numbers, for the parent's evaluation to scale,
                    // in a game whose aid evaluates.
                    fresh = <R::Aid as Aid<R>>::STEPS
                        && value.numbers.proof != 0
                        && value.numbers.disproof != 0;
                    value
                }
            }
        };
        let m = R::Board::packed(m);
        let score = if R::HISTORY {
            self.history(pos, m, attacking)
        } else {
            0
        };
        Child {
            m,
            hash,
            counter,
            value,
            exploded: false,
            winning: false,
            score,
            simulated: 0,
            fresh,
            group: false,
            weight: 1,
        }
    }

    /// The value of a child the search knows nothing of, the position after
    /// `m`, of this key, at this 50-move counter, with `left` attacker moves:
    /// its game's end, the draws that end a line, or its starting numbers,
    /// which the game's aid may settle or scale (`chess::Aid`).
    fn start(&mut self, pos: &R::Board, m: Listed<R>, hash: u64, counter: u32, left: u32) -> Value {
        let packed = R::Board::packed(m);
        let defender_reply = pos.turn() != self.attacker;
        let tb_wins_possible = !self.exact && counter == 0 && <R::Aid as Aid<R>>::TABLEBASE_WINS;
        // When a defender moves in a game where moves cannot lose and the
        // attacker has no moves left, the position can never be won for the
        // attacker unless it immediately lands in a zeroing tablebase win.
        if left == 0
            && defender_reply
            && !<R::Pos as chess::Game>::MOVES_LOSE
            && !tb_wins_possible
            && counter <= LAST
        {
            return Value::DRAWN;
        }
        let after = pos.after(m, hash);
        let attacking = after.turn() == self.attacker;
        if self.out_of_moves(&after, left) {
            return Value::DRAWN;
        }
        if !attacking && R::escapes(&after) {
            return Value::DRAWN;
        }
        // A defence costs no attacker move. It may lose the game itself
        // or be forced to reach a tablebase win for the attacker.
        let spent = left == 0
            && (attacking
                || (!<R::Pos as chess::Game>::MOVES_LOSE
                    && !R::Aid::last_keeps(self, pos, packed)));
        let only_ending = spent && !tb_wins_possible;
        let (moves, king_flights) = if only_ending {
            (usize::from(after.has_move()), None)
        } else if !attacking && <R::Aid as Aid<R>>::STARTS {
            after.moves_and_king()
        } else {
            (after.moves(), None)
        };
        match after.ending(moves) {
            Ending::Won(winner) if winner == self.attacker => return Value::WON,
            Ending::Won(_) | Ending::Drawn => return Value::DRAWN,
            Ending::Open => {}
        }
        // Past the 50-move limit only the win itself still counts.
        if counter > LAST {
            return Value {
                fifty: true,
                ..Value::DRAWN
            };
        }
        // Under `--tablebase-wins`, a zeroing move into a verified tablebase
        // win settles immediately even with zero moves left after this one.
        if tb_wins_possible && <R::Aid as Aid<R>>::tablebase_win(self, &after, hash, attacking) {
            return Value::WON;
        }
        if spent || after.cannot_win(self.attacker) {
            return Value::DRAWN;
        }
        #[cfg(feature = "known")]
        if attacking && let Some(value) = self.external(hash, counter, left, || after.tag()) {
            return value;
        }
        let mut moves = moves as u32;
        if attacking && let Some(kept) = R::kept(&after) {
            if kept == 0 {
                return Value::DRAWN;
            }
            moves = kept;
        }
        let numbers = if attacking {
            Numbers {
                proof: 1,
                disproof: moves,
            }
        } else {
            Numbers {
                proof: moves,
                disproof: 1,
            }
        };
        if !<R::Aid as Aid<R>>::STARTS {
            return Value::open(numbers);
        }
        let start = Start {
            hash,
            counter,
            attacking,
            left,
            seed: self.seed,
            king_flights,
            numbers,
        };
        match R::Aid::starts(&mut self.var.aid, &after, start) {
            Started::Won => Value::WON,
            Started::NotWon => Value::DRAWN,
            Started::Open(numbers) => Value::open(numbers),
        }
    }

    /// Records a proven position: the attacker to move, through the shortest
    /// winning move, the one that holds at the highest counter of those; the
    /// defender to move, through every reply.
    pub(crate) fn keep_proof(
        &mut self,
        pos: &R::Board,
        hash: u64,
        children: &[Child],
        attacking: bool,
    ) {
        let left = remaining_after(self.remaining(self.path.len()), attacking);
        // A child's proof: its length and the highest counter it holds at.
        // One kept from a higher counter may take more moves than are left,
        // where the game's aid settled the child at this one.
        let reach = |child: &Child| -> Option<(u32, u32, bool)> {
            if child.value.numbers.proof != 0 {
                return None;
            }
            let proof = self
                .proof_within(child.hash, child.counter, left)
                .or_else(|| self.finished(&pos.play_known(child.m, child.hash)))?;
            Some((proof.length, proof.limit, false))
        };
        let proof = proof_through(children, attacking, reach);
        if let Some((proof, _)) = proof {
            if R::HISTORY
                && attacking
                && let Some(m) = proof.m
            {
                self.credit(pos, m, true);
            }
            self.add_proof(hash, proof);
        }
    }

    /// The value of a position with no legal move, as its game ends there.
    pub(crate) fn without_moves(&self, pos: &R::Board) -> Value {
        match pos.ending(0) {
            Ending::Won(winner) if winner == self.attacker => Value::WON,
            _ => Value::DRAWN,
        }
    }

    #[inline]
    fn settled_proof(&self, pos: &R::Board) -> Option<Proof> {
        let proof = R::Aid::proof(&self.var.aid, pos, pos.turn() == self.attacker);
        #[cfg(feature = "known")]
        let proof = self.or_external(pos, proof);
        proof
    }

    /// The proof of a position the attacker has won that is not kept: a
    /// finished game, or one the game's aid settles (`chess::Aid`).
    pub(crate) fn finished(&self, pos: &R::Board) -> Option<Proof> {
        let moves = pos.moves();
        match pos.ending(moves) {
            Ending::Won(winner) if winner == self.attacker => Some(Proof::FINISHED),
            Ending::Open => self.settled_proof(pos),
            _ => None,
        }
    }
}

impl<'a, K, R> Dfpn<'a, R>
where
    K: position::Kind,
    R: Rules<Board = Position<K>>,
    Position<K>: Play<R::Pos>,
{
    /// Replays a proven defence `next` (`children[best]`) onto each open,
    /// not-yet-simulated sibling defence (Kawano's simulation), matching
    /// Atomic's `defence_proven`. Every proven sibling receives a verified
    /// proof entry in `self.proofs`.
    pub(crate) fn simulate_siblings(
        &mut self,
        pos: &Position<K>,
        next: &Position<K>,
        best: usize,
        remaining: u32,
        children: &mut [Child],
    ) {
        if self.stopped || self.full {
            return;
        }
        if K::ANTI
            && self
                .proof_at(next.hash(), next.halfmoves())
                .is_none_or(|p| p.m.is_none())
        {
            return;
        }
        let best_m = children[best].m;
        let best_role = pos.role_at(best_m.from());
        let retry_role = (!pos.is_capture(best_m))
            .then_some(best_role)
            .flatten()
            .filter(|&r| K::ANTI || r != shakmaty::Role::King);
        for (index, sibling) in children.iter_mut().enumerate() {
            if self.stopped || self.full {
                break;
            }
            let open = sibling.value.numbers.proof != 0 && sibling.value.numbers.disproof != 0;
            if index == best || !open {
                continue;
            }
            let same_quiet_role =
                retry_role.is_some() && pos.role_at(sibling.m.from()) == retry_role;
            let limit = if same_quiet_role { 3 } else { 2 };
            if sibling.simulated >= limit {
                continue;
            }
            let mut budget = SIMULATION;
            sibling.simulated = sibling.simulated.saturating_add(1);
            let position = pos.play_to(sibling.m, sibling.hash);
            let mut line = std::mem::take(&mut self.var.line);
            let reached =
                self.simulate_attacker(&position, next, remaining, &mut budget, &mut line);
            self.var.line = line;
            if reached.is_some_and(|(length, _)| length <= remaining) {
                debug_assert!(
                    self.full
                        || self.proof_at(sibling.hash, sibling.counter).is_some()
                        || self.finished(&position).is_some()
                );
                sibling.value = Value::WON;
            }
        }
    }

    /// Null-move threat replay on a fresh non-check defender position: if the
    /// attacker has a mate in one or a checking move into a known proof when
    /// the defender passes, record that proof on the passed position and replay
    /// it onto every open defence. Unparried defences settle as `Value::WON`;
    /// fresh parrying defences have their disproof number halved so real
    /// parries are tried first.
    pub(crate) fn replay_chess_threat(
        &mut self,
        pos: &Position<K>,
        remaining: u32,
        children: &mut [Child],
    ) {
        if self.stopped || self.full || remaining == 0 || pos.is_check() || children.is_empty() {
            return;
        }
        let passed = pos.null_move();
        let counter = passed.halfmoves();
        if counter > LAST {
            return;
        }
        let has_proof = self
            .proof_at(passed.hash(), counter)
            .is_some_and(|proof| proof.length <= remaining);
        if !has_proof {
            let left = remaining_after(remaining, true);
            let mover = passed.mover_for(true, true);
            let mut scratch = std::mem::take(&mut self.var.scratch);
            self.list(&passed, &mover, left, &mut scratch, |m| {
                if <Position<K> as Play<R::Pos>>::plain(&mover, m) {
                    Take::Skip
                } else {
                    Take::List
                }
            });
            let mut win: Option<Proof> = None;
            for &(listed, hash, child_counter, seen) in &scratch {
                let m = <Position<K> as Play<R::Pos>>::packed(listed);
                if seen
                    && child_counter <= LAST
                    && let Some(proof) = self.proof_within(hash, child_counter, left)
                {
                    let length = proof.length + 1;
                    let limit = before(child_counter, proof.limit);
                    if limit >= counter
                        && win.is_none_or(|best| {
                            length < best.length || (length == best.length && limit > best.limit)
                        })
                    {
                        win = Some(Proof {
                            m: Some(m),
                            length,
                            limit,
                        });
                    }
                    continue;
                }
                let after = passed.play_to(m, hash);
                let moves = usize::from(after.has_legal_move());
                if matches!(after.ending(moves), Ending::Won(w) if w == self.attacker) {
                    win = Some(Proof {
                        m: Some(m),
                        length: 1,
                        limit: before(child_counter, u32::MAX),
                    });
                    break;
                }
            }
            self.var.scratch = scratch;
            let Some(proof) = win else {
                return;
            };
            self.add_proof(passed.hash(), proof);
        }
        for child in children.iter_mut() {
            if self.stopped || self.full {
                break;
            }
            if child.value.numbers.proof == 0 || child.value.numbers.disproof == 0 {
                continue;
            }
            let position = pos.play_to(child.m, child.hash);
            let mut budget = SIMULATION;
            let mut line = std::mem::take(&mut self.var.line);
            let reached =
                self.simulate_attacker(&position, &passed, remaining, &mut budget, &mut line);
            self.var.line = line;
            if reached.is_some_and(|(length, _)| length <= remaining) {
                child.value = Value::WON;
                child.simulated = u8::MAX;
            } else if child.fresh {
                child.value.numbers.disproof = (child.value.numbers.disproof / 2).max(1);
            }
        }
    }

    fn simulate_attacker(
        &mut self,
        pos: &Position<K>,
        guide: &Position<K>,
        remaining: u32,
        budget: &mut u32,
        line: &mut Vec<u64>,
    ) -> Option<(u32, u32)> {
        if self.stopped || self.full {
            return None;
        }
        let counter = pos.halfmoves();
        if K::ANTI && !pos.has_legal_move() {
            return Some((0, u32::MAX));
        }
        if let Some(proof) = self.proof_at(pos.hash(), counter)
            && proof.length <= remaining
        {
            return Some((proof.length, proof.limit));
        }
        if K::ANTI
            && let Some(proof) = self.settled_proof(pos)
            && proof.length <= remaining
            && proof.limit >= counter
        {
            return Some((proof.length, proof.limit));
        }
        if counter > LAST || *budget == 0 || remaining == 0 || self.on_line(pos.hash(), line) {
            return None;
        }
        if K::ANTI && self.out_of_moves(pos, remaining) {
            return None;
        }
        if !K::ANTI {
            *budget -= 1;
            self.tick();
        }
        let guide_proof = self.proof_at(guide.hash(), guide.halfmoves())?;
        let m = guide_proof.m?;
        if !pos.is_legal(m) {
            return None;
        }
        if K::ANTI {
            *budget -= 1;
            self.tick();
        }
        let after = pos.play(m);
        let next_remaining = remaining_after(remaining, true);
        let reached = if guide_proof.length == 1
            || (remaining == 1 && !<R::Pos as chess::Game>::MOVES_LOSE)
        {
            let has = usize::from(after.has_legal_move());
            match after.ending(has) {
                Ending::Won(winner) if winner == self.attacker => Some((0, u32::MAX)),
                Ending::Won(_) | Ending::Drawn => None,
                Ending::Open if remaining == 1 && !<R::Pos as chess::Game>::MOVES_LOSE => self
                    .proof_at(after.hash(), after.halfmoves())
                    .filter(|proof| proof.length == 0)
                    .map(|proof| (proof.length, proof.limit)),
                Ending::Open => {
                    line.push(pos.hash());
                    let r = self.simulate_defender(
                        &after,
                        &guide.play(m),
                        next_remaining,
                        budget,
                        line,
                    );
                    line.pop();
                    r
                }
            }
        } else {
            line.push(pos.hash());
            let r = self.simulate_defender(&after, &guide.play(m), next_remaining, budget, line);
            line.pop();
            r
        };
        let (length, child_limit) = reached?;
        let limit = before(after.halfmoves(), child_limit);
        if limit < counter {
            return None;
        }
        let proof = Proof {
            m: Some(m),
            length: length + 1,
            limit,
        };
        self.add_proof(pos.hash(), proof);
        Some((proof.length, proof.limit))
    }

    fn simulate_defender(
        &mut self,
        pos: &Position<K>,
        guide: &Position<K>,
        remaining: u32,
        budget: &mut u32,
        line: &mut Vec<u64>,
    ) -> Option<(u32, u32)> {
        if self.stopped || self.full {
            return None;
        }
        let counter = pos.halfmoves();
        if let Some(proof) = self.proof_at(pos.hash(), counter)
            && proof.length <= remaining
        {
            return Some((proof.length, proof.limit));
        }
        if K::ANTI
            && let Some(proof) = R::Aid::proof(&self.var.aid, pos, false)
            && proof.length <= remaining
            && proof.limit >= counter
        {
            return Some((proof.length, proof.limit));
        }
        let moves = pos.moves();
        let replies = moves.as_slice();
        match pos.ending(replies.len()) {
            Ending::Won(winner) if winner == self.attacker => return Some((0, u32::MAX)),
            Ending::Won(_) | Ending::Drawn => return None,
            Ending::Open => {}
        }
        if counter > LAST || self.on_line(pos.hash(), line) || pos.cannot_win(self.attacker) {
            return None;
        }
        if K::ANTI && self.out_of_moves(pos, remaining) {
            return None;
        }
        let mut length = 0u32;
        let mut limit = LAST;
        line.push(pos.hash());
        let mut answered = true;
        let mut guide_moves: Option<position::Moves> = None;
        for &reply in replies {
            let next = pos.play(reply);
            let reached = if let Some(proof) = self
                .proof_at(next.hash(), next.halfmoves())
                .filter(|proof| proof.length <= remaining)
            {
                Some((proof.length, proof.limit))
            } else if guide.is_legal(reply) {
                self.simulate_attacker(&next, &guide.play(reply), remaining, budget, line)
            } else if *budget > 0 {
                let role = pos.role_at(reply.from());
                if !K::ANTI && role == Some(shakmaty::Role::King) {
                    None
                } else {
                    let greplies = guide_moves.get_or_insert_with(|| guide.moves()).as_slice();
                    let mut tries = [Move::default(); 3];
                    let mut ntries = 0usize;
                    if let Some(&g) = greplies
                        .iter()
                        .find(|&&g| g.to() == reply.to() && guide.role_at(g.from()) == role)
                    {
                        tries[ntries] = g;
                        ntries += 1;
                    }
                    for &g in greplies {
                        if guide.role_at(g.from()) == role && !tries[..ntries].contains(&g) {
                            tries[ntries] = g;
                            ntries += 1;
                            if ntries >= 2 {
                                break;
                            }
                        }
                    }
                    if let Some(&g) = greplies.first()
                        && ntries < 3
                        && !tries[..ntries].contains(&g)
                    {
                        tries[ntries] = g;
                        ntries += 1;
                    }
                    let mut got = None;
                    for &g in &tries[..ntries] {
                        if *budget == 0 {
                            break;
                        }
                        got =
                            self.simulate_attacker(&next, &guide.play(g), remaining, budget, line);
                        if got.is_some() {
                            break;
                        }
                    }
                    got
                }
            } else {
                None
            };
            let Some((reply_length, reply_limit)) = reached else {
                answered = false;
                break;
            };
            length = length.max(reply_length);
            limit = limit.min(before(next.halfmoves(), reply_limit));
        }
        line.pop();
        if !answered || limit < counter {
            return None;
        }
        let proof = Proof {
            m: None,
            length,
            limit,
        };
        self.add_proof(pos.hash(), proof);
        Some((proof.length, proof.limit))
    }
}

impl<'a, K, R> Dfpn<'a, R>
where
    K: position::Kind,
    R: Rules<Board = Position<K>>,
{
    /// Plays a verified Syzygy DTZ win out into self-contained mate proofs
    /// stored in `self.proofs`. `syzygy.best_dtz_move` is used strictly as a
    /// move hint; every node verifies variant rules, 50-move limits, cycle
    /// freedom, and all defender replies, so every proof recorded is sound by
    /// construction.
    pub(crate) fn playout_dtz<S: crate::tablebase::Variant>(
        &mut self,
        pos: &Position<K>,
        attacking: bool,
        syzygy: &crate::tablebase::Syzygy<S>,
        level: usize,
    ) -> Option<(u32, u32)> {
        let mut budget = dtz_playout_budget(level, pos.pieces());
        let mut line = std::mem::take(&mut self.var.line);
        let reached = if attacking {
            self.playout_dtz_attacker(pos, syzygy, &mut budget, &mut line)
        } else {
            self.playout_dtz_defender(pos, syzygy, &mut budget, &mut line)
        };
        self.var.line = line;
        reached
    }

    fn playout_dtz_attacker<S: crate::tablebase::Variant>(
        &mut self,
        pos: &Position<K>,
        syzygy: &crate::tablebase::Syzygy<S>,
        budget: &mut u32,
        line: &mut Vec<u64>,
    ) -> Option<(u32, u32)> {
        if self.stopped || self.full {
            return None;
        }
        let counter = pos.halfmoves();
        if let Some(proof) = self.proof_at(pos.hash(), counter) {
            return Some((proof.length, proof.limit));
        }
        let moves = pos.moves();
        match pos.ending(moves.as_slice().len()) {
            Ending::Won(winner) if winner == self.attacker => return Some((0, u32::MAX)),
            Ending::Won(_) | Ending::Drawn => return None,
            Ending::Open => {
                if let Some(proof) = R::Aid::proof(&self.var.aid, pos, true) {
                    return Some((proof.length, proof.limit));
                }
            }
        }
        if counter > LAST
            || *budget == 0
            || self.on_line(pos.hash(), line)
            || self.full
            || self.stopped
        {
            return None;
        }
        *budget -= 1;
        self.nodes += 1;
        if self.nodes >= self.limit {
            self.stopped = true;
            return None;
        }
        if (*budget & 15 == 0) && self.check_deadline() {
            return None;
        }
        // Fast path: reuse an already-proven child or take an immediate win,
        // and filter remaining moves through the lock-free WDL cache so only
        // the few WDL-winning quiet moves ever probe DTZ.
        let pieces = pos.pieces();
        let max_pieces = syzygy.max_pieces() as u32;
        let mut capture_win: Option<(Move, Position<K>)> = None;
        let mut quiet_wins: Vec<(Move, Position<K>, bool)> = Vec::new();
        for &m in moves.as_slice() {
            let after = pos.play(m);
            let after_moves = usize::from(after.has_legal_move());
            if matches!(after.ending(after_moves), Ending::Won(winner) if winner == self.attacker) {
                let limit = before(after.halfmoves(), u32::MAX);
                if limit >= counter {
                    let proof = Proof {
                        m: Some(m),
                        length: 1,
                        limit,
                    };
                    self.add_proof(pos.hash(), proof);
                    return Some((1, limit));
                }
            }
            if let Some(child) = self.proof_at(after.hash(), after.halfmoves()) {
                let limit = before(after.halfmoves(), child.limit);
                if limit >= counter {
                    let proof = Proof {
                        m: Some(m),
                        length: child.length + 1,
                        limit,
                    };
                    self.add_proof(pos.hash(), proof);
                    return Some((proof.length, proof.limit));
                }
            }
            let after_pieces = after.pieces();
            if after_pieces > max_pieces || after.has_castling() {
                continue;
            }
            let Some(wdl) = syzygy.probe_wdl_cached(&after, after.hash(), false) else {
                continue;
            };
            if wdl != shakmaty_syzygy::Wdl::Loss {
                continue;
            }
            let check = after.is_check();
            if after_pieces < pieces {
                if check {
                    capture_win = Some((m, after));
                    break;
                }
                if capture_win.is_none() {
                    capture_win = Some((m, after));
                }
            } else {
                quiet_wins.push((m, after, check));
            }
        }
        let (m, after) = if let Some(chosen) = capture_win {
            chosen
        } else if quiet_wins.len() == 1 {
            let (m, after, _) = quiet_wins.pop().unwrap();
            (m, after)
        } else if !quiet_wins.is_empty() {
            let mut best: Option<(bool, u32, bool, u32, Move, Position<K>)> = None;
            for (m, after, check) in quiet_wins {
                let Some((wdl, lower, upper)) = syzygy.probe_dtz_bounds_cached(
                    &after,
                    after.hash(),
                    Some(shakmaty_syzygy::Wdl::Loss),
                ) else {
                    continue;
                };
                if wdl != shakmaty_syzygy::Wdl::Loss {
                    continue;
                }
                let fits = after.halfmoves() + upper <= 100;
                if best.as_ref().is_none_or(|(bf, bu, bc, bl, _, _)| {
                    (!fits, upper, !check, lower) < (!*bf, *bu, !*bc, *bl)
                }) {
                    best = Some((fits, upper, check, lower, m, after));
                }
            }
            let (_, _, _, _, m, after) = best?;
            (m, after)
        } else {
            return None;
        };
        line.push(pos.hash());
        let reached = self.playout_dtz_defender(&after, syzygy, budget, line);
        line.pop();
        let (child_len, child_limit) = reached?;
        let limit = before(after.halfmoves(), child_limit);
        if limit < counter {
            return None;
        }
        let proof = Proof {
            m: Some(m),
            length: child_len + 1,
            limit,
        };
        self.add_proof(pos.hash(), proof);
        Some((proof.length, proof.limit))
    }

    fn playout_dtz_defender<S: crate::tablebase::Variant>(
        &mut self,
        pos: &Position<K>,
        syzygy: &crate::tablebase::Syzygy<S>,
        budget: &mut u32,
        line: &mut Vec<u64>,
    ) -> Option<(u32, u32)> {
        if self.stopped || self.full {
            return None;
        }
        let counter = pos.halfmoves();
        if let Some(proof) = self.proof_at(pos.hash(), counter) {
            return Some((proof.length, proof.limit));
        }
        let moves = pos.moves();
        let replies = moves.as_slice();
        match pos.ending(replies.len()) {
            Ending::Won(winner) if winner == self.attacker => return Some((0, u32::MAX)),
            Ending::Won(_) | Ending::Drawn => return None,
            Ending::Open => {
                if let Some(proof) = R::Aid::proof(&self.var.aid, pos, false) {
                    return Some((proof.length, proof.limit));
                }
            }
        }
        if counter > LAST
            || self.on_line(pos.hash(), line)
            || self.full
            || self.stopped
            || pos.cannot_win(self.attacker)
        {
            return None;
        }
        let mut length = 0u32;
        let mut limit = LAST;
        line.push(pos.hash());
        let mut answered = true;
        for &reply in replies {
            let next = pos.play(reply);
            let Some((reply_length, reply_limit)) =
                self.playout_dtz_attacker(&next, syzygy, budget, line)
            else {
                answered = false;
                break;
            };
            length = length.max(reply_length);
            limit = limit.min(before(next.halfmoves(), reply_limit));
        }
        line.pop();
        if !answered || limit < counter {
            return None;
        }
        let proof = Proof {
            m: None,
            length,
            limit,
        };
        self.add_proof(pos.hash(), proof);
        Some((proof.length, proof.limit))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use shakmaty::{Chess, Color};

    use super::{Dfpn, dtz_playout_budget};
    use crate::chess::{Rules, parse_fen, position};
    use crate::proofs::Proofs;
    use crate::variant;

    #[test]
    fn dtz_playout_budgets_at_the_four_piece_boundary() {
        assert_eq!(dtz_playout_budget(0, 4), 16_384);
        assert_eq!(dtz_playout_budget(0, 5), 1_024);
        assert_eq!(dtz_playout_budget(1, 4), 256);
        assert_eq!(dtz_playout_budget(1, 5), 32);
    }

    /// Chess searched without the history of moves.
    enum Plain {}

    impl Rules for Plain {
        type Pos = Chess;
        type Board = position::Position;
        type Aid = ();
        type Marks = ();
        const NAME: &'static str = "chess";
    }

    /// Chess searched with the history of moves.
    enum Remembering {}

    impl Rules for Remembering {
        type Pos = Chess;
        type Board = position::Position;
        type Aid = ();
        type Marks = ();
        const NAME: &'static str = "chess";
        const HISTORY: bool = true;
    }

    /// A game that keeps the history of moves counts the moves that prove
    /// and refute, orders by them, and finds the wins that chess finds
    /// without it; `clear` forgets what it counted.
    #[test]
    fn the_history_of_moves_orders_without_changing_what_is_won() {
        let mut ordered = false;
        let mut refutations = 0;
        for fen in [
            "8/8/8/3k4/8/8/8/R3K3 w - - 0 1",
            "r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1",
            "kbK5/pp6/1P6/8/8/8/8/R7 w - - 0 1",
            "2r3k1/5ppp/8/8/3N4/8/5PPP/3RR1K1 w - - 0 1",
        ] {
            let root: Chess = parse_fen(fen).unwrap();
            let mut plain = Dfpn::<Plain>::for_rules(Color::White, (16, 8), 1).unwrap();
            let mut search = Dfpn::<Remembering>::for_rules(Color::White, (16, 8), 1).unwrap();
            plain.set_bound(Some(4));
            search.set_bound(Some(4));
            let found = plain.solve(&root);
            assert_eq!(search.solve(&root), found, "{fen}");
            assert!(plain.var.history.iter().all(Vec::is_empty));
            let counted = |search: &Dfpn<Remembering>| {
                search
                    .var
                    .history
                    .each_ref()
                    .map(|side| side.iter().sum::<u32>())
            };
            let [refuted, proved] = counted(&search);
            assert!(proved > 0 || found.is_none(), "{fen}");
            refutations += refuted;
            ordered |= search.nodes != plain.nodes;
            let nodes = search.nodes;
            search.clear();
            assert_eq!(counted(&search), [0, 0]);
            search.nodes = 0;
            assert_eq!(search.solve(&root), found, "{fen}");
            assert_eq!(search.nodes, nodes, "{fen}");
        }
        assert!(ordered && refutations > 0);
    }

    /// A search whose proofs fill stops, as nothing is dropped from them: it
    /// claims no win, and none that it could not write.
    #[test]
    fn stops_when_its_proofs_are_full() {
        // King and rook against king, a mate in several moves.
        let root: Chess = parse_fen("8/8/8/3k4/8/8/8/R3K3 w - - 0 1").unwrap();
        let search = || Dfpn::<variant::Chess>::for_rules(Color::White, (4, 4), 1).unwrap();
        let mut roomy = search();
        let found = roomy.solve(&root);
        assert!(found.is_some() && !roomy.proofs_full());
        assert!(roomy.proofs_kept().0 > 16);
        for most in [None, found] {
            let mut cramped = search();
            Arc::get_mut(&mut cramped.store).unwrap().proofs = Proofs::sized(16, false);
            cramped.set_bound(most);
            assert_eq!(cramped.solve(&root), None, "{most:?}");
            assert!(cramped.proofs_full() && cramped.stopped, "{most:?}");
            assert_eq!(cramped.mates_dropped, None, "{most:?}");
            assert_eq!(cramped.short_drops(), 0, "{most:?}");
        }
        // Antichess likewise stops without running `drop_mates` when proofs fill.
        let antichess: shakmaty::variant::Antichess =
            parse_fen("rnbqkbnr/ppp1pppp/3p4/8/8/4P3/PPPP1PPP/RNBQKBNR w - - 0 2").unwrap();
        let mut cramped = Dfpn::<variant::Antichess>::for_rules(Color::White, (4, 4), 1).unwrap();
        Arc::get_mut(&mut cramped.store).unwrap().proofs = Proofs::sized(16, false);
        cramped.set_bound(Some(14));
        assert_eq!(cramped.solve(&antichess), None);
        assert!(cramped.proofs_full() && cramped.stopped);
        assert_eq!(cramped.mates_dropped, None);
        assert_eq!(cramped.short_drops(), 0);
    }

    /// Closed/fortress positions with overlapping repetition cycles must not
    /// trigger false refutations under `--most` or stop `--shorten` prematurely
    /// with `shortest: true` above the true mate length.
    #[test]
    fn cycle_dependent_refutations_do_not_falsely_refute_closed_mates() {
        // Closed shuffling position (`bm #19`): previously `--shorten` stopped at
        // #20 claiming `shortest: true` because a multi-cycle refutation was
        // cached in the TT with only its earliest ancestor.
        let m19: Chess = parse_fen("b6b/rp4p1/1p4P1/1p4PK/kp4P1/1p4P1/1P4P1/8 w - - 0 1").unwrap();
        let mut search = Dfpn::<variant::Chess>::for_rules(Color::White, (64, 32), 1).unwrap();
        let first = search.solve(&m19).unwrap();
        let shortened = search.shorten(&m19, first, search.nodes, |_, _| {});
        assert_eq!((shortened.length, shortened.shortest), (19, true));
        let proof =
            crate::chess::format::from_search(&search, &m19, shortened.length, None).unwrap();
        assert_eq!(proof.header.moves, 19);
        let checked = crate::chess::check::check_proof("m19", &proof.bytes, None);
        assert_eq!(checked["valid"], true, "{checked}");

        // Closed bishop/king fortress (`bm #45`): previously `--most 45` with a
        // 96 MB table returned `refuted` (`disproof == 0`) due to a poisoned
        // cycle-dependent TT refutation.
        let m45: Chess = parse_fen("5k2/p1p1pP2/6p1/p3P1P1/8/P1p1B3/P1p5/K7 w - - 0 1").unwrap();
        let mut bounded = Dfpn::<variant::Chess>::for_rules(Color::White, (64, 32), 1).unwrap();
        bounded.set_most(45);
        assert_eq!(bounded.solve(&m45), Some(45));
        let proof = crate::chess::format::from_search(&bounded, &m45, 45, None).unwrap();
        assert_eq!(proof.header.moves, 45);
        let checked = crate::chess::check::check_proof("m45", &proof.bytes, None);
        assert_eq!(checked["valid"], true, "{checked}");
    }

    /// A closed position has endlessly many lines that repeat one another, each
    /// with refutations that hold on that line alone. The search must not work
    /// them all out: this mate stayed open after 100 million nodes.
    #[test]
    fn closed_positions_do_not_keep_the_search_in_circles() {
        let root: Chess = parse_fen("3b1bk1/p1p1p1p1/p1P1P1P1/p7/p7/8/PK6/8 w - - 0 1").unwrap();
        let mut search = Dfpn::<variant::Chess>::for_rules(Color::White, (64, 32), 1).unwrap();
        search.set_limit(100_000);
        let found = search.solve(&root);
        println!("found {found:?} in {} nodes", search.nodes);
        let length = found.unwrap();
        let proof = crate::chess::format::from_search(&search, &root, length, None).unwrap();
        let checked = crate::chess::check::check_proof("m5405", &proof.bytes, None);
        assert_eq!(checked["valid"], true, "{checked}");
    }

    /// Antichess sibling replay must stop cleanly when the search hits its node
    /// limit rather than spending extra replay expansions past the budget.
    #[test]
    fn antichess_sibling_replay_respects_node_limit() {
        let root: shakmaty::variant::Antichess =
            parse_fen("6nk/5pnp/8/8/p1p5/1N6/8/r7 w - - 0 1").unwrap();
        for limit in [4u64, 5, 6, 15, 16] {
            let mut search =
                Dfpn::<variant::Antichess>::for_rules(Color::White, (2, 2), 1).unwrap();
            search.set_limit(limit);
            let found = search.solve(&root);
            assert!(
                search.nodes <= limit,
                "limit {limit}: searched {} nodes (found={found:?})",
                search.nodes
            );
            if limit == 4 {
                assert_eq!(found, None);
                assert_eq!(search.nodes, 4);
            }
        }
    }
}
