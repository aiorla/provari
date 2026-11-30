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

use super::guide::scale;
use super::{Board as _, Child, Dfpn, GROUP, LAST, Numbers, PIECE_TO, Value, proof_through};
use crate::board::Move;
use crate::chess::{self, Aid, Ending, Entry, Listed, Mover, Play, Rules, Start, Started, Take};
use crate::clock::Instant;
use crate::proofs::Proof;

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

    /// The attacker's move where the game's aid knows a win that the proofs
    /// may not keep (`Aid::plays`), for the proof's writer.
    pub fn plays(
        &self,
        memo: &mut <R::Aid as Aid<R>>::Memo,
        pos: &R::Pos,
        budget: u32,
        ordered: &[shakmaty::Move],
    ) -> Option<shakmaty::Move> {
        R::Aid::plays(&self.var.aid, memo, pos, budget, ordered)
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
    ) -> Option<f32> {
        let left = remaining - u32::from(attacking);
        let level = self.path.len();
        let rated = R::Aid::expands(&mut self.var.aid, pos, level, remaining) && !attacking;
        // With one move left only a move that wins at once counts, and a
        // plain move cannot: but for a search that records its root's
        // features, which reads every move.
        let last = R::SHORTCUT && attacking && left == 0 && !self.record;
        let group = R::GROUP.is_some() && attacking && !last && R::Aid::groups(self, pos);
        let mover = pos.mover();
        let mut scratch = std::mem::take(&mut self.var.scratch);
        let held = self.list(pos, &mover, left, &mut scratch, |m| {
            if !((last || group) && R::Board::plain(&mover, m)) {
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
            children.push(R::child(self, pos, &mover, listed, attacking, left, rated));
        }
        self.var.scratch = scratch;
        if last {
            return None;
        }
        if let Some(proof) = R::GROUP
            && held > 0
        {
            let key = self.key(pos.hash(), remaining) ^ GROUP;
            let counter = pos.halfmoves();
            let known = self
                .lookup(key, counter, |_| false)
                .filter(|value| value.numbers.disproof != 0);
            let disproof = held;
            children.push(Child {
                m: Move::default(),
                hash: key,
                counter,
                value: known.unwrap_or(Value::open(Numbers { proof, disproof })),
                exploded: false,
                winning: false,
                score: 0,
                simulated: false,
                fresh: known.is_none(),
                group: true,
            });
        }
        let step = R::Aid::step(self, pos, attacking, children, held);
        scale(children, attacking, step);
        step
    }

    /// Scores the plain moves a group held back into `children`, after the
    /// others, as `score` would have, with the step it returned.
    #[inline(never)]
    pub(crate) fn open(
        &mut self,
        pos: &R::Board,
        remaining: u32,
        children: &mut Vec<Child>,
        step: Option<f32>,
    ) {
        let first = children.len();
        let left = remaining.saturating_sub(1);
        let mover = pos.mover();
        let mut scratch = std::mem::take(&mut self.var.scratch);
        self.list(pos, &mover, left, &mut scratch, |m| {
            if R::Board::plain(&mover, m) {
                Take::List
            } else {
                Take::Skip
            }
        });
        self.mark(pos);
        for listed in &scratch {
            children.push(R::child(self, pos, &mover, listed, true, left, false));
        }
        self.var.scratch = scratch;
        let plain = &mut children[first..];
        scale(plain, true, step);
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
        rated: bool,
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
                    self.lookup(self.key(hash, left), counter, |_| false)
                }
            } else {
                None
            };
            match known {
                Some(value) => value,
                None => {
                    let value = self.start(pos, m, hash, counter, left, rated);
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
            simulated: false,
            fresh,
            group: false,
        }
    }

    /// The value of a child the search knows nothing of, the position after
    /// `m`, of this key, at this 50-move counter, with `left` attacker moves:
    /// its game's end, the draws that end a line, or its starting numbers,
    /// which the game's aid may settle or scale (`chess::Aid`), `rated` for
    /// it or not.
    fn start(
        &mut self,
        pos: &R::Board,
        m: Listed<R>,
        hash: u64,
        counter: u32,
        left: u32,
        rated: bool,
    ) -> Value {
        let after = pos.after(m, hash);
        let moves = after.moves();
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
        // Out of attacker moves, unless the defender's own move can lose the
        // game (`MOVES_LOSE`), or of the material to win with.
        let spent =
            left == 0 && (!<R::Pos as chess::Game>::MOVES_LOSE || after.turn() == self.attacker);
        if spent || after.cannot_win(self.attacker) {
            return Value::DRAWN;
        }
        let moves = moves as u32;
        let attacking = after.turn() == self.attacker;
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
            attacking,
            left,
            level: self.path.len(),
            rated,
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
        // A child's proof: its length and the highest counter it holds at.
        let reach = |child: &Child| -> Option<(u32, u32, bool)> {
            if child.value.numbers.proof != 0 {
                return None;
            }
            let proof = self
                .proof_at(child.hash, child.counter)
                .or_else(|| self.finished(&pos.play(child.m)))?;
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

    /// The proof of a position the attacker has won that is not kept: a
    /// finished game, or one the game's aid settles (`chess::Aid`).
    pub(crate) fn finished(&self, pos: &R::Board) -> Option<Proof> {
        let moves = pos.moves();
        match pos.ending(moves) {
            Ending::Won(winner) if winner == self.attacker => Some(Proof::FINISHED),
            Ending::Open => R::Aid::proof(&self.var.aid, pos, pos.turn() == self.attacker),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use shakmaty::{Chess, Color};

    use super::Dfpn;
    use crate::chess::{Rules, parse_fen, position};
    use crate::proofs::Proofs;
    use crate::variant;

    /// Chess searched with the history of moves.
    enum Remembering {}

    impl Rules for Remembering {
        type Pos = Chess;
        type Board = position::Position;
        type Aid = ();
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
            let mut plain = Dfpn::<variant::Chess>::for_rules(Color::White, (16, 8), 1).unwrap();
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
            assert_eq!(cramped.short_drops(), 0, "{most:?}");
        }
    }
}
