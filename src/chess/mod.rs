//! Standard chess as provari proves it (`dfpn::chess`): the attacker's forced
//! mates, on shakmaty's rules, with the board the search plays on (`Play`:
//! provari's own, `position`), helpers for its drivers (`search`), its proofs'
//! format (`format`), their checker, which shares no code with the rest
//! (`check`), and the exhaustive baseline the search must agree with
//! (`exhaustive`).
//!
//! The board and the search take the game's rules as a type (`Rules`), so
//! that the variants played with chess's pieces on shakmaty's rules get the
//! same code, each compiled for its own position: Three-check, whose forced
//! wins are by mate or by the third check, Crazyhouse, whose captured
//! pieces are dropped back, and Antichess, won by the side left without a
//! move or without a piece. What a game's rules ask of the search beyond
//! shakmaty's is in `Game`.
//!
//! A game is won by mating, or as its variant says (`ending`). It is not won
//! once a position's 50-move counter passes `LAST_COUNTER` unless that
//! position is the win itself, in the games that have the rule (`Game`), nor
//! on a line that repeats a position: a forced win needs neither, and a
//! defender could claim either draw.

pub mod check;
pub mod exhaustive;
pub mod format;
pub mod position;
pub mod search;

use std::cmp::Ordering;

use shakmaty::{
    CastlingMode, Color, EnPassantMode, File, FromSetup, KnownOutcome, MoveList, Outcome, Position,
    PositionError, Role, fen::Fen, uci::UciMove, zobrist::Zobrist64,
};

use crate::antichess::last_king;
use crate::board::Move;
use crate::dfpn::{Child, Dfpn, Marks, Numbers, Value};
use crate::proofs::Proof;
use crate::search::Status;
use crate::variant;

/// The highest 50-move counter at which a game that has not ended goes on.
pub const LAST_COUNTER: u32 = 99;

/// A position of a game played with chess's pieces on shakmaty's rules, with
/// what those rules do not say.
pub trait Game: Position + FromSetup + Clone + Send + Sync + 'static {
    /// Whether the game has checks (used to short-circuit check-only proof
    /// ordering and mate-in-one/two checks in variants without checks such as
    /// Antichess).
    const HAS_CHECKS: bool = true;
    /// Whether the 50-move rule draws the game.
    const FIFTY: bool = true;
    /// Whether a move can end the game as the other side's win. Then a
    /// defender's position with no attacker move left may still be lost, by
    /// every reply.
    const MOVES_LOSE: bool = false;
    /// Whether a line that repeats a position is cut under a limit on the
    /// attacker's moves too. No win needs it there, as the moves left shrink
    /// along every line; without a limit every game's lines are cut.
    const CUTS_REPEATS: bool = true;
    /// Whether the king's moves are listed first in check (`listed`), and not
    /// after the other pieces' as out of it.
    const KING_FIRST: bool = true;
    /// Whether the game's rules draw this position, which has not ended, on
    /// its material alone.
    fn dead(&self) -> bool {
        false
    }

    /// Whether `color` can no longer win, whatever is played: the search
    /// then looks no further for its win.
    fn cannot_win(&self, color: Color) -> bool {
        self.has_insufficient_material(color)
    }
}

impl Game for shakmaty::Chess {}
/// A king blown up ends the game, as shakmaty's rules say of the position
/// (`variant_outcome`); the rest is chess's.
impl Game for shakmaty::variant::Atomic {
    const KING_FIRST: bool = false;

    /// shakmaty's rule, but where only bishops are left, the two sides' on
    /// different colors. There shakmaty lets neither side win, yet a king in
    /// a corner between two of its own can be mated, and Lichess draws the
    /// game only with one bishop each.
    fn cannot_win(&self, color: Color) -> bool {
        let pieces = |color| self.board().by_color(color).count();
        self.has_insufficient_material(color) && (pieces(color) <= 1 || pieces(!color) <= 2)
    }
}
impl Game for shakmaty::variant::ThreeCheck {}

/// Lichess's Crazyhouse has no 50-move rule.
impl Game for shakmaty::variant::Crazyhouse {
    const FIFTY: bool = false;
}

/// Antichess by Lichess's rules: the side to move wins with no piece or no
/// move left, which shakmaty's rules say, and the game is drawn on its
/// material as Lichess says (`dead`), which shakmaty's leave out where pawns
/// remain. Its search cuts no repeating line under a limit, and asks only
/// `dead` about the material.
impl Game for shakmaty::variant::Antichess {
    const HAS_CHECKS: bool = false;
    const MOVES_LOSE: bool = true;
    const CUTS_REPEATS: bool = false;

    /// Only bishops and pawns, each side's bishops on one color of square
    /// and the two colors different, and every pawn stuck behind a pawn, on
    /// its own bishops' color, with no en passant capture to make.
    fn dead(&self) -> bool {
        crate::antichess::rules::insufficient_material(self)
    }

    fn cannot_win(&self, _: Color) -> bool {
        false
    }
}

/// A position's 50-move counter: 0 throughout a game without the rule.
pub fn counter<P: Game>(pos: &P) -> u32 {
    if P::FIFTY { pos.halfmoves() } else { 0 }
}

/// What a listing does with a move (`Play::each_move`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Take {
    /// Lists it, if it is legal.
    List,
    /// Counts it, if it is legal, without listing it.
    Count,
    /// Leaves it out.
    Skip,
}

/// A move as a game's board lists it.
pub type Listed<R> = <<R as Rules>::Board as Play<<R as Rules>::Pos>>::Move;

/// What a game's board works out for all of a position's moves.
pub type Mover<'a, R> = <<R as Rules>::Board as Play<<R as Rules>::Pos>>::Mover<'a>;

/// A listed move as the search scores it: the move, its child's key and
/// 50-move counter, and whether the table's filter may hold the child.
pub type Entry<R> = (Listed<R>, u64, u32, bool);

/// The board a game's search plays on, for positions `P` of shakmaty's
/// (`position::Position`, or `crate::board::Position` for Atomic). It lists a
/// position's moves in the order of `listed` and gives its positions shakmaty's
/// keys.
pub trait Play<P>: crate::dfpn::Board + 'static {
    /// A legal move as the board lists it, with what the game's scoring of
    /// it reads that listing it worked out.
    type Move: Copy + Send;
    /// What the board works out once for all of a position's moves, to list
    /// them and to tell them apart.
    type Mover<'a>
    where
        Self: 'a;

    fn of(root: &P) -> Self;

    fn mover(&self) -> Self::Mover<'_>;

    /// Builds a mover knowing whether the attacker is to move and whether
    /// `plain` will be queried for this node.
    #[inline(always)]
    fn mover_for(&self, _attacking: bool, _need_plain: bool) -> Self::Mover<'_> {
        self.mover()
    }

    /// Each legal move that `take` lists, in that order, with the key
    /// of the position after it and whether it starts the 50-move counter
    /// again; `take` is asked of a move before the move is known to be
    /// legal, where the board lists moves that may not be. Returns how many
    /// legal moves `take` counted.
    fn each_move(
        &self,
        mover: &Self::Mover<'_>,
        take: impl FnMut(Move) -> Take,
        each: impl FnMut(Self::Move, u64, bool),
    ) -> u32;

    /// Whether a move is plain: one that cannot win at once and forces
    /// nothing, which a search may hold back with the others like it
    /// (`Rules::GROUP`) and leave out when only a win at once counts
    /// (`Rules::SHORTCUT`). No move is on a board that does not tell them
    /// apart.
    fn plain(_mover: &Self::Mover<'_>, _m: Move) -> bool {
        false
    }

    /// Whether the attacker is known to lose with a move, which a search then
    /// leaves out: never where all its moves do.
    #[inline(always)]
    fn loses(_mover: &Self::Mover<'_>, _m: Move) -> bool {
        false
    }

    /// The 16-bit move of a listed one.
    fn packed(m: Self::Move) -> Move;

    /// The position after a listed move, whose key is known.
    fn after(&self, m: Self::Move, key: u64) -> Self;

    /// How many legal moves the position has.
    fn moves(&self) -> usize;

    /// Legal move count together with the side-to-move king's safe adjacent
    /// flight squares, if available in one pass.
    #[inline(always)]
    fn moves_and_king(&self) -> (usize, Option<u32>) {
        (self.moves(), None)
    }

    /// Whether the position has at least one legal move.
    #[inline(always)]
    fn has_move(&self) -> bool {
        self.moves() > 0
    }

    /// How the game stands in the position, which has `moves` legal moves
    /// (`ending`).
    fn ending(&self, moves: usize) -> Ending;

    /// Whether `color` can no longer win (`Game::cannot_win`).
    fn cannot_win(&self, color: Color) -> bool;
}

/// What a game's search is given beyond its rules, to settle a position
/// without searching it or to order its work: nothing (`()`), Antichess's
/// tables and network (`antichess::aid`), or Atomic's network, model and
/// tablebases (`dfpn::atomic`). Each function is called at one place of the
/// search (`dfpn::chess`), and none may change what is won: only how soon
/// the search finds it.
pub trait Aid<R: Rules>: 'static {
    /// What every thread of a search shares of it: none of it by default.
    type Shared<'a>: Clone + Send + Default;
    /// What each thread keeps of it.
    type State<'a>: Send;

    fn state(shared: Self::Shared<'_>) -> Self::State<'_>;

    fn shared<'a>(state: &Self::State<'a>) -> Self::Shared<'a>;

    /// Told of each position the search expands, `level` moves below the
    /// root, with `remaining` attacker moves left.
    fn expands(_: &mut Self::State<'_>, _pos: &R::Board, _level: usize, _remaining: u32) {}

    /// How an open position starts, of which the search knows nothing: the
    /// position after a move of the expanded one, of this key, with `left`
    /// attacker moves and these numbers from its count of moves, the attacker
    /// to move there or not.
    fn starts(_: &mut Self::State<'_>, _after: &R::Board, start: Start) -> Started {
        Started::Open(start.numbers)
    }

    /// Whether `starts` is to be asked.
    const STARTS: bool = false;

    /// Whether `settle` may settle a newly expanded position before scoring
    /// its children (e.g. Syzygy WDL/DTZ refutation, `--tablebase-wins`, or
    /// DTZ-guided mate playout).
    const SETTLES: bool = false;

    /// Attempts to settle `pos` from external endgames before expanding its
    /// children. Returns `Some(Value::WON)` after recording its proof, or
    /// `Some(Value::DRAWN)` (with `fifty: true` if counter-dependent).
    #[inline(always)]
    fn settle(
        _: &mut Dfpn<'_, R>,
        _pos: &R::Board,
        _hash: u64,
        _attacking: bool,
        _remaining: u32,
        _level: usize,
    ) -> Option<crate::dfpn::Value> {
        None
    }

    /// Whether `tablebase_win` may settle a `counter == 0` child before the
    /// move-limit cutoff when `--tablebase-wins` is active.
    const TABLEBASE_WINS: bool = false;

    /// Settles an open child reached at `counter == 0` as a tablebase win when
    /// `--tablebase-wins` is active (`!search.exact`), recording `Proof::TABLEBASE`.
    #[inline(always)]
    fn tablebase_win(_: &mut Dfpn<'_, R>, _after: &R::Board, _hash: u64, _attacking: bool) -> bool {
        false
    }

    /// The proof of an open position the attacker wins that the proofs do
    /// not keep, the attacker to move there or not.
    fn proof(_: &Self::State<'_>, _pos: &R::Board, _attacking: bool) -> Option<Proof> {
        None
    }

    /// The step by which the evaluation of a position the search expands
    /// scales its children's starting numbers (`dfpn::guide::scale`): from
    /// 0, the defender clearly ahead, to 2, the attacker clearly ahead, or
    /// none where nothing evaluates it. Asked once the position's moves are
    /// scored into `children`, `held` plain moves waiting as a group; a
    /// group opened later is scaled by the same step.
    fn step(
        _: &mut Dfpn<'_, R>,
        _pos: &R::Board,
        _attacking: bool,
        _: &[Child],
        _held: u32,
    ) -> Option<crate::dfpn::GuideStep> {
        None
    }

    /// Whether `step` may give one: the search then marks the children that
    /// start from their starting numbers, which a step scales.
    const STEPS: bool = false;

    /// Whether this search currently has an active guide (`false` for an
    /// unaided search so `score` skips checking `fresh` children and deferring
    /// frames).
    fn active(_: &Self::State<'_>) -> bool {
        Self::STEPS
    }

    /// Whether `step` must still be computed when all non-group children and
    /// the group itself are already known (e.g. a provability model whose
    /// features depend on the pre-search children list if the group opens
    /// later).
    fn step_before_group(_: &Dfpn<'_, R>) -> bool {
        false
    }

    /// Called when `score` skips `step` at `level`, so a lazy first-layer
    /// stack can save `pos` to materialize one ply at a time if a descendant
    /// needs evaluation.
    fn defer(_: &mut Self::State<'_>, _pos: &R::Board, _level: usize) {}

    /// After a group's plain moves are scored and scaled: raises the
    /// starting numbers of those the guide likes less than its best.
    fn grade(_: &mut Dfpn<'_, R>, _pos: &R::Board, _plain: &mut [Child]) {}

    /// Whether this attacker's position holds its plain moves back, in a
    /// game that does (`Rules::GROUP`): not where one of them could reach
    /// what the game's tables hold.
    fn groups(_: &Dfpn<'_, R>, _pos: &R::Board) -> bool {
        true
    }

    /// Starting proof number for the held plain-move group (`Rules::GROUP`),
    /// defaulting to `base` unchanged.
    #[inline(always)]
    fn group_proof(_: &Self::State<'_>, _pos: &R::Board, _left: u32, base: u32) -> u32 {
        base
    }

    /// Whether the last attacker move can reach a tablebase win directly
    /// or on the defender's reply, even when the move is plain.
    fn last_keeps(_: &Dfpn<'_, R>, _pos: &R::Board, _m: Move) -> bool {
        false
    }

    /// Takes over what a helper thread counted as it ends.
    fn gather<'a>(_: &mut Self::State<'a>, _helper: Self::State<'a>) {}

    /// Forgets what a thread learnt of one search before another, when
    /// `Dfpn::clear` forgets the search's tables between solves.
    fn clear(_: &mut Self::State<'_>) {}

    /// Tells the aid when `Dfpn::shorten` enters or leaves bounded shortening
    /// passes (default no-op).
    fn set_shortening(_: &mut Self::State<'_>, _active: bool) {}

    /// Tells the aid whether the limit lies below a win that is known, so that
    /// most searches end without one, and returns what it was told before
    /// (default: no difference).
    fn set_below_win(_: &mut Self::State<'_>, _below: bool) -> bool {
        false
    }

    /// Whether it was told so.
    #[inline(always)]
    fn below_win(_: &Self::State<'_>) -> bool {
        false
    }

    /// Whether it was told so of a search that leaves the attacker few moves to
    /// spare from its start.
    #[inline(always)]
    fn short(_: &Self::State<'_>) -> bool {
        false
    }

    /// Tells the aid where a search begins, which side it searches for, and how
    /// many moves a win may take, if limited (default no-op).
    fn begins(_: &mut Self::State<'_>, _root: &R::Board, _attacker: Color, _most: Option<u32>) {}

    /// Tells the aid whether such a pass goes on without its guide for now,
    /// and returns whether passes take turns at that: only where asking the
    /// guide costs much (default: never).
    fn set_quiet(_: &mut Self::State<'_>, _quiet: bool) -> bool {
        false
    }

    /// Writes any persistent aid state (such as Atomic's defender AB probe
    /// cache) to a checkpoint stream.
    #[cfg(not(target_arch = "wasm32"))]
    fn write_checkpoint(_: &Self::State<'_>, _out: &mut dyn std::io::Write) -> std::io::Result<()> {
        Ok(())
    }

    /// Reads persistent aid state written by `write_checkpoint` from a
    /// checkpoint stream.
    #[cfg(not(target_arch = "wasm32"))]
    fn read_checkpoint(
        _: &mut Self::State<'_>,
        _input: &mut dyn std::io::Read,
    ) -> Result<(), String> {
        Ok(())
    }

    /// What the search's tables of distances tell of a position, for its side to
    /// move, without the 50-move rule or by it (`Tablebases::by_rule`). The proof's
    /// writer plays the wins out that they tell.
    fn distance(
        _: &Self::State<'_>,
        _pos: &R::Board,
        _by_rule: bool,
    ) -> Option<crate::distances::Entry> {
        None
    }
}

/// What `Aid::starts` is told of a position beyond its board.
#[derive(Clone, Copy)]
pub struct Start {
    pub hash: u64,
    /// The child position's 50-move halfmove clock.
    pub counter: u32,
    /// Whether the attacker is to move.
    pub attacking: bool,
    /// The attacker's moves left.
    pub left: u32,
    /// The thread's perturbation seed (`0` leaves evaluations unperturbed).
    pub seed: u64,
    /// Safe flight squares for the defender's king (or, in Antichess, `0`/`1`
    /// for whether the defender has any capture), when already computed during
    /// move counting (defender to move).
    pub king_flights: Option<u32>,
    pub numbers: Numbers,
}

/// How a position starts (`Aid::starts`): settled, as the attacker's win or
/// as none, or open with these numbers.
#[derive(Clone, Copy)]
pub enum Started {
    Won,
    NotWon,
    Open(Numbers),
}

impl<R: Rules> Aid<R> for () {
    type Shared<'a> = ();
    type State<'a> = ();

    fn state(_: Self::Shared<'_>) -> Self::State<'_> {}

    fn shared<'a>(_: &Self::State<'a>) -> Self::Shared<'a> {}
}

/// Result of probing persistent defence weights at a defender AND-node
/// (`Rules::probe_defence_weights`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ProbeOutcome {
    /// Trigger conditions not met yet; check again on later iterations.
    Wait,
    /// Node settled for this visit (ineligible, aborted, or no weight changed).
    Done,
    /// At least one defence's weight changed; recombine before descending.
    Updated,
}

/// A game played with chess's pieces, as a type parameter of the search
/// (`Dfpn`): its position on shakmaty's rules, the board its search plays
/// on, what its search is given beyond them, and where its search departs
/// from the one the games share. Each function that takes the search is
/// called at one place of `Dfpn::mid` or `Dfpn::solve`, and may read and
/// change the search as `mid` would there; a game that leaves them all as
/// they are is searched by the common code alone.
pub trait Rules: Sized + 'static {
    type Pos: Game;
    type Board: Play<Self::Pos>;
    type Aid: Aid<Self>;
    /// The variant's name, as `--variant` and a proof's header give it.
    const NAME: &'static str;
    /// The 1+ε trick's ε, as its inverse: a child may run until it is this
    /// share dearer than the second best (`dfpn::widen`).
    const EPSILON: u32 = 4;
    /// The nodes that each unit of a proof number usually takes. An attacker's
    /// move that has used more for each unit of its highest number counts as
    /// harder, and gives way to the next best (`dfpn::patience`). 0 where nodes
    /// don't count.
    const PATIENCE: u64 = 0;
    /// Whether defender children may carry persistent multiplicative weights
    /// (`Child::weight`) from shallow refutation probes. Monomorphized away
    /// for variants that leave it `false`.
    const WEIGHTED_DEFENCE: bool = false;
    /// Whether defender AND-nodes may use easy-first dual-number selection
    /// (`dn * pn^0.20` once `min_dn >= AND_MIN_DN`), paired with
    /// [`Self::probe_defence_weights`]. Monomorphized away when `false`.
    const DUAL_AND: bool = false;

    /// Runtime check for [`Self::DUAL_AND`]: active only when the paired
    /// defender refutation probe is also available (e.g. a network is loaded).
    #[inline(always)]
    fn dual_and_active(_search: &Dfpn<'_, Self>) -> bool {
        Self::DUAL_AND
    }

    /// How much of a proof number a whole one is: more than 1 where the search
    /// counts them in finer units.
    #[inline(always)]
    fn whole_proof(_search: &Dfpn<'_, Self>) -> u32 {
        1
    }

    /// Loads cached persistent defence weights onto newly scored `children` at
    /// defender position `pos`. Returns `true` if `pos` needs no further probe.
    #[inline(always)]
    fn load_defence_weights(
        _search: &Dfpn<'_, Self>,
        _pos: &Self::Board,
        _children: &mut [Child],
    ) -> bool {
        true
    }

    /// What the network thinks of a search's root for the side to move, in
    /// centipawns: a sign of what the search still needs (`Dfpn::estimate`),
    /// 0 where the game's estimates don't read it.
    fn view(_search: &Dfpn<'_, Self>, _root: &Self::Board) -> i32 {
        0
    }

    /// Whether the defender, to move, is known to win at once: a new position
    /// where it is needs no search.
    #[inline(always)]
    fn escapes(_pos: &Self::Board) -> bool {
        false
    }

    /// How many moves the attacker, to move, has that are not known to lose
    /// (`Play::loses`), where the game tells. Without any it has lost.
    #[inline(always)]
    fn kept(_pos: &Self::Board) -> Option<u32> {
        None
    }

    /// Optionally probes a costly defender AND-node `pos` and assigns
    /// persistent multiplicative weights to weaker defences in `children`.
    #[inline(always)]
    fn probe_defence_weights(
        _search: &mut Dfpn<'_, Self>,
        _pos: &Self::Board,
        _disproof_limit: u32,
        _work: u64,
        _children: &mut [Child],
    ) -> ProbeOutcome {
        ProbeOutcome::Done
    }
    /// Damping divisor and exact-sum floor `(damp, floor)` for `pos`'s summed
    /// proof or disproof number (`(1, 1)` = standard exact sum, `2..` = damped
    /// excess above `floor`, `0` = max above `floor`).
    #[inline(always)]
    fn damp_numbers(_pos: &Self::Board, _attacking: bool, _children: &[Child]) -> (u32, u32) {
        (1, 1)
    }
    /// Exact horizon pruning: returns `true` only when `attacker` is
    /// mathematically guaranteed not to win within `left` attacker moves. Where
    /// a longer win is known (`Aid::set_below_win`) it may take longer to say so.
    #[inline(always)]
    fn cannot_win_within(
        _pos: &Self::Board,
        _attacker: Color,
        _left: u32,
        _below_win: bool,
    ) -> bool {
        false
    }

    /// Whether the proofs may drop their short proofs when they fill
    /// (`Dfpn::drop_short`): only where the game works a dropped one out
    /// again (`recomputed`). Without it a search whose proofs fill stops.
    const DROPS_SHORT: bool = false;

    /// Whether the table may hold more entries in less room, whose open
    /// numbers and work are rounded (`Dfpn::compact_table`). Work must only
    /// decide replacement (`PATIENCE` is zero).
    const COMPACT_TABLE: bool = false;

    /// Whether the search keeps the history of moves: how often each, by
    /// its piece and destination, proved a position for the attacker or
    /// refuted one for the defender, which a child carries as its score.
    /// Of two children with the same numbers the search tries the one with
    /// more history first.
    const HISTORY: bool = false;

    /// How a root has ended for `attacker`, if it has.
    fn status(root: &Self::Pos, attacker: Color) -> Status {
        match ending(root, root.legal_moves().len()) {
            Ending::Won(winner) if winner == attacker => Status::Won,
            Ending::Open if counter(root) <= LAST_COUNTER && !Game::cannot_win(root, attacker) => {
                Status::Open
            }
            _ => Status::Over,
        }
    }

    /// The proof number the attacker's plain moves (`Play::plain`) start
    /// with together, in a game that holds them back as a group: they are
    /// counted and not scored until the search first wants one of them.
    const GROUP: Option<u32> = None;
    /// Whether an attacker's position with one move left lists only the
    /// moves that may win at once, its plain moves left out.
    const SHORTCUT: bool = false;
    /// Whether a bounded search stops scoring a defender's moves as soon as
    /// one is already an unconditional refutation.
    const EARLY_REFUTATION: bool = false;
    /// Whether a bounded search keeps a position's entries for neighbouring
    /// numbers of moves left together (`table::bounded`), and starts one it
    /// knows nothing of from what they say (`Dfpn::lent`).
    const LENDS: bool = false;
    /// What the search tells positions apart by to learn how far off their
    /// starting numbers are (`dfpn::learned`), which `marks` and `marks_after`
    /// give: nothing, in a game whose search does not learn.
    type Marks: Marks;
    /// Whether the game's search learns.
    const LEARNS: bool = <Self::Marks as Marks>::CELLS > 0;
    /// The nodes a visit to a position takes, at least, to teach a search
    /// that learns.
    const TEACHES_FROM: u64 = 8;
    /// The nodes after which a search acts on what it has learned. Until then
    /// it only learns.
    const LEARNS_AFTER: u64 = 0;
    /// The most that what it has learned makes a new position look harder for
    /// the attacker than it starts, in 1024ths of an octave, where that is less
    /// than any game's limit.
    const HARDER: i32 = i32::MAX;
    /// Whether the game is Chess960, whose FENs castle by its rule
    /// (`parse_fen_as`) and whose proofs name it.
    const CHESS960: bool = false;

    /// What the search knows of the position after a listed move before it
    /// searches it, with `left` attacker moves there.
    fn child(
        search: &mut Dfpn<'_, Self>,
        pos: &Self::Board,
        _mover: &Mover<'_, Self>,
        listed: &Entry<Self>,
        attacking: bool,
        left: u32,
    ) -> Child {
        search.child(pos, listed, attacking, left)
    }

    /// After a position's children are scored, `fresh` when the table knew
    /// nothing of it: what the game learns from them all at once.
    fn scored(
        _: &mut Dfpn<'_, Self>,
        _pos: &Self::Board,
        _attacking: bool,
        _fresh: bool,
        _remaining: u32,
        _: &mut [Child],
    ) {
    }

    /// The value of a position with no legal move, as its game ends there.
    /// Seldom reached: a position without a legal move has ended, which its
    /// parent settles first, as `solve` does a root, but for a root Atomic
    /// leaves open, a stalemate.
    fn no_moves(search: &mut Dfpn<'_, Self>, pos: &Self::Board) -> Value {
        search.without_moves(pos)
    }

    /// The marks of a root, for a game that learns (`LEARNS`).
    #[inline(always)]
    fn marks(_: &Self::Board, _attacker: Color) -> Self::Marks {
        Default::default()
    }

    /// The marks after each legal move of a position, from its own.
    #[inline(always)]
    fn marks_after(
        _: &Self::Board,
        _attacker: Color,
        before: Self::Marks,
    ) -> impl Fn(Move) -> Self::Marks {
        move |_| before
    }

    /// After the defence `children[best]`, which leads to `next`, is proven.
    fn defence_proven(
        _: &mut Dfpn<'_, Self>,
        _pos: &Self::Board,
        _next: &Self::Board,
        _best: usize,
        _remaining: u32,
        _: &mut [Child],
    ) {
    }

    /// Records a proven position: attacking, through the shortest winning
    /// move; defending, through every defence.
    fn record_proof(
        search: &mut Dfpn<'_, Self>,
        pos: &Self::Board,
        hash: u64,
        children: &[Child],
        attacking: bool,
    ) {
        search.keep_proof(pos, hash, children, attacking);
    }

    /// The proof of a won position whose proof is not kept, because it comes
    /// out the same whenever it is worked out again.
    fn recomputed(search: &Dfpn<'_, Self>, pos: &Self::Board) -> Option<Proof> {
        search.finished(pos)
    }

    /// Whether `m` wins at once, as the table's notes of mates in one say,
    /// in a position the table notes one for: by default it notes none.
    fn mates_with(_: &Dfpn<'_, Self>, _pos: &Self::Board, _m: Move) -> bool {
        false
    }
}

/// Starting proof number of the delayed non-checking move group in Three-check
/// and Crazyhouse, matching Atomic's quiet-move group (`dfpn::atomic::QUIET`).
const QUIET: u32 = 9;

// Standard chess and Chess960 share the network and all search decisions,
// except for how many pieces the network needs (`GUIDED_FROM`).
// Keep the boards distinct so only Chess960 stores the rooks' files.
macro_rules! chess_rules {
    ($game:ident, $kind:ident, $name:literal) => {
        impl Rules for variant::$game {
            type Pos = shakmaty::Chess;
            type Board = position::Position<position::$kind>;
            type Aid = crate::dfpn::Networked<position::$kind>;
            type Marks = position::Siege;
            const NAME: &'static str = $name;
            const CHESS960: bool = <position::$kind as position::Kind>::CHESS960;
            const HISTORY: bool = true;
            const GROUP: Option<u32> = Some(3);
            const SHORTCUT: bool = true;
            // The first lessons mislead: acting on them from the start took 4%
            // more nodes in mates of up to 4M nodes, and 22% more in those of
            // 1,000 to 10,000.
            const LEARNS_AFTER: u64 = 1 << 15;
            // Twice. Without a limit a few easy mates took up to a hundred
            // times as many nodes: the search left the line that wins.
            const HARDER: i32 = 1 << 10;

            #[inline(always)]
            fn marks(pos: &Self::Board, attacker: Color) -> position::Siege {
                pos.siege(!attacker)
            }

            #[inline(always)]
            fn marks_after(
                pos: &Self::Board,
                attacker: Color,
                before: position::Siege,
            ) -> impl Fn(Move) -> position::Siege {
                pos.siege_after(!attacker, before)
            }

            #[inline(always)]
            fn damp_numbers(pos: &Self::Board, attacking: bool, children: &[Child]) -> (u32, u32) {
                let (att_side, def_side) = if attacking {
                    (pos.turn(), !pos.turn())
                } else {
                    (!pos.turn(), pos.turn())
                };
                // In bare-king endings without attacker pawns (e.g. KBNvK,
                // KBBvK), both sides transpose heavily in a DAG; damping
                // excess avoids multiplicative pn and dn blowup.
                let bare_king = pos.by_color(def_side).count() == 1
                    && (pos.by_color(att_side) & pos.by_role(shakmaty::Role::Pawn)).is_empty();
                if attacking {
                    // Minor-piece bare-king nets (KBNvK, KBBvK) require long
                    // corner-herding DAGs where attacker disproof numbers
                    // saturate; heavy-piece nets (KRvK, KQvK) mate quickly on
                    // any edge and stay exact.
                    let heavy = pos.by_color(att_side)
                        & (pos.by_role(shakmaty::Role::Queen) | pos.by_role(shakmaty::Role::Rook));
                    return if bare_king && heavy.is_empty() {
                        (4, 64)
                    } else {
                        (1, 1)
                    };
                }
                if bare_king {
                    return (4, 1);
                }
                // Keep in-check positions exact so check-evasion ordering stays
                // sharp.
                if pos.is_check() {
                    return (1, 1);
                }
                // Non-check defender nodes form quiet transposition DAGs: keep
                // each defence's first `floor` proof units exact and damp only
                // excess above `floor`. Narrow endgames (at most 3 active
                // movers and 8 open replies) damp strongly; wide low-piece
                // endings (e.g. KQvKR) damp gently so many-reply quiet moves do
                // not outrank forcing checks.
                let mut movers = 0u64;
                let mut open = 0u32;
                for child in children {
                    if child.is_open() {
                        movers |= 1u64 << (child.packed().from() as u32);
                        open += 1;
                    }
                }
                if movers.count_ones() <= 3 {
                    if open <= 8 { (8, 4) } else { (2, 32) }
                } else {
                    (4, 32)
                }
            }

            fn scored(
                search: &mut Dfpn<'_, Self>,
                pos: &Self::Board,
                attacking: bool,
                fresh: bool,
                remaining: u32,
                children: &mut [Child],
            ) {
                if !attacking && fresh {
                    search.replay_chess_threat(pos, remaining, children);
                }
            }

            fn defence_proven(
                search: &mut Dfpn<'_, Self>,
                pos: &Self::Board,
                next: &Self::Board,
                best: usize,
                remaining: u32,
                children: &mut [Child],
            ) {
                search.simulate_siblings(pos, next, best, remaining, children);
            }
        }

        impl Networks for variant::$game {
            type Kind = position::$kind;
        }
    };
}

chess_rules!(Chess, Standard, "chess");
chess_rules!(Chess960, Chess960, "chess960");

/// Three-check by Lichess's rules: the checks each side has given are part of
/// a position, and of its key and its FEN. varifish's name for it. Searched
/// on provari's own board (`position`), holding non-checking moves in a group
/// because checks advance directly toward the win.
impl Rules for variant::ThreeCheck {
    type Pos = shakmaty::variant::ThreeCheck;
    type Board = position::Position<position::ThreeChecks>;
    type Aid = crate::dfpn::Networked<position::ThreeChecks>;
    type Marks = ();
    const NAME: &'static str = "3check";
    const HISTORY: bool = true;
    const GROUP: Option<u32> = Some(QUIET);
    const SHORTCUT: bool = true;
}

impl Networks for variant::ThreeCheck {
    type Kind = position::ThreeChecks;
}

/// Crazyhouse by Lichess's rules: the pieces in hand, and which pieces on
/// the board were promoted, are part of a position, and of its key and its
/// FEN. Searched on provari's own board (`position`), holding non-checking
/// moves and quiet drops in a group.
impl Rules for variant::Crazyhouse {
    type Pos = shakmaty::variant::Crazyhouse;
    type Board = position::Position<position::Crazy>;
    type Aid = crate::dfpn::Networked<position::Crazy>;
    type Marks = ();
    const NAME: &'static str = "crazyhouse";
    const HISTORY: bool = true;
    const GROUP: Option<u32> = Some(QUIET);
    const SHORTCUT: bool = true;
}

impl Networks for variant::Crazyhouse {
    type Kind = position::Crazy;
}

/// A game of the layer that varifish has a network for, read whole by the
/// network of its kind (`nnue::Evaluated`).
pub trait Networks:
    Rules<Board = position::Position<Self::Kind>, Aid = crate::dfpn::Networked<Self::Kind>>
{
    type Kind: crate::nnue::Evaluated<Shakmaty = Self::Pos>;
}

/// Antichess by Lichess's rules (`Game`'s notes on its position). Searched
/// on provari's own board (`position`), guided by varifish's network for it
/// and settled by tables where the search is given them (`antichess::aid`).
impl Rules for variant::Antichess {
    type Pos = shakmaty::variant::Antichess;
    type Board = position::Position<position::Anti>;
    type Aid = crate::antichess::aid::Aids;
    type Marks = position::Sides;
    const NAME: &'static str = "antichess";
    const HISTORY: bool = true;
    const GROUP: Option<u32> = Some(QUIET);
    const EARLY_REFUTATION: bool = true;
    const LENDS: bool = true;
    const PATIENCE: u64 = 64;

    #[inline(always)]
    fn marks(pos: &Self::Board, _: Color) -> position::Sides {
        pos.sides()
    }

    #[inline(always)]
    fn marks_after(
        pos: &Self::Board,
        _: Color,
        before: position::Sides,
    ) -> impl Fn(Move) -> position::Sides {
        move |m| pos.sides_after(&before, m)
    }

    #[inline(always)]
    fn cannot_win_within(pos: &Self::Board, attacker: Color, left: u32, below_win: bool) -> bool {
        if below_win {
            pos.cannot_finish_within(attacker, left)
        } else {
            pos.cannot_win_within(attacker, left)
        }
    }

    #[inline(always)]
    fn escapes(pos: &Self::Board) -> bool {
        last_king::escapes(pos)
    }

    #[inline(always)]
    fn kept(pos: &Self::Board) -> Option<u32> {
        last_king::kept(pos)
    }

    fn defence_proven(
        search: &mut Dfpn<'_, Self>,
        pos: &Self::Board,
        next: &Self::Board,
        best: usize,
        remaining: u32,
        children: &mut [Child],
    ) {
        if !pos.has_capture() {
            search.simulate_siblings(pos, next, best, remaining, children);
        }
    }
}

/// Atomic on the layer, searched on provari's own board as the others are,
/// with Atomic's moves (`crate::board::Atom`) and nothing of what Atomic's
/// search adds to the rules (`dfpn::atomic`).
impl Rules for variant::AtomicLayer {
    type Pos = shakmaty::variant::Atomic;
    type Board = crate::board::Position;
    type Aid = ();
    type Marks = ();
    const NAME: &'static str = "atomic";
}

/// How a game stands by its rules, the 50-move counter and repetitions aside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ending {
    Open,
    Won(Color),
    Drawn,
}

/// How the game stands in a position with `moves` legal moves: ended as its
/// variant says, by mate or by stalemate, or on its material (`Game::dead`),
/// or open.
pub fn ending<P: Game>(pos: &P, moves: usize) -> Ending {
    match pos.variant_outcome() {
        Outcome::Known(KnownOutcome::Decisive { winner }) => return Ending::Won(winner),
        Outcome::Known(KnownOutcome::Draw) => return Ending::Drawn,
        Outcome::Unknown => {}
    }
    if moves > 0 {
        if pos.dead() {
            Ending::Drawn
        } else {
            Ending::Open
        }
    } else if pos.is_check() {
        Ending::Won(!pos.turn())
    } else {
        Ending::Drawn
    }
}

/// A position's key: its pieces, side to move, castling rights and a
/// capturable en passant square, with whatever else its variant's positions
/// differ by, without the move counters.
pub fn key<P: Position>(pos: &P) -> u64 {
    pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0
}

/// The key of the position after a legal move, from this position's: updated
/// by what the move changes where shakmaty can tell, else worked out afresh.
pub fn child_key<P: Position + Clone>(pos: &P, key: u64, m: shakmaty::Move) -> u64 {
    match pos.update_zobrist_hash(Zobrist64(key), m, EnPassantMode::Legal) {
        Some(updated) => updated.0,
        None => {
            let mut after = pos.clone();
            after.play_unchecked(m);
            self::key(&after)
        }
    }
}

/// The position a FEN describes, castling as in standard chess. As Lichess
/// does, it drops castling rights and an en passant square the position
/// cannot have, and lets more material be than a game can reach.
pub fn parse_fen<P: Position + FromSetup>(text: &str) -> Result<P, String> {
    parse_fen_as(text, false)
}

/// The same, castling as Chess960 does where `chess960` says so and the
/// FEN's castling rights are Chess960's, as X-FEN or Shredder-FEN write them
/// and shakmaty tells them apart (`CastlingMode::detect`): where a FEN's
/// rights are standard chess's, both rules castle alike.
pub fn parse_fen_as<P: Position + FromSetup>(text: &str, chess960: bool) -> Result<P, String> {
    let fen: Fen = text
        .parse()
        .map_err(|error| format!("bad FEN {text:?}: {error}"))?;
    let mode = if chess960 {
        CastlingMode::detect(fen.as_setup())
    } else {
        CastlingMode::Standard
    };
    fen.into_position(mode)
        .or_else(PositionError::ignore_invalid_castling_rights)
        .or_else(PositionError::ignore_invalid_ep_square)
        .or_else(PositionError::ignore_too_much_material)
        .map_err(|error| format!("illegal position {text:?}: {error}"))
}

pub fn fen<P: Position>(pos: &P) -> String {
    Fen::from_position(pos, EnPassantMode::Legal).to_string()
}

/// Write a move for the selected game. Chess960 always names the rook,
/// even with the king on the e-file and its rook in the corner.
pub fn move_to_uci(m: shakmaty::Move, chess960: bool) -> String {
    m.to_uci(CastlingMode::from_chess960(chess960)).to_string()
}

/// For callers without a game setting, use standard notation unless the
/// castle is only possible in Chess960. Prefer `move_to_uci` when known.
pub fn uci(m: shakmaty::Move) -> String {
    let chess960 = matches!(m, shakmaty::Move::Castle { king, rook }
        if king.file() != File::E || !matches!(rook.file(), File::A | File::H));
    move_to_uci(m, chess960)
}

/// The legal move written in UCI.
pub fn parse_uci<P: Position>(pos: &P, text: &str) -> Result<shakmaty::Move, String> {
    let uci: UciMove = text
        .parse()
        .map_err(|_| format!("{text:?} is not a UCI move"))?;
    uci.to_move(pos)
        .map_err(|_| format!("{text} is not legal in {}", fen(pos)))
}

impl<K: position::Kind> Play<K::Shakmaty> for position::Position<K> {
    type Move = position::Listed<K>;
    type Mover<'a> = K::Mover<'a>;

    fn of(root: &K::Shakmaty) -> position::Position<K> {
        position::Position::of(root)
    }

    #[inline(always)]
    fn mover(&self) -> K::Mover<'_> {
        position::Movers::of(self)
    }

    #[inline(always)]
    fn mover_for(&self, attacking: bool, need_plain: bool) -> K::Mover<'_> {
        position::Movers::of_for(self, attacking, need_plain)
    }

    #[inline(always)]
    fn each_move(
        &self,
        mover: &K::Mover<'_>,
        take: impl FnMut(Move) -> Take,
        mut each: impl FnMut(position::Listed<K>, u64, bool),
    ) -> u32 {
        self.each_listed(mover, take, |m, effect, key, zeroes| {
            each(position::Listed { effect, m }, key, zeroes)
        })
    }

    #[inline(always)]
    fn plain(mover: &K::Mover<'_>, m: Move) -> bool {
        K::plain(mover, m)
    }

    #[inline(always)]
    fn loses(mover: &K::Mover<'_>, m: Move) -> bool {
        K::loses(mover, m)
    }

    fn packed(listed: position::Listed<K>) -> Move {
        listed.m
    }

    #[inline(always)]
    fn after(&self, listed: position::Listed<K>, key: u64) -> position::Position<K> {
        let m = listed.m;
        if K::OWN_MOVES {
            let after = self.play(m);
            debug_assert_eq!(after.key(), key);
            return after;
        }
        if K::ANTI {
            debug_assert_eq!(self.play(m).key(), key);
            return self.play_for_start_anti(m, key);
        }
        debug_assert_eq!(self.play(m).key(), key);
        self.play_for_start(m, key)
    }

    fn moves(&self) -> usize {
        self.count()
    }

    #[inline(always)]
    fn moves_and_king(&self) -> (usize, Option<u32>) {
        let (total, king) = self.count_with_king();
        (total, Some(king))
    }

    #[inline(always)]
    fn has_move(&self) -> bool {
        self.has_legal_move()
    }

    fn ending(&self, moves: usize) -> Ending {
        position::Position::ending(self, moves)
    }

    fn cannot_win(&self, color: Color) -> bool {
        position::Position::cannot_win(self, color)
    }
}

/// A position's legal moves in the order of the game's board (`Play`), which was
/// shakmaty's too before its version 0.31.0. What the order decides, such as
/// which of two moves as good `refine` keeps, goes by this one.
pub fn listed<P: Game>(pos: &P) -> MoveList {
    let king_first = P::KING_FIRST && pos.is_check();
    let mut moves = pos.legal_moves();
    moves.sort_unstable_by_key(|m| place(m, king_first));
    moves
}

/// A move's place in the order of `listed`, no two moves of a position in the
/// same: taking en passant, the pieces' moves from the pawns' to the king's,
/// castling, and drops, the pawns' last.
fn place(m: &shakmaty::Move, king_first: bool) -> [u8; 4] {
    match *m {
        shakmaty::Move::EnPassant { from, .. } => [0, 0, from as u8, 0],
        shakmaty::Move::Normal {
            role: Role::Pawn,
            from,
            to,
            promotion,
            ..
        } => {
            // Captures toward the a-file, then toward the h-file, then single and
            // double steps; of each, promotions last, to a queen first. Antichess's
            // to a king come after the other pieces' moves.
            let way = match to.file().cmp(&from.file()) {
                Ordering::Less => 0,
                Ordering::Greater => 1,
                Ordering::Equal => 1 + from.distance(to) as u8,
            };
            let group = if promotion == Some(Role::King) { 7 } else { 2 };
            let promoted = promotion.map_or(0, |role| 8 - role as u8);
            [group, 2 * way + u8::from(promoted > 0), to as u8, promoted]
        }
        shakmaty::Move::Normal { role, from, to, .. } => {
            let group = match role {
                Role::King if king_first => 1,
                Role::King => 8,
                _ => 1 + role as u8,
            };
            [group, 0, from as u8, to as u8]
        }
        shakmaty::Move::Castle { king, rook } => [9, u8::from(rook < king), 0, 0],
        shakmaty::Move::Put { role, to } => {
            let group = if role == Role::Pawn { 11 } else { 10 };
            [group, 0, to as u8, role as u8]
        }
    }
}

/// The 16-bit move of a shakmaty move: castling as the king's square and its
/// rook's, a drop as its square and its piece.
pub fn packed(m: shakmaty::Move) -> Move {
    match m {
        shakmaty::Move::EnPassant { from, to } => Move::en_passant(from, to),
        shakmaty::Move::Castle { king, rook } => Move::castle(king, rook),
        shakmaty::Move::Normal {
            from,
            to,
            promotion: Some(role),
            ..
        } => Move::promote(from, to, role),
        shakmaty::Move::Normal { from, to, .. } => Move::normal(from, to),
        shakmaty::Move::Put { role, to } => Move::drop(role, to),
    }
}

#[cfg(test)]
mod tests {
    use shakmaty::variant::{Antichess, Crazyhouse, ThreeCheck};
    use shakmaty::{Chess, Color, Position, Role, Square};

    use super::{
        Ending, Game, child_key, counter, ending, fen, key, listed, packed, parse_fen,
        position::{Anti, Crazy, Position as FastPosition, ThreeChecks},
    };
    use crate::board::Move;

    /// A position's moves, picked by a seed from one playout to the next.
    fn playout<P: Game>(start: &str, seed: u64, plies: usize, mut visit: impl FnMut(&P)) {
        let mut pos: P = parse_fen(start).unwrap();
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        for _ in 0..plies {
            visit(&pos);
            let legal = listed(&pos);
            if legal.is_empty() {
                break;
            }
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            pos.play_unchecked(legal[(state % legal.len() as u64) as usize]);
        }
    }

    const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    /// Castling either way for both, promotions and en passant within reach.
    const BUSY: &str = "r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";

    #[test]
    fn a_childs_key_is_its_positions_key() {
        for start in [START, BUSY] {
            for seed in 1..=40 {
                playout(start, seed, 120, |pos: &Chess| {
                    let parent = key(pos);
                    for &m in &pos.legal_moves() {
                        let mut after = pos.clone();
                        after.play_unchecked(m);
                        assert_eq!(child_key(pos, parent, m), key(&after), "{}", fen(pos));
                    }
                });
            }
        }
    }

    #[test]
    fn games_end_by_mate_and_stalemate() {
        let stands = |text: &str| {
            let pos: Chess = parse_fen(text).unwrap();
            ending(&pos, pos.legal_moves().len())
        };
        assert_eq!(stands(START), Ending::Open);
        assert_eq!(
            stands("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"),
            Ending::Won(Color::Black)
        );
        assert_eq!(stands("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"), Ending::Drawn);
        assert_eq!(
            stands("6k1/6Q1/6K1/8/8/8/8/8 b - - 0 1"),
            Ending::Won(Color::White)
        );
    }

    #[test]
    fn a_fen_drops_what_its_position_cannot_have() {
        let pos: Chess = parse_fen("4k3/8/8/8/8/8/8/4K2R w KQkq e6 3 9").unwrap();
        assert_eq!(fen(&pos), "4k3/8/8/8/8/8/8/4K2R w K - 3 9");
        assert!(parse_fen::<Chess>("8/8/8/8/8/8/8/4K3 w - - 0 1").is_err());
        assert!(parse_fen::<Chess>("4k3/8/8/8/8/8/8/4K2R w K").is_ok());
    }

    /// Three-check: the checks left are part of a position's key and of its
    /// FEN, a move's key is its position's, and the third check ends the
    /// game.
    #[test]
    fn three_check_counts_its_checks() {
        let at = |text: &str| parse_fen::<ThreeCheck>(text).unwrap();
        // A FEN that names no checks has three for each side.
        let start = at(START);
        assert_eq!(fen(&start), START.replace(" 0 1", " 3+3 0 1"));
        let (two, one) = (at("4k3/8/8/8/8/8/8/R3K3 w - - 2+3 0 1"), {
            at("4k3/8/8/8/8/8/8/R3K3 w - - 1+3 0 1")
        });
        assert_ne!(key(&two), key(&one));
        assert_eq!(fen(&one), "4k3/8/8/8/8/8/8/R3K3 w - - 1+3 0 1");
        let mut given = 0;
        for start in [START, BUSY] {
            for seed in 1..=40 {
                playout(start, seed, 120, |pos: &ThreeCheck| {
                    let parent = key(pos);
                    let fast = FastPosition::<ThreeChecks>::of(pos);
                    for &m in &pos.legal_moves() {
                        let mut after = pos.clone();
                        after.play_unchecked(m);
                        assert_eq!(child_key(pos, parent, m), key(&after), "{}", fen(pos));
                        assert_eq!(fast.to_shakmaty(packed(m)), m, "{}", fen(pos));
                        given += u32::from(after.is_check());
                    }
                });
            }
        }
        assert!(given > 100, "{given}");
        // The check Ra8 is White's third from one position and not the other.
        let stands = |pos: &ThreeCheck| {
            let mut after = pos.clone();
            after.play_unchecked(super::parse_uci(pos, "a1a8").unwrap());
            ending(&after, after.legal_moves().len())
        };
        assert_eq!(stands(&one), Ending::Won(Color::White));
        assert_eq!(stands(&two), Ending::Open);
        // No game starts with every check given.
        assert!(parse_fen::<ThreeCheck>("4k3/8/8/8/8/8/8/R3K3 w - - 0+0 0 1").is_err());
    }

    /// Crazyhouse: the hands and the promoted pieces are part of a
    /// position's key and of its FEN, a drop's 16 bits play as shakmaty's
    /// move, a move's key is its position's, and no counter counts.
    #[test]
    fn crazyhouse_drops_from_its_hands() {
        let at = |text: &str| parse_fen::<Crazyhouse>(text).unwrap();
        let start = at(START);
        assert_eq!(fen(&start), START.replace(" w ", "[] w "));
        let rook = at("6k1/5ppp/8/8/8/8/5PPP/6K1[R] w - - 0 1");
        let queen = at("6k1/5ppp/8/8/8/8/5PPP/6K1[Q] w - - 0 1");
        assert_ne!(key(&rook), key(&queen));
        assert_eq!(fen(&rook), "6k1/5ppp/8/8/8/8/5PPP/6K1[R] w - - 0 1");
        // A promoted queen, which goes to the hand that takes it as a pawn.
        let promoted = at("6k1/5ppp/8/8/8/8/5PPP/Q~5K1[] w - - 0 1");
        assert_ne!(
            key(&promoted),
            key(&at("6k1/5ppp/8/8/8/8/5PPP/Q5K1[] w - - 0 1"))
        );
        assert!(fen(&promoted).starts_with("6k1/5ppp/8/8/8/8/5PPP/Q~5K1"));
        // No 50-move rule: a counter is read as 0.
        let late = at("6k1/5ppp/8/8/8/8/5PPP/6K1[R] w - - 140 90");
        assert_eq!((late.halfmoves(), counter(&late)), (140, 0));
        assert_eq!(
            counter(&parse_fen::<Chess>("4k3/8/8/8/8/8/8/4K2R w - - 40 90").unwrap()),
            40
        );
        // A drop's bits: its square twice and its piece, apart from every
        // other move's.
        let drop = Move::drop(Role::Pawn, Square::A2);
        assert_eq!(drop.dropped(), Some(Role::Pawn));
        assert_eq!((drop.from(), drop.to()), (Square::A2, Square::A2));
        assert_ne!(drop.bits(), 0);
        assert_eq!(
            Move::drop(Role::Queen, Square::H8).dropped(),
            Some(Role::Queen)
        );
        assert_eq!(Move::normal(Square::A2, Square::A3).dropped(), None);
        assert_eq!(Move::en_passant(Square::A5, Square::B6).dropped(), None);
        let (mut drops, mut roles) = (0, [false; 5]);
        for (start, seeds) in [(START, 60), (BUSY, 60)] {
            for seed in 1..=seeds {
                playout(start, seed, 160, |pos: &Crazyhouse| {
                    let parent = key(pos);
                    let fast = FastPosition::<Crazy>::of(pos);
                    for &m in &pos.legal_moves() {
                        let short = packed(m);
                        assert_eq!(fast.to_shakmaty(short), m, "{}", fen(pos));
                        assert!(short.bits() != 0 && short.bits() < 1 << 15);
                        let after = fast.play(short);
                        let mut expected = pos.clone();
                        expected.play_unchecked(m);
                        assert_eq!(after.key(), key(&expected), "{}", fen(pos));
                        assert_eq!(after.key(), child_key(pos, parent, m));
                        if let shakmaty::Move::Put { role, .. } = m {
                            assert_eq!(short.dropped(), Some(role));
                            drops += 1;
                            roles[role as usize - 1] = true;
                        } else {
                            assert_eq!(short.dropped(), None);
                        }
                    }
                });
            }
        }
        assert!(drops > 1000 && roles == [true; 5], "{drops} {roles:?}");
        // A drop mates on the back rank.
        let mut mated = rook.clone();
        mated.play_unchecked(super::parse_uci(&rook, "R@e8").unwrap());
        assert_eq!(
            ending(&mated, mated.legal_moves().len()),
            Ending::Won(Color::White)
        );
    }

    /// Antichess: a move's 16 bits play as shakmaty's move, a promotion to a
    /// king among them, a move's key is its position's, and the game ends as
    /// Lichess ends it: won by the side to move with no piece or no move,
    /// drawn where bishops and locked pawns can take nothing.
    #[test]
    fn antichess_ends_with_nothing_to_move() {
        let at = |text: &str| parse_fen::<Antichess>(text).unwrap();
        // Castling rights a FEN claims are dropped: Antichess has none.
        assert_eq!(fen(&at(START)), START.replace("KQkq", "-"));
        let (mut kings, mut passing, mut taken) = (0, 0, 0);
        for seed in 1..=60 {
            playout(START, seed, 300, |pos: &Antichess| {
                let parent = key(pos);
                let fast = FastPosition::<Anti>::of(pos);
                let legal = pos.legal_moves();
                // A capture is forced.
                let captures = legal.iter().filter(|m| m.is_capture()).count();
                assert!(captures == 0 || captures == legal.len(), "{}", fen(pos));
                for &m in &legal {
                    let short = packed(m);
                    assert_eq!(fast.to_shakmaty(short), m, "{}", fen(pos));
                    assert!(short.bits() != 0 && short.bits() < 1 << 15);
                    assert_eq!(short.dropped(), None);
                    let after = fast.play(short);
                    let mut expected = pos.clone();
                    expected.play_unchecked(m);
                    assert_eq!(after.key(), key(&expected), "{}", fen(pos));
                    assert_eq!(after.key(), child_key(pos, parent, m));
                    kings += u32::from(m.promotion() == Some(Role::King));
                    passing += u32::from(m.is_en_passant());
                    taken += u32::from(m.is_capture());
                }
            });
        }
        assert!(
            kings > 20 && passing > 0 && taken > 1000,
            "{kings} {passing} {taken}"
        );
        let stands = |text: &str| {
            let pos = at(text);
            ending(&pos, pos.legal_moves().len())
        };
        assert_eq!(stands(START), Ending::Open);
        // No piece left, and no move left: the side to move has won.
        assert_eq!(
            stands("8/8/8/8/8/8/8/k7 w - - 0 1"),
            Ending::Won(Color::White)
        );
        assert_eq!(
            stands("8/8/8/8/8/p7/P7/8 b - - 0 1"),
            Ending::Won(Color::Black)
        );
        // Locked pawns, bishops on the two shades: nothing can be taken.
        let locked = "8/8/5b2/4p3/4P3/3B4/8/8 w - - 0 1";
        assert!(at(locked).dead());
        assert_eq!(stands(locked), Ending::Drawn);
        // On one shade the bishops can meet, and with a pawn free to move
        // the game goes on.
        assert_eq!(stands("8/8/4b3/4p3/4P3/3B4/8/8 w - - 0 1"), Ending::Open);
        assert_eq!(stands("8/8/5b2/4p3/8/3BP3/8/8 w - - 0 1"), Ending::Open);
        // The search asks nothing else of Antichess's material, and chess's
        // games are never drawn this way.
        assert!(!at("8/8/8/8/8/8/8/Bb6 w - - 0 1").cannot_win(Color::White));
        let bare: Chess = parse_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert!(!bare.dead() && bare.cannot_win(Color::White));
    }
}
