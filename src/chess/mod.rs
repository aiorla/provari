//! Standard chess as provari proves it (`dfpn::chess`): the attacker's forced
//! mates, on shakmaty's rules, with the board the search plays on (`Play`:
//! provari's own, `position`, or shakmaty's with its key, `Board`), the
//! search as a prover runs it (`search`), its proofs' format (`format`),
//! their checker, which shares no code with the rest (`check`), and the
//! exhaustive baseline the search must agree with (`exhaustive`).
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

use shakmaty::{
    Bitboard, CastlingMode, Color, EnPassantMode, File, FromSetup, KnownOutcome, Outcome, Position,
    PositionError, Role, fen::Fen, uci::UciMove, zobrist::Zobrist64,
};

use crate::board::Move;
use crate::dfpn::{Child, Dfpn, Numbers, Value};
use crate::proofs::Proof;
use crate::search::Status;
use crate::variant;

/// The highest 50-move counter at which a game that has not ended goes on.
pub const LAST_COUNTER: u32 = 99;

/// A position of a game played with chess's pieces on shakmaty's rules, with
/// what those rules do not say.
pub trait Game: Position + FromSetup + Clone + Send + Sync + 'static {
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
impl Game for shakmaty::variant::Atomic {}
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
    const MOVES_LOSE: bool = true;
    const CUTS_REPEATS: bool = false;

    /// Only bishops and pawns, each side's bishops on one color of square
    /// and the two colors different, and every pawn stuck behind a pawn, on
    /// its own bishops' color, with no en passant capture to make.
    fn dead(&self) -> bool {
        let board = self.board();
        let pawns = board.pawns();
        if board.occupied() != board.bishops() | pawns {
            return false;
        }
        // The color of square all of a side's bishops stand on.
        let color = |side: Color| {
            let bishops = board.bishops() & board.by_color(side);
            [Bitboard::LIGHT_SQUARES, Bitboard::DARK_SQUARES]
                .into_iter()
                .find(|&squares| bishops.any() && bishops.is_subset(squares))
        };
        let (Some(white), Some(black)) = (color(Color::White), color(Color::Black)) else {
            return false;
        };
        let white_pawns = pawns & board.white();
        let black_pawns = pawns & board.black();
        // On their own bishops' color, pawns can neither capture nor be
        // captured.
        white != black
            && white_pawns.is_subset(white)
            && black_pawns.is_subset(black)
            && white_pawns.shift(8).is_subset(pawns)
            && black_pawns.shift(-8).is_subset(pawns)
            && self.ep_square(EnPassantMode::Legal).is_none()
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

/// The board a game's search plays on, for positions `P` of shakmaty's:
/// shakmaty's own with its key (`Board`), or provari's where the game has
/// one (`position`). Either lists a position's moves in shakmaty's order and
/// gives its positions shakmaty's keys, so the search is the same on both.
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

    /// Each legal move that `take` lists, in shakmaty's order, with the key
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

    /// The 16-bit move of a listed one.
    fn packed(m: Self::Move) -> Move;

    /// The position after a listed move, whose key is known.
    fn after(&self, m: Self::Move, key: u64) -> Self;

    /// How many legal moves the position has.
    fn moves(&self) -> usize;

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
    type Shared<'a>: Copy + Send + Default;
    /// What each thread keeps of it.
    type State<'a>: Send;

    fn state(shared: Self::Shared<'_>) -> Self::State<'_>;

    fn shared<'a>(state: &Self::State<'a>) -> Self::Shared<'a>;

    /// Told of each position the search expands, `level` moves below the
    /// root, with `remaining` attacker moves left: whether the positions
    /// after its moves are to be `rated` as they start.
    fn expands(_: &mut Self::State<'_>, _pos: &R::Board, _level: usize, _remaining: u32) -> bool {
        false
    }

    /// How an open position starts, of which the search knows nothing: the
    /// position after a move of the one expanded at `level`, of this key,
    /// with `left` attacker moves and these numbers from its count of
    /// moves, the attacker to move there or not.
    fn starts(_: &mut Self::State<'_>, _after: &R::Board, start: Start) -> Started {
        Started::Open(start.numbers)
    }

    /// Whether `starts` is to be asked.
    const STARTS: bool = false;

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
    ) -> Option<f32> {
        None
    }

    /// Whether `step` may give one: the search then marks the children that
    /// start from their starting numbers, which a step scales.
    const STEPS: bool = false;

    /// After a group's plain moves are scored and scaled: raises the
    /// starting numbers of those the guide likes less than its best.
    fn grade(_: &mut Dfpn<'_, R>, _pos: &R::Board, _plain: &mut [Child]) {}

    /// Whether this attacker's position holds its plain moves back, in a
    /// game that does (`Rules::GROUP`): not where one of them could reach
    /// what the game's tables hold.
    fn groups(_: &Dfpn<'_, R>, _pos: &R::Board) -> bool {
        true
    }

    /// Whether a plain move is listed all the same with one attacker move
    /// left (`Rules::SHORTCUT`): where it could reach a win the game's
    /// tables hold.
    fn last_keeps(_: &Dfpn<'_, R>, _pos: &R::Board, _m: Move) -> bool {
        false
    }

    /// Takes over what a helper thread counted as it ends.
    fn gather<'a>(_: &mut Self::State<'a>, _helper: Self::State<'a>) {}

    /// Forgets what a thread learnt of one search before another, when
    /// `Dfpn::clear` forgets the search's tables between solves.
    fn clear(_: &mut Self::State<'_>) {}

    /// What `plays` remembers through the writing of one proof.
    type Memo: Default;

    /// The attacker's move in a position whose win the proofs may not keep
    /// (`proof`), for the proof's writer, which asks here before it asks
    /// the proofs: with the attacker moves left there, this one counted,
    /// and the legal moves in the format's order.
    fn plays(
        _: &Self::State<'_>,
        _: &mut Self::Memo,
        _pos: &R::Pos,
        _budget: u32,
        _ordered: &[shakmaty::Move],
    ) -> Option<shakmaty::Move> {
        None
    }
}

/// What `Aid::starts` is told of a position beyond its board.
#[derive(Clone, Copy)]
pub struct Start {
    pub hash: u64,
    /// Whether the attacker is to move.
    pub attacking: bool,
    /// The attacker's moves left.
    pub left: u32,
    /// How far below the root its parent is.
    pub level: usize,
    /// Whether its parent said to rate it (`Aid::expands`), and it follows
    /// a defender's move.
    pub rated: bool,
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
    type Memo = ();

    fn state(_: Self::Shared<'_>) -> Self::State<'_> {}

    fn shared<'a>(_: &Self::State<'a>) -> Self::Shared<'a> {}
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
    /// Whether the proofs may drop their short proofs when they fill
    /// (`Dfpn::drop_short`): only where the game works a dropped one out
    /// again (`recomputed`). Without it a search whose proofs fill stops.
    const DROPS_SHORT: bool = false;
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
        rated: bool,
    ) -> Child {
        search.child(pos, listed, attacking, left, rated)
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

/// Standard chess, searched on provari's own board (`position`), and
/// guided by varifish's network for it as `variant::Guided<Chess>`.
impl Rules for variant::Chess {
    type Pos = shakmaty::Chess;
    type Board = position::Position;
    type Aid = ();
    const NAME: &'static str = "chess";
}

impl Networks for variant::Chess {
    type Kind = position::Standard;
}

/// Chess960: standard chess, its search and its network, but for castling,
/// which goes from the king's and its rook's own squares
/// (`position::Chess960`). Standard chess pays nothing for it.
impl Rules for variant::Chess960 {
    type Pos = shakmaty::Chess;
    type Board = position::Position<position::Chess960>;
    type Aid = ();
    const NAME: &'static str = "chess960";
    const CHESS960: bool = true;
}

impl Networks for variant::Chess960 {
    type Kind = position::Chess960;
}

/// Three-check by Lichess's rules: the checks each side has given are part of
/// a position, and of its key and its FEN. varifish's name for it. Searched
/// on provari's own board (`position`).
impl Rules for variant::ThreeCheck {
    type Pos = shakmaty::variant::ThreeCheck;
    type Board = position::Position<position::ThreeChecks>;
    type Aid = ();
    const NAME: &'static str = "3check";
}

impl Networks for variant::ThreeCheck {
    type Kind = position::ThreeChecks;
}

/// Crazyhouse by Lichess's rules: the pieces in hand, and which pieces on
/// the board were promoted, are part of a position, and of its key and its
/// FEN. Searched on provari's own board (`position`).
impl Rules for variant::Crazyhouse {
    type Pos = shakmaty::variant::Crazyhouse;
    type Board = position::Position<position::Crazy>;
    type Aid = ();
    const NAME: &'static str = "crazyhouse";
}

impl Networks for variant::Crazyhouse {
    type Kind = position::Crazy;
}

/// A game of the layer that varifish has a network for, read whole by the
/// network of its kind (`nnue::Inputs`), and whose rules keep the layer's
/// defaults: the same game guided by it is `variant::Guided` of it.
pub trait Networks: Rules<Aid = ()> {
    type Kind: crate::nnue::Inputs<Shakmaty = Self::Pos>;
}

/// A game guided by its network: its rules, with the guide as its aid
/// (`dfpn::Networked`). Every function of the rules is the layer's default,
/// as the game's are.
impl<G: Networks> Rules for variant::Guided<G> {
    type Pos = G::Pos;
    type Board = position::Position<G::Kind>;
    type Aid = crate::dfpn::Networked<G::Kind>;
    const NAME: &'static str = G::NAME;
    const EPSILON: u32 = G::EPSILON;
    const DROPS_SHORT: bool = G::DROPS_SHORT;
    const HISTORY: bool = G::HISTORY;
    const GROUP: Option<u32> = G::GROUP;
    const SHORTCUT: bool = G::SHORTCUT;
    const CHESS960: bool = G::CHESS960;

    fn status(root: &Self::Pos, attacker: Color) -> Status {
        G::status(root, attacker)
    }
}

/// Antichess by Lichess's rules (`Game`'s notes on its position). Searched
/// on provari's own board (`position`), guided by varifish's network for it
/// and settled by tolius's tables where the search is given them
/// (`antichess::aid`).
impl Rules for variant::AntichessLayer {
    type Pos = shakmaty::variant::Antichess;
    type Board = position::Position<position::Anti>;
    type Aid = crate::antichess::aid::Aids;
    const NAME: &'static str = "antichess";
}

/// Atomic on the layer, searched on provari's own board as the others are,
/// with Atomic's moves (`crate::board::Atom`) and nothing of what Atomic's
/// search adds to the rules (`dfpn::atomic`).
impl Rules for variant::AtomicLayer {
    type Pos = shakmaty::variant::Atomic;
    type Board = crate::board::Position;
    type Aid = ();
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

/// The move in UCI. Castling is the king's move to its square in standard
/// chess's, from the e-file to a corner, and the king's to its rook's
/// square otherwise, as Chess960's UCI writes it.
pub fn uci(m: shakmaty::Move) -> String {
    let mode = match m {
        shakmaty::Move::Castle { king, rook }
            if king.file() != File::E || !matches!(rook.file(), File::A | File::H) =>
        {
            CastlingMode::Chess960
        }
        _ => CastlingMode::Standard,
    };
    m.to_uci(mode).to_string()
}

/// The legal move written in UCI.
pub fn parse_uci<P: Position>(pos: &P, text: &str) -> Result<shakmaty::Move, String> {
    let uci: UciMove = text
        .parse()
        .map_err(|_| format!("{text:?} is not a UCI move"))?;
    uci.to_move(pos)
        .map_err(|_| format!("{text} is not legal in {}", fen(pos)))
}

/// A position as the search plays it: shakmaty's, with its key (`key`), which
/// each move updates (`child_key`).
#[derive(Clone)]
pub struct Board<P> {
    pub pos: P,
    pub key: u64,
}

impl<P: Position + Clone> Board<P> {
    pub fn new(pos: P) -> Board<P> {
        let key = key(&pos);
        Board { pos, key }
    }

    /// The shakmaty move a 16-bit one stands for, legal or not.
    pub fn to_shakmaty(&self, m: Move) -> shakmaty::Move {
        let (from, to) = (m.from(), m.to());
        if let Some(role) = m.dropped() {
            return shakmaty::Move::Put { role, to };
        }
        if m.is_en_passant() {
            return shakmaty::Move::EnPassant { from, to };
        }
        if m.is_castle() {
            return shakmaty::Move::Castle {
                king: from,
                rook: to,
            };
        }
        let board = self.pos.board();
        shakmaty::Move::Normal {
            role: board.role_at(from).unwrap_or(Role::Pawn),
            from,
            capture: board.role_at(to),
            to,
            promotion: m.promotion(),
        }
    }

    /// The position after a shakmaty move, legal here, with its key.
    pub fn after(&self, m: shakmaty::Move) -> Board<P> {
        let key = child_key(&self.pos, self.key, m);
        let mut pos = self.pos.clone();
        pos.play_unchecked(m);
        Board { pos, key }
    }
}

impl<P: Game> crate::dfpn::Board for Board<P> {
    fn hash(&self) -> u64 {
        self.key
    }

    fn halfmoves(&self) -> u32 {
        counter(&self.pos)
    }

    fn turn(&self) -> Color {
        self.pos.turn()
    }

    fn play(&self, m: Move) -> Board<P> {
        self.after(self.to_shakmaty(m))
    }

    fn play_known(&self, m: Move, key: u64) -> Board<P> {
        let mut pos = self.pos.clone();
        pos.play_unchecked(self.to_shakmaty(m));
        Board { pos, key }
    }

    fn pieces(&self) -> u32 {
        self.pos.board().occupied().count() as u32
    }

    fn uci(&self, m: Move) -> String {
        uci(self.to_shakmaty(m))
    }

    fn piece_to(&self, m: Move) -> usize {
        let role = m
            .dropped()
            .or_else(|| self.pos.board().role_at(m.from()))
            .map_or(0, |role| role as usize);
        role * 64 + m.to() as usize
    }
}

impl<P: Game> Play<P> for Board<P> {
    type Move = shakmaty::Move;
    type Mover<'a> = ();

    fn of(root: &P) -> Board<P> {
        Board::new(root.clone())
    }

    fn mover(&self) {}

    fn each_move(
        &self,
        _: &(),
        mut take: impl FnMut(Move) -> Take,
        mut each: impl FnMut(shakmaty::Move, u64, bool),
    ) -> u32 {
        let mut counted = 0;
        for &m in &self.pos.legal_moves() {
            match take(packed(m)) {
                Take::List => each(m, child_key(&self.pos, self.key, m), m.is_zeroing()),
                Take::Count => counted += 1,
                Take::Skip => {}
            }
        }
        counted
    }

    fn packed(m: shakmaty::Move) -> Move {
        packed(m)
    }

    fn after(&self, m: shakmaty::Move, key: u64) -> Board<P> {
        let mut pos = self.pos.clone();
        pos.play_unchecked(m);
        Board { pos, key }
    }

    fn moves(&self) -> usize {
        self.pos.legal_moves().len()
    }

    fn ending(&self, moves: usize) -> Ending {
        ending(&self.pos, moves)
    }

    fn cannot_win(&self, color: Color) -> bool {
        self.pos.cannot_win(color)
    }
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

    fn packed(listed: position::Listed<K>) -> Move {
        listed.m
    }

    fn after(&self, listed: position::Listed<K>, key: u64) -> position::Position<K> {
        let m = listed.m;
        // Only Antichess is played to its key: on an M2 it gave chess
        // nothing and cost Crazyhouse 4%.
        if K::ANTI {
            debug_assert_eq!(self.play(m).key(), key);
            return self.play_to(m, key);
        }
        let after = self.play(m);
        debug_assert_eq!(after.key(), key);
        after
    }

    fn moves(&self) -> usize {
        self.count()
    }

    fn ending(&self, moves: usize) -> Ending {
        position::Position::ending(self, moves)
    }

    fn cannot_win(&self, color: Color) -> bool {
        position::Position::cannot_win(self, color)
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
    use shakmaty::{Chess, Color, FromSetup, Position, Role, Square};

    use super::{Board, Ending, Game, child_key, counter, ending, fen, key, packed, parse_fen};
    use crate::board::Move;

    /// A position's moves, picked by a seed from one playout to the next.
    fn playout<P: Position + FromSetup>(
        start: &str,
        seed: u64,
        plies: usize,
        mut visit: impl FnMut(&P),
    ) {
        let mut pos: P = parse_fen(start).unwrap();
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        for _ in 0..plies {
            visit(&pos);
            let legal = pos.legal_moves();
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
    fn packed_moves_play_as_shakmatys() {
        let mut kinds = [false; 4];
        for start in [START, BUSY] {
            for seed in 1..=40 {
                playout(start, seed, 120, |pos: &Chess| {
                    let board = Board::new(pos.clone());
                    for &m in &pos.legal_moves() {
                        let short = packed(m);
                        assert_eq!(board.to_shakmaty(short), m, "{}", fen(pos));
                        let after = crate::dfpn::Board::play(&board, short);
                        assert_eq!(after.key, key(&after.pos));
                        kinds[0] |= short.is_castle();
                        kinds[1] |= short.is_en_passant();
                        kinds[2] |= short.promotion().is_some();
                        kinds[3] |= m.is_capture();
                    }
                });
            }
        }
        assert_eq!(kinds, [true; 4], "castling, en passant, promotion, capture");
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
                    let board = Board::new(pos.clone());
                    for &m in &pos.legal_moves() {
                        let after = board.after(m);
                        assert_eq!(after.key, key(&after.pos), "{}", fen(pos));
                        assert_eq!(board.to_shakmaty(packed(m)), m, "{}", fen(pos));
                        given += u32::from(after.pos.is_check());
                    }
                });
            }
        }
        assert!(given > 100, "{given}");
        // The check Ra8 is White's third from one position and not the other.
        let stands = |pos: &ThreeCheck| {
            let after = Board::new(pos.clone()).after(super::parse_uci(pos, "a1a8").unwrap());
            ending(&after.pos, after.pos.legal_moves().len())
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
                    let board = Board::new(pos.clone());
                    for &m in &pos.legal_moves() {
                        let short = packed(m);
                        assert_eq!(board.to_shakmaty(short), m, "{}", fen(pos));
                        assert!(short.bits() != 0 && short.bits() < 1 << 15);
                        let after = crate::dfpn::Board::play(&board, short);
                        assert_eq!(after.key, key(&after.pos), "{}", fen(pos));
                        assert_eq!(after.key, child_key(pos, board.key, m));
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
        let mated = Board::new(rook.clone()).after(super::parse_uci(&rook, "R@e8").unwrap());
        assert_eq!(
            ending(&mated.pos, mated.pos.legal_moves().len()),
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
                let board = Board::new(pos.clone());
                let legal = pos.legal_moves();
                // A capture is forced.
                let captures = legal.iter().filter(|m| m.is_capture()).count();
                assert!(captures == 0 || captures == legal.len(), "{}", fen(pos));
                for &m in &legal {
                    let short = packed(m);
                    assert_eq!(board.to_shakmaty(short), m, "{}", fen(pos));
                    assert!(short.bits() != 0 && short.bits() < 1 << 15);
                    assert_eq!(short.dropped(), None);
                    let after = crate::dfpn::Board::play(&board, short);
                    assert_eq!(after.key, key(&after.pos), "{}", fen(pos));
                    assert_eq!(after.key, child_key(pos, board.key, m));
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
