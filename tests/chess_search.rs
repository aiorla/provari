//! Cross-checks of provari's search and proofs of chess, of Three-check, of
//! Crazyhouse and of Antichess on chess's board, and of Atomic on the layer
//! they share: against the exhaustive baseline for what it finds, and against
//! the checker, which shares no code with it, for what it writes.

mod common;

use serde_json::{Value, json};
use shakmaty::variant::{Antichess, Atomic, Crazyhouse, ThreeCheck};
use shakmaty::{Chess, Color, FromSetup, Position, Role};

use common::{Limits, Outcome, Prover, Stop, check_longest_line, check_played_out};
use provari::board::Move;
use provari::chess::check::check_proof;
use provari::chess::exhaustive::fewest;
use provari::chess::format::{Proved, Written, from_search, from_search_as};
use provari::chess::search::over;
use provari::chess::{
    Ending, Game, LAST_COUNTER, Play, Rules, Take, child_key, counter, ending, fen, key, listed,
    packed, parse_fen, parse_fen_as, uci,
};
use provari::variant;

fn position(text: &str) -> Chess {
    parse_fen(text).unwrap()
}

fn prover(threads: usize) -> Prover {
    Prover::new((1, 1), threads).unwrap()
}

fn three_check(threads: usize) -> Prover<variant::ThreeCheck> {
    Prover::new((1, 1), threads).unwrap()
}

fn crazyhouse(threads: usize) -> Prover<variant::Crazyhouse> {
    Prover::new((1, 1), threads).unwrap()
}

fn antichess(threads: usize) -> Prover<variant::Antichess> {
    Prover::new((1, 1), threads).unwrap()
}

fn atomic(threads: usize) -> Prover<variant::AtomicLayer> {
    Prover::new((1, 1), threads).unwrap()
}

fn chess960(threads: usize) -> Prover<variant::Chess960> {
    Prover::new((1, 1), threads).unwrap()
}

fn within(most: u32) -> Limits {
    Limits {
        most: Some(most),
        ..Limits::default()
    }
}

/// Searches one position for `attacker`'s forced win within `limits`, with
/// `shorten` then for shorter ones, as the commands do with a search of
/// their own: what it found, in their results' names, and on a win its
/// proof, with the highest 50-move counter the root's proof holds at as
/// `limit`, null for any.
fn search<R: Proved>(
    prover: &mut Prover<R>,
    pos: &R::Pos,
    attacker: Color,
    limits: Limits,
    shorten: bool,
) -> (Value, Option<Written>) {
    if let Some((winner, reason)) = over(pos) {
        let winner = winner.map(|color| color.to_string());
        return (
            json!({ "found": false, "over": reason, "winner": winner }),
            None,
        );
    }
    let mut result = json!({ "found": false, "mate": null });
    let mut written = None;
    match prover.solve(pos, attacker, limits) {
        Outcome::Won { need } => {
            let mut length = need;
            if shorten {
                let (shortest, _, proven) = prover.shorten(pos, need, limits.most);
                length = shortest;
                result["shortest"] = json!(proven);
            }
            let proof = from_search(prover.search(), pos, length, None).unwrap();
            let earlier = from_search_as(2, prover.search(), pos, length, None).unwrap();
            check(&earlier, pos, attacker, earlier.header.moves);
            check_longest_line(prover.search(), pos, length, &proof);
            let mut random = Random(key(pos) | 1);
            for written in [&proof, &earlier] {
                check_played_out::<R::Kind>(written, |n| random.below(n));
            }
            result["found"] = json!(true);
            result["mate"] = json!(proof.header.moves);
            let root = prover.proof(key(pos), counter(pos));
            result["limit"] = match root.map(|root| root.limit) {
                Some(limit) if R::Pos::FIFTY && limit <= LAST_COUNTER => json!(limit),
                _ => Value::Null,
            };
            written = Some(proof);
        }
        Outcome::Refuted => result["refuted"] = json!(true),
        Outcome::Unknown(_) => {}
    }
    (result, written)
}

/// A proof as the checker reads it: valid, for this root and attacker, and
/// of this length.
fn check<P: Position>(proof: &Written, root: &P, attacker: Color, moves: u32) {
    let line = check_proof("proof", &proof.bytes, None);
    assert_eq!(line["valid"], true, "{}: {line}", fen(root));
    assert_eq!(line["root"], fen(root));
    assert_eq!(line["attacker"], attacker.to_string());
    assert_eq!(line["moves"], moves, "{}", fen(root));
    assert_eq!(line["won_positions"], proof.walked);
}

/// Searches `root` afresh for `attacker`'s win, shortening it, and holds the
/// result against the baseline's `expected` fewest moves, if it has a win.
fn agree<R: Proved>(
    prover: &mut Prover<R>,
    root: &R::Pos,
    attacker: Color,
    limits: Limits,
    expected: Option<u32>,
) {
    prover.clear();
    let (result, proof) = search(prover, root, attacker, limits, true);
    let at = format!(
        "{} for {attacker} within {:?}: {result}",
        fen(root),
        limits.most
    );
    match expected {
        Some(0) if result.get("over").is_some() => {
            // The game is over, won: nothing to search or to write.
            assert!(proof.is_none(), "{at}");
            assert_eq!(result["winner"], attacker.to_string(), "{at}");
        }
        Some(moves) => {
            assert_eq!(result["found"], true, "{at}");
            assert_eq!(result["mate"], moves, "{at}");
            assert_eq!(result["shortest"], true, "{at}");
            check(&proof.expect("a win has a proof"), root, attacker, moves);
        }
        None => {
            assert_eq!(result["found"], false, "{at}");
            assert!(proof.is_none(), "{at}");
            // A game that is over is not searched; one that is not is
            // refuted.
            assert!(
                result["refuted"] == true || result.get("over").is_some(),
                "{at}"
            );
        }
    }
}

/// Runs a test whose searches have no limit on their moves, and so on the
/// depth of their lines, on a stack as deep as the program gives a search.
fn on_a_deep_stack(test: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(provari::STACK)
        .spawn(test)
        .unwrap()
        .join()
        .unwrap();
}

/// A source of numbers that repeats from its seed.
struct Random(u64);

impl Random {
    fn below(&mut self, bound: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % bound as u64) as usize
    }
}

/// A legal position of these pieces on random squares, either side to move.
fn scattered(random: &mut Random, pieces: &str) -> Chess {
    scattered_with(random, pieces, "", |_| String::new())
}

/// The same for Crazyhouse, with these pieces in hand: `[Rn]` is a rook of
/// White's and a knight of Black's.
fn scattered_hands(random: &mut Random, pieces: &str, hands: &str) -> Crazyhouse {
    scattered_with(random, pieces, hands, |_| String::new())
}

/// The same for Three-check, each side with one to three checks left to give.
fn scattered_checks(random: &mut Random, pieces: &str) -> ThreeCheck {
    scattered_with(random, pieces, "", |random| {
        format!("{}+{} ", 1 + random.below(3), 1 + random.below(3))
    })
}

/// A legal position of these pieces on random squares, either side to move,
/// with `hands` after the board and what `more` puts before the FEN's
/// counters.
fn scattered_with<P: provari::chess::Game>(
    random: &mut Random,
    pieces: &str,
    hands: &str,
    more: impl Fn(&mut Random) -> String,
) -> P {
    loop {
        let mut board = [None; 64];
        for piece in pieces.chars() {
            loop {
                let square = random.below(64);
                if board[square].is_none() {
                    board[square] = Some(piece);
                    break;
                }
            }
        }
        let ranks: Vec<String> = board
            .chunks(8)
            .map(|rank| {
                let mut text = String::new();
                let mut empty = 0;
                for square in rank {
                    match square {
                        Some(piece) => {
                            if empty > 0 {
                                text.push_str(&empty.to_string());
                            }
                            empty = 0;
                            text.push(*piece);
                        }
                        None => empty += 1,
                    }
                }
                if empty > 0 {
                    text.push_str(&empty.to_string());
                }
                text
            })
            .collect();
        let turn = ["w", "b"][random.below(2)];
        let text = format!("{}{hands} {turn} - - {}0 1", ranks.join("/"), more(random));
        if let Ok(pos) = parse_fen::<P>(&text) {
            return pos;
        }
    }
}

/// Mates of one to three moves, and positions without one: the search under
/// a limit finds exactly the wins the baseline does, for either side as the
/// attacker, shortens each to the baseline's length, and writes a proof of
/// that length that the checker accepts.
#[test]
fn agrees_with_the_baseline_on_scattered_pieces() {
    let mut random = Random(0x2545_F491_4F6C_DD1D);
    let mut prover = prover(1);
    let mut wins = [0; 4];
    for pieces in [
        "KQk", "KRk", "KQkr", "KRRk", "KQkn", "KRBkr", "KQPkq", "KBNk", "KPPkp", "KQNkrp", "KRkb",
        "Kqrk", "KNkqp", "KQQk", "KQRkp", "KRRkpp", "KQBkb",
    ] {
        for _ in 0..20 {
            let root = scattered(&mut random, pieces);
            for attacker in Color::ALL {
                let expected = fewest(&root, attacker, 3);
                for most in 1..=3 {
                    let within_most = expected.filter(|&moves| moves <= most);
                    agree(&mut prover, &root, attacker, within(most), within_most);
                }
                if let Some(moves) = expected {
                    wins[moves as usize] += 1;
                }
            }
        }
    }
    // The pieces give wins of every length to hold the search against.
    assert!(wins[1..].iter().all(|&count| count >= 5), "{wins:?}");
}

/// The same on positions of games played at random from the start, with
/// castling, en passant and promotions within reach.
#[test]
fn agrees_with_the_baseline_on_random_games() {
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    let mut prover = prover(1);
    let mut wins = 0;
    for start in [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1",
    ] {
        for _ in 0..10 {
            let mut pos = position(start);
            for ply in 0..80 {
                let legal = listed(&pos);
                if legal.is_empty() {
                    break;
                }
                if ply % 7 == 3 {
                    for attacker in Color::ALL {
                        let expected = fewest(&pos, attacker, 2);
                        agree(&mut prover, &pos, attacker, within(2), expected);
                        wins += u32::from(expected.is_some());
                    }
                }
                pos.play_unchecked(legal[random.below(legal.len())]);
            }
        }
    }
    assert!(wins >= 5, "{wins}");
}

/// Chess960's starts and positions with castling either way from the
/// king's and the rook's own squares, as Shredder-FEN and X-FEN write them.
const CHESS960: [&str; 5] = [
    "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",
    "qnbnr1kr/ppp1b1pp/4p3/3p1p2/8/2NPP3/PPP1BPPP/QNB1R1KR w HEhe - 1 9",
    "rk5r/pppppppp/8/8/8/8/PPPPPPPP/RK5R w KQkq - 0 1",
    "1r3kr1/pppppppp/8/8/8/8/PPPPPPPP/1R3KR1 w GBgb - 0 1",
    "2rkr3/2p1p3/8/8/8/8/8/RK5R w AH - 0 1",
];

/// The same on games of Chess960 played at random, castling by its rule:
/// the search's wins are the baseline's, and their proofs, Chess960's
/// roots and all, are the checker's.
#[test]
fn agrees_with_the_baseline_on_chess960_games() {
    let mut random = Random(0x0960_0960_0960_0960);
    let mut prover = chess960(1);
    let (mut wins, mut castles) = (0, 0);
    for start in CHESS960 {
        for _ in 0..8 {
            let mut pos: Chess = parse_fen_as(start, true).unwrap();
            for ply in 0..60 {
                let legal = listed(&pos);
                if legal.is_empty() {
                    break;
                }
                if ply % 5 == 0 {
                    for attacker in Color::ALL {
                        let expected = fewest(&pos, attacker, 2);
                        agree(&mut prover, &pos, attacker, within(2), expected);
                        wins += u32::from(expected.is_some());
                        castles += u32::from(pos.castles().any());
                    }
                }
                pos.play_unchecked(legal[random.below(legal.len())]);
            }
        }
    }
    assert!(wins >= 5 && castles >= 50, "{wins} {castles}");
}

/// A position as the search plays it: shakmaty's, with its key (`key`), which
/// each move updates (`child_key`). Kept here as the reference board that
/// provari's own `Position` is verified node-for-node against.
#[derive(Clone)]
struct ShakmatyBoard<P> {
    pos: P,
    key: u64,
}

impl<P: Position + Clone> ShakmatyBoard<P> {
    fn new(pos: P) -> ShakmatyBoard<P> {
        let key = key(&pos);
        ShakmatyBoard { pos, key }
    }

    /// The shakmaty move a 16-bit one stands for, legal or not.
    fn to_shakmaty(&self, m: Move) -> shakmaty::Move {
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
    fn after_shakmaty(&self, m: shakmaty::Move) -> ShakmatyBoard<P> {
        let key = child_key(&self.pos, self.key, m);
        let mut pos = self.pos.clone();
        pos.play_unchecked(m);
        ShakmatyBoard { pos, key }
    }
}

impl<P: Game> provari::dfpn::Board for ShakmatyBoard<P> {
    fn hash(&self) -> u64 {
        self.key
    }

    fn halfmoves(&self) -> u32 {
        counter(&self.pos)
    }

    fn turn(&self) -> Color {
        self.pos.turn()
    }

    fn play(&self, m: Move) -> ShakmatyBoard<P> {
        self.after_shakmaty(self.to_shakmaty(m))
    }

    fn play_known(&self, m: Move, key: u64) -> ShakmatyBoard<P> {
        let mut pos = self.pos.clone();
        pos.play_unchecked(self.to_shakmaty(m));
        ShakmatyBoard { pos, key }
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

/// The attacker's moves that lose at once against a king alone, in the game
/// where nobody may take it, played out: it is taken, or can be next. None if
/// they all do.
fn losing<P: Game>(pos: &P) -> Vec<Move> {
    let theirs = pos.them();
    if !P::MOVES_LOSE || theirs.count() != 1 || (theirs & pos.board().kings()).is_empty() {
        return Vec::new();
    }
    let takes = |pos: &P| pos.legal_moves().first().is_some_and(|m| m.is_capture());
    let after = |pos: &P, m| {
        let mut pos = pos.clone();
        pos.play_unchecked(m);
        pos
    };
    let legal = pos.legal_moves();
    let loses = |&&m: &&shakmaty::Move| {
        let next = after(pos, m);
        m.is_capture() || (next.legal_moves().iter()).any(|&reply| takes(&after(&next, reply)))
    };
    let losing: Vec<Move> = legal.iter().filter(loses).map(|&m| packed(m)).collect();
    if losing.len() == legal.len() {
        return Vec::new();
    }
    losing
}

impl<P: Game> Play<P> for ShakmatyBoard<P> {
    type Move = shakmaty::Move;
    /// The position with the attacker's moves to leave out.
    type Mover<'a> = (&'a ShakmatyBoard<P>, Vec<Move>);

    fn of(root: &P) -> ShakmatyBoard<P> {
        ShakmatyBoard::new(root.clone())
    }

    fn mover(&self) -> Self::Mover<'_> {
        (self, Vec::new())
    }

    fn mover_for(&self, attacking: bool, _: bool) -> Self::Mover<'_> {
        let losing = if attacking {
            losing(&self.pos)
        } else {
            Vec::new()
        };
        (self, losing)
    }

    fn loses((_, losing): &Self::Mover<'_>, m: Move) -> bool {
        losing.contains(&m)
    }

    fn each_move(
        &self,
        _: &Self::Mover<'_>,
        mut take: impl FnMut(Move) -> Take,
        mut each: impl FnMut(shakmaty::Move, u64, bool),
    ) -> u32 {
        let mut counted = 0;
        for &m in &listed(&self.pos) {
            match take(packed(m)) {
                Take::List => each(m, child_key(&self.pos, self.key, m), m.is_zeroing()),
                Take::Count => counted += 1,
                Take::Skip => {}
            }
        }
        counted
    }

    fn plain((board, _): &Self::Mover<'_>, m: Move) -> bool {
        if m.dropped().is_none() && (m.is_castle() || m.is_en_passant() || m.promotion().is_some())
        {
            return false;
        }
        let mut after = board.pos.clone();
        after.play_unchecked(board.to_shakmaty(m));
        !after.is_check()
    }

    fn packed(m: shakmaty::Move) -> Move {
        packed(m)
    }

    fn after(&self, m: shakmaty::Move, key: u64) -> ShakmatyBoard<P> {
        let mut pos = self.pos.clone();
        pos.play_unchecked(m);
        ShakmatyBoard { pos, key }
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

/// Standard chess searched on provari's own board without simulation or
/// threat replay, to hold `Position<Standard>` node for node against
/// `OnShakmaty`.
enum PlainChess {}

impl Rules for PlainChess {
    type Pos = Chess;
    type Board = provari::chess::position::Position;
    type Aid = ();
    type Marks = ();
    const NAME: &'static str = "chess";
    const HISTORY: bool = true;
    const GROUP: Option<u32> = Some(3);
    const SHORTCUT: bool = true;
}

/// Standard chess searched on shakmaty's board, as it was before provari had
/// its own: what the search on its own board is held against.
enum OnShakmaty {}

impl Rules for OnShakmaty {
    type Pos = Chess;
    type Board = ShakmatyBoard<Chess>;
    type Aid = ();
    type Marks = ();
    const NAME: &'static str = "chess";
    const HISTORY: bool = true;
    const GROUP: Option<u32> = Some(3);
    const SHORTCUT: bool = true;
}

/// The same for Chess960 on provari's own board without simulation or threat
/// replay.
enum PlainChess960 {}

impl Rules for PlainChess960 {
    type Pos = Chess;
    type Board = provari::chess::position::Position<provari::chess::position::Chess960>;
    type Aid = ();
    type Marks = ();
    const NAME: &'static str = "chess960";
    const CHESS960: bool = true;
    const HISTORY: bool = true;
    const GROUP: Option<u32> = Some(3);
    const SHORTCUT: bool = true;
}

/// The same for Chess960.
enum Chess960OnShakmaty {}

impl Rules for Chess960OnShakmaty {
    type Pos = Chess;
    type Board = ShakmatyBoard<Chess>;
    type Aid = ();
    type Marks = ();
    const NAME: &'static str = "chess960";
    const CHESS960: bool = true;
    const HISTORY: bool = true;
    const GROUP: Option<u32> = Some(3);
    const SHORTCUT: bool = true;
}

/// The same for Three-check.
enum ThreeCheckOnShakmaty {}

impl Rules for ThreeCheckOnShakmaty {
    type Pos = ThreeCheck;
    type Board = ShakmatyBoard<ThreeCheck>;
    type Aid = ();
    type Marks = ();
    const NAME: &'static str = "3check";
    const HISTORY: bool = true;
    const GROUP: Option<u32> = Some(9);
    const SHORTCUT: bool = true;
}

/// The same for Crazyhouse.
enum CrazyhouseOnShakmaty {}

impl Rules for CrazyhouseOnShakmaty {
    type Pos = Crazyhouse;
    type Board = ShakmatyBoard<Crazyhouse>;
    type Aid = ();
    type Marks = ();
    const NAME: &'static str = "crazyhouse";
    const HISTORY: bool = true;
    const GROUP: Option<u32> = Some(9);
    const SHORTCUT: bool = true;
}

/// Antichess on provari's own board without offering-move grouping, shedding
/// potential, or exact horizon pruning: held against `AntichessOnShakmaty`.
enum PlainAntichess {}

impl Rules for PlainAntichess {
    type Pos = Antichess;
    type Board = provari::chess::position::Position<provari::chess::position::Anti>;
    type Aid = ();
    type Marks = ();
    const NAME: &'static str = "antichess";
}

/// The same for Antichess.
enum AntichessOnShakmaty {}

impl Rules for AntichessOnShakmaty {
    type Pos = Antichess;
    type Board = ShakmatyBoard<Antichess>;
    type Aid = ();
    type Marks = ();
    const NAME: &'static str = "antichess";
}

/// A game's search on provari's own board and on shakmaty's, held against
/// each other search by search.
struct Pair<Own: Rules, Theirs: Rules<Pos = Own::Pos>> {
    own: Prover<Own>,
    theirs: Prover<Theirs>,
    searches: u32,
    won: u32,
    stopped: u32,
}

impl<Own: Rules, Theirs: Rules<Pos = Own::Pos>> Pair<Own, Theirs> {
    fn new() -> Self {
        Pair {
            own: Prover::new((1, 1), 1).unwrap(),
            theirs: Prover::new((1, 1), 1).unwrap(),
            searches: 0,
            won: 0,
            stopped: 0,
        }
    }

    /// Both searches from nothing: the same outcome after the same nodes,
    /// with the same proofs kept and the same numbers at the root.
    fn same(&mut self, root: &Own::Pos, attacker: Color, most: Option<u32>, nodes: u64) {
        let limits = Limits {
            most,
            nodes: Some(nodes),
            ..Limits::default()
        };
        let (own, theirs) = (&mut self.own, &mut self.theirs);
        own.clear();
        theirs.clear();
        let before = (own.nodes, theirs.nodes);
        let outcome = own.solve(root, attacker, limits);
        let at = format!("{} for {attacker} within {most:?}", fen(root));
        assert_eq!(outcome, theirs.solve(root, attacker, limits), "{at}");
        assert_eq!(own.nodes - before.0, theirs.nodes - before.1, "{at}");
        assert_eq!(own.proofs_len(), theirs.proofs_len(), "{at}");
        assert_eq!(own.root_numbers(), theirs.root_numbers(), "{at}");
        self.searches += 1;
        self.won += u32::from(matches!(outcome, Outcome::Won { .. }));
        self.stopped += u32::from(matches!(outcome, Outcome::Unknown(Stop::Nodes)));
    }

    /// The same along games played at random from these starts.
    fn same_along_games(&mut self, random: &mut Random, starts: &[&str])
    where
        Own::Pos: FromSetup,
    {
        for start in starts {
            for _ in 0..6 {
                let mut pos: Own::Pos = parse_fen_as(start, Own::CHESS960).unwrap();
                for ply in 0..90 {
                    let legal = listed(&pos);
                    if legal.is_empty() {
                        break;
                    }
                    if ply % 9 == 4 {
                        self.same(&pos, Color::White, Some(2), 1_000);
                        self.same(&pos, Color::Black, Some(4), 1_000);
                        self.same(&pos, pos.turn(), None, 1_000);
                    }
                    pos.play_unchecked(legal[random.below(legal.len())]);
                }
            }
        }
    }
}

const WHOLE_BOARDS: [&str; 3] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1",
];

/// The search on provari's own board is the search on shakmaty's, node for
/// node: the same outcome after the same nodes, with the same proofs kept
/// and the same numbers at the root, with and without a limit on the moves,
/// on scattered pieces and on whole boards, whether it ends or its nodes run
/// out.
#[test]
fn searches_node_for_node_as_on_shakmatys_board() {
    on_a_deep_stack(|| {
        let mut random = Random(0x1234_5678_9ABC_DEF1);
        let mut pair = Pair::<PlainChess, OnShakmaty>::new();
        for pieces in [
            "KQk", "KRk", "KQkr", "KRRk", "KRBkr", "KQPkq", "KBNk", "KPPkp", "KQNkrp", "Kqrk",
            "KNkqp", "KQRkp", "KRRkpp", "KQBkb", "KBBkn", "KPkp",
        ] {
            for _ in 0..12 {
                let root = scattered(&mut random, pieces);
                for attacker in Color::ALL {
                    for most in [Some(1), Some(3), Some(6), None] {
                        pair.same(&root, attacker, most, 500);
                    }
                }
            }
        }
        pair.same_along_games(&mut random, &WHOLE_BOARDS);
        let Pair {
            searches,
            won,
            stopped,
            ..
        } = pair;
        assert!(
            searches > 1_500 && won > 100 && stopped > 100,
            "{searches} {won} {stopped}"
        );
    });
}

/// The same from Chess960's positions, castling by its rule on both boards.
#[test]
fn searches_chess960_node_for_node_as_on_shakmatys_board() {
    on_a_deep_stack(|| {
        let mut random = Random(0x0960_1234_5678_0960);
        let mut pair = Pair::<PlainChess960, Chess960OnShakmaty>::new();
        pair.same_along_games(&mut random, &CHESS960);
        assert!(pair.searches > 200, "{}", pair.searches);
    });
}

/// Three-check's search on provari's own board is its search on shakmaty's,
/// node for node, the checks each side has left from one to three.
#[test]
fn three_check_searches_node_for_node_as_on_shakmatys_board() {
    on_a_deep_stack(|| {
        let mut random = Random(0x0FED_CBA9_8765_4321);
        let mut pair = Pair::<variant::ThreeCheck, ThreeCheckOnShakmaty>::new();
        for pieces in [
            "KQk", "KRk", "KQkr", "KRBkr", "KQPkq", "KBNk", "KPPkp", "KQNkrp", "Kqrk", "KNkqp",
            "KRRkpp", "KBBkn", "KPkp", "KNkn",
        ] {
            for _ in 0..12 {
                let root = scattered_checks(&mut random, pieces);
                for attacker in Color::ALL {
                    for most in [Some(1), Some(3), Some(6), None] {
                        pair.same(&root, attacker, most, 500);
                    }
                }
            }
        }
        pair.same_along_games(&mut random, &WHOLE_BOARDS);
        let Pair {
            searches,
            won,
            stopped,
            ..
        } = pair;
        assert!(
            searches > 1_300 && won > 100 && stopped > 100,
            "{searches} {won} {stopped}"
        );
    });
}

/// Crazyhouse's search on provari's own board is its search on shakmaty's,
/// node for node, with pieces in hand to drop.
#[test]
fn crazyhouse_searches_node_for_node_as_on_shakmatys_board() {
    on_a_deep_stack(|| {
        let mut random = Random(0x0BAD_5EED_0DD5_EED5);
        let mut pair = Pair::<variant::Crazyhouse, CrazyhouseOnShakmaty>::new();
        for (pieces, hands) in HANDS {
            for _ in 0..10 {
                let root = scattered_hands(&mut random, pieces, hands);
                for attacker in Color::ALL {
                    for most in [Some(1), Some(2), Some(4), None] {
                        pair.same(&root, attacker, most, 500);
                    }
                }
            }
        }
        pair.same_along_games(&mut random, &WHOLE_BOARDS);
        let Pair {
            searches,
            won,
            stopped,
            ..
        } = pair;
        assert!(
            searches > 1_300 && won > 100 && stopped > 100,
            "{searches} {won} {stopped}"
        );
    });
}

/// Without a limit on its moves, the search wins what the baseline wins,
/// by a proof the checker accepts, and its shortened win is the baseline's.
#[test]
fn wins_without_a_limit_what_the_baseline_wins() {
    on_a_deep_stack(|| {
        let mut random = Random(0xD1B5_4A32_D192_ED03);
        let mut prover = prover(1);
        let mut wins = 0;
        for pieces in [
            "KQk", "KRk", "KQkr", "KRRk", "KQPkq", "Kqrk", "KQQk", "KQRkp",
        ] {
            for _ in 0..40 {
                let root = scattered(&mut random, pieces);
                for attacker in Color::ALL {
                    let Some(moves) = fewest(&root, attacker, 3) else {
                        continue;
                    };
                    agree(&mut prover, &root, attacker, Limits::default(), Some(moves));
                    // Not shortened, the first win found is no shorter.
                    if moves > 0 {
                        prover.clear();
                        let (result, proof) =
                            search(&mut prover, &root, attacker, Limits::default(), false);
                        let first = result["mate"].as_u64().unwrap() as u32;
                        assert!(first >= moves, "{}: {result}", fen(&root));
                        check(&proof.unwrap(), &root, attacker, first);
                        wins += 1;
                    }
                }
            }
        }
        assert!(wins >= 20, "{wins}");
    });
}

/// Longer mates with few pieces, which the baseline still reaches: found
/// within a limit of five moves exactly where it finds them, and shortened to
/// its length.
#[test]
fn agrees_with_the_baseline_on_longer_mates() {
    let mut random = Random(0x0F1E_2D3C_4B5A_6978);
    let mut prover = prover(1);
    let mut longer = 0;
    for pieces in ["KQk", "KRk", "KRRk", "KQkr", "Kqk"] {
        for _ in 0..4 {
            let root = scattered(&mut random, pieces);
            for attacker in Color::ALL {
                let expected = fewest(&root, attacker, 5);
                agree(&mut prover, &root, attacker, within(5), expected);
                longer += u32::from(expected.is_some_and(|moves| moves >= 4));
            }
        }
    }
    assert!(longer >= 3, "{longer}");
}

/// King and queen, or king and rook, against a bare king: won from wherever
/// the game is not over at once, in more moves than the baseline reaches,
/// against a defence that would repeat positions or run out the 50 moves if
/// it could.
#[test]
fn mates_a_bare_king_without_a_limit() {
    on_a_deep_stack(|| {
        let mut random = Random(0x1234_5678_9ABC_DEF1);
        let mut prover = prover(1);
        let mut longest = 0;
        for pieces in ["KQk", "KRk"] {
            for _ in 0..12 {
                let root = scattered(&mut random, pieces);
                prover.clear();
                let limits = Limits {
                    nodes: Some(2_000_000),
                    ..Limits::default()
                };
                let (result, proof) = search(&mut prover, &root, Color::White, limits, false);
                if result.get("over").is_some() {
                    continue;
                }
                // Black to move may take a piece left hanging.
                if result["refuted"] == true {
                    assert_eq!(root.turn(), Color::Black, "{}: {result}", fen(&root));
                    continue;
                }
                assert_eq!(result["found"], true, "{}: {result}", fen(&root));
                let moves = result["mate"].as_u64().unwrap() as u32;
                check(&proof.unwrap(), &root, Color::White, moves);
                longest = longest.max(moves);
            }
        }
        assert!(longest > 5, "{longest}");
    });
}

/// A mate in two without a capture or a pawn move holds up to the 50-move
/// counter that leaves its last move the hundredth ply, as the baseline has
/// it, and the result names that counter.
#[test]
fn counts_the_fifty_moves_as_the_baseline() {
    on_a_deep_stack(|| {
        let mut prover = prover(1);
        for counter in 90..=101 {
            let root = position(&format!("7k/8/5K2/8/8/8/8/Q7 w - - {counter} 80"));
            let expected = fewest(&root, Color::White, 3);
            assert_eq!(expected, (counter <= 97).then_some(2), "{counter}");
            for limits in [within(3), Limits::default()] {
                agree(&mut prover, &root, Color::White, limits, expected);
            }
            if expected.is_some() {
                prover.clear();
                let (result, _) = search(&mut prover, &root, Color::White, within(2), false);
                assert_eq!(result["limit"], 97, "{result}");
            }
        }
        // At counter 99 a win of more than one move starts with a capture or a
        // pawn move, which starts the counter again.
        let mut random = Random(0x0BAD_5EED_0BAD_5EED);
        let mut late = 0;
        for index in 0..300 {
            let pieces = ["KQPk", "KRPkp", "KQkn"][index % 3];
            let text = fen(&scattered(&mut random, pieces)).replace(" 0 1", " 99 80");
            let root = position(&text);
            for attacker in Color::ALL {
                let expected = fewest(&root, attacker, 3);
                if expected.is_some_and(|moves| moves >= 2) {
                    agree(&mut prover, &root, attacker, within(3), expected);
                    agree(&mut prover, &root, attacker, Limits::default(), expected);
                    late += 1;
                }
            }
        }
        assert!(late >= 3, "{late}");
    });
}

/// Threads that search together win and refute what one thread does, and
/// write proofs the checker accepts.
#[test]
fn threads_prove_and_refute_what_one_does() {
    let mut random = Random(0x0DDB_A11C_0FFE_E123);
    let roots: Vec<Chess> = (0..12)
        .map(|index| scattered(&mut random, ["KQkr", "KRRk", "KQPkq"][index % 3]))
        .collect();
    for threads in [1, 2, 4] {
        let mut prover = prover(threads);
        for root in &roots {
            for attacker in Color::ALL {
                let expected = fewest(root, attacker, 3);
                agree(&mut prover, root, attacker, within(3), expected);
            }
        }
    }
}

/// A search stops at its node budget without an answer, and one search's
/// proofs do not pass for the other side's.
#[test]
fn stops_at_its_budget_and_keeps_the_sides_apart() {
    let mut prover = prover(1);
    let start = position("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    let limits = Limits {
        nodes: Some(1_000),
        ..Limits::default()
    };
    assert_eq!(
        prover.solve(&start, Color::White, limits),
        Outcome::Unknown(Stop::Nodes)
    );
    assert!(prover.nodes >= 1_000);
    // White mates on the back rank; Black, to move there, does not.
    let back = position("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1");
    assert_eq!(
        prover.solve(&back, Color::White, within(1)),
        Outcome::Won { need: 1 }
    );
    assert_eq!(
        prover.solve(&back, Color::Black, within(3)),
        Outcome::Refuted
    );
    assert_eq!(
        prover.solve(&back, Color::White, Limits::default()),
        Outcome::Won { need: 1 }
    );
}

/// Three-check, where the third check wins as a mate does: under a limit the
/// search finds exactly the wins the baseline does, for either side as the
/// attacker and whatever checks each side has left, shortens each to the
/// baseline's length, and writes a proof of that length that the checker
/// accepts.
#[test]
fn three_check_agrees_with_the_baseline_on_scattered_pieces() {
    let mut random = Random(0x3C3C_1D2E_4F5A_6B7C);
    let mut prover = three_check(1);
    let mut wins = [0; 4];
    for pieces in [
        "KQk", "KRk", "KNk", "KBkp", "KQkr", "KRNkb", "KBNkr", "KPPkp", "KRkq", "Knrk", "KNNkpp",
        "KRBkn", "KQkqp", "KBBkn", "KRPkrp",
    ] {
        for _ in 0..20 {
            let root = scattered_checks(&mut random, pieces);
            for attacker in Color::ALL {
                let expected = fewest(&root, attacker, 3);
                for most in 1..=3 {
                    let within_most = expected.filter(|&moves| moves <= most);
                    agree(&mut prover, &root, attacker, within(most), within_most);
                }
                if let Some(moves) = expected {
                    wins[moves as usize] += 1;
                }
            }
        }
    }
    assert!(wins[1..].iter().all(|&count| count >= 5), "{wins:?}");
}

/// The same on positions of Three-check games played at random from the
/// start, where checks are given along the way.
#[test]
fn three_check_agrees_with_the_baseline_on_random_games() {
    let mut random = Random(0x7F4A_7C15_9E37_79B9);
    let mut prover = three_check(1);
    let (mut wins, mut given) = (0, 0);
    for start in [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 3+3 0 1",
        "r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 2+2 0 1",
        "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 1+2 0 1",
    ] {
        for _ in 0..12 {
            let mut pos: ThreeCheck = parse_fen(start).unwrap();
            for ply in 0..80 {
                let legal = listed(&pos);
                if legal.is_empty() {
                    break;
                }
                if ply % 7 == 3 {
                    for attacker in Color::ALL {
                        let expected = fewest(&pos, attacker, 2);
                        agree(&mut prover, &pos, attacker, within(2), expected);
                        wins += u32::from(expected.is_some());
                    }
                }
                pos.play_unchecked(legal[random.below(legal.len())]);
                given += u32::from(pos.is_check());
            }
        }
    }
    assert!(wins >= 10 && given >= 30, "{wins} wins, {given} checks");
}

/// Without a limit on its moves, the Three-check search wins what the
/// baseline wins, by a proof the checker accepts, and its shortened win is
/// the baseline's.
#[test]
fn three_check_wins_without_a_limit_what_the_baseline_wins() {
    on_a_deep_stack(|| {
        let mut random = Random(0x4A32_D192_ED03_D1B5);
        let mut prover = three_check(1);
        let mut wins = 0;
        for pieces in ["KQk", "KRk", "KNkp", "KQkr", "KRNkb", "Kqrk", "KBBkn"] {
            for _ in 0..30 {
                let root = scattered_checks(&mut random, pieces);
                for attacker in Color::ALL {
                    let Some(moves) = fewest(&root, attacker, 3) else {
                        continue;
                    };
                    agree(&mut prover, &root, attacker, Limits::default(), Some(moves));
                    if moves > 0 {
                        prover.clear();
                        let (result, proof) =
                            search(&mut prover, &root, attacker, Limits::default(), false);
                        let first = result["mate"].as_u64().unwrap() as u32;
                        assert!(first >= moves, "{}: {result}", fen(&root));
                        check(&proof.unwrap(), &root, attacker, first);
                        wins += 1;
                    }
                }
            }
        }
        assert!(wins >= 20, "{wins}");
    });
}

/// Three-check's rules where they part from chess's: the third check wins
/// without a mate, even as the hundredth ply of the 50 moves; a side with
/// its king alone cannot win; and the checks left tell positions apart.
#[test]
fn three_check_wins_by_the_third_check() {
    on_a_deep_stack(|| {
        let mut prover = three_check(1);
        let at = |text: &str| parse_fen::<ThreeCheck>(text).unwrap();
        // A rook's check that is no mate: White's third, or not yet.
        let third = at("4k3/8/8/8/8/8/8/R3K3 w - - 1+3 0 1");
        agree(&mut prover, &third, Color::White, within(1), Some(1));
        agree(
            &mut prover,
            &third,
            Color::White,
            Limits::default(),
            Some(1),
        );
        let second = at("4k3/8/8/8/8/8/8/R3K3 w - - 2+3 0 1");
        assert_eq!(fewest(&second, Color::White, 1), None);
        agree(&mut prover, &second, Color::White, within(1), None);
        let expected = fewest(&second, Color::White, 3);
        assert_eq!(expected, Some(2));
        agree(&mut prover, &second, Color::White, within(3), expected);
        // The third check counts at counter 99, and no move does at 100.
        let last = at("4k3/8/8/8/8/8/8/R3K3 w - - 1+3 99 80");
        agree(&mut prover, &last, Color::White, within(2), Some(1));
        let over = at("4k3/8/8/8/8/8/8/R3K3 w - - 1+3 100 80");
        agree(&mut prover, &over, Color::White, within(2), None);
        // Black, with its king alone, gives no check.
        agree(&mut prover, &third, Color::Black, Limits::default(), None);
        // The game is over once a side has no check left to give.
        let won = at("4k3/8/8/8/8/8/8/R3K3 b - - 0+3 0 1");
        let (result, proof) = search(&mut prover, &won, Color::White, within(2), false);
        assert_eq!(result["over"], "variant_loss", "{result}");
        assert_eq!(result["winner"], "white", "{result}");
        assert!(proof.is_none());
    });
}

/// Threads that search Three-check together win and refute what one does.
#[test]
fn three_check_threads_prove_and_refute_what_one_does() {
    let mut random = Random(0xA11C_0FFE_E123_0DDB);
    let roots: Vec<ThreeCheck> = (0..12)
        .map(|index| scattered_checks(&mut random, ["KQkr", "KRNkb", "KBBkn"][index % 3]))
        .collect();
    for threads in [1, 2, 4] {
        let mut prover = three_check(threads);
        for root in &roots {
            for attacker in Color::ALL {
                let expected = fewest(root, attacker, 3);
                agree(&mut prover, root, attacker, within(3), expected);
            }
        }
    }
}

/// King and queen, or king and rook, against a bare king, with all three
/// checks still to give: won from wherever the game is not over at once, in
/// more moves than the baseline reaches, by proofs the checker accepts.
#[test]
fn three_check_checks_a_bare_king_without_a_limit() {
    on_a_deep_stack(|| {
        let mut random = Random(0x5678_9ABC_DEF1_1234);
        let mut prover = three_check(1);
        let mut longest = 0;
        for pieces in ["KQk", "KRk"] {
            for _ in 0..12 {
                let text = fen(&scattered(&mut random, pieces)).replace(" 0 1", " 3+3 0 1");
                let root: ThreeCheck = parse_fen(&text).unwrap();
                prover.clear();
                let limits = Limits {
                    nodes: Some(2_000_000),
                    ..Limits::default()
                };
                let (result, proof) = search(&mut prover, &root, Color::White, limits, false);
                if result.get("over").is_some() {
                    continue;
                }
                // Black to move may take a piece left hanging.
                if result["refuted"] == true {
                    assert_eq!(root.turn(), Color::Black, "{}: {result}", fen(&root));
                    continue;
                }
                assert_eq!(result["found"], true, "{}: {result}", fen(&root));
                let moves = result["mate"].as_u64().unwrap() as u32;
                check(&proof.unwrap(), &root, Color::White, moves);
                longest = longest.max(moves);
            }
        }
        assert!(longest > 3, "{longest}");
    });
}

/// The pieces on the board and in hand that Crazyhouse's tests scatter.
const HANDS: [(&str, &str); 16] = [
    ("KQk", "[]"),
    ("Kk", "[QR]"),
    ("KRk", "[N]"),
    ("Kkr", "[Qn]"),
    ("KPkp", "[Rr]"),
    ("KNkb", "[Bp]"),
    ("KRkn", "[Pq]"),
    ("Kkq", "[RNp]"),
    ("KBkp", "[NNb]"),
    ("KQkr", "[n]"),
    ("Kk", "[QBPrn]"),
    ("KRPkb", "[P]"),
    ("KQRk", "[]"),
    ("KRRk", "[Q]"),
    ("KQQkp", "[N]"),
    ("Kkp", "[QQR]"),
];

/// Crazyhouse, where a piece taken is dropped back: under a limit the search
/// finds exactly the wins the baseline does, for either side as the attacker,
/// with pieces in both hands, shortens each to the baseline's length, and
/// writes a proof of that length that the checker accepts.
#[test]
fn crazyhouse_agrees_with_the_baseline_on_scattered_pieces() {
    let mut random = Random(0x2A2A_5B5B_7C7C_9D9D);
    let mut prover = crazyhouse(1);
    let mut wins = [0; 3];
    for (pieces, hands) in HANDS {
        for _ in 0..30 {
            let root = scattered_hands(&mut random, pieces, hands);
            for attacker in Color::ALL {
                let expected = fewest(&root, attacker, 2);
                for most in 1..=2 {
                    let within_most = expected.filter(|&moves| moves <= most);
                    agree(&mut prover, &root, attacker, within(most), within_most);
                }
                if let Some(moves) = expected {
                    wins[moves as usize] += 1;
                }
            }
        }
    }
    assert!(wins[1..].iter().all(|&count| count >= 5), "{wins:?}");
}

/// The same on positions of Crazyhouse games played at random from the
/// start, with whatever the captures left in hand.
#[test]
fn crazyhouse_agrees_with_the_baseline_on_random_games() {
    let mut random = Random(0x9D9D_2A2A_5B5B_7C7C);
    let mut prover = crazyhouse(1);
    let (mut wins, mut drops) = (0, 0);
    for start in [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] w KQkq - 0 1",
        "r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R[Nn] w KQkq - 0 1",
    ] {
        for _ in 0..40 {
            let mut pos: Crazyhouse = parse_fen(start).unwrap();
            for ply in 0..90 {
                let legal = listed(&pos);
                if legal.is_empty() {
                    break;
                }
                if ply % 5 == 4 {
                    for attacker in Color::ALL {
                        let expected = fewest(&pos, attacker, 1);
                        agree(&mut prover, &pos, attacker, within(1), expected);
                        wins += u32::from(expected.is_some());
                    }
                }
                let m = legal[random.below(legal.len())];
                drops += u32::from(matches!(m, shakmaty::Move::Put { .. }));
                pos.play_unchecked(m);
            }
        }
    }
    assert!(wins >= 5 && drops >= 100, "{wins} wins, {drops} drops");
}

/// Without a limit on its moves, the Crazyhouse search wins what the
/// baseline wins, by a proof the checker accepts, and its shortened win is
/// the baseline's.
#[test]
fn crazyhouse_wins_without_a_limit_what_the_baseline_wins() {
    on_a_deep_stack(|| {
        let mut random = Random(0x5B5B_7C7C_9D9D_2A2A);
        let mut prover = crazyhouse(1);
        let mut wins = 0;
        for (pieces, hands) in HANDS {
            for _ in 0..10 {
                let root = scattered_hands(&mut random, pieces, hands);
                for attacker in Color::ALL {
                    let Some(moves) = fewest(&root, attacker, 2) else {
                        continue;
                    };
                    agree(&mut prover, &root, attacker, Limits::default(), Some(moves));
                    if moves > 0 {
                        prover.clear();
                        let (result, proof) =
                            search(&mut prover, &root, attacker, Limits::default(), false);
                        let first = result["mate"].as_u64().unwrap() as u32;
                        assert!(first >= moves, "{}: {result}", fen(&root));
                        check(&proof.unwrap(), &root, attacker, first);
                        wins += 1;
                    }
                }
            }
        }
        assert!(wins >= 20, "{wins}");
    });
}

/// Shakmaty's zh-max-legals has 237 board moves and 225 drops. Both the
/// search and the independent checker need the full list at the root.
#[test]
fn crazyhouse_proves_and_checks_mate_with_462_moves() {
    on_a_deep_stack(|| {
        let root: Crazyhouse =
            parse_fen("kBQ~4Q~/1r2Q~3/KQ~4Q~1/3Q~4/Q~4Q~2/2Q~4Q~/4Q~3/1Q4Q~1[QRBNP] w - - 0 1")
                .unwrap();
        assert_eq!(root.legal_moves().len(), 462);
        agree(&mut crazyhouse(1), &root, Color::White, within(1), Some(1));
    });
}

/// Crazyhouse's rules where they part from chess's: a drop mates, a drop
/// parries what would mate in chess, and no 50-move rule ends a game.
#[test]
fn crazyhouse_drops_and_has_no_fifty_move_rule() {
    on_a_deep_stack(|| {
        let mut prover = crazyhouse(1);
        let at = |text: &str| parse_fen::<Crazyhouse>(text).unwrap();
        // The back rank, by a rook in hand.
        let drop = at("6k1/5ppp/8/8/8/8/5PPP/6K1[R] w - - 0 1");
        agree(&mut prover, &drop, Color::White, within(1), Some(1));
        agree(&mut prover, &drop, Color::White, Limits::default(), Some(1));
        // Chess's back-rank mate is none while Black has a piece to put in
        // the rook's way.
        let parried = at("6k1/5ppp/8/8/8/8/5PPP/R5K1[n] w - - 0 1");
        let expected = fewest(&parried, Color::White, 2);
        assert_ne!(expected, Some(1));
        agree(&mut prover, &parried, Color::White, within(2), expected);
        // Counters past chess's limit: the same wins, with no limit named.
        for counter in [0, 99, 100, 250] {
            let late = at(&format!("6k1/5ppp/8/8/8/8/5PPP/6K1[R] w - - {counter} 150"));
            agree(&mut prover, &late, Color::White, within(1), Some(1));
            prover.clear();
            let (result, _) = search(&mut prover, &late, Color::White, within(1), false);
            assert!(result["limit"].is_null(), "{result}");
            let two = at(&format!("7k/8/5K2/8/8/8/8/Q7[] w - - {counter} 150"));
            assert_eq!(fewest(&two, Color::White, 3), Some(2));
            agree(&mut prover, &two, Color::White, Limits::default(), Some(2));
        }
    });
}

/// Threads that search Crazyhouse together win and refute what one does.
#[test]
fn crazyhouse_threads_prove_and_refute_what_one_does() {
    let mut random = Random(0x7C7C_9D9D_2A2A_5B5B);
    let roots: Vec<Crazyhouse> = (0..12)
        .map(|index| {
            let (pieces, hands) = HANDS[index % HANDS.len()];
            scattered_hands(&mut random, pieces, hands)
        })
        .collect();
    for threads in [1, 2, 4] {
        let mut prover = crazyhouse(threads);
        for root in &roots {
            for attacker in Color::ALL {
                let expected = fewest(root, attacker, 2);
                agree(&mut prover, root, attacker, within(2), expected);
            }
        }
    }
}

/// Longer Crazyhouse wins with few pieces, which the baseline still reaches:
/// found within a limit of three moves exactly where it finds them.
#[test]
fn crazyhouse_agrees_with_the_baseline_on_longer_wins() {
    let mut random = Random(0x6978_0F1E_2D3C_4B5A);
    let mut prover = crazyhouse(1);
    let mut longer = 0;
    for (pieces, hands) in [
        ("KQk", "[]"),
        ("KRk", "[R]"),
        ("Kk", "[QR]"),
        ("KQkr", "[]"),
        ("KRkp", "[N]"),
        ("KQk", "[n]"),
    ] {
        for _ in 0..10 {
            let root = scattered_hands(&mut random, pieces, hands);
            for attacker in Color::ALL {
                let expected = fewest(&root, attacker, 3);
                agree(&mut prover, &root, attacker, within(3), expected);
                longer += u32::from(expected == Some(3));
            }
        }
    }
    assert!(longer >= 3, "{longer}");
}

/// King and queen against a bare king, and king and rook with a second rook
/// in hand: won from wherever the game is not over at once, in more moves
/// than the baseline reaches, by proofs the checker accepts, though a taken
/// piece comes back and no 50-move rule ends a line.
#[test]
fn crazyhouse_mates_a_bare_king_without_a_limit() {
    on_a_deep_stack(|| {
        let mut random = Random(0x9ABC_DEF1_1234_5678);
        let mut prover = crazyhouse(1);
        let mut longest = 0;
        for (pieces, hands) in [("KQk", "[]"), ("KRk", "[R]")] {
            for _ in 0..12 {
                let root = scattered_hands(&mut random, pieces, hands);
                // Black to move may take a piece left hanging, and then has
                // it in hand.
                if root.turn() == Color::Black && root.legal_moves().iter().any(|m| m.is_capture())
                {
                    continue;
                }
                prover.clear();
                let limits = Limits {
                    nodes: Some(2_000_000),
                    ..Limits::default()
                };
                let (result, proof) = search(&mut prover, &root, Color::White, limits, false);
                if result.get("over").is_some() {
                    continue;
                }
                assert_eq!(result["found"], true, "{}: {result}", fen(&root));
                let moves = result["mate"].as_u64().unwrap() as u32;
                check(&proof.unwrap(), &root, Color::White, moves);
                longest = longest.max(moves);
            }
        }
        assert!(longest > 4, "{longest}");
    });
}

/// A legal Antichess position of these pieces on random squares, either
/// side to move, at one of these 50-move counters.
fn scattered_antichess(random: &mut Random, pieces: &str, counters: &[u32]) -> Antichess {
    let counter = counters[random.below(counters.len())];
    let pos: Antichess = scattered_with(random, pieces, "", |_| String::new());
    let text = fen(&pos).replace(" 0 1", &format!(" {counter} 60"));
    parse_fen(&text).unwrap()
}

/// Material for Antichess: few pieces, kings among them as any other piece,
/// pawns that promote and that block each other, and bishops and pawns
/// alone, which Lichess may draw.
const GIVEAWAYS: [&str; 20] = [
    "Rn", "Qp", "Nb", "Kk", "RNp", "Qrn", "BPb", "KPp", "NNq", "RBkp", "QPnp", "PPpp", "Brb",
    "KQkr", "NPnp", "RRbn", "BPbp", "BBPbp", "Pp", "QNbpp",
];

/// Antichess's search on provari's own board is its search on shakmaty's,
/// node for node: with few pieces, kings among them, at counters up to the
/// 50-move rule's last, and along games from whole boards.
#[test]
fn antichess_searches_node_for_node_as_on_shakmatys_board() {
    on_a_deep_stack(|| {
        let mut random = Random(0x0A27_1C4E_55B0_A2D1);
        let mut pair = Pair::<PlainAntichess, AntichessOnShakmaty>::new();
        for pieces in GIVEAWAYS {
            for _ in 0..10 {
                let root = scattered_antichess(&mut random, pieces, &[0, 0, 0, 96, 98, 99]);
                for attacker in Color::ALL {
                    for most in [Some(1), Some(3), Some(6), None] {
                        pair.same(&root, attacker, most, 500);
                    }
                }
            }
        }
        pair.same_along_games(&mut random, &WHOLE_BOARDS);
        pair.same_along_games(
            &mut random,
            &[
                "8/1P4P1/8/2k5/5K2/8/1p4p1/8 w - - 0 1",
                "8/2p2p2/8/1P1PP1P1/1p1pp1p1/8/2P2P2/8 w - - 0 1",
            ],
        );
        let Pair {
            searches,
            won,
            stopped,
            ..
        } = pair;
        assert!(
            searches > 1_600 && won > 100 && stopped > 100,
            "{searches} {won} {stopped}"
        );
    });
}

/// Antichess on chess's board: the search under a limit finds exactly the
/// wins the baseline does, for either side as the attacker and whoever is to
/// move, wins of no move among them, where every reply of the defender loses
/// at once; shortens each to the baseline's length; and writes a proof of
/// that length that the checker accepts.
#[test]
fn antichess_agrees_with_the_baseline_on_scattered_pieces() {
    let mut random = Random(0x6A09_E667_F3BC_C909);
    let mut prover = antichess(1);
    let mut wins = [0; 5];
    for pieces in GIVEAWAYS {
        for _ in 0..25 {
            let root = scattered_antichess(&mut random, pieces, &[0, 0, 0, 96, 98, 99]);
            for attacker in Color::ALL {
                let expected = fewest(&root, attacker, 4);
                for most in 0..=4 {
                    let within_most = expected.filter(|&moves| moves <= most);
                    agree(&mut prover, &root, attacker, within(most), within_most);
                }
                if let Some(moves) = expected {
                    wins[moves as usize] += 1;
                }
            }
        }
    }
    assert!(wins.iter().all(|&count| count >= 10), "{wins:?}");
}

/// The same on positions of games played at random from the start, where
/// captures are forced, pawns take en passant and promote, to a king too.
#[test]
fn antichess_agrees_with_the_baseline_on_random_games() {
    let mut random = Random(0xBB67_AE85_84CA_A73B);
    let mut prover = antichess(1);
    let (mut wins, mut kings) = (0, 0);
    for _ in 0..40 {
        let mut pos: Antichess =
            parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1").unwrap();
        for ply in 0..400 {
            let legal = pos.legal_moves();
            if legal.is_empty() {
                break;
            }
            kings += legal
                .iter()
                .filter(|m| m.promotion() == Some(shakmaty::Role::King))
                .count();
            if ply % 5 == 3 {
                for attacker in Color::ALL {
                    let expected = fewest(&pos, attacker, 2);
                    agree(&mut prover, &pos, attacker, within(2), expected);
                    wins += u32::from(expected.is_some());
                }
            }
            pos.play_unchecked(legal[random.below(legal.len())]);
        }
    }
    assert!(wins >= 20 && kings >= 20, "{wins} wins, {kings} kings");
}

/// Without a limit on its moves, where lines that repeat are cut, the
/// Antichess search wins what the baseline wins, by a proof the checker
/// accepts, and its shortened win is the baseline's.
#[test]
fn antichess_wins_without_a_limit_what_the_baseline_wins() {
    on_a_deep_stack(|| {
        let mut random = Random(0x3C6E_F372_FE94_F82B);
        let mut prover = antichess(1);
        let mut wins = 0;
        for pieces in GIVEAWAYS {
            for _ in 0..12 {
                let root = scattered_antichess(&mut random, pieces, &[0, 0, 97]);
                for attacker in Color::ALL {
                    let Some(moves) = fewest(&root, attacker, 4) else {
                        continue;
                    };
                    agree(&mut prover, &root, attacker, Limits::default(), Some(moves));
                    if moves > 0 {
                        prover.clear();
                        let (result, proof) =
                            search(&mut prover, &root, attacker, Limits::default(), false);
                        if result.get("over").is_some() {
                            continue;
                        }
                        let first = result["mate"].as_u64().unwrap() as u32;
                        assert!(first >= moves, "{}: {result}", fen(&root));
                        check(&proof.unwrap(), &root, attacker, first);
                        wins += 1;
                    }
                }
            }
        }
        assert!(wins >= 100, "{wins}");
    });
}

/// Antichess's rules where they part from chess's: the side to move wins
/// with no piece or no move left, even where the 50 moves have run out; a
/// reply that leaves the attacker nothing to move wins for it with no move
/// of its own left; and Lichess draws locked pawns with bishops on the two
/// shades, which no search wins.
#[test]
fn antichess_wins_with_nothing_left_to_move() {
    on_a_deep_stack(|| {
        let at = |text: &str| parse_fen::<Antichess>(text).unwrap();
        let mut prover = antichess(1);
        // No piece, and no move: both won by the side to move, at once.
        for (text, winner) in [
            ("8/8/8/8/8/8/8/k7 w - - 0 1", "white"),
            ("8/8/8/8/8/p7/P7/8 b - - 0 1", "black"),
            ("8/8/8/8/8/p7/P7/8 w - - 100 80", "white"),
        ] {
            let (result, proof) = search(&mut prover, &at(text), Color::White, within(3), false);
            assert_eq!(result["over"], "variant_loss", "{text}: {result}");
            assert_eq!(result["winner"], winner, "{text}: {result}");
            assert!(proof.is_none());
        }
        // Black must take White's last piece: White wins without a move, and
        // Black does not win at all.
        let forced = at("8/8/8/8/8/8/r7/R7 b - - 0 1");
        agree(&mut prover, &forced, Color::White, within(0), Some(0));
        agree(
            &mut prover,
            &forced,
            Color::White,
            Limits::default(),
            Some(0),
        );
        agree(&mut prover, &forced, Color::Black, Limits::default(), None);
        // White gives its rook away in one. At counter 98 that still wins,
        // as Black's capture comes at 99; at 99 Black's position is drawn
        // before the capture, and at 100 White's is.
        let give = at("8/8/8/8/8/8/1r6/R7 w - - 0 1");
        agree(&mut prover, &give, Color::White, within(1), Some(1));
        agree(&mut prover, &give, Color::White, within(0), None);
        let late = at("8/8/8/8/8/8/1r6/R7 w - - 98 80");
        assert_eq!(fewest(&late, Color::White, 3), Some(1));
        agree(&mut prover, &late, Color::White, Limits::default(), Some(1));
        let later = at("8/8/8/8/8/8/1r6/R7 w - - 99 80");
        assert_eq!(fewest(&later, Color::White, 3), None);
        agree(&mut prover, &later, Color::White, Limits::default(), None);
        let (result, _) = search(
            &mut prover,
            &at("8/8/8/8/8/8/1r6/R7 w - - 100 80"),
            Color::White,
            within(3),
            false,
        );
        assert_eq!(result["over"], "fifty_moves", "{result}");
        // Locked pawns and bishops on the two shades: drawn as it stands.
        let locked = at("8/8/5b2/4p3/4P3/3B4/8/8 w - - 0 1");
        let (result, _) = search(&mut prover, &locked, Color::White, within(3), false);
        assert_eq!(result["over"], "insufficient_material", "{result}");
        // With the bishops on one shade a capture can come, and the game
        // goes on.
        let open = at("8/8/4b3/4p3/4P3/3B4/8/8 w - - 0 1");
        let (result, _) = search(&mut prover, &open, Color::White, within(2), false);
        assert!(result.get("over").is_none(), "{result}");
    });
}

/// Threads that search Antichess together win and refute what one does.
#[test]
fn antichess_threads_prove_and_refute_what_one_does() {
    let mut random = Random(0xA54F_F53A_5F1D_36F1);
    let roots: Vec<Antichess> = (0..12)
        .map(|index| scattered_antichess(&mut random, ["Qrn", "RBkp", "NPnp"][index % 3], &[0]))
        .collect();
    for threads in [1, 2, 4] {
        let mut prover = antichess(threads);
        for root in &roots {
            for attacker in Color::ALL {
                let expected = fewest(root, attacker, 4);
                agree(&mut prover, root, attacker, within(4), expected);
            }
        }
    }
}

/// Atomic's pieces, scattered: either side to move.
fn scattered_atomic(random: &mut Random, pieces: &str) -> Atomic {
    scattered_with(random, pieces, "", |_| String::new())
}

/// Pieces that give Atomic wins by a king blown up and by mate, with pawns
/// that take and promote.
const BLASTS: [&str; 16] = [
    "KQk", "KRk", "KQkr", "KRRk", "KNkq", "KRBkr", "KQPkq", "KBNkp", "KPPkp", "KQNkrp", "Kqrk",
    "KQkqp", "KRNkbp", "KQRkpp", "KBBkn", "KQkbn",
];

/// What Atomic's own search (`dfpn::atomic`) answers where the layer's is
/// asked: whether the side to move wins within `most` moves.
fn atomics_own(root: &Atomic, most: u32) -> bool {
    use provari::clock::Instant;
    use provari::dfpn::{Dfpn, Guide};
    let deadline = Instant::now() + std::time::Duration::from_secs(3600);
    let mut search = Dfpn::new(root, None, Guide::None, deadline, (8, 8));
    search.set_most(most);
    search.solve(root).is_some()
}

/// Atomic on the layer wins under a limit exactly what the baseline wins,
/// by a king blown up or by mate, for either side as the attacker; shortens
/// each win to the baseline's length; writes a proof of that length that the
/// checker accepts; and for the side to move answers as Atomic's own search
/// does.
#[test]
fn atomic_agrees_with_the_baseline_on_scattered_pieces() {
    let mut random = Random(0x510E_527F_ADE6_82D1);
    let mut prover = atomic(1);
    let mut wins = [0; 4];
    for pieces in BLASTS {
        for _ in 0..10 {
            let root = scattered_atomic(&mut random, pieces);
            for attacker in Color::ALL {
                let expected = fewest(&root, attacker, 3);
                for most in 1..=3 {
                    let within_most = expected.filter(|&moves| moves <= most);
                    agree(&mut prover, &root, attacker, within(most), within_most);
                    if attacker == root.turn() {
                        assert_eq!(
                            atomics_own(&root, most),
                            within_most.is_some(),
                            "{} within {most}",
                            fen(&root)
                        );
                    }
                }
                if let Some(moves) = expected {
                    wins[moves as usize] += 1;
                }
            }
        }
    }
    assert!(wins[1..].iter().all(|&count| count >= 5), "{wins:?}");
}

/// The same on positions of games played at random from the start, with
/// castling, en passant, promotions and the blasts that end most of them.
#[test]
fn atomic_agrees_with_the_baseline_on_random_games() {
    let mut random = Random(0x1F83_D9AB_FB41_BD6B);
    let mut prover = atomic(1);
    let mut wins = 0;
    for start in [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1",
    ] {
        for _ in 0..6 {
            let mut pos: Atomic = parse_fen(start).unwrap();
            for ply in 0..80 {
                let legal = listed(&pos);
                if legal.is_empty() {
                    break;
                }
                if ply % 5 == 3 {
                    for attacker in Color::ALL {
                        let expected = fewest(&pos, attacker, 2);
                        agree(&mut prover, &pos, attacker, within(2), expected);
                        if attacker == pos.turn() {
                            assert_eq!(atomics_own(&pos, 2), expected.is_some(), "{}", fen(&pos));
                        }
                        wins += u32::from(expected.is_some());
                    }
                }
                pos.play_unchecked(legal[random.below(legal.len())]);
            }
        }
    }
    assert!(wins >= 10, "{wins}");
}

/// Without a limit on its moves, where lines that repeat are cut, Atomic on
/// the layer wins what the baseline wins, by a proof the checker accepts,
/// and its shortened win is the baseline's.
#[test]
fn atomic_wins_without_a_limit_what_the_baseline_wins() {
    on_a_deep_stack(|| {
        let mut random = Random(0x5BE0_CD19_137E_2179);
        let mut prover = atomic(1);
        let mut wins = 0;
        for pieces in [
            "KQk", "KRk", "KQkr", "KRRk", "KQPkq", "Kqrk", "KQkqp", "KRNkbp",
        ] {
            for _ in 0..15 {
                let root = scattered_atomic(&mut random, pieces);
                for attacker in Color::ALL {
                    let Some(moves) = fewest(&root, attacker, 3) else {
                        continue;
                    };
                    agree(&mut prover, &root, attacker, Limits::default(), Some(moves));
                    wins += u32::from(moves > 0);
                }
            }
        }
        assert!(wins >= 20, "{wins}");
    });
}

/// Threads that search Atomic on the layer together win and refute what one
/// does.
#[test]
fn atomic_threads_prove_and_refute_what_one_does() {
    let mut random = Random(0xCBBB_9D5D_C105_9ED8);
    let roots: Vec<Atomic> = (0..12)
        .map(|index| scattered_atomic(&mut random, ["KQkr", "KRBkr", "KQNkrp"][index % 3]))
        .collect();
    for threads in [1, 2, 4] {
        let mut prover = atomic(threads);
        for root in &roots {
            for attacker in Color::ALL {
                let expected = fewest(root, attacker, 3);
                agree(&mut prover, root, attacker, within(3), expected);
            }
        }
    }
}

/// `provari eval --variant antichess` prints varifish's Antichess network's
/// evaluations, and with the `antichess` feature Fairy-Stockfish's too.
#[test]
fn eval_reads_antichess_networks() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let dir = std::env::temp_dir().join(format!("provari-eval-antichess-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let varifish = dir.join("varifish.nnue");
    std::fs::write(
        &varifish,
        provari::antichess::network::testing::sample_network(),
    )
    .unwrap();

    let eval = |network: &std::path::Path, fens: &[&str]| -> Vec<i32> {
        let mut child = Command::new(env!("CARGO_BIN_EXE_provari"))
            .args(["eval", "--variant", "antichess"])
            .arg(network)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("provari eval starts");
        {
            let mut input = child.stdin.take().expect("stdin");
            for fen in fens {
                writeln!(input, "{fen}\n").expect("writes FEN");
            }
        }
        let output = child.wait_with_output().expect("provari eval finishes");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout)
            .expect("UTF-8")
            .lines()
            .map(|line| line.parse().expect("an integer evaluation"))
            .collect()
    };

    let fens = [
        "rnbqkbnr/pppppppp/8/8/P7/8/1PPPPPPP/RNBQKBNR b - - 0 1",
        "rnbk4/6p1/p7/3p4/8/4B3/2P1PK2/5B2 w - - 4 21",
        "6K1/8/8/8/8/3k4/8/5n2 w - - 22 15",
    ];
    assert_eq!(eval(&varifish, &fens), vec![-1839, 1122, 1362]);

    #[cfg(feature = "antichess")]
    {
        let fairy = dir.join("fairy.nnue");
        std::fs::write(&fairy, provari::antichess::nnue::testing::random_network(5)).unwrap();
        let guide = provari::antichess::aid::Guide::load(&fairy).unwrap();
        let expected: Vec<i32> = fens
            .iter()
            .map(|fen| {
                let pos: shakmaty::variant::Antichess = provari::chess::parse_fen(fen).unwrap();
                guide.evaluate(&pos)
            })
            .collect();
        assert_eq!(eval(&fairy, &fens), expected);
    }

    std::fs::remove_dir_all(&dir).unwrap();
}

/// Verify the reported bound against the independent reader with real tables.
fn check_tablebase_bound(
    run: &dyn Fn(&[&str]) -> Value,
    dir: &std::path::Path,
    tables: &str,
    game: &str,
    fen: &str,
    most: u32,
) {
    let path = dir.join("last-reply.pvr");
    let file = path.to_str().unwrap();
    let result = run(&[
        "prove",
        fen,
        "--variant",
        game,
        "--attacker",
        "white",
        "--most",
        &most.to_string(),
        "--guide",
        "hand",
        "--nodes",
        "500",
        "--memory",
        "8",
        "--json",
        "--tablebases",
        tables,
        "--tablebase-wins",
        "--proofs",
        file,
    ]);
    assert_eq!(result["mate"], most, "{fen} {result}");
    let checked = run(&["check", file, "--tablebases", tables]);
    assert_eq!(checked["valid"], true, "{checked}");
    assert_eq!(checked["moves"], most, "{checked}");
}

/// Real Atomic Syzygy (WDL + optional DTZ) end-to-end soundness test:
/// default mate mode (`"tablebases": 0`, checks without tables),
/// `--tablebase-wins` (`"tablebases": N`, checks with tables and `null`
/// without), `provari line`, `provari refine` preserving `"tablebases": 0`,
/// `provari uci` (`TablebaseWins` false/true + `go mate`), and high 50-move
/// counters checked against exhaustive search.
/// Run with:
/// `PROVARI_TABLEBASES=DIR cargo test --release --test chess_search -- --ignored atomic_tablebases_cli_and_high_counter_soundness`
#[test]
#[ignore = "needs the tablebases"]
fn atomic_tablebases_cli_and_high_counter_soundness() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let tb = std::env::var("PROVARI_TABLEBASES").expect("PROVARI_TABLEBASES");
    let dir = std::env::temp_dir().join(format!("provari-atomic-tb-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let run_json = |args: &[&str]| -> serde_json::Value {
        let out = Command::new(env!("CARGO_BIN_EXE_provari"))
            .args(args)
            .output()
            .expect("provari runs");
        assert!(
            out.status.success(),
            "args={args:?}\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).expect("valid JSON")
    };

    let header_of = |path: &std::path::Path| -> serde_json::Value {
        let bytes = std::fs::read(path).unwrap();
        let end = bytes.iter().position(|&b| b == b'\n').unwrap();
        serde_json::from_slice(&bytes[..end]).unwrap()
    };

    // Qf7 leaves Black only a6 and a5, both reaching a tablebase win.
    for (fen, most) in [
        ("7k/p7/8/8/8/8/5Q2/K7 w - - 1 1", 1),
        ("7k/p4Q2/8/8/8/8/8/K7 b - - 2 1", 0),
        ("7k/8/p7/8/8/8/5Q2/K7 w - - 0 1", 0),
    ] {
        check_tablebase_bound(&run_json, &dir, &tb, "atomic", fen, most);
    }

    // 1. Default mate mode vs --tablebase-wins on 4p and 5p Atomic roots.
    for (name, fen, expected_tb_pieces) in [
        ("kqqvk", "4k3/8/8/8/8/8/2QQ4/4K3 w - - 0 1", 4u64),
        ("krbvk", "4k3/8/8/8/8/8/2R5/3BK3 w - - 0 1", 4u64),
        ("kqpvk", "k7/1n6/8/8/8/8/6P1/K2Q4 w - - 0 1", 5u64),
    ] {
        let mate_pvr = dir.join(format!("{name}-mate.pvr"));
        let res = run_json(&[
            "prove",
            fen,
            "--json",
            "--guide",
            "hand",
            "--seconds",
            "5",
            "--tablebases",
            &tb,
            "--proofs",
            mate_pvr.to_str().unwrap(),
        ]);
        assert_eq!(res["found"], true, "{name}: {res}");
        assert!(res["mate"].as_u64().unwrap() >= 1, "{name}: {res}");
        assert_eq!(header_of(&mate_pvr)["tablebases"], 0, "{name}");
        let chk = run_json(&["check", mate_pvr.to_str().unwrap()]);
        assert_eq!(chk["valid"], true, "{name}: {chk}");

        // Refining a mate proof with --tablebases (without --tablebase-wins)
        // must keep header.tablebases == 0.
        let refined = dir.join(format!("{name}-refined.pvr"));
        run_json(&[
            "refine",
            mate_pvr.to_str().unwrap(),
            "--out",
            refined.to_str().unwrap(),
            "--nodes",
            "5000",
            "--guide",
            "hand",
            "--tablebases",
            &tb,
        ]);
        assert_eq!(header_of(&refined)["tablebases"], 0, "{name} refined");
        let chk_ref = run_json(&["check", refined.to_str().unwrap()]);
        assert_eq!(chk_ref["valid"], true, "{name} refined: {chk_ref}");

        let tb_pvr = dir.join(format!("{name}-tb.pvr"));
        let res_tb = run_json(&[
            "prove",
            fen,
            "--json",
            "--guide",
            "hand",
            "--seconds",
            "5",
            "--tablebases",
            &tb,
            "--tablebase-wins",
            "--proofs",
            tb_pvr.to_str().unwrap(),
        ]);
        assert_eq!(res_tb["found"], true, "{name} tb: {res_tb}");
        assert_eq!(res_tb["mate"], 0, "{name} tb: {res_tb}");
        assert_eq!(header_of(&tb_pvr)["tablebases"], expected_tb_pieces);
        let chk_tb = run_json(&["check", tb_pvr.to_str().unwrap(), "--tablebases", &tb]);
        assert_eq!(chk_tb["valid"], true, "{name} tb check: {chk_tb}");
        let chk_missing = Command::new(env!("CARGO_BIN_EXE_provari"))
            .args(["check", tb_pvr.to_str().unwrap()])
            .output()
            .unwrap();
        assert_eq!(chk_missing.status.code(), Some(1));
        let missing_json: serde_json::Value = serde_json::from_slice(&chk_missing.stdout).unwrap();
        assert!(missing_json["valid"].is_null(), "{missing_json}");
        let line_tb = run_json(&["line", tb_pvr.to_str().unwrap(), "--tablebases", &tb]);
        assert_eq!(line_tb["moves"], 0, "{line_tb}");
    }

    // 2. High 50-move counter soundness: DTZ 50-move refutation must match
    // exhaustive search across counters 0, 96, 98 and bounds 1..=3.
    let tables = provari::tablebase::Tablebase::open(std::path::Path::new(&tb)).unwrap();
    for base in [
        "4k3/8/8/8/8/8/2QQ4/4K3 w - -",
        "k7/1n6/8/8/8/8/6P1/K2Q4 w - -",
        "4k3/8/8/8/8/8/2R5/3BK3 w - -",
    ] {
        for counter in [0u32, 96, 98] {
            let root: Atomic = parse_fen(&format!("{base} {counter} 1")).unwrap();
            let expected = fewest(&root, Color::White, 3);
            for most in 1..=3 {
                let deadline = provari::clock::Instant::now() + std::time::Duration::from_secs(30);
                let mut search = provari::dfpn::Dfpn::new(
                    &root,
                    Some(&tables),
                    provari::dfpn::Guide::Hand,
                    deadline,
                    (8, 8),
                );
                search.set_most(most);
                let found = search.solve(&root);
                let want = expected.filter(|&m| m <= most);
                assert_eq!(
                    found.is_some(),
                    want.is_some(),
                    "{base} {counter} 1 within {most}: found={found:?} want={want:?}"
                );
            }
        }
    }

    // 3. UCI: TablebaseWins false (default) vs true vs go mate.
    let mut child = Command::new(env!("CARGO_BIN_EXE_provari"))
        .args(["uci", "--guide", "hand"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let mut stdin = child.stdin.take().unwrap();
        writeln!(stdin, "setoption name SyzygyPath value {tb}").unwrap();
        writeln!(stdin, "position fen 4k3/8/8/8/8/8/2QQ4/4K3 w - - 0 1").unwrap();
        writeln!(stdin, "go nodes 10000").unwrap();
        writeln!(stdin, "setoption name TablebaseWins value true").unwrap();
        writeln!(stdin, "go nodes 10000").unwrap();
        writeln!(stdin, "go mate 4 nodes 10000").unwrap();
        // A mate in two is available, but shortening finds a tablebase win in one.
        writeln!(stdin, "setoption name Shorten value true").unwrap();
        writeln!(stdin, "position fen 7k/p7/8/8/8/8/5Q2/K7 w - - 1 1").unwrap();
        writeln!(stdin, "go nodes 1000").unwrap();
        writeln!(stdin, "quit").unwrap();
    }
    let uci = child.wait_with_output().unwrap();
    assert!(uci.status.success());
    let text = String::from_utf8(uci.stdout).unwrap();
    let scores: Vec<&str> = text.lines().filter(|l| l.contains(" score ")).collect();
    let bests: Vec<&str> = text
        .lines()
        .filter(|l| l.starts_with("bestmove "))
        .collect();
    assert_eq!(bests.len(), 4, "{text}");
    assert_eq!(bests[3], "bestmove f2f7", "{text}");
    assert!(
        text.contains("within 1 move every line wins or reaches a tablebase win"),
        "{text}"
    );
    assert!(bests.iter().all(|&b| b != "bestmove 0000"), "{text}");
    assert!(scores[0].contains("score mate "), "{text}");
    assert!(scores[1].contains("score cp 19999"), "{text}");
    assert!(scores[2].contains("score mate "), "{text}");

    std::fs::remove_dir_all(&dir).unwrap();
}

/// Real standard chess Syzygy (`.rtbw` + `.rtbz`) soundness & DTZ playout test:
/// verifies `KBNvK` solves in mate mode (`"tablebases": 0`) via DTZ playout
/// and in `--tablebase-wins` mode (`"tablebases": 4`, `mate: 0`), drawn
/// endgames refute immediately, high 50-move counters agree with exhaustive
/// search, and UCI handles `SyzygyPath` before `UCI_Variant chess`.
/// Run with:
/// `PROVARI_CHESS_TABLEBASES=DIR cargo test --release --test chess_search -- --ignored chess_tablebases_soundness_and_dtz_playout`
#[test]
#[ignore = "needs the tablebases"]
fn chess_tablebases_soundness_and_dtz_playout() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let tb = std::env::var("PROVARI_CHESS_TABLEBASES").expect("PROVARI_CHESS_TABLEBASES");
    let dir = std::env::temp_dir().join(format!("provari-chess-tb-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let run_json = |args: &[&str]| -> serde_json::Value {
        let out = Command::new(env!("CARGO_BIN_EXE_provari"))
            .args(args)
            .output()
            .expect("provari runs");
        assert!(
            out.status.success(),
            "args={args:?}\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).expect("valid JSON")
    };

    let header_of = |path: &std::path::Path| -> serde_json::Value {
        let bytes = std::fs::read(path).unwrap();
        let end = bytes.iter().position(|&b| b == b'\n').unwrap();
        serde_json::from_slice(&bytes[..end]).unwrap()
    };

    // Rb7 forces a pawn move. DTZ must allow that last ply, even
    // starting at the defender with no attacker moves left.
    for (fen, most) in [
        ("1R3K1k/p7/8/8/8/8/8/8 w - - 1 1", 1),
        ("5K1k/pR6/8/8/8/8/8/8 b - - 2 1", 0),
    ] {
        check_tablebase_bound(&run_json, &dir, &tb, "chess", fen, most);
    }

    // 1. KBNvK (deep forced mate ~25-33 moves): default mate mode uses DTZ
    // playout to produce a self-contained proof (`tablebases: 0`);
    // `--tablebase-wins` settles at 0 moves (`tablebases: 4`).
    let kbnvk = "8/8/8/4k3/8/8/8/2K1BN2 w - - 0 1";
    let mate_pvr = dir.join("kbnvk-mate.pvr");
    let res = run_json(&[
        "prove",
        kbnvk,
        "--variant",
        "chess",
        "--json",
        "--guide",
        "none",
        "--seconds",
        "10",
        "--tablebases",
        &tb,
        "--proofs",
        mate_pvr.to_str().unwrap(),
    ]);
    assert_eq!(res["found"], true, "KBNvK mate: {res}");
    assert_eq!(header_of(&mate_pvr)["tablebases"], 0);
    let chk = run_json(&["check", mate_pvr.to_str().unwrap()]);
    assert_eq!(chk["valid"], true, "KBNvK check: {chk}");

    let tb_pvr = dir.join("kbnvk-tb.pvr");
    let res_tb = run_json(&[
        "prove",
        kbnvk,
        "--variant",
        "chess",
        "--json",
        "--guide",
        "none",
        "--seconds",
        "5",
        "--tablebases",
        &tb,
        "--tablebase-wins",
        "--proofs",
        tb_pvr.to_str().unwrap(),
    ]);
    assert_eq!(res_tb["found"], true, "KBNvK tb: {res_tb}");
    assert_eq!(res_tb["mate"], 0, "KBNvK tb: {res_tb}");
    assert_eq!(header_of(&tb_pvr)["tablebases"], 4);
    let chk_tb = run_json(&["check", tb_pvr.to_str().unwrap(), "--tablebases", &tb]);
    assert_eq!(chk_tb["valid"], true, "KBNvK tb check: {chk_tb}");
    let chk_missing = Command::new(env!("CARGO_BIN_EXE_provari"))
        .args(["check", tb_pvr.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(chk_missing.status.code(), Some(1));
    assert!(
        serde_json::from_slice::<serde_json::Value>(&chk_missing.stdout).unwrap()["valid"]
            .is_null()
    );

    // 2. Drawn 4-piece endgame (KRvKR) refutes immediately via WDL.
    let drawn = "4k3/8/8/8/8/8/7r/R3K3 w - - 0 1";
    let res_draw = run_json(&[
        "prove",
        drawn,
        "--variant",
        "chess",
        "--json",
        "--guide",
        "none",
        "--seconds",
        "5",
        "--tablebases",
        &tb,
    ]);
    assert_eq!(res_draw["found"], false, "{res_draw}");
    assert_eq!(res_draw["refuted"], true, "{res_draw}");

    // 3. UCI accepts SyzygyPath sent BEFORE UCI_Variant chess.
    let mut child = Command::new(env!("CARGO_BIN_EXE_provari"))
        .args(["uci", "--guide", "none"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let mut stdin = child.stdin.take().unwrap();
        writeln!(stdin, "setoption name SyzygyPath value {tb}").unwrap();
        writeln!(stdin, "setoption name UCI_Variant value chess").unwrap();
        writeln!(stdin, "position fen {kbnvk}").unwrap();
        writeln!(stdin, "go movetime 5000").unwrap();
        writeln!(stdin, "setoption name TablebaseWins value true").unwrap();
        writeln!(stdin, "go movetime 2000").unwrap();
        writeln!(stdin, "quit").unwrap();
    }
    let uci = child.wait_with_output().unwrap();
    assert!(uci.status.success());
    let text = String::from_utf8(uci.stdout).unwrap();
    let scores: Vec<&str> = text.lines().filter(|l| l.contains(" score ")).collect();
    let bests: Vec<&str> = text
        .lines()
        .filter(|l| l.starts_with("bestmove "))
        .collect();
    assert_eq!(bests.len(), 2, "{text}");
    assert!(bests.iter().all(|&b| b != "bestmove 0000"), "{text}");
    assert!(scores[0].contains("score mate "), "{text}");
    assert!(scores[1].contains("score cp 19999"), "{text}");

    std::fs::remove_dir_all(&dir).unwrap();
}

/// A synthetic single-value KRvK table, with the rook's side winning.
/// Each case reaches a real KRvK win, directly or on the defender's reply.
#[test]
fn chess_tablebase_wins_at_the_move_bound() {
    use std::process::Command;

    let dir = std::env::temp_dir().join(format!("provari-chess-bound-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(
        dir.join("KRvK.rtbw"),
        [
            0x71, 0xe8, 0x23, 0x5d, 1, 0, 0x66, 0xee, 0x44, 0, 0x80, 4, 0x80, 0, 0, 0,
        ],
    )
    .unwrap();
    let run = |args: &[&str]| -> Value {
        let output = Command::new(env!("CARGO_BIN_EXE_provari"))
            .current_dir(&dir)
            .args(args)
            .output()
            .unwrap();
        assert!(output.status.success(), "{args:?} {output:?}");
        serde_json::from_slice(&output.stdout).unwrap()
    };
    for game in ["chess", "chess960"] {
        for (fen, most) in [
            // Rxa2 neither checks nor moves a pawn. Only the child is covered.
            ("7k/8/8/8/8/8/n7/R3K3 w - - 1 1", 1),
            // Rg1 forces Kxh7. The reply costs no attacker move.
            ("4K2k/7N/8/8/8/8/8/1R6 w - - 1 1", 1),
            // The attacker can stop at the root without playing at all.
            ("7k/8/8/8/8/8/R7/4K3 w - - 0 1", 0),
            // No table here tells the root, so its proof has the move a8=R.
            ("8/P7/8/8/8/4k3/8/2K5 w - - 0 1", 1),
        ] {
            let bound = most.to_string();
            let args = [
                "prove",
                fen,
                "--variant",
                game,
                "--most",
                &bound,
                "--tablebases",
                ".",
                "--guide",
                "hand",
                "--nodes",
                "500",
                "--memory",
                "4",
                "--json",
            ];
            let exact = run(&args);
            assert_eq!(exact["refuted"], true, "{game} {fen} {exact}");
            let win = run(&[&args[..], &["--tablebase-wins", "--proofs", "win.pvr"]].concat());
            assert_eq!(win["mate"], most, "{game} {fen} {win}");
            let checked = run(&["check", "--tablebases", ".", "win.pvr"]);
            assert_eq!(checked["valid"], true, "{checked}");
            assert_eq!(checked["moves"], most, "{checked}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Qxd4+ reaches KQvKR, whose single-value table says that the queen wins.
/// Tables leave captures out, so the lookup itself must see that Rxd4 takes it.
#[test]
fn chess_tablebase_wins_mind_the_captures_in_reply() {
    use std::process::Command;

    let dir = std::env::temp_dir().join(format!("provari-chess-reply-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    for (name, pieces) in [("KRvK", [0x44, 0]), ("KQvKR", [0x55, 0xcc])] {
        let mut table = vec![0x71, 0xe8, 0x23, 0x5d, 1, 0, 0x66, 0xee];
        table.extend(pieces);
        table.extend([0x80, 4, 0x80, 0, 0, 0]);
        std::fs::write(dir.join(format!("{name}.rtbw")), table).unwrap();
    }
    for game in ["chess", "chess960"] {
        for (fen, wins) in [
            ("3r3k/8/8/8/3b4/8/8/1K1Q4 w - - 0 1", false),
            // The rook no longer guards the bishop.
            ("4r2k/8/8/8/3b4/8/8/1K1Q4 w - - 0 1", true),
        ] {
            let output = Command::new(env!("CARGO_BIN_EXE_provari"))
                .current_dir(&dir)
                .args(["prove", fen, "--variant", game, "--most", "1"])
                .args(["--tablebases", ".", "--tablebase-wins", "--guide", "hand"])
                .args(["--nodes", "500", "--memory", "4", "--json"])
                .output()
                .unwrap();
            assert!(output.status.success(), "{game} {fen} {output:?}");
            let found: Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(found["mate"] == 1, wins, "{game} {fen} {found}");
            assert_eq!(found["refuted"] == true, !wins, "{game} {fen} {found}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// With partial tables the proof needs a move. With complete coverage
/// even a compulsory capture can be settled at the root. The checker
/// replays each proof with just what it declares.
#[test]
fn antichess_partial_tables_do_not_end_proof_lines() {
    use std::process::Command;
    let dir = std::env::temp_dir().join(format!("provari-proof-limit-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    // A single-value KvB table. Other files only supply directory entries.
    std::fs::write(
        dir.join("KvB.stbw"),
        [
            0x7b, 0xf6, 0x93, 0x15, 1, 0, 0x66, 0xbb, 0x80, 4, 0x80, 4, 0, 0, 0, 0,
        ],
    )
    .unwrap();
    let run = |args: &[&str]| -> serde_json::Value {
        let output = Command::new(env!("CARGO_BIN_EXE_provari"))
            .current_dir(&dir)
            .args(args)
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        serde_json::from_slice(&output.stdout).unwrap()
    };
    let quiet = "5b2/8/8/6K1/8/8/8/8 b - - 0 1";
    // After Kxb2 Bxb2 White has no pieces. With full coverage the
    // compulsory captures can be resolved by probing the root itself.
    let capture = "8/8/8/8/8/2b5/1b6/1K6 w - - 0 1";
    for (file, pieces, fen, most) in [
        ("partial.pvr", 0, quiet, "1"),
        ("covered.pvr", 2, quiet, "0"),
        ("capture.pvr", 3, capture, "0"),
    ] {
        if pieces == 2 {
            for (i, left) in "KQRBNP".chars().enumerate() {
                for right in "KQRBNP".chars().skip(i) {
                    if (left, right) == ('K', 'B') {
                        continue;
                    }
                    let ext = if right == 'P' { "gtbw" } else { "stbw" };
                    std::fs::write(dir.join(format!("{left}v{right}.{ext}")), [0; 16]).unwrap();
                }
            }
        } else if pieces == 3 {
            for (i, first) in "KQRBNP".chars().enumerate() {
                for second in "KQRBNP".chars().skip(i) {
                    for other in "KQRBNP".chars() {
                        let name = format!("{first}{second}v{other}");
                        let ext = if name.contains('P') { "gtbw" } else { "stbw" };
                        std::fs::write(dir.join(format!("{name}.{ext}")), [0; 16]).unwrap();
                    }
                }
            }
        }
        let result = run(&[
            "prove",
            fen,
            "--variant",
            "antichess",
            "--most",
            most,
            "--nodes",
            "3000",
            "--memory",
            "4",
            "--guide",
            "hand",
            "--tablebases",
            ".",
            "--tablebase-wins",
            "--proofs",
            file,
            "--json",
        ]);
        assert_eq!(result["found"], true, "{result}");
        let proof = std::fs::read(dir.join(file)).unwrap();
        let header: serde_json::Value =
            serde_json::from_slice(proof.split(|&b| b == b'\n').next().unwrap()).unwrap();
        assert_eq!(header["tablebases"], pieces);
        let mut check = vec!["check", file];
        if pieces > 0 {
            check.extend(["--tablebases", "."]);
        }
        assert_eq!(run(&check)["valid"], true);
    }
    std::fs::remove_dir_all(dir).unwrap();
}
