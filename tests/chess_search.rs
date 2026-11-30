//! Cross-checks of provari's search and proofs of chess, of Three-check, of
//! Crazyhouse and of Antichess on chess's board, and of Atomic on the layer
//! they share: against the exhaustive baseline for what it finds, and against
//! the checker, which shares no code with it, for what it writes.

use serde_json::{Value, json};
use shakmaty::variant::{Antichess, Atomic, Crazyhouse, ThreeCheck};
use shakmaty::{Chess, Color, FromSetup, Position};

use provari::chess::check::check_proof;
use provari::chess::exhaustive::fewest;
use provari::chess::format::{Written, from_search};
use provari::chess::search::{Limits, Outcome, Prover, Stop, over};
use provari::chess::{Game, LAST_COUNTER, Rules, counter, fen, key, parse_fen, parse_fen_as};
use provari::variant;

fn position(text: &str) -> Chess {
    parse_fen(text).unwrap()
}

fn prover(threads: usize) -> Prover {
    Prover::new((8, 8), threads).unwrap()
}

fn three_check(threads: usize) -> Prover<variant::ThreeCheck> {
    Prover::new((8, 8), threads).unwrap()
}

fn crazyhouse(threads: usize) -> Prover<variant::Crazyhouse> {
    Prover::new((8, 8), threads).unwrap()
}

fn antichess(threads: usize) -> Prover<variant::AntichessLayer> {
    Prover::new((8, 8), threads).unwrap()
}

fn atomic(threads: usize) -> Prover<variant::AtomicLayer> {
    Prover::new((8, 8), threads).unwrap()
}

fn chess960(threads: usize) -> Prover<variant::Chess960> {
    Prover::new((8, 8), threads).unwrap()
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
fn search<R: Rules>(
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
            let proof = from_search(prover.search(), pos, length).unwrap();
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
fn agree<R: Rules>(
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
                let legal = pos.legal_moves();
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
                let legal = pos.legal_moves();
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

/// Standard chess searched on shakmaty's board, as it was before provari had
/// its own: what the search on its own board is held against.
enum OnShakmaty {}

impl Rules for OnShakmaty {
    type Pos = Chess;
    type Board = provari::chess::Board<Chess>;
    type Aid = ();
    const NAME: &'static str = "chess";
}

/// The same for Chess960.
enum Chess960OnShakmaty {}

impl Rules for Chess960OnShakmaty {
    type Pos = Chess;
    type Board = provari::chess::Board<Chess>;
    type Aid = ();
    const NAME: &'static str = "chess960";
    const CHESS960: bool = true;
}

/// The same for Three-check.
enum ThreeCheckOnShakmaty {}

impl Rules for ThreeCheckOnShakmaty {
    type Pos = ThreeCheck;
    type Board = provari::chess::Board<ThreeCheck>;
    type Aid = ();
    const NAME: &'static str = "3check";
}

/// The same for Crazyhouse.
enum CrazyhouseOnShakmaty {}

impl Rules for CrazyhouseOnShakmaty {
    type Pos = Crazyhouse;
    type Board = provari::chess::Board<Crazyhouse>;
    type Aid = ();
    const NAME: &'static str = "crazyhouse";
}

/// The same for Antichess.
enum AntichessOnShakmaty {}

impl Rules for AntichessOnShakmaty {
    type Pos = Antichess;
    type Board = provari::chess::Board<Antichess>;
    type Aid = ();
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
            own: Prover::new((4, 12), 1).unwrap(),
            theirs: Prover::new((4, 12), 1).unwrap(),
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
                    let legal = pos.legal_moves();
                    if legal.is_empty() {
                        break;
                    }
                    if ply % 9 == 4 {
                        self.same(&pos, Color::White, Some(2), 20_000);
                        self.same(&pos, Color::Black, Some(4), 20_000);
                        self.same(&pos, pos.turn(), None, 20_000);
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
        let mut pair = Pair::<variant::Chess, OnShakmaty>::new();
        for pieces in [
            "KQk", "KRk", "KQkr", "KRRk", "KRBkr", "KQPkq", "KBNk", "KPPkp", "KQNkrp", "Kqrk",
            "KNkqp", "KQRkp", "KRRkpp", "KQBkb", "KBBkn", "KPkp",
        ] {
            for _ in 0..12 {
                let root = scattered(&mut random, pieces);
                for attacker in Color::ALL {
                    for most in [Some(1), Some(3), Some(6), None] {
                        pair.same(&root, attacker, most, 3_000);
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
        let mut pair = Pair::<variant::Chess960, Chess960OnShakmaty>::new();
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
                        pair.same(&root, attacker, most, 3_000);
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
                        pair.same(&root, attacker, most, 3_000);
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
        for _ in 0..8 {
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
                let legal = pos.legal_moves();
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
                let legal = pos.legal_moves();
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
                prover.clear();
                let limits = Limits {
                    nodes: Some(2_000_000),
                    ..Limits::default()
                };
                let (result, proof) = search(&mut prover, &root, Color::White, limits, false);
                if result.get("over").is_some() {
                    continue;
                }
                // Black to move may take a piece left hanging, and then has
                // it in hand.
                if result["found"] != true {
                    assert_eq!(root.turn(), Color::Black, "{}: {result}", fen(&root));
                    continue;
                }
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
        let mut pair = Pair::<variant::AntichessLayer, AntichessOnShakmaty>::new();
        for pieces in GIVEAWAYS {
            for _ in 0..10 {
                let root = scattered_antichess(&mut random, pieces, &[0, 0, 0, 96, 98, 99]);
                for attacker in Color::ALL {
                    for most in [Some(1), Some(3), Some(6), None] {
                        pair.same(&root, attacker, most, 3_000);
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
        for _ in 0..20 {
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
        for _ in 0..12 {
            let mut pos: Atomic = parse_fen(start).unwrap();
            for ply in 0..80 {
                let legal = pos.legal_moves();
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
            for _ in 0..40 {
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
