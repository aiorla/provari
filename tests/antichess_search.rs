//! Exhaustive cross-checks of provari's Antichess search, proof writer,
//! rules, guidance, and (with `antichess-tablebases`) depth-to-win tables.

mod common;

use std::collections::{HashMap, HashSet};

use shakmaty::{Color, Position, variant::Antichess};

use provari::antichess::aid::Guide;
use provari::antichess::format::{self, Header, Step};
use provari::antichess::rules::{self, Status};
use provari::antichess::search::{Dfpn, Limits, Outcome, Stop};
#[cfg(feature = "antichess-tablebases")]
use provari::antichess::search::{Settled, settle};
#[cfg(feature = "antichess-tablebases")]
use provari::antichess::tablebases::{self, Entry, Tablebases, WHOLE_SET};
use provari::chess::exhaustive;

/// The tables the tests read, from `PROVARI_ANTICHESS_TABLEBASES`: tolius's
/// whole set, or the few that antichess-tb-sys's repository holds for its own
/// tests. Without it, the tests that need them pass without them.
#[cfg(feature = "antichess-tablebases")]
fn tables() -> Option<Tablebases> {
    let dir = std::path::PathBuf::from(std::env::var_os("PROVARI_ANTICHESS_TABLEBASES")?);
    Some(Tablebases::open(&dir).unwrap())
}

fn position(fen: &str) -> Antichess {
    rules::parse_fen(fen).unwrap()
}

/// A prover of White's wins, with a table and proofs of these megabytes.
fn prover(table_mb: usize, proofs_mb: usize) -> Dfpn {
    Dfpn::new(table_mb, proofs_mb)
}

/// The proof of `root` within `most` that the search left, written as
/// provari writes it (`.pvr`) and read back by Antichess's walk: its header
/// and the positions it proves.
fn proof(dfpn: &Dfpn, root: &Antichess, most: u32) -> (Header, Vec<Step>) {
    let written = provari::antichess::search::write(dfpn, root, most).unwrap();
    let (header, indices) = format::decode(&written.bytes).unwrap();
    assert_eq!(
        (&header.root, header.moves, header.positions),
        (
            &written.header.root,
            written.header.moves,
            written.header.positions
        )
    );
    let steps = format::steps(&header, &indices).unwrap();
    assert_eq!(steps.len() as u64, written.walked);
    (header, steps)
}

fn solve(dfpn: &mut Dfpn, pos: &Antichess, most: u32) -> Outcome {
    dfpn.solve(pos, most, Limits::default())
}

/// Walks a proof's steps from the root, independently of the search, and
/// returns the longest line in White moves. A White position met again at the
/// same counter with as many moves left ends its lines as before, so it is
/// walked once, and its lines checked for repeats then: a long win by the
/// tables has few positions but far too many lines to walk one by one.
fn verify(root: &Antichess, most: u32, steps: &[Step]) -> u32 {
    let mut by_position: HashMap<&str, Vec<&Step>> = HashMap::new();
    for step in steps {
        by_position.entry(step.fen.as_str()).or_default().push(step);
    }
    let mut line = HashSet::new();
    white(root, most, &by_position, &mut line, &mut HashMap::new())
}

fn white(
    pos: &Antichess,
    budget: u32,
    steps: &HashMap<&str, Vec<&Step>>,
    line: &mut HashSet<u64>,
    walked: &mut HashMap<(u64, u32, u32), u32>,
) -> u32 {
    let legal = pos.legal_moves();
    match rules::status(pos, &legal) {
        Status::WhiteWon => return 0,
        Status::Open => {}
        other => panic!("{other:?} in {}", rules::fen(pos)),
    }
    let counter = pos.halfmoves();
    let key = rules::key(pos);
    assert!(!line.contains(&key), "a line repeats {}", rules::fen(pos));
    if let Some(&longest) = walked.get(&(key, counter, budget)) {
        return longest;
    }
    let fen = rules::short_fen(pos);
    let step = steps
        .get(fen.as_str())
        .into_iter()
        .flatten()
        .filter(|step| step.counter >= counter && step.length <= budget)
        .min_by_key(|step| step.length)
        .unwrap_or_else(|| panic!("no step for {fen} within {budget}"));
    line.insert(key);
    let m = rules::parse_uci(pos, &step.m).unwrap();
    let mut after = pos.clone();
    after.play_unchecked(m);
    let replies = after.legal_moves();
    assert_eq!(rules::status(&after, &replies), Status::Open);
    let mut longest = 0;
    for &reply in &replies {
        let mut next = after.clone();
        next.play_unchecked(reply);
        longest = longest.max(1 + white(&next, step.length - 1, steps, line, walked));
    }
    line.remove(&key);
    assert!(longest <= step.length);
    walked.insert((key, counter, budget), longest);
    longest
}

/// Proof steps name positions as python-chess keys them.
#[test]
fn short_fens_match_python_chess_keys() {
    let start = position("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    let after = |moves: &[&str]| {
        let mut pos = start.clone();
        for text in moves {
            let m = rules::parse_uci(&pos, text).unwrap();
            pos.play_unchecked(m);
        }
        rules::short_fen(&pos)
    };
    let named = [
        (&[][..], "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - -"),
        (
            &["e2e4"],
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b - -",
        ),
        (
            &["e2e4", "d7d5"],
            "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w - -",
        ),
        (
            &["e2e4", "h7h6", "e4e5", "d7d5"],
            "rnbqkbnr/ppp1ppp1/7p/3pP3/8/8/PPPP1PPP/RNBQKBNR w - d6",
        ),
    ];
    for (moves, fen) in named {
        assert_eq!(after(moves), fen);
    }
}

#[test]
fn a_position_already_won_needs_no_move() {
    let mut dfpn = prover(1, 1);
    let won = position("8/8/8/8/8/8/8/k7 w - - 0 1");
    assert_eq!(solve(&mut dfpn, &won, 3), Outcome::Won { need: 0 });
    let stalemated = position("8/8/8/8/8/p7/P7/8 w - - 0 1");
    assert_eq!(solve(&mut dfpn, &stalemated, 0), Outcome::Won { need: 0 });
}

#[test]
fn giving_away_the_last_piece_wins_in_one() {
    let mut dfpn = prover(1, 1);
    let root = position("7r/8/8/8/8/8/8/R7 w - - 0 1");
    assert_eq!(solve(&mut dfpn, &root, 0), Outcome::NotWithin);
    assert_eq!(solve(&mut dfpn, &root, 3), Outcome::Won { need: 1 });
    let (header, steps) = proof(&dfpn, &root, 3);
    assert_eq!((header.moves, header.positions), (1, 1));
    assert_eq!(steps.len(), 1);
    assert!(["a1a8", "a1h1"].contains(&steps[0].m.as_str()));
    assert_eq!(verify(&root, 3, &steps), 1);
}

#[test]
fn the_fifty_move_rule_draws_at_a_hundred() {
    let mut dfpn = prover(1, 1);
    // The proof found at a low counter holds up to 98, and no higher.
    let early = position("7r/8/8/8/8/8/8/R7 w - - 0 50");
    assert_eq!(solve(&mut dfpn, &early, 3), Outcome::Won { need: 1 });
    let (header, steps) = proof(&dfpn, &early, 3);
    assert_eq!(header.root, "7r/8/8/8/8/8/8/R7 w - - 98 50");
    assert_eq!(steps[0].counter, 98);
    let last_chance = position("7r/8/8/8/8/8/8/R7 w - - 98 50");
    assert_eq!(solve(&mut dfpn, &last_chance, 3), Outcome::Won { need: 1 });
    let too_late = position("7r/8/8/8/8/8/8/R7 w - - 99 50");
    assert_eq!(solve(&mut dfpn, &too_late, 3), Outcome::NotWithin);
    assert_eq!(exhaustive::fewest(&too_late, Color::White, 3), None);
}

/// Lichess's insufficient material, which leaves the side to move unable
/// ever to capture.
#[test]
fn insufficient_material_is_lichess_rule() {
    let cases = [
        // Bishops alone, on opposite colors or not.
        ("8/8/8/8/8/8/b7/B7 w - - 0 1", true),
        ("8/8/8/8/8/8/1b6/B7 w - - 0 1", false),
        // Pawns stuck behind pawns on their own bishops' color.
        ("8/7b/8/5p2/5P2/1p6/1P6/B7 b - - 0 1", true),
        ("8/7b/8/5p2/8/1p3P2/1P6/B7 w - - 0 1", false),
        ("2b5/8/4p3/3pP3/3P4/8/8/2B5 w - - 0 1", true),
        // The same, but White can take en passant.
        ("2b5/8/4p3/3pP3/3P4/8/8/2B5 w - d6 0 1", false),
        // Pawns on the other side's bishops' color, bishops on one color, or
        // another piece.
        ("8/7b/8/2p5/2P5/8/8/B7 b - - 0 1", false),
        ("8/7b/8/5p2/5P2/1p6/1P6/1B6 b - - 0 1", false),
        ("8/7b/8/5p2/5P2/1p6/1P6/BN6 b - - 0 1", false),
    ];
    for (fen, drawn) in cases {
        assert_eq!(rules::insufficient_material(&position(fen)), drawn, "{fen}");
    }
}

/// White's only move, 1. f4, leaves Lichess's insufficient material, a draw
/// before White, left without a move, would win.
#[test]
fn stuck_pawns_and_opposite_bishops_draw() {
    let root = position("8/7b/8/5p2/8/1p3P2/1P6/B7 w - - 0 1");
    let mut after = root.clone();
    after.play_unchecked(rules::parse_uci(&root, "f3f4").unwrap());
    assert_eq!(
        rules::status(&after, &after.legal_moves()),
        Status::Insufficient
    );
    let mut dfpn = prover(1, 1);
    assert_eq!(solve(&mut dfpn, &root, 3), Outcome::NotWithin);
    assert_eq!(exhaustive::fewest(&root, Color::White, 3), None);
}

/// A small random number generator, so that the tests need no crate.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Random legal positions with White to move, up to `most_pieces` a side,
/// and 50-move counters from `counters`.
fn random_positions(
    seed: u64,
    count: usize,
    most_pieces: u64,
    counters: std::ops::RangeInclusive<u64>,
) -> Vec<Antichess> {
    let mut random = Random(seed);
    let mut positions = Vec::new();
    while positions.len() < count {
        let mut board = [None; 64];
        for color in [Color::White, Color::Black] {
            for _ in 0..1 + random.below(most_pieces) {
                let square = random.below(64) as usize;
                let rank = square / 8;
                let role = "pnbrqk".as_bytes()[random.below(6) as usize] as char;
                if role == 'p' && (rank == 0 || rank == 7) {
                    continue;
                }
                board[square] = Some(match color {
                    Color::White => role.to_ascii_uppercase(),
                    Color::Black => role,
                });
            }
        }
        let counter = counters.start() + random.below(counters.end() - counters.start() + 1);
        if let Ok(pos) = rules::parse_fen(&fen(&board, counter)) {
            positions.push(pos);
        }
    }
    positions
}

/// The FEN of a board of pieces by square, a1 first, with White to move at
/// 50-move counter `counter`.
fn fen(board: &[Option<char>; 64], counter: u64) -> String {
    let mut fen = String::new();
    for rank in (0..8).rev() {
        let mut empty = 0;
        for file in 0..8 {
            match board[rank * 8 + file] {
                Some(piece) => {
                    if empty > 0 {
                        fen.push_str(&empty.to_string());
                        empty = 0;
                    }
                    fen.push(piece);
                }
                None => empty += 1,
            }
        }
        if empty > 0 {
            fen.push_str(&empty.to_string());
        }
        if rank > 0 {
            fen.push('/');
        }
    }
    fen.push_str(&format!(" w - - {counter} 60"));
    fen
}

/// Random positions with White to move of the pieces one of `sides` gives,
/// White's in capitals, each on its own square, pawns off the back ranks.
#[cfg(feature = "antichess-tablebases")]
fn random_material(
    seed: u64,
    count: usize,
    sides: &[&str],
    counters: std::ops::RangeInclusive<u64>,
) -> Vec<Antichess> {
    let mut random = Random(seed);
    let mut positions = Vec::new();
    while positions.len() < count {
        let mut board = [None; 64];
        for piece in sides[random.below(sides.len() as u64) as usize].chars() {
            loop {
                let square = random.below(64) as usize;
                let rank = square / 8;
                if board[square].is_none()
                    && !(piece.eq_ignore_ascii_case(&'p') && (rank == 0 || rank == 7))
                {
                    board[square] = Some(piece);
                    break;
                }
            }
        }
        let counter = counters.start() + random.below(counters.end() - counters.start() + 1);
        if let Ok(pos) = rules::parse_fen(&fen(&board, counter)) {
            positions.push(pos);
        }
    }
    positions
}

/// Checks the search against exhaustive search on random positions, and
/// every proof it finds; returns the wins found.
fn cross_check(positions: &[Antichess], most: u32) -> usize {
    cross_check_with(&mut prover(4, 12), positions, most)
}

fn cross_check_with(dfpn: &mut Dfpn, positions: &[Antichess], most: u32) -> usize {
    let mut won = 0;
    for (index, root) in positions.iter().enumerate() {
        let fewest = exhaustive::fewest(root, Color::White, most);
        for most in 0..=most {
            // Alternate between a fresh search and one that keeps what
            // earlier positions taught it.
            if index % 2 == 0 {
                dfpn.clear();
            }
            let outcome = solve(dfpn, root, most);
            match fewest {
                Some(fewest) if fewest <= most => {
                    let Outcome::Won { need } = outcome else {
                        panic!(
                            "{} wins in {fewest}, not found within {most}",
                            rules::fen(root)
                        );
                    };
                    assert!(fewest <= need && need <= most, "{}", rules::fen(root));
                    let (header, steps) = proof(dfpn, root, most);
                    let longest = verify(root, most, &steps);
                    assert!(fewest <= longest && longest <= header.moves);
                    assert!(header.moves <= need, "{}", rules::fen(root));
                    won += 1;
                }
                _ => assert_eq!(outcome, Outcome::NotWithin, "{}", rules::fen(root)),
            }
        }
    }
    won
}

#[test]
fn agrees_with_exhaustive_search_and_its_proofs_check() {
    let positions = random_positions(0x5eed_1234_abcd_0001, 300, 3, 0..=0);
    let won = cross_check(&positions, 4);
    assert!(won > 300, "only {won} wins: the positions test little");
}

#[test]
fn agrees_with_exhaustive_search_near_the_fifty_move_limit() {
    let positions = random_positions(0x0dd_ba11_c0ff_ee00, 300, 3, 94..=99);
    let won = cross_check(&positions, 4);
    assert!(won > 200, "only {won} wins: the positions test little");
}

#[test]
fn agrees_with_exhaustive_search_on_longer_wins() {
    let positions = random_positions(0x1234_5678_9abc_def1, 300, 2, 0..=99);
    let won = cross_check(&positions, 5);
    assert!(won > 300, "only {won} wins: the positions test little");
}

#[test]
fn agrees_with_exhaustive_search_with_more_pieces() {
    let positions = random_positions(0xfeed_f00d_dead_beef, 200, 4, 0..=0);
    let won = cross_check(&positions, 3);
    assert!(won > 100, "only {won} wins: the positions test little");
}

/// Antichess's own driver and the prover every game on chess's board has
/// (`chess::search::Prover`) run one search: White's wins under a limit come
/// out node for node the same through both without a network or tables, the
/// same outcome after the same nodes, with the same proofs kept, whether a
/// search starts afresh or carries over what the last ones learned.
#[test]
fn both_drivers_search_node_for_node() {
    both_drivers_search_alike(false, |_, _| {});
}

/// The same with a network to guide both: one of random weights, which
/// steers a search as far from the unguided order as any, guiding from the
/// last move on the small positions and from `GUIDE_FROM` on whole boards.
#[test]
fn both_drivers_search_node_for_node_with_a_network() {
    both_drivers_search_alike(true, |own, common| {
        let network: &'static _ = Box::leak(Box::new(Guide::Fairy(
            provari::antichess::nnue::testing::random(5),
        )));
        own.set_network(network);
        common.aid().set_network(network);
    });
}

/// The same with a trained network guiding both, varifish's or
/// Fairy-Stockfish's, where the tests are given it
/// (`PROVARI_ANTICHESS_NETWORK`).
#[test]
fn both_drivers_search_node_for_node_with_the_network() {
    let Some(path) = std::env::var_os("PROVARI_ANTICHESS_NETWORK") else {
        return;
    };
    let network = Guide::load(std::path::Path::new(&path));
    let network: &'static _ = Box::leak(Box::new(network.expect("the network loads")));
    both_drivers_search_alike(true, |own, common| {
        own.set_network(network);
        common.aid().set_network(network);
    });
}

/// The same with tolius's tables settling both, where the tests have the
/// whole set: the tables settle the same positions in both.
#[cfg(feature = "antichess-tablebases")]
#[test]
fn both_drivers_search_node_for_node_with_tablebases() {
    let Some(tables) = tables().filter(|tables| tables.count >= WHOLE_SET) else {
        return;
    };
    both_drivers_search_alike(false, |own, common| {
        own.set_tablebases(tables);
        common.aid().set_tablebases(tables);
    });
}

/// The same position with the colours changed: the board turned over, the
/// other side to move.
#[cfg(feature = "antichess-tablebases")]
fn mirrored(pos: &Antichess) -> Antichess {
    let fen = rules::fen(pos);
    let fields: Vec<&str> = fen.split(' ').collect();
    let board: Vec<String> = fields[0]
        .split('/')
        .rev()
        .map(|rank| {
            rank.chars()
                .map(|piece| {
                    if piece.is_ascii_uppercase() {
                        piece.to_ascii_lowercase()
                    } else {
                        piece.to_ascii_uppercase()
                    }
                })
                .collect()
        })
        .collect();
    let turn = if fields[1] == "w" { "b" } else { "w" };
    assert_eq!((fields[2], fields[3]), ("-", "-"), "{fen}");
    position(&format!(
        "{} {turn} - - {} {}",
        board.join("/"),
        fields[4],
        fields[5]
    ))
}

/// On the layer the tables settle long wins at once for either side as the
/// attacker, within as many of its moves as their depth takes and no fewer,
/// and the proof it writes plays them out to the end of every line, valid
/// by the checker of its format, where they hold before the 50-move rule
/// could draw.
#[cfg(feature = "antichess-tablebases")]
#[test]
fn the_layers_proofs_play_the_tables_wins_out() {
    use common as layer;
    let Some(tables) = tables() else {
        return;
    };
    let mut on_layer = Layer::new((4, 12), 1).unwrap();
    on_layer.aid().set_tablebases(tables);
    let mut proven = 0;
    for root in tabled_positions(tables, 0x10e6_3a1e_0000_0002, 3000, 0..=0) {
        let Some(Entry::Win(plies)) = tables.probe(&root) else {
            continue;
        };
        if !(20..=100).contains(&plies) {
            continue;
        }
        let need = plies / 2;
        // Highest counter at which every line ends before the 50-move draw.
        let last = with_counter(&root, 100 - plies);
        for (root, most) in [(&root, need + 3), (&last, need)] {
            for (root, attacker) in [(root.clone(), Color::White), (mirrored(root), Color::Black)] {
                let at = rules::fen(&root);
                let within = |most| layer::Limits {
                    most: Some(most),
                    ..layer::Limits::default()
                };
                on_layer.clear();
                let before = on_layer.nodes;
                let outcome = on_layer.solve(&root, attacker, within(most));
                assert!(
                    matches!(outcome, layer::Outcome::Won { need: found } if found == need),
                    "{at}: {outcome:?}"
                );
                assert!(on_layer.nodes - before < 1000, "{at}");
                let written =
                    provari::chess::format::from_search(on_layer.search(), &root, need).unwrap();
                let line = provari::chess::check::check_proof("proof", &written.bytes, None);
                assert_eq!(line["valid"], true, "{at}: {line}");
                assert_eq!(line["moves"], need, "{at}");
                assert_eq!(line["attacker"], attacker.to_string(), "{at}");
                let outcome = on_layer.solve(&root, attacker, within(need - 1));
                assert!(
                    matches!(outcome, layer::Outcome::Refuted),
                    "{at}: {outcome:?}"
                );
            }
        }
        proven += 1;
        if proven == 20 {
            break;
        }
    }
    assert!(proven >= 5, "only {proven} long wins");
}

/// `provari bench --variant antichess` takes `--tablebases DIR` as
/// `provari serve --variant antichess` does: only the whole set, and
/// `--tablebase-memory` only with it. Each position ends after the same nodes
/// with the same answer through both, and `bench`'s proofs check: with the
/// whole set where the tests have it, as many positions settled from the
/// tables by both, and without it unaided. A game already over is the one
/// place the two answer apart: `serve` calls the side that has won found in no
/// moves, and `bench`, as for every game, says how the game ended and searches
/// nothing.
#[test]
fn both_commands_take_the_tables() {
    use std::fs::File;
    use std::process::Command;
    let dir = std::env::temp_dir().join(format!("provari-layer-tables-{}", std::process::id()));
    let empty = dir.join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    let provari = || Command::new(env!("CARGO_BIN_EXE_provari"));
    let start = "rnbqkbnr/ppp1pppp/3p4/8/8/4P3/PPPP1PPP/RNBQKBNR w - - 0 2";
    let base = [
        "--variant",
        "antichess",
        "--guide",
        "hand",
        "--nodes",
        "100",
    ];
    for given in [
        vec!["--tablebases", empty.to_str().unwrap()],
        vec!["--tablebase-memory", "16"],
    ] {
        let output = provari()
            .args(["prove", start])
            .args(base)
            .args(&given)
            .output()
            .unwrap();
        // What a command cannot open is an error before any search, as for
        // every game.
        let printed = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success() && printed.contains("tablebases"),
            "{given:?}: {output:?}"
        );
    }
    #[cfg(feature = "antichess-tablebases")]
    let set = std::env::var_os("PROVARI_ANTICHESS_TABLEBASES")
        .filter(|_| tables().is_some_and(|tables| tables.count >= WHOLE_SET));
    #[cfg(not(feature = "antichess-tablebases"))]
    let set: Option<std::ffi::OsString> = None;
    let roots = random_positions(0x7ab1_e5c0_0000_0005, 60, 3, 0..=0);
    let positions = dir.join("positions.jsonl");
    let lines: Vec<String> = roots
        .iter()
        .enumerate()
        .map(|(id, pos)| {
            format!(
                r#"{{"id":"p{id:02}","fen":"{}","most":8}}"#,
                rules::fen(pos)
            )
        })
        .collect();
    std::fs::write(&positions, lines.join("\n")).unwrap();
    let run_bench = || -> Vec<serde_json::Value> {
        let out = dir.join("bench.jsonl");
        let mut command = provari();
        command.arg("bench").arg(&positions);
        command.args([
            "--variant",
            "antichess",
            "--guide",
            "hand",
            "--nodes",
            "20000",
        ]);
        command.args(["--memory", "64", "--out"]).arg(&out);
        if let Some(set) = &set {
            command.arg("--tablebases").arg(set);
        }
        command.arg("--proofs").arg(dir.join("proofs"));
        let output = command.output().unwrap();
        assert!(output.status.success(), "{output:?}");
        let results = std::fs::read_to_string(&out).unwrap();
        let mut results: Vec<serde_json::Value> = results
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        results.sort_by_key(|result| result["id"].as_str().unwrap().to_owned());
        for result in &results {
            assert!(result.get("error").is_none(), "{result}");
        }
        results
    };
    let run_serve = || -> Vec<serde_json::Value> {
        let mut command = provari();
        command.args(["serve", "--variant", "antichess", "--nodes", "20000"]);
        command.args(["--memory", "64"]);
        if let Some(set) = &set {
            command.arg("--tablebases").arg(set);
        }
        command.stdin(File::open(&positions).unwrap());
        let output = command.output().unwrap();
        assert!(output.status.success(), "{output:?}");
        let results = String::from_utf8(output.stdout).unwrap();
        let mut results: Vec<serde_json::Value> = results
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        results.sort_by_key(|result| result["id"].as_str().unwrap().to_owned());
        for result in &results {
            assert!(result.get("error").is_none(), "{result}");
        }
        results
    };
    let own = run_serve();
    let common = run_bench();
    assert_eq!((own.len(), common.len()), (roots.len(), roots.len()));
    let (mut won, mut over, mut written, mut hits) = (0, 0, 0, 0);
    for ((root, own), common) in roots.iter().zip(&own).zip(&common) {
        let found = own["found"].as_bool().unwrap();
        won += usize::from(found);
        hits += own["tablebase_hits"].as_u64().unwrap_or(0);
        assert_eq!(own["tablebase_hits"].is_u64(), set.is_some(), "{own}");
        if common.get("over").is_some() {
            // Over at the root: no search by either, and `serve` finds it for
            // the side to move exactly when that side has won.
            over += 1;
            let winner = common["winner"].as_str();
            let mover = root.turn().to_string();
            assert_eq!(found, winner == Some(mover.as_str()), "{own} {common}");
            if found {
                assert_eq!(own["need"], 0, "{own}");
            }
            assert_eq!(common["found"], false, "{common}");
            assert_eq!(
                (own["nodes"].as_u64(), common["nodes"].as_u64()),
                (Some(0), Some(0))
            );
            continue;
        }
        for same in ["found", "nodes", "tablebase_hits"] {
            assert_eq!(common[same], own[same], "{same}: {own} {common}");
        }
        if found {
            written += 1;
            assert_eq!(common["mate"], own["need"], "{own} {common}");
        }
    }
    assert!(won >= 10 && over >= 1, "{won} wins, {over} over");
    if set.is_some() {
        assert!(hits > 100, "{hits} hits");
    }
    let proofs: Vec<_> = std::fs::read_dir(dir.join("proofs"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    assert_eq!(proofs.len(), written);
    let output = provari()
        .args(["check", "--variant", "antichess"])
        .args(&proofs)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `provari bench --variant antichess --network FILE` is guided as
/// `provari serve --variant antichess --network FILE` is: with the same
/// network, one of random weights, each position ends after the same nodes
/// with the same answer, and not after the unguided search's.
#[test]
fn both_commands_take_a_network() {
    use std::fs::File;
    use std::process::Command;
    let dir = std::env::temp_dir().join(format!("provari-layer-network-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let network = dir.join("random.nnue");
    std::fs::write(
        &network,
        provari::antichess::nnue::testing::random_network(5),
    )
    .unwrap();
    let positions = dir.join("positions.jsonl");
    let start = "rnbqkbnr/ppp1pppp/3p4/8/8/4P3/PPPP1PPP/RNBQKBNR w - - 0 2";
    let lines: Vec<String> = [13, 14]
        .iter()
        .map(|most| format!(r#"{{"id":"d6-{most}","fen":"{start}","most":{most}}}"#))
        .collect();
    std::fs::write(&positions, lines.join("\n")).unwrap();
    let parse_results = |text: &str| -> Vec<(bool, u64)> {
        let mut results: Vec<serde_json::Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        results.sort_by_key(|result| result["id"].as_str().unwrap().to_owned());
        results
            .iter()
            .map(|result| {
                assert!(result.get("error").is_none(), "{result}");
                (
                    result["found"].as_bool().unwrap(),
                    result["nodes"].as_u64().unwrap(),
                )
            })
            .collect()
    };
    let run_bench = |guided: bool| -> Vec<(bool, u64)> {
        let out = dir.join(format!("bench-{guided}.jsonl"));
        let mut command = Command::new(env!("CARGO_BIN_EXE_provari"));
        command.arg("bench").arg(&positions);
        command.args(["--variant", "antichess", "--nodes", "600000"]);
        command.args(["--memory", "64", "--out"]).arg(&out);
        if guided {
            command.arg("--network").arg(&network);
        } else {
            command.args(["--guide", "hand"]);
        }
        let output = command.output().unwrap();
        assert!(output.status.success(), "{output:?}");
        parse_results(&std::fs::read_to_string(&out).unwrap())
    };
    let run_serve = || -> Vec<(bool, u64)> {
        let mut command = Command::new(env!("CARGO_BIN_EXE_provari"));
        command.args(["serve", "--variant", "antichess", "--nodes", "600000"]);
        command
            .args(["--memory", "64", "--table", "32", "--network"])
            .arg(&network);
        command.stdin(File::open(&positions).unwrap());
        let output = command.output().unwrap();
        assert!(output.status.success(), "{output:?}");
        parse_results(&String::from_utf8(output.stdout).unwrap())
    };
    let own = run_serve();
    let common = run_bench(true);
    assert_eq!(common, own);
    // The longer search ends within its nodes, and the shorter one's nodes
    // run out in both.
    assert!(own[1].0 && own[1].1 < 600_000, "{own:?}");
    assert_ne!(common, run_bench(false));
    std::fs::remove_dir_all(&dir).unwrap();
}

type Layer = common::Prover<provari::variant::Antichess>;

/// Antichess's own driver and the common prover, each given the same by
/// `equip`, held against each other search by search, the network guiding
/// them or not.
fn both_drivers_search_alike(guided: bool, equip: impl Fn(&mut Dfpn, &mut Layer)) {
    use common as layer;
    let mut own = prover(4, 12);
    let mut common = Layer::new((4, 12), 1).unwrap();
    equip(&mut own, &mut common);
    let tabled = own.tablebases().is_some();
    let mut compare = |root: &Antichess, most: u32, nodes: Option<u64>, fresh: bool, from: u32| {
        if guided {
            own.set_guide_from(from);
            common.aid().set_guide_from(from);
        }
        if fresh {
            own.clear();
            common.clear();
        }
        let limits = Limits {
            nodes,
            ..Limits::default()
        };
        let old = own.solve(root, most, limits);
        let limits = layer::Limits {
            most: Some(most),
            nodes,
            ..layer::Limits::default()
        };
        let new = match common.solve(root, Color::White, limits) {
            layer::Outcome::Won { need } => Outcome::Won { need },
            layer::Outcome::Refuted => Outcome::NotWithin,
            layer::Outcome::Unknown(layer::Stop::Nodes) => Outcome::Unknown(Stop::Nodes),
            other => panic!("{other:?}"),
        };
        let at = format!("{} within {most}", rules::fen(root));
        assert_eq!(new, old, "{at}");
        assert_eq!(common.nodes, own.nodes, "{at}");
        assert_eq!(common.proofs_len(), own.proofs_len(), "{at}");
        assert_eq!(common.aid().hits, own.tablebase_hits(), "{at}");
        assert_eq!(common.aid().by_pieces, own.by_pieces, "{at}");
        // The common proof is valid by the checker of its format, and as
        // long as the one Antichess's own search writes.
        if let Outcome::Won { need } = old {
            let theirs = provari::antichess::search::write(&own, root, most).unwrap();
            let ours = provari::chess::format::from_search(common.search(), root, need).unwrap();
            let line = provari::chess::check::check_proof("proof", &ours.bytes, None);
            assert_eq!(line["valid"], true, "{at}: {line}");
            assert_eq!(line["moves"], theirs.header.moves, "{at}");
        }
        (matches!(old, Outcome::Won { .. }), own.nodes)
    };
    let mut won = 0;
    for (seed, count, pieces, counters, most) in [
        (0x5eed_1234_abcd_0001, 300, 3, 0..=0, 4),
        (0x0dd_ba11_c0ff_ee00, 300, 3, 94..=99, 4),
        (0x1234_5678_9abc_def1, 300, 2, 0..=99, 5),
        (0xfeed_f00d_dead_beef, 200, 4, 0..=0, 3),
    ] {
        let positions = random_positions(seed, count, pieces, counters);
        for (index, root) in positions.iter().enumerate() {
            for most in 0..=most {
                won += usize::from(compare(root, most, None, index % 2 == 0, 1).0);
            }
        }
    }
    assert!(won > 900, "only {won} wins: the positions test little");
    // Whole boards, each search stopped at its nodes: the replies to 1. e3
    // and to 1. b3 after a few moves more, played by a seed.
    let (mut first, mut last) = (None, 0);
    let mut random = Random(0x0b5e_55ed_0a11_d00d);
    for opening in ["e2e3", "b2b3", "g2g3"] {
        for game in 0..6 {
            let mut pos = position("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1");
            pos.play_unchecked(rules::parse_uci(&pos, opening).unwrap());
            // An odd number of plies more, so that White is to move.
            for _ in 0..1 + 2 * game {
                let legal = pos.legal_moves();
                pos.play_unchecked(legal[random.below(legal.len() as u64) as usize]);
            }
            for most in [6, 14, 30] {
                let from = provari::antichess::aid::GUIDE_FROM;
                last = compare(&pos, most, Some(60_000), game % 2 == 0, from).1;
                first.get_or_insert(last);
            }
        }
    }
    let searched = last - first.unwrap();
    assert!(searched > 1_000_000, "{searched}");
    assert!(!tabled || own.tablebase_hits() > 1000);
}

/// A network's guidance changes the search's order, never its answers: a
/// network of random weights steers it as far from the unguided order as any.
#[test]
fn agrees_with_exhaustive_search_when_guided() {
    let mut dfpn = prover(4, 12);
    dfpn.set_network(Box::leak(Box::new(Guide::Fairy(
        provari::antichess::nnue::testing::random(3),
    ))));
    dfpn.set_guide_from(1);
    let positions = random_positions(0x9a1d_ed5e_a7c4_0002, 200, 4, 0..=99);
    let won = cross_check_with(&mut dfpn, &positions, 4);
    assert!(won > 200, "only {won} wins: the positions test little");
}

/// A depth to win settles a position by the White moves left and the 50-move
/// counter.
#[cfg(feature = "antichess-tablebases")]
#[test]
fn tablebase_entries_settle_by_moves_left_and_counter() {
    let proven = |need, limit| Some(Settled::Won { need, limit });
    let refuted = Some(Settled::Refuted);
    // White, to move, wins in ten plies, five White moves, and the game ends
    // by the 50-move rule's draw at counter 90 or below.
    assert_eq!(settle(Entry::Win(10), Color::White, 0, 5), proven(5, 90));
    assert_eq!(settle(Entry::Win(10), Color::White, 90, 9), proven(5, 90));
    assert_eq!(settle(Entry::Win(10), Color::White, 91, 9), None);
    assert_eq!(settle(Entry::Win(10), Color::White, 91, 4), refuted);
    // Black, to move, loses in nine: four White moves after its reply.
    assert_eq!(settle(Entry::Loss(9), Color::Black, 91, 4), proven(4, 91));
    assert_eq!(settle(Entry::Loss(9), Color::Black, 0, 3), refuted);
    assert_eq!(settle(Entry::Loss(1), Color::Black, 99, 0), proven(0, 99));
    // Draws, and wins for Black, are no wins for White at any counter.
    for (entry, turn) in [
        (Entry::Draw, Color::White),
        (Entry::Draw, Color::Black),
        (Entry::Loss(4), Color::White),
        (Entry::Win(3), Color::Black),
    ] {
        assert_eq!(settle(entry, turn, 0, 50), refuted);
    }
    // Beyond 100 plies, a depth shows only that every win takes more.
    assert_eq!(settle(Entry::Win(148), Color::White, 0, 50), refuted);
    assert_eq!(settle(Entry::Win(148), Color::White, 0, 51), None);
    assert_eq!(settle(Entry::Loss(161), Color::Black, 0, 49), refuted);
    assert_eq!(settle(Entry::Loss(161), Color::Black, 0, 50), None);
}

/// The positions to check the tables on: with tolius's whole set, random
/// ones of two to four pieces; with the few of antichess-tb-sys's repository,
/// a king against a rook, either side with either, which they hold with every
/// position their lines reach, as each capture ends the game.
#[cfg(feature = "antichess-tablebases")]
fn tabled_positions(
    tables: Tablebases,
    seed: u64,
    count: usize,
    counters: std::ops::RangeInclusive<u64>,
) -> Vec<Antichess> {
    if tables.count >= WHOLE_SET {
        random_positions(seed, count, 2, counters)
    } else {
        random_material(seed, count, &["Kr", "Rk"], counters)
    }
}

/// Settling positions from tolius's tables changes no answer, and every
/// proof found still checks, at every counter.
#[cfg(feature = "antichess-tablebases")]
#[test]
fn agrees_with_exhaustive_search_with_tablebases() {
    let Some(tables) = tables() else {
        return;
    };
    let mut dfpn = prover(4, 12);
    dfpn.set_tablebases(tables);
    let positions = tabled_positions(tables, 0x7ab1_e5e7_0000_0001, 300, 0..=99);
    let won = cross_check_with(&mut dfpn, &positions, 4);
    assert!(won > 200, "only {won} wins: the positions test little");
    assert!(dfpn.tablebase_hits() > 1000, "{}", dfpn.tablebase_hits());
}

/// Bishops and pawns, where Lichess's insufficient material may draw what
/// the tables play on: settling from them still changes no answer.
#[cfg(feature = "antichess-tablebases")]
#[test]
fn agrees_with_exhaustive_search_on_bishops_and_pawns_with_tablebases() {
    let Some(tables) = tables() else {
        return;
    };
    if tables.count < WHOLE_SET {
        return;
    }
    let mut dfpn = prover(4, 12);
    dfpn.set_tablebases(tables);
    let sides = ["BPbp", "BPpp", "PPbp", "PPpp", "BPb", "Bbp", "BBbp", "BPbb"];
    let positions = random_material(0xb15b_0b0b_0000_0003, 300, &sides, 0..=99);
    let won = cross_check_with(&mut dfpn, &positions, 4);
    assert!(won > 50, "only {won} wins: the positions test little");
    assert!(dfpn.tablebase_hits() > 1000, "{}", dfpn.tablebase_hits());
}

/// The whole set answers every position of two to four pieces whose game
/// goes on, but those that may get stuck, with a depth a game can reach:
/// misread, the code a 12-bit table gives a draw looks like a win in 2013
/// plies, and a table the reader cannot read is dropped for good.
#[cfg(feature = "antichess-tablebases")]
#[test]
fn tablebases_answer_every_position_with_a_depth() {
    let Some(tables) = tables() else {
        return;
    };
    if tables.count < WHOLE_SET {
        return;
    }
    let (mut draws, mut decided) = (0, 0);
    for pos in random_positions(0xd7a3_5e70_0000_0004, 20_000, 2, 0..=0) {
        // Black has won once White took its last piece, so no game comes to
        // White's move with Black bare, and no table holds a lone piece.
        if rules::status(&pos, &pos.legal_moves()) != Status::Open
            || pos.them().is_empty()
            || tablebases::may_get_stuck(pos.board())
        {
            continue;
        }
        match tables.probe(&pos) {
            // The longest wins of four pieces take a few hundred plies.
            Some(Entry::Win(plies) | Entry::Loss(plies)) => {
                assert!(plies <= 1000, "{plies} plies in {}", rules::fen(&pos));
                decided += 1;
            }
            Some(Entry::Draw) => draws += 1,
            None => panic!("no answer for {}", rules::fen(&pos)),
        }
    }
    assert!(
        draws > 1000 && decided > 1000,
        "{draws} draws, {decided} decided"
    );
}

/// The tables settle long wins at once, within as many White moves as their
/// depth takes and no fewer, and a proof plays them out to the end of every
/// line, where they hold before the 50-move rule could draw.
#[cfg(feature = "antichess-tablebases")]
#[test]
fn tablebases_prove_long_wins() {
    let Some(tables) = tables() else {
        return;
    };
    let mut dfpn = prover(4, 12);
    dfpn.set_tablebases(tables);
    let mut proven = 0;
    for root in tabled_positions(tables, 0x10e6_3a1e_0000_0002, 3000, 0..=0) {
        let Some(Entry::Win(plies)) = tables.probe(&root) else {
            continue;
        };
        if !(20..=100).contains(&plies) {
            continue;
        }
        let need = plies / 2;
        // Highest counter at which every line ends before the 50-move draw.
        let last = with_counter(&root, 100 - plies);
        for (root, most) in [(&root, need + 3), (&last, need)] {
            dfpn.clear();
            let before = dfpn.nodes;
            assert_eq!(
                solve(&mut dfpn, root, most),
                Outcome::Won { need },
                "{}",
                rules::fen(root)
            );
            assert!(dfpn.nodes - before < 1000, "{} nodes", dfpn.nodes - before);
            let (header, steps) = proof(&dfpn, root, most);
            assert_eq!(header.moves, need);
            assert_eq!(verify(root, need, &steps), need, "{}", rules::fen(root));
            assert_eq!(solve(&mut dfpn, root, need - 1), Outcome::NotWithin);
        }
        proven += 1;
        if proven == 20 {
            break;
        }
    }
    assert!(proven >= 5, "only {proven} long wins");
}

#[test]
fn stops_at_its_node_budget() {
    let mut dfpn = prover(1, 2);
    let start =
        rules::parse_fen("rnbqkbnr/pppppppp/8/8/8/4P3/PPPP1PPP/RNBQKBNR b - - 0 1").unwrap();
    let mut root = start.clone();
    root.play_unchecked(rules::parse_uci(&start, "b7b5").unwrap());
    let limits = Limits {
        nodes: Some(500),
        deadline: None,
    };
    assert_eq!(dfpn.solve(&root, 20, limits), Outcome::Unknown(Stop::Nodes));
    assert!(dfpn.nodes <= 510);
}

/// The same position with another 50-move counter.
fn with_counter(pos: &Antichess, counter: u32) -> Antichess {
    let fen = rules::fen(pos);
    let mut fields: Vec<&str> = fen.split(' ').collect();
    let counter = counter.to_string();
    fields[4] = &counter;
    position(&fields.join(" "))
}

/// Settles positions at several counters with one search, in both orders, so
/// that what it learns at one counter must hold, or be ignored, at another.
#[test]
fn what_one_counter_teaches_holds_at_others() {
    let counters = [99, 98, 97, 95, 93, 90, 0];
    let mut differing = 0;
    for (order, seed) in [(0, 0xabad_cafe_0000_0001u64), (1, 0x5ca1_ab1e_0000_0002)] {
        let mut dfpn = prover(4, 12);
        for root in random_positions(seed, 200, 3, 0..=0) {
            let mut results = Vec::new();
            let mut ordered = counters.to_vec();
            if order == 1 {
                ordered.reverse();
            }
            for counter in ordered {
                let pos = with_counter(&root, counter);
                let fewest = exhaustive::fewest(&pos, Color::White, 4);
                let outcome = solve(&mut dfpn, &pos, 4);
                match fewest {
                    Some(fewest) => {
                        let Outcome::Won { need } = outcome else {
                            panic!("{} wins in {fewest}, not found", rules::fen(&pos));
                        };
                        assert!(fewest <= need, "{}", rules::fen(&pos));
                        let (_, steps) = proof(&dfpn, &pos, 4);
                        verify(&pos, 4, &steps);
                    }
                    None => assert_eq!(outcome, Outcome::NotWithin, "{}", rules::fen(&pos)),
                }
                results.push(fewest);
            }
            if results.iter().any(|result| *result != results[0]) {
                differing += 1;
            }
        }
    }
    assert!(
        differing > 20,
        "only {differing} positions depend on the counter"
    );
}

/// A position a proof proves at a counter is proven at any lower one, with
/// the steps after it in the same proof, as the format's walk takes it when
/// it skips a position proven before. Settled first at high counters, the
/// positions keep proofs that hold at different counters, and those read
/// back at a low one still hold.
#[test]
fn every_step_holds_at_its_counter_and_below() {
    let mut dfpn = prover(4, 12);
    let mut checked = 0;
    for root in random_positions(0x5afe_11a1_7000_0003, 300, 3, 0..=0) {
        for counter in [99, 97, 93] {
            solve(&mut dfpn, &with_counter(&root, counter), 4);
        }
        let Outcome::Won { .. } = solve(&mut dfpn, &root, 4) else {
            continue;
        };
        let (_, steps) = proof(&dfpn, &root, 4);
        for step in &steps {
            for counter in 0..=step.counter {
                let pos = position(&format!("{} {counter} 60", step.fen));
                verify(&pos, step.length, &steps);
            }
            checked += 1;
        }
    }
    assert!(checked > 300, "only {checked} steps checked");
}

/// Along random games, from the initial position and from random ones, the
/// counted moves are the listed ones.
#[test]
fn counted_moves_match_shakmatys() {
    let mut random = Random(11);
    let mut starts = vec![Antichess::default(); 300];
    starts.extend(random_positions(12, 1000, 8, 0..=0));
    let (mut positions, mut en_passant, mut promoting) = (0, 0, 0);
    for start in starts {
        let mut pos = start;
        for _ in 0..300 {
            let legal = pos.legal_moves();
            assert_eq!(
                rules::count_moves(&pos),
                legal.len(),
                "{}",
                rules::fen(&pos)
            );
            positions += 1;
            en_passant += usize::from(legal.iter().any(|m| m.is_en_passant()));
            promoting += usize::from(legal.iter().any(|m| m.is_promotion()));
            if legal.is_empty() || pos.us().is_empty() {
                break;
            }
            pos.play_unchecked(legal[random.below(legal.len() as u64) as usize]);
        }
    }
    assert!(positions > 20_000, "{positions}");
    assert!(
        en_passant > 10 && promoting > 100,
        "{en_passant} {promoting}"
    );
}

/// The bitboard Antichess proof writer (`from_search_antichess`) produces
/// bit-for-bit identical `.pvr` bytes to the generic `shakmaty` walk
/// (`from_search_with_tables`), including promotions, en passant, and 50-move
/// counters.
#[test]
fn bitboard_antichess_writer_matches_shakmaty_writer_byte_for_byte() {
    use provari::chess::format::{from_search_antichess, from_search_with_tables};
    use provari::dfpn::Dfpn as GenericDfpn;
    use provari::variant;

    let mut checked = 0;
    for root in random_positions(0xba5e_f00d_1234_5678, 120, 3, 0..=99) {
        let mut search =
            GenericDfpn::<variant::Antichess>::for_rules(Color::White, (4, 8), 1).unwrap();
        search.set_bound(Some(4));
        let Some(length) = search.solve(&root) else {
            continue;
        };
        let slow = from_search_with_tables(&search, &root, length, None).unwrap();
        let fast = from_search_antichess(&search, &root, length, None).unwrap();
        assert_eq!(fast.header, slow.header, "{}", rules::fen(&root));
        assert_eq!(fast.walked, slow.walked, "{}", rules::fen(&root));
        assert_eq!(fast.bytes, slow.bytes, "{}", rules::fen(&root));
        checked += 1;
    }
    assert!(checked > 25, "only {checked} proofs cross-checked");
}
