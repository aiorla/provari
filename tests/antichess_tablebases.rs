//! Antichess's distance tables (`distances`), a few of them made here: each answer held against those of the positions a move later, by
//! shakmaty's rules, and the proofs of a search that uses them.

mod common;
#[path = "common/tables.rs"]
mod tables;

use std::io::Write;
use std::process::{Command, Output, Stdio};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use serde_json::Value;
use shakmaty::variant::Antichess;
use shakmaty::{Color, Position as _, Role};

use provari::antichess::{format, rules};
use provari::chess::check::check_proof;
use provari::chess::format::from_search;
use provari::chess::position::Anti;
use provari::dfpn::Dfpn;
use provari::distances::varibases::{Kind, Order, PART, counts, file_name};
use provari::distances::{Entry, Tablebases};
use provari::variant;

use tables::{
    Packed, Random, at_counter, by_moves, file, folder, natural, opened, quickest, wander,
    wandering,
};

static TABLES: LazyLock<Tablebases<Anti>> = LazyLock::new(opened);

impl Random {
    /// One of the endings that the tables hold.
    fn held(&mut self) -> &'static str {
        let names = TABLES.names();
        names.iter().nth(self.below(names.len())).unwrap()
    }

    /// So many pieces of any kinds, of which one side has `first`.
    fn any(&mut self, first: usize, pieces: usize) -> String {
        let mut piece = || Role::ALL[self.below(6)].upper_char();
        let mut ending: String = (0..pieces).map(|_| piece()).collect();
        ending.insert(first, 'v');
        ending
    }
}

/// Whether the side to move has a capture, and so has to make one.
fn takes(pos: &Antichess) -> bool {
    pos.legal_moves().iter().any(|m| m.is_capture())
}

#[test]
fn every_answer_follows_from_the_moves() {
    let mut random = Random(0x10e6_3a1e_0000_0001);
    let (mut decided, mut taking, mut untold) = (0, 0, 0);
    for i in 0..30_000 {
        // Of any other ending, they say what a capture leads to, up to a piece
        // more than they hold.
        let ending = match i % 3 {
            0 => random.held().to_owned(),
            1 => random.any(2, 3),
            _ => random.any(3, 4),
        };
        let pos = random.position(&ending);
        let capture = takes(&pos);
        let told = TABLES.probe(&pos);
        if capture || told.is_some() {
            assert_eq!(told, by_moves(*TABLES, &pos), "{}", rules::fen(&pos));
        }
        assert!(told.is_some() || i % 3 > 0, "{}", rules::fen(&pos));
        decided += usize::from(!matches!(told, None | Some(Entry::Draw)));
        taking += usize::from(capture && told.is_some());
        untold += usize::from(told.is_none());
    }
    assert!(
        decided > 10_000 && taking > 5000 && untold > 5000,
        "{decided} {taking} {untold}"
    );
    // As others have them: the tests of niklasf's antichess-tb-sys, and the
    // bishops that never meet, a draw by Lichess's rule.
    for (fen, entry) in [
        ("8/8/8/8/8/3k4/8/1R6 b - - 0 1", Entry::Loss(35)),
        ("8/8/8/8/8/P7/8/7k b - - 0 1", Entry::Loss(45)),
        ("8/8/8/8/8/8/b7/B7 w - - 0 1", Entry::Draw),
    ] {
        let told = TABLES.probe(&rules::parse_fen(fen).unwrap());
        assert_eq!(told, Some(entry), "{fen}");
    }
    assert_eq!(TABLES.whole(), 2);
}

/// A search settles what the tables hold at once, within as many moves as
/// they say and no fewer, and as far as the 50-move rule lets it. Its proof
/// plays their wins out, so that the checker needs none of them.
#[test]
fn a_search_ends_in_them_and_its_proof_does_not() {
    let search = |root: &Antichess, attacker, most, nodes| {
        let mut search = Dfpn::<variant::Antichess>::for_rules(attacker, (4, 12), 1).unwrap();
        search.aid().set_tablebases(*TABLES);
        search.set_bound(Some(most));
        search.set_limit(nodes);
        let length = search.solve(root);
        (search, length)
    };
    let written = |search: &Dfpn<variant::Antichess>, root: &Antichess, length| {
        let at = rules::fen(root);
        let written = from_search(search, root, length, None).unwrap();
        common::check_longest_line(search, root, length, &written);
        let line = check_proof("proof", &written.bytes, None);
        assert_eq!(line["valid"], true, "{at}: {line}");
        assert_eq!(line["attacker"], search.attacker().to_string(), "{at}");
        written.header.moves
    };
    let mut random = Random(0x10e6_3a1e_0000_0002);
    let mut long = 0;
    while long < 20 {
        let ending = random.held();
        let pos = random.position(ending);
        let Some(Entry::Win(plies @ 30..)) = TABLES.probe(&pos) else {
            continue;
        };
        let need = plies / 2;
        // The last at the highest counter at which every line ends in time.
        for root in [pos.clone(), at_counter::<Anti>(&pos, 100 - plies)] {
            let at = rules::fen(&root);
            let (found, length) = search(&root, pos.turn(), need, 100);
            assert_eq!(length, Some(need), "{at}");
            assert_eq!(written(&found, &root, need), need, "{at}");
            assert_eq!(search(&root, pos.turn(), need - 1, 100).1, None, "{at}");
            assert_eq!(search(&root, !pos.turn(), 100, 100).1, None, "{at}");
        }
        long += 1;
    }
    // Of a piece more than they hold, a win's lines end in them.
    let (mut reach, mut longest) = (0, 0);
    while reach < 30 {
        let ending = random.any(2, 4);
        let pos = random.position(&ending);
        let (found, length) = search(&pos, pos.turn(), 30, 2000);
        if let Some(length) = length {
            longest = longest.max(written(&found, &pos, length));
            reach += 1;
        }
    }
    assert!(longest > 15, "{longest}");
}

#[test]
fn a_proof_plays_the_quickest_win_in_time() {
    // With a pawn's move a slower win may be the one in time.
    quickest::<Anti>(*TABLES, &mut Random(0x10e6_3a1e_0000_0004), "RPvK", 4);
}

/// A win found around the 50-move rule, where the tables' shorter one comes too
/// late, does not stand in for that one at a lower counter: each win is within
/// its limit, and so shorter than the last.
#[test]
fn shortening_goes_on_from_a_win_around_the_fifty_moves() {
    for fen in [
        "8/4P3/8/4R3/8/5k2/8/8 w - - 68 1",
        "4r3/8/3K4/8/8/8/3p4/8 b - - 81 1",
    ] {
        let root = rules::parse_fen(fen).unwrap();
        let mut search = Dfpn::<variant::Antichess>::for_rules(root.turn(), (4, 12), 1).unwrap();
        search.aid().set_tablebases(*TABLES);
        search.set_limit(50_000);
        let first = search.solve(&root).unwrap();
        let (mut last, won_at) = (first, search.nodes);
        let end = search.shorten(&root, first, won_at, |_, shorter| {
            assert!(shorter < last, "{fen}: {shorter} moves after {last}");
            last = shorter;
        });
        assert!(end.shortest, "{fen}: {last} moves");
    }
}

/// A search without them, which against a lone king leaves out the moves that
/// lose at once (`antichess::last_king`), finds each win at their length and
/// none shorter.
#[test]
fn a_search_without_them_agrees() {
    let solve = |root: &Antichess, attacker, most| {
        let mut search = Dfpn::<variant::Antichess>::for_rules(attacker, (4, 12), 1).unwrap();
        search.set_bound(Some(most));
        search.set_limit(200_000);
        let length = search.solve(root);
        let at = rules::fen(root);
        assert!(length.is_some() || search.nodes < 200_000, "{at}");
        length
    };
    let mut random = Random(0x10e6_3a1e_0000_0003);
    let (mut won, mut drawn) = (0, 0);
    while won < 200 {
        let ending = random.held();
        let pos = random.position(ending);
        let at = rules::fen(&pos);
        let (attacker, plies) = match TABLES.probe(&pos) {
            Some(Entry::Win(plies)) => (pos.turn(), plies),
            Some(Entry::Loss(plies)) => (!pos.turn(), plies),
            _ if drawn < 100 => {
                assert_eq!(solve(&pos, pos.turn(), 4), None, "{at}");
                drawn += 1;
                continue;
            }
            _ => continue,
        };
        if (2..=10).contains(&plies) {
            let need = plies / 2;
            assert_eq!(solve(&pos, attacker, need), Some(need), "{at}");
            assert_eq!(solve(&pos, attacker, need - 1), None, "{at}");
            won += 1;
        }
    }
    // Every move loses, or the king has to be taken: not a win for want of
    // a move.
    for fen in [
        "8/2k5/P7/5P2/7P/8/8/8 w - - 0 1",
        "8/8/8/8/8/k7/8/R7 w - - 0 1",
    ] {
        let root = rules::parse_fen(fen).unwrap();
        assert_eq!(solve(&root, Color::White, 30), None, "{fen}");
    }
}

/// What opening a file by itself fails with, less its path.
fn refusal(file: &str, bytes: &[u8]) -> String {
    // Each has a folder of its own, since Windows removes no file while this
    // process maps it.
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let own = (std::process::id(), COUNT.fetch_add(1, Relaxed));
    let dir = std::env::temp_dir().join(format!("provari-table-alone-{}-{}", own.0, own.1));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join(file);
    std::fs::write(&path, bytes).unwrap();
    let error = Tablebases::<Anti>::open(std::slice::from_ref(&dir)).err();
    let _ = std::fs::remove_dir_all(dir);
    let start = format!("{}: ", path.display());
    error.unwrap().strip_prefix(&start).unwrap().to_owned()
}

#[test]
fn a_damaged_table_is_refused() {
    let dir = folder::<Anti>("tables-whole");
    let of_kind = |ending, kind| file_name("antichess", &counts(ending).unwrap(), kind);
    let name = |ending| of_kind(ending, Kind::Dtw);
    let read = |ending| std::fs::read(dir.join(name(ending))).unwrap();
    let bytes = read("KvR");
    let line = bytes.iter().position(|&byte| byte == b'\n').unwrap();
    let with_line = |line_: &str| [line_.as_bytes(), &bytes[line..]].concat();
    let damaged = "the table is damaged";
    let (other, new) = (
        "varibases 1 losechess KvR dtw",
        "varibases 2 antichess KvR dtw",
    );
    let outcomes = "varibases 1 antichess KvR wdl";
    for (bytes, error) in [
        (bytes[..bytes.len() - 64].to_vec(), damaged),
        (bytes[..bytes.len() - 1].to_vec(), damaged),
        ([&bytes[..], &[0; 64]].concat(), damaged),
        (bytes[1..].to_vec(), "not a table of varibases"),
        (Vec::new(), "not a table of varibases"),
        (read("KvQ"), "this is the table KvQ.antichess.dtw.vbt"),
        (with_line(other), "this is the table KvR.losechess.dtw.vbt"),
        (
            with_line(outcomes),
            "this is the table KvR.antichess.wdl.vbt",
        ),
        (with_line(new), &format!("{new:?} is new to this program")),
        // Nor does an ending count twice, with the sides the other way around.
        (
            with_line("varibases 1 antichess RvK dtw"),
            "no ending is RvK",
        ),
    ] {
        assert_eq!(refusal(&name("KvR"), &bytes), error);
    }
    // The proof of a win with a pawn may need any promotion.
    let fewer = folder::<Anti>("tables-fewer");
    std::fs::remove_file(fewer.join(name("RBvK"))).unwrap();
    let error = Tablebases::<Anti>::open(std::slice::from_ref(&fewer)).err();
    assert_eq!(error.unwrap(), "the table of RPvK needs that of RBvK too");
    // One that two folders hold is read from the first. Tables that only tell
    // who wins are passed over.
    std::fs::write(dir.join(of_kind("KvR", Kind::Wdl)), "").unwrap();
    let both = Tablebases::<Anti>::open(&[dir.clone(), fewer.clone()]).unwrap();
    assert_eq!(both.names(), TABLES.names());
    assert_eq!(both.whole(), TABLES.whole());
    // A folder without any is a mistake.
    let empty = dir.join("empty");
    std::fs::create_dir(&empty).unwrap();
    let error = Tablebases::<Anti>::open(&[dir.clone(), empty]).err();
    let error = error.unwrap();
    assert!(error.ends_with("holds no antichess tables"), "{error}");
    for dir in [dir, fewer] {
        let _ = std::fs::remove_dir_all(dir);
    }
}

/// A large table is packed in parts, and a position's value comes from its own.
/// This one is written by hand: all positions of a part have one value.
#[test]
fn each_part_of_a_large_table_is_read() {
    let ending = "KQRBvN";
    let order = Order::new(&natural(ending), None).unwrap();
    let count = order.positions().div_ceil(PART);
    // In how many moves the side to move wins.
    let moves = |to_move: usize, part: usize| 1 + count * to_move + part;
    let dir = folder::<Anti>("tables-parts");
    // And so are those that its captures lead to.
    for ending in [
        "KQvN", "KRvN", "KBvN", "QRvN", "QBvN", "RBvN", "KQRvN", "KQBvN", "KRBvN", "QRBvN", ending,
    ] {
        let (counts, groups) = (counts(ending).unwrap(), natural(ending));
        let positions = Order::new(&groups, None).unwrap().positions();
        let sides = [0, 1].map(|to_move| {
            let parts = (0..positions).step_by(PART).enumerate().map(|(at, from)| {
                let value = 2 * moves(to_move, at) as u16 + 1;
                Packed::new([(value, PART.min(positions - from))])
            });
            (groups.clone(), parts.collect())
        });
        let path = dir.join(file_name("antichess", &counts, Kind::Dtw));
        std::fs::write(path, file("antichess", &counts, &sides)).unwrap();
    }
    let tables = Tablebases::<Anti>::open(std::slice::from_ref(&dir)).unwrap();
    let mut random = Random(0x10e6_3a1e_0000_0005);
    let mut seen = vec![0; 2 * count];
    while seen.contains(&0) || seen.iter().sum::<u32>() < 1000 {
        let pos = random.position(ending);
        if takes(&pos) {
            continue;
        }
        let board = pos.board();
        let first = Color::from_white((board.kings() & board.white()).any());
        let number = order.number(first.is_black(), |side, kind| {
            let color = if side == 0 { first } else { !first };
            board.by_piece(Role::ALL[kind].of(color)).0
        });
        let (to_move, at) = (usize::from(pos.turn() != first), number / PART);
        let win = Entry::Win(2 * moves(to_move, at) as u32);
        assert_eq!(tables.probe(&pos), Some(win), "{}", rules::fen(&pos));
        seen[count * to_move + at] += 1;
    }
    assert_eq!(count, 3);
    let _ = std::fs::remove_dir_all(dir);
}

/// `provari prove` ends a search in them, writes a proof that needs none, and
/// goes on from a checkpoint only with them.
#[test]
fn the_program_takes_them() {
    let dir = folder::<Anti>("tables-program");
    let run = |args: &[&str], tables: &[&str]| -> Output {
        let mut command = Command::new(env!("CARGO_BIN_EXE_provari"));
        command.current_dir(&dir).arg("prove").args(args);
        command.args(["--guide", "hand"]).args(tables);
        command.output().unwrap()
    };
    let with = ["--tablebases", "."];
    let antichess = ["--variant", "antichess", "--memory", "64", "--json"];
    // A win in 27 moves.
    let root = "8/8/7k/8/4R3/1P6/8/8 w - - 0 1";
    let output = run(
        &[&[root, "--proofs", "proof.pvr"], &antichess[..]].concat(),
        &with,
    );
    assert!(output.status.success(), "{output:?}");
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        (&result["found"], &result["mate"]),
        (&true.into(), &27.into())
    );
    assert!(result["tablebase_hits"].as_u64().unwrap() > 0, "{result}");
    assert!(result["nodes"].as_u64().unwrap() < 100, "{result}");
    let proof = std::fs::read(dir.join("proof.pvr")).unwrap();
    let line = check_proof("proof", &proof, None);
    assert_eq!((&line["valid"], &line["moves"]), (&true.into(), &27.into()));
    let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1";
    let part = ["--checkpoint", "part", "--nodes", "1000"];
    let begun = run(&[&[start], &part[..], &antichess[..]].concat(), &with);
    assert!(begun.status.success(), "{begun:?}");
    let output = run(&part, &[]);
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.contains("used 27 tables of distances"), "{error}");
    let output = run(&part, &with);
    assert!(output.status.success(), "{output:?}");
    std::fs::remove_dir_all(dir).unwrap();
}

/// A folder may hold Syzygy's tables too, and a GUI's one setting opens both.
#[test]
fn a_folder_may_hold_syzygys_too() {
    let dir = folder::<Anti>("tables-shared");
    std::fs::write(dir.join("KRPvKP.gtbw"), [0; 16]).unwrap();
    let mut engine = Command::new(env!("CARGO_BIN_EXE_provari"))
        .arg("uci")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut commands = engine.stdin.take().unwrap();
    writeln!(
        commands,
        "setoption name SyzygyPath value {}",
        dir.display()
    )
    .unwrap();
    writeln!(commands, "quit").unwrap();
    let output = engine.wait_with_output().unwrap();
    let said = String::from_utf8_lossy(&output.stdout);
    let both = "antichess up to 5 pieces, 27 antichess tables of distances to a win";
    assert!(said.contains(both), "{said}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn proofs_may_wander() {
    wander::<Anti>(*TABLES, &mut Random(0x3a9d_e21f_0000_0001));
}

/// Releases before 0.10.0 refuse a proof with a line that comes back to a position, as
/// `antichess::format` does.
#[test]
fn version_2_comes_back_to_no_position() {
    let mut random = Random(0x3a9d_e21f_0000_0002);
    for _ in 0..60 {
        let whites =
            |root: &Antichess, attacker: Color| root.turn().is_white() && attacker.is_white();
        let (written, _) = wandering::<Anti>(*TABLES, &mut random, 2, whites);
        let (header, indices) = format::decode(&written.bytes).unwrap();
        format::steps(&header, &indices).unwrap();
    }
}
