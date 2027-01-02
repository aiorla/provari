//! Atomic's distance tables (`distances`), a few of them made here: every answer
//! follows from those a move later, by shakmaty's rules, and from what the tables
//! leave out; the search and the program take them.

mod common;
#[path = "common/tables.rs"]
mod tables;

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::LazyLock;
use std::time::Duration;

use serde_json::Value;
use shakmaty::variant::Atomic;
use shakmaty::{Color, Position as _};

use provari::board::Atom;
use provari::chess::check::check_proof;
use provari::chess::{Ending, ending, fen, parse_fen_as};
use provari::clock::Instant;
use provari::dfpn::{Dfpn, Guide};
use provari::distances::varibases::{Kind, ROW, counts, file_name, name, upright};
use provari::distances::{Entry, Tablebases};
use provari::format;
use provari::tablebase::Tablebase;

use tables::{Made, Random, at_counter, by_moves, file, folder, late, opened, quickest, wander};

static TABLES: LazyLock<Tablebases<Atom>> = LazyLock::new(opened);

/// The positions a move after one.
fn after(pos: &Atomic) -> Vec<Atomic> {
    let moves = pos.legal_moves();
    let played = moves.iter().map(|&m| {
        let mut next = pos.clone();
        next.play_unchecked(m);
        next
    });
    played.collect()
}

#[test]
fn every_answer_follows_from_the_moves() {
    let mut random = Random(0xa70c_3a1e_0000_0001);
    let (mut decided, mut longest) = (0, 0);
    for _ in 0..500 {
        for ending in TABLES.names() {
            let pos = random.position(ending);
            let told = TABLES.probe(&pos);
            assert_eq!(told, by_moves(*TABLES, &pos), "{}", fen(&pos));
            assert!(told.is_some(), "{}", fen(&pos));
            if let Some(Entry::Win(plies) | Entry::Loss(plies)) = told {
                decided += 1;
                longest = longest.max(plies);
            }
        }
    }
    assert!(decided > 400 && longest > 20, "{decided} {longest}");
    // A stalemate, the bare kings, and what the tables don't hold: a piece more,
    // and castling.
    for (at, entry) in [
        ("7k/5Q2/8/8/8/8/8/K7 b - - 0 1", Some(Entry::Draw)),
        ("7k/8/8/8/8/8/8/K7 b - - 0 1", Some(Entry::Draw)),
        ("7k/8/8/8/8/8/8/KQR5 b - - 0 1", None),
        ("7k/8/8/8/8/8/8/R3K3 w Q - 0 1", None),
    ] {
        let pos: Atomic = parse_fen_as(at, false).unwrap();
        assert_eq!(TABLES.probe(&pos), entry, "{at}");
    }
    assert_eq!(TABLES.whole(), 3);
}

/// A table leaves out what captures and promotions to a queen lead to, so that a
/// lookup asks for each. These say one thing of all their positions, by the side
/// to move: a draw, or a win or a loss in 60 moves.
#[test]
fn what_a_table_leaves_out_is_looked_up() {
    let kinds = ["Q", "R", "B", "N", "P"];
    let four = (0..5).flat_map(|i| (i..5).map(move |j| format!("K{}vK{}", kinds[i], kinds[j])));
    let dir = folder::<Atom>("tables-flat");
    let mut words = Vec::new();
    for (i, ending) in four.chain(["KQRvKN".into()]).enumerate() {
        let counts = counts(&ending).unwrap();
        assert_eq!(name(&upright(&counts, 0).0), ending);
        let word = [0, 1].map(|to_move| (i + to_move) % 3);
        let sides = if counts[0] == counts[1] { 1 } else { 2 };
        let sides = word[..sides]
            .iter()
            .map(|&word| vec![[0, 121, 122][word]; ROW]);
        let bytes = file("atomic", &counts, &sides.collect::<Vec<_>>());
        std::fs::write(dir.join(file_name("atomic", &counts, Kind::Dtw)), bytes).unwrap();
        words.push((ending, counts, word));
    }
    let tables = Tablebases::<Atom>::open(std::slice::from_ref(&dir)).unwrap();
    // More for a sooner win, and for a later loss.
    let worth = |entry| match entry {
        Entry::Win(plies) => 1000 - plies as i32,
        Entry::Draw => 0,
        Entry::Loss(plies) => plies as i32 - 1000,
    };
    let mut random = Random(0xa70c_3a1e_0000_0002);
    let (mut better, mut only, mut passing) = (0, 0, 0);
    for (ending, counts, word) in &words {
        for _ in 0..3000 {
            let root: Atomic = random.position(ending);
            for pos in after(&root).into_iter().chain([root]) {
                let of = |color| {
                    shakmaty::Role::ALL
                        .map(|role| pos.board().by_piece(role.of(color)).count() as u8)
                };
                let own = [of(pos.turn()), of(!pos.turn())];
                if own != *counts && own != [counts[1], counts[0]] {
                    continue;
                }
                let to_move = usize::from(own != *counts);
                let table = [0, 1000 - 119, 120 - 1000][word[to_move]];
                let moves = pos.legal_moves();
                let mut told = None;
                if moves.is_empty() || !moves.iter().all(|&m| Atom::left_out(m)) {
                    told = Some(table);
                }
                let word = told;
                for &m in moves.iter().filter(|&&m| Atom::left_out(m)) {
                    let mut next = pos.clone();
                    next.play_unchecked(m);
                    let next = worth(tables.probe(&next).unwrap());
                    told = told.max(Some(next.signum() - next));
                    passing += usize::from(m.is_en_passant());
                }
                let at = fen(&pos);
                assert_eq!(tables.probe(&pos).map(worth), told, "{at}");
                better += usize::from(told > word && word.is_some());
                only += usize::from(word.is_none());
            }
        }
    }
    assert!(
        better > 1000 && only > 5 && passing > 5,
        "{better} {only} {passing}"
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_set_must_be_closed() {
    let dir = folder::<Atom>("tables-fewer");
    let name = |ending: &str| file_name("atomic", &counts(ending).unwrap(), Kind::Dtw);
    std::fs::remove_file(dir.join(name("KQvK"))).unwrap();
    let error = Tablebases::<Atom>::open(std::slice::from_ref(&dir)).err();
    assert_eq!(error.unwrap(), "the table of KPvK needs that of KQvK too");
    // Antichess's own are passed over, and its search passes over these.
    let other = folder::<provari::chess::position::Anti>("tables-other");
    let error = Tablebases::<Atom>::open(&[dir.clone(), other.clone()]).err();
    let error = error.unwrap();
    assert!(error.ends_with("holds no atomic tables"), "{error}");
    for dir in [dir, other] {
        let _ = std::fs::remove_dir_all(dir);
    }
}

/// A search for `attacker`'s win from a position, within `most` moves, with the
/// tables or without.
fn ready(root: &Atomic, attacker: Color, most: u32, nodes: u64, tables: bool) -> Dfpn<'static> {
    let far = Instant::now() + Duration::from_secs(3600);
    let mut search = Dfpn::new(root, None, Guide::Hand, far, (4, 12));
    if tables {
        search.aid().set_distances(*TABLES);
    }
    search.set_attacker(attacker);
    search.set_most(most);
    search.set_limit(nodes);
    search
}

/// The search done, and the moves of the win it found.
fn search(
    root: &Atomic,
    attacker: Color,
    most: u32,
    nodes: u64,
    tables: bool,
) -> (Dfpn<'static>, Option<u32>) {
    let mut search = ready(root, attacker, most, nodes, tables);
    let length = search.solve(root);
    (search, length)
}

/// The moves of the proof that a search leaves, which the checker takes without
/// any tables. Without the proof the program tells as many, and a line as long.
fn written(search: &Dfpn<'_>, root: &Atomic, length: u32) -> u32 {
    let at = fen(root);
    let attacker = search.attacker();
    let [proof, ahead] =
        [1, 3].map(|threads| format::from_search(search, root, length, None, threads).unwrap());
    assert_eq!(proof.bytes, ahead.bytes, "{at}");
    let line = check_proof("proof", &proof.bytes, None);
    assert_eq!(line["valid"], true, "{at}: {line}");
    assert_eq!(line["attacker"], attacker.to_string(), "{at}");

    let told = format::outline_search(search, root, length, 1).unwrap();
    let moves = told.moves;
    assert_eq!(
        (moves, told.tablebases),
        (proof.header.moves, false),
        "{at}"
    );
    let plies = 2 * moves - u32::from(root.turn() == attacker);
    for (line, at_table) in [told.longest, proof.longest] {
        assert_eq!((line.len(), at_table), (plies as usize, false), "{at}");
        let mut pos = root.clone();
        for m in line {
            assert!(pos.is_legal(m), "{at}");
            pos.play_unchecked(m);
        }
        let won = Ending::Won(attacker);
        assert_eq!(ending(&pos, pos.legal_moves().len()), won, "{at}");
    }
    moves
}

/// A search settles what the tables hold at once, within as many moves as they
/// say and no fewer, and as far as the 50-move rule lets it. Its proof plays their
/// wins out, so that the checker needs none of them.
#[test]
fn a_search_ends_in_them_and_its_proof_does_not() {
    let mut random = Random(0xa70c_3a1e_0000_0003);
    let mut long = 0;
    while long < 20 {
        let ending = ["KQvK", "KPvK"][long % 2];
        let pos: Atomic = random.position(ending);
        let Some(Entry::Win(plies @ 13..)) = TABLES.probe(&pos) else {
            continue;
        };
        let need = plies.div_ceil(2);
        // The last at the highest counter at which every line ends in time.
        for root in [pos.clone(), at_counter::<Atom>(&pos, 100 - plies)] {
            let at = fen(&root);
            let (found, length) = search(&root, pos.turn(), need, 100, true);
            assert_eq!(length, Some(need), "{at}");
            assert_eq!(written(&found, &root, need), need, "{at}");
            // Also where a line may end at one of Syzygy's wins, without any.
            for wins in [false, true] {
                let mut fewer = ready(&root, pos.turn(), need - 1, 100, true);
                fewer.set_tablebase_wins(wins);
                assert_eq!(fewer.solve(&root), None, "{at}");
                assert_eq!(fewer.root_numbers.unwrap().1, 0, "{at}");
            }
            assert_eq!(search(&root, !pos.turn(), 100, 100, true).1, None, "{at}");
        }
        long += 1;
    }
}

/// With the tables a search finds the wins that it finds without, as short, also
/// where captures and promotions lead to them.
#[test]
fn a_search_finds_the_same_with_them() {
    let mut random = Random(0xa70c_3a1e_0000_0004);
    let (mut wins, mut none, mut settled) = (0, 0, 0);
    for i in 0..480 {
        let ending = ["KQvK", "KPvK", "KQRvKN", "KRPvKN", "KQPvKP", "KQQvKB"][i % 6];
        let pos: Atomic = random.position(ending);
        let pos = at_counter::<Atom>(&pos, [0, 0, 92, 96][i / 6 % 4]);
        let at = fen(&pos);
        let most = 3;
        let [(with, told), (without, found)] =
            [true, false].map(|tables| search(&pos, pos.turn(), most, 200_000, tables));
        assert!(with.nodes < 200_000 && without.nodes < 200_000, "{at}");
        assert_eq!(told.is_some(), found.is_some(), "{at}");
        settled += u32::from(with.aid_kept().hits > 0);
        let Some(length) = told else {
            none += 1;
            continue;
        };
        wins += 1;
        assert!(written(&with, &pos, length) <= most, "{at}");
        assert!(written(&without, &pos, found.unwrap()) <= most, "{at}");
        // The shortest win is as long.
        let shortest = |tables| {
            let within = |most| search(&pos, pos.turn(), most, 200_000, tables).1.is_some();
            (1..=most).find(|&most| within(most))
        };
        assert_eq!(shortest(true), shortest(false), "{at}");
    }
    assert!(
        wins > 50 && none > 50 && settled > 100,
        "{wins} {none} {settled}"
    );
}

/// A win found before the search had the tables, as one that goes on from a
/// checkpoint can have, gets as short as they tell.
#[test]
fn a_longer_win_gets_as_short_as_they_tell() {
    let mut random = Random(0xa70c_3a1e_0000_0007);
    let mut shortened = 0;
    while shortened < 20 {
        let pos: Atomic = random.position(["KQvK", "KPvK"][shortened % 2]);
        let Some(Entry::Win(plies @ 7..)) = TABLES.probe(&pos) else {
            continue;
        };
        let need = plies.div_ceil(2);
        let (mut found, length) = search(&pos, pos.turn(), need + 8, 5000, false);
        let Some(length) = length.filter(|&length| length > need) else {
            continue;
        };
        found.aid().set_distances(*TABLES);
        let (at, nodes) = (fen(&pos), found.nodes);
        let end = found.shorten(&pos, length, nodes, |_, _| {});
        assert_eq!((end.length, end.shortest), (need, true), "{at}");
        assert!(common::check_line_kept(&found, &pos, need), "{at}");
        assert_eq!(written(&found, &pos, need), need, "{at}");
        shortened += 1;
    }
}

/// Once a search's proofs have dropped their short ones, on one thread or more, a
/// proof's walk works those out again, and plays the tables' wins as before.
#[test]
fn a_proof_plays_them_after_drops() {
    let endings = [
        "KPPvKP", "KRPvKN", "KQPvKR", "KBPvKP", "KRPPvKP", "KQPPvKPP",
    ];
    let mut random = Random(0xa70c_3a1e_0000_0008);
    let mut dropped = [0; 2];
    for i in 0..600 {
        let pos: Atomic = random.position(endings[i % 6]);
        let pos = at_counter::<Atom>(&pos, [0, 60, 80][i / 6 % 3]);
        let far = Instant::now() + Duration::from_secs(3600);
        let (hand, room, places) = (Guide::Hand, 1 << 12, 32);
        let more = i / 18 % 2;
        let found = Dfpn::try_with_threads_exact(&pos, None, hand, far, room, places, 1 + 2 * more);
        let mut found = found.unwrap();
        found.aid().set_distances(*TABLES);
        found.set_limit(3000);
        if let Some(length) = found.solve(&pos)
            && found.short_drops() > 0
        {
            written(&found, &pos, length);
            dropped[more] += 1;
        }
    }
    assert!(dropped[0] > 5 && dropped[1] > 1, "{dropped:?}");
}

/// Where a line may end at one of Syzygy's wins, a win can be shorter than the one
/// that the tables tell, and a proof then follows it. Syzygy's table of the pawn is
/// made up: its side always wins. So the pawn's move wins at once here, where only
/// the king's would.
#[test]
fn a_proof_follows_the_shorter_win() {
    let dir = folder::<Atom>("tables-shorter");
    let mut pawn = vec![0x55, 0x8d, 0xa4, 0x49, 3];
    for _ in 0..4 {
        pawn.extend([0, 0x11, 0x66, 0xee]);
    }
    pawn.push(0);
    for _ in 0..4 {
        pawn.extend([0x80, 4, 0x80, 0]);
    }
    pawn.resize(80, 0);
    std::fs::write(dir.join("KPvK.atbw"), pawn).unwrap();
    let syzygy = Tablebase::open(&dir).unwrap();
    let mut checker = shakmaty_syzygy::Tablebase::<Atomic>::new();
    checker.add_directory(&dir).unwrap();
    for at in [
        "8/1k6/8/3P4/8/6K1/8/8 w - - 1 1",
        "6k1/8/4P3/3K4/8/8/8/8 w - - 1 1",
        "8/8/8/8/5k2/4p3/8/2K5 b - - 1 1",
    ] {
        let root: Atomic = parse_fen_as(at, false).unwrap();
        let Some(Entry::Win(plies)) = TABLES.probe(&root) else {
            panic!("{at}");
        };
        for bounded in [false, true] {
            let far = Instant::now() + Duration::from_secs(3600);
            let mut search = Dfpn::new(&root, Some(&syzygy), Guide::Hand, far, (4, 12));
            search.aid().set_distances(*TABLES);
            search.set_tablebase_wins(true);
            if bounded {
                search.set_most(1);
            }
            let mut length = search.solve(&root).unwrap();
            if !bounded {
                assert_eq!(length, plies.div_ceil(2), "{at}");
                let nodes = search.nodes;
                length = search.shorten(&root, length, nodes, |_, _| {}).length;
            }
            assert_eq!(length, 1, "{at}");
            let proof = format::from_search(&search, &root, length, Some(&syzygy), 1);
            let line = check_proof("proof", &proof.unwrap().bytes, Some(&checker));
            assert_eq!(
                (&line["valid"], &line["moves"]),
                (&true.into(), &1.into()),
                "{at}: {line}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(dir);
}

/// `provari prove` ends a search in them, writes a proof that needs none, and
/// goes on from a checkpoint only with them. A GUI's one setting opens them with
/// Syzygy's.
#[test]
fn the_program_takes_them() {
    let dir = folder::<Atom>("tables-program");
    let run = |args: &[&str], tables: &[&str]| -> Output {
        let mut command = Command::new(env!("CARGO_BIN_EXE_provari"));
        command.current_dir(&dir).arg("prove").args(args);
        command.args(["--guide", "hand", "--memory", "64", "--json"]);
        command.args(tables).output().unwrap()
    };
    let with = ["--tablebases", "."];
    let mut random = Random(0xa70c_3a1e_0000_0005);
    let (root, need) = loop {
        let pos: Atomic = random.position("KPvK");
        if let Some(Entry::Win(plies @ 17..)) = TABLES.probe(&pos) {
            break (fen(&pos), plies.div_ceil(2));
        }
    };
    let output = run(&[&root, "--proofs", "proof.pvr"], &with);
    assert!(output.status.success(), "{output:?}");
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["found"], true, "{result}");
    assert_eq!(result["mate"], need, "{result}");
    assert!(result["tablebase_hits"].as_u64().unwrap() > 0, "{result}");
    assert!(result["nodes"].as_u64().unwrap() < 100, "{result}");
    let proof = std::fs::read(dir.join("proof.pvr")).unwrap();
    let line = check_proof("proof", &proof, None);
    assert_eq!(
        (&line["valid"], &line["moves"]),
        (&true.into(), &need.into())
    );
    // A refinement counts what it writes of the wins they tell.
    let output = Command::new(env!("CARGO_BIN_EXE_provari"))
        .current_dir(&dir)
        .args(["refine", "proof.pvr", "--out", "smaller.pvr"])
        .args(["--nodes", "300", "--guide", "hand"])
        .args(with)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    let counted = |name: &str| result[name].as_u64().unwrap();
    assert!(counted("nodes") > 3 * counted("tries"), "{result}");
    let proof = std::fs::read(dir.join("smaller.pvr")).unwrap();
    assert_eq!(check_proof("proof", &proof, None)["valid"], true);
    // Without its proof the win is as long.
    let output = run(&[&root], &with);
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["mate"], need, "{result}");
    // A search that stops leaves a checkpoint of theirs.
    let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    let part = [start, "--nodes", "2000", "--checkpoint", "part.ckpt"];
    let output = run(&part, &with);
    assert!(output.status.success(), "{output:?}");
    let output = run(&part, &[]);
    let said = [output.stdout, output.stderr].concat();
    let said = String::from_utf8_lossy(&said);
    assert!(said.contains("used 5 tables of distances"), "{said}");
    let output = run(&part, &with);
    assert!(output.status.success(), "{output:?}");

    let uci = |folders: &Path, commands: &str, last: &str| -> String {
        let mut engine = Command::new(env!("CARGO_BIN_EXE_provari"))
            .args(["uci", "--guide", "hand"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut input = engine.stdin.take().unwrap();
        writeln!(
            input,
            "setoption name SyzygyPath value {}",
            folders.display()
        )
        .unwrap();
        writeln!(input, "{commands}").unwrap();
        let mut said = String::new();
        for line in BufReader::new(engine.stdout.take().unwrap()).lines() {
            let line = line.unwrap();
            said += &format!("{line}\n");
            if line.starts_with(last) {
                break;
            }
        }
        writeln!(input, "quit").unwrap();
        engine.wait().unwrap();
        said
    };
    let go = format!("position fen {root}\ngo movetime 5000");
    let said = uci(&dir, &go, "bestmove");
    let scored = said.lines().rfind(|line| line.contains(" score mate "));
    let (told, line) = scored.expect(&said).split_once(" pv ").expect(&said);
    assert!(told.contains(&format!(" score mate {need} ")), "{said}");
    assert_eq!(line.split(' ').count() as u32, 2 * need - 1, "{said}");
    std::fs::write(dir.join("KQvK.atbw"), [0; 16]).unwrap();
    let said = uci(&dir, "isready", "readyok");
    let both = "tablebases: atomic up to 3 pieces, 5 atomic tables of distances to a win";
    assert!(said.contains(both), "{said}");
    // Whichever game it plays, it tells what is wrong with a game's set.
    let queen = file_name("atomic", &counts("KQvK").unwrap(), Kind::Dtw);
    std::fs::remove_file(dir.join(queen)).unwrap();
    let other = folder::<provari::chess::position::Anti>("tables-program-other");
    let folders = std::env::join_paths([&dir, &other]).unwrap();
    let said = uci(Path::new(&folders), "isready", "readyok");
    for told in [
        "tablebases: the table of KPvK needs that of KQvK too",
        "antichess tables of distances to a win",
    ] {
        assert!(said.contains(told), "{said}");
    }
    for dir in [dir, other] {
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// The answers of a whole set of real tables, from the folders that
/// `PROVARI_ATOMIC_DISTANCES` lists as `PATH` does, follow from the moves too:
/// `cargo test --release -- --ignored real_distances_follow_from_the_moves`.
#[test]
#[ignore = "needs the tables"]
fn real_distances_follow_from_the_moves() {
    let spec = std::env::var_os("PROVARI_ATOMIC_DISTANCES").expect("PROVARI_ATOMIC_DISTANCES");
    let dirs: Vec<PathBuf> = std::env::split_paths(&spec).collect();
    let tables = Tablebases::<Atom>::open(&dirs).unwrap();
    let mut random = Random(0xa70c_3a1e_0000_0006);
    let (mut told, mut longest) = (0, 0);
    for ending in tables.names() {
        for _ in 0..100 {
            let root: Atomic = random.position(ending);
            for pos in after(&root).into_iter().chain([root]) {
                let entry = tables.probe(&pos);
                assert_eq!(entry, by_moves(tables, &pos), "{}", fen(&pos));
                let entry = entry.expect("a table of a whole set");
                if let Entry::Win(plies) | Entry::Loss(plies) = entry {
                    longest = longest.max(plies);
                }
                told += 1;
            }
        }
    }
    eprintln!("{told} positions, the longest win of {longest} plies");
}

#[test]
fn a_late_win_goes_by_the_rule() {
    // Without pawns three pieces make no other move that starts the counter again than the
    // last, so that the rule draws each.
    let least = [100, 0, 0];
    late::<Atom>(
        &mut Random(0xa70c_3a1e_0000_0009),
        least,
        |tables, root, attacker, most| {
            let mut search = ready(root, attacker, most, 10, false);
            search.aid().set_distances(tables);
            let length = search.solve(root)?;
            Some(written(&search, root, length))
        },
    );
}

#[test]
fn a_proof_plays_the_quickest_win_in_time() {
    quickest::<Atom>(*TABLES, &mut Random(0xa70c_3a1e_0000_0007), "KPvK", 0);
}

#[test]
fn proofs_may_wander() {
    wander::<Atom>(*TABLES, &mut Random(0x3a9d_e21f_0000_0001));
}
