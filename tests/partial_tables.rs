//! Syzygy tables of only some endings: a proof found with them passes with the same
//! ones, and with more. The tables here are made up. Each tells one value for all
//! positions of its ending, by the side to move.

mod common;
#[path = "common/tables.rs"]
mod tables;

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use serde_json::{Value, json};
use shakmaty::fen::Fen;
use shakmaty::variant::Atomic;
use shakmaty::{CastlingMode, Chess, EnPassantMode, FromSetup, MoveList};
use shakmaty_syzygy::{SyzygyError, Tablebase, Wdl};

use provari::chess::format::{Decided, Decides, Ends, Walked, decode, encode};
use provari::chess::position::Position;
use provari::lines::{Verdicts, open};
use provari::refine;
use provari::tablebase::{Memory, Syzygy, Variant, Verdict};
use provari::walk::strategy;

use tables::Random;

/// A game with Syzygy tables, for provari and for its checker's library.
trait Game: Variant + shakmaty_syzygy::Syzygy + FromSetup {
    const GAME: &'static str;
}

impl Game for Chess {
    const GAME: &'static str = "chess";
}

impl Game for Atomic {
    const GAME: &'static str = "atomic";
}

/// The pieces beside a king, the best first.
const PIECES: &str = "QRBNP";

/// The endings of three to `most` pieces, as the files of their tables are named: the
/// side with more pieces first, or else the better one.
fn endings(most: usize) -> Vec<String> {
    let mut sides = vec![String::new()];
    for at in 0.. {
        let side = sides[at].clone();
        if side.len() == most - 2 {
            break;
        }
        let worst = side.chars().last().and_then(|piece| PIECES.find(piece));
        let more = PIECES[worst.unwrap_or(0)..].chars();
        sides.extend(more.map(|piece| format!("{side}{piece}")));
    }
    let mut endings = Vec::new();
    for (at, one) in sides.iter().enumerate() {
        for other in &sides[at..] {
            let (first, second) = if other.len() > one.len() {
                (other, one)
            } else {
                (one, other)
            };
            if (3..=most).contains(&(2 + first.len() + second.len())) {
                endings.push(format!("K{first}vK{second}"));
            }
        }
    }
    endings
}

/// An ending's table, by the ending's name.
type Table = (String, Vec<u8>);

/// A table with one value for each side to move, the one that the name has first before
/// the other: 0 for a loss, 2 for a draw and 4 for a win.
fn table<G: Game>(name: &str, values: [u8; 2]) -> Table {
    let (first, second) = name.split_once('v').unwrap();
    let code = |piece| " PNBRQK".find(piece).unwrap() as u8;
    let second_codes = second.chars().map(|piece| 8 | code(piece));
    let mut pieces: Vec<u8> = first.chars().map(code).chain(second_codes).collect();
    let [one, other] = [1, 9].map(|pawn| pieces.contains(&pawn));
    // Pawns lead, or else the pieces alone of their kind.
    let all = pieces.clone();
    let alike = |piece| all.iter().filter(|&&other| other == piece).count();
    pieces.sort_by_key(|&piece| (piece & 7 != 1, alike(piece), piece));

    let files = if one || other { 4 } else { 1 };
    let sides = if first == second { 1 } else { 2 };
    let mut bytes = G::TBW.magic.to_vec();
    bytes.push(u8::from(sides == 2) | u8::from(files == 4) << 1);
    for _ in 0..files {
        bytes.push(0);
        bytes.extend((one && other).then_some(0x11));
        bytes.extend(pieces.iter().map(|piece| piece << 4 | piece));
    }
    bytes.resize(bytes.len().next_multiple_of(2), 0);
    for _ in 0..files {
        for &value in &values[..sides] {
            bytes.extend([0x80, value]);
        }
    }
    bytes.resize(if bytes.len() > 16 { 80 } else { 16 }, 0);
    (name.to_owned(), bytes)
}

/// Tables of all endings of three to five pieces, with values drawn from `random`.
fn all_tables<G: Game>(random: &mut Random) -> Vec<Table> {
    let endings = endings(5);
    assert_eq!(endings.len(), 5 + 30 + 110);
    let tables = endings.iter().map(|name| {
        // A bare king never wins.
        let least = if name.ends_with("vK") { 1 } else { 0 };
        let values = [least + random.below(3 - least), random.below(3 - least)];
        table::<G>(name, values.map(|value| 2 * value as u8))
    });
    tables.collect()
}

/// The tables left when so many of ten are taken out, for the endings of each number of
/// pieces from three.
fn some_tables(all: &[Table], random: &mut Random, missing: [usize; 3]) -> Vec<Table> {
    let left = all
        .iter()
        .filter(|(name, _)| random.below(10) >= missing[name.len() - 4]);
    left.cloned().collect()
}

/// A new folder for a test.
fn folder(name: &str) -> PathBuf {
    let name = format!("provari-partial-{name}-{}", std::process::id());
    let dir = std::env::temp_dir().join(name);
    fs::create_dir(&dir).unwrap();
    dir
}

/// Writes tables into a new folder of `dir`.
fn write<G: Game>(dir: &Path, name: &str, tables: &[Table]) {
    let dir = dir.join(name);
    fs::create_dir(&dir).unwrap();
    for (name, bytes) in tables {
        fs::write(dir.join(format!("{name}.{}", G::TBW.ext)), bytes).unwrap();
    }
}

/// What the program prints for a command, run in `dir`: a line of JSON for each result.
fn provari(dir: &Path, args: &[&str]) -> Vec<Value> {
    let mut command = Command::new(env!("CARGO_BIN_EXE_provari"));
    let output = command.current_dir(dir).args(args).output().unwrap();
    // `check` ends with an error where a proof is not valid.
    assert!(output.status.success() || args[0] == "check", "{output:?}");
    let printed = str::from_utf8(&output.stdout).unwrap().lines();
    printed
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// Searches a position for a win of White in one move with the tables of a folder, and
/// writes its proof to `proof.pvr`.
fn prove(dir: &Path, root: &str, tables: &str) -> Vec<u8> {
    let search = ["prove", root, "--variant", "chess", "--guide", "hand"];
    let limits = ["--attacker", "white", "--most", "1", "--nodes", "500"];
    let tables = ["--memory", "4", "--tablebases", tables, "--tablebase-wins"];
    let write = ["--proofs", "proof.pvr", "--json"];
    provari(dir, &[&search[..], &limits, &tables, &write].concat());
    fs::read(dir.join("proof.pvr")).unwrap()
}

/// Checks `proof.pvr` with the tables of a folder, and tells why it is not valid.
fn check(dir: &Path, tables: &str, valid: Value) -> String {
    let args = ["check", "proof.pvr", "--tablebases", tables];
    let checked = provari(dir, &args).remove(0);
    assert_eq!(checked["valid"], valid, "{tables} {checked}");
    checked["error"].to_string()
}

/// A proof's header.
fn header(proof: &[u8]) -> Value {
    let end = proof.iter().position(|&byte| byte == b'\n').unwrap();
    serde_json::from_slice(&proof[..end]).unwrap()
}

/// Proofs that end at the table of rook against king name it. Before version 4 they had
/// only its number of pieces, so with more tables they could fail. Those are written
/// again with the tables of their search.
#[test]
fn a_proof_names_the_tables_it_takes() {
    let dir = folder("named");
    let table = |name| table::<Chess>(name, [4, 0]);
    let some = ["KRvK", "KRRvKB"].map(table);
    let others = ["KPvK", "KQvK", "KRvKN"].map(table);
    write::<Chess>(&dir, "some", &some);
    write::<Chess>(&dir, "others", &others);
    write::<Chess>(&dir, "all", &[&some[..], &others].concat());
    let promotion = "8/P7/8/8/8/4k3/8/2K5 w - - 0 1";
    let recapture = "5kR1/8/5K2/8/8/7R/8/7b b - - 0 1";
    let capture = "7k/8/8/8/3n4/8/8/K2R4 w - - 0 1";
    for (root, line, positions) in [
        (promotion, "1. a8=R", 1),
        // Nothing else answers the check, and a check that wins at once so is not written.
        ("7k/Q7/8/8/8/8/8/R3K3 w - - 1 1", "1. Qg7+ Kxg7", 0),
        (recapture, "1... Kxg8 2. Rxh1", 1),
        (capture, "1. Rxd4", 1),
    ] {
        let proof = prove(&dir, root, "some");
        let mut told = json!({
            "provari": 4, "variant": "chess", "root": root, "tablebases": 0,
            "endings": ["KRvK"], "moves": 1, "positions": positions,
        });
        if root == recapture {
            told["attacker"] = "white".into();
        }
        assert_eq!(header(&proof), told);
        check(&dir, "some", json!(true));
        check(&dir, "all", json!(true));
        let missing = check(&dir, "others", json!(null));
        assert!(missing.contains("it needs KRvK.rtbw"), "{missing}");
        let others = Syzygy::<Chess>::open(&dir.join("others")).unwrap();
        let missing = open::<<Chess as Variant>::DefaultKind>(&proof, &others).err();
        let missing = missing.unwrap();
        assert!(
            missing.ends_with("(it needs the tables of KRvK)"),
            "{missing}"
        );
        let shown = provari(&dir, &["line", "proof.pvr", "--tablebases", "all"]).remove(0);
        assert_eq!(shown["line"], format!("{line} (tablebase win)"));

        let again = || {
            let args = ["refine", "proof.pvr", "--out", "again.pvr"];
            let limits = ["--nodes", "1", "--tablebases", "some"];
            provari(&dir, &[args, limits].concat());
            fs::read(dir.join("again.pvr")).unwrap()
        };
        assert_eq!(again(), proof, "{root}");

        let (mut header, mut moves) = decode(&proof).unwrap();
        (header.version, header.tablebases, header.endings) = (3, 3, Vec::new());
        if [recapture, capture].contains(&root) {
            // Such a proof ended where a capture wins, with no table for the position,
            // and before one that a capture leads to.
            (header.tablebases, header.moves, header.positions) = (5, 0, 0);
            moves.clear();
        }
        fs::write(dir.join("proof.pvr"), encode(&header, &moves).unwrap()).unwrap();
        check(&dir, "some", json!(true));
        // Pawn against king wins at the root, where the proof goes on.
        check(&dir, "all", json!(root != promotion));
        assert_eq!(again(), proof, "{root}");
    }

    // The table of the last position ends its line only with that of the capture.
    let tables = Syzygy::<Chess>::open(&dir.join("all")).unwrap();
    let (mut header, _) = decode(&fs::read(dir.join("again.pvr")).unwrap()).unwrap();
    let root: Fen = capture.parse().unwrap();
    let root: Chess = root.into_position(CastlingMode::Standard).unwrap();
    let own = Position::<<Chess as Variant>::DefaultKind>::of(&root).material_key();
    let both = [own, header.endings[0]];
    (header.moves, header.positions) = (0, 0);
    for (endings, valid) in [(&both[..1], false), (&both, true)] {
        header.endings = endings.to_vec();
        let proof = encode(&header, &[]).unwrap();
        fs::write(dir.join("proof.pvr"), &proof).unwrap();
        check(&dir, "all", json!(valid));
        let opened = open::<<Chess as Variant>::DefaultKind>(&proof, &tables);
        assert_eq!(opened.is_ok(), valid);
    }
    fs::remove_dir_all(dir).unwrap();
}

/// A set that has every table of six pieces is named too, so a proof can be checked with
/// only those that it takes and the smaller ones.
#[test]
fn a_proof_names_tables_of_six_pieces() {
    let dir = folder("six");
    let table = |name: &String| table::<Chess>(name, [4, 0]);
    let five: Vec<Table> = endings(5).iter().map(table).collect();
    let all: Vec<Table> = endings(6).iter().map(table).collect();
    assert_eq!(all.len(), five.len() + 365);
    let ending = "KRPPPvK".to_owned();
    write::<Chess>(&dir, "all", &all);
    write::<Chess>(&dir, "few", &[&five[..], &[table(&ending)]].concat());
    write::<Chess>(&dir, "five", &five);

    let proof = prove(&dir, "7k/8/8/8/3n4/8/PPP5/K2R4 w - - 0 1", "all");
    let header = header(&proof);
    let named = [&header["tablebases"], &header["endings"]];
    assert_eq!(named, [&json!(5), &json!([ending])], "{header}");
    check(&dir, "all", json!(true));
    check(&dir, "few", json!(true));
    let missing = check(&dir, "five", json!(null));
    assert!(missing.contains("it needs KRPPPvK.rtbw"), "{missing}");
    fs::remove_dir_all(dir).unwrap();
}

/// Writes a proof again as `refine` does, with lines ended by these verdicts.
fn again<K: Walked>(
    proof: &[u8],
    tables: &impl Verdicts<K::Shakmaty>,
    decides: &Decides<'_, K>,
    path: PathBuf,
) -> Result<(), String> {
    let (header, indices) = decode(proof)?;
    let (root, attacker, moves) = strategy::<K>(&header, &indices, tables)?;
    refine::write(&root, attacker, Some(decides), &path, &moves)
}

/// Whatever tables a search has, its proofs pass with those and with all. Where some of
/// those are missing a check may not be able to tell, but calls no proof wrong. Those of
/// earlier versions pass with all once they are written again.
#[test]
fn a_proof_passes_with_more_tables() {
    fn check<G: Game<DefaultKind: Walked>>(seed: u64, missing: [usize; 3])
    where
        Syzygy<G>: Verdicts<G>,
    {
        let mut random = Random(seed);
        let dir = folder(&format!("{}-{seed}", G::GAME));
        let all = all_tables::<G>(&mut random);
        let some = some_tables(&all, &mut random, missing);
        write::<G>(&dir, "all", &all);
        write::<G>(&dir, "some", &some);
        write::<G>(&dir, "fewer", &some_tables(&some, &mut random, [2; 3]));

        let positions = (0..1000).map(|id| {
            let mut sides = ["K", "K"].map(str::to_owned);
            for _ in 0..2 + random.below(5) {
                let piece = PIECES.as_bytes()[random.below(5)].into();
                sides[random.below(2)].push(piece);
            }
            let pos: G = random.position(&sides.join("v"));
            // The tables tell a position only after a capture or a pawn's move.
            let fen = Fen::from_position(&pos, EnPassantMode::Legal).to_string();
            let fen = fen.replace(" 0 1", " 1 1");
            json!({"id": format!("p{id}"), "fen": fen}).to_string()
        });
        let positions: Vec<String> = positions.collect();
        fs::write(dir.join("positions.jsonl"), positions.join("\n")).unwrap();
        let args = ["bench", "positions.jsonl", "--variant", G::GAME];
        let search = ["--guide", "hand", "--nodes", "300", "--memory", "4"];
        let tables = ["--tablebases", "some", "--tablebase-wins"];
        let write = ["--proofs", "proofs", "--out", "found.jsonl"];
        provari(&dir, &[&args[..], &search, &tables, &write].concat());
        let found = fs::read_to_string(dir.join("found.jsonl")).unwrap();
        assert!(!found.contains("error"), "{found}");

        let open_tables = |name| Syzygy::<G>::open(&dir.join(name)).unwrap();
        let (with_some, with_all) = (open_tables("some"), open_tables("all"));
        // Earlier versions took every verdict of the library's, and named no tables.
        let earlier = |pos: &Position<G::DefaultKind>| {
            let win = with_some.verdict(&pos.to_game()?)?;
            let pieces = pos.pieces() as usize;
            let ends = Ends {
                pieces,
                endings: Vec::new(),
            };
            Some(Decided { win, ends })
        };
        for folder in ["earlier", "again"] {
            fs::create_dir(dir.join(folder)).unwrap();
        }
        let (mut proofs, mut named) = (0, 0);
        for entry in fs::read_dir(dir.join("proofs")).unwrap() {
            proofs += 1;
            let name = entry.unwrap().file_name();
            let at = |folder: &str| dir.join(folder).join(&name);
            let proof = fs::read(at("proofs")).unwrap();
            let header = header(&proof);
            let up_to = header["tablebases"].as_u64().unwrap() as usize;
            for ending in header["endings"].as_array().into_iter().flatten() {
                let ending = ending.as_str().unwrap();
                assert!(some.iter().any(|(name, _)| name == ending), "{header}");
                assert!(ending.len() - 1 > up_to, "{header}");
            }
            named += usize::from(header["provari"] == 4);
            // The prover's own tools read it the same.
            open::<G::DefaultKind>(&proof, &with_all).unwrap();

            again(&proof, &with_some, &earlier, at("earlier")).unwrap();
            let proof = fs::read(at("earlier")).unwrap();
            let decides = |pos: &Position<G::DefaultKind>| with_some.decides(pos);
            again(&proof, &with_some, &decides, at("again")).unwrap();
        }
        // How many are valid, and how many can't be told.
        let checked = |folder: &str, tables: &str| {
            let proofs = fs::read_dir(dir.join(folder)).unwrap();
            let proofs = proofs.map(|entry| entry.unwrap().path().display().to_string());
            let proofs: Vec<_> = proofs.collect();
            let mut args = vec!["check", "--tablebases", tables];
            args.extend(proofs.iter().map(String::as_str));
            let checked = provari(&dir, &args);
            [json!(true), Value::Null].map(|told| {
                let told = checked.iter().filter(|checked| checked["valid"] == told);
                told.count()
            })
        };

        for (folder, tables) in [
            ("proofs", "some"),
            ("proofs", "all"),
            ("earlier", "some"),
            ("again", "some"),
            ("again", "all"),
        ] {
            assert_eq!(checked(folder, tables), [proofs, 0], "{folder} {tables}");
        }
        let [valid, untold] = checked("proofs", "fewer");
        assert_eq!(valid + untold, proofs);
        assert!(named > 0 && untold > 0, "{named} {untold}");
        fs::remove_dir_all(dir).unwrap();
    }
    for (seed, missing) in [(1, [0, 0, 5]), (2, [0, 4, 6]), (3, [3, 3, 3])] {
        check::<Chess>(seed, missing);
        check::<Atomic>(seed, missing);
    }
}

/// With tables missing, the verdicts that end an earlier proof's lines are those of the
/// checker's library, which can do without a table after a capture that wins. The search
/// and a new proof take a verdict only with the tables of its ending and of all captures,
/// and the proof names them.
#[test]
fn a_verdict_takes_the_tables_of_captures() {
    /// The endings whose tables a position's verdict takes, where every ending of three
    /// pieces has its own.
    fn taken<G: Game>(pos: &G) -> BTreeSet<u64> {
        if pos.board().occupied().count() <= 3 || pos.board().kings().count() < 2 {
            return BTreeSet::new();
        }
        let own = Position::<G::DefaultKind>::of(pos).material_key();
        let after = after_captures(pos);
        after.iter().flat_map(taken).chain([own]).collect()
    }
    fn after_captures<G: Game>(pos: &G) -> Vec<G> {
        after(pos, pos.capture_moves())
    }
    fn after<G: Game>(pos: &G, moves: MoveList) -> Vec<G> {
        let after = moves.into_iter().map(|m| {
            let mut next = pos.clone();
            next.play_unchecked(m);
            next
        });
        after.collect()
    }
    fn check<G: Game>() {
        let mut random = Random(4);
        let all = all_tables::<G>(&mut random);
        let mut files = Memory::default();
        for (name, bytes) in some_tables(&all, &mut random, [0, 3, 3]) {
            files.add(&format!("{name}.{}", G::TBW.ext), bytes);
        }
        let files = Arc::new(files);
        let search = Syzygy::<G>::from_memory(files.clone()).unwrap();
        let mut checker = Tablebase::<G>::with_filesystem(files);
        checker.add_directory(Memory::ROOT).unwrap();
        let has_all = |endings: &BTreeSet<u64>| {
            let mut endings = endings.iter();
            endings.all(|&ending| search.has_material_key(ending))
        };

        let (endings, mut tally, mut passing) = (endings(5), [0; 3], 0);
        for _ in 0..100_000 {
            let ending = &endings[random.below(endings.len())];
            let mut pos: G = random.position(ending);
            // A pawn that can be taken in passing is a capture too.
            let mut stepped = after(&pos, pos.legal_moves()).into_iter();
            if let Some(next) = stepped.find(|next| next.legal_ep_square().is_some()) {
                (pos, passing) = (next, passing + 1);
            }
            let at = Fen::from_position(&pos, EnPassantMode::Legal);
            let at = format!("{} {at}", G::GAME);
            let known = match checker.probe_wdl_after_zeroing(&pos) {
                Ok(wdl) => Some(wdl),
                Err(SyzygyError::MissingTable { .. }) => None,
                Err(error) => panic!("{error}"),
            };
            let earlier = known.map(|wdl| match wdl {
                Wdl::Win => Verdict::Win,
                Wdl::Loss => Verdict::Loss,
                _ => Verdict::Other,
            });
            // Twice, as neither may take what the cache holds of the other for its own.
            for _ in 0..2 {
                assert_eq!(search.probe(&pos), earlier, "{at}");
                for pos in after_captures(&pos).iter().chain([&pos]) {
                    let board = Position::<G::DefaultKind>::of(pos);
                    let told = search.probe_wdl_cached(&board, board.key(), false);
                    assert_eq!(told.is_some(), has_all(&taken(pos)), "{at}");
                }
            }

            let endings = taken(&pos);
            let told = has_all(&endings);
            let win = known.filter(|_| told).and_then(|wdl| match wdl {
                Wdl::Win => Some(true),
                Wdl::Loss => Some(false),
                _ => None,
            });
            let decided = search.decides(&Position::<G::DefaultKind>::of(&pos));
            assert_eq!(decided.as_ref().map(|decided| decided.win), win, "{at}");
            if let Some(decided) = decided {
                assert_eq!(decided.ends.pieces, 3, "{at}");
                assert!(decided.ends.endings.iter().eq(&endings), "{at}");
            }
            tally[usize::from(known.is_some()) + usize::from(told)] += 1;
        }
        assert!(tally.iter().all(|&count| count > 100), "{tally:?}");
        assert!(passing > 10, "{passing}");
    }
    check::<Chess>();
    check::<Atomic>();
}
