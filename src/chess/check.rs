//! Checks proofs of every game provari proves wins in, without the prover's
//! code. The rules come from shakmaty and tablebase verdicts from
//! shakmaty-syzygy.
//!
//! This module shares no code with the rest of provari, in either direction,
//! so that a mistake in the prover's board, search or proofs cannot also hide
//! in the check. It uses nothing from the rest of the crate (a test reads
//! this file to make sure), and only its entry points are visible outside
//! it, `run` and `check_proof`. Keep it that way: a helper both sides need is
//! written twice.
//!
//! Proofs come in the format of `FORMAT.md`, version 2 to 4: a header line of
//! JSON and the attacker's moves in one zstd frame, walked as it describes
//! (`Walker`). From the root, with the header's `moves` attacker moves to
//! spend, the attacker plays the proof's move in each of its positions and
//! every legal defence is followed. Every line must end in the attacker's
//! win: by mate, in Three-check by its third check too, in Atomic by the
//! defender's king exploded, in Antichess by the attacker having no piece or
//! move left, or by a Syzygy win where the proof header and rules allow it;
//! or in a position proven before, or from version 3 on in an image of one. The
//! 50-move limit, a draw or a line with no attacker move left makes the proof
//! invalid; why none of the wins repeats a position, the format tells. Where
//! the attacker wins at once, with a check that wins in two, or has one legal
//! move, nothing is written.
//!
//! `provari check PROOF... [--variant V] [--tablebases DIR] [--workers N]
//! [--seconds S] [--memory MB]` prints a JSON line for each proof, in order,
//! and exits with 1 if any is not shown valid. A valid proof's line gives its
//! variant, root, attacker and length, the attacker positions it proves, and
//! the 50-move counter up to which its root may go (`FORMAT.md`), none for
//! Crazyhouse. `valid` is false for a proof found wrong, or of another
//! variant than `--variant` names, and null for one it cannot check: one that
//! fails after a table was missing, or beyond its limits (`MOST_BYTES` a file,
//! `MOST_MOVES` attacker moves, S seconds a proof, and `MOST_PLACES`
//! positions walked and moves written, or `PLACES_PER_MB` for each MB of
//! `--memory MB`, which the workers share).

use std::cell::OnceCell;
use std::cmp::Reverse;
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use shakmaty::{
    Bitboard, ByRole, CastlingMode, Chess, Color, EnPassantMode, FromSetup, KnownOutcome, Move,
    MoveList, Outcome, Position, PositionError, Role, Setup, Square, attacks,
    fen::Fen,
    packed::PackedSetup,
    variant::{Antichess, Atomic, Crazyhouse, ThreeCheck, Variant},
};
use shakmaty_syzygy::{SyzygyError, Tablebase, Wdl};

/// The stack of a checking thread, for proofs with long lines.
const STACK: usize = 256 << 20;
/// The format's versions that are checked: those from `IMAGES` on know a
/// position by its images too, and those from `NAMED` on name endings.
const VERSIONS: [u64; 3] = [2, IMAGES, NAMED];
const IMAGES: u64 = 3;
const NAMED: u64 = 4;
/// The header's fields, all required, and besides `attacker` where the attacker
/// is not the side to move, and `endings` from version `NAMED` on.
const FIELDS: [&str; 6] = [
    "provari",
    "variant",
    "root",
    "tablebases",
    "moves",
    "positions",
];
/// What a proof may ask of the checker: the file's size, the header's, the
/// attacker moves along a line.
const MOST_BYTES: u64 = 1 << 30;
const MOST_HEADER: usize = 1 << 16;
const MOST_MOVES: u32 = 10_000;
/// The positions a check may walk, and the moves a proof may write, unless
/// `--memory` sets them.
const MOST_PLACES: usize = 50_000_000;
/// The positions a check may walk for each MB of `--memory`: a position takes
/// up to 170 bytes, while the table of those proven doubles, and its move 12.
const PLACES_PER_MB: usize = 5_000;
const _: () = assert!(size_of::<(Place, Proven)>() <= 48);
/// The highest 50-move counter at which a game that has not ended goes on.
const LAST_COUNTER: u32 = 99;

/// What the command line limits a check to.
#[derive(Clone, Copy)]
struct Limits {
    /// The seconds a proof's check may take.
    seconds: Option<f64>,
    /// The positions a proof's walk may prove, and the moves it may write.
    places: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            seconds: None,
            places: MOST_PLACES,
        }
    }
}

/// `provari check PROOF...`: checks each proof, printing a JSON line for
/// each, and returns whether every one is valid, and of the variant named
/// where one is.
pub fn run(args: &[String]) -> Result<bool, String> {
    let mut proofs = Vec::new();
    let mut variant = None;
    let mut directory = None;
    let mut workers: usize = 1;
    let mut memory: Option<usize> = None;
    let mut limits = Limits::default();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--variant" => variant = Some(value()?.clone()),
            "--tablebases" => directory = Some(PathBuf::from(value()?)),
            "--workers" => match value()?.parse() {
                Ok(count) if count >= 1 => workers = count,
                _ => return Err("--workers takes a number from 1".into()),
            },
            "--seconds" => match value()?.parse() {
                Ok(seconds) if (0.0..=1e9).contains(&seconds) => limits.seconds = Some(seconds),
                _ => return Err("bad --seconds".into()),
            },
            "--memory" => match value()?.parse() {
                Ok(megabytes) if megabytes >= 1 => memory = Some(megabytes),
                _ => return Err("--memory takes a number of MB from 1".into()),
            },
            unknown if unknown.starts_with("--") => {
                return Err(format!("unknown option {unknown}: see provari --help"));
            }
            _ => proofs.push(PathBuf::from(arg)),
        }
    }
    if proofs.is_empty() {
        return Err(
            "usage: provari check PROOF... [--variant V] [--tablebases DIR] \
                    [--workers N] [--seconds S] [--memory MB]"
                .into(),
        );
    }
    let workers = workers.min(proofs.len()).max(1);
    if let Some(megabytes) = memory {
        limits.places = (megabytes.saturating_mul(PLACES_PER_MB) / workers).max(1);
    }
    let tables = directory.as_deref().map(open_tables).transpose()?;
    let next = AtomicUsize::new(0);
    let results = Mutex::new((0..proofs.len()).map(|_| None).collect::<Vec<_>>());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            std::thread::Builder::new()
                .stack_size(STACK)
                .spawn_scoped(scope, || {
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(path) = proofs.get(index) else {
                            break;
                        };
                        let checked = check_file(path, tables.as_ref(), limits).and_then(|shown| {
                            match &variant {
                                Some(named) if *named != shown.variant => {
                                    Err(format!("a proof of {}, not of {named}", shown.variant))
                                }
                                _ => Ok(shown),
                            }
                        });
                        results.lock().unwrap()[index] = Some(checked);
                    }
                })
                .expect("cannot start a checking thread");
        }
    });
    let mut every = true;
    for (path, result) in proofs.iter().zip(results.into_inner().unwrap()) {
        let line = verdict(
            &path.display().to_string(),
            result.expect("every proof is checked"),
        );
        every &= line["valid"] == true;
        println!("{line}");
    }
    Ok(every)
}

/// Syzygy WDL tables opened for independent checking across standard chess,
/// Atomic, and Antichess.
#[derive(Default)]
struct CheckTables {
    atomic: Option<Tablebase<Atomic>>,
    chess: Option<Tablebase<Chess>>,
    antichess: Option<Tablebase<Antichess>>,
    /// The names of all files beside them.
    files: HashSet<String>,
}

/// Keep the checker's lazy tables open without retaining a descriptor for
/// every material it has ever probed. Small address spaces use ordinary I/O.
#[cfg(any(unix, windows))]
fn checker_files() -> std::sync::Arc<dyn shakmaty_syzygy::filesystem::Filesystem> {
    #[cfg(target_pointer_width = "64")]
    // SAFETY: As for native search, the user supplies immutable table files
    // on reliable storage for the duration of the command (see USAGE.md).
    let files = unsafe { shakmaty_syzygy::filesystem::MmapFilesystem::new() };
    #[cfg(not(target_pointer_width = "64"))]
    let files = shakmaty_syzygy::filesystem::OsFilesystem::new();
    std::sync::Arc::new(files)
}

/// Opens Syzygy tables in a directory, or in several listed as `PATH` lists
/// them, across standard chess (`.rtbw`), Atomic (`.atbw`), and Antichess
/// (`.gtbw`/`.stbw`). A listed directory without any recognized tables is an
/// error.
#[cfg(any(unix, windows))]
fn open_tables(directories: &Path) -> Result<CheckTables, String> {
    let files = checker_files();
    let mut atomic = Tablebase::<Atomic>::with_filesystem(files.clone());
    let mut chess = Tablebase::<Chess>::with_filesystem(files.clone());
    let mut antichess = Tablebase::<Antichess>::with_filesystem(files);
    let (mut has_atomic, mut has_chess, mut has_antichess) = (false, false, false);
    let mut names = HashSet::new();
    for directory in std::env::split_paths(directories) {
        if directory.as_os_str().is_empty() {
            continue;
        }
        let err = |error: std::io::Error| format!("cannot open {}: {error}", directory.display());
        let a = atomic.add_directory(&directory).map_err(err)?;
        let c = chess.add_directory(&directory).map_err(err)?;
        let g = antichess.add_directory(&directory).map_err(err)?;
        if a == 0 && c == 0 && g == 0 {
            return Err(format!("no Syzygy tables in {}", directory.display()));
        }
        has_atomic |= a > 0;
        has_chess |= c > 0;
        has_antichess |= g > 0;
        for file in fs::read_dir(&directory).map_err(err)? {
            names.extend(file.map_err(err)?.file_name().into_string());
        }
    }
    Ok(CheckTables {
        atomic: has_atomic.then_some(atomic),
        chess: has_chess.then_some(chess),
        antichess: has_antichess.then_some(antichess),
        files: names,
    })
}

#[cfg(not(any(unix, windows)))]
fn open_tables(directories: &Path) -> Result<CheckTables, String> {
    Err(format!(
        "cannot open {}: this build reads no directories",
        directories.display()
    ))
}

/// Checks one proof from its bytes, as `run` checks a file, without its
/// limits on time: the JSON line it would print, named `name`, with Atomic's
/// tables where given. The walk recurses as deep as the proof's lines are
/// long, so a caller with a small stack runs it on a thread of its own.
pub fn check_proof(name: &str, bytes: &[u8], tables: Option<&Tablebase<Atomic>>) -> Value {
    let refs = TableRefs {
        atomic: tables,
        ..TableRefs::default()
    };
    verdict(name, check_bytes(bytes, refs, Limits::default()))
}

#[derive(Clone, Copy, Default)]
struct TableRefs<'a> {
    atomic: Option<&'a Tablebase<Atomic>>,
    chess: Option<&'a Tablebase<Chess>>,
    antichess: Option<&'a Tablebase<Antichess>>,
    files: Option<&'a HashSet<String>>,
}

impl CheckTables {
    fn as_refs(&self) -> TableRefs<'_> {
        TableRefs {
            atomic: self.atomic.as_ref(),
            chess: self.chess.as_ref(),
            antichess: self.antichess.as_ref(),
            files: Some(&self.files),
        }
    }
}

/// What a valid proof shows.
struct Shown {
    variant: String,
    root: String,
    attacker: Color,
    moves: u32,
    /// The attacker positions the walk proved.
    won: u64,
    /// The 50-move counter up to which the root's proof holds, in a game
    /// with the 50-move rule.
    highest: Option<u32>,
}

/// A proof's JSON line: `valid` true with what it proves, or false with why,
/// or null where it could not be checked.
fn verdict(name: &str, result: Result<Shown, String>) -> Value {
    match result {
        Ok(shown) => json!({
            "proof": name,
            "valid": true,
            "variant": shown.variant,
            "root": shown.root,
            "attacker": side(shown.attacker),
            "moves": shown.moves,
            "won_positions": shown.won,
            "highest_counter": shown.highest,
        }),
        Err(error) => {
            let unchecked = error.starts_with("cannot check");
            json!({
                "proof": name,
                "valid": if unchecked { Value::Null } else { json!(false) },
                "error": error,
            })
        }
    }
}

fn side(color: Color) -> &'static str {
    match color {
        Color::White => "white",
        Color::Black => "black",
    }
}

fn check_file(path: &Path, tables: Option<&CheckTables>, limits: Limits) -> Result<Shown, String> {
    let size = fs::metadata(path)
        .map_err(|error| format!("cannot read it: {error}"))?
        .len();
    if size > MOST_BYTES {
        return Err(format!("cannot check: more than {MOST_BYTES} bytes"));
    }
    let bytes = fs::read(path).map_err(|error| format!("cannot read it: {error}"))?;
    let refs = tables.map(CheckTables::as_refs).unwrap_or_default();
    check_bytes(&bytes, refs, limits)
}

/// A proof's header.
struct Header {
    version: u64,
    variant: String,
    root: String,
    attacker: Color,
    /// The most pieces of a position that the tables may decide, whatever its
    /// ending, and the names of the endings with more that they may too.
    tablebases: usize,
    endings: Vec<String>,
    moves: u32,
    positions: u64,
}

/// The name of an ending, as its table's file has it (`KRPvKP`): the side with more
/// pieces first, or else the one with the better ones. Each side has its number of
/// kings, queens, rooks, bishops, knights and pawns.
fn name(mut sides: [[u8; 6]; 2]) -> String {
    sides.sort_unstable_by_key(|side| Reverse((side.iter().sum::<u8>(), *side)));
    let [better, other] = sides.map(|side| {
        let pieces = "KQRBNP".chars().zip(side);
        let pieces = pieces.flat_map(|(piece, count)| std::iter::repeat_n(piece, count.into()));
        pieces.collect::<String>()
    });
    format!("{better}v{other}")
}

/// The name of the ending that a position is of.
fn ending_of<P: Position>(pos: &P) -> String {
    name([Color::White, Color::Black].map(|side| {
        let has = pos.board().material_side(side);
        [
            has.king, has.queen, has.rook, has.bishop, has.knight, has.pawn,
        ]
    }))
}

/// Whether an ending of 7 pieces at most has this name.
fn names_ending(text: &str) -> bool {
    let sides = text.split_once('v').filter(|_| text.len() <= 8);
    sides.is_some_and(|(one, other)| {
        let sides = [one, other].map(|side| {
            let count = |piece| side.matches(piece).count() as u8;
            ['K', 'Q', 'R', 'B', 'N', 'P'].map(count)
        });
        sides.iter().all(|side| side[0] == 1) && name(sides) == text
    })
}

/// The endings that a header names, in alphabetical order, each with more pieces than
/// its `tablebases`.
fn endings(names: &Value, tablebases: usize) -> Option<Vec<String>> {
    let names = names.as_array()?.iter();
    let names = names.map(|name| name.as_str().map(str::to_owned));
    let names = names.collect::<Option<Vec<_>>>()?;
    let right = |name: &String| names_ending(name) && name.len() - 1 > tablebases;
    let right = names.iter().all(right) && names.is_sorted_by(|one, next| one < next);
    (right && !names.is_empty()).then_some(names)
}

fn check_bytes(bytes: &[u8], tables: TableRefs<'_>, limits: Limits) -> Result<Shown, String> {
    let (header, indices) = decode(bytes, limits.places)?;
    if header.moves > MOST_MOVES {
        return Err(format!(
            "cannot check: more than {MOST_MOVES} attacker moves"
        ));
    }
    let deadline = limits
        .seconds
        .map(|seconds| Instant::now() + Duration::from_secs_f64(seconds));
    let walk = Walk {
        header: &header,
        indices: &indices,
        deadline,
        most: limits.places,
    };
    // A name has a letter for each piece, and a `v`.
    let named = header.endings.iter().map(|name| name.len() - 1);
    let pieces = named.fold(header.tablebases, usize::max);
    if pieces > 0
        && !matches!(
            header.variant.as_str(),
            "atomic" | "chess" | "chess960" | "antichess"
        )
    {
        return Err(format!(
            "a bad tablebases: {} proofs have no tables",
            header.variant
        ));
    }
    if let Some(files) = tables.files {
        let atomic = header.variant == "atomic";
        let extension = if atomic { "atbw" } else { "rtbw" };
        let needed = header.endings.iter();
        let needed = needed.map(|name| format!("{name}.{extension}"));
        let missing: Vec<_> = needed.filter(|file| !files.contains(file)).collect();
        if !missing.is_empty() {
            return Err(format!(
                "cannot check: it needs {} (--tablebases DIR)",
                missing.join(", ")
            ));
        }
    }
    let (won, highest) = match header.variant.as_str() {
        "chess" | "chess960" => {
            let chess960 = header.variant == "chess960";
            let probe = |pos: &Chess| {
                tables
                    .chess
                    .map(|tables| tables.probe_wdl_after_zeroing(pos))
            };
            if pieces > 0 {
                if tables
                    .chess
                    .is_none_or(|tables| tables.max_pieces() < pieces)
                {
                    return Err(format!(
                        "cannot check: it needs chess's tablebases of up to {pieces} pieces \
                         (--tablebases DIR)"
                    ));
                }
                walk.run::<Chess>(Some(&probe), true, false, chess960)?
            } else {
                walk.run::<Chess>(None, true, false, chess960)?
            }
        }
        "3check" => walk.run::<ThreeCheck>(None, true, false, false)?,
        "crazyhouse" => walk.run::<Crazyhouse>(None, false, false, false)?,
        "antichess" => {
            let probe = |pos: &Antichess| {
                tables
                    .antichess
                    .map(|tables| tables.probe_wdl_after_zeroing(pos))
            };
            if pieces > 0 {
                if tables
                    .antichess
                    .is_none_or(|tables| tables.max_pieces() < pieces)
                {
                    return Err(format!(
                        "cannot check: it needs Antichess's tablebases of up to {pieces} pieces \
                         (--tablebases DIR)"
                    ));
                }
                walk.run::<Antichess>(Some(&probe), true, true, false)?
            } else {
                walk.run::<Antichess>(None, true, true, false)?
            }
        }
        "atomic" => {
            let probe = |pos: &Atomic| {
                tables
                    .atomic
                    .map(|tables| tables.probe_wdl_after_zeroing(pos))
            };
            if pieces > 0 {
                if tables
                    .atomic
                    .is_none_or(|tables| tables.max_pieces() < pieces)
                {
                    return Err(format!(
                        "cannot check: it needs Atomic's tablebases of up to {pieces} pieces \
                         (--tablebases DIR)"
                    ));
                }
                walk.run::<Atomic>(Some(&probe), true, false, false)?
            } else {
                walk.run::<Atomic>(None, true, false, false)?
            }
        }
        other => return Err(format!("not a proof this version reads: variant {other}")),
    };
    Ok(Shown {
        variant: header.variant,
        root: header.root,
        attacker: header.attacker,
        moves: header.moves,
        won,
        highest,
    })
}

/// A proof's header and moves from the bytes of its file, with at most
/// `most` moves written.
fn decode(bytes: &[u8], most: usize) -> Result<(Header, Vec<u32>), String> {
    let end = bytes
        .iter()
        .take(MOST_HEADER)
        .position(|&byte| byte == b'\n')
        .ok_or("not a proof: no header line")?;
    let head: Value =
        serde_json::from_slice(&bytes[..end]).map_err(|error| format!("not a proof: {error}"))?;
    let fields = head.as_object().ok_or("not a proof: no header")?;
    if !fields.contains_key("provari") {
        return Err("not a proof: a header without provari".into());
    }
    let version = VERSIONS
        .into_iter()
        .find(|&version| head["provari"] == json!(version))
        .ok_or_else(|| format!("not a proof this version reads: {head}"))?;
    let named = usize::from(fields.contains_key("attacker"));
    let lists = version >= NAMED;
    if fields.len() != FIELDS.len() + named + usize::from(lists)
        || !FIELDS.iter().all(|&field| fields.contains_key(field))
    {
        return Err(format!(
            "not a proof: a header without exactly its fields, and attacker where \
             the side to move is not: {head}"
        ));
    }
    let text = |key: &str| head[key].as_str().ok_or(format!("a bad {key}"));
    let number = |key: &str| head[key].as_u64().ok_or(format!("a bad {key}"));
    let root = text("root")?;
    let to_move = match root.split(' ').nth(1) {
        Some("w") => Color::White,
        Some("b") => Color::Black,
        _ => return Err(format!("a bad root: {root}")),
    };
    let attacker = match head.get("attacker").map(|side| side.as_str()) {
        None => to_move,
        Some(Some("white")) => Color::White,
        Some(Some("black")) => Color::Black,
        Some(other) => return Err(format!("a bad attacker: {}", other.unwrap_or("none"))),
    };
    if named == 1 && attacker == to_move {
        return Err("not a proof: the header names the side to move as the attacker".into());
    }
    let variant = text("variant")?;
    let tablebases = usize::try_from(number("tablebases")?)
        .ok()
        .filter(|&pieces| pieces <= 32)
        .ok_or("a bad tablebases")?;
    let header = Header {
        version,
        variant: variant.to_owned(),
        root: root.to_owned(),
        attacker,
        tablebases,
        endings: if lists {
            // Antichess's tables end a line only where every ending has its own.
            let names = endings(&head["endings"], tablebases);
            let names = names.filter(|_| variant != "antichess");
            names.ok_or("a bad endings")?
        } else {
            Vec::new()
        },
        moves: u32::try_from(number("moves")?).map_err(|_| "a bad moves")?,
        positions: number("positions")?,
    };
    if header.positions > most as u64 {
        return Err(format!("cannot check: more than {most} moves written"));
    }
    // Read as a stream, so that memory follows the data rather than the
    // header: a move takes at most five bytes, and anything longer is not a
    // proof.
    let damaged = |error: std::io::Error| format!("a damaged proof: {error}");
    let mut frame = zstd::stream::read::Decoder::with_buffer(&bytes[end + 1..])
        .map_err(damaged)?
        .single_frame();
    let mut body = Vec::new();
    (&mut frame)
        .take(header.positions.saturating_mul(5).saturating_add(1))
        .read_to_end(&mut body)
        .map_err(damaged)?;
    if !frame.finish().is_empty() {
        return Err("a damaged proof: not one whole zstd frame".into());
    }
    let mut indices = Vec::with_capacity(body.len().min(header.positions as usize));
    let mut value = 0u64;
    let mut shift = 0;
    for byte in body {
        if byte == 0 && shift > 0 {
            return Err("a damaged proof: a move not in its shortest form".into());
        }
        value |= u64::from(byte & 127) << shift;
        if byte < 128 {
            indices.push(u32::try_from(value).map_err(|_| "a damaged proof: a move too large")?);
            (value, shift) = (0, 0);
        } else {
            shift += 7;
            if shift > 28 {
                return Err("a damaged proof: a move too large".into());
            }
        }
    }
    if shift > 0 || indices.len() as u64 != header.positions {
        return Err("a damaged proof: its moves do not match its header".into());
    }
    Ok((header, indices))
}

/// How a game stands by its rules, the 50-move counter and repetitions aside.
#[derive(Debug, PartialEq, Eq)]
enum Game {
    Open,
    Won(Color),
    Drawn,
}

/// How the game stands in a position whose legal moves number `moves`.
fn game<P: Position>(pos: &P, moves: usize) -> Game {
    match pos.variant_outcome() {
        Outcome::Known(KnownOutcome::Decisive { winner }) => return Game::Won(winner),
        Outcome::Known(KnownOutcome::Draw) => return Game::Drawn,
        Outcome::Unknown => {}
    }
    if moves > 0 {
        Game::Open
    } else if pos.is_check() {
        Game::Won(!pos.turn())
    } else {
        Game::Drawn
    }
}

/// How an Antichess position whose legal moves number `moves` stands: won
/// by the side to move without a piece or a move, as shakmaty's outcome
/// has it (`game`), which lists the moves again to tell; drawn where
/// `locked`.
fn antichess_game<P: Position>(pos: &P, moves: usize) -> Game {
    if moves == 0 {
        Game::Won(pos.turn())
    } else if locked(pos) {
        Game::Drawn
    } else {
        Game::Open
    }
}

/// Whether Lichess draws an Antichess position on its material: nothing but
/// bishops and pawns on the board, each side with a bishop and all of its
/// bishops on squares of one shade, the other side's on the other shade, and
/// every pawn on its own bishops' shade with a pawn on the square ahead of
/// it, and no en passant capture to make. Then no piece can ever be taken.
fn locked<P: Position>(pos: &P) -> bool {
    let board = pos.board();
    let men = || {
        Square::ALL
            .into_iter()
            .filter_map(|square| board.piece_at(square).map(|piece| (square, piece)))
    };
    // Whether each side's bishops stand on light squares: Black's, White's.
    let mut light: [Option<bool>; 2] = [None, None];
    for (square, piece) in men() {
        match piece.role {
            Role::Pawn => {}
            Role::Bishop => {
                let shade = &mut light[piece.color as usize];
                if shade.is_some_and(|light| light != square.is_light()) {
                    return false;
                }
                *shade = Some(square.is_light());
            }
            _ => return false,
        }
    }
    let [Some(black), Some(white)] = light else {
        return false;
    };
    if black == white {
        return false;
    }
    let stuck = men().all(|(square, piece)| {
        if piece.role != Role::Pawn {
            return true;
        }
        let (own, step) = match piece.color {
            Color::White => (white, 8),
            Color::Black => (black, -8),
        };
        let ahead = square.offset(step).and_then(|ahead| board.role_at(ahead));
        square.is_light() == own && ahead == Some(Role::Pawn)
    });
    stuck && pos.ep_square(EnPassantMode::Legal).is_none()
}

/// Whether an Antichess position could reach Lichess's `locked` draw (where
/// Giveaway Syzygy plays on and may score a corner-trapped bishop as a win).
/// Kept independent of the prover so `check` shares no code with it.
fn may_reach_locked<P: Position>(pos: &P) -> bool {
    let board = pos.board();
    let occupied = board.occupied();
    let count = occupied.count();
    let white = board.white();
    let black = board.black();
    if count < 4 || white.count() < 2 || black.count() < 2 {
        return false;
    }
    let pawns = board.pawns();
    let wp = pawns & white;
    let bp = pawns & black;
    if wp.is_empty() || bp.is_empty() {
        return false;
    }
    if count == 4 {
        return occupied == (board.bishops() | pawns)
            && wp.into_iter().any(|w| {
                bp.into_iter()
                    .any(|b| b.file() == w.file() && b.rank() > w.rank())
            });
    }
    true
}

/// A position without its move counters: the en passant square counts only when
/// taking there is legal.
fn uncounted<P: Position>(pos: &P) -> Setup {
    let mut setup = pos.to_setup(EnPassantMode::Legal);
    setup.halfmoves = 0;
    setup.fullmoves = std::num::NonZeroU32::MIN;
    setup
}

/// The one of a position's images that stands for all of them: the board as it is
/// while a side may castle; as it is or mirrored left to right with a pawn on it,
/// or one to come from a pocket; and any of the eight ways without one.
fn image(mut setup: Setup) -> Setup {
    let held = setup.pockets.unwrap_or_default();
    // A promoted piece goes to a pocket as a pawn.
    let pawns = setup.board.pawns() | setup.promoted;
    let ways = if setup.castling_rights.any() {
        1
    } else if pawns.any() || held.white.pawn > 0 || held.black.pawn > 0 {
        2
    } else {
        8
    };
    let (role, color) = setup.board.clone().into_bitboards();
    let parts = [
        role.pawn,
        role.knight,
        role.bishop,
        role.rook,
        role.queen,
        role.king,
        color.white,
        setup.promoted,
        setup.ep_square.map_or(Bitboard::EMPTY, Bitboard::from),
    ];
    let way = (0..ways)
        .min_by_key(|&way| parts.map(|squares| turned(squares, way)))
        .unwrap_or(0);
    if way & 1 != 0 {
        setup.board.flip_horizontal();
    }
    if way & 2 != 0 {
        setup.board.flip_vertical();
    }
    if way & 4 != 0 {
        setup.board.flip_diagonal();
    }
    setup.promoted = turned(setup.promoted, way);
    // Only the mirror image is left with an en passant square.
    if way == 1 {
        setup.ep_square = setup.ep_square.map(Square::flip_horizontal);
    }
    setup
}

/// Squares on the board mirrored left to right, then up and down, then along
/// the diagonal, each as `way` says.
fn turned(mut squares: Bitboard, way: u8) -> Bitboard {
    if way & 1 != 0 {
        squares = squares.flip_horizontal();
    }
    if way & 2 != 0 {
        squares = squares.flip_vertical();
    }
    if way & 4 != 0 {
        squares = squares.flip_diagonal();
    }
    squares
}

/// A position as the walk's table keeps it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Place {
    /// shakmaty's packed form, which tells all positions of a game apart: 26
    /// bytes at most with 32 pieces, and in Crazyhouse 40.
    Packed([u8; PACKED]),
    /// A position whose packed form takes more, as Crazyhouse's with promoted
    /// pieces can, or that has none.
    Whole(Box<Setup>),
}

/// The bytes of a packed position, with which a `Place` takes 32.
const PACKED: usize = 31;

fn place(setup: Setup) -> Place {
    let packed = if setup.pockets.is_some() {
        PackedSetup::pack_variant(&setup, Variant::Crazyhouse)
    } else if setup.remaining_checks.is_some() {
        PackedSetup::pack_variant(&setup, Variant::ThreeCheck)
    } else {
        PackedSetup::pack_standard(&setup)
    };
    // The bytes left out are zeros, as the packed form has them too.
    if let Ok(packed) = &packed
        && let Some(rest) = PACKED.checked_sub(packed.as_bytes().len())
    {
        let mut bytes = [0; PACKED];
        bytes[..PACKED - rest].copy_from_slice(packed.as_bytes());
        return Place::Packed(bytes);
    }
    Place::Whole(Box::new(setup))
}

fn show<P: Position>(pos: &P) -> String {
    Fen::from_position(pos, EnPassantMode::Legal).to_string()
}

/// A move's square number: the square it leaves, a drop counting as one
/// after the last, then the square it reaches, then its promotion, or a
/// drop's piece.
fn number(m: Move) -> u32 {
    let from = m.from().map_or(64, |square| square as u32);
    let piece = match m {
        Move::Put { role, .. } => role as u32 - 1,
        _ => m.promotion().map_or(0, |role| role as u32 - 1),
    };
    (from * 64 + m.to() as u32) * 8 + piece
}

/// A position's legal moves by square number.
fn in_order<P: Position>(pos: &P) -> MoveList {
    let mut moves = pos.legal_moves();
    moves.sort_unstable_by_key(|&m| number(m));
    moves
}

fn after<P: Position + Clone>(pos: &P, m: Move) -> P {
    let mut next = pos.clone();
    next.play_unchecked(m);
    next
}

/// Whether the side to move has a legal step of its king onto an empty square: one
/// that no piece attacks once the king has left. A check that leaves one is no mate,
/// which spares the list of the replies to most checks.
fn steps_away<P: Position>(pos: &P) -> bool {
    let (board, side) = (pos.board(), pos.turn());
    let Some(king) = board.king_of(side) else {
        return false;
    };
    let occupied = board.occupied();
    let left = occupied.without(king);
    (attacks::king_attacks(king) & !occupied)
        .into_iter()
        .any(|to| pos.king_attackers(to, !side, left).is_empty())
}

/// Which of a position's moves may win at once, told before they are played: all but
/// the quiet ones that give no check. A quiet move that gives one attacks the king
/// from where it lands, or uncovers a line by leaving a square that the king sees
/// along it. In Atomic it may also be a king that wards checks off by touching the
/// other one, which sees that square too.
fn may_win<P: Position>(pos: &P) -> impl Fn(Move) -> bool + use<P> {
    let (board, side) = (pos.board(), pos.turn());
    let king = board.king_of(!side);
    // What the other side's king sees as a piece of each role, which is where such a
    // piece attacks it from.
    let sees = ByRole::new_with(|role: Role| {
        king.map_or(Bitboard::FULL, |king| {
            attacks::attacks(king, role.of(!side), board.occupied())
        })
    });
    move |m| match m {
        Move::Normal {
            role,
            from,
            capture: None,
            to,
            promotion: None,
        } => sees[role].contains(to) || sees.queen.contains(from),
        Move::Put { role, to } => sees[role].contains(to),
        _ => true,
    }
}

/// A position's hash, word by word: quicker than the standard library's
/// hasher, and a collision costs only time, as the tables compare whole
/// positions.
#[derive(Default)]
struct Mix(u64);

impl Mix {
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl std::hash::Hasher for Mix {
    fn finish(&self) -> u64 {
        let mut hash = self.0;
        hash ^= hash >> 33;
        hash = hash.wrapping_mul(0xff51_afd7_ed55_8ccd);
        hash ^ (hash >> 33)
    }

    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.add(u64::from_le_bytes(word));
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.add(value.into());
    }

    fn write_u16(&mut self, value: u16) {
        self.add(value.into());
    }

    fn write_u32(&mut self, value: u32) {
        self.add(value.into());
    }

    fn write_u64(&mut self, value: u64) {
        self.add(value);
    }

    fn write_usize(&mut self, value: usize) {
        self.add(value as u64);
    }
}

type Fast = std::hash::BuildHasherDefault<Mix>;

/// Reads a tablebase verdict for the side to move, or why none is given.
type Probe<'a, P> = &'a dyn Fn(&P) -> Option<Result<Wdl, SyzygyError>>;

/// What every game's walk of a proof shares.
struct Walk<'a> {
    header: &'a Header,
    indices: &'a [u32],
    deadline: Option<Instant>,
    /// The most attacker positions the walk may prove.
    most: usize,
}

impl Walk<'_> {
    /// Walks the proof from its root, in a game with the 50-move rule or
    /// without (`fifty`), Antichess or not, with the tables where the proof
    /// may end lines at them: the attacker positions it proved and the
    /// counter up to which the root may go. Chess960's root castles by its
    /// rule (`chess960`), where its castling rights are Chess960's as
    /// shakmaty reads them; every other game's castles from the corners.
    fn run<P: Position + FromSetup + Clone>(
        &self,
        probe: Option<Probe<'_, P>>,
        fifty: bool,
        antichess: bool,
        chess960: bool,
    ) -> Result<(u64, Option<u32>), String> {
        let fen: Fen = self
            .header
            .root
            .parse()
            .map_err(|error| format!("a bad root: {error}"))?;
        let mode = if chess960 {
            CastlingMode::detect(fen.as_setup())
        } else {
            CastlingMode::Standard
        };
        let root: P = fen
            .into_position(mode)
            .or_else(PositionError::ignore_too_much_material)
            .map_err(|error| format!("a bad root: {error}"))?;
        let mut walker = Walker {
            attacker: self.header.attacker,
            fifty,
            antichess,
            probe,
            pieces: self.header.tablebases,
            endings: &self.header.endings,
            images: self.header.version >= IMAGES,
            indices: self.indices,
            read: 0,
            proven: HashMap::default(),
            won: 0,
            deadline: self.deadline,
            most: self.most,
            missing: OnceCell::new(),
        };
        // Where the search had a table that is missing here, the proof has no move. So
        // what fails after that does not show the proof wrong.
        let holds = self
            .whole(&mut walker, &root)
            .map_err(|error| walker.missing.take().unwrap_or(error))?;
        Ok((walker.won, fifty.then_some(holds.min(LAST_COUNTER))))
    }

    /// Walks all of the proof: the counter up to which the root's win holds.
    fn whole<P: Position + Clone>(
        &self,
        walker: &mut Walker<'_, P>,
        root: &P,
    ) -> Result<u32, String> {
        let (length, holds) = if root.turn() == self.header.attacker {
            walker.attacks(root, self.header.moves)?
        } else {
            walker.defends(root, self.header.moves)?
        };
        if walker.read != self.indices.len() {
            return Err(format!(
                "the walk reads {} of the {} moves written",
                walker.read,
                self.indices.len()
            ));
        }
        if length != self.header.moves {
            return Err(format!(
                "the proof's length is {length}, not the header's {}",
                self.header.moves
            ));
        }
        Ok(holds)
    }
}

/// A position's length, and the 50-move counter up to which its proof
/// holds.
type Found = (u32, u32);

/// A win of a position, and then its others, in the order proven. Most
/// positions are proven once. Neither counter is past `LAST_COUNTER`.
struct Proven {
    /// The 50-move counter up to which the walk takes it: up to which it holds,
    /// and in version 2 the one it was proven at.
    up_to: u8,
    holds: u8,
    length: u32,
    more: Option<Box<Proven>>,
}

struct Walker<'a, P> {
    attacker: Color,
    /// Whether the game has the 50-move rule.
    fifty: bool,
    /// Whether the game is Antichess, drawn on its material as `locked` says.
    antichess: bool,
    /// The tables, where the proof may end lines at them, the most pieces it
    /// lets them decide, and the endings with more.
    probe: Option<Probe<'a, P>>,
    pieces: usize,
    endings: &'a [String],
    /// Whether a position is proven with its images.
    images: bool,
    indices: &'a [u32],
    /// The written moves read so far.
    read: usize,
    /// The wins of each attacker position proven.
    proven: HashMap<Place, Proven, Fast>,
    /// The attacker positions proved.
    won: u64,
    deadline: Option<Instant>,
    most: usize,
    /// Which verdict was first asked for without the table to tell it.
    missing: OnceCell<String>,
}

impl<P: Position + Clone> Walker<'_, P> {
    /// A position's 50-move counter: 0 in a game without the rule.
    fn counter(&self, pos: &P) -> u32 {
        if self.fifty { pos.halfmoves() } else { 0 }
    }

    /// How the game stands in a position whose legal moves number `moves`,
    /// by this walk's game. In Antichess the side to move wins without a
    /// piece or a move, as shakmaty's outcome has it, which is read from
    /// `moves` rather than from the moves listed again.
    fn stands(&self, pos: &P, moves: usize) -> Game {
        if self.antichess {
            antichess_game(pos, moves)
        } else {
            game(pos, moves)
        }
    }

    /// Whether the attacker's move just played, reaching `next`, won at
    /// once. Only a check that the king cannot step away from mates, and what
    /// a variant says of a position does not wait for the count, so the
    /// replies of other positions are not listed. An Antichess move never
    /// wins at once: the game is won by the side to move, here the defender.
    fn won_at_once(&self, next: &P, check: bool) -> bool {
        if self.antichess {
            return false;
        }
        let moves = if check && !steps_away(next) {
            next.legal_moves().len()
        } else {
            1
        };
        self.stands(next, moves) == Game::Won(self.attacker)
    }

    /// Whether the game is open in a position whose legal moves number
    /// `moves`, within the 50-move limit.
    fn open(&self, pos: &P, moves: usize) -> bool {
        self.stands(pos, moves) == Game::Open && self.counter(pos) <= LAST_COUNTER
    }

    /// Whether the proof lets the tables decide a position: one of at most the
    /// header's pieces, or of an ending that it names. As a verdict takes in what
    /// captures win, each has to lead to another such position.
    fn tells(&self, pos: &P) -> bool {
        pos.board().occupied().count() <= self.pieces
            || self.endings.contains(&ending_of(pos))
                && pos.capture_moves().into_iter().all(|capture| {
                    let next = after(pos, capture);
                    let kings = next.board().kings();
                    // The bare kings take no table, nor a king that exploded.
                    kings == next.board().occupied() || kings.count() < 2 || self.tells(&next)
                })
    }

    /// The tables' verdict for the side to move, where the proof lets them
    /// decide, with the counter at 0 and no castling rights. None where a table
    /// is missing: the line then goes on by the proof's moves. A table that
    /// cannot be read stops the check.
    fn verdict(&self, pos: &P) -> Result<Option<Wdl>, String> {
        let Some(probe) = self.probe else {
            return Ok(None);
        };
        if pos.halfmoves() != 0
            || pos.castles().any()
            || !self.tells(pos)
            || (self.antichess && may_reach_locked(pos))
        {
            return Ok(None);
        }
        let error = match probe(pos) {
            Some(Ok(wdl)) => return Ok(Some(wdl)),
            Some(Err(error)) => error,
            None => return Err("cannot check: no tables".into()),
        };
        let told = || {
            format!(
                "cannot check: no tablebase verdict for {}: {error}",
                show(pos)
            )
        };
        if matches!(error, SyzygyError::MissingTable { .. }) {
            self.missing.get_or_init(told);
            Ok(None)
        } else {
            Err(told())
        }
    }

    /// The counter up to which a position's proof holds through its move to
    /// `next`, whose own proof holds up to `holds`: the last after a capture
    /// or pawn move, which resets the counter, and otherwise one below
    /// `holds`, as `next`'s counter is one above.
    fn through(&self, next: &P, holds: u32) -> u32 {
        if self.counter(next) == 0 {
            LAST_COUNTER
        } else {
            holds.saturating_sub(1)
        }
    }

    /// A position with the attacker to move, with `budget` attacker moves to
    /// spend.
    fn attacks(&mut self, pos: &P, budget: u32) -> Result<Found, String> {
        let counter = self.counter(pos);
        let setup = uncounted(pos);
        let place = place(if self.images { image(setup) } else { setup });
        // The shortest win, and of those as short the one that holds furthest, in
        // version 2 the first. A position with a win is open, and within the 50-move
        // limit wherever the win may be taken, so neither is asked before.
        let known = std::iter::successors(self.proven.get(&place), |proven| proven.more.as_deref())
            .filter(|proven| u32::from(proven.up_to) >= counter && proven.length <= budget)
            .min_by_key(|proven| (proven.length, self.images.then_some(Reverse(proven.holds))));
        if let Some(proven) = known {
            return Ok((proven.length, proven.holds.into()));
        }
        let legal = pos.legal_moves();
        match self.stands(pos, legal.len()) {
            // Won even if this reply took the counter past the last one.
            Game::Won(winner) if winner == self.attacker => return Ok((0, LAST_COUNTER + 1)),
            Game::Open => {}
            _ => return Err(format!("{}: the game ends before the win", show(pos))),
        }
        if counter > LAST_COUNTER {
            return Err(format!("{}: past the 50-move limit", show(pos)));
        }
        if self.won.is_multiple_of(1024)
            && self
                .deadline
                .is_some_and(|deadline| Instant::now() > deadline)
        {
            return Err("cannot check: it takes longer than the time allowed".into());
        }
        if self.won >= self.most as u64 {
            return Err(format!("cannot check: more than {} positions", self.most));
        }
        let found = self.proves(pos, &legal, budget)?;
        self.won += 1;
        let (length, holds) = found;
        let proven = Proven {
            up_to: if self.images { holds } else { counter } as u8,
            holds: holds as u8,
            length,
            more: None,
        };
        match self.proven.entry(place) {
            Entry::Occupied(first) => {
                let mut last = &mut first.into_mut().more;
                while let Some(next) = last {
                    last = &mut next.more;
                }
                *last = Some(Box::new(proven));
            }
            Entry::Vacant(first) => {
                first.insert(proven);
            }
        }
        Ok(found)
    }

    /// An attacker position not proven before: settled where it can be,
    /// else by its move.
    fn proves(&mut self, pos: &P, legal: &MoveList, budget: u32) -> Result<Found, String> {
        if self.verdict(pos)? == Some(Wdl::Win) {
            return Ok((0, 0));
        }
        if budget == 0 {
            return Err(format!("{}: its line has no move left", show(pos)));
        }
        // The checks first, each group by square number: each key holds the check
        // (0 for one), the square number and the place in the list. A square number
        // takes 16 bits, a place 9.
        let mut order = [0u32; 512];
        let order = &mut order[..legal.len()];
        let may_win = may_win(pos);
        for (at, (key, &m)) in order.iter_mut().zip(legal).enumerate() {
            let mut check = false;
            if !self.antichess && may_win(m) {
                let next = after(pos, m);
                check = next.is_check();
                if self.won_at_once(&next, check) {
                    return Ok((1, LAST_COUNTER));
                }
            }
            *key = u32::from(!check) << 25 | number(m) << 9 | at as u32;
        }
        order.sort_unstable();
        let reached = |key: u32| after(pos, legal[(key & 0x1ff) as usize]);
        for &key in order.iter().take_while(|&&key| key >> 25 == 0) {
            let next = reached(key);
            if let Some((length, holds)) = self.wins_in_two(&next)?
                && length <= budget
            {
                return Ok((length, self.through(&next, holds)));
            }
        }
        let next = if let [only] = *order {
            reached(only)
        } else {
            let index = *self
                .indices
                .get(self.read)
                .ok_or("the proof's moves run out")? as usize;
            self.read += 1;
            let Some(&key) = order.get(index) else {
                let count = order.len();
                return Err(format!("{}: move {index} of {count}", show(pos)));
            };
            reached(key)
        };
        let (length, holds) = self.defends(&next, budget - 1)?;
        Ok((1 + length, self.through(&next, holds)))
    }

    /// Whether a check, reaching `pos`, leaves the defender lost at once
    /// whatever it does: lost by the tables, or every defence reaching a
    /// tablebase win or a position where a move wins at once; and the
    /// check's length then, with the counter up to which that holds. Its lists of
    /// moves stay out of the frames of the walk, which a long line stacks up.
    #[inline(never)]
    fn wins_in_two(&self, pos: &P) -> Result<Option<Found>, String> {
        let replies = pos.legal_moves();
        if !self.open(pos, replies.len()) {
            return Ok(None);
        }
        if self.verdict(pos)? == Some(Wdl::Loss) {
            return Ok(Some((1, 0)));
        }
        let (mut longest, mut holds) = (0, LAST_COUNTER);
        for reply in replies {
            let next = after(pos, reply);
            let answers = next.legal_moves();
            if !self.open(&next, answers.len()) {
                return Ok(None);
            }
            if self.verdict(&next)? == Some(Wdl::Win) {
                continue;
            }
            // Captures first: most wins at once are, and they are quick to
            // tell, where a mate takes the replies.
            let may_win = may_win(&next);
            let answers = answers.iter().filter(|&&answer| may_win(answer));
            let captures = answers.clone().filter(|m| m.is_capture());
            let quiet = answers.filter(|m| !m.is_capture());
            let wins = captures.chain(quiet).any(|&answer| {
                let last = after(&next, answer);
                let check = last.is_check();
                self.won_at_once(&last, check)
            });
            if !wins {
                return Ok(None);
            }
            longest = 1;
            holds = holds.min(self.through(&next, LAST_COUNTER));
        }
        Ok(Some((1 + longest, holds)))
    }

    /// A position with the defender to move, where the attacker positions
    /// after its replies each have `budget` attacker moves to spend: its
    /// length is the longest of theirs.
    fn defends(&mut self, pos: &P, budget: u32) -> Result<Found, String> {
        let replies = in_order(pos);
        match self.stands(pos, replies.len()) {
            Game::Won(winner) if winner == self.attacker => return Ok((0, LAST_COUNTER)),
            Game::Open => {}
            _ => return Err(format!("{}: the game ends without the win", show(pos))),
        }
        if self.counter(pos) > LAST_COUNTER {
            return Err(format!("{}: past the 50-move limit", show(pos)));
        }
        if self.verdict(pos)? == Some(Wdl::Loss) {
            return Ok((0, 0));
        }
        let (mut longest, mut holds) = (0, LAST_COUNTER);
        for reply in replies {
            let next = after(pos, reply);
            let (length, after) = self.attacks(&next, budget)?;
            longest = longest.max(length);
            holds = holds.min(self.through(&next, after));
        }
        Ok((longest, holds))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use shakmaty::{Chess, Color, Position, Square};
    use shakmaty_syzygy::{Material, Metric, SyzygyError, Wdl};

    use super::check_proof;
    use crate::board::{self, Atom};
    use crate::chess::format::{Walked, Written, ordered, write};
    use crate::chess::position::{Anti, Crazy, Position as Board, Standard, ThreeChecks};
    use crate::chess::{Game, listed, packed, parse_fen, parse_uci};

    /// A proof of `root` that plays `line`'s move in each attacker position
    /// it names, by the position's FEN without its counters.
    fn proof(root: &str, attacker: Color, most: u32, line: &[(&str, &str)]) -> Written {
        let root: Chess = parse_fen(root).unwrap();
        write::<Standard>(&root, attacker, most, None, |pos, _, _| {
            let fen = pos.fen();
            let short: Vec<&str> = fen.split(' ').take(4).collect();
            let (_, m) = line.iter().find(|(at, _)| *at == short.join(" "))?;
            named(pos, m)
        })
        .unwrap()
    }

    /// A position's move by its name in UCI.
    fn named<K: Walked>(pos: &Board<K>, uci: &str) -> Option<board::Move> {
        parse_uci(&pos.to_game()?, uci).ok().map(packed)
    }

    /// An attacker position's moves in a proof's order: the checks, then the
    /// others, each in square order.
    fn attacking<P: Position + Clone>(pos: &P) -> Vec<shakmaty::Move> {
        let checks = |&m: &shakmaty::Move| super::after(pos, m).is_check();
        let (mut first, mut rest): (Vec<_>, Vec<_>) =
            ordered(&pos.legal_moves()).into_iter().partition(checks);
        first.append(&mut rest);
        first
    }

    fn checked(bytes: &[u8]) -> serde_json::Value {
        // Deep lines are not at stake here, so the test's own stack does.
        check_proof("proof", bytes, None)
    }

    fn decode(bytes: &[u8]) -> Result<(super::Header, Vec<u32>), String> {
        super::decode(bytes, super::MOST_PLACES)
    }

    /// A proof's file with these moves instead, under its own header but for
    /// what `edit` changes of it.
    fn rewritten(bytes: &[u8], indices: &[u32], edit: impl Fn(&mut serde_json::Value)) -> Vec<u8> {
        let end = bytes.iter().position(|&byte| byte == b'\n').unwrap();
        let mut header: serde_json::Value = serde_json::from_slice(&bytes[..end]).unwrap();
        header["positions"] = serde_json::json!(indices.len());
        edit(&mut header);
        let mut body = Vec::new();
        for &index in indices {
            let mut value = index;
            while value >= 128 {
                body.push((value & 127) as u8 | 128);
                value >>= 7;
            }
            body.push(value as u8);
        }
        let mut compressor = zstd::bulk::Compressor::new(3).unwrap();
        compressor.include_checksum(true).unwrap();
        let mut file = header.to_string().into_bytes();
        file.push(b'\n');
        file.extend(compressor.compress(&body).unwrap());
        file
    }

    /// King and rook against king: 1. Kf7 Kh7 2. Rh1 mate. Neither check,
    /// Ra8 or Rh1, wins in two, so the root's move is written.
    const TWO: &str = "7k/8/5K2/8/8/8/8/R7 w - - 0 1";
    const TWO_LINE: [(&str, &str); 1] = [("7k/8/5K2/8/8/8/8/R7 w - -", "f6f7")];

    #[test]
    fn a_written_proof_is_valid() {
        let written = proof(TWO, Color::White, 2, &TWO_LINE);
        assert_eq!(written.header.moves, 2);
        // The root's move is written; the mate after Kh7 is found, not read.
        assert_eq!(written.header.positions, 1);
        assert_eq!(written.walked, 2);
        let line = checked(&written.bytes);
        assert_eq!(line["valid"], true, "{line}");
        assert_eq!(line["variant"], "chess");
        assert_eq!(line["root"], TWO);
        assert_eq!(line["attacker"], "white");
        assert_eq!(line["moves"], 2);
        assert_eq!(line["won_positions"], 2);
    }

    /// The queen's mate in two starts with a check that wins in two: no
    /// move is written. The counter up to which a proof holds is 97 for
    /// both mates: the attacker's mating move must start from 99 at most.
    #[test]
    fn a_check_that_wins_in_two_writes_no_move() {
        let queen = "7k/8/5K2/8/8/8/8/Q7 w - - 0 1";
        let written = proof(queen, Color::White, 2, &[]);
        assert_eq!((written.header.moves, written.header.positions), (2, 0));
        let line = checked(&written.bytes);
        assert_eq!(line["valid"], true, "{line}");
        assert_eq!(line["highest_counter"], 97, "{line}");
        let rook = checked(&proof(TWO, Color::White, 2, &TWO_LINE).bytes);
        assert_eq!(rook["highest_counter"], 97, "{rook}");
    }

    /// Standard chess, Chess960, Atomic, and Antichess proofs may name
    /// tablebases (and report null when checked without them); Three-check and
    /// Crazyhouse proofs may not.
    #[test]
    fn tablebases_are_atomic_s() {
        let written = proof(TWO, Color::White, 2, &TWO_LINE);
        let (_, indices) = decode(&written.bytes).unwrap();
        let chess = checked(&rewritten(&written.bytes, &indices, |header| {
            header["tablebases"] = 3.into()
        }));
        assert_eq!(chess["valid"], serde_json::Value::Null, "{chess}");
        let three_check: shakmaty::variant::ThreeCheck =
            parse_fen("4k3/8/8/8/8/8/8/R3K3 w - - 2+3 0 1").unwrap();
        let tc = write::<ThreeChecks>(&three_check, Color::White, 2, None, |_, _, _| None).unwrap();
        let (_, tc_idx) = decode(&tc.bytes).unwrap();
        let tc_tb = checked(&rewritten(&tc.bytes, &tc_idx, |header| {
            header["tablebases"] = 3.into()
        }));
        assert_eq!(tc_tb["valid"], false, "{tc_tb}");
        // Rxe7 blows up the black king.
        let root: shakmaty::variant::Atomic =
            parse_fen("4k3/4q3/8/8/8/8/8/4RK2 w - - 0 1").unwrap();
        let atomic = write::<Atom>(&root, Color::White, 1, None, |_, _, _| None).unwrap();
        assert_eq!((atomic.header.moves, atomic.header.positions), (1, 0));
        assert_eq!(checked(&atomic.bytes)["valid"], true);
        let tables = checked(&rewritten(&atomic.bytes, &[], |header| {
            header["tablebases"] = 3.into()
        }));
        assert!(tables["valid"].is_null(), "{tables}");
    }

    /// Where a table is missing the walk goes on, as the search did: a proof found
    /// with some of the tables passes with those. One that then fails may have been
    /// found with more. A table that cannot be read stops the walk.
    #[test]
    fn a_missing_table_decides_nothing() {
        type Told = Result<Wdl, SyzygyError>;
        let missing = |pos: &Chess| SyzygyError::MissingTable {
            metric: Metric::Wdl,
            material: Material::from_board(pos.board()),
        };
        let walk = |bytes: &[u8], probe: &dyn Fn(&Chess) -> Told| {
            let (header, indices) = decode(bytes).unwrap();
            let walk = super::Walk {
                header: &header,
                indices: &indices,
                deadline: None,
                most: super::MOST_PLACES,
            };
            walk.run::<Chess>(Some(&|pos| Some(probe(pos))), true, false, false)
        };

        // The table would win the root, which takes no move then.
        let written = proof(TWO, Color::White, 2, &TWO_LINE).bytes;
        let (_, indices) = decode(&written).unwrap();
        let ending = |indices: &[u32]| {
            rewritten(&written, indices, |header| header["tablebases"] = 3.into())
        };
        let right = ending(&indices);
        assert_eq!(walk(&right, &|pos| Err(missing(pos))), Ok((2, Some(97))));
        let error = walk(&right, &|_| Ok(Wdl::Win)).unwrap_err();
        assert_eq!(error, "the walk reads 0 of the 1 moves written");
        let error = walk(&right, &|_| Err(SyzygyError::TooManyPieces)).unwrap_err();
        assert!(error.ends_with("too many pieces"), "{error}");
        let error = walk(&ending(&[]), &|pos| Err(missing(pos))).unwrap_err();
        let told = format!("no tablebase verdict for {TWO}: required wdl table not found: KRvK");
        assert_eq!(error, format!("cannot check: {told}"));

        // After Bg7+ the king and the knight can take the bishop, and there is no
        // other reply: the check wins in two if both captures lose to the tables.
        let check = rewritten(&written, &[], |header| {
            header["root"] = "5B1k/8/4nN2/8/8/8/8/K7 w - - 0 1".into();
            header["tablebases"] = 4.into();
            header["moves"] = 1.into();
        });
        let replies = |king: Option<Wdl>, knight: Option<Wdl>| {
            walk(&check, &|pos| {
                let taken_by_king = pos.board().king_of(Color::Black) == Some(Square::G7);
                let verdict = if taken_by_king { king } else { knight };
                verdict.ok_or_else(|| missing(pos))
            })
        };
        let (win, draw) = (Some(Wdl::Win), Some(Wdl::Draw));
        assert_eq!(replies(win, win), Ok((1, Some(98))));
        let error = replies(draw, win).unwrap_err();
        assert_eq!(error, "the proof's moves run out");
        for (king, knight) in [(win, None), (None, win), (None, None)] {
            let error = replies(king, knight).unwrap_err();
            assert!(error.starts_with("cannot check"), "{error}");
        }
    }

    /// From version 4 on a header names the endings that the tables decide whatever
    /// their number of pieces, if they do those that each capture leads to.
    #[test]
    fn a_header_names_endings() {
        let written = proof(TWO, Color::White, 2, &TWO_LINE).bytes;
        let named = |root: &str, pieces: u32, names: serde_json::Value| {
            rewritten(&written, &[], |header| {
                header["provari"] = 4.into();
                header["root"] = root.into();
                header["tablebases"] = pieces.into();
                header["endings"] = names.clone();
                header["moves"] = 0.into();
            })
        };
        // The tables win the root, a rook against a bishop, which it can take or not.
        let (taken, safe) = (
            "7k/8/8/8/3b4/8/8/K2R4 w - - 0 1",
            "7k/8/8/8/2b5/8/8/K2R4 w - - 0 1",
        );
        for (root, pieces, names, won) in [
            (safe, 0, vec!["KRvKB"], true),
            (safe, 3, vec!["KRRvK", "KRvKN"], false),
            (taken, 0, vec!["KRvKB"], false),
            (taken, 0, vec!["KRvK", "KRvKB"], true),
            (taken, 3, vec!["KRvKB"], true),
        ] {
            let bytes = named(root, pieces, json!(names));
            let (header, indices) = decode(&bytes).unwrap();
            let walk = super::Walk {
                header: &header,
                indices: &indices,
                deadline: None,
                most: super::MOST_PLACES,
            };
            let walked = walk.run::<Chess>(Some(&|_| Some(Ok(Wdl::Win))), true, false, false);
            assert_eq!(walked.is_ok(), won, "{root} {pieces} {names:?} {walked:?}");
        }

        let error = |bytes: &[u8]| decode(bytes).err().unwrap();
        for names in [
            json!([]),
            json!("KRvKB"),
            json!(["KRKB"]),
            json!(["KRRvB"]),
            json!(["KKRvK"]),
            json!(["KRvKX"]),
            json!(["KRvKB", 4]),
            json!(["KRPPPvKRP"]),
            // Not as the files are named, not in order, and twice.
            json!(["KBvKR"]),
            json!(["RKvKB"]),
            json!(["KRvKN", "KRvKB"]),
            json!(["KRvKB", "KRvKB"]),
            // Of no more pieces than the header tells.
            json!(["KRvK"]),
        ] {
            let bytes = named(safe, 3, names);
            assert_eq!(error(&bytes), "a bad endings");
            // The prover's own reader takes no others.
            let read = crate::chess::format::decode(&bytes);
            assert_eq!(read.err().unwrap(), "a bad endings");
        }
        for (version, variant) in [(3, "chess"), (5, "chess"), (4, "antichess")] {
            let bytes = named(safe, 3, json!(["KRvKB"]));
            error(&rewritten(&bytes, &[], |header| {
                header["provari"] = version.into();
                header["variant"] = variant.into();
            }));
        }
        error(&rewritten(&written, &[], |header| {
            header["provari"] = 4.into()
        }));
    }

    #[test]
    fn a_mate_in_one_writes_no_move() {
        let back = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1";
        let written = proof(back, Color::White, 1, &[]);
        assert_eq!((written.header.moves, written.header.positions), (1, 0));
        assert_eq!(checked(&written.bytes)["valid"], true);
    }

    #[test]
    fn the_defender_may_be_to_move() {
        // Black's only move is Kg8, and Qb8 mates.
        let forced = "7k/8/6K1/8/8/8/8/1Q6 b - - 0 1";
        let written = proof(forced, Color::White, 1, &[]);
        assert_eq!((written.header.moves, written.header.positions), (1, 0));
        let line = checked(&written.bytes);
        assert_eq!(line["valid"], true, "{line}");
        assert_eq!(line["attacker"], "white");
    }

    #[test]
    fn wrong_proofs_are_refused() {
        let written = proof(TWO, Color::White, 2, &TWO_LINE);
        let bytes = &written.bytes;
        let (_, indices) = decode(bytes).ok().unwrap();
        let root: Chess = parse_fen(TWO).unwrap();
        let moves = attacking(&root);
        let index = |uci: &str| {
            let m = parse_uci(&root, uci).unwrap();
            moves.iter().position(|&legal| legal == m).unwrap() as u32
        };
        assert_eq!(indices, [index("f6f7")]);
        let error = |bytes: &[u8]| {
            let line = checked(bytes);
            assert_eq!(line["valid"], false, "{line}");
            line["error"].as_str().unwrap().to_owned()
        };
        let same = |_: &mut serde_json::Value| {};
        assert_eq!(checked(&rewritten(bytes, &indices, same))["valid"], true);
        // Another first move: Ra2 lets the king out, and mates in no two.
        let other = error(&rewritten(bytes, &[index("a1a2")], same));
        assert!(
            other.contains("run out") || other.contains("no move left"),
            "{other}"
        );
        // A move that is none, too few moves, too many.
        assert!(error(&rewritten(bytes, &[200], same)).contains("move 200 of"));
        assert!(error(&rewritten(bytes, &[], same)).contains("run out"));
        let extra = error(&rewritten(bytes, &[indices[0], 0], same));
        assert!(extra.contains("reads 1 of the 2"), "{extra}");
        // A length that is not the proof's: longer, then shorter.
        let longer = error(&rewritten(bytes, &indices, |header| {
            header["moves"] = 3.into()
        }));
        assert!(longer.contains("length is 2"), "{longer}");
        let shorter = error(&rewritten(bytes, &indices, |header| {
            header["moves"] = 1.into()
        }));
        assert!(shorter.contains("no move left"), "{shorter}");
        // The other side as the attacker, another variant, another version.
        error(&rewritten(bytes, &indices, |header| {
            header["attacker"] = "black".into()
        }));
        let named = error(&rewritten(bytes, &indices, |header| {
            header["attacker"] = "white".into()
        }));
        assert!(named.contains("side to move"), "{named}");
        let variant = error(&rewritten(bytes, &indices, |header| {
            header["variant"] = "horde".into()
        }));
        assert!(variant.contains("variant horde"), "{variant}");
        let version = error(&rewritten(bytes, &indices, |header| {
            header["provari"] = 1.into()
        }));
        assert!(version.contains("this version"), "{version}");
        let fields = error(&rewritten(bytes, &indices, |header| {
            header["extra"] = 0.into()
        }));
        assert!(fields.contains("exactly its fields"), "{fields}");
    }

    #[test]
    fn damaged_proofs_are_refused() {
        let written = proof(TWO, Color::White, 2, &TWO_LINE);
        let bytes = &written.bytes;
        assert_eq!(checked(&bytes[..bytes.len() - 1])["valid"], false);
        let mut flipped = bytes.clone();
        *flipped.last_mut().unwrap() ^= 1;
        assert_eq!(checked(&flipped)["valid"], false);
        // Anything after the frame, even another one, is refused.
        let frame = bytes.iter().position(|&byte| byte == b'\n').unwrap() + 1;
        let twice = [bytes.as_slice(), &bytes[frame..]].concat();
        let line = checked(&twice);
        assert!(line["error"].as_str().unwrap().contains("one whole"));
        // A header claiming more moves than a check walks is not checked.
        let huge = rewritten(bytes, &[0], |header| header["positions"] = u64::MAX.into());
        assert!(checked(&huge)["valid"].is_null());
        assert_eq!(checked(b"no proof")["valid"], false);
    }

    #[test]
    fn the_fifty_move_rule_ends_a_line() {
        // Kf7 Kh7 Rh1 mate takes the counter from 97 to 100, where the mate
        // still counts; from 98, Black's reply reaches 100 first.
        let at = |counter: u32| format!("7k/8/5K2/8/8/8/8/R7 w - - {counter} 80");
        let written = proof(&at(97), Color::White, 2, &TWO_LINE);
        assert_eq!(checked(&written.bytes)["valid"], true);
        let late = rewritten(&written.bytes, &decode(&written.bytes).ok().unwrap().1, {
            |header| header["root"] = at(98).into()
        });
        let line = checked(&late);
        assert_eq!(line["valid"], false);
        assert!(
            line["error"].as_str().unwrap().contains("50-move"),
            "{line}"
        );
    }

    /// Three-check's proofs: the third check wins without a mate, which is
    /// no win of chess, and the checks left at the root count.
    #[test]
    fn three_check_wins_by_its_third_check() {
        use shakmaty::variant::ThreeCheck;
        // Two checks to give: Ra8 and, wherever the king goes, another, so
        // Ra8 is a check that wins in two and nothing is written.
        let fen = "4k3/8/8/8/8/8/8/R3K3 w - - 2+3 0 1";
        let root: ThreeCheck = parse_fen(fen).unwrap();
        let first = |pos: &Board<_>, _, _: &[_]| named(pos, "a1a8");
        let written = write::<ThreeChecks>(&root, Color::White, 2, None, first).unwrap();
        assert_eq!((written.header.moves, written.header.positions), (2, 0));
        let line = checked(&written.bytes);
        assert_eq!(line["valid"], true, "{line}");
        assert_eq!(
            (&line["variant"], &line["root"]),
            (&"3check".into(), &fen.into())
        );
        assert_eq!(line["moves"], 2);
        let (_, indices) = decode(&written.bytes).ok().unwrap();
        // As chess, where the root has no checks to count, it proves nothing.
        let chess = checked(&rewritten(&written.bytes, &indices, |header| {
            header["variant"] = "chess".into();
            header["root"] = "4k3/8/8/8/8/8/8/R3K3 w - - 0 1".into();
        }));
        assert_eq!(chess["valid"], false, "{chess}");
        // With all three checks to give, two moves are not enough.
        let three = checked(&rewritten(&written.bytes, &indices, |header| {
            header["root"] = fen.replace("2+3", "3+3").into()
        }));
        assert_eq!(three["valid"], false, "{three}");
        // With one to give, the first move wins and none is to be written.
        let one = checked(&rewritten(&written.bytes, &indices, |header| {
            header["root"] = fen.replace("2+3", "1+3").into()
        }));
        assert_eq!(one["valid"], false, "{one}");
        // A mate wins Three-check too, so chess's proof of one holds there,
        // from a root with three checks to give, by the same walk.
        let mate = proof(TWO, Color::White, 2, &TWO_LINE);
        let (_, moves) = decode(&mate.bytes).ok().unwrap();
        let other = checked(&rewritten(&mate.bytes, &moves, |header| {
            header["variant"] = "3check".into()
        }));
        assert_eq!(other["valid"], true, "{other}");
    }

    /// Crazyhouse's proofs: a drop is written by its place after the moves
    /// of the pieces on the board, the checker lists every position's moves
    /// in the writer's order, and no 50-move rule ends a line.
    #[test]
    fn crazyhouse_proofs_write_drops() {
        use shakmaty::variant::Crazyhouse;
        // A queen and a rook in hand mate a bare king in two, by two drops.
        let fen = "4k3/8/8/4K3/8/8/8/8[RQ] w - - 0 1";
        let root: Crazyhouse = parse_fen(fen).unwrap();
        let moves = ordered(&root.legal_moves());
        let numbers: Vec<bool> = moves
            .iter()
            .map(|m| matches!(m, shakmaty::Move::Put { .. }))
            .collect();
        // The king's moves, then the drops, each square's rook before its
        // queen.
        let first = numbers.iter().position(|&drop| drop).unwrap();
        assert!(first > 0 && numbers[first..].iter().all(|&drop| drop));
        for pair in moves[first..].chunks(2) {
            let [
                shakmaty::Move::Put { role: one, to },
                shakmaty::Move::Put {
                    role: two,
                    to: same,
                },
            ] = pair
            else {
                panic!("{pair:?}");
            };
            assert_eq!(
                (one, two, to),
                (&shakmaty::Role::Rook, &shakmaty::Role::Queen, same)
            );
        }
        // A drop that checks wins in two: nothing is written.
        let written = write::<Crazy>(&root, Color::White, 3, None, |_, _, _| None).unwrap();
        assert_eq!(
            (written.header.moves, written.header.positions),
            (2, 0),
            "{:?}",
            written.header
        );
        let line = checked(&written.bytes);
        assert_eq!(line["valid"], true, "{line}");
        assert_eq!(
            (&line["variant"], &line["root"]),
            (&"crazyhouse".into(), &fen.into())
        );
        assert_eq!(line["moves"], written.header.moves);
        // No counter counts, and none is reported.
        assert!(line["highest_counter"].is_null(), "{line}");
        let (_, indices) = decode(&written.bytes).ok().unwrap();
        // The same walk holds at any counter, and as chess, which has no
        // hands, the root is another position.
        let late = checked(&rewritten(&written.bytes, &indices, |header| {
            header["root"] = fen.replace(" 0 1", " 180 120").into()
        }));
        assert_eq!(late["valid"], true, "{late}");
        let chess = checked(&rewritten(&written.bytes, &indices, |header| {
            header["variant"] = "chess".into()
        }));
        assert_eq!(chess["valid"], false, "{chess}");
        // The checker's order of moves is the writer's, wherever a game goes.
        let mut state = 0x1357_9BDF_2468_ACE1_u64;
        let mut seen = 0;
        for _ in 0..40 {
            let mut pos: Crazyhouse = parse_fen(
                "r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R[Nn] w KQkq - 0 1",
            )
            .unwrap();
            for _ in 0..120 {
                let legal = listed(&pos);
                if legal.is_empty() {
                    break;
                }
                assert_eq!(&super::in_order(&pos)[..], &ordered(&legal)[..]);
                seen += legal
                    .iter()
                    .filter(|m| matches!(m, shakmaty::Move::Put { .. }))
                    .count();
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                pos.play_unchecked(legal[(state % legal.len() as u64) as usize]);
            }
        }
        assert!(seen > 10_000, "{seen}");
    }

    // Also run in a process with a low open-file limit. Hold every view
    // at once, as the Syzygy reader does across a batch of proofs.
    #[cfg(all(any(unix, windows), target_pointer_width = "64"))]
    #[test]
    fn checker_maps_more_tables_than_the_descriptor_budget() {
        use shakmaty_syzygy::filesystem::ReadHint;

        let files = super::checker_files();
        let path = std::path::Path::new(file!());
        let views: Vec<_> = (0..128).map(|_| files.open(path).unwrap()).collect();
        for view in views {
            assert_eq!(view.read_u8_at(0, ReadHint::Header).unwrap(), b'/');
        }
    }

    /// The module's code, before its tests, names no path into the rest of
    /// the crate.
    #[test]
    fn uses_nothing_from_the_prover() {
        let source = include_str!("check.rs");
        let code = source.split("#[cfg(test)]").next().unwrap();
        for path in ["crate::", "super::"] {
            assert!(!code.contains(path), "the checker uses {path}");
        }
    }

    /// Antichess's proofs: a reply that leaves the attacker nothing to move
    /// ends its line, with no attacker move left to spend; a king is a piece
    /// to promote to, in the writer's order; and a line may not pass through
    /// a position Lichess draws on its material.
    #[test]
    fn antichess_wins_by_the_defenders_reply() {
        use shakmaty::variant::Antichess;
        // Any rook move that the black rook must answer by taking wins.
        let fen = "8/8/8/8/8/8/1r6/R7 w - - 0 1";
        let root: Antichess = parse_fen(fen).unwrap();
        let give = |pos: &Board<Anti>, _: u32, ordered: &[board::Move]| {
            ordered.iter().rev().copied().find(|&m| {
                let after = pos.play(m).to_game().unwrap();
                crate::chess::exhaustive::fewest(&after, Color::White, 0).is_some()
            })
        };
        let written = write::<Anti>(&root, Color::White, 3, None, give).unwrap();
        assert_eq!((written.header.moves, written.header.positions), (1, 1));
        let line = checked(&written.bytes);
        assert_eq!(line["valid"], true, "{line}");
        assert_eq!(
            (&line["variant"], &line["root"], &line["won_positions"]),
            (&"antichess".into(), &fen.into(), &1.into())
        );
        let (_, indices) = decode(&written.bytes).ok().unwrap();
        // The same moves prove nothing with the sides changed, nor in a
        // game the checker reads another way.
        let error = |bytes: &[u8]| {
            let line = checked(bytes);
            assert_eq!(line["valid"], false, "{line}");
            line["error"].as_str().unwrap().to_owned()
        };
        error(&rewritten(&written.bytes, &indices, |header| {
            header["attacker"] = "black".into()
        }));
        error(&rewritten(&written.bytes, &indices, |header| {
            header["variant"] = "chess".into()
        }));
        // Black to move must take: White has won with no move to spend.
        let forced: Antichess = parse_fen("8/8/8/8/8/8/r7/R7 b - - 0 1").unwrap();
        let none = write::<Anti>(&forced, Color::White, 0, None, give).unwrap();
        assert_eq!((none.header.moves, none.header.positions), (0, 0));
        assert_eq!(checked(&none.bytes)["valid"], true);
        // A pawn's promotions in order: knight, bishop, rook, queen, king.
        let pawn: Antichess = parse_fen("8/P7/8/8/8/8/8/7n w - - 0 1").unwrap();
        let roles: Vec<_> = super::in_order(&pawn)
            .iter()
            .map(|m| m.promotion())
            .collect();
        use shakmaty::Role::{Bishop, King, Knight, Queen, Rook};
        assert_eq!(
            roles,
            [Knight, Bishop, Rook, Queen, King].map(Some),
            "{roles:?}"
        );
        assert_eq!(
            &ordered(&pawn.legal_moves())[..],
            &super::in_order(&pawn)[..]
        );
        // e4 locks the pawns, with the bishops on the two shades: a draw, so
        // neither the writer nor the checker takes a line through it.
        let locking = "8/8/5b2/4p3/8/3BP3/8/8 w - - 0 1";
        let before: Antichess = parse_fen(locking).unwrap();
        let push = parse_uci(&before, "e3e4").unwrap();
        let pushed = |_: &Board<Anti>, _, _: &[_]| Some(packed(push));
        let refused = write::<Anti>(&before, Color::White, 2, None, pushed);
        assert!(refused.is_err_and(|error| error.contains("ends without the win")));
        let index = ordered(&before.legal_moves())
            .iter()
            .position(|&m| m == push)
            .unwrap() as u32;
        let through = error(&rewritten(&written.bytes, &[index], |header| {
            header["root"] = locking.into()
        }));
        assert!(through.contains("ends without the win"), "{through}");
    }

    /// A place gives back its position's setup without the counters, so that
    /// no two positions share one, along random games of every kind.
    #[test]
    fn a_place_tells_positions_apart() {
        use shakmaty::variant::{Antichess, Atomic, Crazyhouse, ThreeCheck};
        use shakmaty::{fen::Fen, packed::PackedSetup};

        use super::{Place, place, uncounted};

        fn whole(pos: &impl Position) -> bool {
            let (told, whole) = match place(uncounted(pos)) {
                Place::Packed(bytes) => {
                    let packed = PackedSetup::try_from_bytes(&bytes).unwrap();
                    (packed.unpack_variant().unwrap().0, false)
                }
                Place::Whole(setup) => (*setup, true),
            };
            assert_eq!(told, uncounted(pos));
            whole
        }
        /// How many positions of random games are kept whole.
        fn along<P: Game>(root: &P) -> usize {
            let mut state = 0x9E37_79B9_7F4A_7C15_u64;
            let mut kept = 0;
            for _ in 0..100 {
                let mut pos = root.clone();
                for _ in 0..150 {
                    kept += usize::from(whole(&pos));
                    let legal = listed(&pos);
                    if pos.outcome().is_known() || legal.is_empty() {
                        break;
                    }
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    pos.play_unchecked(legal[(state % legal.len() as u64) as usize]);
                }
            }
            kept
        }
        assert_eq!(along(&Chess::default()), 0);
        assert_eq!(along(&Antichess::default()), 0);
        assert_eq!(along(&Atomic::default()), 0);
        assert_eq!(along(&ThreeCheck::default()), 0);
        // Its promoted pieces take eight bytes more.
        assert!(along(&Crazyhouse::default()) > 0);

        let crazyhouse = |fen: &str| -> Crazyhouse {
            let fen: Fen = fen.parse().unwrap();
            fen.into_position(shakmaty::CastlingMode::Standard).unwrap()
        };
        let sixteen = crazyhouse("4k3/8/8/8/8/8/8/4K3[PPPPPPPPPPPPPPPP] w - - 0 1");
        assert!(!whole(&sixteen));
        let later = crazyhouse("4k3/8/8/8/8/8/8/4K3[PPPPPPPPPPPPPPPP] w - - 30 40");
        assert_eq!(uncounted(&sixteen), uncounted(&later));
    }

    /// What the walk leaves out can't win at once, along random games: each move that
    /// gives check or wins is one that `may_win` tells, and a king `steps_away` just
    /// where shakmaty lists such a step.
    #[test]
    fn no_win_at_once_is_left_out() {
        use shakmaty::variant::{Atomic, Crazyhouse, ThreeCheck};
        use shakmaty::{Move, Role};

        /// Plays from `root`, and counts all moves, those told, and the checks that a
        /// king's move gives.
        fn along<P: Game>(root: &str) -> [usize; 3] {
            let root: P = parse_fen(root).unwrap();
            let mut state = 0x2545_F491_4F6C_DD1D_u64;
            let mut seen = [0; 3];
            for _ in 0..100 {
                let mut pos = root.clone();
                for _ in 0..80 {
                    let legal = pos.legal_moves();
                    if pos.outcome().is_known() || legal.is_empty() {
                        break;
                    }
                    let may_win = super::may_win(&pos);
                    for &m in &legal {
                        let next = super::after(&pos, m);
                        let replies = next.legal_moves();
                        let stands = super::game(&next, replies.len());
                        let (check, told) = (next.is_check(), may_win(m));
                        let at = || format!("{m:?} in {}", super::show(&pos));
                        let wins = check || stands == super::Game::Won(pos.turn());
                        assert!(told || !wins, "{}", at());
                        // After the third check shakmaty lists no reply.
                        if next.variant_outcome().is_unknown() {
                            let steps = replies.iter().any(|m| match m {
                                Move::Normal { role, capture, .. } => {
                                    *role == Role::King && capture.is_none()
                                }
                                _ => false,
                            });
                            assert_eq!(super::steps_away(&next), steps, "{}", at());
                        }
                        let met = [true, told, check && m.role() == Role::King];
                        for (count, met) in seen.iter_mut().zip(met) {
                            *count += usize::from(met);
                        }
                    }
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    pos.play_unchecked(legal[(state % legal.len() as u64) as usize]);
                }
            }
            seen
        }
        let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let castling = "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1";
        // Kings that touch, which in Atomic wards off the checks of the pieces around.
        let touching = "3r4/P1p5/8/3kK2q/2Q5/8/5P1p/3R4 w - - 0 1";
        let checks = "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 3+3 0 1";
        let pockets = "r3k2r/8/8/3pP3/8/8/8/R3K2R[QRBNPqrbnp] w KQkq d6 0 1";
        for [moves, told, kings] in [
            along::<Chess>(start),
            along::<Chess>(castling),
            along::<Atomic>(start),
            along::<Atomic>(castling),
            along::<Atomic>(touching),
            along::<ThreeCheck>(checks),
            along::<Crazyhouse>(pockets),
        ] {
            assert!(kings > 0 && moves > 3 * told / 2, "{kings} {told} {moves}");
        }
    }

    /// Antichess's outcome read from the count of legal moves is shakmaty's,
    /// and no move wins at once for the side that made it, along random
    /// games.
    #[test]
    fn antichess_stands_as_shakmaty_says() {
        use shakmaty::variant::Antichess;
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut below = |bound: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % bound as u64) as usize
        };
        let mut seen = [0; 3];
        for _ in 0..300 {
            let mut pos = Antichess::default();
            for _ in 0..200 {
                let legal = pos.legal_moves();
                let shakmaty = match super::game(&pos, legal.len()) {
                    super::Game::Open if super::locked(&pos) => super::Game::Drawn,
                    stands => stands,
                };
                assert_eq!(super::antichess_game(&pos, legal.len()), shakmaty);
                seen[match shakmaty {
                    super::Game::Open => 0,
                    super::Game::Won(_) => 1,
                    super::Game::Drawn => 2,
                }] += 1;
                if shakmaty != super::Game::Open {
                    break;
                }
                let mover = pos.turn();
                pos.play_unchecked(legal[below(legal.len())]);
                // No move wins at once for the side that made it.
                let next = super::game(&pos, pos.legal_moves().len());
                assert_ne!(next, super::Game::Won(mover));
            }
        }
        assert!(seen[1] > 50, "{seen:?}");
    }

    /// The checker's own reading of Lichess's draw on material (`locked`) is
    /// the prover's (`Game::dead`), and with Antichess's own rules built in
    /// (`antichess::rules`), theirs too: on bishops and pawns set to lock,
    /// then disturbed.
    #[test]
    fn locked_is_the_draw_the_prover_knows() {
        use crate::chess::Game as _;
        use shakmaty::variant::Antichess;
        let mut state = 0x243F_6A88_85A3_08D3_u64;
        let mut below = |bound: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % bound as u64) as usize
        };
        let (mut drawn, mut open) = (0, 0);
        for _ in 0..4000 {
            let mut board = [None; 64];
            // Each side's bishops on a shade of its own, and pawns of that
            // shade's squares face to face.
            let shade = below(2);
            let own = |square: usize, white: bool| {
                (square / 8 + square % 8) % 2 == if white { shade } else { 1 - shade }
            };
            for _ in 0..1 + below(3) {
                let white = 8 + below(40);
                if own(white, true) && board[white].is_none() && board[white + 8].is_none() {
                    board[white] = Some('P');
                    board[white + 8] = Some('p');
                }
            }
            for (piece, white) in [('B', true), ('b', false)] {
                for _ in 0..1 + below(2) {
                    let square = below(64);
                    if own(square, white) && board[square].is_none() {
                        board[square] = Some(piece);
                    }
                }
            }
            // Then, more often than not, one thing out of place.
            let square = below(64);
            match below(8) {
                0 => board[square] = None,
                1 if board[square].is_none() => board[square] = Some('N'),
                2 if board[square].is_none() => board[square] = Some('b'),
                3 if board[square].is_none() => board[square] = Some('B'),
                4 if (8..56).contains(&square) && board[square].is_none() => {
                    board[square] = Some('P')
                }
                _ => {}
            }
            let ranks: Vec<String> = (0..8)
                .rev()
                .map(|rank| {
                    let mut text = String::new();
                    let mut empty = 0;
                    for square in &board[rank * 8..rank * 8 + 8] {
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
            let text = format!("{} {} - - 0 1", ranks.join("/"), ["w", "b"][below(2)]);
            let Ok(pos) = parse_fen::<Antichess>(&text) else {
                continue;
            };
            let locked = super::locked(&pos);
            assert_eq!(locked, pos.dead(), "{text}");
            assert_eq!(
                locked,
                crate::antichess::rules::insufficient_material(&pos),
                "{text}"
            );
            if locked {
                drawn += 1;
            } else {
                open += 1;
            }
        }
        assert!(drawn >= 300 && open >= 300, "{drawn} drawn, {open} open");
        // A pawn that may be taken en passant is not stuck yet.
        let passing: Antichess = parse_fen("8/8/8/8/3pP3/3P1b2/8/2B5 b - e3 0 1").unwrap();
        assert!(passing.ep_square(shakmaty::EnPassantMode::Legal).is_some());
        assert!(!super::locked(&passing) && !passing.dead());
        for fen in [
            "8/7b/8/8/5p2/5P2/8/B7 w - - 0 1",
            "8/7b/8/8/4p3/5P2/8/B7 w - - 0 1",
            "8/7b/8/8/8/3b4/8/B2B1R2 w - - 0 1",
            "8/7b/8/8/5P2/5P2/8/B6b w - - 0 1",
            "8/7b/8/8/5p2/5P2/8/B6N w - - 0 1",
        ] {
            let pos: Antichess = parse_fen(fen).unwrap();
            assert_eq!(
                super::may_reach_locked(&pos),
                crate::antichess::syzygy::may_reach_locked(pos.board()),
                "{fen}"
            );
        }
    }
}
