//! Prove forced Atomic wins, by default for the side to move.
//!
//! `provari prove FEN [options]` searches one position;
//! `provari bench FILE --out FILE [options]` searches each position of a JSONL
//! benchmark, one thread per position, and appends a result line for each.
//! `--attacker white|black`, or a benchmark position's `attacker`, searches
//! for that side's win instead, whoever is to move, by proof-number search.
//! `--most N` accepts only wins in at most N attacker moves (unlimited by
//! default). `--seconds S` and
//! `--nodes N` budget each search, alone or together, whichever comes first:
//! a node budget alone has no time limit and repeats exactly whatever the
//! machine's speed; with neither, a search has 10 s. `--memory MB` gives each
//! search its memory, its table and its proofs, by default in proportion to
//! its budget, as engines size their tables to the time control; the searches
//! together may take at most `--max-memory MB`, by default half the machine's
//! memory, or the prover refuses to start. `--threads N` searches each
//! position with N threads that share its memory, its default sized for N
//! times the nodes in the time, and spread out over the tree so that each
//! takes a line of its own (`dfpn`). `provari prove` prints for people
//! (`text`): a status line while it searches, every second where standard
//! error is a terminal, and its result in words; `--json` prints its result
//! as a line of JSON for programs, as `bench` always does. `--progress
//! SECONDS` reports how a search goes that often, 0 for never, in JSON lines
//! for `--json` and `bench`. Results report the budgets a search had. The
//! strongest evaluation there is guides the search: a model
//! (`--model FILE`), else the game's network (`--network FILE`), else
//! a hand-crafted one. Searches whose command line names none take the
//! game's own, found by name in the working directory or next to the program
//! (`with_defaults`, `defaults`), and `--guide` names the guide
//! instead. `provari eval [--variant V] NETWORK` prints the game's network's
//! evaluation of each FEN read from standard input. Every game's proofs are
//! written in one format (`chess::format`, `FORMAT.md`). `provari check`
//! checks them with none of the prover's code (`chess::check`), `provari
//! line` shows any game's proof's lines (`lines`), and `provari refine` makes
//! one smaller within a budget with the game's own search (`refine`).
//! `provari uci` runs as an engine of the Universal Chess Interface, for
//! chess GUIs and tools, of the game `UCI_Variant` names (`uci`).
//!
//! `--variant chess`, `chess960`, `3check`, `crazyhouse` and `antichess` have
//! `prove`, `bench` and `check` do the same for those variants (`cli_chess`),
//! and `--variant atomic-layer` for Atomic on the search those games share,
//! without what Atomic's own adds.
//! `prove` and `bench` are one code for every game (`run`), which asks a game
//! for what its commands have of their own (`Commanded`): so each game's
//! results hold the same fields, a game's name (`variant`) but for Atomic's.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use shakmaty::{Color, Position as _, variant::Atomic};

// `check` shares no code with the rest, in either direction: see its
// documentation.
use provari::chess::Rules;
use provari::chess::format::{
    Decides, Longest, Proved, Walked, from_search, longest_line, outline_search,
};
use provari::{
    STACK, board, checkpoint, dfpn, format, lines, model, nnue, position, tablebase, variant, walk,
};

use cli_tables::Opened;
use dfpn::{Board as _, Dfpn, Guide};
use tablebase::Tablebase;

mod benchmark;
mod cli_chess;
mod cli_tables;
mod signal;
mod text;
mod uci;

/// The time a search has when given neither `--seconds` nor `--nodes`.
const DEFAULT_SECONDS: f64 = 10.0;

/// The public games. Each entry connects a name to a single set of rules
/// for native searches, including the UCI commands and the network to load.
#[derive(Clone, Copy)]
struct Game {
    name: &'static str,
    network: &'static str,
    model: Option<&'static str>,
    prove: fn(&str, Options, Option<checkpoint::Header>) -> Result<bool, String>,
    bench: fn(&[String], &Options) -> Result<(), String>,
    refine: fn(&provari::chess::format::Header, &[u32], &Options) -> Result<(), String>,
    uci: uci::Commands,
}

impl Game {
    const fn of<G: Commanded>() -> Self
    where
        G::Pos: Default,
    {
        Self {
            name: G::NAME,
            network: if G::CHESS960 {
                variant::Chess::NAME
            } else {
                G::NAME
            },
            model: G::MODEL,
            prove: prove_as::<G>,
            bench: bench_as::<G>,
            refine: refine_as::<G>,
            uci: uci::Commands::of::<G>(),
        }
    }

    fn named(name: &str) -> Result<Self, String> {
        GAMES
            .into_iter()
            .find(|game| game.name == name)
            .ok_or_else(|| {
                format!(
                    "unknown --variant {name}. Expected one of {}",
                    GAMES.map(|game| game.name).join(", ")
                )
            })
    }
}

macro_rules! public_games {
    ($($game:ident $(=> $field:ident)?),+ $(,)?) => {
        const GAMES: [Game; [$(variant::$game::NAME),+].len()] = [
            $(Game::of::<variant::$game>()),+
        ];
    };
}
include!("games.rs");

/// The command line also accepts the comparison search for Atomic. It
/// uses Atomic's proof format and has no network or UCI option of its own.
fn cli_variant(name: &str) -> Result<&'static str, String> {
    if name == cli_chess::ATOMIC {
        return Ok(cli_chess::ATOMIC);
    }
    Ok(Game::named(name)?.name)
}

#[derive(Clone)]
struct Options {
    /// The side whose win to search for, if given; by default the side to
    /// move.
    attacker: Option<Color>,
    /// The time limit given, if any (`time_limit`).
    seconds: Option<f64>,
    /// A node budget for each df-pn search, alone or with a time limit
    /// (`time_limit`).
    nodes: Option<u64>,
    /// Perturbs each df-pn search's steps by up to 1%; 0 leaves them alone.
    seed: u64,
    /// The threads each df-pn search takes, which share its memory.
    threads: usize,
    /// The most attacker moves a win may take.
    most: Option<u32>,
    /// Each search's memory in MB, if not the default for its budget.
    memory: Option<usize>,
    /// The most memory the searches together may take, in MB, if not half
    /// the machine's.
    max_memory: Option<usize>,
    /// Seconds between progress lines, for a df-pn search, 0 for none; by
    /// default none, but for `prove`'s status line on a terminal.
    progress: Option<f64>,
    /// `prove` prints its result as JSON, for programs.
    json: bool,
    /// Where `prove`'s searches print their status lines, if they do: for
    /// people, where `--json` is not given. Not an option.
    status: Option<text::Status>,
    /// After a win, looks for shorter ones within the same budget.
    shorten: bool,
    /// Adds to each result how the search went (`Dfpn::take_trace`).
    trace: bool,
    /// When a search tells what it still needs (`Dfpn::estimate`): `live`, in
    /// what it reports as it goes, `final`, once it stops without a win, or
    /// `both`.
    estimate: Option<String>,
    /// What `provari refine` makes smaller: `size` (the default) or
    /// `positions`.
    objective: Option<String>,
    /// The share of their room at which the proofs drop their mates in one,
    /// if before they fill: for tests of the search after, so not in `help`.
    drop_mates_at: Option<f64>,
    tablebases: Option<PathBuf>,
    /// Accept tablebase wins as winning leaves (`--tablebase-wins`), rather
    /// than playing them out to mate.
    tablebase_wins: bool,
    /// Maximum piece count for DTZ-guided mate playout (`None` = auto on all
    /// loaded DTZ tables, `Some(0)` = disabled, `Some(n)` = cap at `n` pieces).
    tablebase_playout: Option<u32>,
    network: Option<PathBuf>,
    model: Option<PathBuf>,
    /// The guide asked for: `model`, `network`, `hand` or `none`; by
    /// default the strongest there is.
    guide: Option<String>,
    proofs: Option<PathBuf>,
    workers: usize,
    out: Option<PathBuf>,
    /// Stop after this many input positions, counting completed ones.
    through: Option<usize>,
    /// Where `provari line` writes the proof's tree as PGN.
    pgn: Option<PathBuf>,
    /// Where `provari line --pgn` stops the tree: at positions the proof wins
    /// within this many attacker moves.
    until: Option<u32>,
    /// The variant proven: `atomic` (the default), `chess`, `chess960`,
    /// `3check`, `crazyhouse`, `antichess` or `atomic-layer` (`cli_chess`).
    variant: &'static str,
    /// Whether `--variant` was passed explicitly on the command line.
    variant_given: bool,
    /// Path to save/resume a `provari prove` checkpoint (`--checkpoint`).
    checkpoint: Option<PathBuf>,
    /// Seconds between periodic checkpoints during `provari prove`.
    checkpoint_every: Option<f64>,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        print!("{}", help());
        return;
    }
    let (command, rest) = args
        .split_first()
        .map(|(c, r)| (c.as_str(), r))
        .unwrap_or(("", &[]));
    let result = match command {
        // Its line says what went wrong, and the exit code that something did.
        "prove" => match prove(rest) {
            Ok(true) => Ok(()),
            Ok(false) => std::process::exit(2),
            Err(error) => Err(error),
        },
        "bench" => bench(rest),
        "eval" => evaluate(rest),
        "line" => line(rest),
        "refine" => refine(rest),
        "uci" => uci::run(rest),
        "version" | "--version" => {
            println!("{}", version());
            Ok(())
        }
        "help" => {
            print!("{}", help());
            Ok(())
        }
        "check" => match check_variant(rest) {
            Ok(true) => Ok(()),
            Ok(false) => std::process::exit(1),
            Err(error) => Err(error),
        },
        "" => {
            eprint!("{}", help());
            std::process::exit(2);
        }
        _ => Err(format!("unknown command {command}: see provari --help")),
    };
    if let Err(error) = result {
        eprintln!("error: {error}");
        std::process::exit(2);
    }
}

/// `provari check`: every game's proofs by the checker that shares no code
/// with the prover (`chess::check`).
fn check_variant(args: &[String]) -> Result<bool, String> {
    if let Some(at) = args.iter().position(|arg| arg == "--variant") {
        cli_variant(args.get(at + 1).map_or("nothing", String::as_str))?;
    }
    cli_chess::check(args)
}

/// The version.
fn version() -> String {
    format!("provari {}", env!("CARGO_PKG_VERSION"))
}

/// What `provari --help` prints: the commands and the main options.
fn help() -> String {
    format!(
        "{}\nProves forced wins in Atomic chess and other variants.\n\n{HELP}",
        version()
    )
}

const HELP: &str = "\
Usage: provari COMMAND [OPTIONS]

Commands:
  prove FEN                searches one position for a win
  bench POSITIONS.jsonl    searches each position of a file, several at a time
  check PROOF...           verifies proofs, independently of the search
  line PROOF ['MOVES']     shows a proof's lines (--pgn FILE writes its tree)
  refine PROOF --out FILE  makes a proof smaller within a budget
  eval NETWORK < FENS      prints a network's evaluations (--variant V)
  uci                      runs as a UCI engine, for chess GUIs and tools
  version                  prints the version

Main options:
  --variant V              atomic (default), chess, chess960, 3check,
                           crazyhouse, antichess
  --seconds S, --nodes N   the budget, whichever comes first (10 s by default)
  --memory MB              each search's memory (by default, from its budget)
  --threads N              each search's threads, which share its memory
  --attacker white|black   whose win to prove (by default, the side to move's)
  --most N                 only wins in at most N attacker moves
  --tablebases DIR[:DIR]   Syzygy tables (WDL/DTZ) for chess, atomic, antichess,
                           and varibases' distances (.dtw.vbt) for the last two
  --tablebase-wins         stop proofs at tablebase wins instead of mating
  --tablebase-playout M    DTZ mate playout: auto, 0 (off), or max pieces
  --network FILE           the game's network, to guide the search
  --model FILE             matching model for Atomic, chess or Chess960
  --shorten                after a win, looks for shorter ones in the budget
  --checkpoint PATH        saves progress on pause/timeout and resumes from it
  --checkpoint-every S     also saves a checkpoint every S seconds while running
  --proofs PATH            where prove writes its proof (bench: a folder)
  --out PATH               where bench writes
  --through N              bench only the first N positions on this invocation
  --workers N              searches or checks at a time
  --progress S             reports a search's progress every S seconds
  --trace                  adds how each search went to its JSON result
  --estimate live|final|both
                           estimates the nodes a search still needs: as it
                           goes, once it stops without a win, or both
  --json                   prove's result as JSON, for programs

docs/USAGE.md explains every command and option:
https://github.com/aiorla/provari/blob/main/docs/USAGE.md
";

fn parse(args: &[String]) -> Result<(Vec<String>, Options), String> {
    let mut options = Options {
        attacker: None,
        seconds: None,
        nodes: None,
        seed: 0,
        threads: 1,
        most: None,
        memory: None,
        max_memory: None,
        progress: None,
        json: false,
        status: None,
        shorten: false,
        trace: false,
        estimate: None,
        objective: None,
        drop_mates_at: None,
        tablebases: None,
        tablebase_wins: false,
        tablebase_playout: None,
        network: None,
        model: None,
        guide: None,
        proofs: None,
        workers: 1,
        out: None,
        through: None,
        pgn: None,
        until: None,
        variant: variant::Atomic::NAME,
        variant_given: false,
        checkpoint: None,
        checkpoint_every: None,
    };
    let mut free = Vec::new();
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let mut value = || iter.next().cloned().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--attacker" => options.attacker = Some(side(&value()?)?),
            "--seconds" => match value()?.parse() {
                Ok(seconds) if (0.0..=1e9).contains(&seconds) => options.seconds = Some(seconds),
                _ => return Err("bad --seconds".into()),
            },
            "--nodes" => options.nodes = Some(value()?.parse().map_err(|_| "bad --nodes")?),
            "--seed" => options.seed = value()?.parse().map_err(|_| "bad --seed")?,
            "--threads" => match value()?.parse() {
                Ok(threads) if threads >= 1 => options.threads = threads,
                _ => return Err("--threads takes a number from 1".into()),
            },
            "--most" => options.most = Some(value()?.parse().map_err(|_| "bad --most")?),
            "--memory" => options.memory = Some(value()?.parse().map_err(|_| "bad --memory")?),
            "--max-memory" => {
                options.max_memory = Some(value()?.parse().map_err(|_| "bad --max-memory")?)
            }
            // At most a billion seconds, which a clock can add to its time.
            "--progress" => match value()?.parse() {
                Ok(seconds) if (0.0..=1e9).contains(&seconds) => options.progress = Some(seconds),
                _ => return Err("--progress takes seconds, 0 for none".into()),
            },
            "--json" => options.json = true,
            "--workers" => match value()?.parse() {
                Ok(workers) if workers >= 1 => options.workers = workers,
                _ => return Err("--workers takes a number from 1".into()),
            },
            "--tablebases" => options.tablebases = Some(value()?.into()),
            "--tablebase-wins" => options.tablebase_wins = true,
            "--tablebase-playout" => {
                let raw = value()?;
                options.tablebase_playout = if raw.eq_ignore_ascii_case("auto") {
                    None
                } else {
                    Some(
                        raw.parse()
                            .map_err(|_| "--tablebase-playout is auto, 0, or a piece count")?,
                    )
                };
            }
            "--network" => options.network = Some(value()?.into()),
            "--model" => options.model = Some(value()?.into()),
            "--guide" => match value()?.as_str() {
                guide @ ("model" | "network" | "hand" | "none") => {
                    options.guide = Some(guide.to_owned())
                }
                _ => return Err("--guide is model, network, hand or none".into()),
            },
            "--shorten" => options.shorten = true,
            "--trace" => options.trace = true,
            "--estimate" => match value()?.as_str() {
                when @ ("live" | "final" | "both") => options.estimate = Some(when.to_owned()),
                _ => return Err("--estimate is live, final or both".into()),
            },
            "--objective" => match value()?.as_str() {
                objective @ ("size" | "positions") => {
                    options.objective = Some(objective.to_owned())
                }
                other => return Err(format!("--objective is size or positions, not {other}")),
            },
            "--drop-mates-at" => {
                options.drop_mates_at = Some(value()?.parse().map_err(|_| "bad --drop-mates-at")?)
            }
            "--proofs" => options.proofs = Some(value()?.into()),
            "--out" => options.out = Some(value()?.into()),
            "--through" => options.through = Some(value()?.parse().map_err(|_| "bad --through")?),
            "--pgn" => options.pgn = Some(value()?.into()),
            "--until" => options.until = Some(value()?.parse().map_err(|_| "bad --until")?),
            "--variant" => {
                options.variant = cli_variant(&value()?)?;
                options.variant_given = true;
            }
            "--checkpoint" => options.checkpoint = Some(value()?.into()),
            "--checkpoint-every" => match value()?.parse() {
                Ok(seconds) if seconds > 0.0 && seconds <= 1e9 => {
                    options.checkpoint_every = Some(seconds)
                }
                _ => return Err("--checkpoint-every takes positive seconds".into()),
            },
            // A misspelled option would otherwise pass for a FEN's field, a
            // move or a file, and a run go on without it.
            unknown if unknown.starts_with("--") => {
                return Err(format!("unknown option {unknown}: see provari --help"));
            }
            _ => free.push(arg.clone()),
        }
    }
    if options.checkpoint_every.is_some() && options.checkpoint.is_none() {
        return Err("--checkpoint-every needs --checkpoint".into());
    }
    Ok((free, options))
}

/// The side named, as `--attacker` and a benchmark's `attacker` name it.
fn side(name: &str) -> Result<Color, String> {
    name.parse()
        .map_err(|_| format!("the attacker is white or black, not {name}"))
}

impl Options {
    /// Each search's table and proofs in MB: `--memory` divided by
    /// `dfpn::split`, which gives the proofs what the budget needs where it
    /// can, or by default a table of about what a search fills in the time or
    /// nodes it has, some 10 MB a second or 20 bytes a node, as a power of two
    /// between 16 MB and 4 GB, and half that again for its proofs, or more
    /// where its budget needs it (`dfpn::proofs_needed`): a search stops
    /// when its proofs fill, once they have dropped their mates in one, while
    /// a full table costs little. So an hour has a 4 GB table and 5.4 GB of
    /// proofs. Its threads search as many times the nodes in its time, and
    /// share its memory.
    fn memory(&self) -> (usize, usize) {
        let threads = self.threads as f64;
        let needed = self.needed();
        if let Some(memory) = self.memory {
            return dfpn::split(memory, needed);
        }
        let filled = match self.nodes {
            Some(nodes) => nodes.div_ceil(50_000) as usize,
            None => (self.seconds.unwrap_or(DEFAULT_SECONDS) * 10.0 * threads).ceil() as usize,
        };
        let table = filled.next_power_of_two().clamp(16, 4096);
        (table, (table / 2).max(needed))
    }

    /// The megabytes of proofs that the budget needs.
    fn needed(&self) -> usize {
        let threads = self.threads as f64;
        let seconds = self.time_limit().map(|seconds| seconds * threads);
        dfpn::proofs_needed(seconds, self.nodes)
    }

    /// Whether `--memory` is very little for the budget.
    fn cramped(&self) -> bool {
        self.memory
            .is_some_and(|memory| dfpn::cramped(memory, self.needed()))
    }

    /// Each search's memory in all, table and proofs.
    fn memory_mb(&self) -> usize {
        let (table, proofs) = self.memory();
        table + proofs
    }

    /// A search's time limit: `--seconds` when given, else none under a node
    /// budget, else the default.
    fn time_limit(&self) -> Option<f64> {
        match (self.seconds, self.nodes) {
            (Some(seconds), _) => Some(seconds),
            (None, Some(_)) => None,
            (None, None) => Some(DEFAULT_SECONDS),
        }
    }

    /// When a search must stop, from now: its time limit, or a year for none.
    fn deadline(&self) -> Instant {
        Instant::now() + Duration::from_secs_f64(self.time_limit().unwrap_or(3.2e7))
    }

    /// The budgets a search has, for its result: its time limit, node budget,
    /// memory and longest win, where it has them.
    fn budgets(&self, result: &mut Value) {
        if let Some(seconds) = self.time_limit() {
            result["seconds"] = json!(seconds);
        }
        if let Some(nodes) = self.nodes {
            result["node_limit"] = json!(nodes);
        }
        result["memory_mb"] = json!(self.memory_mb());
        if self.threads > 1 {
            result["threads"] = json!(self.threads);
        }
        if let Some(most) = self.most {
            result["most"] = json!(most);
        }
        if self.shorten {
            result["shorten"] = json!(true);
        }
        if let Some(share) = self.drop_mates_at {
            result["drop_mates_at"] = json!(share);
        }
    }

    /// Refuses searches that together would take more than `--max-memory`,
    /// rather than shrink them, which would change their results. By default
    /// that is half the machine's memory: with the usual programs open, one
    /// search of 16 GB on a 24 GB Mac had part of its memory compressed and ran
    /// at a fifth of its speed. A server running nothing else can allow more.
    fn check_memory(&self, searches: usize) -> Result<(), String> {
        self.check_memory_mb(self.memory_mb(), searches)
    }

    /// `check_memory` for searches of `each` MB.
    fn check_memory_mb(&self, each: usize, searches: usize) -> Result<(), String> {
        let needed = each * searches;
        let Some(most) = self.max_memory.or_else(|| physical_mb().map(|mb| mb / 2)) else {
            return Ok(());
        };
        if needed > most {
            return Err(format!(
                "{searches} × {each} MB of searches exceed the {most} MB allowed: give fewer \
                 --workers, less --memory, or more --max-memory"
            ));
        }
        Ok(())
    }
}

/// This machine's memory in MB, if it can tell.
#[cfg(windows)]
fn physical_mb() -> Option<usize> {
    /// MEMORYSTATUSEX, of which only the physical memory is read here: the
    /// call reads its length and writes the rest.
    #[allow(dead_code)]
    #[repr(C)]
    struct MemoryStatus {
        length: u32,
        load: u32,
        physical: u64,
        rest: [u64; 6],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
    }
    let mut status = MemoryStatus {
        length: size_of::<MemoryStatus>() as u32,
        load: 0,
        physical: 0,
        rest: [0; 6],
    };
    // SAFETY: the structure has MEMORYSTATUSEX's layout and gives its length.
    let filled = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    filled.then_some((status.physical >> 20) as usize)
}

/// This machine's memory in MB, if it can tell. Read by a direct call:
/// starting `sysctl` would give it a copy of every open file for a moment,
/// which keeps the lock of a file closed meanwhile (`benchmark::run`).
#[cfg(target_os = "macos")]
fn physical_mb() -> Option<usize> {
    use std::ffi::{c_char, c_int, c_void};
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            value: *mut c_void,
            length: *mut usize,
            new_value: *mut c_void,
            new_length: usize,
        ) -> c_int;
    }
    let mut bytes = 0u64;
    let mut length = size_of::<u64>();
    // SAFETY: the name ends in a zero byte, the call writes at most `length`
    // bytes to `bytes`, which has as many, and no new value is given.
    let read = unsafe {
        sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut bytes).cast(),
            &mut length,
            std::ptr::null_mut(),
            0,
        )
    } == 0;
    read.then_some((bytes >> 20) as usize)
}

/// This machine's memory in MB, if it can tell.
#[cfg(not(any(windows, target_os = "macos")))]
fn physical_mb() -> Option<usize> {
    let info = fs::read_to_string("/proc/meminfo").ok()?;
    let line = info
        .lines()
        .find_map(|line| line.strip_prefix("MemTotal:"))?;
    let kilobytes: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
    Some((kilobytes >> 10) as usize)
}

/// The default file for `what`, if it has one: found by its name in the
/// working directory, else next to the program, as varifish finds its
/// networks; or, in neither, what to tell the user.
fn default_file(what: &str) -> Option<Result<PathBuf, String>> {
    let (name, url) = provari::defaults::listed(what)?;
    let beside = std::env::current_exe()
        .ok()
        .and_then(|program| Some(program.parent()?.join(name)));
    if let Some(path) = [Some(PathBuf::from(name)), beside]
        .into_iter()
        .flatten()
        .find(|path| path.is_file())
    {
        return Some(Ok(path));
    }
    Some(Err(format!(
        "{name} is neither in the working directory nor next to provari, so \
         the search goes without it: download it from {url}, or fetch every \
         game's with data/fetch.sh"
    )))
}

/// The options a search of `game` takes: where they name no network or
/// model, and `--guide` asks for no less, the game's default ones
/// (`default_file`), each that is missing told to `warn`. Only Atomic
/// interprets all four guide choices itself.
fn with_defaults(options: &Options, game: Game, warn: &mut dyn FnMut(&str)) -> Options {
    let guide = options.guide.as_deref();
    let mut options = options.clone();
    let atomic = game.name == variant::Atomic::NAME;
    if !atomic && matches!(guide, Some("hand" | "none" | "network")) {
        options.guide = None;
        if game.model.is_some() {
            options.model = None;
        }
    }
    if matches!(guide, Some("hand" | "none")) {
        if !atomic {
            options.network = None;
        }
        return options;
    }
    let mut take = |what: &str| match default_file(what)? {
        Ok(path) => Some(path),
        Err(missing) => {
            warn(&missing);
            None
        }
    };
    if options.network.is_none() {
        options.network = take(game.network);
        if options.model.is_none() && guide != Some("network") {
            options.model = game.model.and_then(take);
        }
    }
    options
}

/// Tells the user, on standard error, of a default file that is missing.
fn warn(missing: &str) {
    eprintln!("provari: {missing}");
}

/// What every search shares: the tablebases, the network, and the model.
#[derive(Default)]
struct Inputs {
    tables: Opened<board::Atom>,
    network: Option<nnue::Network>,
    model: Option<model::Model>,
}

impl Inputs {
    /// The inputs the options name, a search's defaults among them where
    /// `with_defaults` gave them.
    fn open(options: &Options) -> Result<Inputs, String> {
        let guide = options.guide.as_deref();
        let model = options
            .model
            .as_deref()
            .map(model::Model::load)
            .transpose()?;
        let network = match options.network.as_deref() {
            Some(path) => {
                let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
                if let Some(model) = &model {
                    model.belongs_to(&bytes)?;
                }
                Some(nnue::Network::from_bytes(&bytes)?)
            }
            None => None,
        };
        let inputs = Inputs {
            tables: Opened::open(options.tablebases.as_deref())?,
            network,
            model,
        };
        if inputs.network.is_none() && inputs.model.as_ref().is_some_and(|m| m.reads_layer()) {
            return Err("the model reads the network's first layer: give --network".into());
        }
        match guide {
            Some("model") if inputs.model.is_none() => Err("--guide model needs --model".into()),
            Some("network") if inputs.network.is_none() => {
                Err("--guide network needs --network".into())
            }
            _ => Ok(inputs),
        }
    }

    /// What guides the search: `--guide`'s choice, else the strongest there
    /// is: the model, else the network, else the hand-crafted evaluation.
    fn guide(&self, options: &Options) -> Guide<'_> {
        match options.guide.as_deref() {
            Some("none") => Guide::None,
            Some("hand") => Guide::Hand,
            guide => match (&self.model, &self.network) {
                (Some(model), network) if guide != Some("network") => {
                    Guide::Model(model, network.as_ref())
                }
                (_, Some(network)) => Guide::Network(network),
                _ => Guide::Hand,
            },
        }
    }

    /// Allocates the search's memory, returning an error rather than panicking
    /// if the system refuses it (which `provari uci` reports before going on).
    fn try_search(
        &self,
        root: &Atomic,
        attacker: Color,
        options: &Options,
    ) -> Result<Dfpn<'_>, std::collections::TryReserveError> {
        let mut search = Dfpn::try_with_threads(
            root,
            self.tables.syzygy.as_ref(),
            self.guide(options),
            options.deadline(),
            options.memory(),
            options.threads,
        )?;
        if options.cramped() {
            search.compact_table()?;
        }
        self.equip(&mut search);
        ready(&mut search, root, attacker, options);
        Ok(search)
    }

    /// As `try_search`, allocating exact table cluster and proof place counts
    /// for resuming a checkpoint.
    fn try_search_exact(
        &self,
        root: &Atomic,
        attacker: Color,
        table_clusters: usize,
        proofs_places: usize,
        options: &Options,
    ) -> Result<Dfpn<'_>, std::collections::TryReserveError> {
        let mut search = Dfpn::try_with_threads_exact(
            root,
            self.tables.syzygy.as_ref(),
            self.guide(options),
            options.deadline(),
            table_clusters,
            proofs_places,
            options.threads,
        )?;
        if options.cramped() {
            search.compact_table()?;
        }
        self.equip(&mut search);
        ready(&mut search, root, attacker, options);
        Ok(search)
    }

    /// Gives a new search the tables of distances to a win, if there are any.
    fn equip(&self, search: &mut Dfpn<'_>) {
        if let Some(distances) = self.tables.distances {
            search.aid().set_distances(distances);
        }
    }
}

/// Sets a new search up for `attacker`'s win as the options say: its node
/// budget, the most moves a win may take, what it reports while it goes on,
/// its seed, and when its proofs drop their mates in one.
fn ready<G: Commanded>(
    search: &mut Dfpn<'_, G>,
    root: &G::Pos,
    attacker: Color,
    options: &Options,
) {
    search.set_attacker(attacker);
    if let Some(nodes) = options.nodes {
        search.set_limit(nodes);
    }
    if let Some(most) = options.most {
        search.set_most(most);
        // Who looks for the shortest win sets a limit below one that is known.
        search.set_below_win(options.shorten);
    }
    // People are shown the line a search cut short stopped on, which a
    // search keeps only when asked, as it costs time.
    match &options.status {
        Some(status) => G::watch(search, status, root, attacker),
        None => {
            if let Some(seconds) = options.progress.filter(|&seconds| seconds > 0.0) {
                search.set_progress(Duration::from_secs_f64(seconds));
            }
        }
    }
    search.set_seed(options.seed);
    search.set_tablebase_wins(options.tablebase_wins);
    search.set_tablebase_playout(options.tablebase_playout);
    if let Some(share) = options.drop_mates_at {
        search.set_drop_mates_at(share);
    }
}

/// What a game's commands ask of it beyond its search (`chess::Rules`), so
/// that `prove` and `bench` are one code for every game (`run`): what a
/// command opens once for its searches, how it reads a position, how a
/// search is made for it, and how its proofs are written. As with the
/// search, what the games share is here, and a game names only what it has
/// of its own: Atomic nearly all of it, until its board is the others'.
trait Commanded: Proved {
    /// What a command opens once for all its searches: the guide and the
    /// tables its options name.
    type Inputs: Sync + Send + 'static;
    /// The default model paired with this game's network.
    const MODEL: Option<&'static str> = None;
    /// The extension of a proof's file in the game's format.
    const EXTENSION: &'static str = provari::chess::format::EXTENSION;
    /// Whether `--network` and `--tablebases` are for the game.
    const AIDED: bool = false;
    /// Whether `--network` is for the game, where the others are not.
    const NETWORKED: bool = false;
    /// Whether `--tablebases`, `--tablebase-wins` and `--tablebase-playout`
    /// are for the game.
    const TABLEBASES: bool = Self::AIDED;

    /// The inputs the options name, for a command that searches.
    fn open(options: &Options) -> Result<Self::Inputs, String>;

    /// Refuses the options the game's commands do not read, rather than
    /// ignore them.
    fn refuse(options: &Options) -> Result<(), String> {
        let aided = Self::AIDED;
        let tabled = Self::TABLEBASES;
        let wants_model = Self::MODEL.is_some() && options.guide.as_deref() == Some("model");
        if wants_model && options.model.is_none() {
            return Err("--guide model needs --model".into());
        }
        let given = [
            ("--model", options.model.is_some() && Self::MODEL.is_none()),
            (
                "--network",
                options.network.is_some() && !aided && !Self::NETWORKED,
            ),
            ("--guide", options.guide.is_some() && !wants_model),
            ("--tablebases", options.tablebases.is_some() && !tabled),
            ("--tablebase-wins", options.tablebase_wins && !tabled),
            (
                "--tablebase-playout",
                options.tablebase_playout.is_some() && !tabled,
            ),
            ("--objective", options.objective.is_some()),
            ("--pgn", options.pgn.is_some()),
            ("--until", options.until.is_some()),
        ];
        match given.iter().find(|(_, given)| *given) {
            Some((name, _)) => Err(format!(
                "{name} is not for --variant {} yet",
                options.variant
            )),
            None => Ok(()),
        }
    }

    /// A position of the game from its FEN.
    fn position(fen: &str) -> Result<Self::Pos, String> {
        provari::chess::parse_fen_as(fen, Self::CHESS960)
    }

    /// A bound on a win's attacker moves, if the game's proofs can record
    /// one so long.
    fn bound(most: u32) -> Result<u32, String> {
        provari::chess::search::most(most)
    }

    /// A search of `root` for `attacker`'s win, with the options' memory,
    /// threads and budgets (`ready`) and what the inputs give it (`equip`).
    fn search<'a>(
        inputs: &'a Self::Inputs,
        root: &Self::Pos,
        attacker: Color,
        options: &Options,
    ) -> Result<Dfpn<'a, Self>, String> {
        let mut search = Dfpn::for_rules(attacker, options.memory(), options.threads)
            .map_err(|error| format!("no memory for the search: {error}"))?;
        Self::equip(&mut search, inputs);
        ready(&mut search, root, attacker, options);
        Ok(search)
    }

    /// As `search`, allocating exact table cluster and proof place counts for
    /// resuming a checkpoint.
    fn search_exact<'a>(
        inputs: &'a Self::Inputs,
        root: &Self::Pos,
        attacker: Color,
        table_clusters: usize,
        proofs_places: usize,
        options: &Options,
    ) -> Result<Dfpn<'a, Self>, String> {
        let mut search =
            Dfpn::for_rules_exact(attacker, table_clusters, proofs_places, options.threads)
                .map_err(|error| format!("no memory for the search: {error}"))?;
        Self::equip(&mut search, inputs);
        ready(&mut search, root, attacker, options);
        Ok(search)
    }

    /// Maximum piece count covered by loaded Syzygy proof-stop tablebases, or
    /// 0 when none are loaded.
    fn tablebase_pieces(_: &Self::Inputs) -> u32 {
        0
    }

    /// Validates eligible proof-ending WDL tables and returns the canonical
    /// SHA-256 hex digest of their material keys, or empty when none are loaded.
    fn tablebase_wdl_sha256(_: &Self::Inputs) -> Result<String, String> {
        Ok(String::new())
    }

    /// The endings whose tables of distances to a win are loaded, whose
    /// positions' proofs a search leaves out of what it keeps.
    fn distance_tables(_: &Self::Inputs) -> Vec<String> {
        Vec::new()
    }

    /// Gives a new search what the command opened for the game.
    fn equip<'a>(_: &mut Dfpn<'a, Self>, _: &'a Self::Inputs) {}

    /// Has a search report to people as it goes (`text::Status`).
    fn watch(
        search: &mut Dfpn<'_, Self>,
        status: &text::Status,
        root: &Self::Pos,
        attacker: Color,
    ) {
        match status.every {
            Some(every) => search.set_progress_sink(every, status.sink(root.clone(), attacker)),
            None => search.keep_line(),
        }
    }

    /// The verdicts with which the tables can end a proof's lines.
    fn verdicts(_: &Self::Inputs) -> Option<Box<Decides<'_, Self::Kind>>> {
        None
    }

    /// Reads the proof of a win in `moves` back from a search and writes it
    /// into `path`, if given, by `threads` threads where the game's writer
    /// takes them.
    fn write(
        search: &Dfpn<'_, Self>,
        inputs: &Self::Inputs,
        root: &Self::Pos,
        moves: u32,
        path: Option<&Path>,
        _threads: usize,
    ) -> Result<Written, String> {
        let verdicts = Self::verdicts(inputs).filter(|_| search.tablebase_wins());
        let proof = from_search(search, root, moves, verdicts.as_deref())?;
        Written::kept(proof, path)
    }

    /// What `write` tells of a win where nobody asks for the proof itself:
    /// with tables of distances, a proof can take far longer to write than
    /// its win took to find.
    fn outline(
        search: &Dfpn<'_, Self>,
        inputs: &Self::Inputs,
        root: &Self::Pos,
        moves: u32,
        _threads: usize,
    ) -> Result<Written, String> {
        let verdicts = Self::verdicts(inputs).filter(|_| search.tablebase_wins());
        Ok(outline_search(search, root, moves, verdicts.as_deref())?.into())
    }

    /// What a search's result says for the game beyond what every game's
    /// does: the game's name, but for Atomic's, the program's own game.
    fn told(_: &Dfpn<'_, Self>, result: &mut Value) {
        result["variant"] = json!(Self::NAME);
    }

    /// The tables' verdict for the side to move, where the game's proofs let
    /// them end lines: true for a win, false for a loss.
    fn verdict(_: &Self::Inputs, _: &Self::Pos) -> Option<bool> {
        None
    }

    /// A winning move at a tablebase-won root, for `provari uci` when a
    /// 0-move tablebase win has no written proof moves.
    fn tablebase_move(_: &Self::Inputs, _: &Self::Pos) -> Option<shakmaty::Move> {
        None
    }

    /// A win as `provari uci` reports it, from the search that found it: its
    /// proof's length, whether its lines end at tablebase verdicts, and a
    /// longest line of it; under `go mate`, with the tablebase
    /// wins played out.
    fn described(
        search: &Dfpn<'_, Self>,
        inputs: &Self::Inputs,
        root: &Self::Pos,
        _attacker: Color,
        length: u32,
    ) -> Result<(u32, bool, Vec<shakmaty::Move>), String> {
        let written = Self::outline(search, inputs, root, length, 1)?;
        Ok((written.length, written.tablebases, written.longest.0))
    }

    /// A result for people (`text::result`).
    fn said(result: &Value, root: &Self::Pos, attacker: Color, proof: Option<&str>) -> String {
        text::result(result, root, attacker, proof, Self::NAME)
    }
}

/// Atomic's commands: the guide and the tablebases its options name, people
/// shown a status line and a result in words, and
/// proofs written from its search's moves (`format::write`).
impl Commanded for variant::Atomic {
    type Inputs = Inputs;
    const MODEL: Option<&'static str> = Some("atomic-model");
    const EXTENSION: &'static str = format::EXTENSION;
    const TABLEBASES: bool = true;

    fn open(options: &Options) -> Result<Inputs, String> {
        Inputs::open(options)
    }

    /// Atomic's commands read every option but Antichess's, which `parse`
    /// refuses.
    fn refuse(_: &Options) -> Result<(), String> {
        Ok(())
    }

    fn position(fen: &str) -> Result<Atomic, String> {
        position(fen)
    }

    /// Atomic's proofs record a win of any length.
    fn bound(most: u32) -> Result<u32, String> {
        Ok(most)
    }

    /// Returns an error if the search's memory cannot be allocated.
    fn search<'a>(
        inputs: &'a Inputs,
        root: &Atomic,
        attacker: Color,
        options: &Options,
    ) -> Result<Dfpn<'a>, String> {
        inputs
            .try_search(root, attacker, options)
            .map_err(|error| format!("the search's memory: {error}"))
    }

    fn search_exact<'a>(
        inputs: &'a Inputs,
        root: &Atomic,
        attacker: Color,
        table_clusters: usize,
        proofs_places: usize,
        options: &Options,
    ) -> Result<Dfpn<'a>, String> {
        inputs
            .try_search_exact(root, attacker, table_clusters, proofs_places, options)
            .map_err(|error| format!("the search's memory: {error}"))
    }

    fn tablebase_pieces(inputs: &Inputs) -> u32 {
        let syzygy = inputs.tables.syzygy.as_ref();
        syzygy.map_or(0, Tablebase::proof_pieces)
    }

    fn tablebase_wdl_sha256(inputs: &Inputs) -> Result<String, String> {
        let syzygy = inputs.tables.syzygy.as_ref();
        syzygy.map_or_else(|| Ok(String::new()), Tablebase::wdl_fingerprint)
    }

    fn distance_tables(inputs: &Inputs) -> Vec<String> {
        inputs.tables.names()
    }

    fn write(
        search: &Dfpn<'_>,
        inputs: &Inputs,
        root: &Atomic,
        moves: u32,
        path: Option<&Path>,
        threads: usize,
    ) -> Result<Written, String> {
        let syzygy = inputs.tables.syzygy.as_ref();
        let tablebase = syzygy.filter(|_| search.tablebase_wins());
        let proof = format::from_search(search, root, moves, tablebase, threads)?;
        Written::kept(proof, path)
    }

    /// Writes the proof all the same unless tables of distances tell its wins and
    /// no line may end at Syzygy's.
    fn outline(
        search: &Dfpn<'_>,
        inputs: &Inputs,
        root: &Atomic,
        moves: u32,
        threads: usize,
    ) -> Result<Written, String> {
        if !search.aid_kept().has_distances() || search.ends_at_syzygy() {
            return Self::write(search, inputs, root, moves, None, threads);
        }
        Ok(format::outline_search(search, root, moves, threads)?.into())
    }

    /// How many positions the tables of distances settled, where there are any.
    fn told(search: &Dfpn<'_>, result: &mut Value) {
        let aid = search.aid_kept();
        if aid.has_distances() {
            result["tablebase_hits"] = json!(aid.hits);
        }
    }

    fn verdicts(inputs: &Inputs) -> Option<Box<Decides<'_, board::Atom>>> {
        let syzygy = inputs.tables.syzygy.as_ref()?;
        Some(Box::new(|pos| syzygy.decides(pos)))
    }

    fn verdict(inputs: &Inputs, pos: &Atomic) -> Option<bool> {
        lines::Verdicts::verdict(&inputs.tables.syzygy.as_ref(), pos)
    }

    fn tablebase_move(inputs: &Inputs, pos: &Atomic) -> Option<shakmaty::Move> {
        inputs.tables.syzygy.as_ref()?.best_winning_move(pos)
    }

    /// Its tables end lines only when `TablebaseWins` is enabled and not under
    /// `go mate`.
    fn described(
        search: &Dfpn<'_>,
        inputs: &Inputs,
        root: &Atomic,
        attacker: Color,
        length: u32,
    ) -> Result<(u32, bool, Vec<shakmaty::Move>), String> {
        let written = Self::outline(search, inputs, root, length, 1)?;
        let (mut line, _) = written.longest;
        if line.is_empty() && root.turn() == attacker {
            let pos = board::Position::of(root);
            line.extend(
                search
                    .proof_move(&pos)
                    .map(|m| pos.to_shakmaty(m))
                    .or_else(|| Self::tablebase_move(inputs, root)),
            );
        }
        Ok((written.length, written.tablebases, line))
    }
}

/// Computes the deadline for the next search slice and whether another slice
/// may follow for periodic checkpointing (`--checkpoint-every`).
fn next_slice(remaining_secs: Option<f64>, every: Option<f64>) -> (Instant, bool) {
    let now = Instant::now();
    match (remaining_secs, every) {
        (Some(rem), Some(interval)) if interval < rem => {
            (now + Duration::from_secs_f64(interval.max(0.0)), true)
        }
        (None, Some(interval)) => (now + Duration::from_secs_f64(interval.max(0.0)), true),
        (Some(rem), _) => (now + Duration::from_secs_f64(rem.max(0.0)), false),
        (None, None) => (now + Duration::from_secs_f64(3.2e7), false),
    }
}

/// Searches one position for `attacker`'s win, by default the side to move's,
/// and writes its proof when it finds one.
fn run<G: Commanded>(
    fen: &str,
    attacker: Option<Color>,
    options: &Options,
    inputs: &G::Inputs,
    proof: Option<&Path>,
) -> Value {
    run_inner::<G>(fen, attacker, options, inputs, proof, None, None)
}

/// Searches one position, optionally resuming from `resume` and stopping
/// cleanly on `stop`, writing periodic and final checkpoints when
/// `options.checkpoint` is set.
#[allow(clippy::too_many_arguments)]
fn run_inner<G: Commanded>(
    fen: &str,
    attacker: Option<Color>,
    options: &Options,
    inputs: &G::Inputs,
    proof: Option<&Path>,
    resume: Option<&checkpoint::Header>,
    stop: Option<&'static AtomicBool>,
) -> Value {
    let root = match G::position(fen) {
        Ok(root) => root,
        Err(error) => return json!({ "error": error }),
    };
    let attacker = attacker.unwrap_or(root.turn());
    if let Some(Err(error)) = options.most.map(G::bound) {
        return json!({ "error": error });
    }
    let board = <G::Board as provari::chess::Play<G::Pos>>::of(&root);
    let root_hash = board.hash();
    let root_counter = board.halfmoves();
    let canon_fen = provari::chess::fen(&root);
    let tb_pieces = if options.tablebase_wins {
        G::tablebase_pieces(inputs)
    } else {
        0
    };
    let tb_wdl_sha256 = if options.tablebase_wins && options.checkpoint.is_some() {
        match G::tablebase_wdl_sha256(inputs) {
            Ok(digest) => digest,
            Err(error) => return json!({ "error": error }),
        }
    } else {
        String::new()
    };
    let distance_tables = G::distance_tables(inputs);
    let compat = checkpoint::Compatibility {
        variant: options.variant,
        root: &canon_fen,
        root_hash,
        root_counter,
        attacker,
        most: options.most,
        tablebase_wins: options.tablebase_wins,
        tablebase_pieces: tb_pieces,
        tablebase_wdl_sha256: &tb_wdl_sha256,
        distance_tables: &distance_tables,
    };
    if let Some(header) = resume
        && let Err(error) = header.validate(&compat)
    {
        return json!({ "error": error });
    }
    // A game already over has nothing to prove: the result says how it ended.
    if let Some((winner, reason)) = provari::chess::search::over(&root) {
        return json!({
            "found": false,
            "mate": null,
            "over": reason,
            "winner": winner.map(|color| if color.is_white() { "white" } else { "black" }),
            "nodes": 0,
            "ms": 0,
        });
    }
    // People are shown a win's longest line.
    let longest = options.status.is_some();
    // What the game's result says beyond every game's.
    let mut told = json!({});

    let (
        mut search,
        resumed,
        actual_mb,
        prior_nodes,
        prior_elapsed_ms,
        resumed_shorten,
        node_limit,
    ) = if let Some(header) = resume {
        let Some(path) = options.checkpoint.as_deref() else {
            return json!({ "error": "missing --checkpoint path" });
        };
        let (clusters, places) = match header.target_geometry(options.memory) {
            Ok(geometry) => geometry,
            Err(error) => return json!({ "error": error }),
        };
        let mb = checkpoint::Header::memory_mb_for(clusters, places);
        let mut search = match G::search_exact(inputs, &root, attacker, clusters, places, options) {
            Ok(search) => search,
            Err(error) => return json!({ "error": error }),
        };
        if let Some(status) = &options.status {
            status.note(&format!("Loading checkpoint {}...", path.display()));
        }
        let loaded = checkpoint::load(path, &mut search, &compat);
        if let Some(status) = &options.status {
            status.clear();
        }
        let loaded = match loaded {
            Ok(loaded) => loaded,
            Err(error) => return json!({ "error": error }),
        };
        let prior_nodes = search.nodes;
        let limit = options
            .nodes
            .map(|session_nodes| prior_nodes.saturating_add(session_nodes));
        if let Some(limit) = limit {
            search.set_limit(limit);
        }
        (
            search,
            true,
            Some(mb),
            prior_nodes,
            loaded.elapsed_ms,
            loaded.shorten,
            limit,
        )
    } else {
        let search = match G::search(inputs, &root, attacker, options) {
            Ok(search) => search,
            Err(error) => return json!({ "error": error }),
        };
        (search, false, None, 0, 0, None, options.nodes)
    };
    if let Some(stop) = stop {
        search.set_stop(stop);
    }
    // Chess's numbers hold for the playing network alone too.
    let guided = options.network.is_some()
        && (G::NAME != variant::Atomic::NAME || options.model.is_some())
        && matches!(options.guide.as_deref(), None | Some("model"));
    if let Some(when) = options.estimate.as_deref()
        && guided
    {
        search.keep_estimate(when != "final");
    }
    if options.trace {
        search.keep_trace();
    }

    let save_checkpoint = |search: &Dfpn<'_, G>,
                           elapsed_ms: u64,
                           shorten: Option<checkpoint::ShortenState>,
                           paused: bool|
     -> Result<checkpoint::Header, String> {
        let path = options.checkpoint.as_deref().expect("checkpoint path");
        if let Some(status) = &options.status {
            if paused {
                status.note(&format!(
                    "Saving checkpoint to {}... (Ctrl+C again to abort)",
                    path.display()
                ));
            } else {
                status.note(&format!("Saving checkpoint to {}...", path.display()));
            }
        }
        let saved = checkpoint::save(
            path,
            search,
            checkpoint::Meta {
                variant: options.variant,
                root: canon_fen.clone(),
                root_hash,
                root_counter,
                most: options.most,
                tablebase_pieces: tb_pieces,
                tablebase_wdl_sha256: tb_wdl_sha256.clone(),
                distance_tables: distance_tables.clone(),
                elapsed_ms,
                shorten_requested: options.shorten,
                shorten,
            },
        );
        if let Some(status) = &options.status {
            status.clear();
        }
        saved
    };

    // The clock and the time limit start once the search's memory is set
    // up, as an engine's do at `go`, after its hash is ready.
    let started = Instant::now();
    let mut session_search = Duration::ZERO;
    let mut remaining_secs = options.time_limit();
    let mut save_error: Option<String> = None;
    let mut shortened: Option<Shortened> = None;
    let mut shorten_resume: Option<checkpoint::ShortenState> = None;
    let mut moves: Option<u32>;
    let first_ms: u64;
    // Of the search for a first win, not of the shortening after it.
    let mut trace = Vec::new();
    let mut estimate = None;

    // People see the win that shortening goes on from, with the next status line.
    let tell = |search: &Dfpn<'_, G>, length: u32, done: &Shortened| {
        let Some(status) = options.status.as_ref().filter(|s| s.every.is_some()) else {
            return;
        };
        let mut win = json!({
            "found": true,
            "mate": length,
            "first_mate": done.first,
            "mate_ms": done.ms,
            "mate_nodes": done.nodes,
            "shortening": true,
            "tablebases": search.tablebase_wins(),
        });
        if let Some(longest) = longest_line(search, &root, length) {
            add_line::<G>(&mut win, longest);
        }
        status.tell(G::said(&win, &root, attacker, None));
    };

    let run_shorten = |search: &mut Dfpn<'_, G>,
                       mut best: u32,
                       mut done: Shortened,
                       session_search: &mut Duration,
                       remaining_secs: &mut Option<f64>,
                       save_error: &mut Option<String>|
     -> (u32, Shortened, Option<checkpoint::ShortenState>) {
        let mut completed_passes = done.passes;
        search.clear_stopped(Duration::ZERO);
        tell(search, best, &done);
        loop {
            if best <= 1 {
                done.shortest = true;
                break;
            }
            let hit_node_limit = node_limit.is_some_and(|limit| search.nodes >= limit);
            let interrupted = stop.is_some_and(|s| s.load(Ordering::Relaxed));
            if remaining_secs.is_some_and(|rem| rem <= 0.0) || hit_node_limit || interrupted {
                break;
            }
            let slice_start = Instant::now();
            let (deadline, may_continue) = next_slice(*remaining_secs, options.checkpoint_every);
            search.set_deadline(deadline);
            let prior_slice = *session_search;
            let shortening = search.shorten(&root, best, done.nodes, |search, length| {
                done.ms =
                    prior_elapsed_ms + (prior_slice + slice_start.elapsed()).as_millis() as u64;
                done.nodes = search.nodes;
                tell(search, length, &done);
            });
            let slice_elapsed = slice_start.elapsed();
            *session_search += slice_elapsed;
            if let Some(rem) = remaining_secs {
                *rem = (*rem - slice_elapsed.as_secs_f64()).max(0.0);
            }
            best = shortening.length;
            done.shortest = shortening.shortest;
            if shortening.shortest {
                done.passes = completed_passes + shortening.passes;
                break;
            }
            if shortening.passes > 0 {
                done.passes = completed_passes + shortening.passes;
                completed_passes += shortening.passes - 1;
            }
            let hit_node_limit = node_limit.is_some_and(|limit| search.nodes >= limit);
            let interrupted = stop.is_some_and(|s| s.load(Ordering::Relaxed));
            let budget_done =
                remaining_secs.is_some_and(|rem| rem <= 0.0) || hit_node_limit || interrupted;
            if search.proofs_full() || !may_continue || budget_done {
                break;
            }
            if options.checkpoint.is_some() {
                let state = checkpoint::ShortenState {
                    first: done.first,
                    first_ms: done.first_ms,
                    first_nodes: done.first_nodes,
                    best,
                    ms: done.ms,
                    nodes: done.nodes,
                    passes: completed_passes,
                };
                let pause_start = Instant::now();
                let saved = save_checkpoint(
                    search,
                    prior_elapsed_ms + session_search.as_millis() as u64,
                    Some(state),
                    false,
                );
                let pause_elapsed = pause_start.elapsed();
                if let Err(error) = saved {
                    *save_error = Some(error);
                    break;
                }
                search.clear_stopped(pause_elapsed);
            } else {
                search.clear_stopped(Duration::ZERO);
            }
        }
        let state = (!done.shortest).then_some(checkpoint::ShortenState {
            first: done.first,
            first_ms: done.first_ms,
            first_nodes: done.first_nodes,
            best,
            ms: done.ms,
            nodes: done.nodes,
            passes: completed_passes,
        });
        (best, done, state)
    };

    if let Some(state) = resumed_shorten {
        first_ms = state.first_ms;
        let done = Shortened {
            first: state.first,
            first_ms: state.first_ms,
            first_nodes: state.first_nodes,
            passes: state.passes,
            ms: state.ms,
            nodes: state.nodes,
            shortest: false,
        };
        let (best, done, state) = run_shorten(
            &mut search,
            state.best,
            done,
            &mut session_search,
            &mut remaining_secs,
            &mut save_error,
        );
        moves = Some(best);
        shortened = Some(done);
        shorten_resume = state;
    } else {
        loop {
            let slice_start = Instant::now();
            let (deadline, may_continue) = next_slice(remaining_secs, options.checkpoint_every);
            search.set_deadline(deadline);
            moves = search.solve(&root);
            let slice_elapsed = slice_start.elapsed();
            session_search += slice_elapsed;
            if let Some(rem) = &mut remaining_secs {
                *rem = (*rem - slice_elapsed.as_secs_f64()).max(0.0);
            }
            let hit_node_limit = node_limit.is_some_and(|limit| search.nodes >= limit);
            let interrupted = stop.is_some_and(|s| s.load(Ordering::Relaxed));
            let budget_done =
                remaining_secs.is_some_and(|rem| rem <= 0.0) || hit_node_limit || interrupted;
            if moves.is_some()
                || !search.stopped
                || search.proofs_full()
                || !may_continue
                || budget_done
            {
                break;
            }
            if options.checkpoint.is_some() {
                let pause_start = Instant::now();
                let saved = save_checkpoint(
                    &search,
                    prior_elapsed_ms + session_search.as_millis() as u64,
                    None,
                    false,
                );
                let pause_elapsed = pause_start.elapsed();
                if let Err(error) = saved {
                    save_error = Some(error);
                    break;
                }
                search.clear_stopped(pause_elapsed);
            } else {
                search.clear_stopped(Duration::ZERO);
            }
        }
        first_ms = prior_elapsed_ms + session_search.as_millis() as u64;
        trace = search.take_trace();
        if options.estimate.as_deref() != Some("live") {
            estimate = search.estimate();
        }
        if options.shorten
            && save_error.is_none()
            && let Some(length) = moves
        {
            // The proof as written can already be shorter, as each position's
            // shortest proof goes into it. But writing it can take longer than
            // the search did, and the next passes find as much within few nodes.
            let done = Shortened {
                first: length,
                first_ms,
                first_nodes: search.nodes,
                passes: 0,
                ms: first_ms,
                nodes: search.nodes,
                shortest: false,
            };
            let (best, done, state) = run_shorten(
                &mut search,
                length,
                done,
                &mut session_search,
                &mut remaining_secs,
                &mut save_error,
            );
            moves = Some(best);
            shortened = Some(done);
            shorten_resume = state;
        }
    }

    let written = moves.map(|moves| match proof {
        Some(path) => {
            let (path, threads) = (Some(path), options.threads);
            G::write(&search, inputs, &root, moves, path, threads)
        }
        None => G::outline(&search, inputs, &root, moves, options.threads),
    });
    let (full, dropped, short_drops) = (
        search.proofs_full(),
        search.mates_dropped,
        search.short_drops(),
    );
    let interrupted = stop.is_some_and(|s| s.load(Ordering::Relaxed));
    let unfinished_solve = moves.is_none() && (search.stopped || full);
    let unfinished_shorten = shorten_resume.is_some();
    let mut saved_checkpoint: Option<(String, checkpoint::Header)> = None;
    if options.checkpoint.is_some()
        && save_error.is_none()
        && (unfinished_solve || unfinished_shorten)
    {
        let total_ms = prior_elapsed_ms + session_search.as_millis() as u64;
        match save_checkpoint(&search, total_ms, shorten_resume, interrupted) {
            Ok(header) => {
                let path = options
                    .checkpoint
                    .as_deref()
                    .expect("checkpoint path")
                    .display()
                    .to_string();
                saved_checkpoint = Some((path, header));
            }
            Err(error) => save_error = Some(error),
        }
    }

    let hardest = moves.is_none().then(|| search.line());
    G::told(&search, &mut told);
    let (nodes, root_numbers) = (search.nodes, search.root_numbers);
    // The search's memory is let go before the clock stops.
    drop(search);
    let session_ms = if options.checkpoint.is_some() {
        session_search.as_millis() as u64
    } else {
        started.elapsed().as_millis() as u64
    };
    let elapsed = prior_elapsed_ms + session_ms;
    // The length of the proof as written: the format settles some positions
    // by their quickest win, so it can be shorter than the search's own.
    let mate = match &written {
        Some(Ok(written)) => Some(written.length),
        _ => moves,
    };
    let mut result = json!({
        "found": moves.is_some(),
        "mate": mate,
        "first_mate_ms": moves.map(|_| first_ms),
        "nodes": nodes,
        "ms": elapsed,
    });
    if attacker != root.turn() {
        result["attacker"] = json!(attacker.to_string());
    }
    options.budgets(&mut result);
    if let Some(mb) = actual_mb {
        result["memory_mb"] = json!(mb);
    }
    if resumed {
        result["resumed"] = json!(true);
        result["session_nodes"] = json!(nodes.saturating_sub(prior_nodes));
        result["session_ms"] = json!(session_ms);
    }
    if interrupted && (unfinished_solve || unfinished_shorten) {
        result["paused"] = json!(true);
    }
    if let Some((path, _)) = &saved_checkpoint {
        result["checkpoint"] = json!(path);
    }
    if let Some(shortened) = shortened {
        result["first_mate"] = json!(shortened.first);
        result["first_mate_ms"] = json!(shortened.first_ms);
        result["first_mate_nodes"] = json!(shortened.first_nodes);
        result["passes"] = json!(shortened.passes);
        result["mate_ms"] = json!(shortened.ms);
        result["mate_nodes"] = json!(shortened.nodes);
        result["shortest"] = json!(shortened.shortest);
    }
    // When the proofs dropped their mates in one, as they do when they first
    // fill, and how many times they dropped their short proofs, as they do
    // each time they fill after that.
    if let Some(nodes) = dropped {
        result["mates_dropped"] = json!(nodes);
    }
    if short_drops > 0 {
        result["short_drops"] = json!(short_drops);
    }
    if full {
        // A win found before the proofs filled, while shortening it, stands.
        if moves.is_some() {
            result["proofs_full"] = json!(true);
        } else if saved_checkpoint
            .as_ref()
            .is_some_and(|(_, h)| h.proofs_places >= provari::proofs::CAN_RESIZE_MIN)
        {
            result["error"] = json!("the proofs filled their memory: resume with more --memory");
        } else {
            result["error"] = json!("the proofs filled their memory: give more --memory");
        }
    }
    // An unproven root's numbers where the search stopped, which tell the
    // roots a longer search may prove; a disproof number of 0 settles that
    // no win exists (under a limit, none in so many moves).
    if let Some((proof, disproof)) = root_numbers
        && moves.is_none()
    {
        result["root"] = json!([proof, disproof]);
        if disproof == 0 {
            result["refuted"] = json!(true);
        }
    }
    // Cut short, the line the search stopped on, the hardest it met, with
    // the moves still open along it, where the search kept it: while it
    // reported, or for people (`Dfpn::line`).
    if let Some((line, open)) = hardest
        && !line.is_empty()
        && result.get("refuted").is_none()
    {
        result["line"] = json!(line);
        result["open"] = json!(open);
    }
    if let Some(estimate) = estimate {
        result["estimate"] = estimate.json();
    }
    if options.trace {
        result["trace"] = json!(trace);
    }
    match written {
        Some(Ok(written)) => {
            if proof.is_some() {
                result["proof_moves"] = json!(written.count);
            }
            // For people: a longest line, and whether lines may end at
            // tablebase wins, which makes the length a bound.
            if longest {
                add_line::<G>(&mut result, written.longest);
                if written.tablebases {
                    result["tablebases"] = json!(true);
                }
            }
        }
        Some(Err(error)) => result["error"] = json!(error),
        None => {}
    }
    if let Some(error) = save_error
        && result.get("error").is_none()
    {
        result["error"] = json!(error);
    }
    if let (Some(result), Value::Object(told)) = (result.as_object_mut(), told) {
        result.extend(told);
    }
    result
}

/// Adds a win's longest line to a result for people, with whether a tablebase win
/// ends it.
fn add_line<G: Commanded>(result: &mut Value, (line, at_table): Longest) {
    let uci = |m| provari::chess::move_to_uci(m, G::CHESS960);
    result["line"] = json!(line.into_iter().map(uci).collect::<Vec<_>>());
    if at_table {
        result["line_tablebase"] = json!(true);
    }
}

/// What `--shorten` did after the first win: its length as searched, when and
/// after how many nodes it was found, the passes run, when and after how many
/// nodes the best win was found, and whether the last pass settled that no
/// shorter win exists.
struct Shortened {
    first: u32,
    first_ms: u64,
    first_nodes: u64,
    passes: u32,
    ms: u64,
    nodes: u64,
    shortest: bool,
}

/// A proof written: its length, the number of moves written, whether lines may
/// end at tablebase wins, and a longest line, with whether it ends at one.
struct Written {
    length: u32,
    count: usize,
    tablebases: bool,
    longest: (Vec<shakmaty::Move>, bool),
    /// The proof's file, empty for an outline.
    bytes: Vec<u8>,
}

impl Written {
    /// A proof, its file written into `path`, if given.
    fn kept(
        proof: provari::chess::format::Written,
        path: Option<&Path>,
    ) -> Result<Written, String> {
        if let Some(path) = path {
            provari::chess::format::save(path, &proof.bytes)?;
        }
        Ok(proof.into())
    }
}

impl From<provari::chess::format::Written> for Written {
    fn from(proof: provari::chess::format::Written) -> Written {
        Written {
            length: proof.header.moves,
            count: proof.header.positions as usize,
            tablebases: proof.header.ends_at_tables(),
            longest: proof.longest,
            bytes: proof.bytes,
        }
    }
}

impl From<provari::chess::format::Outline> for Written {
    fn from(outline: provari::chess::format::Outline) -> Written {
        Written {
            length: outline.moves,
            count: 0,
            tablebases: outline.tablebases,
            longest: outline.longest,
            bytes: Vec::new(),
        }
    }
}

/// `provari refine PROOF --out REFINED.pvr`: makes a proof of any game, from
/// either side's move, smaller within a budget for all its searches
/// together, `--nodes`, `--seconds` or both, and writes it again
/// (`provari::refine`). `--objective size`,
/// the default, makes its tree smaller, `positions` the distinct positions
/// it lists. The searches take the usual `--tablebases`, `--network`,
/// `--model`, `--guide` and `--seed`.
fn refine(args: &[String]) -> Result<(), String> {
    let (free, options) = parse(args)?;
    if options.checkpoint.is_some() {
        return Err("--checkpoint is for prove".into());
    }
    let [input] = free.as_slice() else {
        return Err(
            "usage: provari refine PROOF --out REFINED.pvr --nodes N | --seconds S \
                    [--objective size|positions]"
                .into(),
        );
    };
    let bytes = fs::read(input).map_err(|error| format!("{input}: {error}"))?;
    let (header, indices) = provari::chess::format::decode(&bytes)?;
    let game = Game::named(header.variant)
        .map_err(|_| format!("a proof of {}, which provari does not read", header.variant))?;
    let options = with_defaults(&options, game, &mut warn);
    (game.refine)(&header, &indices, &options)
}

/// The tables of a game's command as the proofs' walks read them.
struct Verdicts<'a, G: Commanded>(&'a G::Inputs, bool);

impl<G: Commanded> lines::Verdicts<G::Pos> for Verdicts<'_, G> {
    fn verdict(&self, pos: &G::Pos) -> Option<bool> {
        self.1.then(|| G::verdict(self.0, pos)).flatten()
    }
}

/// `provari refine` for a proof of `G`'s game: each try is the game's own
/// search, with the guide and tables the options name, its memory sized for
/// the try's nodes.
fn refine_as<G: Commanded>(
    header: &provari::chess::format::Header,
    indices: &[u32],
    options: &Options,
) -> Result<(), String> {
    let out = options.out.clone().ok_or("needs --out")?;
    let objective = match options.objective.as_deref() {
        Some("positions") => provari::refine::Objective::Positions,
        _ => provari::refine::Objective::Size,
    };
    let inputs = G::open(options)?;
    let use_tb_leaves = header.ends_at_tables() || options.tablebase_wins;
    let told = !G::distance_tables(&inputs).is_empty();
    let result = std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(STACK)
            .spawn_scoped(scope, || {
                let tables = Verdicts::<G>(&inputs, use_tb_leaves);
                let (root, attacker, moves) = walk::strategy::<G::Kind>(header, indices, &tables)?;
                let settings = provari::refine::Settings {
                    objective,
                    nodes: options.nodes,
                    seconds: options.seconds,
                };
                // Each try: one thread, the try's nodes, and memory for them.
                let mut each = options.clone();
                (each.seconds, each.memory, each.threads, each.most) = (None, None, 1, None);
                (each.shorten, each.status, each.progress) = (false, None, None);
                each.tablebase_wins = use_tb_leaves;
                // A try's search is kept for the next of the same memory,
                // cleared, as making one takes its memory afresh.
                let mut kept: Option<((usize, usize), Dfpn<'_, G>)> = None;
                let mut search = |next: &G::Pos, budget: u64, end: Instant| {
                    each.nodes = Some(budget);
                    let memory = each.memory();
                    let search = match &mut kept {
                        Some((size, search)) if *size == memory => {
                            search.clear();
                            search.nodes = 0;
                            search.set_limit(budget);
                            search
                        }
                        _ => {
                            // The old memory goes before the new is taken.
                            kept = None;
                            let search = G::search(&inputs, next, attacker, &each)?;
                            &mut kept.insert((memory, search)).1
                        }
                    };
                    search.set_deadline(end);
                    let Some(length) = search.solve(next) else {
                        return Ok((search.nodes, None));
                    };
                    let proof = G::write(search, &inputs, next, length, None, 1)?;
                    let (header, indices) = provari::chess::format::decode(&proof.bytes)?;
                    let moves = walk::strategy::<G::Kind>(&header, &indices, &tables)?.2;
                    // A win that the tables of distances tell takes no nodes to
                    // find, but its positions take time to write.
                    let written = if told { header.positions } else { 0 };
                    Ok((search.nodes.max(written), Some(moves)))
                };
                let verdicts = G::verdicts(&inputs).filter(|_| use_tb_leaves);
                let verdicts = verdicts.as_deref();
                let written = |moves: &walk::Moves| {
                    provari::refine::written::<G::Kind>(&root, attacker, verdicts, moves)
                };
                let (moves, result) = provari::refine::refine(
                    &root,
                    attacker,
                    moves,
                    &tables,
                    &settings,
                    &mut search,
                    &|moves| written(moves).is_ok(),
                )?;
                provari::chess::format::save(&out, &written(&moves)?.bytes)?;
                Ok::<_, String>(result)
            })
            .expect("cannot start the refinement")
            .join()
            .expect("the refinement failed")
    })?;
    println!("{result}");
    Ok(())
}

/// Prints the network's evaluation of each position read from standard
/// input, one FEN a line, for the side to move: `provari eval [--variant V]
/// NETWORK`.
fn evaluate(args: &[String]) -> Result<(), String> {
    const USAGE: &str = "usage: provari eval [--variant V] NETWORK < FENS";
    let (variant, path) = match args {
        [path] => ("atomic", path),
        [flag, variant, path] if flag == "--variant" => (variant.as_str(), path),
        _ => return Err(USAGE.into()),
    };
    let path = Path::new(path);
    use provari::chess::Networks;
    use variant::{Antichess, Chess, Chess960, Crazyhouse, ThreeCheck};
    match variant {
        "atomic" => evaluate_with(&nnue::Network::<board::Atom>::load(path)?),
        // Castling rights are no input of the network: Chess960 is chess.
        Chess::NAME | Chess960::NAME => {
            evaluate_with(&nnue::Network::<<Chess as Networks>::Kind>::load(path)?)
        }
        ThreeCheck::NAME => evaluate_with(&nnue::Network::<<ThreeCheck as Networks>::Kind>::load(
            path,
        )?),
        Crazyhouse::NAME => evaluate_with(&nnue::Network::<<Crazyhouse as Networks>::Kind>::load(
            path,
        )?),
        Antichess::NAME => {
            let network = provari::antichess::aid::Guide::load(path)?;
            evaluate_lines(|fen| {
                let pos: shakmaty::variant::Antichess = provari::chess::parse_fen(fen)?;
                Ok(network.evaluate(&pos))
            })
        }
        other => Err(format!("provari has no network reader for {other}")),
    }
}

fn evaluate_with<K: nnue::Inputs>(network: &nnue::Network<K>) -> Result<(), String>
where
    K::Shakmaty: shakmaty::FromSetup,
{
    evaluate_lines(|fen| {
        let pos = provari::chess::position::Position::<K>::of(&provari::chess::parse_fen::<
            K::Shakmaty,
        >(fen)?);
        Ok(network.evaluate(&pos))
    })
}

fn evaluate_lines(mut evaluate: impl FnMut(&str) -> Result<i32, String>) -> Result<(), String> {
    for line in std::io::stdin().lines() {
        let line = line.map_err(|error| error.to_string())?;
        let fen = line.trim();
        if fen.is_empty() {
            continue;
        }
        println!("{}", evaluate(fen)?);
    }
    Ok(())
}

/// Searches one position and prints its result: for people (`text`), or
/// with `--json` as a line of JSON. Returns whether the result
/// holds no error, such as a bad FEN or a proof that could not be written,
/// which people read on standard error.
fn prove(args: &[String]) -> Result<bool, String> {
    let (free, mut options) = parse(args)?;
    let (fen, resume) = match options.checkpoint.as_deref() {
        Some(path) => match fs::metadata(path) {
            Ok(meta) => {
                if !meta.is_file() {
                    return Err(format!(
                        "{}: checkpoint path is not a regular file",
                        path.display()
                    ));
                }
                let header = checkpoint::peek(path)?;
                if let Some(error) = checkpoint::other_version(&header.version) {
                    return Err(error);
                }
                if options.variant_given {
                    if options.variant != header.variant {
                        return Err(format!(
                            "checkpoint is for --variant {}, not {}",
                            header.variant, options.variant
                        ));
                    }
                } else {
                    options.variant = cli_variant(&header.variant)?;
                }
                let short_resume = free.is_empty();
                let fen = if short_resume {
                    header.root.clone()
                } else {
                    free.join(" ")
                };
                if short_resume {
                    if options.attacker.is_none() {
                        options.attacker = Some(header.attacker);
                    }
                    if options.most.is_none() {
                        options.most = header.most;
                    }
                    if header.shorten_requested {
                        options.shorten = true;
                    }
                }
                if header.shorten.is_some() {
                    if options.most.is_some() && options.most != header.most {
                        return Err(
                            "cannot change --most while resuming a --shorten checkpoint".into()
                        );
                    }
                    options.shorten = true;
                    if options.most.is_none() {
                        options.most = header.most;
                    }
                }
                (fen, Some(header))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty())
                    && !parent.is_dir()
                {
                    return Err(format!(
                        "{}: checkpoint directory does not exist",
                        parent.display()
                    ));
                }
                if free.is_empty() {
                    return Err(format!(
                        "missing FEN ({} does not exist yet)",
                        path.display()
                    ));
                }
                (free.join(" "), None)
            }
            Err(error) => return Err(format!("{}: {error}", path.display())),
        },
        None => (free.join(" "), None),
    };
    if options.variant == cli_chess::ATOMIC {
        return prove_as::<variant::AtomicLayer>(&fen, options, resume);
    }
    let game = Game::named(options.variant)?;
    let options = with_defaults(&options, game, &mut warn);
    (game.prove)(&fen, options, resume)
}

/// Resolves `path` by canonicalizing the longest existing prefix of its
/// original components before appending any remaining components (preserving
/// filesystem symlink-then-`..` semantics even when the target file does not
/// exist yet).
fn normalize_path(path: &Path) -> PathBuf {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    let comps: Vec<_> = abs.components().collect();
    for split in (1..=comps.len()).rev() {
        let prefix: PathBuf = comps[..split].iter().collect();
        if let Ok(mut canon) = fs::canonicalize(&prefix) {
            for comp in &comps[split..] {
                match comp {
                    std::path::Component::CurDir => {}
                    std::path::Component::ParentDir => {
                        canon.pop();
                    }
                    other => canon.push(other),
                }
            }
            return canon;
        }
    }
    let mut cleaned = PathBuf::new();
    for comp in comps {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                cleaned.pop();
            }
            other => cleaned.push(other),
        }
    }
    cleaned
}

/// Whether two output paths refer to the same file (case-insensitively on
/// macOS and Windows).
fn paths_collide(a: &Path, b: &Path) -> bool {
    let a = normalize_path(a);
    let b = normalize_path(b);
    #[cfg(any(target_os = "macos", windows))]
    if let (Some(sa), Some(sb)) = (a.to_str(), b.to_str())
        && sa.eq_ignore_ascii_case(sb)
    {
        return true;
    }
    a == b
}

/// Refuses `--estimate` for searches that Provari can't tell enough of yet.
fn refuse_estimate<G: Commanded>(options: &Options) -> Result<(), String> {
    let limited = options.most.is_some();
    if options.estimate.is_none() || Dfpn::<G>::estimates(limited) {
        return Ok(());
    }
    let most = if limited { " with --most" } else { "" };
    let game = options.variant;
    Err(format!("--estimate is not for --variant {game}{most} yet"))
}

fn prove_as<G: Commanded>(
    fen: &str,
    mut options: Options,
    resume: Option<checkpoint::Header>,
) -> Result<bool, String> {
    G::refuse(&options)?;
    refuse_estimate::<G>(&options)?;
    if options.workers > 1 || options.out.is_some() {
        return Err("--workers and --out are for bench".into());
    }
    if options.through.is_some() {
        return Err("--through is for bench".into());
    }
    if options.trace && !options.json {
        return Err("--trace needs --json".into());
    }
    if let (Some(proof), Some(ckpt)) = (options.proofs.as_deref(), options.checkpoint.as_deref()) {
        let partial = proof.with_extension("partial");
        if paths_collide(proof, ckpt) || paths_collide(&partial, ckpt) {
            return Err(
                "--checkpoint and --proofs must not refer to the same file (or the proof's \
                 .partial temporary file)"
                    .into(),
            );
        }
    }
    if let Some(header) = &resume {
        let (clusters, places) = header.target_geometry(options.memory)?;
        let mb = checkpoint::Header::memory_mb_for(clusters, places);
        options.check_memory_mb(mb, 1)?;
    } else {
        options.check_memory(1)?;
    }
    if !options.json {
        options.status = Some(text::Status::new(options.progress));
    }
    let inputs = G::open(&options)?;
    let proof = options.proofs.clone();
    let guard = options.checkpoint.is_some().then(signal::Guard::install);
    let stop = guard.as_ref().map(signal::Guard::flag);
    let result = std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(STACK)
            .spawn_scoped(scope, || {
                run_inner::<G>(
                    fen,
                    options.attacker,
                    &options,
                    &inputs,
                    proof.as_deref(),
                    resume.as_ref(),
                    stop,
                )
            })
            .expect("cannot start the search")
            .join()
            .expect("the search failed")
    });
    drop(guard);
    let Some(status) = &options.status else {
        println!("{result}");
        return Ok(result.get("error").is_none());
    };
    status.clear();
    if let Ok(root) = G::position(fen) {
        let attacker = options.attacker.unwrap_or(root.turn());
        let path = proof.as_ref().map(|path| path.display().to_string());
        let said = G::said(&result, &root, attacker, path.as_deref());
        // An error before the search, such as an attacker it refuses, says
        // nothing else.
        if !said.is_empty() {
            println!("{said}");
        }
    }
    match result["error"].as_str() {
        Some(error) => {
            eprintln!("error: {error}");
            Ok(false)
        }
        None => Ok(true),
    }
}

/// Searches each position of a JSONL benchmark and appends a result for each.
fn bench(args: &[String]) -> Result<(), String> {
    let (free, options) = parse(args)?;
    if options.variant == cli_chess::ATOMIC {
        return bench_as::<variant::AtomicLayer>(&free, &options);
    }
    let game = Game::named(options.variant)?;
    let options = with_defaults(&options, game, &mut warn);
    (game.bench)(&free, &options)
}

fn bench_as<G: Commanded>(free: &[String], options: &Options) -> Result<(), String> {
    G::refuse(options)?;
    refuse_estimate::<G>(options)?;
    if options.checkpoint.is_some() {
        return Err("--checkpoint is for prove".into());
    }
    options.check_memory(options.workers)?;
    let inputs = G::open(options)?;
    benchmark::run(free, options, |position| {
        let id = position["id"].as_str().unwrap_or_default();
        let fen = position["fen"].as_str().unwrap_or_default();
        let proof = options
            .proofs
            .as_ref()
            .map(|dir| dir.join(format!("{id}.{}", G::EXTENSION)));
        let mut result = match own_options(position, options) {
            Ok(own) => run::<G>(fen, own.attacker, &own, &inputs, proof.as_deref()),
            Err(error) => json!({ "error": error }),
        };
        result["id"] = json!(id);
        result["engine"] = json!("prover-dfpn");
        if options.seed != 0 {
            result["seed"] = json!(options.seed);
        }
        result
    })
}

/// The options for one position of a benchmark: its own `attacker` and longest
/// win (`most`), else those given, and its own node limit (`budget`) where that
/// is lower than `--nodes`.
fn own_options(position: &Value, options: &Options) -> Result<Options, String> {
    let number = |name: &str, what: &str| match &position[name] {
        Value::Null => Ok(None),
        raw => raw
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("{name} {raw} is not a number of {what}")),
    };
    let mut own = options.clone();
    match &position["attacker"] {
        Value::Null => {}
        Value::String(name) => own.attacker = Some(side(name)?),
        other => return Err(format!("the attacker is white or black, not {other}")),
    }
    if let Some(most) = number("most", "moves")? {
        own.most = Some(
            most.try_into()
                .map_err(|_| format!("most {most} is not a number of moves"))?,
        );
    }
    if let Some(budget) = number("budget", "nodes")? {
        own.nodes = Some(options.nodes.map_or(budget, |nodes| nodes.min(budget)));
        // Without `--memory`, a search takes what its own budget needs.
        own.check_memory(options.workers)?;
    }
    Ok(own)
}

/// Shows a checked proof's lines, in its game: `provari line PROOF [MOVES]
/// [--tablebases DIR] [--pgn FILE [--until N]]` plays MOVES from its root
/// (SAN or UCI, move numbers allowed) and prints, against the proof's moves,
/// the most attacker moves the defender can last from there, the proof's
/// move, each defence with the attacker moves it lasts, longest first, and a
/// longest line. A tablebase win counts as won where it is reached, as in the
/// proof's length. `--pgn` writes the proof's tree from there as well, and
/// `--until N` stops it where the proof wins within N attacker moves.
fn line(args: &[String]) -> Result<(), String> {
    let (free, options) = parse(args)?;
    if options.checkpoint.is_some() {
        return Err("--checkpoint is for prove".into());
    }
    let (input, played) = free
        .split_first()
        .ok_or("usage: provari line PROOF [MOVES]")?;
    let bytes = fs::read(input).map_err(|error| format!("{input}: {error}"))?;
    let (header, indices) = provari::chess::format::decode(&bytes)?;
    use provari::board::Atom;
    use provari::chess::position::{Anti, Chess960, Crazy, Standard, ThreeChecks};
    use shakmaty::variant::Antichess;
    enum LineTables {
        None,
        Atomic(Tablebase),
        Chess(tablebase::Syzygy<shakmaty::Chess>),
        Antichess(tablebase::Syzygy<Antichess>),
    }
    let tables = match (header.variant, options.tablebases.as_deref()) {
        (_, None) => LineTables::None,
        ("atomic", Some(dir)) => {
            LineTables::Atomic(Tablebase::open(dir).map_err(|e| format!("tablebases: {e}"))?)
        }
        ("chess" | "chess960", Some(dir)) => LineTables::Chess(
            tablebase::Syzygy::<shakmaty::Chess>::open(dir)
                .map_err(|e| format!("tablebases: {e}"))?,
        ),
        ("antichess", Some(dir)) => LineTables::Antichess(
            tablebase::Syzygy::<Antichess>::open(dir).map_err(|e| format!("tablebases: {e}"))?,
        ),
        (other, Some(_)) => {
            return Err(format!("--tablebases is not for {other}'s proofs"));
        }
    };
    let pgn = options.pgn.as_deref();
    let played = played.join(" ");
    let result = std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(STACK)
            .spawn_scoped(scope, || {
                let (header, indices) = (&header, &indices[..]);
                let (played, until) = (played.as_str(), options.until);
                match (header.variant, &tables) {
                    ("atomic", LineTables::Atomic(tb)) => {
                        show_line::<Atom>(header, indices, &Some(tb), played, pgn, until)
                    }
                    ("atomic", _) => show_line::<Atom>(header, indices, &(), played, pgn, until),
                    ("chess", LineTables::Chess(tb)) => {
                        show_line::<Standard>(header, indices, &Some(tb), played, pgn, until)
                    }
                    ("chess", _) => show_line::<Standard>(header, indices, &(), played, pgn, until),
                    ("chess960", LineTables::Chess(tb)) => {
                        show_line::<Chess960>(header, indices, &Some(tb), played, pgn, until)
                    }
                    ("chess960", _) => {
                        show_line::<Chess960>(header, indices, &(), played, pgn, until)
                    }
                    ("3check", _) => {
                        show_line::<ThreeChecks>(header, indices, &(), played, pgn, until)
                    }
                    ("crazyhouse", _) => {
                        show_line::<Crazy>(header, indices, &(), played, pgn, until)
                    }
                    ("antichess", LineTables::Antichess(tb)) => {
                        show_line::<Anti>(header, indices, &Some(tb), played, pgn, until)
                    }
                    ("antichess", _) => show_line::<Anti>(header, indices, &(), played, pgn, until),
                    (other, _) => Err(format!("a proof of {other}, which provari does not read")),
                }
            })
            .expect("cannot start the walk")
            .join()
            .expect("the walk failed")
    })?;
    println!("{result}");
    Ok(())
}

/// Shows a proof's lines in its game, as `line` prints them, and writes its
/// tree where `pgn` names a file.
fn show_line<K: Walked>(
    header: &provari::chess::format::Header,
    indices: &[u32],
    tables: &impl lines::Verdicts<K::Shakmaty>,
    played: &str,
    pgn: Option<&Path>,
    until: Option<u32>,
) -> Result<Value, String> {
    let (root, mut proof) = lines::of::<K>(header, indices, tables)?;
    let (result, text) = lines::show(root, &mut proof, tables, played, pgn.is_some(), until)?;
    if let (Some(path), Some(text)) = (pgn, text) {
        fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use serde_json::{Value, json};
    use shakmaty::Color;

    use super::{Inputs, Options, parse};

    /// Atomic's search of one position, as its commands run it.
    fn run(
        fen: &str,
        attacker: Option<Color>,
        options: &Options,
        inputs: &Inputs,
        proof: Option<&Path>,
    ) -> Value {
        super::run::<provari::variant::Atomic>(fen, attacker, options, inputs, proof)
    }

    /// A game already over is not searched: the result says how it ended.
    #[test]
    fn says_how_a_game_ended() {
        let (_, options) = parse(&[]).unwrap();
        let inputs = Inputs::default();
        let exploded = "rnbq1bnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQ - 0 1";
        let result = run(exploded, None, &options, &inputs, None);
        assert_eq!(result["found"], false);
        assert_eq!(result["over"], "variant_loss");
        assert_eq!(result["winner"], "white");
        assert_eq!(result["nodes"], 0);
        let stalemate = run(
            "k7/8/1Q6/8/8/8/8/6K1 b - - 0 1",
            None,
            &options,
            &inputs,
            None,
        );
        assert_eq!(stalemate["over"], "stalemate");
        assert!(stalemate["winner"].is_null());
    }

    /// `--attacker` searches for the side not to move's win, and the result
    /// says whose; naming the side to move changes nothing.
    #[test]
    fn proves_a_win_for_either_side() {
        let args =
            |args: &[&str]| -> Vec<String> { args.iter().map(|arg| (*arg).to_owned()).collect() };
        let inputs = Inputs::default();
        // White's bishop has just checked; both king moves let it explode
        // the king.
        let fen = "rnbq1b1r/pp1pk2p/2pBppp1/8/3PP3/2N5/PPP2P1P/R2QKB1R b KQ - 1 1";
        let (_, options) = parse(&args(&["--nodes", "1000", "--attacker", "white"])).unwrap();
        let result = run(fen, options.attacker, &options, &inputs, None);
        assert_eq!(
            (&result["found"], &result["mate"], &result["attacker"]),
            (&json!(true), &json!(1), &json!("white"))
        );
        let (_, options) = parse(&args(&["--nodes", "1000"])).unwrap();
        let named = run(fen, Some(Color::Black), &options, &inputs, None);
        let unnamed = run(fen, None, &options, &inputs, None);
        assert!(named.get("attacker").is_none());
        assert_eq!(
            (&named["found"], &named["nodes"]),
            (&unnamed["found"], &unnamed["nodes"])
        );
        assert!(parse(&args(&["--attacker", "red"])).is_err());
    }

    /// `--threads` searches with threads that share the memory: they find
    /// the win one thread finds, and the result says how many. A search
    /// takes at least one thread.
    #[test]
    fn searches_with_threads() {
        let args =
            |args: &[&str]| -> Vec<String> { args.iter().map(|arg| (*arg).to_owned()).collect() };
        let inputs = Inputs::default();
        let fen = "r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1";
        let given = ["--nodes", "1000000", "--memory", "16", "--threads", "3"];
        let (_, options) = parse(&args(&given)).unwrap();
        let result = run(fen, None, &options, &inputs, None);
        assert_eq!(result["found"], true, "{result}");
        assert_eq!(result["threads"], 3);
        assert!(parse(&args(&["--threads", "0"])).is_err());
    }

    /// `--variant antichess` proves, benches and checks Antichess in every
    /// build: a bench's proofs pass `check`, a damaged one fails it, `--guide
    /// hand` searches unguided, and Atomic-only options are refused.
    #[test]
    fn proves_benches_and_checks_antichess() {
        let args =
            |args: &[&str]| -> Vec<String> { args.iter().map(|arg| (*arg).to_owned()).collect() };
        let base = std::env::temp_dir().join(format!("provari-antichess-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        // After 1. e3 d6, which White wins in 14 moves and not in 8.
        let fen = "rnbqkbnr/ppp1pppp/3p4/8/8/4P3/PPPP1PPP/RNBQKBNR w - - 0 2";
        let positions = base.join("positions.jsonl");
        std::fs::write(
            &positions,
            format!(
                "{}\n{}\n",
                json!({ "id": "won", "fen": fen, "most": 14 }),
                json!({ "id": "refuted", "fen": fen, "most": 8 }),
            ),
        )
        .unwrap();
        let (out, proofs) = (base.join("results.jsonl"), base.join("proofs"));
        let given = [
            positions.to_str().unwrap(),
            "--variant",
            "antichess",
            "--guide",
            "hand",
            "--out",
            out.to_str().unwrap(),
            "--proofs",
            proofs.to_str().unwrap(),
            "--memory",
            "16",
            "--threads",
            "2",
            "--workers",
            "2",
        ];
        super::bench(&args(&given)).unwrap();
        let results: Vec<Value> = std::fs::read_to_string(&out)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let result = |id: &str| results.iter().find(|r| r["id"] == id).unwrap().clone();
        assert_eq!(result("won")["found"], true);
        assert_eq!(result("won")["mate"], 14);
        assert_eq!(result("won")["threads"], 2);
        assert_eq!(result("refuted")["refuted"], true);
        let proof = proofs.join("won.pvr");
        let path = proof.to_str().unwrap();
        assert_eq!(
            super::check_variant(&args(&["--variant", "antichess", path])),
            Ok(true)
        );
        let mut bytes = std::fs::read(&proof).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        let damaged = base.join("damaged.pvr");
        std::fs::write(&damaged, bytes).unwrap();
        let damaged = damaged.to_str().unwrap();
        assert_eq!(
            super::check_variant(&args(&["--variant", "antichess", damaged])),
            Ok(false)
        );
        // Atomic-only options are refused on prove and bench.
        assert!(super::prove(&args(&[fen, "--variant", "antichess", "--model", "m"])).is_err());
        assert_eq!(
            super::prove(&args(&[
                fen,
                "--variant",
                "antichess",
                "--guide",
                "hand",
                "--most",
                "2",
                "--memory",
                "4",
                "--seed",
                "3"
            ])),
            Ok(true)
        );
        assert!(parse(&args(&["--variant", "horde"])).is_err());
        assert!(parse(&args(&["--variant", "antichess-layer"])).is_err());
        std::fs::remove_dir_all(base).unwrap();
    }

    /// `--variant chess` proves, benches and checks chess: a bench's proofs
    /// pass `check`, a damaged one fails it, a position's own attacker and
    /// bound count, and the options chess does not read are refused. And
    /// `--variant 3check`, `crazyhouse` and `antichess` do the same for
    /// Three-check, Crazyhouse and Antichess on chess's board.
    #[test]
    fn proves_benches_and_checks_chess() {
        let args =
            |args: &[&str]| -> Vec<String> { args.iter().map(|arg| (*arg).to_owned()).collect() };
        let base = std::env::temp_dir().join(format!("provari-chess-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        // King and queen against king: mate in two, 1. Kf7 Kh7 2. Qh1.
        let fen = "7k/8/5K2/8/8/8/8/Q7 w - - 0 1";
        let positions = base.join("positions.jsonl");
        std::fs::write(
            &positions,
            format!(
                "{}\n{}\n{}\n{}\n",
                json!({ "id": "won", "fen": fen }),
                json!({ "id": "refuted", "fen": fen, "most": 1 }),
                json!({ "id": "other", "fen": fen, "attacker": "black", "most": 3 }),
                json!({ "id": "bad", "fen": "no position" }),
            ),
        )
        .unwrap();
        let (out, proofs) = (base.join("results.jsonl"), base.join("proofs"));
        let given = [
            positions.to_str().unwrap(),
            "--variant",
            "chess",
            "--out",
            out.to_str().unwrap(),
            "--proofs",
            proofs.to_str().unwrap(),
            "--nodes",
            "100000",
            "--memory",
            "16",
            "--threads",
            "2",
            "--workers",
            "2",
            "--shorten",
        ];
        super::bench(&args(&given)).unwrap();
        let results: Vec<Value> = std::fs::read_to_string(&out)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let result = |id: &str| results.iter().find(|r| r["id"] == id).unwrap().clone();
        let won = result("won");
        assert_eq!((&won["found"], &won["mate"]), (&json!(true), &json!(2)));
        assert_eq!(
            (&won["shortest"], &won["threads"]),
            (&json!(true), &json!(2))
        );
        assert_eq!(
            (&won["variant"], &won["node_limit"]),
            (&json!("chess"), &json!(100_000))
        );
        assert_eq!(result("refuted")["refuted"], true);
        assert_eq!(result("refuted")["most"], 1);
        assert_eq!(result("other")["attacker"], "black");
        assert_eq!(result("other")["refuted"], true);
        assert!(result("bad")["error"].as_str().unwrap().contains("bad FEN"));
        let proof = proofs.join("won.pvr");
        assert!(won["proof_moves"].as_u64().is_some());
        assert_eq!(won["engine"], "prover-dfpn");
        let path = proof.to_str().unwrap();
        assert_eq!(
            super::check_variant(&args(&["--variant", "chess", path])),
            Ok(true)
        );
        // Every game's proofs are checked alike, but not as another game's.
        assert_eq!(super::check_variant(&args(&[path])), Ok(true));
        assert_eq!(
            super::check_variant(&args(&["--variant", "atomic", path])),
            Ok(false)
        );
        let mut bytes = std::fs::read(&proof).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        let damaged = base.join("damaged.pvr");
        std::fs::write(&damaged, bytes).unwrap();
        let damaged = damaged.to_str().unwrap();
        assert_eq!(
            super::check_variant(&args(&["--variant", "chess", damaged])),
            Ok(false)
        );
        let one = base.join("one.pvr");
        let one = one.to_str().unwrap();
        let proved = args(&[fen, "--variant", "chess", "--most", "2", "--proofs", one]);
        assert_eq!(super::prove(&proved), Ok(true));
        assert_eq!(
            super::check_variant(&args(&["--variant", "chess", one])),
            Ok(true)
        );
        for refused in [
            &["--guide", "model"][..],
            &["--tablebases", "tables"],
            &["--workers", "2"],
            &["--most", "5000"],
        ] {
            let given = [&[fen, "--variant", "chess"], refused].concat();
            assert_ne!(super::prove(&args(&given)), Ok(true), "{refused:?}");
        }
        assert!(parse(&args(&["--tablebase-playout", "auto"])).is_ok());
        assert_eq!(
            parse(&args(&["--tablebase-playout", "0"]))
                .unwrap()
                .1
                .tablebase_playout,
            Some(0)
        );
        assert_eq!(
            parse(&args(&["--tablebase-playout", "5"]))
                .unwrap()
                .1
                .tablebase_playout,
            Some(5)
        );
        assert!(parse(&args(&["--tablebase-playout", "bogus"])).is_err());
        assert!(
            parse(&args(&["--tablebase-wins"]))
                .unwrap()
                .1
                .tablebase_wins
        );
        // `line` reads every game's proofs, and `--tablebases` fails on a
        // missing folder for chess and is refused outright for 3check.
        assert_eq!(super::line(&args(&[one])), Ok(()));
        assert!(super::line(&args(&[one, "--tablebases", "tables"])).is_err());
        // Three-check, by the same commands: a rook's two checks win where
        // chess has no mate, and each checker call takes its own variant's
        // proofs alone.
        let checks = "4k3/8/8/8/8/8/8/R3K3 w - - 2+3 0 1";
        let third = base.join("third.pvr");
        let third = third.to_str().unwrap();
        let proved = args(&[checks, "--variant", "3check", "--proofs", third]);
        assert_eq!(super::prove(&proved), Ok(true));
        assert_eq!(
            super::check_variant(&args(&["--variant", "3check", third])),
            Ok(true)
        );
        assert_eq!(
            super::check_variant(&args(&["--variant", "chess", third])),
            Ok(false)
        );
        assert_eq!(
            super::check_variant(&args(&["--variant", "3check", one])),
            Ok(false)
        );
        let lines = base.join("checks.jsonl");
        std::fs::write(
            &lines,
            format!("{}\n", json!({ "id": "third", "fen": checks })),
        )
        .unwrap();
        let (out, proofs) = (base.join("checks-results.jsonl"), base.join("checks"));
        let given = [
            lines.to_str().unwrap(),
            "--variant",
            "3check",
            "--out",
            out.to_str().unwrap(),
            "--proofs",
            proofs.to_str().unwrap(),
            "--most",
            "3",
            "--shorten",
        ];
        super::bench(&args(&given)).unwrap();
        let result: Value =
            serde_json::from_str(std::fs::read_to_string(&out).unwrap().trim()).unwrap();
        assert_eq!(
            (&result["found"], &result["mate"], &result["variant"]),
            (&json!(true), &json!(2), &json!("3check"))
        );
        let written = proofs.join("third.pvr");
        assert_eq!(
            super::check_variant(&args(&["--variant", "3check", written.to_str().unwrap()])),
            Ok(true)
        );
        for refused in [
            &["--guide", "model"][..],
            &["--tablebases", "tables"],
            &["--tablebase-wins"],
            &["--tablebase-playout", "5"],
        ] {
            let given = [&[checks, "--variant", "3check"], refused].concat();
            assert_ne!(super::prove(&args(&given)), Ok(true), "{refused:?}");
        }
        assert!(super::line(&args(&[third, "--tablebases", "tables"])).is_err());
        assert!(parse(&args(&["--variant", "threecheck"])).is_err());
        // Crazyhouse: a queen and a rook in hand mate in two drops, at a
        // counter chess would call drawn.
        let hands = "4k3/8/8/4K3/8/8/8/8[RQ] w - - 120 90";
        let dropped = base.join("dropped.pvr");
        let dropped = dropped.to_str().unwrap();
        let given = [hands, "--variant", "crazyhouse", "--shorten"];
        let proved = args(&[&given[..], &["--proofs", dropped]].concat());
        assert_eq!(super::prove(&proved), Ok(true));
        assert_eq!(
            super::check_variant(&args(&["--variant", "crazyhouse", dropped])),
            Ok(true)
        );
        for other in ["chess", "3check"] {
            assert_eq!(
                super::check_variant(&args(&["--variant", other, dropped])),
                Ok(false)
            );
        }
        assert_eq!(
            super::check_variant(&args(&["--variant", "crazyhouse", one])),
            Ok(false)
        );
        // Antichess on the same board: Black, not to move, wins once White
        // has had to take its last piece, and without a limit.
        let giving = "8/8/8/8/8/8/R7/r7 w - - 0 1";
        let given_away = base.join("given.pvr");
        let given_away = given_away.to_str().unwrap();
        let antichess = "antichess";
        let given = [giving, "--variant", antichess, "--attacker", "black"];
        let proved = args(&[&given[..], &["--shorten", "--proofs", given_away]].concat());
        assert_eq!(super::prove(&proved), Ok(true));
        assert_eq!(
            super::check_variant(&args(&["--variant", antichess, given_away])),
            Ok(true)
        );
        for other in ["chess", "crazyhouse"] {
            assert_eq!(
                super::check_variant(&args(&["--variant", other, given_away])),
                Ok(false)
            );
        }
        assert_eq!(
            super::check_variant(&args(&["--variant", antichess, one])),
            Ok(false)
        );
        // Tables need a valid directory.
        let refused = args(&[giving, "--variant", antichess, "--tablebases", "none"]);
        assert_ne!(super::prove(&refused), Ok(true));
        // Atomic on the search those games share: the rook takes the pawn
        // beside the king, a proof of Atomic as any other.
        let blast = "4k3/4p3/8/8/8/8/8/4RK2 w - - 0 1";
        let blown = base.join("blown.pvr");
        let blown = blown.to_str().unwrap();
        let layer = "atomic-layer";
        let proved = args(&[blast, "--variant", layer, "--shorten", "--proofs", blown]);
        assert_eq!(super::prove(&proved), Ok(true));
        assert_eq!(
            super::check_variant(&args(&["--variant", layer, blown])),
            Ok(true)
        );
        for other in ["chess", "antichess"] {
            assert_eq!(
                super::check_variant(&args(&["--variant", other, blown])),
                Ok(false)
            );
        }
        assert_eq!(super::check_variant(&args(&[blown])), Ok(true));
        assert_eq!(
            super::check_variant(&args(&["--variant", "atomic", blown])),
            Ok(true)
        );
        assert_eq!(
            super::check_variant(&args(&["--variant", layer, one])),
            Ok(false)
        );
        // Atomic's own options stay Atomic's own search's.
        let refused = args(&[blast, "--variant", layer, "--guide", "hand"]);
        assert_ne!(super::prove(&refused), Ok(true));
        std::fs::remove_dir_all(base).unwrap();
    }

    /// Each game guided by a network has a default one, Atomic and chess
    /// with a model, which a search takes where it names none, or else is told how
    /// to get; `--guide hand` and `none` take none, and a network named
    /// stays the one.
    #[test]
    fn takes_each_games_default_network() {
        let args =
            |args: &[&str]| -> Vec<String> { args.iter().map(|arg| (*arg).to_owned()).collect() };
        for what in [
            "atomic",
            "atomic-model",
            "chess",
            "chess-model",
            "3check",
            "crazyhouse",
            "antichess",
        ] {
            let found = super::default_file(what).expect("a default");
            if let Err(missing) = found {
                assert!(missing.contains("https://github.com/aiorla/"), "{missing}");
            }
        }
        assert!(super::default_file("chess960").is_none());
        for (game, wanted) in [
            ("atomic", 2),
            ("chess", 2),
            ("chess960", 2),
            ("3check", 1),
            ("crazyhouse", 1),
            ("antichess", 1),
        ] {
            let (_, options) = parse(&args(&["--variant", game])).unwrap();
            let mut told = 0;
            let selected = super::Game::named(game).unwrap();
            let given = super::with_defaults(&options, selected, &mut |_| told += 1);
            let taken = usize::from(given.network.is_some()) + usize::from(given.model.is_some());
            assert_eq!(taken + told, wanted, "{game}");
            for guide in ["hand", "none"] {
                let (_, options) = parse(&args(&["--variant", game, "--guide", guide])).unwrap();
                let given = super::with_defaults(&options, selected, &mut |_| panic!("{game}"));
                assert!(given.network.is_none() && given.model.is_none(), "{game}");
            }
        }
        for game in ["chess", "chess960"] {
            let chess = super::Game::named(game).unwrap();
            assert_eq!(chess.network, "chess");
            assert_eq!(chess.model, Some("chess-model"));
            let (_, mut options) =
                parse(&args(&["--variant", game, "--network", "mine.nnue"])).unwrap();
            let given = super::with_defaults(&options, chess, &mut |_| panic!());
            assert_eq!(given.network.as_deref(), Some(Path::new("mine.nnue")));
            assert!(given.model.is_none());
            options.model = Some("mine.json".into());
            for guide in [None, Some("model"), Some("network"), Some("hand")] {
                options.guide = guide.map(str::to_owned);
                let given = super::with_defaults(&options, chess, &mut |_| panic!());
                assert_eq!(given.network.is_some(), guide != Some("hand"));
                assert_eq!(given.model.is_some(), matches!(guide, None | Some("model")));
            }
            let (_, options) = parse(&args(&["--variant", game, "--guide", "model"])).unwrap();
            assert!(
                super::with_defaults(&options, chess, &mut |_| {})
                    .guide
                    .is_some()
            );
        }
    }

    /// A misspelled option is refused, rather than taken for a FEN's field, a
    /// move or a file; a FEN's `-` fields still pass.
    #[test]
    fn refuses_unknown_options() {
        let args =
            |args: &[&str]| -> Vec<String> { args.iter().map(|arg| (*arg).to_owned()).collect() };
        assert_eq!(
            parse(&args(&["in.jsonl", "--tablebase", "tables"])).err(),
            Some("unknown option --tablebase: see provari --help".to_owned())
        );
        let fen = "8/8/8/8/8/8/8/K6k w - - 0 1";
        let (free, _) = parse(&args(&fen.split(' ').collect::<Vec<_>>())).unwrap();
        assert_eq!(free.join(" "), fen);
    }

    /// `prove` tells whether it met an error, for its exit code: a bad FEN,
    /// or a proof that cannot be written. A game already over is no error.
    #[test]
    fn prove_tells_its_errors() {
        let base = std::env::temp_dir().join(format!("provari-errors-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let prove = |fen: &str, proof: &Path| {
            let mut args: Vec<String> = fen.split(' ').map(str::to_owned).collect();
            args.extend(["--nodes", "100", "--proofs"].map(str::to_owned));
            args.push(proof.display().to_string());
            super::prove(&args)
        };
        let mate = "4k3/3p4/8/8/8/8/8/3RK3 w - - 0 1";
        let proof = base.join("win.pvr");
        assert_eq!(prove(mate, &proof), Ok(true));
        assert_eq!(prove("7k/8/8/8/8/8/8/K7 w - - 0 1", &proof), Ok(true));
        assert_eq!(prove("8/8/8/8/8/8/8/K7 w - - 0 1", &proof), Ok(false));
        assert_eq!(prove(mate, &base.join("none").join("win.pvr")), Ok(false));
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn checkpoint_paths_follow_platform_case_rules() {
        let dir = std::env::temp_dir().join(format!("provari-paths-{}", std::process::id()));
        let proof = dir.join("win.pvr");
        assert!(super::paths_collide(&proof, &dir.join("./win.pvr")));
        assert!(!super::paths_collide(&proof, &dir.join("win.ckpt")));
        assert_eq!(
            super::paths_collide(&proof, &dir.join("WIN.pvr")),
            cfg!(any(target_os = "macos", windows))
        );
    }

    /// Every system the tests run on tells its memory, which `--max-memory`
    /// takes half of by default.
    #[test]
    fn finds_the_machines_memory() {
        assert!(super::physical_mb().is_some_and(|mb| mb > 0));
    }

    /// `bench`'s input refuses a line without a string id, naming it, before
    /// any search starts; blank lines pass.
    #[test]
    fn bench_input_needs_string_ids() {
        let base = std::env::temp_dir().join(format!("provari-ids-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let input = base.join("in.jsonl");
        let out = base.join("out.jsonl");
        let (_, options) = parse(&["--out".to_owned(), out.display().to_string()]).unwrap();
        let free = [input.display().to_string()];
        let echo = |item: &Value| json!({ "id": item["id"] });
        let results = || std::fs::read_to_string(&out).unwrap().lines().count();
        std::fs::write(&input, "{\"id\": \"a\"}\n\n{\"id\": \"b\"}\n").unwrap();
        assert_eq!(super::benchmark::run(&free, &options, echo), Ok(()));
        assert_eq!(results(), 2);
        std::fs::write(&input, "{\"id\": \"c\"}\n{\"id\": 4}\n").unwrap();
        let error = super::benchmark::run(&free, &options, echo).unwrap_err();
        assert!(error.ends_with("line 2: no id, as a string"), "{error}");
        assert_eq!(results(), 2);
        std::fs::remove_dir_all(base).unwrap();
    }

    /// A search cut short tells the line it stopped on, with the moves open
    /// along it, where it kept it: while it reported, or for people; a
    /// refuted one does not. Shown to people, a win gives a longest line, one
    /// move for a mate in one.
    #[test]
    fn tells_the_line_a_search_stopped_on() {
        let args =
            |args: &[&str]| -> Vec<String> { args.iter().map(|arg| (*arg).to_owned()).collect() };
        let inputs = Inputs::default();
        let people = Some(super::text::Status::default());
        let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let budget = ["--nodes", "5000", "--memory", "16"];
        let (_, options) = parse(&args(&budget)).unwrap();
        let quiet = run(start, None, &options, &inputs, None);
        assert!(quiet.get("line").is_none(), "{quiet}");
        // Reporting, though never in so few nodes, or for people.
        let (_, reporting) =
            parse(&args(&[&budget[..], &["--progress", "1000"]].concat())).unwrap();
        let mut shown = options.clone();
        shown.status = people.clone();
        for options in [reporting, shown] {
            let cut = run(start, None, &options, &inputs, None);
            let (line, open) = (
                cut["line"].as_array().unwrap(),
                cut["open"].as_array().unwrap(),
            );
            assert!(!line.is_empty() && line.len() == open.len(), "{cut}");
            assert_eq!(cut["nodes"], quiet["nodes"]);
        }
        let (_, mut options) = parse(&args(&["--nodes", "5000", "--most", "1"])).unwrap();
        options.status = people.clone();
        let refuted = run(start, None, &options, &inputs, None);
        assert_eq!(refuted["refuted"], true);
        assert!(refuted.get("line").is_none(), "{refuted}");
        let mate = "4k3/3p4/8/8/8/8/8/3QK3 w - - 0 1";
        let (_, mut options) = parse(&args(&["--nodes", "1000"])).unwrap();
        assert!(
            run(mate, None, &options, &inputs, None)
                .get("line")
                .is_none()
        );
        options.status = people;
        let shown = run(mate, None, &options, &inputs, None);
        assert_eq!(shown["line"], json!(["d1d7"]), "{shown}");
    }

    /// A benchmark's position can name its attacker, its longest win and its
    /// own node limit, which only lowers `--nodes`. Each result has the limit
    /// it had and, with `--trace`, how its search went.
    #[test]
    fn positions_name_their_own_limits() {
        let args =
            |args: &[&str]| -> Vec<String> { args.iter().map(|arg| (*arg).to_owned()).collect() };
        let own = |position: Value, given: &[&str]| {
            super::own_options(&position, &parse(&args(given)).unwrap().1)
                .map(|own| (own.attacker, own.most, own.nodes))
        };
        assert_eq!(own(json!({}), &[]), Ok((None, None, None)));
        let given = ["--attacker", "white", "--most", "9", "--nodes", "500"];
        let (white, black) = (Some(shakmaty::Color::White), Some(shakmaty::Color::Black));
        assert_eq!(own(json!({}), &given), Ok((white, Some(9), Some(500))));
        let position = json!({ "attacker": "black", "most": 7, "budget": 400 });
        assert_eq!(
            own(position.clone(), &given),
            Ok((black, Some(7), Some(400)))
        );
        assert_eq!(own(position, &[]), Ok((black, Some(7), Some(400))));
        assert_eq!(
            own(json!({ "budget": 600 }), &given),
            Ok((white, Some(9), Some(500)))
        );
        for bad in [
            json!({ "attacker": "red" }),
            json!({ "attacker": 1 }),
            json!({ "most": "7" }),
            json!({ "most": 1u64 << 32 }),
            json!({ "budget": -1 }),
            json!({ "budget": "1G" }),
        ] {
            assert!(own(bad.clone(), &[]).is_err(), "{bad}");
        }

        let base = std::env::temp_dir().join(format!("provari-limits-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let (positions, out) = (base.join("positions.jsonl"), base.join("results.jsonl"));
        // White has no quick win here.
        let fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let rows = [
            json!({ "id": "own", "fen": fen, "budget": 2_000 }),
            json!({ "id": "given", "fen": fen }),
        ];
        std::fs::write(&positions, rows.map(|row| format!("{row}\n")).concat()).unwrap();
        super::bench(&args(&[
            positions.to_str().unwrap(),
            "--guide",
            "hand",
            "--nodes",
            "70000",
            "--memory",
            "4",
            "--trace",
            "--out",
            out.to_str().unwrap(),
        ]))
        .unwrap();
        let results: Vec<Value> = std::fs::read_to_string(&out)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        for (result, (limit, records)) in results.iter().zip([(2_000, 1), (70_000, 2)]) {
            assert_eq!(result["node_limit"], limit, "{result}");
            assert_eq!(result["found"], false, "{result}");
            let trace = result["trace"].as_array().unwrap();
            assert_eq!(trace.len(), records, "{result}");
            assert_eq!(trace.last().unwrap()["nodes"], result["nodes"], "{result}");
        }
        // For people, prove has nowhere to show a trace.
        assert!(super::prove(&args(&[fen, "--trace"])).is_err());
        // Estimates are only for the searches that they were learnt from.
        for (game, most, told) in [
            ("3check", None, "--variant 3check yet"),
            ("atomic", Some("9"), "--variant atomic with --most yet"),
        ] {
            let mut given = vec![fen, "--estimate", "final", "--variant", game];
            given.extend(["--guide", "hand"]);
            given.extend(most.iter().flat_map(|most| ["--most", *most]));
            let error = super::prove(&args(&given)).unwrap_err();
            assert_eq!(error, format!("--estimate is not for {told}"));
            given[0] = positions.to_str().unwrap();
            assert_eq!(super::bench(&args(&given)).unwrap_err(), error);
        }
        std::fs::remove_dir_all(base).unwrap();
    }

    /// `--progress` takes seconds, 0 for none, and `--json` asks for JSON.
    #[test]
    fn reads_progress_and_json() {
        let parsed = |args: &[&str]| {
            let args: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
            parse(&args).map(|(_, options)| (options.progress, options.json))
        };
        assert_eq!(parsed(&[]), Ok((None, false)));
        assert_eq!(
            parsed(&["--progress", "0", "--json"]),
            Ok((Some(0.0), true))
        );
        assert_eq!(parsed(&["--progress", "0.5"]), Ok((Some(0.5), false)));
        for bad in ["-1", "NaN", "inf", "soon"] {
            assert!(parsed(&["--progress", bad]).is_err(), "{bad}");
        }
    }

    /// The help lists every command, in lines of at most 80 characters.
    #[test]
    fn help_lists_every_command() {
        let help = super::help();
        let commands = ["prove", "bench", "check", "line", "refine", "eval", "uci"];
        for command in commands.iter().chain(&["version"]) {
            assert!(help.contains(&format!("\n  {command} ")), "{command}");
        }
        assert!(
            help.lines().all(|line| line.chars().count() <= 80),
            "{help}"
        );
    }

    /// `--seconds` and `--nodes` both count when given; a node budget alone
    /// has no time limit; with neither, a search has the default 10 s.
    #[test]
    fn budgets_combine_as_given() {
        let limit = |args: &[&str]| {
            let args: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
            let (_, options) = parse(&args).unwrap();
            (options.time_limit(), options.nodes)
        };
        assert_eq!(limit(&[]), (Some(10.0), None));
        assert_eq!(limit(&["--seconds", "60"]), (Some(60.0), None));
        assert_eq!(limit(&["--nodes", "1000"]), (None, Some(1000)));
        assert_eq!(
            limit(&["--nodes", "1000", "--seconds", "5"]),
            (Some(5.0), Some(1000))
        );
    }

    /// The default memory follows the budget, and the proofs grow past half
    /// the table only where a long budget needs them; `--memory` is divided
    /// as given.
    #[test]
    fn memory_follows_the_budget() {
        let memory = |args: &[&str]| {
            let args: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
            let (_, options) = parse(&args).unwrap();
            options.memory()
        };
        assert_eq!(memory(&[]), (128, 64));
        assert_eq!(memory(&["--seconds", "60"]), (1024, 512));
        assert_eq!(memory(&["--seconds", "1200"]), (4096, 2048));
        assert_eq!(memory(&["--seconds", "3600"]), (4096, 5400));
        assert_eq!(memory(&["--nodes", "32000000"]), (1024, 512));
        assert_eq!(memory(&["--nodes", "1000000000"]), (4096, 2862));
        assert_eq!(
            memory(&["--seconds", "3600", "--nodes", "32000000"]),
            (1024, 512)
        );
        assert_eq!(memory(&["--memory", "12000"]), (4096, 7904));
        // Given memory, the proofs take what the budget needs, up to three
        // quarters, and at least what the table's power of two leaves.
        assert_eq!(memory(&["--memory", "1024", "--seconds", "60"]), (512, 512));
        assert_eq!(
            memory(&["--memory", "4096", "--seconds", "600"]),
            (2048, 2048)
        );
        assert_eq!(
            memory(&["--memory", "2048", "--seconds", "3600"]),
            (512, 1536)
        );
        assert_eq!(
            memory(&["--memory", "8000", "--seconds", "7200"]),
            (2000, 6000)
        );
        assert_eq!(
            memory(&["--memory", "8000", "--nodes", "1000000000"]),
            (4096, 3904)
        );
        // Threads search as many times the nodes in the time, and share the
        // memory.
        assert_eq!(memory(&["--threads", "4"]), (512, 256));
        assert_eq!(
            memory(&["--threads", "8", "--seconds", "600"]),
            (4096, 7200)
        );
        assert_eq!(
            memory(&["--threads", "8", "--nodes", "32000000"]),
            (1024, 512)
        );
    }

    #[test]
    fn refuses_invalid_seconds_and_workers() {
        for args in [
            ["--seconds", "-1"].as_slice(),
            &["--seconds", "NaN"],
            &["--seconds", "inf"],
            &["--seconds", "2e9"],
            &["--workers", "0"],
            &["--checkpoint-every", "0", "--checkpoint", "c"],
            &["--checkpoint-every", "-5", "--checkpoint", "c"],
            &["--checkpoint-every", "NaN", "--checkpoint", "c"],
            &["--checkpoint-every", "10"],
        ] {
            let args: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
            assert!(parse(&args).is_err(), "accepted {args:?}");
        }
    }

    /// `--checkpoint` pauses and resumes `prove` across every variant (with
    /// both full and short resume commands, changed thread counts, mid-shorten
    /// resume, `--most` transitions, and periodic saves), writing proofs that
    /// pass the independent checker, and refuses incompatible or non-`prove`
    /// invocations.
    #[test]
    fn checkpoints_pause_and_resume_across_variants() {
        use std::sync::atomic::AtomicBool;

        let args =
            |args: &[&str]| -> Vec<String> { args.iter().map(|arg| (*arg).to_owned()).collect() };
        let base = std::env::temp_dir().join(format!("provari-cli-ckpt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        // 1. Atomic: pause via `run_inner`, resume with short form and 2 threads,
        //    and check the resulting proof.
        let atomic_fen = "r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1";
        let atomic_ckpt = base.join("atomic.ckpt");
        let atomic_proof = base.join("atomic.pvr");
        let atomic_ckpt_s = atomic_ckpt.to_str().unwrap();
        let atomic_proof_s = atomic_proof.to_str().unwrap();
        assert_eq!(
            super::prove(&args(&[
                atomic_fen,
                "--guide",
                "hand",
                "--nodes",
                "200",
                "--memory",
                "8",
                "--checkpoint",
                atomic_ckpt_s,
            ])),
            Ok(true)
        );
        assert!(atomic_ckpt.is_file());
        // Short resume form (no FEN, changed threads) proves and writes a valid .pvr.
        assert_eq!(
            super::prove(&args(&[
                "--guide",
                "hand",
                "--threads",
                "2",
                "--nodes",
                "500000",
                "--checkpoint",
                atomic_ckpt_s,
                "--proofs",
                atomic_proof_s,
            ])),
            Ok(true)
        );
        assert_eq!(
            super::check_variant(&args(&["--variant", "atomic", atomic_proof_s])),
            Ok(true)
        );

        // 2. Every other variant: atomic-layer, chess, chess960, 3check,
        //    crazyhouse, antichess (including --attacker black).
        struct Case {
            variant: &'static str,
            fen: &'static str,
            attacker: Option<&'static str>,
            most: Option<&'static str>,
            pause_nodes: &'static str,
            resume_nodes: &'static str,
        }
        let cases = [
            Case {
                variant: "atomic-layer",
                fen: "r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1",
                attacker: None,
                most: None,
                pause_nodes: "100",
                resume_nodes: "500000",
            },
            Case {
                variant: "chess",
                fen: "4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1",
                attacker: None,
                most: None,
                pause_nodes: "10",
                resume_nodes: "500000",
            },
            Case {
                variant: "chess960",
                fen: "4k3/8/8/8/8/8/8/1R2K3 w B - 0 1",
                attacker: None,
                most: None,
                pause_nodes: "10",
                resume_nodes: "500000",
            },
            Case {
                variant: "3check",
                fen: "4k3/8/8/8/8/8/8/R3K3 w - - 3+3 0 1",
                attacker: None,
                most: None,
                pause_nodes: "10",
                resume_nodes: "500000",
            },
            Case {
                variant: "crazyhouse",
                fen: "4k3/8/8/4K3/8/8/8/8[RR] w - - 0 1",
                attacker: None,
                most: None,
                pause_nodes: "10",
                resume_nodes: "500000",
            },
            Case {
                variant: "antichess",
                fen: "rnbqkbnr/ppp1pppp/3p4/8/8/4P3/PPPP1PPP/RNBQKBNR w - - 0 2",
                attacker: None,
                most: Some("14"),
                pause_nodes: "40",
                resume_nodes: "500000",
            },
            Case {
                variant: "chess",
                fen: "4k3/8/8/8/8/2q5/8/4K3 w - - 0 1",
                attacker: Some("black"),
                most: None,
                pause_nodes: "10",
                resume_nodes: "500000",
            },
        ];
        for (i, case) in cases.iter().enumerate() {
            let (variant, fen, attacker, most, pause_nodes, resume_nodes) = (
                case.variant,
                case.fen,
                case.attacker,
                case.most,
                case.pause_nodes,
                case.resume_nodes,
            );
            let ckpt = base.join(format!("{variant}-{i}.ckpt"));
            let pvr = base.join(format!("{variant}-{i}.pvr"));
            let ckpt_s = ckpt.to_str().unwrap();
            let pvr_s = pvr.to_str().unwrap();
            let mut first = vec![
                fen,
                "--variant",
                variant,
                "--nodes",
                pause_nodes,
                "--memory",
                "8",
                "--checkpoint",
                ckpt_s,
            ];
            if variant != "atomic-layer" {
                first.extend(["--guide", "hand"]);
            }
            if let Some(a) = attacker {
                first.extend(["--attacker", a]);
            }
            if let Some(m) = most {
                first.extend(["--most", m]);
            }
            assert_eq!(super::prove(&args(&first)), Ok(true), "{variant} pause");
            assert!(ckpt.is_file(), "{variant} did not write checkpoint");

            // Mismatched variant is refused (atomic vs atomic-layer too).
            let wrong_variant = if variant == "atomic-layer" {
                "atomic"
            } else {
                "atomic-layer"
            };
            assert!(
                super::prove(&args(&[
                    "--variant",
                    wrong_variant,
                    "--checkpoint",
                    ckpt_s,
                    "--nodes",
                    "10",
                ]))
                .is_err(),
                "{variant} accepted wrong variant {wrong_variant}"
            );

            // Short resume infers variant, FEN, attacker, and most.
            let mut second = vec![
                "--nodes",
                resume_nodes,
                "--threads",
                "2",
                "--checkpoint",
                ckpt_s,
                "--proofs",
                pvr_s,
            ];
            if variant != "atomic-layer" {
                second.extend(["--guide", "hand"]);
            }
            assert_eq!(super::prove(&args(&second)), Ok(true), "{variant} resume");
            assert_eq!(
                super::check_variant(&args(&["--variant", variant, pvr_s])),
                Ok(true),
                "{variant} proof failed check"
            );
        }

        // 3. Mid-`--shorten` pause and resume via `run_inner` to inspect JSON directly.
        let inputs = Inputs::default();
        let chess_inputs: <provari::variant::Chess as super::Commanded>::Inputs =
            (None, None, None);
        let shorten_fen = "4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1";
        let shorten_ckpt = base.join("shorten.ckpt");
        let shorten_p1 = base.join("shorten-1.pvr");
        let shorten_p2 = base.join("shorten-2.pvr");
        // Find how many nodes the first win takes so we can stop mid-shorten.
        let (_, probe_opts) = parse(&args(&[
            "--variant",
            "chess",
            "--nodes",
            "500000",
            "--memory",
            "8",
        ]))
        .unwrap();
        let probe = super::run_inner::<provari::variant::Chess>(
            shorten_fen,
            None,
            &probe_opts,
            &chess_inputs,
            None,
            None,
            None,
        );
        assert_eq!(probe["found"], true, "{probe}");
        let first_nodes = probe["nodes"].as_u64().unwrap();
        let mid_budget = (first_nodes + 10).to_string();
        let (_, mut s1_opts) = parse(&args(&[
            "--variant",
            "chess",
            "--shorten",
            "--nodes",
            &mid_budget,
            "--memory",
            "8",
            "--checkpoint",
            shorten_ckpt.to_str().unwrap(),
        ]))
        .unwrap();
        s1_opts.json = true;
        let r1 = super::run_inner::<provari::variant::Chess>(
            shorten_fen,
            None,
            &s1_opts,
            &chess_inputs,
            Some(&shorten_p1),
            None,
            None,
        );
        assert_eq!(r1["found"], true, "{r1}");
        assert_eq!(r1["shortest"], false, "{r1}");
        assert!(r1["checkpoint"].is_string(), "{r1}");
        assert_eq!(
            super::check_variant(&args(&["--variant", "chess", shorten_p1.to_str().unwrap()])),
            Ok(true)
        );
        let header = provari::checkpoint::peek(&shorten_ckpt).unwrap();
        assert!(header.shorten.is_some(), "{header:?}");

        let (_, mut s2_opts) = parse(&args(&[
            "--variant",
            "chess",
            "--shorten",
            "--nodes",
            "2000000",
            "--checkpoint",
            shorten_ckpt.to_str().unwrap(),
        ]))
        .unwrap();
        s2_opts.json = true;
        let r2 = super::run_inner::<provari::variant::Chess>(
            shorten_fen,
            None,
            &s2_opts,
            &chess_inputs,
            Some(&shorten_p2),
            Some(&header),
            None,
        );
        assert_eq!(r2["found"], true, "{r2}");
        assert_eq!(r2["shortest"], true, "{r2}");
        assert_eq!(r2["resumed"], true, "{r2}");
        assert!(r2.get("checkpoint").is_none(), "{r2}");
        assert!(r2["mate"].as_u64().unwrap() <= r1["mate"].as_u64().unwrap());
        assert_eq!(
            super::check_variant(&args(&["--variant", "chess", shorten_p2.to_str().unwrap()])),
            Ok(true)
        );

        // 4. External stop flag (`paused: true`) and periodic `--checkpoint-every`.
        static TEST_STOP: AtomicBool = AtomicBool::new(false);
        TEST_STOP.store(true, std::sync::atomic::Ordering::SeqCst);
        let paused_ckpt = base.join("paused.ckpt");
        let (_, paused_opts) = parse(&args(&[
            "--nodes",
            "500000",
            "--memory",
            "8",
            "--checkpoint",
            paused_ckpt.to_str().unwrap(),
        ]))
        .unwrap();
        let paused_res = super::run_inner::<provari::variant::Atomic>(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            None,
            &paused_opts,
            &inputs,
            None,
            None,
            Some(&TEST_STOP),
        );
        assert_eq!(paused_res["found"], false, "{paused_res}");
        assert_eq!(paused_res["paused"], true, "{paused_res}");
        assert!(paused_res["checkpoint"].is_string(), "{paused_res}");
        assert!(paused_ckpt.is_file());

        let every_ckpt = base.join("every.ckpt");
        let (_, every_opts) = parse(&args(&[
            "--seconds",
            "0.05",
            "--checkpoint-every",
            "0.01",
            "--memory",
            "8",
            "--checkpoint",
            every_ckpt.to_str().unwrap(),
        ]))
        .unwrap();
        let every_res = super::run_inner::<provari::variant::Atomic>(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            None,
            &every_opts,
            &inputs,
            None,
            None,
            None,
        );
        assert_eq!(every_res["found"], false, "{every_res}");
        assert!(every_res["checkpoint"].is_string(), "{every_res}");
        assert!(provari::checkpoint::peek(&every_ckpt).is_ok());

        // 5. Refusals: non-`prove` commands, missing FEN/dir, shrinking memory,
        //    mismatched FEN / attacker / --tablebase-wins.
        let dummy = base.join("dummy.jsonl");
        std::fs::write(&dummy, "").unwrap();
        assert!(
            super::bench(&args(&[
                dummy.to_str().unwrap(),
                "--out",
                base.join("out.jsonl").to_str().unwrap(),
                "--checkpoint",
                atomic_ckpt_s,
            ]))
            .is_err()
        );
        assert!(super::uci::run(&args(&["--checkpoint", atomic_ckpt_s])).is_err());
        assert!(
            super::refine(&args(&[
                atomic_proof_s,
                "--out",
                base.join("ref.pvr").to_str().unwrap(),
                "--nodes",
                "10",
                "--checkpoint",
                atomic_ckpt_s,
            ]))
            .is_err()
        );
        assert!(super::line(&args(&[atomic_proof_s, "--checkpoint", atomic_ckpt_s])).is_err());
        assert!(
            super::prove(&args(&[
                "--checkpoint",
                base.join("missing.ckpt").to_str().unwrap(),
            ]))
            .is_err()
        );
        assert!(
            super::prove(&args(&[
                atomic_fen,
                "--checkpoint",
                base.join("no-such-dir").join("c.ckpt").to_str().unwrap(),
            ]))
            .is_err()
        );
        // Shrinking memory below checkpoint's 8 MB fails cleanly.
        assert!(
            super::prove(&args(&[
                "--guide",
                "hand",
                "--memory",
                "2",
                "--nodes",
                "10",
                "--checkpoint",
                atomic_ckpt_s,
            ]))
            .is_err()
        );
        // Mismatched FEN, attacker, and --tablebase-wins fail cleanly.
        assert_eq!(
            super::prove(&args(&[
                "4k3/8/8/8/8/8/8/4K2R w K - 0 1",
                "--guide",
                "hand",
                "--nodes",
                "10",
                "--checkpoint",
                atomic_ckpt_s,
            ])),
            Ok(false)
        );
        assert_eq!(
            super::prove(&args(&[
                atomic_fen,
                "--guide",
                "hand",
                "--attacker",
                "black",
                "--nodes",
                "10",
                "--checkpoint",
                atomic_ckpt_s,
            ])),
            Ok(false)
        );
        assert_eq!(
            super::prove(&args(&[
                atomic_fen,
                "--guide",
                "hand",
                "--tablebase-wins",
                "--nodes",
                "10",
                "--checkpoint",
                atomic_ckpt_s,
            ])),
            Ok(false)
        );

        std::fs::remove_dir_all(base).unwrap();
    }
}
