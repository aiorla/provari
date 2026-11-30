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
//! strongest evaluation there is guides the search: a provability model
//! (`--model FILE`), else varifish's network (`--network FILE`), else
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
//! `--variant chess` has `prove`, `bench` and `check` do the same for
//! standard chess's forced mates, and `--variant 3check` and `crazyhouse` for
//! Three-check's and Crazyhouse's forced wins (`cli_chess`), as
//! `--variant antichess-layer` does for Antichess on the same board, whose
//! own commands (`--variant antichess`, `cli_antichess`) run the same search,
//! and `--variant atomic-layer` for Atomic on the search those games share,
//! without what Atomic's own adds. `prove` and `bench` are one code for
//! every game (`run`), which asks a game for what its commands have of
//! their own (`Commanded`): so each game's results hold the same fields, a
//! game's name (`variant`) but for Atomic's.

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use shakmaty::{Color, Position as _, variant::Atomic};

// `check` shares no code with the rest, in either direction: see its
// documentation.
use provari::chess::Rules;
use provari::{
    STACK, board, dfpn, ending, format, lines, model, nnue, position, search, tablebase, variant,
    walk,
};

use dfpn::{Dfpn, Guide};
use tablebase::Tablebase;

#[cfg(feature = "antichess")]
mod cli_antichess;
mod cli_chess;
mod text;
mod uci;

/// The time a search has when given neither `--seconds` nor `--nodes`.
const DEFAULT_SECONDS: f64 = 10.0;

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
    /// What `provari refine` makes smaller: `size` (the default) or
    /// `positions`.
    objective: Option<String>,
    /// The share of their room at which the proofs drop their mates in one,
    /// if before they fill: for tests of the search after, so not in `help`.
    drop_mates_at: Option<f64>,
    tablebases: Option<PathBuf>,
    network: Option<PathBuf>,
    model: Option<PathBuf>,
    /// The guide asked for: `model`, `network`, `hand` or `none`; by
    /// default the strongest there is.
    guide: Option<String>,
    proofs: Option<PathBuf>,
    workers: usize,
    out: Option<PathBuf>,
    /// Where `provari line` writes the proof's tree as PGN.
    pgn: Option<PathBuf>,
    /// Where `provari line --pgn` stops the tree: at positions the proof wins
    /// within this many attacker moves.
    until: Option<u32>,
    /// The variant proven: `atomic` (the default), `chess`, `3check`,
    /// `crazyhouse`, `antichess-layer` or `atomic-layer` (`cli_chess`), or
    /// `antichess` (`cli_antichess`).
    variant: String,
    /// Antichess: the MB of `--memory` for the table, the rest for proofs.
    table: Option<usize>,
    /// Antichess: the most MB the tables' unpacked blocks take.
    tablebase_memory: Option<usize>,
    /// Antichess: a bench worker keeps what earlier searches learned.
    share: bool,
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
        "serve" | "unpack-tables" => antichess_only(command, rest),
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

/// The commands Antichess alone has: `serve` and `unpack-tables`
/// (`cli_antichess`).
fn antichess_only(command: &str, args: &[String]) -> Result<(), String> {
    let (free, options) = parse(args)?;
    if options.variant != "antichess" {
        return Err(format!("{command} is for --variant antichess"));
    }
    #[cfg(feature = "antichess")]
    return match command {
        "serve" => cli_antichess::serve(&free, &options),
        _ => cli_antichess::unpack_tables(&free),
    };
    #[cfg(not(feature = "antichess"))]
    {
        let _ = free;
        unreachable!("parse refuses --variant antichess without the feature")
    }
}

/// `provari check`: every game's proofs by the checker that shares no code
/// with the prover (`chess::check`).
fn check_variant(args: &[String]) -> Result<bool, String> {
    let at = args.iter().position(|arg| arg == "--variant");
    let variant = at.and_then(|at| args.get(at + 1)).map(String::as_str);
    match (at, variant) {
        (Some(_), Some(variant))
            if variant == "atomic"
                || variant == "antichess"
                || variant == cli_chess::ANTICHESS
                || cli_chess::VARIANTS.contains(&variant)
                || variant == cli_chess::ATOMIC =>
        {
            cli_chess::check(args)
        }
        (Some(_), other) => Err(format!(
            "--variant is atomic, chess, chess960, 3check, crazyhouse or antichess, not {}",
            other.unwrap_or("nothing")
        )),
        (None, _) => cli_chess::check(args),
    }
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
  --variant V              atomic (by default), chess, 3check or crazyhouse
  --seconds S, --nodes N   the budget, whichever comes first (10 s by default)
  --memory MB              each search's memory (by default, from its budget)
  --threads N              each search's threads, which share its memory
  --attacker white|black   whose win to prove (by default, the side to move's)
  --most N                 only wins in at most N attacker moves
  --tablebases DIR[:DIR]   Lichess's Atomic Syzygy tables (.atbw), for endings
  --network FILE           the game's network from varifish, to guide the search
  --shorten                after a win, looks for shorter ones in the budget
  --proofs PATH            where prove writes its proof (bench: a folder)
  --out PATH               where bench writes
  --workers N              searches or checks at a time
  --progress S             reports a search's progress every S seconds
  --json                   prove's result as JSON, for programs

USAGE.md explains every command and option:
https://github.com/aiorla/provari/blob/main/USAGE.md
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
        objective: None,
        drop_mates_at: None,
        tablebases: None,
        network: None,
        model: None,
        guide: None,
        proofs: None,
        workers: 1,
        out: None,
        pgn: None,
        until: None,
        variant: "atomic".to_owned(),
        table: None,
        tablebase_memory: None,
        share: false,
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
            "--network" => options.network = Some(value()?.into()),
            "--model" => options.model = Some(value()?.into()),
            "--guide" => match value()?.as_str() {
                guide @ ("model" | "network" | "hand" | "none") => {
                    options.guide = Some(guide.to_owned())
                }
                _ => return Err("--guide is model, network, hand or none".into()),
            },
            "--shorten" => options.shorten = true,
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
            "--pgn" => options.pgn = Some(value()?.into()),
            "--until" => options.until = Some(value()?.parse().map_err(|_| "bad --until")?),
            "--variant" => match value()?.as_str() {
                variant @ ("atomic"
                | "chess"
                | "chess960"
                | "3check"
                | "crazyhouse"
                | "antichess"
                | cli_chess::ANTICHESS
                | cli_chess::ATOMIC) => options.variant = variant.to_owned(),
                other => {
                    return Err(format!(
                        "--variant is atomic, chess, chess960, 3check, crazyhouse or antichess, not {other}"
                    ));
                }
            },
            "--table" => options.table = Some(value()?.parse().map_err(|_| "bad --table")?),
            "--tablebase-memory" => {
                options.tablebase_memory =
                    Some(value()?.parse().map_err(|_| "bad --tablebase-memory")?)
            }
            "--share" => options.share = true,
            // A misspelled option would otherwise pass for a FEN's field, a
            // move or a file, and a run go on without it.
            unknown if unknown.starts_with("--") => {
                return Err(format!("unknown option {unknown}: see provari --help"));
            }
            _ => free.push(arg.clone()),
        }
    }
    if options.variant != "antichess" {
        // The tables' memory is the layer's Antichess's too (`cli_chess`).
        let layer = options.variant == cli_chess::ANTICHESS;
        let antichess = [
            ("--table", options.table.is_some()),
            (
                "--tablebase-memory",
                options.tablebase_memory.is_some() && !layer,
            ),
            ("--share", options.share),
        ];
        if let Some((name, _)) = antichess.iter().find(|(_, given)| *given) {
            return Err(format!("{name} is for --variant antichess"));
        }
    }
    #[cfg(not(feature = "antichess"))]
    if options.variant == "antichess" {
        return Err("this provari is built without Antichess: build it with \
                    --features antichess-tablebases"
            .into());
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
        let seconds = self.time_limit().map(|seconds| seconds * threads);
        let needed = dfpn::proofs_needed(seconds, self.nodes);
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

/// This machine's memory in MB, if it can tell.
#[cfg(not(windows))]
fn physical_mb() -> Option<usize> {
    if cfg!(target_os = "macos") {
        let output = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        let bytes: u64 = String::from_utf8(output.stdout).ok()?.trim().parse().ok()?;
        Some((bytes >> 20) as usize)
    } else {
        let info = fs::read_to_string("/proc/meminfo").ok()?;
        let line = info
            .lines()
            .find_map(|line| line.strip_prefix("MemTotal:"))?;
        let kilobytes: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
        Some((kilobytes >> 10) as usize)
    }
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
/// (`default_file`), each that is missing told to `warn`. A game guided by
/// varifish's network alone reads `--guide hand` or `none` as no network,
/// and `network` as its network.
fn with_defaults(options: &Options, game: &str, warn: &mut dyn FnMut(&str)) -> Options {
    let mut options = options.clone();
    // Chess's network guides Chess960 too, and Antichess's the layer's
    // Antichess.
    let game = match game {
        "chess960" => "chess",
        "antichess-layer" => "antichess",
        game => game,
    };
    let guide = options.guide.clone();
    let networked = matches!(game, "chess" | "3check" | "crazyhouse" | "antichess");
    if networked && matches!(guide.as_deref(), Some("hand" | "none" | "network")) {
        options.guide = None;
    }
    if matches!(guide.as_deref(), Some("hand" | "none")) {
        if networked {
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
    let named = options.network.is_some();
    if !named {
        options.network = take(game);
    }
    if game == "atomic" && options.model.is_none() && !named && guide.as_deref() != Some("network")
    {
        options.model = take("atomic-model");
    }
    options
}

/// Tells the user, on standard error, of a default file that is missing.
fn warn(missing: &str) {
    eprintln!("provari: {missing}");
}

/// What every search shares: the tablebases, the network, and the model.
struct Inputs {
    tablebase: Option<Tablebase>,
    network: Option<nnue::Network>,
    model: Option<model::Model>,
}

impl Inputs {
    /// The inputs the options name, a search's defaults among them where
    /// `with_defaults` gave them.
    fn open(options: &Options) -> Result<Inputs, String> {
        let guide = options.guide.as_deref();
        let network = options
            .network
            .as_deref()
            .map(nnue::Network::load)
            .transpose()?;
        let model = options
            .model
            .as_deref()
            .map(model::Model::load)
            .transpose()?;
        let inputs = Inputs {
            tablebase: options
                .tablebases
                .as_deref()
                .map(|dir| Tablebase::open(dir).map_err(|e| format!("tablebases: {e}")))
                .transpose()?,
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

    fn search(&self, root: &Atomic, attacker: Color, options: &Options) -> Dfpn<'_> {
        self.try_search(root, attacker, options)
            .unwrap_or_else(|error| panic!("the search's memory: {error}"))
    }

    /// As `search`, unless the memory cannot be had, which `provari uci` says
    /// before it goes on.
    fn try_search(
        &self,
        root: &Atomic,
        attacker: Color,
        options: &Options,
    ) -> Result<Dfpn<'_>, std::collections::TryReserveError> {
        let mut search = Dfpn::try_with_threads(
            root,
            self.tablebase.as_ref(),
            self.guide(options),
            options.deadline(),
            options.memory(),
            options.threads,
        )?;
        ready(&mut search, root, attacker, options);
        Ok(search)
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
trait Commanded: Rules {
    /// What a command opens once for all its searches: the guide and the
    /// tables its options name.
    type Inputs: Sync + Send;
    /// The extension of a proof's file in the game's format.
    const EXTENSION: &'static str = provari::chess::format::EXTENSION;
    /// Whether `--network`, `--tablebases` and `--tablebase-memory` are for
    /// the game.
    const AIDED: bool = false;
    /// Whether `--network` is for the game, where the others are not.
    const NETWORKED: bool = false;

    /// The inputs the options name, for a command that searches.
    fn open(options: &Options) -> Result<Self::Inputs, String>;

    /// Refuses the options the game's commands do not read, rather than
    /// ignore them.
    fn refuse(options: &Options) -> Result<(), String> {
        let aided = Self::AIDED;
        let given = [
            ("--model", options.model.is_some()),
            (
                "--network",
                options.network.is_some() && !aided && !Self::NETWORKED,
            ),
            ("--guide", options.guide.is_some()),
            ("--tablebases", options.tablebases.is_some() && !aided),
            (
                "--tablebase-memory",
                options.tablebase_memory.is_some() && !aided,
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

    /// How the game has ended at a root, if it has: the winner, none for a
    /// draw, and why.
    fn over(root: &Self::Pos) -> Option<(Option<Color>, &'static str)> {
        provari::chess::search::over(root)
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

    /// Reads the proof of `attacker`'s win in `moves` back from a search
    /// and writes it into `path`, if given: in the format the games share
    /// (`chess::format`), or the game's own, by `threads` threads where its
    /// writer takes them and, with `longest`, with a longest line of it for
    /// people.
    #[allow(clippy::too_many_arguments)]
    fn write(
        search: &Dfpn<'_, Self>,
        _: &Self::Inputs,
        root: &Self::Pos,
        _attacker: Color,
        _fen: &str,
        moves: u32,
        path: Option<&Path>,
        longest: bool,
        _threads: usize,
    ) -> Result<Written, String> {
        let proof = provari::chess::format::from_search(search, root, moves)?;
        if let Some(path) = path {
            provari::chess::format::save(path, &proof.bytes)?;
        }
        let longest = match longest {
            true => {
                let (_, mut read) = lines::open::<Self::Pos>(&proof.bytes, &())?;
                Some(read.longest_line(root, &())?)
            }
            false => None,
        };
        Ok(Written {
            length: proof.header.moves,
            rewritten: false,
            field: "proof_moves",
            count: proof.header.positions as usize,
            tablebases: false,
            longest,
            bytes: proof.bytes,
        })
    }

    /// What a search's result says for the game beyond what every game's
    /// does: the game's name, but for Atomic's, the program's own game.
    fn told(_: &Dfpn<'_, Self>, result: &mut Value) {
        result["variant"] = json!(Self::NAME);
    }

    /// The tables' verdict for the side to move, where the game's proofs let
    /// them end lines (Atomic's): true for a win, false for a loss.
    fn verdict(_: &Self::Inputs, _: &Self::Pos) -> Option<bool> {
        None
    }

    /// `provari uci`'s inputs, where the game's are the engine's own
    /// (Atomic's, which `SyzygyPath` changes); else each `go` opens them.
    fn shared(_: &Arc<Inputs>) -> Option<Arc<Self::Inputs>> {
        None
    }

    /// A win as `provari uci` reports it, from the search that found it: its
    /// proof's length, whether its lines end at tablebase verdicts, and a
    /// longest line of it; under `go mate` (`exact`), with the tablebase
    /// wins played out.
    fn described(
        search: &Dfpn<'_, Self>,
        inputs: &Self::Inputs,
        root: &Self::Pos,
        attacker: Color,
        _exact: bool,
    ) -> Result<(u32, bool, Vec<shakmaty::Move>), String> {
        let written = Self::write(
            search,
            inputs,
            root,
            attacker,
            "",
            format::MOST,
            None,
            true,
            1,
        )?;
        let (line, _) = written.longest.unwrap_or_default();
        Ok((written.length, written.tablebases, line))
    }

    /// A result for people (`text::result`).
    fn said(result: &Value, root: &Self::Pos, attacker: Color, proof: Option<&str>) -> String {
        text::result(result, root, attacker, proof, Self::NAME)
    }
}

/// Atomic's commands: the guide and the tablebases its options name, people
/// shown a status line and a result in words, and
/// proofs written from its search's moves (`write_proof`).
impl Commanded for variant::Atomic {
    type Inputs = Inputs;
    const EXTENSION: &'static str = format::EXTENSION;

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

    fn over(root: &Atomic) -> Option<(Option<Color>, &'static str)> {
        ending(root)
    }

    /// Atomic's proofs record a win of any length.
    fn bound(most: u32) -> Result<u32, String> {
        Ok(most)
    }

    /// A search whose memory cannot be had fails the command, as a crash.
    fn search<'a>(
        inputs: &'a Inputs,
        root: &Atomic,
        attacker: Color,
        options: &Options,
    ) -> Result<Dfpn<'a>, String> {
        Ok(inputs.search(root, attacker, options))
    }

    fn write(
        search: &Dfpn<'_>,
        inputs: &Inputs,
        root: &Atomic,
        attacker: Color,
        fen: &str,
        moves: u32,
        path: Option<&Path>,
        longest: bool,
        threads: usize,
    ) -> Result<Written, String> {
        let tablebase = inputs.tablebase.as_ref();
        search.with_moves_ahead(threads, |winning_move| {
            write_proof(
                root,
                attacker,
                fen,
                moves,
                tablebase,
                path,
                longest,
                winning_move,
            )
        })
    }

    fn told(_: &Dfpn<'_>, _: &mut Value) {}

    fn verdict(inputs: &Inputs, pos: &Atomic) -> Option<bool> {
        lines::Verdicts::verdict(&inputs.tablebase.as_ref(), pos)
    }

    fn shared(inputs: &Arc<Inputs>) -> Option<Arc<Inputs>> {
        Some(inputs.clone())
    }

    /// Atomic's proof read back as written, whose tables, under `go mate`,
    /// end no lines: the search plays them out (`Dfpn::set_exact`).
    fn described(
        search: &Dfpn<'_>,
        inputs: &Inputs,
        root: &Atomic,
        attacker: Color,
        exact: bool,
    ) -> Result<(u32, bool, Vec<shakmaty::Move>), String> {
        let tables = if exact {
            None
        } else {
            inputs.tablebase.as_ref()
        };
        let proof = format::write(root, attacker, format::MOST, tables, |pos| {
            let board = board::Position::of(pos);
            search
                .proof_move(&board, false)
                .map(|m| board.to_shakmaty(m))
        })?;
        let (_, mut read) = lines::open::<Atomic>(&proof.bytes, &tables)?;
        let (mut line, _) = read.longest_line(root, &tables)?;
        if line.is_empty() && root.turn() == attacker {
            let pos = board::Position::of(root);
            line.extend(search.winning_move(root, &(pos.hash(), pos.halfmoves()), false));
        }
        Ok((proof.header.moves, proof.header.tablebases > 0, line))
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
    let root = match G::position(fen) {
        Ok(root) => root,
        Err(error) => return json!({ "error": error }),
    };
    // A game already over has nothing to prove: the result says how it ended.
    if let Some((winner, reason)) = G::over(&root) {
        return json!({
            "found": false,
            "mate": null,
            "over": reason,
            "winner": winner.map(|color| if color.is_white() { "white" } else { "black" }),
            "nodes": 0,
            "ms": 0,
        });
    }
    let attacker = attacker.unwrap_or(root.turn());
    if let Some(Err(error)) = options.most.map(G::bound) {
        return json!({ "error": error });
    }
    // People are shown a win's longest line.
    let longest = options.status.is_some();
    let mut shortened = None;
    // What the game's result says beyond every game's.
    let mut told = json!({});
    let mut search = match G::search(inputs, &root, attacker, options) {
        Ok(search) => search,
        Err(error) => return json!({ "error": error }),
    };
    // The clock and the time limit start once the search's memory is set
    // up, as an engine's do at `go`, after its hash is ready.
    let started = Instant::now();
    search.set_deadline(options.deadline());
    let mut moves = search.solve(&root);
    let first_ms = started.elapsed().as_millis() as u64;
    if options.shorten
        && let Some(length) = moves
    {
        // The first win as written, which can already be shorter than
        // the search's own length, as the walk takes each position's
        // shortest proof.
        let first = G::write(
            &search, inputs, &root, attacker, fen, length, None, false, 1,
        )
        .map_or(length, |written| written.length);
        let mut done = Shortened {
            first,
            first_ms,
            first_nodes: search.nodes,
            passes: 0,
            ms: first_ms,
            nodes: search.nodes,
            shortest: false,
        };
        let shortening = search.shorten(&root, length, |search, _| {
            done.ms = started.elapsed().as_millis() as u64;
            done.nodes = search.nodes;
        });
        done.passes = shortening.passes;
        done.shortest = shortening.shortest;
        moves = Some(shortening.length);
        shortened = Some(done);
    }
    let written = moves.map(|moves| {
        G::write(
            &search,
            inputs,
            &root,
            attacker,
            fen,
            moves,
            proof,
            longest,
            options.threads,
        )
    });
    let (full, dropped, short_drops) = (
        search.proofs_full(),
        search.mates_dropped,
        search.short_drops(),
    );
    let hardest = moves.is_none().then(|| search.line());
    G::told(&search, &mut told);
    let (nodes, root_numbers) = (search.nodes, search.root_numbers);
    // The search's memory is let go before the clock stops.
    drop(search);
    let elapsed = started.elapsed().as_millis() as u64;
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
    if let Some(shortened) = shortened {
        result["first_mate"] = json!(shortened.first);
        result["first_mate_ms"] = json!(shortened.first_ms);
        result["first_mate_nodes"] = json!(shortened.first_nodes);
        result["passes"] = json!(shortened.passes);
        result["mate_ms"] = json!(shortened.ms);
        result["mate_nodes"] = json!(shortened.nodes);
        result["shortest"] = json!(shortened.shortest && !longer(&written, moves));
    }
    // A proof written again with the proofs that hold furthest, one move a
    // position: it can be longer than the search's own.
    if let Some(Ok(Written {
        rewritten: true, ..
    })) = &written
    {
        result["rewritten"] = json!(true);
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
    match written {
        Some(Ok(written)) => {
            if proof.is_some() {
                result[written.field] = json!(written.count);
            }
            // For people: a longest line, and whether lines may end at
            // tablebase wins, which makes the length a bound.
            if let Some((line, at_table)) = written.longest {
                let line: Vec<String> = line.into_iter().map(provari::chess::uci).collect();
                result["line"] = json!(line);
                if at_table {
                    result["line_tablebase"] = json!(true);
                }
                if written.tablebases {
                    result["tablebases"] = json!(true);
                }
            }
        }
        Some(Err(error)) => result["error"] = json!(error),
        None => {}
    }
    if let (Some(result), Value::Object(told)) = (result.as_object_mut(), told) {
        result.extend(told);
    }
    result
}

/// What `--shorten` did after the first win: its length as written, when and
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

/// A proof read back: its length as written, whether it was written again
/// with the proofs that hold furthest (`format::walk_search`), which can
/// make it longer than the search's own, the result field for its size,
/// with the size, whether lines may end at tablebase wins, and a longest
/// line, with whether it ends at one, if asked for.
struct Written {
    length: u32,
    rewritten: bool,
    field: &'static str,
    count: usize,
    tablebases: bool,
    longest: Option<(Vec<shakmaty::Move>, bool)>,
    /// The proof's file.
    bytes: Vec<u8>,
}

/// Whether a proof was written again and came out longer than the search's
/// own length: `mate` is then the written proof's, and not the shortest win
/// even where the search settled what that is.
fn longer(written: &Option<Result<Written, String>>, moves: Option<u32>) -> bool {
    match (written, moves) {
        (Some(Ok(written)), Some(moves)) => written.rewritten && written.length > moves,
        _ => false,
    }
}

/// Reads the proof of `attacker`'s win from a root back from the search,
/// with each position's shortest proof at its counter, and writes it into
/// `path` if given, in the proof format every game shares (`format`).
/// Returns its length as written and the moves it writes, with `longest` a
/// longest line of it too (`lines`).
#[allow(clippy::too_many_arguments)]
fn write_proof(
    root: &Atomic,
    attacker: Color,
    _fen: &str,
    moves: u32,
    tablebase: Option<&Tablebase>,
    path: Option<&Path>,
    longest: bool,
    mut winning_move: impl FnMut(&Atomic, &search::Key, bool) -> Option<shakmaty::Move>,
) -> Result<Written, String> {
    let proof = format::write(root, attacker, moves, tablebase, |pos| {
        let board = provari::board::Position::of(pos);
        winning_move(pos, &(board.hash(), board.halfmoves()), false)
    })?;
    if let Some(path) = path {
        provari::chess::format::save(path, &proof.bytes)?;
    }
    let header = &proof.header;
    let longest = match longest {
        true => {
            let (_, mut read) = lines::open::<Atomic>(&proof.bytes, &tablebase)?;
            Some(read.longest_line(root, &tablebase)?)
        }
        false => None,
    };
    Ok(Written {
        length: header.moves,
        rewritten: false,
        field: "proof_moves",
        count: header.positions as usize,
        tablebases: header.tablebases > 0,
        longest,
        bytes: proof.bytes,
    })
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
    let [input] = free.as_slice() else {
        return Err(
            "usage: provari refine PROOF --out REFINED.pvr --nodes N | --seconds S \
                    [--objective size|positions]"
                .into(),
        );
    };
    let bytes = fs::read(input).map_err(|error| format!("{input}: {error}"))?;
    let (header, indices) = provari::chess::format::decode(&bytes)?;
    use variant::{AntichessLayer, Chess, Chess960, Crazyhouse, Guided, ThreeCheck};
    let options = with_defaults(&options, header.variant, &mut warn);
    let guided = options.network.is_some();
    let (header, indices) = (&header, &indices[..]);
    match header.variant {
        "atomic" => refine_as::<variant::Atomic>(header, indices, &options),
        "chess" if guided => refine_as::<Guided<Chess>>(header, indices, &options),
        "chess" => refine_as::<Chess>(header, indices, &options),
        "chess960" if guided => refine_as::<Guided<Chess960>>(header, indices, &options),
        "chess960" => refine_as::<Chess960>(header, indices, &options),
        "3check" if guided => refine_as::<Guided<ThreeCheck>>(header, indices, &options),
        "3check" => refine_as::<ThreeCheck>(header, indices, &options),
        "crazyhouse" if guided => refine_as::<Guided<Crazyhouse>>(header, indices, &options),
        "crazyhouse" => refine_as::<Crazyhouse>(header, indices, &options),
        "antichess" => refine_as::<AntichessLayer>(header, indices, &options),
        other => Err(format!("a proof of {other}, which provari does not read")),
    }
}

/// The tables of a game's command as the proofs' walks read them.
struct Verdicts<'a, G: Commanded>(&'a G::Inputs);

impl<G: Commanded> lines::Verdicts<G::Pos> for Verdicts<'_, G> {
    fn verdict(&self, pos: &G::Pos) -> Option<bool> {
        G::verdict(self.0, pos)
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
    let result = std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(STACK)
            .spawn_scoped(scope, || {
                let tables = Verdicts::<G>(&inputs);
                let (root, attacker, moves) = walk::strategy::<G::Pos>(header, indices, &tables)?;
                let settings = provari::refine::Settings {
                    objective,
                    nodes: options.nodes,
                    seconds: options.seconds,
                };
                // Each try: one thread, the try's nodes, and memory for them.
                let mut each = options.clone();
                (each.seconds, each.memory, each.threads, each.most) = (None, None, 1, None);
                (each.shorten, each.status, each.progress) = (false, None, None);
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
                    let proof =
                        G::write(search, &inputs, next, attacker, "", length, None, false, 1)?;
                    let (header, indices) = provari::chess::format::decode(&proof.bytes)?;
                    let moves = walk::strategy::<G::Pos>(&header, &indices, &tables)?.2;
                    Ok((search.nodes, Some(moves)))
                };
                let (moves, result) = provari::refine::refine(
                    &root,
                    attacker,
                    moves,
                    &tables,
                    &settings,
                    &mut search,
                )?;
                provari::refine::write(G::NAME, &root, attacker, &tables, &out, &moves)?;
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
/// NETWORK`. An Atomic network is read pruned or whole.
fn evaluate(args: &[String]) -> Result<(), String> {
    const USAGE: &str = "usage: provari eval [--variant V] NETWORK < FENS";
    let (variant, path) = match args {
        [path] => ("atomic", path),
        [flag, variant, path] if flag == "--variant" => (variant.as_str(), path),
        _ => return Err(USAGE.into()),
    };
    let path = Path::new(path);
    use provari::chess::Networks;
    use variant::{Chess, Chess960, Crazyhouse, ThreeCheck};
    match variant {
        "atomic" => match nnue::Network::<board::Atom>::load(path) {
            Ok(network) => evaluate_with(&network),
            Err(pruned) => {
                let whole = nnue::Network::<board::Atom, { nnue::WHOLE }>::load(path)
                    .map_err(|whole| format!("neither pruned ({pruned}) nor whole ({whole})"))?;
                evaluate_with(&whole)
            }
        },
        // Castling rights are no input of the network: Chess960 is chess.
        Chess::NAME | Chess960::NAME => {
            evaluate_with(&nnue::Network::<<Chess as Networks>::Kind, { nnue::WHOLE }>::load(path)?)
        }
        ThreeCheck::NAME => evaluate_with(&nnue::Network::<
            <ThreeCheck as Networks>::Kind,
            { nnue::WHOLE },
        >::load(path)?),
        Crazyhouse::NAME => evaluate_with(&nnue::Network::<
            <Crazyhouse as Networks>::Kind,
            { nnue::WHOLE },
        >::load(path)?),
        other => Err(format!("provari has no network reader for {other}")),
    }
}

fn evaluate_with<K: nnue::Inputs, const H: usize>(
    network: &nnue::Network<K, H>,
) -> Result<(), String>
where
    K::Shakmaty: shakmaty::FromSetup,
{
    for line in std::io::stdin().lines() {
        let line = line.map_err(|error| error.to_string())?;
        let fen = line.trim();
        if fen.is_empty() {
            continue;
        }
        let pos = provari::chess::position::Position::<K>::of(&provari::chess::parse_fen::<
            K::Shakmaty,
        >(fen)?);
        println!("{}", network.evaluate(&pos));
    }
    Ok(())
}

/// Searches one position and prints its result: for people (`text`), or
/// with `--json` as a line of JSON. Returns whether the result
/// holds no error, such as a bad FEN or a proof that could not be written,
/// which people read on standard error.
fn prove(args: &[String]) -> Result<bool, String> {
    let (free, options) = parse(args)?;
    let fen = free.join(" ");
    #[cfg(feature = "antichess")]
    if options.variant == "antichess" {
        return cli_antichess::prove(&fen, &options);
    }
    use variant::{AntichessLayer, AtomicLayer, Chess, Chess960, Crazyhouse, Guided, ThreeCheck};
    let options = with_defaults(&options, &options.variant, &mut warn);
    // A game searched with its network is a search of its own.
    let guided = options.network.is_some();
    match options.variant.as_str() {
        Chess::NAME if guided => prove_as::<Guided<Chess>>(&fen, options),
        Chess::NAME => prove_as::<Chess>(&fen, options),
        Chess960::NAME if guided => prove_as::<Guided<Chess960>>(&fen, options),
        Chess960::NAME => prove_as::<Chess960>(&fen, options),
        ThreeCheck::NAME if guided => prove_as::<Guided<ThreeCheck>>(&fen, options),
        ThreeCheck::NAME => prove_as::<ThreeCheck>(&fen, options),
        Crazyhouse::NAME if guided => prove_as::<Guided<Crazyhouse>>(&fen, options),
        Crazyhouse::NAME => prove_as::<Crazyhouse>(&fen, options),
        cli_chess::ANTICHESS => prove_as::<AntichessLayer>(&fen, options),
        cli_chess::ATOMIC => prove_as::<AtomicLayer>(&fen, options),
        _ => prove_as::<variant::Atomic>(&fen, options),
    }
}

fn prove_as<G: Commanded>(fen: &str, mut options: Options) -> Result<bool, String> {
    G::refuse(&options)?;
    if options.workers > 1 || options.out.is_some() {
        return Err("--workers and --out are for bench".into());
    }
    options.check_memory(1)?;
    if !options.json {
        options.status = Some(text::Status::new(options.progress));
    }
    let inputs = G::open(&options)?;
    let proof = options.proofs.clone();
    let result = std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(STACK)
            .spawn_scoped(scope, || {
                run::<G>(fen, options.attacker, &options, &inputs, proof.as_deref())
            })
            .expect("cannot start the search")
            .join()
            .expect("the search failed")
    });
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
    #[cfg(feature = "antichess")]
    if options.variant == "antichess" {
        return cli_antichess::bench(&free, &options);
    }
    use variant::{AntichessLayer, AtomicLayer, Chess, Chess960, Crazyhouse, Guided, ThreeCheck};
    let options = with_defaults(&options, &options.variant, &mut warn);
    // A game searched with its network is a search of its own.
    let guided = options.network.is_some();
    match options.variant.as_str() {
        Chess::NAME if guided => bench_as::<Guided<Chess>>(&free, &options),
        Chess::NAME => bench_as::<Chess>(&free, &options),
        Chess960::NAME if guided => bench_as::<Guided<Chess960>>(&free, &options),
        Chess960::NAME => bench_as::<Chess960>(&free, &options),
        ThreeCheck::NAME if guided => bench_as::<Guided<ThreeCheck>>(&free, &options),
        ThreeCheck::NAME => bench_as::<ThreeCheck>(&free, &options),
        Crazyhouse::NAME if guided => bench_as::<Guided<Crazyhouse>>(&free, &options),
        Crazyhouse::NAME => bench_as::<Crazyhouse>(&free, &options),
        cli_chess::ANTICHESS => bench_as::<AntichessLayer>(&free, &options),
        cli_chess::ATOMIC => bench_as::<AtomicLayer>(&free, &options),
        _ => bench_as::<variant::Atomic>(&free, &options),
    }
}

fn bench_as<G: Commanded>(free: &[String], options: &Options) -> Result<(), String> {
    G::refuse(options)?;
    options.check_memory(options.workers)?;
    if let Some(dir) = &options.proofs {
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let inputs = G::open(options)?;
    each(free, options, "id", |position| {
        let id = position["id"].as_str().unwrap_or_default();
        let fen = position["fen"].as_str().unwrap_or_default();
        let proof = options
            .proofs
            .as_ref()
            .map(|dir| dir.join(format!("{id}.{}", G::EXTENSION)));
        // A position's own attacker and longest win, else the options'.
        let attacker = match &position["attacker"] {
            Value::Null => Ok(options.attacker),
            Value::String(name) => side(name).map(Some),
            other => Err(format!("the attacker is white or black, not {other}")),
        };
        let most = match &position["most"] {
            Value::Null => Ok(None),
            raw => raw
                .as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .map(Some)
                .ok_or_else(|| format!("most {raw} is not a number of moves")),
        };
        let mut result = match (attacker, most) {
            (Ok(attacker), Ok(None)) => run::<G>(fen, attacker, options, &inputs, proof.as_deref()),
            (Ok(attacker), Ok(most)) => {
                let options = Options {
                    most,
                    ..options.clone()
                };
                run::<G>(fen, attacker, &options, &inputs, proof.as_deref())
            }
            (Err(error), _) | (_, Err(error)) => json!({ "error": error }),
        };
        result["id"] = json!(id);
        result["engine"] = json!("prover-dfpn");
        if options.seed != 0 {
            result["seed"] = json!(options.seed);
        }
        vec![result]
    })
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
    let (input, played) = free
        .split_first()
        .ok_or("usage: provari line PROOF [MOVES]")?;
    let bytes = fs::read(input).map_err(|error| format!("{input}: {error}"))?;
    let (header, indices) = provari::chess::format::decode(&bytes)?;
    // The tables are Atomic's alone, as the format's are.
    let inputs = if header.variant == "atomic" {
        Some(Inputs::open(&options)?)
    } else {
        if options.tablebases.is_some() {
            return Err(format!(
                "--tablebases is for Atomic's proofs, not {}'s",
                header.variant
            ));
        }
        None
    };
    let pgn = options.pgn.as_deref();
    let played = played.join(" ");
    let result = std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(STACK)
            .spawn_scoped(scope, || {
                use shakmaty::variant::{Antichess, Crazyhouse, ThreeCheck};
                let tablebase = inputs.as_ref().and_then(|inputs| inputs.tablebase.as_ref());
                let (header, indices) = (&header, &indices[..]);
                let (played, until) = (played.as_str(), options.until);
                match header.variant {
                    "atomic" => {
                        show_line::<Atomic>(header, indices, &tablebase, played, pgn, until)
                    }
                    "chess" | "chess960" => {
                        show_line::<shakmaty::Chess>(header, indices, &(), played, pgn, until)
                    }
                    "3check" => show_line::<ThreeCheck>(header, indices, &(), played, pgn, until),
                    "crazyhouse" => {
                        show_line::<Crazyhouse>(header, indices, &(), played, pgn, until)
                    }
                    "antichess" => show_line::<Antichess>(header, indices, &(), played, pgn, until),
                    other => Err(format!("a proof of {other}, which provari does not read")),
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
fn show_line<P: provari::chess::Game>(
    header: &provari::chess::format::Header,
    indices: &[u32],
    tables: &impl lines::Verdicts<P>,
    played: &str,
    pgn: Option<&Path>,
    until: Option<u32>,
) -> Result<Value, String> {
    let (root, mut proof) = lines::of::<P>(header, indices, tables)?;
    let (result, text) = lines::show(root, &mut proof, tables, played, pgn.is_some(), until)?;
    if let (Some(path), Some(text)) = (pgn, text) {
        fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(result)
}

/// Runs `job` on each JSONL line of the input with `--workers` threads,
/// appending what it returns to `--out` and skipping inputs whose `id`
/// already appears there under `key`. A line that is not JSON with a string
/// `id` is refused before any job starts; blank lines are skipped.
fn each(
    free: &[String],
    options: &Options,
    key: &str,
    job: impl Fn(&Value) -> Vec<Value> + Sync,
) -> Result<(), String> {
    each_with(free, options, key, || (), |(), item| job(item))
}

/// `each`, with what each worker keeps from one job to its next, which
/// `start` makes on the worker's own thread.
fn each_with<S>(
    free: &[String],
    options: &Options,
    key: &str,
    start: impl Fn() -> S + Sync,
    job: impl Fn(&mut S, &Value) -> Vec<Value> + Sync,
) -> Result<(), String> {
    let input = free.first().ok_or("needs an input file")?;
    let out = options.out.clone().ok_or("needs --out")?;
    let done: Vec<String> = match File::open(&out) {
        Ok(file) => BufReader::new(file)
            .lines()
            .map_while(Result::ok)
            .filter_map(|line| serde_json::from_str::<Value>(&line).ok())
            .filter_map(|v| v[key].as_str().map(str::to_owned))
            .collect(),
        Err(_) => Vec::new(),
    };
    let mut items = Vec::new();
    let file = File::open(input).map_err(|e| format!("{input}: {e}"))?;
    for (number, line) in BufReader::new(file).lines().enumerate() {
        let line = line.map_err(|e| format!("{input}: {e}"))?;
        if line.trim().is_empty() {
            continue;
        }
        let at = |problem: String| format!("{input}, line {}: {problem}", number + 1);
        let item: Value = serde_json::from_str(&line).map_err(|e| at(e.to_string()))?;
        let id = item["id"]
            .as_str()
            .ok_or_else(|| at("no id, as a string".into()))?;
        if !done.iter().any(|d| d == id) {
            items.push(item);
        }
    }
    let queue = Mutex::new(items.iter());
    let mut appended = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&out)
        .map_err(|e| format!("{}: {e}", out.display()))?;
    // A run stopped while writing leaves its last line cut: ending it keeps
    // the lines written from now on whole.
    let cut = fs::read(&out).is_ok_and(|bytes| bytes.last().is_some_and(|&b| b != b'\n'));
    if cut {
        writeln!(appended).map_err(|e| format!("{}: {e}", out.display()))?;
    }
    let output = Mutex::new(appended);
    let total = items.len();
    let finished = Mutex::new(0usize);
    std::thread::scope(|scope| {
        for _ in 0..options.workers {
            // Deep lines recurse deeply.
            let worker = std::thread::Builder::new().stack_size(STACK);
            let spawned = worker.spawn_scoped(scope, || {
                let mut kept = start();
                loop {
                    let Some(item) = queue.lock().unwrap().next() else {
                        break;
                    };
                    let lines = job(&mut kept, item);
                    let mut file = output.lock().unwrap();
                    for line in lines {
                        writeln!(file, "{line}").ok();
                    }
                    let mut count = finished.lock().unwrap();
                    *count += 1;
                    eprint!("\r{}/{total}", *count);
                }
            });
            spawned.expect("cannot start a worker");
        }
    });
    eprintln!();
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use serde_json::{Value, json};
    use shakmaty::{Color, Position as _, uci::UciMove, variant::Atomic};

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
        let inputs = Inputs {
            tablebase: None,
            network: None,
            model: None,
        };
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
        let inputs = Inputs {
            tablebase: None,
            network: None,
            model: None,
        };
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
        let inputs = Inputs {
            tablebase: None,
            network: None,
            model: None,
        };
        let fen = "r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1";
        let given = ["--nodes", "1000000", "--memory", "16", "--threads", "3"];
        let (_, options) = parse(&args(&given)).unwrap();
        let result = run(fen, None, &options, &inputs, None);
        assert_eq!(result["found"], true, "{result}");
        assert_eq!(result["threads"], 3);
        assert!(parse(&args(&["--threads", "0"])).is_err());
    }

    /// `--variant antichess` proves, benches and checks Antichess: a bench's
    /// proofs pass `check`, a damaged one fails it, and Atomic's options and
    /// Antichess's are each refused for the other variant.
    #[cfg(feature = "antichess")]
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
        assert!(super::prove(&args(&[fen, "--variant", "antichess", "--seed", "3"])).is_err());
        assert!(parse(&args(&["--table", "4"])).is_err());
        assert!(parse(&args(&["--variant", "horde"])).is_err());
        std::fs::remove_dir_all(base).unwrap();
    }

    /// `--variant chess` proves, benches and checks chess: a bench's proofs
    /// pass `check`, a damaged one fails it, a position's own attacker and
    /// bound count, and the options chess does not read are refused. And
    /// `--variant 3check`, `crazyhouse` and `antichess-layer` do the same for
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
        assert!(parse(&args(&["--variant", "chess", "--share"])).is_err());
        // `line` reads every game's proofs, the tables Atomic's alone.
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
        let refused = args(&[checks, "--variant", "3check", "--guide", "model"]);
        assert_ne!(super::prove(&refused), Ok(true));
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
        let layer = "antichess-layer";
        let given = [giving, "--variant", layer, "--attacker", "black"];
        let proved = args(&[&given[..], &["--shorten", "--proofs", given_away]].concat());
        assert_eq!(super::prove(&proved), Ok(true));
        assert_eq!(
            super::check_variant(&args(&["--variant", layer, given_away])),
            Ok(true)
        );
        for other in ["chess", "crazyhouse"] {
            assert_eq!(
                super::check_variant(&args(&["--variant", other, given_away])),
                Ok(false)
            );
        }
        assert_eq!(
            super::check_variant(&args(&["--variant", layer, one])),
            Ok(false)
        );
        // The options of `--variant antichess` stay its own, but for its
        // network's and its tables', which need the file and the set.
        assert!(parse(&args(&["--variant", layer, "--share"])).is_err());
        let refused = args(&[giving, "--variant", layer, "--tablebases", "none"]);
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
        for other in ["chess", "antichess-layer"] {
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

    /// Each game guided by a network has a default one, Atomic's with its
    /// model, which a search takes where it names none, or else is told how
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
            ("chess", 1),
            ("chess960", 1),
            ("3check", 1),
            ("crazyhouse", 1),
            ("antichess-layer", 1),
        ] {
            let (_, options) = parse(&args(&["--variant", game])).unwrap();
            let mut told = 0;
            let given = super::with_defaults(&options, game, &mut |_| told += 1);
            let taken = usize::from(given.network.is_some()) + usize::from(given.model.is_some());
            assert_eq!(taken + told, wanted, "{game}");
            for guide in ["hand", "none"] {
                let (_, options) = parse(&args(&["--variant", game, "--guide", guide])).unwrap();
                let given = super::with_defaults(&options, game, &mut |_| panic!("{game}"));
                assert!(given.network.is_none() && given.model.is_none(), "{game}");
            }
        }
        let (_, options) = parse(&args(&["--variant", "chess", "--network", "mine.nnue"])).unwrap();
        let given = super::with_defaults(&options, "chess", &mut |_| panic!());
        assert_eq!(given.network.as_deref(), Some(Path::new("mine.nnue")));
        let (_, options) = parse(&args(&["--variant", "chess", "--guide", "model"])).unwrap();
        assert!(
            super::with_defaults(&options, "chess", &mut |_| {})
                .guide
                .is_some()
        );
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

    /// A win whose positions have two moves at two counters is written as
    /// the search gives its moves: White's rook positions A (rook c7, king
    /// e8) and B (rook f7, king d8) each reach the other by a rook move and
    /// the king's only reply, and each win by a check and a mate; Black's
    /// pawn reaches h5 at once or a move later, so White meets A and B at
    /// the counters 2 and 4 and, after its rook has gone round, at 10 and 8.
    /// Below the counter 6 A goes to B and B checks, and from 6 on, or asked
    /// for the moves that hold furthest, B goes to A and A checks. No line
    /// repeats a position either way, so the checker accepts both.
    #[test]
    fn writes_two_moves_a_position_at_two_counters() {
        let fen = "2Nk1N2/2R4p/3PP3/8/7P/8/8/6K1 w - - 0 1";
        let root = provari::position(fen).unwrap();
        let script = |pos: &Atomic, furthest: bool| {
            let high = furthest || pos.halfmoves() >= 6;
            let board = pos.board().to_string();
            let uci = match (board.as_str(), high) {
                ("2Nk1N2/2R4p/3PP3/8/7P/8/8/6K1", _) => "g1h1",
                ("2N1kN2/2R4p/3PP3/8/7P/8/8/7K" | "2N1kN2/2R5/3PP2p/8/7P/8/7K/8", _) => "c7e7",
                ("2Nk1N2/2R5/3PP2p/8/7P/8/8/7K" | "2Nk1N2/2R5/3PP3/7p/7P/8/8/7K", _) => "h1h2",
                ("2N1kN2/2R5/3PP3/7p/7P/8/7K/8", true) => "c7e7",
                ("2N1kN2/2R5/3PP3/7p/7P/8/7K/8", false) => "c7f7",
                ("2Nk1N2/5R2/3PP3/7p/7P/8/7K/8", true) => "f7c7",
                ("2Nk1N2/5R2/3PP3/7p/7P/8/7K/8", false) => "f7d7",
                ("2Nk1N2/2R5/3PP3/7p/7P/8/7K/8", _) => "c7b7",
                ("2N1kN2/1R6/3PP3/7p/7P/8/7K/8", _) => "b7a7",
                ("2Nk1N2/R7/3PP3/7p/7P/8/7K/8", _) => "a7g7",
                ("2N1kN2/6R1/3PP3/7p/7P/8/7K/8", _) => "g7f7",
                (board, _) if board.starts_with("2Nk1N2/4R") => "e7e8",
                (board, _) if board.starts_with("2N1kN2/3R") => "d7d8",
                _ => return None,
            };
            uci.parse::<UciMove>().ok()?.to_move(pos).ok()
        };
        let base = std::env::temp_dir().join(format!("provari-circle-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        for furthest in [false, true] {
            let path = base.join("win.pvr");
            let written = super::write_proof(
                &root,
                Color::White,
                fen,
                9,
                None,
                Some(&path),
                false,
                |pos, _, _| script(pos, furthest),
            )
            .unwrap();
            let bytes = std::fs::read(&path).unwrap();
            let checked = provari::chess::check::check_proof("win", &bytes, None);
            assert_eq!(checked["valid"], true, "{checked}");
            assert_eq!(checked["moves"], written.length, "{checked}");
            assert!(!written.rewritten);
        }
        std::fs::remove_dir_all(base).unwrap();
    }

    /// A proof written again that came out longer than the search's own
    /// length is not the shortest win, whatever the search settled; one as
    /// long, or one not written again, leaves the search's word.
    #[test]
    fn a_longer_rewrite_is_not_the_shortest() {
        let written = |length, rewritten| {
            Some(Ok(super::Written {
                length,
                rewritten,
                field: "proof_moves",
                count: 0,
                tablebases: false,
                longest: None,
                bytes: Vec::new(),
            }))
        };
        assert!(super::longer(&written(9, true), Some(7)));
        assert!(!super::longer(&written(7, true), Some(7)));
        assert!(!super::longer(&written(6, false), Some(7)));
        assert!(!super::longer(&Some(Err("failed".into())), Some(7)));
        assert!(!super::longer(&None, Some(7)));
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
        let echo = |item: &Value| vec![json!({ "id": item["id"] })];
        let results = || std::fs::read_to_string(&out).unwrap().lines().count();
        std::fs::write(&input, "{\"id\": \"a\"}\n\n{\"id\": \"b\"}\n").unwrap();
        assert_eq!(super::each(&free, &options, "id", echo), Ok(()));
        assert_eq!(results(), 2);
        std::fs::write(&input, "{\"id\": \"c\"}\n{\"id\": 4}\n").unwrap();
        let error = super::each(&free, &options, "id", echo).unwrap_err();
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
        let inputs = Inputs {
            tablebase: None,
            network: None,
            model: None,
        };
        let people = Some(super::text::Status {
            every: None,
            terminal: false,
        });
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
        let commands = ["prove", "bench", "check", "line", "eval", "uci"];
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
        ] {
            let args: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
            assert!(parse(&args).is_err(), "accepted {args:?}");
        }
    }
}
