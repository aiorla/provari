//! `provari uci`: provari as an engine of the Universal Chess Interface, for
//! chess GUIs and tools, in every game it proves wins in, as `UCI_Variant`
//! names it: Atomic with its own search, the others with theirs. It reads UCI's commands from standard input and
//! answers on standard output: `uci`, `isready`, `setoption`, `ucinewgame`,
//! `position`, `go`, `stop`, `ponderhit` and `quit`. Each `go` runs one search
//! as `provari prove` does, in a thread of its own so that `isready` and
//! `stop` are answered meanwhile: `go mate N` is `--most N` with tablebase
//! wins played out, so that a mate's length is exact, `nodes` and
//! `movetime` or the clock budget it, and `infinite`, or no limit, searches
//! until it settles the position or is stopped. A win is reported as engines
//! report mates, with a longest line of its proof as the principal variation
//! and its first move as the best move; without one the best move is the null
//! move, 0000, and an `info string` says why. While it searches, every
//! second unless `--progress` says otherwise, it sends an `info` line with
//! its time, nodes, speed and how full its proofs are, and as `currmove` the
//! root move it has searched most; an `info string` with the root's proof
//! number rebuilt from its line and that line in SAN, as `provari prove`'s
//! status line shows them (`text`); and where the GUI turns UCI_ShowCurrLine
//! on, the line as `currline`.

use std::any::{Any, TypeId};
use std::io::Write;
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::Value;
use shakmaty::{Color, Move, Position as _, uci::UciMove};

use provari::{
    STACK,
    dfpn::Dfpn,
    tablebase::{self, Syzygy, Tablebase},
    variant, walk,
};

use super::{Commanded, Inputs, Options, cli_chess, parse, physical_mb, text, warn, with_defaults};

/// The games `UCI_Variant` names, Atomic's first, as Lichess names them.
/// Chess with `UCI_Chess960` on is Chess960, as GUIs ask varifish for it.
const VARIANTS: [&str; 6] = [
    "atomic",
    "chess",
    "chess960",
    "3check",
    "crazyhouse",
    "antichess",
];

/// Each search's memory in MB, its table and its proofs, unless `--memory` or
/// `Hash` gives another.
const HASH: usize = 1024;
/// The most memory `Hash` may give, in MB.
const MOST_HASH: usize = 1 << 20;
/// The most threads `Threads` may give a search.
const MOST_THREADS: usize = 1024;
/// The time limit of a search without one: a year, as `provari prove` gives
/// a search under a node budget alone. It also gives the proofs the most
/// memory they may take (`dfpn::split`).
const NO_LIMIT: f64 = 3.2e7;
/// The moves a clock is shared over when `go` gives no `movestogo`.
const MOVES_TO_GO: u64 = 30;
/// A tablebase win's score, less the plies to it, as Stockfish reports one.
const TABLEBASE_WIN: i64 = 20000;
/// UCI's commands: unknown words before one are skipped.
const COMMANDS: [&str; 11] = [
    "uci",
    "debug",
    "isready",
    "setoption",
    "register",
    "ucinewgame",
    "position",
    "go",
    "stop",
    "ponderhit",
    "quit",
];

/// Where the engine's lines go: standard output, or a test's record.
type Out = Arc<dyn Fn(&str) + Send + Sync>;

/// `provari uci [OPTIONS]`: the options choose the guide, and give
/// `UCI_Variant` (`--variant`, whose game alone `--network` guides), `Hash`
/// (`--memory`), `Threads` (`--threads`), `SyzygyPath` (`--tablebases`),
/// `TablebaseWins` (`--tablebase-wins`), `Attacker` (`--attacker`) and
/// `Shorten` (`--shorten`) their defaults.
/// `--progress S` is how often a search prints its progress, every second by
/// default, 0 for never. Each search's budget comes from its `go`.
pub fn run(args: &[String]) -> Result<(), String> {
    let (free, options) = parse(args)?;
    if !free.is_empty() {
        return Err("usage: provari uci [OPTIONS]".into());
    }
    if options.seconds.is_some() || options.nodes.is_some() || options.most.is_some() {
        return Err("provari uci takes each search's budget from go".into());
    }
    if options.proofs.is_some() || options.out.is_some() {
        return Err("provari uci writes no files".into());
    }
    if options.table.is_some() {
        return Err("--table is for serve --variant antichess".into());
    }
    if options.share {
        return Err("--share is for serve --variant antichess".into());
    }
    let variant = match options.variant.as_str() {
        "atomic" => "atomic",
        "chess" => "chess",
        "chess960" => "chess960",
        "3check" => "3check",
        "crazyhouse" => "crazyhouse",
        "antichess" => "antichess",
        other => {
            return Err(format!(
                "provari uci plays {}, not {other}",
                VARIANTS.join(", ")
            ));
        }
    };
    // Atomic's inputs, which SyzygyPath changes, its own network and model
    // where `--variant` names another game. The other games cache their
    // inputs across consecutive searches.
    let inputs = if variant == "atomic" {
        Inputs::open(&with_defaults(&options, "atomic", &mut warn))?
    } else {
        if let Some(dir) = options.tablebases.as_deref() {
            match variant {
                "chess" | "chess960" => {
                    Syzygy::<shakmaty::Chess>::open(dir).map_err(|e| format!("tablebases: {e}"))?;
                }
                "antichess" => {
                    cli_chess::antichess::open_tablebases(&options)?;
                }
                other => {
                    return Err(format!("--tablebases is not for --variant {other}"));
                }
            }
        }
        let mut atomic = options.clone();
        (atomic.tablebases, atomic.network, atomic.model) = (None, None, None);
        Inputs::open(&with_defaults(&atomic, "atomic", &mut warn))?
    };
    let out: Out = Arc::new(|line: &str| {
        let mut stdout = std::io::stdout().lock();
        // A GUI that has gone reads nothing more, and its commands end.
        let _ = writeln!(stdout, "{line}").and_then(|()| stdout.flush());
    });
    let mut engine = Engine::new(options, inputs, out);
    engine.variant = variant;
    engine.networked = variant;
    engine.serve(std::io::stdin().lines().map_while(Result::ok));
    Ok(())
}

/// Cache key for the last non-Atomic game's opened `Inputs` (network and
/// optional Antichess tablebases), so consecutive `go` calls reuse them.
#[derive(PartialEq, Eq)]
struct InputsKey {
    kind: TypeId,
    network: Option<PathBuf>,
    tablebases: Option<PathBuf>,
    tablebase_memory: Option<usize>,
}

/// The engine between commands: its options, the position set up, and the
/// search running, if any.
struct Engine {
    /// The command line's options, with `setoption`'s, which each `go`
    /// completes with its budget.
    options: Options,
    inputs: Arc<Inputs>,
    /// Cached inputs for the last non-Atomic game searched.
    cached: Option<(InputsKey, Arc<dyn Any + Send + Sync>)>,
    /// The tablebases' folders, as `SyzygyPath` gives them.
    syzygy: String,
    /// The game, as `UCI_Variant` names it.
    variant: &'static str,
    /// The game `--variant` named, whose `--network` the options hold.
    networked: &'static str,
    /// The words of the last `position`, which set up a position of the
    /// game, or why they set up none.
    root: Result<Vec<String>, String>,
    /// Whether searches send their line as `currline` (UCI_ShowCurrLine).
    currline: bool,
    /// Whether moves are written as Chess960's UCI writes them, castling as
    /// the king's move to its rook (UCI_Chess960).
    chess960: bool,
    running: Option<Running>,
    out: Out,
}

/// A search in its thread: what stops it, and what holds its best move back.
struct Running {
    thread: JoinHandle<()>,
    stop: Arc<AtomicBool>,
    hold: Arc<Hold>,
}

/// Holds a search's best move back while set, as UCI asks after `go infinite`
/// and `go ponder`, until `stop` or `ponderhit`.
struct Hold {
    held: Mutex<bool>,
    released: Condvar,
}

impl Hold {
    fn new(held: bool) -> Hold {
        Hold {
            held: Mutex::new(held),
            released: Condvar::new(),
        }
    }

    fn release(&self) {
        *self.held.lock().unwrap() = false;
        self.released.notify_all();
    }

    fn is_held(&self) -> bool {
        *self.held.lock().unwrap()
    }

    fn wait(&self) {
        let held = self.held.lock().unwrap();
        drop(self.released.wait_while(held, |held| *held).unwrap());
    }
}

impl Engine {
    fn new(mut options: Options, inputs: Inputs, out: Out) -> Engine {
        options.memory = Some(options.memory.unwrap_or(HASH));
        let syzygy = options
            .tablebases
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_default();
        Engine {
            options,
            inputs: Arc::new(inputs),
            cached: None,
            syzygy,
            variant: "atomic",
            networked: "",
            root: Ok(vec!["startpos".to_owned()]),
            currline: false,
            chess960: false,
            running: None,
            out,
        }
    }

    /// The game searched: `UCI_Variant`'s, or Chess960 where it names chess
    /// and `UCI_Chess960` is on.
    fn game(&self) -> &'static str {
        match self.variant {
            "chess" if self.chess960 => "chess960",
            variant => variant,
        }
    }

    /// Whether `--network` is the game's: the network of the game
    /// `--variant` named, and chess's for Chess960 too.
    fn networks(&self, game: &str) -> bool {
        self.networked == game || (self.networked == "chess" && game == "chess960")
    }

    /// Answers each command until `quit`, or until the commands end, as
    /// piped ones do, and the search running with them.
    fn serve(mut self, commands: impl Iterator<Item = String>) {
        for line in commands {
            if !self.command(&line) {
                self.stop();
                return;
            }
        }
        self.finish();
    }

    /// Answers a command; false for `quit`.
    fn command(&mut self, line: &str) -> bool {
        let words: Vec<&str> = line.split_whitespace().collect();
        let Some(at) = words.iter().position(|word| COMMANDS.contains(word)) else {
            return true;
        };
        let args = &words[at + 1..];
        match words[at] {
            "uci" => self.identify(),
            "isready" => (self.out)("readyok"),
            "setoption" => self.set_option(args),
            "position" => self.root = self.set_up(args),
            "go" => self.go(args),
            "stop" => self.stop(),
            "ponderhit" => {
                if let Some(running) = &self.running {
                    running.hold.release();
                }
            }
            "quit" => return false,
            // `debug`, `register`, and `ucinewgame`: every search starts from
            // nothing.
            _ => {}
        }
        true
    }

    fn say(&self, text: &str) {
        (self.out)(&format!("info string {text}"));
    }

    /// The engine's name and options, as `uci` asks.
    fn identify(&self) {
        let attacker = match self.options.attacker {
            None => "Mover",
            Some(Color::White) => "White",
            Some(Color::Black) => "Black",
        };
        let syzygy = if self.syzygy.is_empty() {
            "<empty>"
        } else {
            &self.syzygy
        };
        let playout = match self.options.tablebase_playout {
            None => "Auto".to_owned(),
            Some(n) => n.to_string(),
        };
        let hash = self.options.memory.unwrap_or(HASH);
        for line in [
            format!("id name provari {}", env!("CARGO_PKG_VERSION")),
            "id author aiorla".to_owned(),
            format!("option name Hash type spin default {hash} min 1 max {MOST_HASH}"),
            format!(
                "option name Threads type spin default {} min 1 max {MOST_THREADS}",
                self.options.threads
            ),
            format!("option name SyzygyPath type string default {syzygy}"),
            format!(
                "option name TablebaseWins type check default {}",
                self.options.tablebase_wins
            ),
            format!(
                "option name TablebasePlayout type combo default {playout} \
                 var Auto var 0 var 3 var 4 var 5 var 6 var 7"
            ),
            format!(
                "option name Attacker type combo default {attacker} var Mover var White var Black"
            ),
            format!(
                "option name Shorten type check default {}",
                self.options.shorten
            ),
            format!(
                "option name UCI_ShowCurrLine type check default {}",
                self.currline
            ),
            format!(
                "option name UCI_Chess960 type check default {}",
                self.chess960
            ),
            format!(
                "option name UCI_Variant type combo default {} var {}",
                self.variant,
                VARIANTS.join(" var ")
            ),
            "uciok".to_owned(),
        ] {
            (self.out)(&line);
        }
    }

    /// `setoption name NAME [value VALUE]`, the name in any case.
    fn set_option(&mut self, args: &[&str]) {
        let Some((&"name", rest)) = args.split_first() else {
            return;
        };
        let at = rest
            .iter()
            .position(|word| *word == "value")
            .unwrap_or(rest.len());
        let name = rest[..at].join(" ");
        let value = rest.get(at + 1..).unwrap_or_default().join(" ");
        match name.to_ascii_lowercase().as_str() {
            "hash" => match value.parse() {
                Ok(mb) if (1..=MOST_HASH).contains(&mb) => self.options.memory = Some(mb),
                _ => self.say(&format!("Hash is from 1 to {MOST_HASH} MB, not {value}")),
            },
            "threads" => match value.parse() {
                Ok(threads) if (1..=MOST_THREADS).contains(&threads) => {
                    self.options.threads = threads
                }
                _ => self.say(&format!("Threads is from 1 to {MOST_THREADS}, not {value}")),
            },
            "syzygypath" => self.open_tables(&value),
            "tablebasewins" => match value.to_ascii_lowercase().as_str() {
                "true" => self.options.tablebase_wins = true,
                "false" => self.options.tablebase_wins = false,
                _ => self.say(&format!("TablebaseWins is true or false, not {value}")),
            },
            "tablebaseplayout" => {
                if value.eq_ignore_ascii_case("auto") {
                    self.options.tablebase_playout = None;
                } else {
                    match value.parse::<u32>() {
                        Ok(n) => self.options.tablebase_playout = Some(n),
                        Err(_) => self.say(&format!(
                            "TablebasePlayout is Auto, 0, or a piece count, not {value}"
                        )),
                    }
                }
            }
            "attacker" => match value.to_ascii_lowercase().as_str() {
                "mover" => self.options.attacker = None,
                "white" => self.options.attacker = Some(Color::White),
                "black" => self.options.attacker = Some(Color::Black),
                _ => self.say(&format!(
                    "the attacker is Mover, White or Black, not {value}"
                )),
            },
            "shorten" => match value.to_ascii_lowercase().as_str() {
                "true" => self.options.shorten = true,
                "false" => self.options.shorten = false,
                _ => self.say(&format!("Shorten is true or false, not {value}")),
            },
            "uci_showcurrline" => match value.to_ascii_lowercase().as_str() {
                "true" => self.currline = true,
                "false" => self.currline = false,
                _ => self.say(&format!("UCI_ShowCurrLine is true or false, not {value}")),
            },
            "uci_chess960" => match value.to_ascii_lowercase().as_str() {
                "true" => self.chess960 = true,
                "false" => self.chess960 = false,
                _ => self.say(&format!("UCI_Chess960 is true or false, not {value}")),
            },
            "uci_variant" => {
                let value = value.to_ascii_lowercase();
                match VARIANTS.iter().find(|&&name| name == value) {
                    Some(&variant) => self.variant = variant,
                    None => self.say(&format!(
                        "provari plays {}, not {value}",
                        VARIANTS.join(", ")
                    )),
                }
            }
            _ => self.say(&format!("provari has no option {name}")),
        }
    }

    /// Opens the tables `SyzygyPath` names, folders separated as `PATH`
    /// separates them, or none for `<empty>`. Works for Atomic, standard
    /// chess/Chess960, and Antichess regardless of the order `UCI_Variant`
    /// and `SyzygyPath` are sent.
    fn open_tables(&mut self, value: &str) {
        let path = if value == "<empty>" { "" } else { value };
        let game = self.game();
        self.finish();
        self.cached = None;
        // A search lets go of the inputs before its best move.
        let Some(inputs) = Arc::get_mut(&mut self.inputs) else {
            self.say("the tablebases cannot change during a search");
            return;
        };
        if path.is_empty() {
            inputs.tablebase = None;
            self.syzygy.clear();
            self.options.tablebases = None;
            return;
        }
        let spec = Path::new(path);
        let atomic_dirs = matching_dirs::<shakmaty::variant::Atomic>(spec, false);
        let chess_dirs = matching_dirs::<shakmaty::Chess>(spec, false);
        let antichess_dirs = matching_dirs::<shakmaty::variant::Antichess>(spec, true);

        let atomic_tb = atomic_dirs.as_deref().map(Tablebase::open).transpose();
        let chess_tb = chess_dirs
            .as_deref()
            .map(Syzygy::<shakmaty::Chess>::open)
            .transpose();
        let antichess_tb = antichess_dirs.as_ref().map(|dirs| {
            let mut probe = self.options.clone();
            probe.tablebases = Some(dirs.clone());
            cli_chess::antichess::open_tablebases(&probe)
        });

        let mut summary = Vec::new();
        let mut loaded_atomic = None;
        if let Ok(Some(tb)) = atomic_tb {
            summary.push(format!("atomic up to {} pieces", tb.max_pieces()));
            loaded_atomic = Some(tb);
        }
        if let Ok(Some(tb)) = chess_tb {
            summary.push(format!("chess up to {} pieces", tb.max_pieces()));
        }
        if let Some(Ok(opened)) = antichess_tb {
            let pieces = opened
                .syzygy
                .map(|s| s.max_pieces())
                .unwrap_or(0)
                .max(if opened.dtw.is_some() { 4 } else { 0 });
            if pieces > 0 {
                summary.push(format!("antichess up to {pieces} pieces"));
            }
        }
        if summary.is_empty() {
            let error = match game {
                "chess" | "chess960" => Syzygy::<shakmaty::Chess>::open(spec)
                    .err()
                    .map(|e| e.to_string()),
                "antichess" => {
                    let mut probe = self.options.clone();
                    probe.tablebases = Some(spec.to_path_buf());
                    cli_chess::antichess::open_tablebases(&probe).err()
                }
                _ => Tablebase::open(spec).err().map(|e| e.to_string()),
            }
            .unwrap_or_else(|| format!("{path}: no Syzygy tablebases found"));
            inputs.tablebase = None;
            self.syzygy.clear();
            self.options.tablebases = None;
            self.say(&format!("tablebases: {error}"));
            return;
        }
        inputs.tablebase = loaded_atomic;
        self.syzygy = path.to_owned();
        self.options.tablebases = Some(spec.to_path_buf());
        if summary.len() == 1
            && let Some(pieces) = inputs.tablebase.as_ref().map(Tablebase::max_pieces)
        {
            self.say(&format!("tablebases of up to {pieces} pieces"));
        } else {
            self.say(&format!("tablebases: {}", summary.join(", ")));
        }
    }

    /// Sets up a position of the game: checks the words, which `go` reads
    /// again.
    fn set_up(&self, args: &[&str]) -> Result<Vec<String>, String> {
        use variant::{Antichess, Chess, Crazyhouse, ThreeCheck};
        match self.game() {
            "chess" => set_up::<<Chess as provari::chess::Rules>::Pos>(args, false).map(|_| ()),
            "chess960" => set_up::<shakmaty::Chess>(args, true).map(|_| ()),
            "3check" => {
                set_up::<<ThreeCheck as provari::chess::Rules>::Pos>(args, false).map(|_| ())
            }
            "crazyhouse" => {
                set_up::<<Crazyhouse as provari::chess::Rules>::Pos>(args, false).map(|_| ())
            }
            "antichess" => {
                set_up::<<Antichess as provari::chess::Rules>::Pos>(args, false).map(|_| ())
            }
            _ => set_up::<shakmaty::variant::Atomic>(args, false).map(|_| ()),
        }?;
        Ok(args.iter().map(|&word| word.to_owned()).collect())
    }

    /// Starts a search of the position set up, with `go`'s limits, in the
    /// game `UCI_Variant` names: Atomic's own search, or the game's search
    /// on the layer, guided by `--network` where `--variant` named the game.
    fn go(&mut self, args: &[&str]) {
        use variant::{Antichess, Chess, Chess960, Crazyhouse, ThreeCheck};
        // A game's search takes `--network` where `--variant` named the
        // game, else the game's own (`with_defaults`): chess's network guides
        // Chess960 too.
        let game = self.game();
        let mut own = self.options.clone();
        if !self.networks(game) {
            (own.network, own.model) = (None, None);
        }
        let own = match game {
            "atomic" => own,
            game => with_defaults(&own, game, &mut warn),
        };
        match game {
            "chess" => self.go_as::<Chess>(args, own),
            "chess960" => self.go_as::<Chess960>(args, own),
            "3check" => self.go_as::<ThreeCheck>(args, own),
            "crazyhouse" => self.go_as::<Crazyhouse>(args, own),
            "antichess" => self.go_as::<Antichess>(args, own),
            _ => self.go_as::<variant::Atomic>(args, own),
        }
    }

    fn go_as<G: Commanded>(&mut self, args: &[&str], options: Options)
    where
        G::Pos: Default,
    {
        let started = Instant::now();
        self.finish();
        let limits = Limits::read(args);
        let root = self.root.clone().and_then(|words| {
            set_up::<G::Pos>(
                &words.iter().map(String::as_str).collect::<Vec<_>>(),
                G::CHESS960,
            )
        });
        let turn = root.as_ref().map_or(Color::White, |root| root.turn());
        let seconds = limits.seconds(turn).unwrap_or(NO_LIMIT);
        let mut options = options;
        options.seconds = Some(seconds);
        options.nodes = limits.nodes;
        options.most = limits.mate;
        options.progress = None;
        // The GUI's settings persist across games. Only apply them to games
        // with tables, and always play wins out under `go mate`.
        options.variant = G::NAME.to_owned();
        if !G::TABLEBASES {
            options.tablebase_playout = None;
        }
        if !G::TABLEBASES || limits.mate.is_some() {
            options.tablebase_wins = false;
        }
        let every = self.options.progress.unwrap_or(1.0);
        // The game's own inputs: Atomic's are the engine's, which SyzygyPath
        // changes; another game's are cached by variant and file paths so
        // consecutive `go` calls do not reload its network on every move.
        let inputs = match G::shared(&self.inputs) {
            Some(inputs) => Ok(inputs),
            None => {
                let mut own = options.clone();
                own.tablebases =
                    self.options
                        .tablebases
                        .as_deref()
                        .and_then(|spec| match G::NAME {
                            "chess" | "chess960" => matching_dirs::<shakmaty::Chess>(spec, false),
                            "antichess" => {
                                matching_dirs::<shakmaty::variant::Antichess>(spec, true)
                            }
                            _ => None,
                        });
                if !G::AIDED {
                    own.tablebase_memory = None;
                }
                own.model = None;
                let key = InputsKey {
                    kind: TypeId::of::<G::Inputs>(),
                    network: own.network.clone(),
                    tablebases: own.tablebases.clone(),
                    tablebase_memory: own.tablebase_memory,
                };
                if let Some((cached_key, cached_inputs)) = &self.cached
                    && *cached_key == key
                    && let Ok(inputs) = Arc::clone(cached_inputs).downcast::<G::Inputs>()
                {
                    Ok(inputs)
                } else {
                    G::refuse(&own).and_then(|()| G::open(&own)).map(|opened| {
                        let inputs = Arc::new(opened);
                        self.cached =
                            Some((key, Arc::clone(&inputs) as Arc<dyn Any + Send + Sync>));
                        inputs
                    })
                }
            }
        };
        let inputs = match inputs {
            Ok(inputs) => inputs,
            Err(error) => {
                self.say(&error);
                (self.out)("bestmove 0000");
                return;
            }
        };
        let job = Job::<G> {
            root,
            options,
            started,
            deadline: started + Duration::from_secs_f64(seconds),
            every: (every > 0.0).then(|| Duration::from_secs_f64(every)),
            currline: self.currline,
            chess960: self.chess960 || G::CHESS960,
        };
        let stop = Arc::new(AtomicBool::new(false));
        let hold = Arc::new(Hold::new(limits.infinite || limits.ponder));
        let out = self.out.clone();
        let chess960 = self.chess960 || G::CHESS960;
        let (stopped, held) = (stop.clone(), hold.clone());
        let thread = std::thread::Builder::new()
            .stack_size(STACK)
            .spawn(move || {
                let best =
                    panic::catch_unwind(AssertUnwindSafe(|| job.run(&inputs, &stopped, &out)))
                        .unwrap_or_else(|_| {
                            out("info string the search failed");
                            None
                        });
                // The inputs are free again before the GUI hears the search
                // has ended.
                drop(inputs);
                held.wait();
                let best = best.map_or("0000".to_owned(), |m| uci(m, chess960));
                out(&format!("bestmove {best}"));
            });
        match thread {
            Ok(thread) => self.running = Some(Running { thread, stop, hold }),
            Err(error) => {
                self.say(&format!("cannot start the search: {error}"));
                (self.out)("bestmove 0000");
            }
        }
    }

    /// Waits for the search running to end, as a GUI does before its next
    /// search, but stops one held for `stop`, which would not end.
    fn finish(&mut self) {
        if self
            .running
            .as_ref()
            .is_some_and(|running| running.hold.is_held())
        {
            self.stop();
        } else if let Some(running) = self.running.take() {
            let _ = running.thread.join();
        }
    }

    /// Stops the search running, if any, which then gives its best move.
    fn stop(&mut self) {
        if let Some(running) = self.running.take() {
            running.stop.store(true, Ordering::Relaxed);
            running.hold.release();
            let _ = running.thread.join();
        }
    }
}

/// Filters a `PATH`-separated list of directories to those containing Syzygy
/// tablebase files for `S` (and, when `dtw` is true, Tolius `.an0` folders).
fn matching_dirs<S: tablebase::Variant>(spec: &Path, dtw: bool) -> Option<PathBuf> {
    let mut kept = Vec::new();
    for dir in std::env::split_paths(spec) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let ok = tablebase::dir_has_files::<S>(&dir).unwrap_or(false) || (dtw && dir_has_an0(&dir));
        if ok {
            kept.push(dir);
        }
    }
    (!kept.is_empty())
        .then(|| std::env::join_paths(kept).ok())
        .flatten()
        .map(PathBuf::from)
}

fn dir_has_an0(dir: &Path) -> bool {
    std::fs::read_dir(dir).ok().is_some_and(|entries| {
        entries.flatten().any(|entry| {
            entry
                .path()
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("an0"))
        })
    })
}

/// What `go` asks for: times in milliseconds.
#[derive(Default)]
struct Limits {
    nodes: Option<u64>,
    mate: Option<u32>,
    movetime: Option<u64>,
    wtime: Option<i64>,
    btime: Option<i64>,
    winc: Option<i64>,
    binc: Option<i64>,
    movestogo: Option<u64>,
    infinite: bool,
    ponder: bool,
}

impl Limits {
    /// `go`'s words; `depth` and `searchmoves`, which a proof-number search
    /// has no use for, and unknown words are skipped.
    fn read(args: &[&str]) -> Limits {
        let mut limits = Limits::default();
        let mut words = args.iter();
        while let Some(&word) = words.next() {
            let mut number = || words.next().and_then(|word| word.parse::<i64>().ok());
            match word {
                "nodes" => limits.nodes = number().map(|n| n.max(0) as u64),
                "mate" => limits.mate = number().map(|n| n.clamp(0, u32::MAX.into()) as u32),
                "movetime" => limits.movetime = number().map(|n| n.max(0) as u64),
                "wtime" => limits.wtime = number(),
                "btime" => limits.btime = number(),
                "winc" => limits.winc = number(),
                "binc" => limits.binc = number(),
                "movestogo" => limits.movestogo = number().map(|n| n.max(1) as u64),
                "infinite" => limits.infinite = true,
                "ponder" => limits.ponder = true,
                _ => {}
            }
        }
        limits
    }

    /// The seconds a search may take: `movetime`, else a share of the clock
    /// of `turn`, the side to move: its time over the moves to go and three
    /// quarters of its increment, at most nine tenths of its time. None
    /// without either.
    fn seconds(&self, turn: Color) -> Option<f64> {
        if let Some(ms) = self.movetime {
            return Some(ms as f64 / 1000.0);
        }
        let (time, increment) = match turn {
            Color::White => (self.wtime, self.winc),
            Color::Black => (self.btime, self.binc),
        };
        let time = time?.max(0) as f64;
        let increment = increment.unwrap_or(0).max(0) as f64;
        let moves = self.movestogo.unwrap_or(MOVES_TO_GO) as f64;
        Some((time / moves + increment * 0.75).min(time * 0.9) / 1000.0)
    }
}

/// The position a `position` command sets up: `startpos` or `fen FEN`, then
/// any `moves`, in UCI's notation.
fn set_up<P: provari::chess::Game + Default>(args: &[&str], chess960: bool) -> Result<P, String> {
    let at = args
        .iter()
        .position(|word| *word == "moves")
        .unwrap_or(args.len());
    let mut pos = match &args[..at] {
        ["startpos", ..] => P::default(),
        ["fen", fen @ ..] => provari::chess::parse_fen_as(&fen.join(" "), chess960)?,
        _ => return Err("position takes startpos or fen FEN".into()),
    };
    for word in args.get(at + 1..).unwrap_or_default() {
        let m = word
            .parse::<UciMove>()
            .ok()
            .and_then(|m| m.to_move(&pos).ok())
            .ok_or(format!("{word} is not a legal move here"))?;
        pos.play_unchecked(m);
    }
    Ok(pos)
}

/// A move in UCI: castling as the king's move to its rook's square under
/// UCI_Chess960 (`chess960`), and else as `chess::uci` writes it.
fn uci(m: Move, chess960: bool) -> String {
    if chess960 {
        UciMove::from_chess960(m).to_string()
    } else {
        provari::chess::uci(m)
    }
}

/// UCI moves from `root`, written again as `uci` writes them under
/// UCI_Chess960, as far as they are legal.
fn in_chess960<P: shakmaty::Position + Clone>(root: &P, moves: &[&str]) -> Vec<String> {
    let mut pos = root.clone();
    let mut written = Vec::new();
    for word in moves {
        let Some(m) = word
            .parse::<UciMove>()
            .ok()
            .and_then(|m| m.to_move(&pos).ok())
        else {
            break;
        };
        written.push(uci(m, true));
        pos.play_unchecked(m);
    }
    written
}

/// A `go`: the position, the options with its budget, when it started and
/// must stop, and how it reports.
struct Job<G: Commanded> {
    root: Result<G::Pos, String>,
    options: Options,
    started: Instant,
    deadline: Instant,
    /// How often the search prints its progress, if at all.
    every: Option<Duration>,
    /// Whether it sends its line as `currline`.
    currline: bool,
    /// Whether it writes moves under UCI_Chess960.
    chess960: bool,
}

impl<G: Commanded> Job<G> {
    /// Searches and prints what it finds; returns the best move, if any.
    fn run(&self, inputs: &G::Inputs, stop: &AtomicBool, out: &Out) -> Option<Move> {
        let say = |text: &str| out(&format!("info string {text}"));
        let root = match &self.root {
            Ok(root) => root,
            Err(error) => {
                say(error);
                return None;
            }
        };
        if let Some((winner, reason)) = G::over(root) {
            // As Stockfish reports a game already over: lost, or drawn.
            let score = if winner.is_some() { "mate 0" } else { "cp 0" };
            out(&format!("info depth 0 score {score}"));
            say(&format!("the game is over: {reason}"));
            return None;
        }
        let memory = self.options.memory_mb();
        let allowed = self
            .options
            .max_memory
            .or_else(|| physical_mb().map(|mb| mb / 2));
        if let Some(allowed) = allowed
            && memory > allowed
        {
            say(&format!(
                "a search of {memory} MB exceeds the {allowed} MB allowed: give less Hash, \
                 or more --max-memory"
            ));
            return None;
        }
        let attacker = self.options.attacker.unwrap_or(root.turn());
        let mut search = match G::search(inputs, root, attacker, &self.options) {
            Ok(search) => search,
            Err(error) => {
                say(&error);
                return None;
            }
        };
        // The GUI's clock runs from `go`, before the memory is set up.
        search.set_deadline(self.deadline);
        search.set_stop(stop);
        let started = self.started;
        if let Some(every) = self.every {
            let (progress_out, from) = (out.clone(), root.clone());
            let (currline, chess960) = (self.currline, self.chess960);
            search.set_progress_sink(
                every,
                Box::new(move |record| {
                    for line in progress(record, started, &from, attacker, currline, chess960) {
                        progress_out(&line);
                    }
                }),
            );
        }
        let report = Report::<G> {
            root,
            attacker,
            inputs,
            started,
            chess960: self.chess960,
            out,
        };
        let found = search.solve(root);
        let Some(length) = found else {
            report.end(&search);
            say(&report.no_win(&search, self.options.most));
            return None;
        };
        let mut best = report.win(&search, length);
        if self.options.shorten {
            let start = best.as_ref().map_or(length, |win| win.moves).min(length);
            let shortening = search.shorten(root, start, |search, length| {
                if let Ok(win) = report.describe(search, length)
                    && best.as_ref().is_none_or(|best| win.moves < best.moves)
                {
                    report.print(&win, search);
                    best = Some(win);
                }
            });
            report.end(&search);
            if shortening.shortest {
                say("no shorter win exists");
            }
        }
        best.map(|win| win.line[0])
    }
}

/// A progress record, as UCI's info: the time since `go`, the nodes and their
/// rate, how full the proofs are, in thousandths, and the root move searched
/// most; then as an `info string`, the root's proof number and the line in
/// SAN from `root`, as `provari prove`'s status line gives them; and with
/// `currline`, the line in UCI's notation, as the first CPU's; under
/// UCI_Chess960 (`chess960`), the moves as `uci` writes them there.
fn progress<P: shakmaty::Position + Clone>(
    record: &Value,
    started: Instant,
    root: &P,
    attacker: Color,
    currline: bool,
    chess960: bool,
) -> Vec<String> {
    let ms = (started.elapsed().as_millis() as u64).max(1);
    let nodes = record["nodes"].as_u64().unwrap_or_default();
    let full = (record["proofs"].as_f64().unwrap_or_default() * 1000.0).round();
    let mut info = format!(
        "info time {ms} nodes {nodes} nps {} hashfull {}",
        nodes * 1000 / ms,
        full.min(1000.0) as u64
    );
    if let Some(m) = record["most_searched"].as_str() {
        let m = if chess960 {
            in_chess960(root, &[m]).pop().unwrap_or(m.to_owned())
        } else {
            m.to_owned()
        };
        info.push_str(&format!(" currmove {m}"));
    }
    let (numbers, plies) = text::progress(record, root, attacker);
    let mut lines = vec![
        info,
        format!("info string {numbers}  {}", plies.join(" "))
            .trim_end()
            .to_owned(),
    ];
    let moves: Vec<&str> = record["line"]
        .as_array()
        .map(|line| line.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    if currline && !moves.is_empty() {
        let moves = if chess960 {
            in_chess960(root, &moves)
        } else {
            moves.iter().map(|&m| m.to_owned()).collect()
        };
        lines.push(format!("info currline 1 {}", moves.join(" ")));
    }
    lines
}

/// How a search's wins are reported.
struct Report<'a, G: Commanded> {
    root: &'a G::Pos,
    attacker: Color,
    inputs: &'a G::Inputs,
    started: Instant,
    chess960: bool,
    out: &'a Out,
}

/// A win as reported: its length in attacker moves, whether lines end at
/// tablebase verdicts, and a longest line, never empty.
struct Win {
    moves: u32,
    tablebases: bool,
    line: Vec<Move>,
}

impl<G: Commanded> Report<'_, G> {
    /// The win of a search that has found one, as its proof is written: a
    /// longest line against its moves.
    fn describe(&self, search: &Dfpn<'_, G>, length: u32) -> Result<Win, String> {
        let (moves, tablebases, mut line) =
            G::described(search, self.inputs, self.root, self.attacker, length)?;
        if line.is_empty() {
            // The tables decide the root itself: a move that wins at once or
            // preserves the tablebase win, or for the defender, any reply.
            line.extend(if self.root.turn() == self.attacker {
                walk::winning(self.root, self.attacker)
                    .or_else(|| G::tablebase_move(self.inputs, self.root))
            } else {
                self.root.legal_moves().first().copied()
            });
        }
        if line.is_empty() {
            return Err("the proof gives no move at its root".into());
        }
        Ok(Win {
            moves,
            tablebases,
            line,
        })
    }

    /// Reports the first win a search found.
    fn win(&self, search: &Dfpn<'_, G>, length: u32) -> Option<Win> {
        match self.describe(search, length) {
            Ok(win) => {
                self.print(&win, search);
                Some(win)
            }
            Err(error) => {
                (self.out)(&format!("info string {error}"));
                None
            }
        }
    }

    /// A win's line: its score from the side to move's view, as a mate in
    /// moves, or with lines ending at tablebase verdicts, which give no exact
    /// length, as a tablebase win.
    fn print(&self, win: &Win, search: &Dfpn<'_, G>) {
        let plies = win.line.len();
        let sign = if self.root.turn() == self.attacker {
            1
        } else {
            -1
        };
        let score = if win.tablebases {
            format!("cp {}", sign * (TABLEBASE_WIN - plies as i64))
        } else {
            format!("mate {}", sign * i64::from(win.moves))
        };
        let ms = (self.started.elapsed().as_millis() as u64).max(1);
        let pv: Vec<String> = win.line.iter().map(|&m| uci(m, self.chess960)).collect();
        (self.out)(&format!(
            "info depth {plies} score {score} nodes {} nps {} time {ms} pv {}",
            search.nodes,
            search.nodes * 1000 / ms,
            pv.join(" ")
        ));
        if win.tablebases {
            let within = match win.moves {
                0 => "the position is a tablebase win".to_owned(),
                1 => "within 1 move every line wins or reaches a tablebase win".to_owned(),
                moves => format!("within {moves} moves every line wins or reaches a tablebase win"),
            };
            (self.out)(&format!("info string {within}"));
        }
    }

    /// A search's last line, when it ends without a win or after shortening
    /// one.
    fn end(&self, search: &Dfpn<'_, G>) {
        let ms = (self.started.elapsed().as_millis() as u64).max(1);
        (self.out)(&format!(
            "info time {ms} nodes {} nps {}",
            search.nodes,
            search.nodes * 1000 / ms
        ));
    }

    /// Why a search ended without a win.
    fn no_win(&self, search: &Dfpn<'_, G>, most: Option<u32>) -> String {
        let side = if self.attacker.is_white() {
            "White"
        } else {
            "Black"
        };
        if search.proofs_full() {
            "the proofs filled their memory: give more Hash".to_owned()
        } else if search
            .root_numbers
            .is_some_and(|(_, disproof)| disproof == 0)
        {
            match most {
                Some(1) => format!("refuted: {side} has no win in 1 move"),
                Some(most) => format!("refuted: {side} has no win in at most {most} moves"),
                None => format!("refuted: {side} has no win"),
            }
        } else {
            format!("no win found for {side}")
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex, mpsc};
    use std::thread;
    use std::time::{Duration, Instant};

    use provari::dfpn::{Dfpn, Guide, split};
    use serde_json::json;
    use shakmaty::{Color, Move, Position as _, san::SanPlus, uci::UciMove, variant::Atomic};

    use super::{Engine, Limits, Out, Report, Win, uci};
    use crate::{Inputs, parse};

    /// A position whose first win, in 8 moves after 1,243 nodes with the
    /// hand-crafted guide, shortens to 7 after 3,304.
    const SHORTENS: &str = "r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1";

    fn inputs() -> Inputs {
        Inputs {
            tablebase: None,
            network: None,
            model: None,
        }
    }

    /// An engine guided by the hand-crafted evaluation, 16 MB a search, and
    /// the lines it writes.
    fn engine() -> (Engine, Arc<Mutex<Vec<String>>>) {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let record = lines.clone();
        let out: Out = Arc::new(move |line: &str| record.lock().unwrap().push(line.to_owned()));
        let (_, options) = parse(&["--memory".to_owned(), "16".to_owned()]).unwrap();
        (Engine::new(options, inputs(), out), lines)
    }

    /// What the engine writes for these commands, once they end, without
    /// the times and speeds, which vary.
    fn session(commands: &[&str]) -> Vec<String> {
        let (engine, lines) = engine();
        engine.serve(commands.iter().map(|command| (*command).to_owned()));
        let lines = lines.lock().unwrap();
        lines.iter().map(|line| steady(line)).collect()
    }

    fn steady(line: &str) -> String {
        let mut words = line.split(' ');
        let mut kept = Vec::new();
        while let Some(word) = words.next() {
            if line.starts_with("info ") && matches!(word, "time" | "nps") {
                words.next();
            } else {
                kept.push(word);
            }
        }
        kept.join(" ")
    }

    #[test]
    fn names_itself_and_its_options() {
        let lines = session(&["uci", "setoption name hash value 32", "uci", "isready"]);
        let version = env!("CARGO_PKG_VERSION");
        assert_eq!(lines[0], format!("id name provari {version}"));
        for option in [
            "option name Hash type spin default 16 min 1 max 1048576",
            "option name Hash type spin default 32 min 1 max 1048576",
            "option name Threads type spin default 1 min 1 max 1024",
            "option name SyzygyPath type string default <empty>",
            "option name TablebaseWins type check default false",
            "option name TablebasePlayout type combo default Auto var Auto var 0 var 3 var 4 var 5 var 6 var 7",
            "option name Attacker type combo default Mover var Mover var White var Black",
            "option name Shorten type check default false",
            "option name UCI_ShowCurrLine type check default false",
            "option name UCI_Chess960 type check default false",
            "option name UCI_Variant type combo default atomic var atomic var chess var chess960 var 3check var crazyhouse var antichess",
        ] {
            assert!(lines.iter().any(|line| line == option), "{option}");
        }
        assert_eq!(lines[lines.len() - 2..], ["uciok", "readyok"]);
    }

    /// Chess960 is UCI_Variant chess960, or chess with UCI_Chess960 on;
    /// standard chess reads no castling of Chess960's. Castling is the
    /// king's move to its rook outside the corners, and everywhere under
    /// UCI_Chess960.
    #[test]
    fn plays_chess960() {
        use shakmaty::Square;
        let castle = |king, rook| Move::Castle { king, rook };
        assert_eq!(uci(castle(Square::E1, Square::H1), false), "e1g1");
        assert_eq!(uci(castle(Square::E8, Square::A8), false), "e8c8");
        assert_eq!(uci(castle(Square::E1, Square::H1), true), "e1h1");
        assert_eq!(uci(castle(Square::B1, Square::A1), false), "b1a1");
        assert_eq!(uci(castle(Square::F1, Square::G1), false), "f1g1");
        for (variant, chess960, castles) in [
            ("chess960", "false", true),
            ("chess960", "true", true),
            ("chess", "true", true),
            ("chess", "false", false),
        ] {
            let lines = session(&[
                &format!("setoption name UCI_Variant value {variant}"),
                &format!("setoption name UCI_Chess960 value {chess960}"),
                "position fen 2rkr3/2p1p3/8/8/8/8/8/RK6 w A - 0 1",
                "go nodes 1000",
                "isready",
            ]);
            assert_eq!(
                lines.iter().any(|line| line == "bestmove b1a1"),
                castles,
                "{variant} {chess960}: {lines:?}"
            );
        }
    }

    /// A win's score counts moves from the side to move's view, negative for
    /// the defender, and its line is the proof's longest; unknown words
    /// before a command are skipped.
    #[test]
    fn reports_mates_from_the_side_to_move() {
        let lines = session(&[
            "position fen 4k3/3p4/8/8/8/8/8/3QK3 w - - 0 1",
            "go",
            "position fen rnbq1b1r/pp1pk2p/2pBppp1/8/3PP3/2N5/PPP2P1P/R2QKB1R b KQ - 1 1",
            "setoption name Attacker value white",
            "joho go nodes 1000",
        ]);
        assert_eq!(
            lines,
            [
                "info depth 1 score mate 1 nodes 1 pv d1d7",
                "bestmove d1d7",
                "info depth 2 score mate -1 nodes 1 pv e7f7 d6f8",
                "bestmove e7f7",
            ]
        );
    }

    /// UCI_Variant plays every game: standard chess's mate, Three-check's
    /// third check, a Crazyhouse drop, and Antichess's win by losing all.
    #[test]
    fn plays_every_game() {
        let lines = session(&[
            "setoption name UCI_Variant value chess",
            "position fen 6k1/5ppp/8/8/8/8/8/R3R1K1 w - - 0 1",
            "go nodes 1000",
            "setoption name UCI_Variant value 3check",
            "position fen 4k3/8/8/8/8/8/8/R3K3 w - - 2+3 0 1",
            "go nodes 1000",
            "setoption name UCI_Variant value crazyhouse",
            "position fen 6k1/5ppp/8/8/8/8/8/6K1[R] w - - 0 1",
            "go nodes 1000",
            "setoption name UCI_Variant value antichess",
            "position fen 8/8/8/8/8/8/1p6/R7 w - - 0 1",
            "go nodes 1000",
        ]);
        let best: Vec<&str> = lines
            .iter()
            .filter(|line| line.starts_with("bestmove") || line.contains("score"))
            .map(String::as_str)
            .collect();
        assert_eq!(
            best,
            [
                "info depth 1 score mate 1 nodes 1 pv a1a8",
                "bestmove a1a8",
                "info depth 3 score mate 2 nodes 5 pv a1a8 e8d7 a8a7",
                "bestmove a1a8",
                "info depth 1 score mate 1 nodes 1 pv R@a8",
                "bestmove R@a8",
                "info depth 2 score mate 1 nodes 2 pv a1c1 b2c1q",
                "bestmove a1c1",
            ],
            "{lines:?}"
        );
    }

    /// A GUI can leave tablebase options set when it switches games. A
    /// fresh search and one reusing the same inputs must find the same win.
    #[test]
    fn tablebase_options_follow_the_active_game() {
        for (game, position, best) in [
            (
                "3check",
                "position fen 4k3/8/8/8/8/8/8/R3K3 w - - 2+3 0 1",
                "bestmove a1a8",
            ),
            (
                "crazyhouse",
                "position fen 6k1/5ppp/8/8/8/8/8/6K1[R] w - - 0 1",
                "bestmove R@a8",
            ),
        ] {
            let variant = format!("setoption name UCI_Variant value {game}");
            for (option, wins, playout) in [
                ("setoption name TablebaseWins value true", true, None),
                ("setoption name TablebasePlayout value 0", false, Some(0)),
            ] {
                let (mut engine, lines) = engine();
                engine.options.guide = Some("hand".to_owned());
                for command in [option, &variant, position, "go nodes 100", "go nodes 100"] {
                    assert!(engine.command(command));
                }
                engine.finish();
                let lines = lines.lock().unwrap();
                let moves: Vec<_> = lines
                    .iter()
                    .map(String::as_str)
                    .filter(|l| l.starts_with("bestmove "))
                    .collect();
                assert_eq!(moves, [best, best], "{game} {option}: {lines:?}");
                drop(lines);
                // The setting remains available when the GUI switches back.
                assert!(engine.command("setoption name UCI_Variant value chess"));
                assert_eq!(engine.options.tablebase_wins, wins);
                assert_eq!(engine.options.tablebase_playout, playout);
            }
        }
    }

    /// `--guide hand` on `provari uci` clears the guide for games without a
    /// hand-crafted evaluation, Antichess included, rather than refusing it.
    #[test]
    fn antichess_accepts_hand_guide() {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let record = lines.clone();
        let out: Out = Arc::new(move |line: &str| record.lock().unwrap().push(line.to_owned()));
        let (_, options) = parse(&[
            "--memory".to_owned(),
            "16".to_owned(),
            "--guide".to_owned(),
            "hand".to_owned(),
        ])
        .unwrap();
        let engine = Engine::new(options, inputs(), out);
        engine.serve(
            [
                "setoption name UCI_Variant value antichess",
                "position fen 8/8/8/8/8/8/1p6/R7 w - - 0 1",
                "go nodes 1000",
            ]
            .into_iter()
            .map(str::to_owned),
        );
        let lines = lines.lock().unwrap();
        assert!(
            lines.iter().any(|line| line == "bestmove a1c1"),
            "{lines:?}"
        );
    }

    /// A win whose lines may end at tablebase verdicts scores as Stockfish
    /// scores tablebase wins, from the side to move's view, and an `info
    /// string` gives the moves within which every line wins or reaches one.
    #[test]
    fn reports_tablebase_wins() {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let record = lines.clone();
        let out: Out = Arc::new(move |line: &str| record.lock().unwrap().push(line.to_owned()));
        let print = |fen: &str, moves: u32, line: &str| {
            let root = provari::position(fen).unwrap();
            let mut pos = root.clone();
            let line: Vec<Move> = line
                .split(' ')
                .map(|word| {
                    let m = word.parse::<UciMove>().unwrap().to_move(&pos).unwrap();
                    pos.play_unchecked(m);
                    m
                })
                .collect();
            let inputs = inputs();
            let report = Report::<provari::variant::Atomic> {
                root: &root,
                attacker: Color::White,
                inputs: &inputs,
                started: Instant::now(),
                chess960: false,
                out: &out,
            };
            let search = Dfpn::new(&root, None, Guide::Hand, Instant::now(), split(1, 0));
            let win = Win {
                moves,
                tablebases: true,
                line,
            };
            report.print(&win, &search);
        };
        print(
            "4k3/7p/8/8/8/8/2QQ4/4K3 b - - 0 1",
            2,
            "h7h5 d2d7 e8f8 c2c8",
        );
        print("4k3/7p/8/8/8/8/2QQ4/4K3 w - - 0 1", 1, "c2h7");
        print("4k3/8/8/8/8/8/2QQ4/4K3 w - - 0 1", 0, "d2d7");
        let lines: Vec<String> = lines
            .lock()
            .unwrap()
            .iter()
            .map(|line| steady(line))
            .collect();
        assert_eq!(
            lines,
            [
                "info depth 4 score cp -19996 nodes 0 pv h7h5 d2d7 e8f8 c2c8",
                "info string within 2 moves every line wins or reaches a tablebase win",
                "info depth 1 score cp 19999 nodes 0 pv c2h7",
                "info string within 1 move every line wins or reaches a tablebase win",
                "info depth 1 score cp 19999 nodes 0 pv d2d7",
                "info string the position is a tablebase win",
            ]
        );
    }

    /// Without a win the best move is the null move, and an `info string`
    /// says why; a position over or not set up is not searched.
    #[test]
    fn says_why_it_has_no_move() {
        let lines = session(&[
            "position startpos",
            "go mate 1",
            "go nodes 2048",
            "position fen rnbq1bnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQ - 0 1",
            "go",
            "position fen k7/8/1Q6/8/8/8/8/6K1 b - - 0 1",
            "go",
            "position startpos moves e2e4 e7e5 e1e3",
            "go",
            "position fen 4k3/8/8/8/8/8/8/4K3 x - - 0 1",
            "go",
        ]);
        assert_eq!(
            lines,
            [
                "info nodes 1",
                "info string refuted: White has no win in 1 move",
                "bestmove 0000",
                "info nodes 2048",
                "info string no win found for White",
                "bestmove 0000",
                "info depth 0 score mate 0",
                "info string the game is over: variant_loss",
                "bestmove 0000",
                "info depth 0 score cp 0",
                "info string the game is over: stalemate",
                "bestmove 0000",
                "info string e1e3 is not a legal move here",
                "bestmove 0000",
                "info string bad FEN \"4k3/8/8/8/8/8/8/4K3 x - - 0 1\": invalid turn part in fen",
                "bestmove 0000",
            ]
        );
    }

    /// `go nodes N` searches as `provari prove --nodes N` does, with the
    /// memory `Hash` gives; with `Shorten`, each shorter win is reported as
    /// found, and the best move is the shortest's.
    #[test]
    fn searches_as_prove_does() {
        let lines = session(&[
            "setoption name Hash value 16",
            &format!("position fen {SHORTENS}"),
            "go nodes 3000",
            "setoption name Shorten value true",
            "go nodes 4000",
        ]);
        let prove = |args: &[&str]| {
            let args: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
            let (_, options) = parse(&args).unwrap();
            crate::run::<provari::variant::Atomic>(SHORTENS, None, &options, &inputs(), None)
        };
        let proved = prove(&["--nodes", "3000", "--memory", "16"]);
        assert_eq!(
            (&proved["nodes"], &proved["mate"]),
            (&json!(1243), &json!(8))
        );
        let first = "info depth 15 score mate 8 nodes 1243 pv ";
        assert!(lines[0].starts_with(first), "{}", lines[0]);
        assert_eq!(
            lines[1],
            format!("bestmove {}", &lines[0][first.len()..][..4])
        );
        let shortened = prove(&["--nodes", "4000", "--memory", "16", "--shorten"]);
        assert_eq!(
            (&shortened["mate"], &shortened["mate_nodes"]),
            (&json!(7), &json!(3304))
        );
        assert!(lines[2].starts_with(first), "{}", lines[2]);
        let shorter = "info depth 13 score mate 7 nodes 3304 pv ";
        assert!(lines[3].starts_with(shorter), "{}", lines[3]);
        assert_eq!(lines[4], format!("info nodes {}", shortened["nodes"]));
        assert_eq!(
            lines[5],
            format!("bestmove {}", &lines[3][shorter.len()..][..4])
        );
        assert_eq!(lines.len(), 6);
    }

    /// After `go infinite` the best move waits for `stop`, and `isready` is
    /// answered meanwhile, as it is during any search.
    #[test]
    fn waits_for_stop_after_go_infinite() {
        let (engine, lines) = engine();
        let (commands, received) = mpsc::channel::<String>();
        let serving = thread::spawn(move || engine.serve(received.into_iter()));
        let send = |command: &str| commands.send(command.to_owned()).unwrap();
        let wait_for = |count: usize, start: &str| {
            let deadline = Instant::now() + Duration::from_secs(20);
            while lines
                .lock()
                .unwrap()
                .iter()
                .filter(|line| line.starts_with(start))
                .count()
                < count
            {
                assert!(Instant::now() < deadline, "no {start}");
                thread::sleep(Duration::from_millis(2));
            }
        };
        send("position fen 4k3/3p4/8/8/8/8/8/3QK3 w - - 0 1");
        send("go infinite");
        wait_for(1, "info depth 1 score mate 1");
        send("isready");
        wait_for(1, "readyok");
        let ended = |lines: &[String]| lines.iter().any(|line| line.starts_with("bestmove"));
        assert!(!ended(&lines.lock().unwrap()));
        send("stop");
        wait_for(1, "bestmove d1d7");
        send("position startpos");
        send("go infinite");
        send("isready");
        wait_for(2, "readyok");
        send("stop");
        wait_for(1, "bestmove 0000");
        // Commands that end stop a search held for `stop`.
        send("go ponder");
        drop(commands);
        serving.join().unwrap();
        let lines = lines.lock().unwrap();
        assert_eq!(lines.last().unwrap(), "bestmove 0000");
        assert_eq!(
            lines
                .iter()
                .filter(|line| line.starts_with("bestmove"))
                .count(),
            3
        );
    }

    /// Options it cannot take are refused with the reason, and the rest of
    /// the line is read as UCI reads it.
    #[test]
    fn refuses_options_it_cannot_take() {
        let lines = session(&[
            "setoption name Hash value 0",
            "setoption name Threads value 0",
            "setoption name TablebaseWins value maybe",
            "setoption name TablebasePlayout value bogus",
            "setoption name Attacker value red",
            "setoption name Shorten value maybe",
            "setoption name UCI_ShowCurrLine value perhaps",
            "setoption name UCI_Variant value horde",
            "setoption name UCI_Variant value atomic",
            "setoption name Clear Hash",
            "setoption name SyzygyPath value <empty>",
        ]);
        assert_eq!(
            lines,
            [
                "info string Hash is from 1 to 1048576 MB, not 0",
                "info string Threads is from 1 to 1024, not 0",
                "info string TablebaseWins is true or false, not maybe",
                "info string TablebasePlayout is Auto, 0, or a piece count, not bogus",
                "info string the attacker is Mover, White or Black, not red",
                "info string Shorten is true or false, not maybe",
                "info string UCI_ShowCurrLine is true or false, not perhaps",
                "info string provari plays atomic, chess, chess960, 3check, crazyhouse, antichess, not horde",
                "info string provari has no option Clear Hash",
            ]
        );
        let lines = session(&["setoption name SyzygyPath value /no/such/folder"]);
        assert!(
            lines[0].starts_with("info string tablebases: /no/such/folder"),
            "{lines:?}"
        );
    }

    /// `movetime` budgets a search, else the side to move's clock does: its
    /// time over the moves to go and three quarters of its increment, at most
    /// nine tenths of its time.
    #[test]
    fn budgets_from_the_clock() {
        let limits = |words: &str| Limits::read(&words.split(' ').collect::<Vec<_>>());
        let clock = limits("wtime 60000 btime 30000 winc 1000 movestogo 10");
        assert_eq!(clock.seconds(Color::White), Some(6.75));
        assert_eq!(clock.seconds(Color::Black), Some(3.0));
        assert_eq!(limits("btime 90000").seconds(Color::Black), Some(3.0));
        let short = limits("wtime 1000 winc 2000")
            .seconds(Color::White)
            .unwrap();
        assert!((short - 0.9).abs() < 1e-9, "{short}");
        let all = limits("wtime 60000 movetime 500 nodes 7 mate 3 depth 9 infinite");
        assert_eq!(all.seconds(Color::White), Some(0.5));
        assert_eq!(
            (all.nodes, all.mate, all.infinite),
            (Some(7), Some(3), true)
        );
        assert_eq!(limits("infinite").seconds(Color::White), None);
    }

    /// While it searches, each progress line names the root move searched
    /// most as `currmove`, an `info string` follows with the root's proof
    /// number and the line in SAN, and with UCI_ShowCurrLine, `currline` with
    /// the line; `--progress 0` sends none.
    #[test]
    fn reports_progress_while_it_searches() {
        let run = |progress: &str, commands: &[&str]| {
            let lines = Arc::new(Mutex::new(Vec::new()));
            let record = lines.clone();
            let out: Out = Arc::new(move |line: &str| record.lock().unwrap().push(line.to_owned()));
            let args = ["--memory", "16", "--progress", progress].map(str::to_owned);
            let (_, options) = parse(&args).unwrap();
            Engine::new(options, inputs(), out).serve(commands.iter().map(|c| (*c).to_owned()));
            lines.lock().unwrap().clone()
        };
        // A report at most every 1,024 nodes.
        let often = "0.000001";
        let search = ["position startpos", "go nodes 20000"];
        let lines = run(often, &search);
        let progress = |lines: &[String]| {
            lines
                .iter()
                .filter(|line| line.contains(" hashfull "))
                .count()
        };
        let reports = progress(&lines);
        let named = lines
            .iter()
            .filter(|line| line.contains(" currmove "))
            .count();
        assert!(reports >= 5 && named == reports, "{lines:?}");
        let strings = lines
            .iter()
            .filter(|line| line.starts_with("info string pn ") && line.contains("  1. "))
            .count();
        assert_eq!(strings, reports, "{lines:?}");
        assert!(!lines.iter().any(|line| line.starts_with("info currline")));
        let shown = run(
            often,
            &[
                "setoption name UCI_ShowCurrLine value true",
                search[0],
                search[1],
            ],
        );
        let mut currlines = 0;
        for (i, line) in shown.iter().enumerate() {
            let Some(moves) = line.strip_prefix("info currline 1 ") else {
                continue;
            };
            currlines += 1;
            // The info string before it gives its line in SAN.
            let root = Atomic::default();
            let first = moves.split(' ').next().unwrap();
            let m = first.parse::<UciMove>().unwrap().to_move(&root).unwrap();
            let san = SanPlus::from_move(root, m);
            assert!(
                shown[i - 1].contains(&format!("  1. {san} ")),
                "{} / {line}",
                shown[i - 1]
            );
        }
        assert_eq!(currlines, progress(&shown), "{shown:?}");
        assert_eq!(progress(&run("0", &search)), 0);
    }

    #[test]
    fn clearing_syzygy_path_releases_antichess_tables() {
        use crate::cli_chess::antichess::Opened;
        use std::fs;

        // Dropping the cached inputs must also drop the Syzygy tables.
        assert!(std::mem::needs_drop::<Opened>());
        let dir = std::env::temp_dir().join(format!("provari-uci-syzygy-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        fs::write(
            dir.join("KvB.stbw"),
            [
                0x7b, 0xf6, 0x93, 0x15, 1, 0, 0x66, 0xbb, 0x80, 4, 0x80, 4, 0, 0, 0, 0,
            ],
        )
        .unwrap();

        let (mut engine, _) = engine();
        assert!(engine.command("setoption name UCI_Variant value antichess"));
        assert!(engine.command(&format!(
            "setoption name SyzygyPath value {}",
            dir.display()
        )));
        assert!(engine.command("position fen 5b2/8/8/6K1/8/8/8/8 b - - 0 1"));
        assert!(engine.command("go nodes 100"));
        engine.finish();
        let (key, inputs) = engine.cached.as_ref().expect("cached Antichess inputs");
        assert_eq!(key.tablebases.as_deref(), Some(dir.as_path()));
        let cached = Arc::downgrade(inputs);
        assert!(engine.command("go nodes 100"));
        engine.finish();
        assert!(cached.upgrade().is_some());
        assert!(engine.command("setoption name SyzygyPath value <empty>"));
        assert!(cached.upgrade().is_none());
        fs::remove_dir_all(dir).unwrap();
    }

    /// Consecutive `go` commands for a non-Atomic variant reuse the cached
    /// `Inputs` instead of reopening them each move, and switching variants
    /// replaces the cached entry.
    #[test]
    fn caches_non_atomic_inputs_across_go() {
        let (mut engine, _) = engine();
        assert!(engine.command("setoption name UCI_Variant value antichess"));
        assert!(engine.command("position fen 8/8/8/8/8/8/1p6/R7 w - - 0 1"));
        assert!(engine.command("go nodes 100"));
        engine.finish();
        let first = Arc::clone(&engine.cached.as_ref().expect("cached antichess inputs").1);
        assert!(engine.command("go nodes 100"));
        engine.finish();
        let second = Arc::clone(&engine.cached.as_ref().expect("cached antichess inputs").1);
        assert!(Arc::ptr_eq(&first, &second));

        assert!(engine.command("setoption name UCI_Variant value chess"));
        assert!(engine.command("position fen 6k1/5ppp/8/8/8/8/8/R3R1K1 w - - 0 1"));
        assert!(engine.command("go nodes 100"));
        engine.finish();
        let third = Arc::clone(&engine.cached.as_ref().expect("cached chess inputs").1);
        assert!(!Arc::ptr_eq(&first, &third));

        // Chess960 shares Standard's network type, so toggling UCI_Chess960
        // reuses the cached chess inputs without reloading.
        assert!(engine.command("setoption name UCI_Chess960 value true"));
        assert!(engine.command("position fen 2rkr3/2p1p3/8/8/8/8/8/RK6 w A - 0 1"));
        assert!(engine.command("go nodes 100"));
        engine.finish();
        let fourth = Arc::clone(&engine.cached.as_ref().expect("cached chess960 inputs").1);
        assert!(Arc::ptr_eq(&third, &fourth));
    }
}
