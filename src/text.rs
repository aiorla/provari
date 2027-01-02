//! What `provari prove` prints for people, where `--json` prints JSON: while
//! it searches, a status line on standard error, rewritten in place on a
//! terminal, and at the end its result in a sentence or two, with a line.
//! `provari uci` sends the status line's numbers and line as an `info
//! string`.
//!
//! The status line gives the seconds, the nodes and their rate, the root's
//! proof number and its peak. The search line follows in SAN, with the
//! defences not yet beaten after each attacker move.
//! While `--shorten` looks for a shorter win, the last one found comes before it.
//!
//! ```text
//!  88 s  16.0M nodes   181k/s  pn 16.0k (peak 17.2k)  1. Nc7+ (1 left) Qxc7 2. c3 (7 left) b5
//! ```

use std::io::{IsTerminal, Write};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::Value;
use shakmaty::{Color, Position, uci::UciMove};

use provari::{dfpn::ProgressSink, lines};

/// The columns of a terminal that cannot tell its width.
const COLUMNS: usize = 80;

/// The width the root's numbers take in a status line, so that its line
/// stays in place: "pn 16.0k (peak 17.2k)" at most.
const NUMBERS: usize = 21;

/// And an estimate of what the search still needs: "150M-10G+ left,
/// 25 min-15 h+", but for the longest.
const NEEDS: usize = 28;

/// A count in five characters at most: 159, 1.7k, 16.0k, 181k, 29.8M.
pub fn short(n: u64) -> String {
    if n < 1000 {
        return n.to_string();
    }
    let mut value = n as f64;
    for unit in ["k", "M", "G", "T"] {
        value /= 1000.0;
        if value < 99.95 {
            return format!("{value:.1}{unit}");
        }
        if value < 999.5 {
            return format!("{value:.0}{unit}");
        }
    }
    format!("{value:.0}P")
}

/// A count of nodes: 1 node, 169k nodes.
fn nodes(n: u64) -> String {
    match n {
        1 => "1 node".to_owned(),
        _ => format!("{} nodes", short(n)),
    }
}

/// Milliseconds as people read them: 40 ms, 2.5 s, 165 s.
fn duration(ms: u64) -> String {
    match ms {
        0..1000 => format!("{ms} ms"),
        1000..99_950 => format!("{:.1} s", ms as f64 / 1000.0),
        _ => format!("{} s", (ms + 500) / 1000),
    }
}

/// The step that a value is nearest to, by their ratio.
fn nearest(value: f64, steps: &[f64]) -> f64 {
    let off = |step: f64| (value / step).ln().abs();
    let nearer = |best: f64, &step: &f64| if off(step) < off(best) { step } else { best };
    steps.iter().fold(steps[0], nearer)
}

/// A time that is only an estimate, as a round number: 40 s, 1.5 min, 8 h,
/// 3 days.
fn long(seconds: f64) -> String {
    let steps = [
        1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 100.0,
    ];
    let (unit, name, steps) = match seconds {
        ..55.0 => (1.0, "s", &steps[..15]),
        ..3_300.0 => (60.0, "min", &steps[..15]),
        ..80_000.0 => (3_600.0, "h", &steps[..11]),
        _ => (86_400.0, "days", &steps[..]),
    };
    match nearest(seconds.max(1.0) / unit, steps) {
        1.0 if name == "days" => "1 day".to_owned(),
        count => format!("{count} {name}"),
    }
}

/// A count that is only an estimate, as a round number: 800k, 4M, 50M, 1.5G.
fn rough(n: u64) -> String {
    let unit = 10f64.powi(n.max(1).ilog10() as i32);
    let steps = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0];
    let round = nearest(n.max(1) as f64 / unit, &steps) * unit;
    short(round as u64).replace(".0", "")
}

/// The average speed of a search's progress lines, the later ones counting
/// for more. A single line's jumps about, and times by it would too.
#[derive(Default)]
struct Pace {
    lines: f64,
    speed: f64,
}

impl Pace {
    /// The average with one more line, in nodes a second.
    fn with(&mut self, rate: f64) -> f64 {
        self.lines += 1.0;
        self.speed += (rate - self.speed) * 2.0 / (self.lines + 1.0);
        self.speed
    }
}

/// What a record says that its search still needs (`Dfpn::estimate`), at a
/// speed in nodes a second.
struct Needs {
    /// The nodes until a tenth of the searches that went like it had won, half
    /// of them and nine tenths, none past the horizon; of one that is likely
    /// refuted, until so many had ended.
    low: Option<u64>,
    half: Option<u64>,
    high: Option<u64>,
    /// As far as the estimate looks, in nodes, and the chances of a win and of
    /// a refutation by then.
    horizon: u64,
    won: f64,
    refuted: f64,
    speed: f64,
}

impl Needs {
    fn of(record: &Value, speed: f64) -> Option<Needs> {
        let estimate = record.get("estimate")?;
        let count = |key: &str| estimate[key].as_u64();
        let chance = |key: &str| estimate[key].as_f64().unwrap_or_default();
        let (nodes, horizon) = (record["nodes"].as_u64()?, count("horizon")?);
        let refuted = chance("refuted");
        let [low, half, high] = if refuted >= 0.5 {
            ["low", "left", "high"].map(count)
        } else {
            let wins = estimate["wins"].as_array()?;
            [0.1, 0.5, 0.9].map(|share| won_by(share, wins, nodes, horizon))
        };
        Some(Needs {
            low,
            half,
            high,
            horizon,
            won: chance("won"),
            refuted,
            speed: speed.max(1.0),
        })
    }

    /// A mark in nodes and in the time they take. One past the horizon is as
    /// `past` words the horizon.
    fn mark(&self, mark: Option<u64>, past: fn(String) -> String) -> [String; 2] {
        let told = |nodes: u64| [rough(nodes), long(nodes as f64 / self.speed)];
        mark.map_or_else(|| told(self.horizon).map(past), told)
    }

    /// In a few words, for a status line.
    fn brief(&self) -> String {
        let mark = |mark| self.mark(mark, |horizon| format!("{horizon}+"));
        let ([low, soon], [high, late]) = (mark(self.low), mark(self.high));
        let [far, _] = mark(None);
        if self.refuted >= 0.5 {
            format!("likely refuted in {low}-{high}, {soon}-{late}")
        } else if self.half.is_some() {
            format!("{low}-{high} left, {soon}-{late}")
        } else if self.low.is_some() && self.won > self.refuted {
            format!("{far} left, with luck {low}, {soon}")
        } else {
            format!("{far} left, maybe no win")
        }
    }

    /// In sentences, for a search that stopped.
    fn say(&self) -> String {
        let mark = |mark| self.mark(mark, |horizon| format!("over {horizon}"));
        let ([low, soon], [high, late]) = (mark(self.low), mark(self.high));
        let ([half, then], [far, end]) = (mark(self.half), mark(None));
        let mut text = if self.refuted >= 0.5 {
            format!(
                "Likely refuted after {low}-{high} nodes more, {soon}-{late}. \
                 Half of such searches had ended after {half} more, {then}."
            )
        } else if self.half.is_some() {
            format!(
                "Likely still needs {low}-{high} nodes, {soon}-{late}. \
                 Half of such searches had won after {half} more, {then}."
            )
        } else if self.low.is_some() && self.won > self.refuted {
            format!("Likely still needs {far} nodes, {end}, or with luck {low}, {soon}.")
        } else {
            format!("Likely still needs {far} nodes, {end}, if it can be won.")
        };
        text.push_str(&format!(
            "\nChance of a win within {} nodes more: {}",
            rough(self.horizon),
            percent(self.won)
        ));
        if self.refuted >= 0.005 {
            text.push_str(&format!(", of a refutation: {}", percent(self.refuted)));
        }
        text.push('.');
        text
    }
}

/// The nodes after which a share of the searches like one at `nodes` had won:
/// `wins` has the shares each time that the nodes double, the last at the
/// horizon, and between two of them the share grows evenly with the doublings.
fn won_by(share: f64, wins: &[Value], nodes: u64, horizon: u64) -> Option<u64> {
    let nodes = nodes.max(1) as f64;
    let end = (1.0 + horizon as f64 / nodes).log2();
    let (mut from, mut before) = (0.0, 0.0);
    for (win, doublings) in wins.iter().filter_map(Value::as_f64).zip(1..) {
        let to = f64::from(doublings).min(end);
        if win >= share {
            let at = from + (to - from) * (share - before) / (win - before);
            return Some((nodes * (at.exp2() - 1.0)).round() as u64);
        }
        (from, before) = (to, win);
    }
    None
}

/// A chance in per cent, never none nor certain.
fn percent(chance: f64) -> String {
    match (chance * 100.0).round() {
        ..1.0 => "under 1%".into(),
        percent @ ..100.0 => format!("{percent}%"),
        _ => "over 99%".into(),
    }
}

/// The side's name, capitalised.
fn name(side: Color) -> &'static str {
    match side {
        Color::White => "White",
        Color::Black => "Black",
    }
}

/// A line of UCI moves from `root` in SAN, a string for each ply, numbered as
/// PGN numbers moves, each attacker move with the replies still open after
/// it, `open[i]` being the moves still open where the `i`th was played:
/// "1. Nc7+ (1 left)", "Qxc7", "2. c3 (7 left)". A move that is not legal
/// ends the line.
pub fn plies<P: Position + Clone>(
    root: &P,
    attacker: Color,
    moves: &[Value],
    open: &[Value],
) -> Vec<String> {
    let mut pos = root.clone();
    let mut plies = Vec::with_capacity(moves.len());
    for (i, uci) in moves.iter().enumerate() {
        let Some(m) = uci
            .as_str()
            .and_then(|uci| uci.parse::<UciMove>().ok())
            .and_then(|uci| uci.to_move(&pos).ok())
        else {
            break;
        };
        let attacking = pos.turn() == attacker;
        let mut ply = lines::play(&mut pos, m, i == 0);
        if attacking && let Some(left) = open.get(i + 1).and_then(Value::as_u64) {
            ply.push_str(&format!(" ({left} left)"));
        }
        plies.push(ply);
    }
    plies
}

/// A progress record's root numbers and line: what follows its counts in a
/// status line, and what `provari uci` sends as an `info string`.
pub fn progress<P: Position + Clone>(
    record: &Value,
    root: &P,
    attacker: Color,
) -> (String, Vec<String>) {
    let count = |key: &str| short(record[key].as_u64().unwrap_or_default());
    let empty = Vec::new();
    let list = |key: &str| record[key].as_array().unwrap_or(&empty);
    (
        format!("pn {} (peak {})", count("proof"), count("peak")),
        plies(root, attacker, list("line"), list("open")),
    )
}

/// A progress record as a status line, in `width` columns less one when
/// given, the line's last plies dropped to fit and spaces after it to cover
/// a longer one before. An estimate of what the search still needs, in times
/// at `speed` nodes a second, comes before the root's numbers, which give way
/// to it.
fn status<P: Position + Clone>(
    record: &Value,
    root: &P,
    attacker: Color,
    width: Option<usize>,
    speed: f64,
) -> String {
    let number = |key: &str| record[key].as_u64().unwrap_or_default();
    let (numbers, plies) = progress(record, root, attacker);
    let mut text = format!(
        "{:>3} s  {:>5} nodes  {:>5}/s",
        number("seconds"),
        short(number("nodes")),
        short(number("rate")),
    );
    let room = width.map_or(usize::MAX, |width| width.saturating_sub(1));
    let needs = Needs::of(record, speed).map(|needs| format!("{:<NEEDS$}", needs.brief()));
    let estimated = needs.is_some();
    for part in needs.into_iter().chain([format!("{numbers:<NUMBERS$}")]) {
        if !estimated || text.len() + 2 + part.len() <= room {
            text.push_str("  ");
            text.push_str(&part);
        }
    }
    for (i, ply) in plies.iter().enumerate() {
        let gap = if i == 0 { "  " } else { " " };
        if text.len() + gap.len() + ply.len() > room {
            break;
        }
        text.push_str(gap);
        text.push_str(ply);
    }
    match width {
        Some(_) => {
            text.truncate(room);
            format!("{text:<room$}")
        }
        None => text.trim_end().to_owned(),
    }
}

/// Where status lines go, if anywhere, for `--progress` (`seconds`): every
/// so many seconds, 0 for never, by default every second where standard
/// error is a terminal, rewritten in place there, a line each elsewhere.
#[derive(Clone, Default)]
pub struct Status {
    pub every: Option<Duration>,
    /// Whether standard error is a terminal, whose width is read again for
    /// each line, as it may change.
    pub terminal: bool,
    /// What the next status line comes after (`tell`).
    news: Arc<Mutex<Option<String>>>,
}

impl Status {
    pub fn new(seconds: Option<f64>) -> Status {
        let terminal = std::io::stderr().is_terminal();
        let every = match seconds {
            Some(seconds) => (seconds > 0.0).then(|| Duration::from_secs_f64(seconds)),
            None => terminal.then_some(Duration::from_secs(1)),
        };
        Status {
            every,
            terminal,
            ..Status::default()
        }
    }

    /// Prints `news` before the next status line, unless `tell` comes again first:
    /// shorter wins can follow each other within milliseconds.
    pub fn tell(&self, news: String) {
        *self.news.lock().unwrap() = Some(news);
    }

    /// Prints each progress record of a search of `root` for `attacker` as a
    /// status line.
    pub fn sink<P: Position + Clone + 'static>(&self, root: P, attacker: Color) -> ProgressSink {
        let shown = self.clone();
        let mut pace = Pace::default();
        Box::new(move |record| {
            let news = shown.news.lock().unwrap().take();
            if let Some(news) = news {
                shown.clear();
                let _ = writeln!(std::io::stderr(), "{news}");
            }
            let width = shown.terminal.then(columns);
            let speed = pace.with(record["rate"].as_f64().unwrap_or_default());
            let line = status(record, &root, attacker, width, speed);
            let mut stderr = std::io::stderr().lock();
            // Standard error that has gone takes nothing more.
            let _ = match width {
                Some(_) => write!(stderr, "\r{line}").and_then(|()| stderr.flush()),
                None => writeln!(stderr, "{line}"),
            };
        })
    }

    /// Prints a transient status message on standard error (e.g. while loading
    /// or saving a checkpoint). On a terminal it overwrites the status line in
    /// place; elsewhere it prints a line of its own.
    pub fn note(&self, message: &str) {
        let mut stderr = std::io::stderr().lock();
        if self.terminal {
            let room = columns().saturating_sub(1);
            let mut text: String = message.chars().take(room).collect();
            let shown = text.chars().count();
            for _ in shown..room {
                text.push(' ');
            }
            let _ = write!(stderr, "\r{text}").and_then(|()| stderr.flush());
        } else {
            let _ = writeln!(stderr, "{message}");
        }
    }

    /// Clears the status line from a terminal, before the result.
    pub fn clear(&self) {
        if self.terminal {
            let blank = " ".repeat(columns().saturating_sub(1));
            let mut stderr = std::io::stderr().lock();
            let _ = write!(stderr, "\r{blank}\r").and_then(|()| stderr.flush());
        }
    }
}

/// Standard error's terminal width: as the terminal gives it, else
/// `COLUMNS`, else 80.
fn columns() -> usize {
    terminal_columns().or_else(env_columns).unwrap_or(COLUMNS)
}

/// `COLUMNS`, as shells set it.
fn env_columns() -> Option<usize> {
    std::env::var("COLUMNS")
        .ok()?
        .trim()
        .parse()
        .ok()
        .filter(|&columns| columns > 0)
}

/// Standard error's terminal width, from the terminal, on Linux and macOS.
#[cfg(any(
    all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ),
    target_os = "macos"
))]
fn terminal_columns() -> Option<usize> {
    use std::ffi::{c_int, c_ulong};
    /// A terminal's size, as `TIOCGWINSZ` writes it: only its columns are
    /// read here.
    #[allow(dead_code)]
    #[repr(C)]
    struct WinSize {
        rows: u16,
        columns: u16,
        width: u16,
        height: u16,
    }
    #[cfg(target_os = "linux")]
    const TIOCGWINSZ: c_ulong = 0x5413;
    #[cfg(target_os = "macos")]
    const TIOCGWINSZ: c_ulong = 0x4008_7468;
    unsafe extern "C" {
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    }
    let mut size = WinSize {
        rows: 0,
        columns: 0,
        width: 0,
        height: 0,
    };
    // SAFETY: TIOCGWINSZ writes a `struct winsize`, whose layout `WinSize`
    // has, and nothing else.
    let read = unsafe { ioctl(2, TIOCGWINSZ, &raw mut size) } == 0;
    (read && size.columns > 0).then_some(size.columns.into())
}

/// Elsewhere, the width is not read from the terminal.
#[cfg(not(any(
    all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ),
    target_os = "macos"
)))]
fn terminal_columns() -> Option<usize> {
    None
}

/// How a game of `variant` already over ended, won by `winner` if by
/// anyone, with `turn` to move.
fn over(variant: &str, reason: &str, winner: Option<Color>, turn: Color) -> String {
    let how = match (reason, winner) {
        ("variant_loss", Some(winner)) if variant == "atomic" => format!(
            "{}'s king has exploded, and {} has won",
            name(!winner),
            name(winner)
        ),
        ("variant_loss", Some(winner)) if variant == "3check" => {
            format!("{} has given its third check, and has won", name(winner))
        }
        ("variant_loss", Some(winner)) if variant == "antichess" => {
            format!("{} has no piece or move left, and has won", name(winner))
        }
        ("checkmate", Some(winner)) => format!(
            "{} is checkmated, and {} has won",
            name(!winner),
            name(winner)
        ),
        (_, Some(winner)) => format!("{} has won", name(winner)),
        ("stalemate", None) => format!("{} is stalemated, a draw", name(turn)),
        ("insufficient_material", None) => "neither side can win, a draw".to_owned(),
        ("fifty_moves", None) => "fifty moves without a capture or a pawn move, a draw".to_owned(),
        (_, None) => "a draw".to_owned(),
    };
    format!("The game is over: {how}.")
}

/// A `provari prove` result for people, from its JSON, for `attacker`'s win
/// from `root` in `variant`: what it found, how long that took, and a line, the longest
/// of a win, else the one the search stopped on, with the replies left after
/// each attacker move; and where it wrote the proof. Its error, if any, is
/// for standard error.
pub fn result<P: Position + Clone>(
    result: &Value,
    root: &P,
    attacker: Color,
    proof: Option<&str>,
    variant: &str,
) -> String {
    if let Some(reason) = result["over"].as_str() {
        let winner = match result["winner"].as_str() {
            Some("white") => Some(Color::White),
            Some("black") => Some(Color::Black),
            _ => None,
        };
        return over(variant, reason, winner, root.turn());
    }
    let side = name(attacker);
    let number = |key: &str| result[key].as_u64();
    let searched = nodes(number("nodes").unwrap_or_default());
    let ms = duration(number("ms").unwrap_or_default());
    let empty = Vec::new();
    let list = |key: &str| result[key].as_array().unwrap_or(&empty);
    let mut text = String::new();
    if let Some(mate) = number("mate").filter(|_| result["found"] == true) {
        text = match result["tablebases"] == true {
            true => format!(
                "{side} wins within {mate} moves, where every line mates or reaches a tablebase win"
            ),
            false if matches!(variant, "3check" | "antichess") => {
                format!("{side} wins in {mate}")
            }
            false => format!("{side} mates in {mate}"),
        };
        if let Some(first) = number("first_mate").filter(|&first| first != mate) {
            text.push_str(&format!(", shortened from {first}"));
        }
        // When the win given was found, which shortening may be later than
        // the first.
        let (found_ms, found_nodes) = match (number("mate_ms"), number("mate_nodes")) {
            (Some(ms), Some(nodes)) => (ms, nodes),
            _ => (
                number("first_mate_ms").unwrap_or_default(),
                number("nodes").unwrap_or_default(),
            ),
        };
        text.push_str(&format!(
            ", found in {} and {}.",
            duration(found_ms),
            nodes(found_nodes)
        ));
        if result["shortening"] == true {
            text.push_str(" Looking for a shorter win.");
        } else if result["shortest"] == true && number("first_mate").is_some() {
            text.push_str(" No shorter win exists.");
        }
        let line = plies(root, attacker, list("line"), &[]);
        if !line.is_empty() {
            let end = if result["line_tablebase"] == true {
                " (tablebase win)"
            } else {
                ""
            };
            text.push_str(&format!("\nLongest line: {}{end}", line.join(" ")));
        }
        if let (Some(path), Some(moves)) = (proof, number("proof_moves")) {
            text.push_str(&format!(
                "\nProof written to {path} ({} moves).",
                short(moves)
            ));
        }
    } else if result["refuted"] == true {
        text = match number("most") {
            Some(1) => format!("{side} has no win in 1 move"),
            Some(most) => format!("{side} has no win in at most {most} moves"),
            None => format!("{side} has no win"),
        };
        text.push_str(&format!(", settled in {ms} and {searched}."));
    } else if result.get("found").is_some() {
        text = if result["paused"] == true {
            format!("Paused search for {side} after {ms} and {searched}.")
        } else {
            format!("No win found for {side} in {ms} and {searched}.")
        };
        let line = plies(root, attacker, list("line"), list("open"));
        if !line.is_empty() {
            text.push_str(&format!("\nHardest line: {}", line.join(" ")));
        }
        if let Some([proof, disproof]) = result["root"].as_array().map(Vec::as_slice) {
            let number = |value: &Value| short(value.as_u64().unwrap_or_default());
            text.push_str(&format!(
                "\nThe root's numbers: pn {}, dn {}.",
                number(proof),
                number(disproof)
            ));
        }
        let ms = number("ms").unwrap_or_default().max(1) as f64;
        let speed = number("nodes").unwrap_or_default() as f64 / ms * 1000.0;
        if let Some(needs) = Needs::of(result, speed) {
            text.push_str(&format!("\n{}", needs.say()));
        }
    }
    if let Some(checkpoint) = result["checkpoint"].as_str()
        && !text.is_empty()
    {
        text.push_str(&format!("\nCheckpoint written to {checkpoint}."));
    }
    text
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};
    use shakmaty::Color;

    use super::{Pace, duration, long, progress, result, rough, short, status, won_by};

    #[test]
    fn counts_fit_five_characters() {
        let cases = [
            (0, "0"),
            (999, "999"),
            (1000, "1.0k"),
            (1749, "1.7k"),
            (16_049, "16.0k"),
            (99_949, "99.9k"),
            (99_950, "100k"),
            (181_400, "181k"),
            (999_499, "999k"),
            (999_500, "1.0M"),
            (29_800_000, "29.8M"),
            (1_073_741_823, "1.1G"),
        ];
        for (n, text) in cases {
            assert_eq!(short(n), text, "{n}");
        }
        assert_eq!(duration(40), "40 ms");
        assert_eq!(duration(2_450), "2.5 s");
        assert_eq!(duration(99_949), "99.9 s");
        assert_eq!(duration(165_400), "165 s");
        let cases = [
            (0, "1"),
            (7, "8"),
            (1_749, "2k"),
            (99_600, "100k"),
            (834_567, "800k"),
            (4_149_999, "4M"),
            (51_700_000, "50M"),
            (1_420_000_000, "1.5G"),
            (9_990_000_000, "10G"),
        ];
        for (n, text) in cases {
            assert_eq!(rough(n), text, "{n}");
        }
        let cases = [
            (0.2, "1 s"),
            (31.4, "30 s"),
            (58.0, "1 min"),
            (85.0, "1.5 min"),
            (700.0, "10 min"),
            (3_400.0, "1 h"),
            (18_000.0, "5 h"),
            (81_000.0, "1 day"),
            (250_000.0, "3 days"),
        ];
        for (seconds, text) in cases {
            assert_eq!(long(seconds), text, "{seconds}");
        }
    }

    /// The marks of a win lie between two doublings of the nodes as its
    /// chance does, and none past the horizon.
    #[test]
    fn finds_when_a_share_had_won() {
        let wins = [0.0, 0.2, 0.6, 0.7].map(|chance| json!(chance));
        let at = |share| won_by(share, &wins, 1000, 9000);
        assert_eq!(at(0.1), Some(1828));
        assert_eq!(at(0.2), Some(3000));
        assert_eq!(at(0.6), Some(7000));
        // The nodes double 3.3 times until the horizon.
        assert_eq!(at(0.7), Some(9000));
        assert_eq!(at(0.71), None);
    }

    /// One slow line hardly moves the average speed, a lasting change does.
    #[test]
    fn paces_by_the_lines_so_far() {
        let mut pace = Pace::default();
        assert!((pace.with(200.0) - 200.0).abs() < 1e-9);
        for _ in 0..98 {
            pace.with(200.0);
        }
        assert!((pace.with(100.0) - 198.0).abs() < 0.1);
        for _ in 0..200 {
            pace.with(100.0);
        }
        assert!(pace.with(100.0) < 112.0);
    }

    #[test]
    fn progress_keeps_the_peak_when_the_proof_number_falls() {
        let root = shakmaty::Chess::default();
        let record = json!({ "proof": 1_733, "peak": 17_246 });
        let (numbers, _) = progress(&record, &root, Color::White);
        assert_eq!(numbers, "pn 1.7k (peak 17.2k)");
    }

    /// A status line counts, gives the root's numbers and plays its line in
    /// SAN from the root, with the defences left after each attacker move;
    /// on a terminal it fits its width, whole plies only, padded to cover a
    /// longer line.
    #[test]
    fn shows_a_status_line() {
        let root =
            provari::position("r1b1kbnr/ppp1pppp/2n5/3q4/3P4/2N5/PPP2PPP/R1BQKBNR b KQkq - 1 4")
                .unwrap();
        let record = json!({
            "seconds": 88, "nodes": 16_012_345, "rate": 181_234, "proof": 16_012,
            "disproof": 321, "peak": 17_246,
            "line": ["d5a5", "c1d2", "a5b6", "c3d5"], "open": [30, 2, 38, 7],
        });
        let line = |record: &Value, width| status(record, &root, Color::White, width, 181_234.0);
        assert_eq!(
            line(&record, None),
            " 88 s  16.0M nodes   181k/s  pn 16.0k (peak 17.2k)  4... Qa5 5. Bd2 (38 left) Qb6 \
             6. Nd5"
        );
        let fitted = line(&record, Some(80));
        assert_eq!(fitted.len(), 79);
        assert_eq!(
            fitted.trim_end(),
            " 88 s  16.0M nodes   181k/s  pn 16.0k (peak 17.2k)  4... Qa5 5. Bd2 (38 left)"
        );
        assert_eq!(line(&record, Some(20)), " 88 s  16.0M nodes ");
        // What the search still needs comes first, then what has room.
        let mut told = record.clone();
        told["estimate"] = json!({
            "low": 834_567, "left": 19_300_000, "high": 97_100_000, "horizon": 9_983_987_655u64,
            "won": 0.98, "refuted": 0.01,
            "wins": [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.97, 0.98, 0.98, 0.98],
        });
        assert_eq!(
            line(&told, Some(80)).trim_end(),
            " 88 s  16.0M nodes   181k/s  15M-500M left, 1.5 min-50 min  4... Qa5"
        );
        assert!(line(&told, None).contains("pn 16.0k (peak 17.2k)  4... Qa5 5. Bd2 (38 left) Qb6"));
        // A win that isn't sure to come, one that takes luck, and one that is
        // less likely than a refutation.
        let mut says = |wins: [f64; 10], refuted: f64, words: &str| {
            told["estimate"]["wins"] = json!(wins);
            told["estimate"]["won"] = json!(wins[9]);
            told["estimate"]["refuted"] = json!(refuted);
            let line = line(&told, Some(80));
            assert!(line.contains(&format!("/s  {words}  ")), "{line}");
        };
        let likely = [0.1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.8, 0.8, 0.8, 0.8];
        says(likely, 0.0, "15M-10G+ left, 1.5 min-15 h+");
        let luck = [0.0, 0.1, 0.2, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3];
        says(luck, 0.2, "10G+ left, with luck 50M, 4 min");
        says(luck, 0.4, "10G+ left, maybe no win");
        says([0.02; 10], 0.0, "10G+ left, maybe no win");
        says([0.02; 10], 0.9, "likely refuted in 800k-100M, 5 s-8 min");
        // A line that turns illegal stops there.
        let wrong = json!({ "line": ["d5a5", "e1e8"], "open": [1, 1] });
        assert!(line(&wrong, None).ends_with("4... Qa5"));
    }

    /// Results read as sentences: a win with its longest line and its
    /// proof, a refutation, and a search cut short with its hardest line.
    #[test]
    /// Every game's results read the same, with its own words for a win
    /// and for a game over by its own rule.
    fn speaks_of_every_game() {
        let root: shakmaty::variant::ThreeCheck =
            provari::chess::parse_fen("4k3/8/8/8/8/8/8/R3K3 w - - 2+3 0 1").unwrap();
        let win = json!({
            "found": true, "mate": 2, "first_mate_ms": 0, "nodes": 11, "ms": 0,
            "line": ["a1a8", "e8d7", "a8a7"], "proof_moves": 0,
        });
        assert_eq!(
            result(&win, &root, Color::White, Some("w.pvr"), "3check"),
            "White wins in 2, found in 0 ms and 11 nodes.\n\
             Longest line: 1. Ra8+ Kd7 2. Ra7#\n\
             Proof written to w.pvr (0 moves)."
        );
        let over = json!({ "over": "variant_loss", "winner": "white" });
        assert_eq!(
            result(&over, &root, Color::White, None, "3check"),
            "The game is over: White has given its third check, and has won."
        );
    }

    #[test]
    fn says_what_a_search_found() {
        let root =
            provari::position("r1b1kb1r/pp1p1qp1/2n1p3/1B3P1p/3PP3/2P5/PP4PP/R2QK2R w KQkq - 0 1")
                .unwrap();
        let win = json!({
            "found": true, "mate": 8, "first_mate_ms": 41, "nodes": 1243, "ms": 50,
            "line": ["b5c6", "a7a6"], "proof_moves": 34,
        });
        assert_eq!(
            result(&win, &root, Color::White, Some("win.pvr"), "atomic"),
            "White mates in 8, found in 41 ms and 1.2k nodes.\n\
             Longest line: 1. Bxc6 a6\n\
             Proof written to win.pvr (34 moves)."
        );
        let shortened = json!({
            "found": true, "mate": 7, "first_mate": 8, "first_mate_ms": 41, "nodes": 4000,
            "ms": 120, "mate_ms": 97, "mate_nodes": 3304, "shortest": true,
        });
        assert_eq!(
            result(&shortened, &root, Color::White, None, "atomic"),
            "White mates in 7, shortened from 8, found in 97 ms and 3.3k nodes. \
             No shorter win exists."
        );
        let meanwhile = json!({
            "found": true, "mate": 7, "first_mate": 8, "mate_ms": 97, "mate_nodes": 3304,
            "shortening": true, "line": ["f5e6", "h8h6"],
        });
        assert_eq!(
            result(&meanwhile, &root, Color::White, None, "atomic"),
            "White mates in 7, shortened from 8, found in 97 ms and 3.3k nodes. \
             Looking for a shorter win.\n\
             Longest line: 1. fxe6 Rh6"
        );
        let at_once = json!({
            "found": true, "mate": 1, "first_mate_ms": 0, "nodes": 1, "ms": 0, "line": ["d1d7"],
        });
        let exposed = provari::position("4k3/3p4/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
        assert_eq!(
            result(&at_once, &exposed, Color::White, None, "atomic"),
            "White mates in 1, found in 0 ms and 1 node.\nLongest line: 1. Qxd7#"
        );
        let refuted =
            json!({ "found": false, "nodes": 2048, "ms": 1500, "most": 3, "refuted": true });
        assert_eq!(
            result(&refuted, &root, Color::Black, None, "atomic"),
            "Black has no win in at most 3 moves, settled in 1.5 s and 2.0k nodes."
        );
        let unproven = json!({
            "found": false, "nodes": 2_000_000, "ms": 12_000, "root": [16_012, 3_201],
            "line": ["b5c6", "a7a6", "d1b3"], "open": [24, 3, 31],
        });
        assert_eq!(
            result(&unproven, &root, Color::White, None, "atomic"),
            "No win found for White in 12.0 s and 2.0M nodes.\n\
             Hardest line: 1. Bxc6 (3 left) a6 2. Qb3\n\
             The root's numbers: pn 16.0k, dn 3.2k."
        );
        let mut told = unproven.clone();
        let mut says = |wins: &[f64], refuted: f64, words: &str| {
            told["estimate"] = json!({
                "low": 834_567, "left": 19_300_000, "high": 97_100_000, "horizon": 9_998_000_000u64,
                "won": wins.last(), "refuted": refuted, "wins": wins,
            });
            let said = result(&told, &root, Color::White, None, "atomic");
            assert_eq!(said.split_once("dn 3.2k.\n").unwrap().1, words);
        };
        let sure = [
            0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.96, 0.97, 0.98, 0.99, 0.99, 0.99, 0.99,
        ];
        says(
            &sure,
            0.0,
            "Likely still needs 2M-60M nodes, 10 s-6 min. \
             Half of such searches had won after 15M more, 1.5 min.\n\
             Chance of a win within 10G nodes more: 99%.",
        );
        says(
            &sure.map(|chance| chance * 0.8),
            0.02,
            "Likely still needs 2M-over 10G nodes, 15 s-over 15 h. \
             Half of such searches had won after 20M more, 2 min.\n\
             Chance of a win within 10G nodes more: 79%, of a refutation: 2%.",
        );
        says(
            &sure.map(|chance| chance * 0.2),
            0.0,
            "Likely still needs over 10G nodes, over 15 h, or with luck 15M, 1.5 min.\n\
             Chance of a win within 10G nodes more: 20%.",
        );
        says(
            &[0.002; 13],
            0.3,
            "Likely still needs over 10G nodes, over 15 h, if it can be won.\n\
             Chance of a win within 10G nodes more: under 1%, of a refutation: 30%.",
        );
        says(
            &[0.002; 13],
            0.98,
            "Likely refuted after 800k-100M nodes more, 5 s-10 min. \
             Half of such searches had ended after 20M more, 2 min.\n\
             Chance of a win within 10G nodes more: under 1%, of a refutation: 98%.",
        );
        let over = json!({ "found": false, "over": "variant_loss", "winner": "white" });
        let exploded =
            provari::position("rnbq1bnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQ - 0 1").unwrap();
        assert_eq!(
            result(&over, &exploded, Color::Black, None, "atomic"),
            "The game is over: Black's king has exploded, and White has won."
        );
        let paused = json!({
            "found": false, "paused": true, "nodes": 2_000_000, "ms": 12_000,
            "root": [16_012, 3_201], "checkpoint": "run.ckpt",
        });
        assert_eq!(
            result(&paused, &root, Color::White, None, "atomic"),
            "Paused search for White after 12.0 s and 2.0M nodes.\n\
             The root's numbers: pn 16.0k, dn 3.2k.\n\
             Checkpoint written to run.ckpt."
        );
    }
}
