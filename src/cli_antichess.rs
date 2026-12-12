//! Antichess's own commands (`--features antichess`): `serve` and
//! `unpack-tables` under `--variant antichess` (`provari::antichess`).
//!
//! `serve` keeps one search's memory (`--memory MB`, 256 by default; `--table
//! MB` is the table, a quarter by default, and the rest the proofs) and
//! answers each JSON line of its standard input with one on its standard
//! output, so that a driver can choose each position as the last ones come
//! back: a line has `id`, `fen` and optional `most` (100 by default), and may
//! give `nodes` and `seconds` for its budget and `proof` for the file of its
//! proof. Each search forgets what earlier searches learned unless `--share`
//! keeps it until the proofs fill half their room. `--threads N` searches each
//! position with N threads sharing that memory. `--network FILE` guides the
//! search by varifish's Antichess network or Fairy-Stockfish's, and
//! `--tablebases DIR[:DIR]` opens tolius's `.an0` tables (`--tablebase-memory
//! MB`, 2048 by default) and/or Lichess's Antichess Syzygy WDL/DTZ tables.
//! `unpack-tables PACKED PLAIN` writes the tables of `PACKED` unpacked into
//! the new folder `PLAIN`, which `--tablebases` then reads in place.

use std::io::{BufRead, Write};
use std::path::Path;
use std::time::Instant;

use serde_json::{Value, json};

use provari::STACK;
use provari::antichess::aid::Guide as Network;
use provari::antichess::search::{
    DEFAULT_MEMORY_MB, DEFAULT_MOST, Dfpn, limits, most, root, search_next,
};
use provari::antichess::tablebases::{self, Tablebases};

use super::Options;
use super::cli_chess::antichess::Opened;

/// What a search takes from the options, once for the whole run.
struct Inputs {
    network: Option<&'static Network>,
    tablebases: Opened,
    tablebase_wins: bool,
    tablebase_playout: Option<u32>,
    /// The table's and the proofs' MB.
    memory: (usize, usize),
    seed: u64,
}

impl Inputs {
    fn open(options: &Options) -> Result<Inputs, String> {
        refuse_atomic_options(options)?;
        let network = match &options.network {
            // Loaded once, for the whole process.
            Some(path) => Some(&*Box::leak(Box::new(Network::load(path)?))),
            None => None,
        };
        let tablebases = super::cli_chess::antichess::open_tablebases(options)?;
        let total = options.memory.unwrap_or(DEFAULT_MEMORY_MB);
        let table = options.table.unwrap_or(total / 4);
        if table == 0 || table >= total {
            return Err(format!(
                "--table {table} needs at least 1 MB, and to leave part of --memory {total} \
                 for proofs"
            ));
        }
        Ok(Inputs {
            network,
            tablebases,
            tablebase_wins: options.tablebase_wins,
            tablebase_playout: options.tablebase_playout,
            memory: (table, total - table),
            seed: options.seed,
        })
    }

    /// A worker's search.
    fn dfpn(self, threads: usize) -> Dfpn {
        let (table, proofs) = self.memory;
        let mut dfpn = Dfpn::with_threads(table, proofs, threads);
        if let Some(network) = self.network {
            dfpn.set_network(network);
        }
        if let Some(tables) = self.tablebases.dtw {
            dfpn.set_tablebases(tables);
        }
        if let Some(syzygy) = self.tablebases.syzygy {
            // Only `serve` keeps one search for the entire process.
            dfpn.set_syzygy(Box::leak(Box::new(syzygy)));
        }
        dfpn.set_tablebase_wins(self.tablebase_wins);
        dfpn.set_tablebase_playout(self.tablebase_playout);
        dfpn.set_seed(self.seed);
        dfpn
    }

    fn total_mb(&self) -> usize {
        self.memory.0 + self.memory.1
    }
}

/// Refuses the options that only Atomic's search reads, rather than ignore
/// them.
fn refuse_atomic_options(options: &Options) -> Result<(), String> {
    let given = [
        ("--attacker", options.attacker.is_some()),
        ("--model", options.model.is_some()),
        ("--guide", options.guide.is_some()),
        ("--objective", options.objective.is_some()),
        ("--shorten", options.shorten),
        ("--progress", options.progress.is_some()),
        ("--drop-mates-at", options.drop_mates_at.is_some()),
        ("--pgn", options.pgn.is_some()),
        ("--until", options.until.is_some()),
    ];
    match given.iter().find(|(_, given)| *given) {
        Some((name, _)) => Err(format!("{name} is for Atomic, not --variant antichess")),
        None => Ok(()),
    }
}

/// A position's bound on White's moves: its own, else `--most`'s, else 100.
fn bound(own: &Value, options: &Options) -> Result<u32, String> {
    match own {
        Value::Null => most(options.most.unwrap_or(DEFAULT_MOST)),
        raw => raw
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| format!("most {raw} is not a number of moves"))
            .and_then(most),
    }
}

/// `provari serve --variant antichess`: answers each line of the standard
/// input (see the module's notes) until it ends.
pub fn serve(free: &[String], options: &Options) -> Result<(), String> {
    if !free.is_empty() || options.workers > 1 || options.out.is_some() || options.proofs.is_some()
    {
        return Err("serve takes its positions and files from its input".into());
    }
    let inputs = Inputs::open(options)?;
    options.check_memory_mb(inputs.total_mb(), 1)?;
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(STACK)
            .spawn_scoped(scope, || -> Result<(), String> {
                let mut dfpn = inputs.dfpn(options.threads);
                let mut out = std::io::stdout().lock();
                for line in std::io::stdin().lock().lines() {
                    let line = line.map_err(|error| format!("cannot read a request: {error}"))?;
                    if line.trim().is_empty() {
                        continue;
                    }
                    let answer = serde_json::from_str::<Value>(&line)
                        .map_err(|error| format!("not a request: {error}"))
                        .and_then(|request| answer(&mut dfpn, &request, options))
                        .unwrap_or_else(|error| json!({ "error": error }));
                    writeln!(out, "{answer}")
                        .and_then(|()| out.flush())
                        .map_err(|error| format!("cannot answer: {error}"))?;
                }
                Ok(())
            })
            .expect("cannot start the search")
            .join()
            .expect("the search failed")
    })
}

/// What `serve` answers to one request.
fn answer(dfpn: &mut Dfpn, request: &Value, options: &Options) -> Result<Value, String> {
    let id = request["id"].as_str().ok_or("a search needs an id")?;
    let fen = request["fen"].as_str().ok_or("a search needs a fen")?;
    let pos = root(fen)?;
    let most = bound(&request["most"], options)?;
    let nodes = match &request["nodes"] {
        Value::Null => options.nodes,
        raw => Some(
            raw.as_u64()
                .ok_or_else(|| format!("nodes {raw} is not a number of nodes"))?,
        ),
    };
    let seconds = match &request["seconds"] {
        Value::Null => options.seconds,
        raw => Some(
            raw.as_f64()
                .filter(|seconds| *seconds >= 0.0)
                .ok_or_else(|| format!("seconds {raw} is not a number of seconds"))?,
        ),
    };
    let (mut result, proof) =
        search_next(dfpn, &pos, most, options.share, || limits(nodes, seconds));
    result["id"] = json!(id);
    if let (Some(path), Some(proof)) = (request["proof"].as_str(), &proof) {
        provari::chess::format::save(Path::new(path), &proof.bytes)?;
        result["proof"] = json!(path);
    }
    Ok(result)
}

/// `provari unpack-tables --variant antichess PACKED PLAIN`: unpacks the
/// tables of `PACKED` into `PLAIN`, then opens them there, so that the reader
/// has taken every one.
pub fn unpack_tables(free: &[String]) -> Result<(), String> {
    let [packed, plain] = free else {
        return Err("usage: provari unpack-tables --variant antichess PACKED PLAIN".into());
    };
    let (packed, plain) = (Path::new(packed), Path::new(plain));
    let started = Instant::now();
    let unpacked = tablebases::unpack(packed, plain)?;
    let tables = Tablebases::open(plain)?;
    if tables.count != unpacked.tables {
        return Err(format!(
            "{} holds {} tables, not the {} unpacked",
            plain.display(),
            tables.count,
            unpacked.tables
        ));
    }
    println!(
        "{}",
        json!({
            "tables": unpacked.tables,
            "bytes": unpacked.bytes,
            "ms": started.elapsed().as_millis() as u64,
        })
    );
    Ok(())
}
