//! `--variant chess`, `chess960`, `3check`, `crazyhouse` and `antichess`:
//! provari's commands for standard chess and for the variants on its board,
//! the attacker's forced wins (`provari::chess`), each guided by varifish's
//! network for the game where `--network` names one, and with `--tablebases`
//! (and `--tablebase-memory` for tolius's tables) where the game has them.
//! `--variant atomic-layer` is Atomic on that search and under these commands,
//! with none of what Atomic's own search adds (`--variant atomic`, the
//! program's default).
//!
//! The commands are every game's (`Commanded`, in `main`), with what the
//! games share left as it is there: `prove FEN` searches one position and
//! prints its result as a line of JSON; `bench POSITIONS.jsonl --out
//! RESULTS.jsonl` searches each position of a JSON-lines file (its `id`,
//! `fen` and optional `attacker` and `most`), `--workers` at a time, and
//! appends a result line for each, skipping ids already there. The budgets
//! and the results are Atomic's: `--seconds S` and `--nodes N`, whichever
//! comes first, 10 s with neither; `--most N` accepts only mates in at most N
//! attacker moves; `--attacker white|black` searches for that side's mate,
//! whoever is to move; `--memory MB` is each search's memory, its table and
//! its proofs, by default sized for its budget; `--threads N` searches each
//! position with N threads that share that memory; `--shorten` looks for
//! shorter mates after the first, within the same budget. Each search starts
//! from nothing, with memory of its own. `--proofs PATH` writes proofs in
//! chess's format (`chess::format`): a file for `prove`, a folder for
//! `bench`, one `ID.pvr` a position. `check PROOF...` checks proofs of the
//! variant named with none of the prover's code (`chess::check`).

use std::path::Path;

use shakmaty::Color;

use provari::chess::{Networks, Rules};
use provari::dfpn::Dfpn;
use provari::lines::{self, Verdicts};
use provari::nnue::{Evaluated, Network, WHOLE};
use provari::tablebase::Syzygy;
use provari::variant::{AtomicLayer, Chess, Chess960, Crazyhouse, ThreeCheck};

use super::{Commanded, Options, Written};

/// `--variant`'s name for Atomic under the commands the games on chess's
/// board share, on the search they share and with none of what Atomic's own
/// adds to it, while `atomic` is Atomic's own search and commands.
pub const ATOMIC: &str = "atomic-layer";

impl Commanded for AtomicLayer {
    type Inputs = ();

    fn open(_: &Options) -> Result<(), String> {
        Ok(())
    }
}

/// Standard chess and Chess960 (sharing chess's network and Syzygy tables).
macro_rules! chess_tabled {
    ($($game:ty),*) => {$(
        impl Commanded for $game {
            type Inputs = (
                Option<Network<<<Self as Networks>::Kind as Evaluated>::Net, WHOLE>>,
                Option<Syzygy<shakmaty::Chess>>,
            );
            const NETWORKED: bool = true;
            const TABLEBASES: bool = true;

            fn open(options: &Options) -> Result<Self::Inputs, String> {
                let network = options.network.as_deref().map(Network::load).transpose()?;
                let tables = options
                    .tablebases
                    .as_deref()
                    .map(|dir| {
                        Syzygy::<shakmaty::Chess>::open(dir).map_err(|e| format!("tablebases: {e}"))
                    })
                    .transpose()?;
                Ok((network, tables))
            }

            fn equip<'a>(search: &mut Dfpn<'a, Self>, (network, tables): &'a Self::Inputs) {
                if let Some(network) = network {
                    search.aid().set_network(network);
                }
                if let Some(tables) = tables {
                    search.aid().set_tablebase(tables);
                }
            }

            fn write(
                search: &Dfpn<'_, Self>,
                (_, tables): &Self::Inputs,
                root: &Self::Pos,
                _attacker: Color,
                moves: u32,
                path: Option<&Path>,
                longest: bool,
                _threads: usize,
            ) -> Result<Written, String> {
                let active = tables.as_ref().filter(|_| search.tablebase_wins());
                let decides = |pos: &Self::Pos| active?.verdict(pos);
                let tb_leaves: Option<provari::chess::format::Tables<'_, Self::Pos>> =
                    active.is_some().then_some(&decides);
                let proof =
                    provari::chess::format::from_search_with_tables(search, root, moves, tb_leaves)?;
                if let Some(path) = path {
                    provari::chess::format::save(path, &proof.bytes)?;
                }
                let longest = match longest {
                    true => {
                        let (_, mut read) = lines::open::<Self::Pos>(&proof.bytes, &active)?;
                        Some(read.longest_line(root, &active)?)
                    }
                    false => None,
                };
                Ok(Written {
                    length: proof.header.moves,
                    count: proof.header.positions as usize,
                    tablebases: proof.header.tablebases > 0,
                    longest,
                    bytes: proof.bytes,
                })
            }

            fn verdict((_, tables): &Self::Inputs, pos: &Self::Pos) -> Option<bool> {
                Verdicts::verdict(&tables.as_ref(), pos)
            }

            fn tablebase_move((_, tables): &Self::Inputs, pos: &Self::Pos) -> Option<shakmaty::Move> {
                tables.as_ref()?.best_winning_move(pos)
            }

            fn tablebase_pieces((_, tables): &Self::Inputs) -> u32 {
                tables.as_ref().map_or(0, Syzygy::proof_pieces)
            }

            fn tablebase_wdl_sha256((_, tables): &Self::Inputs) -> Result<String, String> {
                tables
                    .as_ref()
                    .map_or_else(|| Ok(String::new()), Syzygy::wdl_fingerprint)
            }
        }
    )*};
}

/// Three-check and Crazyhouse: optionally guided by varifish's network, with no
/// endgame tablebases.
macro_rules! networked {
    ($($game:ty),*) => {$(
        impl Commanded for $game {
            type Inputs = Option<Network<<<Self as Networks>::Kind as Evaluated>::Net, WHOLE>>;
            const NETWORKED: bool = true;

            fn open(options: &Options) -> Result<Self::Inputs, String> {
                options.network.as_deref().map(Network::load).transpose()
            }

            fn equip<'a>(search: &mut Dfpn<'a, Self>, network: &'a Self::Inputs) {
                if let Some(network) = network {
                    search.aid().set_network(network);
                }
            }
        }
    )*};
}

chess_tabled!(Chess, Chess960);
networked!(ThreeCheck, Crazyhouse);

/// Antichess is guided by varifish's network for the game (`--network FILE`;
/// in a program with the `antichess` feature Fairy-Stockfish's too), settles
/// positions of four pieces or fewer from tolius's depth-to-win tables (in a
/// program with the `antichess-tablebases` feature, with
/// `--tablebase-memory MB`), and probes Lichess's Syzygy WDL/DTZ tables
/// (`.gtbw`/`.stbw`, `.gtbz`/`.stbz`), passed via `--tablebases DIR[:DIR]`.
pub mod antichess {
    use std::path::{Path, PathBuf};

    use serde_json::{Value, json};
    use shakmaty::Color;

    use provari::antichess::aid::Guide as Network;
    use provari::antichess::syzygy::{Syzygy, dir_has_files};
    use provari::antichess::tablebases::{Tablebases, WHOLE_SET};
    use provari::chess::Rules;
    use provari::dfpn::Dfpn;
    use provari::lines;
    use provari::variant::Antichess;

    use super::{Commanded, Options, Written};

    /// The command owns its Syzygy tables so UCI can release their caches
    /// when the configured path or the cached game changes.
    #[derive(Default)]
    pub struct Opened {
        pub dtw: Option<Tablebases>,
        pub syzygy: Option<Syzygy>,
    }

    /// Opens Antichess's depth-to-win and/or Syzygy tables from a
    /// `PATH`-separated list of directories.
    pub fn open_tablebases(options: &Options) -> Result<Opened, String> {
        let Some(spec) = &options.tablebases else {
            if options.tablebase_memory.is_some() {
                return Err("--tablebase-memory needs --tablebases".into());
            }
            return Ok(Opened::default());
        };
        let mut dtw: Option<Tablebases> = None;
        let mut syzygy_dirs: Vec<PathBuf> = Vec::new();
        for dir in std::env::split_paths(spec) {
            if dir.as_os_str().is_empty() {
                continue;
            }
            let has_syzygy = dir_has_files(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            if has_syzygy {
                syzygy_dirs.push(dir);
            } else {
                if dtw.is_some() {
                    return Err(format!(
                        "{}: second Antichess depth-to-win tablebase directory",
                        dir.display()
                    ));
                }
                let tables = Tablebases::open(&dir)?;
                if tables.count < WHOLE_SET {
                    return Err(format!(
                        "{} holds {} of the {WHOLE_SET} tablebases",
                        dir.display(),
                        tables.count
                    ));
                }
                dtw = Some(tables);
            }
        }
        if dtw.is_none() && syzygy_dirs.is_empty() {
            return Err(format!("{}: no tablebase directories", spec.display()));
        }
        if let Some(mb) = options.tablebase_memory {
            let Some(tables) = dtw else {
                return Err("--tablebase-memory needs tolius's depth-to-win tablebases".into());
            };
            tables.keep(mb.saturating_mul(1 << 20));
        }
        let syzygy = if syzygy_dirs.is_empty() {
            None
        } else {
            Some(Syzygy::open_dirs(&syzygy_dirs)?)
        };
        Ok(Opened { dtw, syzygy })
    }

    impl Commanded for Antichess {
        type Inputs = (Option<Network>, Opened);
        const AIDED: bool = true;

        fn open(options: &Options) -> Result<Self::Inputs, String> {
            let network = options.network.as_deref().map(Network::load).transpose()?;
            let tables = open_tablebases(options)?;
            Ok((network, tables))
        }

        fn equip<'a>(search: &mut Dfpn<'a, Self>, (network, tables): &'a Self::Inputs) {
            if let Some(network) = network {
                search.aid().set_network(network);
            }
            if let Some(dtw) = tables.dtw {
                search.aid().set_tablebases(dtw);
            }
            if let Some(syzygy) = &tables.syzygy {
                search.aid().set_syzygy(syzygy);
            }
        }

        fn write(
            search: &Dfpn<'_, Self>,
            (_, tables): &Self::Inputs,
            root: &Self::Pos,
            _attacker: Color,
            moves: u32,
            path: Option<&Path>,
            longest: bool,
            _threads: usize,
        ) -> Result<Written, String> {
            let active = tables.syzygy.as_ref().filter(|_| search.tablebase_wins());
            let decides = |pos: &provari::chess::position::Position<
                provari::chess::position::Anti,
            >| { active?.proof_verdict_pos(pos) };
            let tb_leaves: Option<provari::chess::format::AntiTables<'_>> =
                active.is_some().then_some(&decides);
            let proof =
                provari::chess::format::from_search_antichess(search, root, moves, tb_leaves)?;
            if let Some(path) = path {
                provari::chess::format::save(path, &proof.bytes)?;
            }
            let longest = match longest {
                true => {
                    let (_, mut read) = lines::open::<Self::Pos>(&proof.bytes, &active)?;
                    Some(read.longest_line(root, &active)?)
                }
                false => None,
            };
            Ok(Written {
                length: proof.header.moves,
                count: proof.header.positions as usize,
                tablebases: proof.header.tablebases > 0,
                longest,
                bytes: proof.bytes,
            })
        }

        fn verdict((_, tables): &Self::Inputs, pos: &Self::Pos) -> Option<bool> {
            tables.syzygy.as_ref()?.proof_verdict(pos)
        }

        fn tablebase_move((_, tables): &Self::Inputs, pos: &Self::Pos) -> Option<shakmaty::Move> {
            tables.syzygy.as_ref()?.best_winning_move(pos)
        }

        fn tablebase_pieces((_, tables): &Self::Inputs) -> u32 {
            tables.syzygy.as_ref().map_or(0, Syzygy::proof_pieces)
        }

        fn tablebase_wdl_sha256((_, tables): &Self::Inputs) -> Result<String, String> {
            tables
                .syzygy
                .as_ref()
                .map_or_else(|| Ok(String::new()), Syzygy::wdl_fingerprint)
        }

        fn antichess_dtw((_, tables): &Self::Inputs) -> bool {
            tables.dtw.is_some()
        }

        /// With tables, the positions they settled for the search and the
        /// megabytes of them the process keeps, over its searches so far.
        fn told(search: &Dfpn<'_, Self>, result: &mut Value) {
            result["variant"] = json!(Self::NAME);
            let aid = search.aid_kept();
            if aid.tablebases().is_some() || aid.syzygy().is_some() {
                result["tablebase_hits"] = json!(aid.hits);
            }
            if let Some(tables) = aid.tablebases() {
                result["tablebase_memory_mb"] = json!(tables.kept() >> 20);
            }
        }
    }
}

/// `provari check PROOF...`: checks each proof with the checker that shares
/// no code with the prover, and returns whether every one is valid, and of
/// the variant `--variant` names, if it names one.
pub fn check(args: &[String]) -> Result<bool, String> {
    // A proof names its game, not the option that chose its search.
    let args: Vec<String> = args
        .iter()
        .map(|arg| match arg.as_str() {
            ATOMIC => AtomicLayer::NAME.to_owned(),
            _ => arg.clone(),
        })
        .collect();
    provari::chess::check::run(&args)
}
