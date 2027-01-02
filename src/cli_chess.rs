//! `--variant chess`, `chess960`, `3check`, `crazyhouse` and `antichess`:
//! provari's commands for standard chess and for the variants on its board,
//! the attacker's forced wins (`provari::chess`), guided by the game's
//! network and, in chess, its proof model, and with `--tablebases`
//! where the game has them.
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

use provari::chess::format::Decides;
use provari::chess::{Networks, Rules};
use provari::dfpn::Dfpn;
use provari::lines::Verdicts;
use provari::model::ProofModel;
use provari::nnue::{Evaluated, Network};
use provari::tablebase::Syzygy;
use provari::variant::{AtomicLayer, Chess, Chess960, Crazyhouse, ThreeCheck};

use super::{Commanded, Options};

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

/// Standard chess and Chess960 share the network, proof model and Syzygy tables.
macro_rules! chess_tabled {
    ($($game:ty),*) => {$(
        impl Commanded for $game {
            type Inputs = (
                Option<Network<<<Self as Networks>::Kind as Evaluated>::Net>>,
                Option<Syzygy<shakmaty::Chess>>,
                Option<ProofModel>,
            );
            const NETWORKED: bool = true;
            const MODEL: Option<&'static str> = Some("chess-model");
            const TABLEBASES: bool = true;

            fn open(options: &Options) -> Result<Self::Inputs, String> {
                let (network, model) = if let Some(path) = &options.model {
                    let net = options.network.as_deref().ok_or("a chess model needs --network")?;
                    let bytes = std::fs::read(net).map_err(|e| format!("{}: {e}", net.display()))?;
                    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
                    let model = ProofModel::from_text(&text, Some(&bytes))?;
                    (Some(Network::from_bytes(&bytes)?), Some(model))
                } else {
                    (options.network.as_deref().map(Network::load).transpose()?, None)
                };
                let tables = options
                    .tablebases
                    .as_deref()
                    .map(|dir| {
                        Syzygy::<shakmaty::Chess>::open(dir).map_err(|e| format!("tablebases: {e}"))
                    })
                    .transpose()?;
                Ok((network, tables, model))
            }

            fn equip<'a>(search: &mut Dfpn<'a, Self>, (network, tables, model): &'a Self::Inputs) {
                if let Some(network) = network {
                    search.aid().set_guide(network, model.as_ref());
                }
                if let Some(tables) = tables {
                    search.aid().set_tablebase(tables);
                }
            }

            fn verdicts((_, tables, _): &Self::Inputs) -> Option<Box<Decides<'_, Self::Kind>>> {
                let tables = tables.as_ref()?;
                Some(Box::new(|pos| tables.decides(pos)))
            }

            fn verdict((_, tables, _): &Self::Inputs, pos: &Self::Pos) -> Option<bool> {
                Verdicts::verdict(&tables.as_ref(), pos)
            }

            fn tablebase_move((_, tables, _): &Self::Inputs, pos: &Self::Pos) -> Option<shakmaty::Move> {
                tables.as_ref()?.best_winning_move(pos)
            }

            fn tablebase_pieces((_, tables, _): &Self::Inputs) -> u32 {
                tables.as_ref().map_or(0, Syzygy::proof_pieces)
            }

            fn tablebase_wdl_sha256((_, tables, _): &Self::Inputs) -> Result<String, String> {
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
            type Inputs = Option<Network<<<Self as Networks>::Kind as Evaluated>::Net>>;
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

/// Antichess uses varifish's network for the game (`--network FILE`), settles
/// positions from varibases' tables of distances to a win (`.dtw.vbt`), and
/// probes Lichess's Syzygy WDL/DTZ tables (`.gtbw`/`.stbw`, `.gtbz`/`.stbz`),
/// both passed via `--tablebases DIR[:DIR]`.
pub mod antichess {
    use serde_json::{Value, json};

    use provari::antichess::aid::Guide as Network;
    use provari::antichess::syzygy::Syzygy;
    use provari::chess::Rules;
    use provari::chess::format::Decides;
    use provari::chess::position::Anti;
    use provari::dfpn::Dfpn;
    use provari::variant::Antichess;

    use super::{Commanded, Options};
    use crate::cli_tables;

    pub type Opened = cli_tables::Opened<Anti>;

    impl Commanded for Antichess {
        type Inputs = (Option<Network>, Opened);
        const AIDED: bool = true;

        fn open(options: &Options) -> Result<Self::Inputs, String> {
            let network = options.network.as_deref().map(Network::load).transpose()?;
            let tables = Opened::open(options.tablebases.as_deref())?;
            Ok((network, tables))
        }

        fn equip<'a>(search: &mut Dfpn<'a, Self>, (network, tables): &'a Self::Inputs) {
            if let Some(network) = network {
                search.aid().set_network(network);
            }
            if let Some(distances) = tables.distances {
                search.aid().set_tablebases(distances);
            }
            if let Some(syzygy) = &tables.syzygy {
                search.aid().set_syzygy(syzygy);
            }
        }

        fn verdicts((_, tables): &Self::Inputs) -> Option<Box<Decides<'_, Anti>>> {
            let syzygy = tables.syzygy.as_ref()?;
            Some(Box::new(|pos| syzygy.proof_verdict_pos(pos)))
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

        fn distance_tables((_, tables): &Self::Inputs) -> Vec<String> {
            tables.names()
        }

        /// With tables, the positions they settled for the search.
        fn told(search: &Dfpn<'_, Self>, result: &mut Value) {
            result["variant"] = json!(Self::NAME);
            let aid = search.aid_kept();
            if aid.has_tables() {
                result["tablebase_hits"] = json!(aid.hits);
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
