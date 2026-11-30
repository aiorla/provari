//! `--variant chess`, `3check` and `crazyhouse`: provari's commands for
//! standard chess and for the variants on its board, the attacker's forced
//! wins (`provari::chess`), each guided by varifish's network for the game
//! where `--network` names one. `--variant antichess-layer` is Antichess on the
//! same board, for either side and with or without a limit, with its network
//! (`--network`) and its tables (`--tablebases`, `--tablebase-memory`):
//! the search that `--variant antichess` (`cli_antichess`) runs for White's
//! wins, with its own proof format and `serve`. `--variant atomic-layer` is
//! Atomic on that search and under these commands, with none of what Atomic's
//! own search adds (`--variant atomic`, the program's default).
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

use provari::chess::{Networks, Rules};
use provari::dfpn::Dfpn;
use provari::nnue::{Network, WHOLE};
use provari::variant::{
    AntichessLayer, AtomicLayer, Chess, Chess960, Crazyhouse, Guided, ThreeCheck,
};

use super::{Commanded, Options};

/// `--variant`'s name for Antichess under the commands the games on chess's
/// board share, while `antichess` names the commands Antichess has of its own.
pub const ANTICHESS: &str = "antichess-layer";

/// `--variant`'s name for Atomic under those commands, on the search the
/// games share and with none of what Atomic's own adds to it, while `atomic`
/// is Atomic's own search and commands.
pub const ATOMIC: &str = "atomic-layer";

/// `--variant`'s names for the variants under the commands they share.
pub const VARIANTS: [&str; 6] = [
    Chess::NAME,
    Chess960::NAME,
    ThreeCheck::NAME,
    Crazyhouse::NAME,
    ANTICHESS,
    ATOMIC,
];

/// A game whose search is given nothing beyond its rules opens nothing.
macro_rules! unaided {
    ($($game:ty),*) => {$(
        impl Commanded for $game {
            type Inputs = ();

            fn open(_: &Options) -> Result<(), String> {
                Ok(())
            }
        }
    )*};
}

unaided!(AtomicLayer);

// Standard chess, Three-check and Crazyhouse without a network: each game's
// plain search, which compiles with nothing of the guide's.
unaided!(Chess, Chess960, ThreeCheck, Crazyhouse);

/// Standard chess, Three-check and Crazyhouse are each guided by varifish's
/// network for the game, read whole, where `--network FILE` names one: a
/// position's evaluation scales its moves' starting numbers, as Atomic's
/// does. A search with one is `Guided` of the game, a search of its own.
impl<G: Networks> Commanded for Guided<G> {
    type Inputs = Network<G::Kind, WHOLE>;
    const NETWORKED: bool = true;

    fn open(options: &Options) -> Result<Self::Inputs, String> {
        let path = options
            .network
            .as_deref()
            .ok_or("a guided search needs --network")?;
        Network::load(path)
    }

    fn equip<'a>(search: &mut Dfpn<'a, Self>, network: &'a Self::Inputs) {
        search.aid().set_network(network);
    }
}

/// Antichess on the layer is guided by varifish's network for the game
/// (`--network FILE`; in a program with the `antichess` feature
/// Fairy-Stockfish's too) and settles positions of four pieces or fewer
/// from tolius's tables (`--tablebases DIR`, the whole set, with
/// `--tablebase-memory MB` of them kept, in a program with the
/// `antichess-tablebases` feature), as `--variant antichess` is.
mod antichess {
    use serde_json::{Value, json};

    use provari::antichess::aid::Guide as Network;
    use provari::antichess::tablebases::{Tablebases, WHOLE_SET};
    use provari::chess::Rules;
    use provari::dfpn::Dfpn;
    use provari::variant::AntichessLayer;

    use super::{Commanded, Options};

    impl Commanded for AntichessLayer {
        type Inputs = (Option<Network>, Option<Tablebases>);
        const AIDED: bool = true;

        fn open(options: &Options) -> Result<Self::Inputs, String> {
            let network = options.network.as_deref().map(Network::load).transpose()?;
            let tables = match &options.tablebases {
                Some(dir) => {
                    // A set opens once for the process.
                    let tables = Tablebases::open(dir)?;
                    if tables.count < WHOLE_SET {
                        return Err(format!(
                            "{} holds {} of the {WHOLE_SET} tablebases",
                            dir.display(),
                            tables.count
                        ));
                    }
                    if let Some(mb) = options.tablebase_memory {
                        tables.keep(mb.saturating_mul(1 << 20));
                    }
                    Some(tables)
                }
                None if options.tablebase_memory.is_some() => {
                    return Err("--tablebase-memory needs --tablebases".into());
                }
                None => None,
            };
            Ok((network, tables))
        }

        fn equip<'a>(search: &mut Dfpn<'a, Self>, (network, tables): &'a Self::Inputs) {
            if let Some(network) = network {
                search.aid().set_network(network);
            }
            if let Some(tables) = *tables {
                search.aid().set_tablebases(tables);
            }
        }

        /// With tables, the positions they settled for the search and the
        /// megabytes of them the process keeps, over its searches so far.
        fn told(search: &Dfpn<'_, Self>, result: &mut Value) {
            result["variant"] = json!(Self::NAME);
            let aid = search.aid_kept();
            if let Some(tables) = aid.tablebases() {
                result["tablebase_hits"] = json!(aid.hits);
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
            ANTICHESS => AntichessLayer::NAME.to_owned(),
            ATOMIC => AtomicLayer::NAME.to_owned(),
            _ => arg.clone(),
        })
        .collect();
    provari::chess::check::run(&args)
}
