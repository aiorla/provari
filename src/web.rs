//! The browser build's entry points, for WebAssembly: plain exported
//! functions that a page's worker calls, with bytes passed through this
//! module's memory (`alloc` for the page to write into; replies packed as
//! the pointer in the low 32 bits and the length in the high ones, for the
//! page to read and `release`), JSON requests and replies, and the page's
//! clock and handlers imported (`provari.now_ms`; `provari.progress` for a
//! search's progress lines, `provari.found` for shorter wins while it
//! shortens).
//!
//! One build proves every game, each named as `--variant` names it
//! (`atomic`, `chess`, `chess960`, `3check`, `crazyhouse`, `antichess`), in
//! a request's `variant`, Atomic's by default. A worker loads what its game
//! needs once: for Atomic the network, the model and the tables to prove
//! positions, and the tables alone to show positions, open proofs and check
//! them; for chess and Chess960 the network that they share and its model;
//! for Three-check, Crazyhouse and Antichess varifish's network for the game.
//! They guide the search once loaded, as `--network` and `--model` do. A search's other
//! threads each run in a worker of their own on this module's memory, which
//! the page's worker starts before the search spawns them (`web/worker.js`).
//! That worker is busy until the search ends, so a page that browses while
//! it proves runs two, and stops a search through that worker's clock: the
//! search ends, as at its deadline, once the flag at `stop_flag` is set,
//! which the worker sets as the page asks it to when the search looks at the
//! clock. A proof's bytes stay here after `prove` until `take_proof` fetches
//! them.

use std::cell::RefCell;
use std::collections::TryReserveError;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use serde_json::{Value, json};
use shakmaty::variant::{Antichess, Atomic, Crazyhouse, ThreeCheck};
use shakmaty::{Chess, Color, Position};

use crate::chess::format::{Header, Proved};
use crate::chess::search::over;
use crate::chess::{Game, Networks, Rules, check, listed, move_to_uci};
use crate::clock::Instant;
use crate::dfpn::{self, Dfpn, Guide};
use crate::lines::{self, Verdicts};
use crate::model::{Model, ProofModel};
use crate::nnue::{Evaluated, Network};
use crate::tablebase::{Memory, Tablebase, Verdict};
use crate::variant;
use crate::{format, position};

#[link(wasm_import_module = "provari")]
unsafe extern "C" {
    /// Hands the page a progress line, UTF-8 JSON of `len` bytes at `ptr`.
    fn progress(ptr: *const u8, len: usize);
    /// Hands the page a shorter win found while shortening: its proof in the
    /// proof format, `len` bytes at `ptr`.
    fn found(ptr: *const u8, len: usize);
}

/// Varifish's network for a game, read whole.
type Whole<G> = Network<<<G as Networks>::Kind as Evaluated>::Net>;

/// What a worker loads once: Atomic's network, model and tables (apart for
/// the checker), and the other games' networks (Chess and Chess960 share one,
/// with its model).
#[derive(Default)]
struct Inputs {
    network: Option<Network>,
    model: Option<Model>,
    tables: Option<Tablebase>,
    checker_tables: Option<shakmaty_syzygy::Tablebase<Atomic>>,
    chess: Option<Whole<variant::Chess>>,
    proof: Option<ProofModel>,
    three_check: Option<Whole<variant::ThreeCheck>>,
    crazyhouse: Option<Whole<variant::Crazyhouse>>,
    antichess: Option<crate::antichess::aid::Guide>,
}

/// What a worker loads once, the tables' files until they open, the last
/// proof written, the proof open for browsing, and the last PGN tree
/// written.
#[derive(Default)]
struct State {
    inputs: Inputs,
    files: Memory,
    proof: Vec<u8>,
    open: Option<Box<dyn Browse>>,
    pgn: Vec<u8>,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::default());
}

/// Stops the running search, as its deadline does.
static STOP: AtomicBool = AtomicBool::new(false);

/// Where the stop flag is in this module's memory: a byte that the page's
/// worker sets to 1 to stop the running search, and to 0 for the next.
#[unsafe(no_mangle)]
pub extern "C" fn stop_flag() -> *const AtomicBool {
    &STOP
}

/// Memory for the page to write `len` bytes into, which the call it is
/// passed to takes over.
#[unsafe(no_mangle)]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; len].into_boxed_slice()).cast()
}

/// Frees a reply once the page has read it.
///
/// # Safety
///
/// `ptr` and `len` must be a reply this module gave, released once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn release(ptr: *mut u8, len: usize) {
    // SAFETY: the caller passes back a boxed slice of this length.
    drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)) });
}

/// Takes over what the page wrote where `alloc` said.
///
/// # Safety
///
/// `ptr` and `len` must come from `alloc`, passed once.
unsafe fn input(ptr: *mut u8, len: usize) -> Vec<u8> {
    // SAFETY: as the caller promises.
    unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)) }.into_vec()
}

/// Hands bytes to the page: the pointer in the low 32 bits, the length in the
/// high ones.
fn reply(bytes: Vec<u8>) -> u64 {
    let bytes = bytes.into_boxed_slice();
    let len = bytes.len() as u64;
    let ptr = Box::into_raw(bytes).cast::<u8>() as usize as u64;
    ptr | len << 32
}

/// A JSON reply: the value, or `{"error": ...}`.
fn answer(result: Result<Value, String>) -> u64 {
    let value = result.unwrap_or_else(|error| json!({ "error": error }));
    reply(value.to_string().into_bytes())
}

fn text(bytes: Vec<u8>) -> Result<String, String> {
    String::from_utf8(bytes).map_err(|_| "not UTF-8".to_string())
}

/// A request's JSON.
fn request(bytes: Vec<u8>) -> Result<Value, String> {
    serde_json::from_str(&text(bytes)?).map_err(|e| e.to_string())
}

// Resolve the game once per request. Its rules give the position type and
// castling convention as well as the search. A field names the same whole
// network for loading and search. Atomic and Antichess have their own loaders.
macro_rules! public_games {
    ($($game:ident $(=> $field:ident)?),+ $(,)?) => {
        macro_rules! with_game {
            ($name:expr, $G:ident => $body:expr, $other:ident => $error:expr) => {
                match $name {
                    $(variant::$game::NAME => {
                        type $G = variant::$game;
                        $body
                    })+
                    $other => $error,
                }
            };
        }

        $($(
            impl Searched for variant::$game {
                fn load(inputs: &mut Inputs, bytes: &[u8]) -> Result<(), String> {
                    inputs.$field = Some(Network::from_bytes(bytes)?);
                    Ok(())
                }

                fn equip<'a>(
                    search: &mut Dfpn<'a, Self>,
                    inputs: &'a Inputs,
                ) -> Result<(), TryReserveError> {
                    if let Some(network) = &inputs.$field {
                        search.aid().set_guide(network, inputs.proof.as_ref());
                    }
                    Ok(())
                }
            }
        )?)+
    };
}

include!("games.rs");

/// The game a request names in `variant`, Atomic by default.
fn game(request: &Value) -> Result<&str, String> {
    match &request["variant"] {
        Value::Null => Ok(variant::Atomic::NAME),
        named => named.as_str().ok_or_else(|| "bad variant".into()),
    }
}

/// Loads a game's network, varifish's, from its file's bytes (chess's for
/// Chess960).
///
/// # Safety
///
/// As `input`, for both the game's name and the bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn load_network(
    name_ptr: *mut u8,
    name_len: usize,
    ptr: *mut u8,
    len: usize,
) -> u64 {
    // SAFETY: as the caller promises.
    let (name, bytes) = unsafe { (input(name_ptr, name_len), input(ptr, len)) };
    answer(text(name).and_then(|name| {
        STATE.with_borrow_mut(|state| {
            with_game!(
                name.as_str(),
                G => G::load(&mut state.inputs, &bytes),
                other => Err(format!("provari has no network for {other}"))
            )?;
            Ok(json!({ "ok": true }))
        })
    }))
}

/// Loads the model that belongs to a game's network, from its file's text:
/// Atomic's provability model, or the proof model of chess and Chess960. The
/// build has compared the pair (`web/build.sh`).
///
/// # Safety
///
/// As `input`, for both the game's name and the text.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn load_model(
    name_ptr: *mut u8,
    name_len: usize,
    ptr: *mut u8,
    len: usize,
) -> u64 {
    // SAFETY: as the caller promises.
    let (name, bytes) = unsafe { (input(name_ptr, name_len), input(ptr, len)) };
    answer(text(name).and_then(|name| {
        let file = text(bytes)?;
        STATE.with_borrow_mut(|State { inputs, .. }| {
            match name.as_str() {
                variant::Atomic::NAME => inputs.model = Some(Model::from_text(&file)?),
                variant::Chess::NAME | variant::Chess960::NAME => {
                    inputs.proof = Some(ProofModel::from_text(&file, None)?);
                }
                other => return Err(format!("provari has no model for {other}")),
            }
            Ok(json!({ "ok": true }))
        })
    }))
}

/// Adds one of Atomic's tablebase files, named as on disk; `open_tables`
/// opens them all.
///
/// # Safety
///
/// As `input`, for both the name and the bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn add_table(
    name_ptr: *mut u8,
    name_len: usize,
    ptr: *mut u8,
    len: usize,
) -> u64 {
    // SAFETY: as the caller promises.
    let (name, bytes) = unsafe { (input(name_ptr, name_len), input(ptr, len)) };
    answer(text(name).map(|name| {
        STATE.with_borrow_mut(|state| state.files.add(&name, bytes));
        json!({ "ok": true })
    }))
}

/// Opens the tables added, for the search and, apart, for the checker.
#[unsafe(no_mangle)]
pub extern "C" fn open_tables() -> u64 {
    answer(STATE.with_borrow_mut(|state| {
        let files = Arc::new(std::mem::take(&mut state.files));
        let tables = Tablebase::from_memory(files.clone()).map_err(|e| e.to_string())?;
        let pieces = tables.max_pieces();
        let mut checker_tables = shakmaty_syzygy::Tablebase::with_filesystem(files);
        checker_tables
            .add_directory(Memory::ROOT)
            .map_err(|e| e.to_string())?;
        state.inputs.tables = Some(tables);
        state.inputs.checker_tables = Some(checker_tables);
        Ok(json!({ "pieces": pieces }))
    }))
}

/// A position as the page shows it, read as the game's commands read it,
/// and, for Atomic, the tables' verdicts that its proofs let end lines.
trait Shown: Game {
    /// The tables a proof of the game reads: Atomic's, none for the others.
    type Tables<'t>: Verdicts<Self>;

    fn tables(tables: Option<&Tablebase>) -> Self::Tables<'_>;

    /// The position at a FEN.
    fn read(fen: &str) -> Result<Self, String> {
        crate::chess::parse_fen(fen)
    }

    /// The position at a FEN, castling as Chess960 does where `chess960`
    /// says so, as `parse_fen_as` reads it.
    fn read_as(fen: &str, chess960: bool) -> Result<Self, String> {
        if chess960 {
            crate::chess::parse_fen_as(fen, true)
        } else {
            Self::read(fen)
        }
    }

    /// Whether the tables lose the position for the side to move.
    fn lost(_: &Self, _: Option<&Tablebase>) -> bool {
        false
    }
}

impl Shown for Atomic {
    type Tables<'t> = Option<&'t Tablebase>;

    fn tables(tables: Option<&Tablebase>) -> Option<&Tablebase> {
        tables
    }

    fn read(fen: &str) -> Result<Atomic, String> {
        position(fen)
    }

    fn lost(pos: &Atomic, tables: Option<&Tablebase>) -> bool {
        tables.and_then(|tables| tables.probe(pos)) == Some(Verdict::Loss)
    }
}

/// The games on chess's board read no tables.
macro_rules! untabled {
    ($($game:ty),*) => {$(
        impl Shown for $game {
            type Tables<'t> = ();

            fn tables(_: Option<&Tablebase>) {}
        }
    )*};
}

untabled!(Chess, ThreeCheck, Crazyhouse, Antichess);

/// A game's search as the browser runs it: made with what the worker has
/// loaded for the game, and its proofs written in the game's format.
trait Searched: Proved<Pos: Shown> {
    /// Loads the network used by this game's search.
    fn load(inputs: &mut Inputs, bytes: &[u8]) -> Result<(), String>;

    /// A bound on a win's attacker moves, if the game's proofs can record
    /// one so long.
    fn bound(most: u32) -> Result<u32, String> {
        crate::chess::search::most(most)
    }

    /// A search of `root` for `attacker`'s win until `deadline`, with
    /// `memory`, the table's megabytes and the proofs', and `threads`
    /// threads, guided by what the worker has loaded.
    fn search<'a>(
        inputs: &'a Inputs,
        root: &Self::Pos,
        deadline: Instant,
        memory: (usize, usize),
        threads: usize,
    ) -> Result<Dfpn<'a, Self>, TryReserveError> {
        let mut search = Dfpn::for_rules(root.turn(), memory, threads)?;
        search.set_deadline(deadline);
        Self::equip(&mut search, inputs)?;
        Ok(search)
    }

    /// Gives a new search the game's guide.
    fn equip<'a>(_: &mut Dfpn<'a, Self>, _: &'a Inputs) -> Result<(), TryReserveError> {
        Ok(())
    }

    /// The proof a search found, in the game's proof format: its header and
    /// its file.
    fn written(
        search: &Dfpn<'_, Self>,
        root: &Self::Pos,
        _tables: Option<&Tablebase>,
        length: u32,
    ) -> Result<(Header, Vec<u8>), String> {
        let proof = crate::chess::format::from_search(search, root, length, None)?;
        Ok((proof.header, proof.bytes))
    }
}

/// Atomic's own search, guided by the strongest guide loaded, with its
/// tables.
impl Searched for variant::Atomic {
    fn load(inputs: &mut Inputs, bytes: &[u8]) -> Result<(), String> {
        inputs.network = Some(Network::from_bytes(bytes)?);
        Ok(())
    }

    fn bound(most: u32) -> Result<u32, String> {
        Ok(most)
    }

    fn search<'a>(
        inputs: &'a Inputs,
        root: &Atomic,
        deadline: Instant,
        memory: (usize, usize),
        threads: usize,
    ) -> Result<Dfpn<'a>, TryReserveError> {
        let guide = match (&inputs.model, &inputs.network) {
            (Some(model), network) => Guide::Model(model, network.as_ref()),
            (None, Some(network)) => Guide::Network(network),
            (None, None) => Guide::Hand,
        };
        let tables = inputs.tables.as_ref();
        Dfpn::try_with_threads(root, tables, guide, deadline, memory, threads)
    }

    fn written(
        search: &Dfpn<'_>,
        root: &Atomic,
        tables: Option<&Tablebase>,
        length: u32,
    ) -> Result<(Header, Vec<u8>), String> {
        let tables = tables.filter(|_| search.tablebase_wins());
        let proof = format::from_search(search, root, length, tables, 1)?;
        Ok((proof.header, proof.bytes))
    }
}

/// Antichess's search on the layer, guided by varifish's network for it once
/// loaded, as `--network` guides it.
impl Searched for variant::Antichess {
    fn load(inputs: &mut Inputs, bytes: &[u8]) -> Result<(), String> {
        inputs.antichess = Some(crate::antichess::aid::Guide::from_bytes(bytes)?);
        Ok(())
    }

    fn equip<'a>(search: &mut Dfpn<'a, Self>, inputs: &'a Inputs) -> Result<(), TryReserveError> {
        if let Some(guide) = &inputs.antichess {
            search.aid().try_set_network(guide)?;
        }
        Ok(())
    }
}

/// Proves a position: `{"variant", "fen", "attacker": "white" or "black",
/// "seconds", "nodes", "memory_mb", "most": attacker moves, "progress":
/// seconds, "estimate": true, "shorten": true, "threads"}`, all but the FEN
/// optional (the game Atomic, the attacker by default the side to move, one
/// thread by default), guided by the strongest guide loaded for the game. With
/// `shorten`, after a win it looks for shorter ones within the same budget,
/// handing the page the proofs of wins shorter as written (`provari.found`,
/// `Handoff`): the first win's at once, so that a page can show it, and
/// later ones at its progress lines, so that it keeps the best if it stops
/// the search. The search stops at its deadline, its budget or the stop flag
/// (`stop_flag`). Hands the page its progress lines as `provari prove --json
/// --progress` prints them, and replies as `provari prove --json` prints,
/// with when the last shorter win came (`mate_ms`), the proof of the best
/// win kept for `take_proof`, which may be shorter than the last handed; or
/// with `{"error"}` alone for a request it refuses. Where the browser gives
/// less memory than asked for, the search takes what there is, and fewer
/// threads if that is little (`given`): `memory_mb` in its progress lines and
/// its reply tells how much. With `estimate`, they tell what the search still
/// needs, as with `--estimate both`, or nothing in a game without estimates.
///
/// # Safety
///
/// As `input`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn prove(ptr: *mut u8, len: usize) -> u64 {
    // SAFETY: as the caller promises.
    let bytes = unsafe { input(ptr, len) };
    answer(request(bytes).and_then(|request| {
        STATE.with_borrow_mut(|state| {
            let State { inputs, proof, .. } = state;
            let (result, file) = with_game!(
                game(&request)?,
                G => search::<G>(inputs, &request),
                other => Err(format!("provari does not prove {other}"))
            )?;
            if let Some(file) = file {
                *proof = file;
            }
            Ok(result)
        })
    }))
}

/// A search as `prove` asks for it: its result, and the proof's file where
/// it found a win.
fn search<R: Searched>(
    inputs: &Inputs,
    request: &Value,
) -> Result<(Value, Option<Vec<u8>>), String> {
    let root = R::Pos::read_as(request["fen"].as_str().ok_or("no fen")?, R::CHESS960)?;
    // A game already over has nothing to prove: the reply says how it ended.
    if let Some((winner, reason)) = over(&root) {
        let over = json!({
            "found": false,
            "over": reason,
            "winner": winner.map(side),
            "nodes": 0,
            "ms": 0,
        });
        return Ok((over, None));
    }
    let attacker = match &request["attacker"] {
        Value::Null => root.turn(),
        named => named
            .as_str()
            .and_then(|name| name.parse().ok())
            .ok_or("bad attacker")?,
    };
    let nodes = request["nodes"].as_u64();
    let seconds = match request["seconds"].as_f64() {
        Some(seconds) if (0.0..=1e9).contains(&seconds) => seconds,
        Some(_) => return Err("bad seconds".into()),
        None => {
            if nodes.is_some() {
                3.2e7
            } else {
                10.0
            }
        }
    };
    // No more than WebAssembly's memory holds.
    let asked = request["memory_mb"].as_u64().unwrap_or(256).min(4096) as usize;
    let most = match request["most"].as_u64() {
        Some(most) => Some(R::bound(u32::try_from(most).map_err(|_| "bad most")?)?),
        None => None,
    };
    let shorten = request["shorten"].as_bool().unwrap_or(false);
    let tablebase_wins = request["tablebase_wins"].as_bool().unwrap_or(false);
    let threads = match request["threads"].as_u64() {
        Some(threads) => usize::try_from(threads)
            .ok()
            .filter(|&threads| threads >= 1)
            .ok_or("bad threads")?,
        None => 1,
    };
    let tables = inputs.tables.as_ref();
    let started = Instant::now();
    let deadline = started + Duration::from_secs_f64(seconds);
    // As `provari prove --threads`: threads search as many times the nodes in
    // the time, and share the memory.
    let needed = |threads: usize| dfpn::proofs_needed(Some(seconds * threads as f64), nodes);
    let refused = "This browser has no memory left for a search.";
    let (memory, threads) = given(asked, threads, needed).ok_or(refused)?;
    let needed = needed(threads);
    let split = dfpn::split(memory, needed);
    let mut search = R::search(inputs, &root, deadline, split, threads).map_err(|_| refused)?;
    if dfpn::cramped(memory, needed) {
        search.compact_table();
    }
    search.set_attacker(attacker);
    search.set_stop(&STOP);
    search.set_tablebase_wins(tablebase_wins);
    if let Some(nodes) = nodes {
        search.set_limit(nodes);
    }
    if let Some(most) = most {
        search.set_most(most);
        // As in `provari prove`.
        search.set_below_win(shorten);
    }
    if request["estimate"].as_bool().unwrap_or(false) {
        search.keep_estimate(true);
    }
    if let Some(every) = request["progress"].as_f64() {
        if !(0.0..=1e9).contains(&every) {
            return Err("bad progress".into());
        }
        search.set_progress_sink(
            Duration::from_secs_f64(every),
            Box::new(move |line| {
                let mut line = line.clone();
                line["memory_mb"] = json!(memory);
                let line = line.to_string();
                // SAFETY: the page reads the bytes before this returns.
                unsafe { progress(line.as_ptr(), line.len()) };
            }),
        );
    }
    let handoff: Rc<RefCell<Option<Handoff<R>>>> = Rc::default();
    if shorten {
        let waiting = handoff.clone();
        search.set_progress_hook(Box::new(move |search| {
            if let Some(handoff) = waiting.borrow_mut().as_mut()
                && handoff.length < handoff.handed
                && handoff.due()
            {
                // Handed with the reply if not now.
                let _ = handoff.hand(search);
            }
        }));
    }
    let mut found = search.solve(&root);
    let mut shortened = None;
    if shorten && let Some(length) = found {
        let first_ms = started.elapsed().as_millis() as u64;
        let mut first = Handoff {
            root: root.clone(),
            tables,
            handed: u32::MAX,
            length,
            started,
            walked: Duration::ZERO,
        };
        first.hand(&search)?;
        let first_moves = first.handed;
        *handoff.borrow_mut() = Some(first);
        let mut mate_ms = first_ms;
        let (start, won_at) = (length.min(first_moves), search.nodes);
        let shortening = search.shorten(&root, start, won_at, |_, length| {
            mate_ms = started.elapsed().as_millis() as u64;
            if let Some(handoff) = handoff.borrow_mut().as_mut() {
                handoff.length = length;
            }
        });
        found = Some(shortening.length);
        shortened = Some((first_moves, first_ms, mate_ms, shortening));
    }
    let mut result = json!({
        "found": found.is_some(),
        "nodes": search.nodes,
        "memory_mb": memory,
    });
    if threads > 1 {
        result["threads"] = json!(threads);
    }
    if attacker != root.turn() {
        result["attacker"] = json!(side(attacker));
    }
    if let Some(most) = most {
        result["most"] = json!(most);
    }
    if search.proofs_full() {
        result["error"] = json!(if memory < asked {
            "the proofs filled all the memory this browser gives"
        } else {
            "the proofs filled their memory: give more memory"
        });
    }
    if let Some((proof, disproof)) = search.root_numbers
        && found.is_none()
    {
        result["root"] = json!([proof, disproof]);
        if disproof == 0 {
            result["refuted"] = json!(true);
        }
    }
    // Cut short, the line the search stopped on, the hardest it met, with
    // the moves still open along it, where it kept it, while it reported
    // (`Dfpn::line`).
    let (line, open) = search.line();
    if found.is_none() && result.get("refuted").is_none() && !line.is_empty() {
        result["line"] = json!(line);
        result["open"] = json!(open);
    }
    // And what it still needed, where the page asked for that.
    if found.is_none()
        && let Some(estimate) = search.estimate()
    {
        result["estimate"] = estimate.json();
    }
    if let Some((first, first_ms, mate_ms, shortening)) = shortened {
        result["first_mate"] = json!(first);
        result["first_mate_ms"] = json!(first_ms);
        result["mate_ms"] = json!(mate_ms);
        result["passes"] = json!(shortening.passes);
        result["shortest"] = json!(shortening.shortest);
    }
    let mut file = None;
    if let Some(length) = found {
        let (header, written) = R::written(&search, &root, tables, length)?;
        result["mate"] = json!(header.moves);
        result["proof_moves"] = json!(header.positions);
        file = Some(written);
    }
    result["ms"] = json!(started.elapsed().as_millis() as u64);
    Ok((result, file))
}

/// The memory and the threads that a search gets of those it asks for: as
/// much memory as the browser gives, up to `asked` megabytes, and only as
/// many threads as leave its tables more than their stacks take. `needed`
/// tells the proofs' megabytes that its budget needs with so many threads.
fn given(
    asked: usize,
    mut threads: usize,
    needed: impl Fn(usize) -> usize,
) -> Option<(usize, usize)> {
    // From the least up: the allocator grows the memory by no more than it
    // lacks only until the browser has refused it once, and by whole tables
    // from then on.
    let most = |threads| {
        (STEP_MB..asked)
            .step_by(STEP_MB)
            .chain([asked])
            .take_while(|&memory| fits(dfpn::split(memory, needed(threads)), threads))
            .last()
    };
    let mut memory = most(threads);
    while threads > 1 && memory < Some(asked.min(THREAD_MB.saturating_mul(threads))) {
        threads -= threads.div_ceil(16);
        memory = most(threads);
    }
    Some((memory?, threads))
}

/// The steps in which a search tries how much memory it gets, in megabytes.
const STEP_MB: usize = 16;

/// Whether this module's memory has room for a search: tables of these
/// megabytes, the other threads' stacks and its proof's writing. They are set
/// aside together and let go again, which takes no time, as nothing is
/// written there.
fn fits((table, proofs): (usize, usize), threads: usize) -> bool {
    let writing = ((table + proofs) / 4).min(WRITING_MB);
    let others = std::iter::repeat_n(THREAD_MB, threads - 1);
    let mut parts = Vec::new();
    [table, proofs]
        .into_iter()
        .chain(others)
        .chain([writing])
        .all(|megabytes| {
            let mut part = Vec::<u8>::new();
            let fits = part.try_reserve_exact(megabytes << 20).is_ok();
            // Used, so that the compiler leaves none of them out.
            parts.push(std::hint::black_box(part));
            fits
        })
}

/// A thread's megabytes beside the tables: its stack (`crate::STACK`) and its
/// buffers.
const THREAD_MB: usize = (crate::STACK >> 20) + 2;

/// The most megabytes set aside for writing a proof, enough for about two
/// million positions.
const WRITING_MB: usize = 128;

/// Hands the page a shorter win's proof.
fn hand(file: &[u8]) {
    // SAFETY: the page reads the bytes before this returns.
    unsafe { found(file.as_ptr(), file.len()) };
}

/// How a shortening search hands the page its shorter wins. Each proof is
/// written by a walk of the whole win, which holds up the search's thread
/// and can take longer than the pass that found the win, as passes may find
/// several wins a second. So the first is handed at once, and each later
/// one at a progress line while the next pass runs, where the other threads
/// search on (between passes they have all ended), as soon as the walks
/// so far have taken at most a tenth of the search's time
/// (`Dfpn::set_progress_hook`); one still waiting goes with the reply.
struct Handoff<'a, R: Rules> {
    root: R::Pos,
    tables: Option<&'a Tablebase>,
    /// The shortest win handed, as written.
    handed: u32,
    /// The latest bound proved by the search, also for deferred walks.
    length: u32,
    /// When the search started, and how long its walks have taken.
    started: Instant,
    walked: Duration,
}

impl<R: Searched> Handoff<'_, R> {
    /// Whether the walks have taken at most a tenth of the search's time.
    fn due(&self) -> bool {
        self.walked * 10 <= self.started.elapsed()
    }

    /// Hands the page the search's win, if shorter as written than the one
    /// handed before; one whose walk fails still waits.
    fn hand(&mut self, search: &Dfpn<'_, R>) -> Result<(), String> {
        let began = Instant::now();
        let written = R::written(search, &self.root, self.tables, self.length);
        self.walked += began.elapsed();
        let (header, file) = written?;
        if header.moves < self.handed {
            self.handed = header.moves;
            hand(&file);
        }
        Ok(())
    }
}

/// The last proof written's bytes.
#[unsafe(no_mangle)]
pub extern "C" fn take_proof() -> u64 {
    reply(STATE.with_borrow_mut(|state| std::mem::take(&mut state.proof)))
}

/// Checks a proof of any game from its bytes, as `provari check` does.
///
/// # Safety
///
/// As `input`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn check(ptr: *mut u8, len: usize) -> u64 {
    // SAFETY: as the caller promises.
    let bytes = unsafe { input(ptr, len) };
    STATE.with_borrow(|state| {
        let tables = state.inputs.checker_tables.as_ref();
        reply(
            check::check_proof("proof", &bytes, tables)
                .to_string()
                .into_bytes(),
        )
    })
}

/// A proof open for browsing, of whichever game it proves.
trait Browse {
    /// The position at `fen`, as `show_position` replies.
    fn show(&mut self, fen: &str, tables: Option<&Tablebase>) -> Result<Value, String>;

    /// The whole tree as PGN, handing `report` the moves and comments
    /// written so far.
    fn pgn(
        &mut self,
        tables: Option<&Tablebase>,
        report: &mut dyn FnMut(u64),
    ) -> Result<String, String>;
}

/// A proof of a game open for browsing, with its root.
struct Opened<G: Searched> {
    root: G::Pos,
    proof: lines::Proof<G::Kind>,
}

impl<G: Searched> Browse for Opened<G> {
    fn show(&mut self, fen: &str, tables: Option<&Tablebase>) -> Result<Value, String> {
        let pos = G::Pos::read_as(fen, G::CHESS960)?;
        shown::<G>(&pos, Some(&mut self.proof), tables)
    }

    fn pgn(
        &mut self,
        tables: Option<&Tablebase>,
        report: &mut dyn FnMut(u64),
    ) -> Result<String, String> {
        self.proof.pgn(&self.root, &G::Pos::tables(tables), report)
    }
}

/// Opens a proof of any game for browsing, in place of the one open before:
/// replies with its game, its root, its attacker, the attacker moves it
/// takes (`mate`), the moves it writes, the tablebases it declares, and a
/// longest line in UCI.
///
/// # Safety
///
/// As `input`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn open_proof(ptr: *mut u8, len: usize) -> u64 {
    // SAFETY: as the caller promises.
    let bytes = unsafe { input(ptr, len) };
    answer(STATE.with_borrow_mut(|state| {
        state.open = None;
        let (header, indices) = crate::chess::format::decode(&bytes)?;
        let tables = state.inputs.tables.as_ref();
        let (reply, opened) = with_game!(
            header.variant,
            G => opened::<G>(&header, &indices, tables),
            other => Err(format!("a proof of {other}, which provari does not read"))
        )?;
        state.open = Some(opened);
        Ok(reply)
    }))
}

/// A proof of a game opened for browsing, and what `open_proof` replies.
fn opened<G: Searched>(
    header: &Header,
    indices: &[u32],
    tables: Option<&Tablebase>,
) -> Result<(Value, Box<dyn Browse>), String> {
    let tables = G::Pos::tables(tables);
    let (root, mut proof) = lines::of::<G::Kind>(header, indices, &tables)?;
    let attacker = proof.attacker();
    let (longest, _) = proof.longest_line(&root, &tables)?;
    let reply = json!({
        "variant": header.variant,
        "root": header.root,
        "attacker": side(attacker),
        "mate": header.moves,
        "positions": header.positions,
        "tablebases": header.tablebases,
        "longest": longest.into_iter().map(|m| move_to_uci(m, G::CHESS960)).collect::<Vec<_>>(),
    });
    Ok((reply, Box::new(Opened::<G> { root, proof })))
}

/// Closes the proof open for browsing.
#[unsafe(no_mangle)]
pub extern "C" fn close_proof() {
    STATE.with_borrow_mut(|state| state.open = None);
}

/// A position for the page's board: `{"variant", "fen"}` in, the game the
/// open proof's where one is open, else the request's, Atomic by default;
/// and out its FEN, the side to move, how the game ended if it has, its
/// legal moves in UCI with the FEN each leads to and whether it ends the
/// game (`ends`), and, where the open proof covers them, the attacker moves
/// it takes from the position and after each move (`value`), and its move
/// here (`proof_move`); `tablebase` where the proof ends at a tablebase win.
///
/// # Safety
///
/// As `input`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn show_position(ptr: *mut u8, len: usize) -> u64 {
    // SAFETY: as the caller promises.
    let bytes = unsafe { input(ptr, len) };
    answer(STATE.with_borrow_mut(|state| {
        let request = request(bytes)?;
        let fen = request["fen"].as_str().ok_or("no fen")?;
        let tables = state.inputs.tables.as_ref();
        if let Some(open) = state.open.as_mut() {
            return open.show(fen, tables);
        }
        with_game!(
            game(&request)?,
            G => {
                let pos = <G as Rules>::Pos::read_as(fen, G::CHESS960)?;
                shown::<G>(&pos, None, tables)
            },
            other => Err(format!("provari does not play {other}"))
        )
    }))
}

/// A position as `show_position` replies, with what the proof open gives.
fn shown<G: Searched>(
    pos: &G::Pos,
    mut proof: Option<&mut lines::Proof<G::Kind>>,
    tables: Option<&Tablebase>,
) -> Result<Value, String> {
    let verdicts = G::Pos::tables(tables);
    let mut value = |pos: &G::Pos| {
        proof
            .as_deref_mut()
            .and_then(|proof| proof.value(pos, &verdicts))
    };
    let here = value(pos);
    let (outcome, termination) = ending(pos);
    let mut moves = Vec::new();
    if outcome.is_none() {
        for m in listed(pos) {
            let mut next = pos.clone();
            next.play_unchecked(m);
            moves.push(json!({
                "uci": move_to_uci(m, G::CHESS960),
                "fen": crate::chess::fen(&next),
                "value": value(&next),
                "ends": ending(&next).0.is_some(),
            }));
        }
    }
    let mut reply = json!({
        "fen": crate::chess::fen(pos),
        "turn": side(pos.turn()),
        "outcome": outcome,
        "termination": termination,
        "value": here,
        "moves": moves,
    });
    if let (Some(_), Some(proof), None) = (here, proof, outcome) {
        if pos.turn() == proof.attacker() {
            match proof.proof_move(pos, &verdicts)? {
                Some(m) => reply["proof_move"] = json!(move_to_uci(m, G::CHESS960)),
                None => reply["tablebase"] = json!(true),
            }
        } else if G::Pos::lost(pos, tables) {
            reply["tablebase"] = json!(true);
        }
    }
    Ok(reply)
}

/// Writes the open proof's whole tree as PGN, as `provari line --pgn` writes
/// it from the root, handing the page `{"written": N}` progress lines as it
/// writes its moves and comments; replies with its length in bytes, and
/// keeps the text for `take_pgn`.
#[unsafe(no_mangle)]
pub extern "C" fn proof_pgn() -> u64 {
    answer(STATE.with_borrow_mut(|state| {
        let tables = state.inputs.tables.as_ref();
        let open = state.open.as_mut().ok_or("no proof is open")?;
        let pgn = open.pgn(tables, &mut |written| {
            let line = json!({ "written": written }).to_string();
            // SAFETY: the page reads the bytes before this returns.
            unsafe { progress(line.as_ptr(), line.len()) };
        })?;
        state.pgn = pgn.into_bytes();
        Ok(json!({ "bytes": state.pgn.len() }))
    }))
}

/// The last PGN tree written, as UTF-8 text.
#[unsafe(no_mangle)]
pub extern "C" fn take_pgn() -> u64 {
    reply(STATE.with_borrow_mut(|state| std::mem::take(&mut state.pgn)))
}

fn side(color: Color) -> &'static str {
    if color.is_white() { "white" } else { "black" }
}

/// How the game ended at `pos`, if it has, as the site's explorer names it:
/// the outcome, and why (`chess::search::over`).
fn ending<P: Shown>(pos: &P) -> (Option<&'static str>, Option<&'static str>) {
    match over(pos) {
        Some((Some(winner), reason)) => {
            let outcome = if winner.is_white() {
                "white_win"
            } else {
                "black_win"
            };
            (Some(outcome), Some(reason))
        }
        Some((None, reason)) => (Some("draw"), Some(reason)),
        None => (None, None),
    }
}
