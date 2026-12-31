//! Unified native Syzygy endgame tablebase support (WDL and optional DTZ) for
//! standard chess (`.rtbw`/`.rtbz`), Atomic (`.atbw`/`.atbz`), and Antichess
//! (`.gtbw`/`.stbw` and `.gtbz`/`.stbz`).
//!
//! Files are lazily read-only memory-mapped on Unix and Windows (`memmap2`,
//! closing descriptors immediately and advising `MADV_RANDOM` on Unix) or
//! backed by in-memory byte slices in WebAssembly. Probing runs directly on
//! [`Position<K>`] with zero-copy Huffman decompression, `const` combinatorial
//! tables, and shared lock-free `AtomicU64` WDL and DTZ caches.

mod native;

use std::collections::HashMap;
#[cfg(any(unix, windows))]
use std::fs;
use std::io;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use shakmaty::variant::{Antichess, Atomic};
use shakmaty::{Chess, Move, Position as ShakmatyPosition, Role};
use shakmaty_syzygy::Wdl;
use shakmaty_syzygy::filesystem::{Filesystem, RandomAccessFile, ReadHint};

use crate::board::Atom;
use crate::chess::format::{Decided, Ends};
use crate::chess::position::{Anti, Kind, Position, Standard};
use crate::table::large;

use native::{ANTICHESS_FORMAT, ATOMIC_FORMAT, CHESS_FORMAT, Format, NativeStore, RawDtz};
pub(crate) use native::{ending_name, one_king_each, parse_ending};

/// Atomic's Syzygy tablebases, kept under its historical type name.
pub type Tablebase = Syzygy<Atomic>;

/// Shared lock-free WDL cache: 16M slots (128 MiB) natively, 64K slots
/// (512 KiB) in WebAssembly. Each slot packs the upper hash bits with a 3-bit
/// side-to-move WDL tag in a single `AtomicU64`.
#[cfg(not(target_arch = "wasm32"))]
const CACHE_LEN: usize = 1 << 24;
#[cfg(target_arch = "wasm32")]
const CACHE_LEN: usize = 1 << 16;
const CACHE_MASK: u64 = (CACHE_LEN as u64) - 1;
const KEY_MASK: u64 = !CACHE_MASK;
const TAG_MASK: u64 = 7;
const TAG_EMPTY: u64 = 0;
const TAG_ABSENT: u64 = 1;
const TAG_LOSS: u64 = 2;
const TAG_BLESSED: u64 = 3;
const TAG_DRAW: u64 = 4;
const TAG_CURSED: u64 = 5;
const TAG_WIN: u64 = 6;

/// Shared lock-free DTZ bounds cache (allocated only when DTZ tables are
/// loaded): 1M slots (8 MiB) natively, 16K slots (128 KiB) in WebAssembly.
/// Each slot packs upper hash bits (`bits 13..64`) + `slack` (`bits 11..13`,
/// `upper - lower` in `0..=3`) + `dtz_lower` (`bits 3..11`, `0..=255`) +
/// 3-bit WDL tag (`bits 0..3`).
#[cfg(not(target_arch = "wasm32"))]
const DTZ_CACHE_LEN: usize = 1 << 20;
#[cfg(target_arch = "wasm32")]
const DTZ_CACHE_LEN: usize = 1 << 14;
const DTZ_KEY_MASK: u64 = !0x1FFF;

/// Minimum 50-move counter at which un-bounded df-pn probes DTZ to test for a
/// 50-move refutation (`halfmoves + dtz_lower > 100`). Below 34 plies, 3–4p
/// endgames cannot fail the 50-move rule and 5p endgames rarely do, so
/// skipping DTZ probes keeps full search NPS.
pub const DTZ_FIFTY_MIN_COUNTER: u32 = 34;

/// Maximum `remaining` attacker moves under `--most` / `--shorten` at which
/// df-pn probes DTZ for lower-bound pruning (`dtz_lower > max_win_plies`).
pub const DTZ_BOUND_MAX_REMAINING: u32 = 16;

/// Maximum piece count whose Antichess `.gtbw`/`.stbw` WDL tables store direct
/// values for quiet non-terminal positions without a 1-ply threat search.
const DIRECT_ANTI_MAX_PIECES: u32 = 5;

/// Tablebase verdict for the side to move right after a zeroing move
/// (`halfmoves == 0`, no castling rights), used for `--tablebase-wins` leaves
/// and proof walking.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Verdict {
    Win,
    Loss,
    /// A draw, or a result the 50-move rule can spoil.
    Other,
}

/// Whether a tablebase refutes a position for the attacker, and whether that
/// refutation depends on the current 50-move counter.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Refutation {
    /// Not refuted.
    None,
    /// Refuted at every 50-move counter (WDL non-win, or DTZ exceeds the
    /// remaining move limit).
    Always,
    /// Refuted from this 50-move counter upward (`halfmoves + dtz_lower > 100`).
    Fifty,
}

/// Internal probe classification returned by the capture / threat search.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ProbeState {
    Normal,
    ZeroingBestMove,
    Threat,
}

/// Variant-specific Syzygy metadata and default board representation.
pub trait Variant: ShakmatyPosition + Clone + Send + Sync + 'static {
    /// Human-readable variant name for diagnostics.
    const NAME: &'static str;
    /// Whether the defender's own move can lose the game (Antichess).
    const MOVES_LOSE: bool;
    /// Binary Syzygy table format parameters.
    #[doc(hidden)]
    const FORMAT: Format;
    /// Default internal board [`Kind`] for cold `shakmaty` entry points.
    type DefaultKind: Kind<Shakmaty = Self>;
}

impl Variant for Chess {
    const NAME: &'static str = "chess";
    const MOVES_LOSE: bool = false;
    const FORMAT: Format = CHESS_FORMAT;
    type DefaultKind = Standard;
}

impl Variant for Atomic {
    const NAME: &'static str = "Atomic";
    const MOVES_LOSE: bool = false;
    const FORMAT: Format = ATOMIC_FORMAT;
    type DefaultKind = Atom;
}

impl Variant for Antichess {
    const NAME: &'static str = "Antichess";
    const MOVES_LOSE: bool = true;
    const FORMAT: Format = ANTICHESS_FORMAT;
    type DefaultKind = Anti;
}

/// Whether `path` has a WDL extension for variant `S`.
pub fn is_wdl_file<S: Variant>(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext == S::FORMAT.wdl_ext || S::FORMAT.pawnless_wdl_ext == Some(ext))
}

/// Whether `path` has a DTZ extension for variant `S`.
pub fn is_dtz_file<S: Variant>(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext == S::FORMAT.dtz_ext || S::FORMAT.pawnless_dtz_ext == Some(ext))
}

/// Whether `path` has a WDL or DTZ extension for variant `S`.
pub fn is_syzygy_file<S: Variant>(path: &Path) -> bool {
    is_wdl_file::<S>(path) || is_dtz_file::<S>(path)
}

/// Whether `dir` holds at least one Syzygy WDL or DTZ file for variant `S`.
#[cfg(any(unix, windows))]
pub fn dir_has_files<S: Variant>(dir: &Path) -> io::Result<bool> {
    for entry in fs::read_dir(dir)? {
        if is_syzygy_file::<S>(&entry?.path()) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether `dir` holds at least one Syzygy WDL file for variant `S`.
#[cfg(any(unix, windows))]
pub fn dir_has_wdl<S: Variant>(dir: &Path) -> io::Result<bool> {
    for entry in fs::read_dir(dir)? {
        if is_wdl_file::<S>(&entry?.path()) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Shared native Syzygy WDL (and optional DTZ) tablebases for variant `S`,
/// with lock-free WDL and DTZ caches shared across every worker and thread.
pub struct Syzygy<S: Variant> {
    /// How many distinct WDL tables were registered.
    pub count: usize,
    /// How many distinct DTZ tables were registered.
    pub dtz_count: usize,
    store: NativeStore,
    /// The most pieces up to which every ending has its WDL table.
    whole: u32,
    /// Highest material size at which an Antichess proof may stop.
    pub(crate) proof_pieces: u32,
    cache: Box<[AtomicU64]>,
    dtz_cache: Box<[AtomicU64]>,
    _variant: PhantomData<S>,
}

/// The most pieces of the endings that a proof need not name where the set has all of
/// them. Few have all of six, and those who check a proof can then do with fewer.
const UNNAMED: u32 = 5;

/// Whether a set has all the tables that a position's verdict takes, in a game with
/// one king a side: its ending's, and those of the endings that its captures lead to,
/// as a table does not tell a win by capture. The set has the tables of every ending of
/// `whole` pieces or fewer, and `has` tells of another by its material.
pub(crate) fn takes<K: Kind>(
    pos: &Position<K>,
    whole: u32,
    has: &mut impl FnMut(u64) -> bool,
) -> bool {
    let pieces = pos.pieces();
    let captured = |has: &mut _| {
        let captures = pos.legal_captures();
        let mut captures = captures.as_slice().iter();
        captures.all(|&m| takes(&pos.play(m), whole, has))
    };
    pieces <= whole
        // The bare kings take none, nor a king that exploded.
        || pieces == 2
        || pos.by_role(Role::King).count() < 2
        || has(pos.material_key()) && (pieces <= whole + 1 || captured(has))
}

impl<S: Variant> std::fmt::Debug for Syzygy<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Syzygy")
            .field("variant", &S::NAME)
            .field("count", &self.count)
            .field("dtz_count", &self.dtz_count)
            .field("max_pieces", &self.store.max_pieces)
            .field("max_dtz_pieces", &self.store.max_dtz_pieces)
            .finish()
    }
}

impl<S: Variant> Syzygy<S> {
    /// Opens tables from a `PATH`-separated list of directories (`:` on Unix,
    /// `;` on Windows). A directory without any WDL or DTZ tables for `S` is
    /// an error, as is a set with no WDL tables at all.
    #[cfg(any(unix, windows))]
    pub fn open(directories: &Path) -> io::Result<Syzygy<S>> {
        let dirs: Vec<PathBuf> = std::env::split_paths(directories)
            .filter(|dir| !dir.as_os_str().is_empty())
            .collect();
        if dirs.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("{}: no {} tables", directories.display(), S::NAME),
            ));
        }
        Self::open_dirs(&dirs).map_err(|msg| {
            let kind = if msg.contains("No such file") || msg.contains("no ") {
                io::ErrorKind::NotFound
            } else {
                io::ErrorKind::Other
            };
            io::Error::new(kind, msg)
        })
    }

    /// Opens Syzygy WDL and optional DTZ tables from each directory in
    /// `directories`. Directories may hold WDL files, DTZ files, or both, but
    /// every directory must hold at least one Syzygy file for `S` and at least
    /// one WDL table must be loaded across the set.
    #[cfg(any(unix, windows))]
    pub fn open_dirs(directories: &[PathBuf]) -> Result<Syzygy<S>, String> {
        let store = NativeStore::open_dirs(S::FORMAT, S::NAME, directories)?;
        Self::from_store(store)
    }

    /// Tables from files held in memory, as the browser build has them.
    pub fn from_memory(files: Arc<Memory>) -> io::Result<Syzygy<S>> {
        let store = NativeStore::from_memory(S::FORMAT, &files.files)?;
        Self::from_store(store).map_err(|msg| io::Error::new(io::ErrorKind::OutOfMemory, msg))
    }

    fn from_store(store: NativeStore) -> Result<Syzygy<S>, String> {
        let cache = large::<AtomicU64>(CACHE_LEN)
            .map_err(|error| format!("cannot allocate {} Syzygy cache: {error}", S::NAME))?
            .into_boxed_slice();
        let dtz_cache = if store.dtz_count == 0 {
            Box::default()
        } else {
            large::<AtomicU64>(DTZ_CACHE_LEN)
                .map_err(|error| format!("cannot allocate {} Syzygy DTZ cache: {error}", S::NAME))?
                .into_boxed_slice()
        };
        let whole = store.whole();
        Ok(Syzygy {
            count: store.wdl_count,
            dtz_count: store.dtz_count,
            whole,
            proof_pieces: if S::MOVES_LOSE {
                whole
            } else {
                store.max_pieces
            },
            store,
            cache,
            dtz_cache,
            _variant: PhantomData,
        })
    }

    /// The highest piece count among the registered WDL tables.
    #[inline(always)]
    pub fn max_pieces(&self) -> usize {
        self.store.max_pieces as usize
    }

    /// Maximum piece count at which these tables may terminate proof lines
    /// under `--tablebase-wins`.
    #[inline(always)]
    pub fn proof_pieces(&self) -> u32 {
        self.proof_pieces
    }

    /// Validates that every WDL table eligible to end proof lines under
    /// `--tablebase-wins` opens and decodes cleanly, returning the canonical
    /// SHA-256 hex digest of their sorted material keys (empty when none are
    /// eligible).
    pub fn wdl_fingerprint(&self) -> Result<String, String> {
        self.store.wdl_fingerprint(self.proof_pieces)
    }

    /// The highest piece count among the registered DTZ tables (`0` if none).
    #[inline(always)]
    pub fn max_dtz_pieces(&self) -> u32 {
        self.store.max_dtz_pieces
    }

    /// Whether any DTZ tables were loaded alongside WDL.
    #[inline(always)]
    pub fn has_dtz(&self) -> bool {
        self.dtz_count > 0
    }

    /// Whether at least one WDL table with `pieces` pieces was loaded.
    #[inline(always)]
    pub fn has_piece_count(&self, pieces: u32) -> bool {
        pieces < 8 && (self.store.piece_mask & (1u8 << pieces)) != 0
    }

    /// Whether at least one DTZ table with `pieces` pieces was loaded.
    #[inline(always)]
    pub fn has_dtz_piece_count(&self, pieces: u32) -> bool {
        pieces < 8 && (self.store.dtz_piece_mask & (1u8 << pieces)) != 0
    }

    /// Whether the exact WDL table for `material_key` is loaded.
    #[inline(always)]
    pub fn has_material_key(&self, material_key: u64) -> bool {
        self.store.has_wdl_material(material_key)
    }

    /// Whether the exact DTZ table for `material_key` is loaded.
    #[inline(always)]
    pub fn has_dtz_material_key(&self, material_key: u64) -> bool {
        self.store.has_dtz_material(material_key)
    }

    /// Reads an entry from the lock-free WDL cache: `Some(res)` on hit
    /// (`res == None` means cached absent), `None` on empty/collision.
    #[inline(always)]
    fn wdl_cache_get(&self, key: u64) -> Option<Option<Wdl>> {
        if key == 0 {
            return None;
        }
        let word = self.cache[key as usize & (CACHE_LEN - 1)].load(Relaxed);
        let tag = word & TAG_MASK;
        if tag != TAG_EMPTY && (word & KEY_MASK) == (key & KEY_MASK) {
            Some(tag_wdl(tag))
        } else {
            None
        }
    }

    #[inline(always)]
    fn wdl_cache_put(&self, key: u64, wdl: Option<Wdl>) {
        if key == 0 {
            return;
        }
        let tag = wdl.map_or(TAG_ABSENT, wdl_tag);
        self.cache[key as usize & (CACHE_LEN - 1)].store((key & KEY_MASK) | tag, Relaxed);
    }

    #[inline(always)]
    fn dtz_cache_get(&self, key: u64) -> Option<Option<(Wdl, u32, u32)>> {
        if key == 0 || self.dtz_cache.is_empty() {
            return None;
        }
        let word = self.dtz_cache[key as usize & (DTZ_CACHE_LEN - 1)].load(Relaxed);
        let tag = word & TAG_MASK;
        if tag != TAG_EMPTY && (word & DTZ_KEY_MASK) == (key & DTZ_KEY_MASK) {
            let Some(wdl) = tag_wdl(tag) else {
                return Some(None);
            };
            let lower = ((word >> 3) & 0xFF) as u32;
            let slack = ((word >> 11) & 3) as u32;
            Some(Some((wdl, lower, lower + slack)))
        } else {
            None
        }
    }

    #[inline(always)]
    fn dtz_cache_put(&self, key: u64, found: Option<(Wdl, u32, u32)>) {
        if key == 0 || self.dtz_cache.is_empty() {
            return;
        }
        let slot = key as usize & (DTZ_CACHE_LEN - 1);
        match found {
            Some((wdl, lower, upper)) if lower <= 255 && upper >= lower && upper - lower <= 3 => {
                let slack = u64::from(upper - lower);
                let word =
                    (key & DTZ_KEY_MASK) | (slack << 11) | (u64::from(lower) << 3) | wdl_tag(wdl);
                self.dtz_cache[slot].store(word, Relaxed);
            }
            None => {
                self.dtz_cache[slot].store((key & DTZ_KEY_MASK) | TAG_ABSENT, Relaxed);
            }
            _ => {}
        }
    }

    /// Probes WDL directly on [`Position<K>`] through the lock-free cache.
    /// When `quiet` is true, the caller guarantees the side to move has no
    /// captures (used by Antichess's direct `<= 5p` fast path).
    #[inline]
    pub fn probe_wdl_cached<K: Kind>(
        &self,
        pos: &Position<K>,
        key: u64,
        quiet: bool,
    ) -> Option<Wdl> {
        if let Some(hit) = self.wdl_cache_get(key) {
            return hit;
        }
        let wdl = self.probe_wdl_uncached(pos, quiet);
        self.wdl_cache_put(key, wdl);
        wdl
    }

    /// Uncached native WDL probe directly on [`Position<K>`].
    #[inline(never)]
    pub fn probe_wdl_uncached<K: Kind>(&self, pos: &Position<K>, quiet: bool) -> Option<Wdl> {
        if pos.has_castling() {
            return None;
        }
        if S::FORMAT.captures_compulsory {
            let us = pos.turn();
            if !pos.has_pieces(us) {
                return Some(Wdl::Win);
            }
            if !pos.has_pieces(!us) {
                return Some(Wdl::Loss);
            }
            let is_quiet = quiet || !pos.has_pseudo_capture();
            if is_quiet {
                if !self.has_material_key(pos.material_key()) {
                    return None;
                }
                if !pos.has_quiet_move() {
                    return Some(Wdl::Win);
                }
                if pos.pieces() <= DIRECT_ANTI_MAX_PIECES {
                    return self.store.probe_wdl_raw(pos);
                }
            }
            self.probe_compulsory_captures(pos, Wdl::Loss, Wdl::Win, false)
                .map(|(w, _)| w)
        } else if takes(pos, self.whole, &mut |ending| self.has_material_key(ending)) {
            self.probe_non_compulsory(pos, true).map(|(w, _)| w)
        } else {
            None
        }
    }

    /// The cache `keeps` what this finds only where the verdict takes no missing table
    /// (`takes`).
    fn probe_non_compulsory<K: Kind>(
        &self,
        pos: &Position<K>,
        keeps: bool,
    ) -> Option<(Wdl, ProbeState)> {
        if pos.has_castling() {
            return None;
        }
        let us = pos.turn();
        if S::FORMAT.one_king {
            let kings = pos.by_role(Role::King);
            if (kings & pos.by_color(us)).is_empty() {
                return Some((Wdl::Loss, ProbeState::ZeroingBestMove));
            }
            if (kings & pos.by_color(!us)).is_empty() {
                return Some((Wdl::Win, ProbeState::ZeroingBestMove));
            }
            if pos.pieces() == 2 && kings == pos.occupied() {
                return Some((Wdl::Draw, ProbeState::Normal));
            }
        }
        if !pos.has_ep() && !pos.has_pseudo_capture() {
            let v = self.store.probe_wdl_raw(pos)?;
            return Some((v, ProbeState::Normal));
        }

        let moves = pos.legal_moves_only();
        let slice = moves.as_slice();
        let mut best_capture = Wdl::Loss;
        let mut best_ep = Wdl::Loss;
        for &m in slice {
            if !pos.is_capture(m) {
                continue;
            }
            let after = pos.play(m);
            let v = -self.probe_ab_no_ep(&after, Wdl::Loss, -best_capture, keeps)?;
            if v == Wdl::Win {
                return Some((Wdl::Win, ProbeState::ZeroingBestMove));
            }
            if m.is_en_passant() {
                best_ep = best_ep.max(v);
            } else {
                best_capture = best_capture.max(v);
            }
        }

        let v = self.store.probe_wdl_raw(pos)?;
        if best_ep > v.max(best_capture) {
            return Some((best_ep, ProbeState::ZeroingBestMove));
        }
        best_capture = best_capture.max(best_ep);
        if best_capture >= v {
            let state = if best_capture > Wdl::Draw {
                ProbeState::ZeroingBestMove
            } else {
                ProbeState::Normal
            };
            return Some((best_capture, state));
        }
        if v == Wdl::Draw
            && pos.has_ep()
            && !slice.is_empty()
            && slice.iter().all(|m| m.is_en_passant())
        {
            return Some((best_ep, ProbeState::ZeroingBestMove));
        }
        Some((v, ProbeState::Normal))
    }

    fn probe_ab_no_ep<K: Kind>(
        &self,
        pos: &Position<K>,
        mut alpha: Wdl,
        beta: Wdl,
        keeps: bool,
    ) -> Option<Wdl> {
        let us = pos.turn();
        if S::FORMAT.one_king {
            let kings = pos.by_role(Role::King);
            if (kings & pos.by_color(us)).is_empty() {
                return Some(Wdl::Loss);
            }
            if (kings & pos.by_color(!us)).is_empty() {
                return Some(Wdl::Win);
            }
            if pos.pieces() == 2 && kings == pos.occupied() {
                return Some(Wdl::Draw);
            }
        }
        let key = pos.key();
        // None in the cache is no answer: this one may do without the missing table.
        if let Some(Some(wdl)) = self.wdl_cache_get(key) {
            return Some(wdl);
        }
        let full_window = alpha == Wdl::Loss && beta == Wdl::Win;
        if pos.has_pseudo_capture() {
            for &m in pos.legal_captures().as_slice() {
                let after = pos.play(m);
                let v = -self.probe_ab_no_ep(&after, -beta, -alpha, keeps)?;
                if v >= beta {
                    if keeps && full_window {
                        self.wdl_cache_put(key, Some(v));
                    }
                    return Some(v);
                }
                alpha = alpha.max(v);
            }
        }
        let v = self.store.probe_wdl_raw(pos)?;
        let res = alpha.max(v);
        if keeps && full_window {
            self.wdl_cache_put(key, Some(res));
        }
        Some(res)
    }

    fn probe_compulsory_captures<K: Kind>(
        &self,
        pos: &Position<K>,
        mut alpha: Wdl,
        beta: Wdl,
        threats: bool,
    ) -> Option<(Wdl, ProbeState)> {
        let us = pos.turn();
        if !pos.has_pieces(us) {
            return Some((Wdl::Win, ProbeState::ZeroingBestMove));
        }
        if !pos.has_pieces(!us) {
            return Some((Wdl::Loss, ProbeState::ZeroingBestMove));
        }
        if pos.has_pseudo_capture() {
            if pos.by_color(!us).count() > 1 {
                let v = self.probe_captures(pos, alpha, beta)?;
                return Some((v, ProbeState::ZeroingBestMove));
            }
            return Some((Wdl::Loss, ProbeState::ZeroingBestMove));
        }
        if !pos.has_quiet_move() {
            return Some((Wdl::Win, ProbeState::ZeroingBestMove));
        }

        let key = pos.key();
        let full_window = alpha == Wdl::Loss && beta == Wdl::Win;
        if !threats && let Some(hit) = self.wdl_cache_get(key) {
            return hit.map(|w| (w, ProbeState::Normal));
        }

        let mut threats_found = false;
        if threats || pos.pieces() >= 6 {
            let enemy = pos.pseudo_attacks(!us);
            let skip_non_offers = (enemy & pos.by_color(us)).is_empty();
            for &m in pos.moves().as_slice() {
                if pos.role_at(m.from()) != Some(Role::Pawn) {
                    if skip_non_offers && !enemy.contains(m.to()) {
                        debug_assert!(!pos.play(m).has_pseudo_capture());
                        continue;
                    }
                    let after = pos.play(m);
                    if after.has_pseudo_capture() {
                        let v_plus = if pos.by_color(us).count() == 1 {
                            Wdl::Loss
                        } else {
                            self.probe_captures(&after, -beta, -alpha)?
                        };
                        let v = -v_plus;
                        if v > alpha {
                            threats_found = true;
                            alpha = v;
                            if alpha >= beta {
                                if full_window {
                                    self.wdl_cache_put(key, Some(v));
                                }
                                return Some((v, ProbeState::Threat));
                            }
                        }
                    }
                }
            }
        }

        let v = self.store.probe_wdl_raw(pos)?;
        let (res, state) = if v > alpha {
            (v, ProbeState::Normal)
        } else {
            (
                alpha,
                if threats_found {
                    ProbeState::Threat
                } else {
                    ProbeState::Normal
                },
            )
        };
        if full_window {
            self.wdl_cache_put(key, Some(res));
        }
        Some((res, state))
    }

    fn probe_captures<K: Kind>(&self, pos: &Position<K>, mut alpha: Wdl, beta: Wdl) -> Option<Wdl> {
        for &m in pos.moves().as_slice() {
            let after = pos.play(m);
            let (v_plus, _) = self.probe_compulsory_captures(&after, -beta, -alpha, false)?;
            let v = -v_plus;
            alpha = alpha.max(v);
            if alpha >= beta {
                break;
            }
        }
        Some(alpha)
    }

    /// Probes DTZ bounds `(wdl_after_zeroing, dtz_lower, dtz_upper)` in plies
    /// through the lock-free DTZ cache, directly on [`Position<K>`]. Passing
    /// `known_wdl = Some(wdl)` lets quiet non-compulsory positions skip a
    /// redundant WDL table decompression on cache misses.
    #[inline]
    pub fn probe_dtz_bounds_cached<K: Kind>(
        &self,
        pos: &Position<K>,
        key: u64,
        known_wdl: Option<Wdl>,
    ) -> Option<(Wdl, u32, u32)> {
        if !self.has_dtz() {
            return None;
        }
        if let Some(hit) = self.dtz_cache_get(key) {
            return hit;
        }
        let found = self.probe_dtz_uncached(pos, known_wdl, true);
        self.dtz_cache_put(key, found);
        found
    }

    /// Uncached native DTZ bounds probe directly on [`Position<K>`].
    #[inline(never)]
    pub fn probe_dtz_bounds_uncached<K: Kind>(
        &self,
        pos: &Position<K>,
        known_wdl: Option<Wdl>,
    ) -> Option<(Wdl, u32, u32)> {
        if !self.has_dtz() {
            return None;
        }
        self.probe_dtz_uncached(pos, known_wdl, true)
    }

    fn probe_dtz_uncached<K: Kind>(
        &self,
        pos: &Position<K>,
        known_wdl: Option<Wdl>,
        allow_change_stm: bool,
    ) -> Option<(Wdl, u32, u32)> {
        if pos.has_castling() {
            return None;
        }
        let us = pos.turn();
        let (wdl, state) = if S::FORMAT.captures_compulsory {
            self.probe_compulsory_captures(pos, Wdl::Loss, Wdl::Win, true)?
        } else if let Some(w) = known_wdl
            && !pos.has_ep()
            && !pos.has_pseudo_capture()
            && (!S::FORMAT.one_king
                || ((pos.by_role(Role::King) & pos.by_color(us)).any()
                    && (pos.by_role(Role::King) & pos.by_color(!us)).any()))
        {
            (w, ProbeState::Normal)
        } else {
            self.probe_non_compulsory(pos, true)?
        };
        if wdl == Wdl::Draw {
            return Some((Wdl::Draw, 0, 0));
        }
        let base_abs = dtz_before_zeroing(wdl);
        let us_pieces = pos.by_color(us);
        let us_pawns = us_pieces & pos.by_role(Role::Pawn);

        if state == ProbeState::ZeroingBestMove || us_pieces == us_pawns {
            return Some((wdl, base_abs, base_abs));
        }

        // Winning side: check for a winning non-capture pawn move (DTZ = 1)
        // before reporting a threat move (DTZ = 2), since a position may have
        // both a winning threat and a faster winning pawn push.
        if wdl >= Wdl::CursedWin && us_pawns.any() {
            for &m in pos.legal_moves_only().as_slice() {
                if !pos.is_capture(m) && pos.role_at(m.from()) == Some(Role::Pawn) {
                    let after = pos.play(m);
                    let child_wdl = if S::FORMAT.captures_compulsory {
                        self.probe_wdl_cached(&after, after.key(), false)
                            .or_else(|| {
                                self.probe_compulsory_captures(&after, Wdl::Loss, Wdl::Win, true)
                                    .map(|(w, _)| w)
                            })?
                    } else {
                        self.probe_wdl_cached(&after, after.key(), false)?
                    };
                    let v = -child_wdl;
                    if v == wdl {
                        return Some((wdl, base_abs, base_abs));
                    }
                }
            }
        }
        if state == ProbeState::Threat && wdl >= Wdl::CursedWin {
            return Some((wdl, base_abs + 1, base_abs + 1));
        }

        match self.store.probe_dtz_raw(pos, wdl)? {
            RawDtz::Value {
                lower_plies,
                upper_plies,
            } => {
                if S::FORMAT.captures_compulsory
                    && wdl == Wdl::Loss
                    && lower_plies > 0
                    && is_antichess_loss_in_one(pos)
                {
                    return Some((Wdl::Loss, base_abs, base_abs));
                }
                Some((wdl, base_abs + lower_plies, base_abs + upper_plies))
            }
            RawDtz::ChangeStm => {
                if !allow_change_stm {
                    return None;
                }
                let winning = wdl >= Wdl::CursedWin;
                let mut best: Option<(u32, u32)> = if winning {
                    None
                } else {
                    Some((base_abs, base_abs))
                };
                for &m in pos.legal_moves_only().as_slice() {
                    if pos.zeroes(m) {
                        continue;
                    }
                    let after = pos.play(m);
                    if S::FORMAT.captures_compulsory
                        && !after.has_pseudo_capture()
                        && !after.has_quiet_move()
                    {
                        // `after` is an immediate Antichess stalemate win for
                        // `!us`, so `m` loses in 1 ply (`DTZ = -1`). For
                        // winning `wdl` this move is losing; for losing `wdl`,
                        // `best` already starts at `(base_abs, base_abs)`.
                        continue;
                    }
                    let child_key = after.key();
                    let child_wdl = self.probe_wdl_cached(&after, child_key, false)?;
                    if (-child_wdl).signum() != wdl.signum() {
                        continue;
                    }
                    if !S::FORMAT.captures_compulsory
                        && winning
                        && after.is_check()
                        && after.legal_moves_only().as_slice().is_empty()
                    {
                        best = Some((1, 1));
                        if wdl == Wdl::Win {
                            break;
                        }
                        continue;
                    }
                    let (c_wdl, c_lower, c_upper) = if let Some(hit) = self.dtz_cache_get(child_key)
                    {
                        hit?
                    } else {
                        let found = self.probe_dtz_uncached(&after, Some(child_wdl), false);
                        self.dtz_cache_put(child_key, found);
                        found?
                    };
                    if (-c_wdl).signum() != wdl.signum() {
                        continue;
                    }
                    let m_lower = c_lower + 1;
                    let m_upper = c_upper + 1;
                    best = match best {
                        None => Some((m_lower, m_upper)),
                        Some((b_lower, b_upper)) if winning => {
                            Some((b_lower.min(m_lower), b_upper.min(m_upper)))
                        }
                        Some((b_lower, b_upper)) => {
                            Some((b_lower.max(m_lower), b_upper.max(m_upper)))
                        }
                    };
                }
                let (lower, upper) = best?;
                Some((wdl, lower, upper))
            }
        }
    }

    /// Evaluates whether a known WDL verdict refutes `pos` for the attacker,
    /// probing cached DTZ only when WDL says the attacker wins and either the
    /// 50-move counter is high enough to risk a 50-move draw or a tight move
    /// bound is active.
    #[inline]
    pub fn eval_refutation_cached<K: Kind>(
        &self,
        pos: &Position<K>,
        key: u64,
        wdl: Wdl,
        attacking: bool,
        halfmoves: u32,
        bound: Option<u32>,
    ) -> Refutation {
        self.refutation_cached(pos, key, wdl, attacking, halfmoves, bound, false)
    }

    /// A defence can end the proof by reaching a tablebase win. In that
    /// mode allow that last ply when comparing DTZ to the move bound.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn refutation_cached<K: Kind>(
        &self,
        pos: &Position<K>,
        key: u64,
        wdl: Wdl,
        attacking: bool,
        halfmoves: u32,
        bound: Option<u32>,
        tablebase_wins: bool,
    ) -> Refutation {
        if !wdl_wins(wdl, attacking) {
            return Refutation::Always;
        }
        let check_fifty = halfmoves >= DTZ_FIFTY_MIN_COUNTER;
        let check_bound = bound.is_some_and(|rem| rem <= DTZ_BOUND_MAX_REMAINING);
        if !self.has_dtz() || (!check_fifty && !check_bound) {
            return Refutation::None;
        }
        let Some((dtz_wdl, lower, _)) = self.probe_dtz_bounds_cached(pos, key, Some(wdl)) else {
            return Refutation::None;
        };
        dtz_refutes(
            dtz_wdl,
            lower,
            attacking,
            halfmoves,
            bound.is_some(),
            bound.unwrap_or(0),
            S::MOVES_LOSE || tablebase_wins,
        )
    }

    /// Whether `pos` (already known to be a WDL win for the attacker) is
    /// guaranteed by DTZ to win within the 50-move rule from `halfmoves`.
    #[inline(always)]
    pub(crate) fn can_playout_dtz<K: Kind>(
        &self,
        pos: &Position<K>,
        key: u64,
        wdl: Wdl,
        attacking: bool,
        halfmoves: u32,
    ) -> bool {
        halfmoves == 0
            || self
                .probe_dtz_bounds_cached(pos, key, Some(wdl))
                .is_some_and(|(dtz_wdl, _, upper)| {
                    dtz_wins_within_fifty(dtz_wdl, upper, attacking, halfmoves)
                })
    }

    /// The verdict for a position the caller knows the tables should hold:
    /// an error, not a missing verdict, where they cannot give one.
    pub fn probe_held(&self, pos: &S) -> Result<Verdict, String> {
        let board = Position::<S::DefaultKind>::of(pos);
        match self.probe_wdl_uncached(&board, false) {
            Some(Wdl::Win) => Ok(Verdict::Win),
            Some(Wdl::Loss) => Ok(Verdict::Loss),
            Some(_) => Ok(Verdict::Other),
            None => Err("no tablebase verdict".to_string()),
        }
    }

    /// WDL verdict at a zeroing boundary (`halfmoves == 0`, no castling
    /// rights), used for `--tablebase-wins` leaves and proof walking.
    pub fn probe(&self, pos: &S) -> Option<Verdict> {
        let pieces = pos.board().occupied().count();
        if pieces > self.max_pieces() || pos.halfmoves() != 0 || pos.castles().any() {
            return None;
        }
        let board = Position::<S::DefaultKind>::of(pos);
        let mut wdl = self.probe_wdl_cached(&board, board.key(), false);
        if wdl.is_none() && S::FORMAT.one_king {
            // A proof before version 4 can end at a capture that wins, whatever is missing.
            wdl = self.probe_non_compulsory(&board, false).map(|(wdl, _)| wdl);
        }
        match wdl? {
            Wdl::Win => Some(Verdict::Win),
            Wdl::Loss => Some(Verdict::Loss),
            _ => Some(Verdict::Other),
        }
    }

    /// The verdict that ends a proof's line (`chess::format::Verdicts`), with the
    /// tables that it takes: none but for a win or a loss.
    pub fn decides<K: Kind>(&self, pos: &Position<K>) -> Option<Decided> {
        let pieces = pos.pieces();
        if pieces as usize > self.max_pieces() {
            return None;
        }
        let win = match self.probe_wdl_cached(pos, pos.key(), false)? {
            Wdl::Win => true,
            Wdl::Loss => false,
            _ => return None,
        };
        let unnamed = if S::MOVES_LOSE {
            // Antichess's proofs name none.
            self.whole
        } else {
            self.whole.min(UNNAMED)
        };
        let mut ends = Ends {
            pieces: pieces.min(unnamed) as usize,
            endings: Vec::new(),
        };
        let has = takes(pos, unnamed, &mut |ending| {
            ends.name(ending);
            self.has_material_key(ending)
        });
        has.then_some(Decided { win, ends })
    }

    /// Returns a DTZ-optimal winning move for `pos` when DTZ tables are loaded,
    /// filtering by WDL (and taking instant wins or winning zeroing moves
    /// immediately) before probing DTZ only on the remaining quiet candidates.
    pub fn best_dtz_move(&self, pos: &S) -> Option<Move> {
        if !self.has_dtz() || pos.castles().any() {
            return None;
        }
        let board = Position::<S::DefaultKind>::of(pos);
        let us = board.turn();
        let mut zeroing_win: Option<crate::board::Move> = None;
        let mut quiet_wins: Vec<(crate::board::Move, Position<S::DefaultKind>)> = Vec::new();
        for &m in board.legal_moves_only().as_slice() {
            let after = board.play(m);
            let after_moves = after.count();
            if matches!(after.ending(after_moves), crate::chess::Ending::Won(winner) if winner == us)
            {
                return Some(board.to_shakmaty(m));
            }
            if after.pieces() as usize > self.max_pieces() || after.has_castling() {
                continue;
            }
            let Some(wdl) = self.probe_wdl_cached(&after, after.key(), false) else {
                continue;
            };
            if wdl != Wdl::Loss {
                continue;
            }
            if after.halfmoves() == 0 {
                if board.is_capture(m) {
                    return Some(board.to_shakmaty(m));
                }
                if zeroing_win.is_none() {
                    zeroing_win = Some(m);
                }
            } else {
                quiet_wins.push((m, after));
            }
        }
        if let Some(m) = zeroing_win {
            return Some(board.to_shakmaty(m));
        }
        if quiet_wins.len() == 1 {
            return Some(board.to_shakmaty(quiet_wins[0].0));
        }
        let mut best: Option<(u32, u32, crate::board::Move)> = None;
        for (m, after) in quiet_wins {
            let Some((wdl, lower, upper)) =
                self.probe_dtz_bounds_cached(&after, after.key(), Some(Wdl::Loss))
            else {
                continue;
            };
            if wdl != Wdl::Loss {
                continue;
            }
            if best.is_none_or(|(b_upper, b_lower, _)| (upper, lower) < (b_upper, b_lower)) {
                best = Some((upper, lower, m));
            }
        }
        best.map(|(_, _, m)| board.to_shakmaty(m))
    }

    /// Returns a winning legal move from a tablebase-won position: the
    /// DTZ-optimal move when DTZ tables are loaded, otherwise an immediate
    /// winning move or a move into a WDL-lost child (preferring a zeroing
    /// move so 50-move progress is preserved).
    pub fn best_winning_move(&self, pos: &S) -> Option<Move> {
        if let Some(m) = self.best_dtz_move(pos) {
            return Some(m);
        }
        let board = Position::<S::DefaultKind>::of(pos);
        let us = board.turn();
        let mut fallback = None;
        for &m in board.legal_moves_only().as_slice() {
            let after = board.play(m);
            let after_moves = after.count();
            if matches!(after.ending(after_moves), crate::chess::Ending::Won(winner) if winner == us)
            {
                return Some(board.to_shakmaty(m));
            }
            if after.pieces() as usize <= self.max_pieces()
                && !after.has_castling()
                && self.probe_wdl_cached(&after, after.key(), false) == Some(Wdl::Loss)
            {
                if after.halfmoves() == 0 {
                    return Some(board.to_shakmaty(m));
                }
                if fallback.is_none() {
                    fallback = Some(m);
                }
            }
        }
        fallback.map(|m| board.to_shakmaty(m))
    }
}

impl Syzygy<Antichess> {
    /// Whether the exact WDL table for `pos`'s material is loaded.
    #[inline(always)]
    pub fn has_material(&self, pos: &Position<Anti>) -> bool {
        self.has_material_key(pos.material_key())
    }

    /// Probes Antichess WDL through the lock-free cache, using the direct
    /// quiet fast path on `<= 5`-piece positions.
    #[inline]
    pub fn probe_antichess_wdl(&self, pos: &Position<Anti>, key: u64, quiet: bool) -> Option<Wdl> {
        self.probe_wdl_cached(pos, key, quiet)
    }

    /// Whether the loaded WDL tables prove the attacker cannot win from `pos`
    /// at any 50-move counter, where `attacking` is `pos.turn() == attacker`.
    #[inline]
    pub fn refutes(&self, pos: &Position<Anti>, key: u64, attacking: bool) -> bool {
        self.probe_wdl_cached(pos, key, false)
            .is_some_and(|wdl| !wdl_wins(wdl, attacking))
    }

    /// Like [`Self::refutes`], when the caller already verified `!pos.has_capture()`.
    #[inline]
    pub fn refutes_quiet(&self, pos: &Position<Anti>, key: u64, attacking: bool) -> bool {
        self.probe_wdl_cached(pos, key, true)
            .is_some_and(|wdl| !wdl_wins(wdl, attacking))
    }
}

/// Whether every legal move from a quiet losing Antichess position either
/// zeroes (pawn move) or leaves the opponent stalemated, so its true DTZ is
/// 1 ply even when `.gtbz` stores a don't-care / `plies >= 2` value.
fn is_antichess_loss_in_one<K: Kind>(pos: &Position<K>) -> bool {
    if pos.by_role(Role::Pawn).is_empty() {
        return false;
    }
    for &m in pos.legal_moves_only().as_slice() {
        if pos.zeroes(m) {
            continue;
        }
        let after = pos.play(m);
        if after.has_pseudo_capture() || after.has_quiet_move() {
            return false;
        }
    }
    true
}

#[inline(always)]
fn dtz_before_zeroing(wdl: Wdl) -> u32 {
    match wdl {
        Wdl::Loss | Wdl::Win => 1,
        Wdl::BlessedLoss | Wdl::CursedWin => 101,
        Wdl::Draw => 0,
    }
}

/// Whether `wdl` is an unconditional win for the attacker (`Win` when the
/// attacker is to move, `Loss` when the defender is).
#[inline(always)]
pub fn wdl_wins(wdl: Wdl, attacking: bool) -> bool {
    (attacking && wdl == Wdl::Win) || (!attacking && wdl == Wdl::Loss)
}

/// Maximum plies a forced win within `remaining` attacker moves can take.
#[inline(always)]
pub fn max_win_plies(remaining: u32, attacking: bool, can_end_on_reply: bool) -> u32 {
    remaining
        .saturating_mul(2)
        .saturating_add(u32::from(can_end_on_reply))
        .saturating_sub(u32::from(attacking))
}

/// Whether DTZ lower bound `lower` (and `wdl`) refutes a position for the
/// attacker, either unconditionally (WDL non-win or `lower > max_win_plies`)
/// or from `halfmoves` upward (`halfmoves + lower > 100`).
#[inline(always)]
pub fn dtz_refutes(
    wdl: Wdl,
    lower: u32,
    attacking: bool,
    halfmoves: u32,
    bounded: bool,
    remaining: u32,
    can_end_on_reply: bool,
) -> Refutation {
    if !wdl_wins(wdl, attacking) {
        return Refutation::Always;
    }
    if bounded && lower > max_win_plies(remaining, attacking, can_end_on_reply) {
        return Refutation::Always;
    }
    if halfmoves > 0 && halfmoves.saturating_add(lower) > 100 {
        return Refutation::Fifty;
    }
    Refutation::None
}

/// Whether DTZ upper bound `upper` guarantees the attacker wins within the
/// 50-move rule from `halfmoves`.
#[inline(always)]
pub fn dtz_wins_within_fifty(wdl: Wdl, upper: u32, attacking: bool, halfmoves: u32) -> bool {
    wdl_wins(wdl, attacking) && (halfmoves == 0 || halfmoves.saturating_add(upper) <= 100)
}

#[inline(always)]
fn wdl_tag(wdl: Wdl) -> u64 {
    match wdl {
        Wdl::Loss => TAG_LOSS,
        Wdl::BlessedLoss => TAG_BLESSED,
        Wdl::Draw => TAG_DRAW,
        Wdl::CursedWin => TAG_CURSED,
        Wdl::Win => TAG_WIN,
    }
}

#[inline(always)]
fn tag_wdl(tag: u64) -> Option<Wdl> {
    match tag {
        TAG_LOSS => Some(Wdl::Loss),
        TAG_BLESSED => Some(Wdl::BlessedLoss),
        TAG_DRAW => Some(Wdl::Draw),
        TAG_CURSED => Some(Wdl::CursedWin),
        TAG_WIN => Some(Wdl::Win),
        _ => None,
    }
}

/// Table files in memory, by name, for the tables to read as if from a
/// directory: the browser build's, which has no files. Also implements
/// `shakmaty_syzygy::filesystem::Filesystem` so the independent proof checker
/// can read the same in-memory files.
#[derive(Default)]
pub struct Memory {
    files: HashMap<PathBuf, Arc<[u8]>>,
}

impl Memory {
    /// The directory the files appear in.
    pub const ROOT: &'static str = "/tables";

    pub fn add(&mut self, name: &str, bytes: Vec<u8>) {
        self.files
            .insert(Path::new(Memory::ROOT).join(name), bytes.into());
    }

    fn file(&self, path: &Path) -> io::Result<&Arc<[u8]>> {
        self.files
            .get(path)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, path.display().to_string()))
    }
}

impl Filesystem for Memory {
    fn regular_file_size(&self, path: &Path) -> io::Result<u64> {
        Ok(self.file(path)?.len() as u64)
    }

    fn read_dir(&self, _path: &Path) -> io::Result<Vec<PathBuf>> {
        Ok(self.files.keys().cloned().collect())
    }

    fn open(&self, path: &Path) -> io::Result<Box<dyn RandomAccessFile>> {
        Ok(Box::new(MemoryFile(self.file(path)?.clone())))
    }
}

struct MemoryFile(Arc<[u8]>);

impl RandomAccessFile for MemoryFile {
    fn read_at(&self, buf: &mut [u8], offset: u64, _hint: ReadHint) -> io::Result<usize> {
        let start = (offset as usize).min(self.0.len());
        let length = buf.len().min(self.0.len() - start);
        buf[..length].copy_from_slice(&self.0[start..start + length]);
        Ok(length)
    }
}

#[cfg(all(test, any(unix, windows)))]
mod tests {
    use std::path::{Path, PathBuf};

    use shakmaty::Chess;
    use shakmaty::variant::Antichess;
    use shakmaty_syzygy::Wdl;

    use super::native::{ANTICHESS_FORMAT, CHESS_FORMAT, parse_filename};
    use super::{
        Refutation, Syzygy, Tablebase, dir_has_files, dir_has_wdl, dtz_refutes,
        dtz_wins_within_fifty, max_win_plies, wdl_wins,
    };

    fn directory(name: &str) -> PathBuf {
        let directory =
            std::env::temp_dir().join(format!("provari-tb-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        directory
    }

    fn table(directory: &Path, name: &str) {
        std::fs::write(directory.join(name), [0; 16]).unwrap();
    }

    #[test]
    fn dtz_playout_limits_across_games() {
        use crate::board::Atom;
        use crate::chess::position::{Anti, Chess960, Kind, Position, Standard};
        use crate::chess::{Aid, Rules, parse_fen};
        use crate::dfpn::Dfpn;
        use crate::variant;
        use shakmaty::{Color, FromSetup};

        fn check<K, R>(
            extension: &str,
            lone_attacker: bool,
            attach: impl for<'a> Fn(&mut Dfpn<'a, R>, &'a Syzygy<K::Shakmaty>),
        ) where
            K: Kind<Shakmaty: super::Variant + FromSetup>,
            R: Rules<Board = Position<K>, Pos = K::Shakmaty>,
        {
            // Seed a win for either material balance to test the decision
            // to play it out. Only the directory and cache are needed.
            let mut files = super::Memory::default();
            for suffix in ["w", "z"] {
                files.add(&format!("KRvK.{extension}{suffix}"), vec![0; 16]);
            }
            let tb = Syzygy::<K::Shakmaty>::from_memory(files.into()).unwrap();
            for (fen, auto_interior) in [
                ("7k/8/8/8/8/8/R7/4K3 w - - 0 1", true),
                ("6kr/8/8/8/8/8/8/K7 w - - 0 1", lone_attacker),
            ] {
                let pos = Position::<K>::of(&parse_fen(fen).unwrap());
                tb.wdl_cache_put(pos.key(), Some(Wdl::Win));
                for (level, cap, bound, expected) in [
                    (0, None, None, true),
                    (1, None, None, auto_interior),
                    (1, Some(3), None, true),
                    (1, Some(2), None, false),
                    (0, Some(0), None, false),
                    (0, Some(3), Some(20), false),
                ] {
                    let mut search = Dfpn::<R>::for_rules(Color::White, (1, 1), 1).unwrap();
                    attach(&mut search, &tb);
                    search.set_bound(bound);
                    search.set_tablebase_playout(cap);
                    // Stop at the first attacker node, before selecting a move.
                    search.set_limit(1);
                    let remaining = bound.unwrap_or(u32::MAX);
                    let value =
                        R::Aid::settle(&mut search, &pos, pos.key(), true, remaining, level);
                    assert_eq!(
                        search.nodes,
                        u64::from(expected),
                        "{} {fen} {level} {cap:?} {bound:?}",
                        R::NAME
                    );
                    assert!(value.is_none());
                    assert!(search.proof(pos.key(), 0).is_none());
                }
            }
        }

        check::<Standard, variant::Chess>("rtb", false, |s, tb| s.aid().set_tablebase(tb));
        check::<Chess960, variant::Chess960>("rtb", false, |s, tb| s.aid().set_tablebase(tb));
        check::<Atom, variant::Atomic>("atb", false, |s, tb| s.aid().set_tablebase(tb));
        check::<Anti, variant::Antichess>("stb", true, |s, tb| s.aid().set_syzygy(tb));
    }

    #[test]
    fn opens_tables_from_several_directories() {
        let small = directory("small");
        let large = directory("large");
        let empty = directory("empty");
        table(&small, "KQvK.atbw");
        table(&small, "KQvK.atbz");
        table(&large, "KQRvKQR.atbw");
        let list = |directories: &[&Path]| std::env::join_paths(directories).unwrap();
        let open = |directories: &[&Path]| Tablebase::open(Path::new(&list(directories)));
        let opened = open(&[&small]).unwrap();
        assert_eq!(opened.max_pieces(), 3);
        assert_eq!(opened.count, 1);
        assert_eq!(opened.dtz_count, 1);
        assert_eq!(opened.max_dtz_pieces(), 3);
        let both = open(&[&small, &large]).unwrap();
        assert_eq!(both.max_pieces(), 6);
        assert_eq!(both.count, 2);
        assert_eq!(both.dtz_count, 1);
        let error = open(&[&small, &empty]).err().unwrap().to_string();
        assert!(error.contains("no Atomic tables"), "{error}");
        assert!(error.contains(&empty.display().to_string()), "{error}");
        let missing = small.join("missing");
        let error = open(&[&missing]).err().unwrap().to_string();
        assert!(error.contains(&missing.display().to_string()), "{error}");
        for directory in [small, large, empty] {
            let _ = std::fs::remove_dir_all(directory);
        }
    }

    #[test]
    fn opens_chess_wdl_and_separate_dtz_directories() {
        let wdl = directory("chess-wdl");
        let dtz = directory("chess-dtz");
        table(&wdl, "KBNvK.rtbw");
        table(&dtz, "KBNvK.rtbz");
        assert!(dir_has_wdl::<Chess>(&wdl).unwrap());
        assert!(!dir_has_wdl::<Chess>(&dtz).unwrap());
        assert!(dir_has_files::<Chess>(&dtz).unwrap());
        let syz = Syzygy::<Chess>::open_dirs(&[wdl.clone(), dtz.clone()]).unwrap();
        assert_eq!(syz.count, 1);
        assert_eq!(syz.dtz_count, 1);
        assert_eq!(syz.max_pieces(), 4);
        assert_eq!(syz.max_dtz_pieces(), 4);
        let err = Syzygy::<Chess>::open_dirs(std::slice::from_ref(&dtz)).unwrap_err();
        assert!(err.contains("no chess Syzygy WDL tables"), "{err}");
        for dir in [wdl, dtz] {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn parses_variant_extensions_and_material_keys() {
        assert_eq!(
            parse_filename(CHESS_FORMAT, Path::new("KBNvK.rtbw")).map(|(p, _, d)| (p, d)),
            Some((4, false))
        );
        assert_eq!(
            parse_filename(CHESS_FORMAT, Path::new("KBNvK.rtbz")).map(|(p, _, d)| (p, d)),
            Some((4, true))
        );
        assert_eq!(parse_filename(CHESS_FORMAT, Path::new("KBNvK.atbw")), None);
        assert_eq!(
            parse_filename(ANTICHESS_FORMAT, Path::new("KPvK.gtbw")).map(|(p, _, d)| (p, d)),
            Some((3, false))
        );
        assert_eq!(
            parse_filename(ANTICHESS_FORMAT, Path::new("BBBBvB.stbw")).map(|(p, _, d)| (p, d)),
            Some((5, false))
        );
        assert_eq!(
            parse_filename(ANTICHESS_FORMAT, Path::new("BBBBvB.stbz")).map(|(p, _, d)| (p, d)),
            Some((5, true))
        );
        assert_eq!(
            parse_filename(ANTICHESS_FORMAT, Path::new("KPvK.stbw")),
            None
        );
        assert_eq!(
            parse_filename(ANTICHESS_FORMAT, Path::new("KPvK.stbz")),
            None
        );
    }

    #[test]
    fn dtz_rounding_and_bounds_are_conservative() {
        // At halfmoves=1, Rounded(99) means true DTZ is 99 or 100 -> 100 or 101:
        // neither refuted nor guaranteed to win within 50 moves.
        assert_eq!(
            dtz_refutes(Wdl::Win, 99, true, 1, false, u32::MAX, false),
            Refutation::None
        );
        assert!(!dtz_wins_within_fifty(Wdl::Win, 100, true, 1));
        // At halfmoves=2, 2 + 99 = 101 > 100 -> refuted under 50-move rule!
        assert_eq!(
            dtz_refutes(Wdl::Win, 99, true, 2, false, u32::MAX, false),
            Refutation::Fifty
        );
        // At halfmoves=0, Wdl::Win is always a win within 50 moves.
        assert!(dtz_wins_within_fifty(Wdl::Win, 100, true, 0));

        // Move-bound pruning: mate in 1 (remaining=1) allows 1 ply for attacker
        // and 2 plies for defender. Add one if a defence can end the proof.
        assert_eq!(max_win_plies(0, false, false), 0);
        assert_eq!(max_win_plies(0, false, true), 1);
        assert_eq!(max_win_plies(1, true, false), 1);
        assert_eq!(max_win_plies(1, false, false), 2);
        assert_eq!(max_win_plies(1, true, true), 2);
        assert_eq!(max_win_plies(1, false, true), 3);
        assert_eq!(
            dtz_refutes(Wdl::Win, 2, true, 0, true, 1, false),
            Refutation::Always
        );
        assert_eq!(
            dtz_refutes(Wdl::Win, 1, true, 0, true, 1, false),
            Refutation::None
        );
        assert_eq!(
            dtz_refutes(Wdl::Win, 2, true, 0, true, 1, true),
            Refutation::None
        );
        assert_eq!(
            dtz_refutes(Wdl::Win, 3, true, 0, true, 1, true),
            Refutation::Always
        );

        for (wdl, att, def) in [
            (Wdl::Loss, false, true),
            (Wdl::BlessedLoss, false, false),
            (Wdl::Draw, false, false),
            (Wdl::CursedWin, false, false),
            (Wdl::Win, true, false),
        ] {
            assert_eq!(wdl_wins(wdl, true), att);
            assert_eq!(wdl_wins(wdl, false), def);
        }
        let _ = std::any::type_name::<Antichess>();
    }

    #[test]
    fn opens_and_probes_sixteen_byte_single_value_table() {
        // Minimal 16-byte Antichess KvB.stbw table where both sides store
        // FLAG_SINGLE_VALUE (0x80) with value 4 (Wdl::Win), matching real 2p
        // Syzygy single-value tables whose 64-byte data alignment exceeds 16.
        let mut mem = super::Memory::default();
        let mut stbw = [0u8; 16];
        stbw[0..4].copy_from_slice(&ANTICHESS_FORMAT.pawnless_wdl_magic.unwrap());
        stbw[4] = 1; // LAYOUT_SPLIT (asymmetric, pawnless)
        stbw[5] = 0x00; // order[0] = 0 for both sides
        // Piece nibbles: low = side 0 (wK=6, bB=8|3=11), high = side 1 (same)
        stbw[6] = 0x66;
        stbw[7] = 0xBB;
        // Side 0: SINGLE_VALUE, Wdl::Win (4); Side 1: SINGLE_VALUE, Wdl::Win (4)
        stbw[8] = 0x80;
        stbw[9] = 4;
        stbw[10] = 0x80;
        stbw[11] = 4;
        mem.add("KvB.stbw", stbw.to_vec());

        let syz = Syzygy::<Antichess>::from_memory(std::sync::Arc::new(mem)).unwrap();
        let pos: Antichess = crate::chess::parse_fen("5b2/8/8/6K1/8/8/8/8 b - - 0 1").unwrap();
        let board = crate::chess::position::Position::<crate::chess::position::Anti>::of(&pos);
        assert_eq!(syz.probe_wdl_uncached(&board, false), Some(Wdl::Win));
        // An available verdict is useful for search, but cannot license all
        // two-piece stops. The reader can still follow an old proof.
        assert_eq!(crate::lines::Verdicts::verdict(&syz, &pos), Some(true));
        assert_eq!(syz.proof_verdict(&pos), None);
    }

    fn synth_pawnful_single_value_wdl(pieces: &[u8], pp: bool, values: [u8; 2]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&ANTICHESS_FORMAT.wdl_magic);
        buf.push(3); // LAYOUT_SPLIT | LAYOUT_HAS_PAWNS
        for _file in 0..4 {
            buf.push(0x00); // order[0] = 0 for both sides
            if pp {
                buf.push(0x11); // order[1] = 1 for both sides
            }
            for &p in pieces {
                buf.push(p | (p << 4));
            }
        }
        if buf.len() & 1 != 0 {
            buf.push(0);
        }
        for _file in 0..4 {
            for &value in &values {
                buf.push(0x80);
                buf.push(value);
            }
        }
        let aligned = ((buf.len().saturating_sub(1)) / 64 + 1) * 64 + 16;
        buf.resize(aligned, 0);
        buf
    }

    fn synth_pawnful_single_value_dtz(pieces: &[u8], pp: bool, flags: u8) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&ANTICHESS_FORMAT.dtz_magic);
        buf.push(3); // LAYOUT_SPLIT | LAYOUT_HAS_PAWNS
        for _file in 0..4 {
            buf.push(0x00);
            if pp {
                buf.push(0x11);
            }
            buf.extend_from_slice(pieces);
        }
        if buf.len() & 1 != 0 {
            buf.push(0);
        }
        for _file in 0..4 {
            buf.push(flags);
            buf.push(0);
        }
        let aligned = ((buf.len().saturating_sub(1)) / 64 + 1) * 64 + 16;
        buf.resize(aligned, 0);
        buf
    }

    fn synth_pawnful_mapped_loss_one_dtz(pieces: &[u8], pp: bool) -> Vec<u8> {
        // Minimal valid non-SINGLE_VALUE `.gtbz` whose file 1 stores
        // `FLAG_MAPPED` with `loss_map = [1]` (res=1 -> 2 plies -> lower=3,
        // upper=4), reproducing the exact `KKPvBP`/`KRPvBP` stalemate-loss
        // encoding in real Giveaway DTZ tables.
        let mut buf = Vec::new();
        buf.extend_from_slice(&ANTICHESS_FORMAT.dtz_magic);
        buf.push(3); // LAYOUT_SPLIT | LAYOUT_HAS_PAWNS
        for _file in 0..4 {
            buf.push(0x00);
            if pp {
                buf.push(0x11);
            }
            buf.extend_from_slice(pieces);
        }
        if buf.len() & 1 != 0 {
            buf.push(0);
        }
        // File 0: SINGLE_VALUE
        buf.extend_from_slice(&[0x80, 0x00]);
        // File 1: non-SINGLE_VALUE, FLAG_MAPPED (0x02), 1-symbol leaf outputting 0
        buf.push(0x02); // flags: FLAG_MAPPED, FLAG_STM=0, FLAG_LOSS_PLIES=0
        buf.push(6); // block_shift = 6 (64 B block)
        buf.push(24); // span_shift = 24 (span = 16M > tb_size -> sparse_index_size = 1)
        buf.push(0); // padding
        buf.extend_from_slice(&1u32.to_le_bytes()); // blocks_num = 1
        buf.push(1); // max_sym_len = 1
        buf.push(1); // min_sym_len = 1
        buf.extend_from_slice(&0u16.to_le_bytes()); // lowest_sym[0] = 0
        buf.extend_from_slice(&1u16.to_le_bytes()); // sym_count = 1
        buf.extend_from_slice(&[0x00, 0xF0, 0xFF, 0x00]); // btree[0] = [0, 0xFFF] + odd pad
        // Files 2..=3: SINGLE_VALUE
        buf.extend_from_slice(&[0x80, 0x00, 0x80, 0x00]);
        // dtz_map for file 1: Win=[0], Loss=[1], CursedWin=[0], BlessedLoss=[0]
        buf.extend_from_slice(&[1, 0, 1, 1, 1, 0, 1, 0]);
        if buf.len() & 1 != 0 {
            buf.push(0);
        }
        // sparse_index (1 entry * 6 B) + block_lengths (1 entry * 2 B)
        buf.extend_from_slice(&[0u8; 6]);
        buf.extend_from_slice(&0xFFFFu16.to_le_bytes());
        // 64-byte alignment + 1 data block (64 B) + 16 B trailer
        let data_start = (buf.len() + 0x3F) & !0x3F;
        buf.resize(data_start + 64 + 16, 0);
        buf
    }

    #[test]
    fn antichess_single_value_dtz_does_not_refute_stalemate_loss() {
        // Real `RBPPvP.gtbz` is an 80-byte FLAG_SINGLE_VALUE (`0x80 0x00`)
        // table. In `3r4/8/p7/P7/5p2/7b/8/8 b - - 0 33` (White `P@a5` blocked
        // by `p@a6`), every Black move loses immediately in 1 ply by stalemate.
        // Lower bound must be 1 (not 3), while upper stays conservatively 4.
        // Real `RBPPvP.gtbz` stores `RBPP` as White (`wP, bP, wP, wB, wR`), so
        // with Black holding `RBPP` to move (`flip = true`, `bside = false`),
        // `FLAG_STM = 0` matches directly without `ChangeStm`.
        let pieces = [0x09, 0x01, 0x01, 0x03, 0x04]; // bP, wP, wP, wB, wR (RBPPvP)
        let mut mem = super::Memory::default();
        mem.add(
            "RBPPvP.gtbw",
            synth_pawnful_single_value_wdl(&pieces, true, [0, 4]),
        );
        mem.add(
            "RBPPvP.gtbz",
            synth_pawnful_single_value_dtz(&pieces, true, 0x80),
        );
        let syz = Syzygy::<Antichess>::from_memory(std::sync::Arc::new(mem)).unwrap();
        let pos: Antichess = crate::chess::parse_fen("3r4/8/p7/P7/5p2/7b/8/8 b - - 0 33").unwrap();
        let board = crate::chess::position::Position::<crate::chess::position::Anti>::of(&pos);
        assert_eq!(syz.probe_wdl_uncached(&board, false), Some(Wdl::Loss));
        assert_eq!(
            syz.probe_dtz_bounds_uncached(&board, Some(Wdl::Loss)),
            Some((Wdl::Loss, 1, 4))
        );
        assert_eq!(
            syz.probe_dtz_bounds_cached(&board, board.key(), Some(Wdl::Loss)),
            Some((Wdl::Loss, 1, 4))
        );
        // Second call hits the 2-bit slack DTZ cache and must match exactly.
        assert_eq!(
            syz.probe_dtz_bounds_cached(&board, board.key(), Some(Wdl::Loss)),
            Some((Wdl::Loss, 1, 4))
        );
        assert_eq!(
            syz.eval_refutation_cached(&board, board.key(), Wdl::Loss, false, 0, Some(0)),
            Refutation::None
        );
        assert_eq!(
            syz.eval_refutation_cached(&board, board.key(), Wdl::Loss, false, 99, None),
            Refutation::None
        );
        assert!(dtz_wins_within_fifty(Wdl::Loss, 4, false, 96));
        assert!(!dtz_wins_within_fifty(Wdl::Loss, 4, false, 97));
    }

    #[test]
    fn antichess_winning_pawn_move_beats_threat_move_dtz() {
        // In `r1B5/8/8/2P5/8/8/8/8 w - - 0 1`, `1. Bc6` is a winning threat
        // (`1... Rxc6` leaves White stalemated, DTZ = 2), while `1. c6` is a
        // winning pawn push (`1... Rxc8`, DTZ = 1). Winning pawn moves must be
        // checked before `ProbeState::Threat` so halfmoves = 99 is not refuted.
        let mut mem = super::Memory::default();
        mem.add(
            "BPvR.gtbw",
            synth_pawnful_single_value_wdl(&[0x01, 0x03, 0x0C], false, [4, 0]),
        );
        mem.add(
            "BPvR.gtbz",
            synth_pawnful_single_value_dtz(&[0x01, 0x03, 0x0C], false, 0x80),
        );
        // RvP.gtbw: side 0 (R) loses (0), side 1 (P) wins (4).
        mem.add(
            "RvP.gtbw",
            synth_pawnful_single_value_wdl(&[0x09, 0x04], false, [0, 4]),
        );

        let syz = Syzygy::<Antichess>::from_memory(std::sync::Arc::new(mem)).unwrap();
        let pos: Antichess = crate::chess::parse_fen("r1B5/8/8/2P5/8/8/8/8 w - - 99 1").unwrap();
        let board = crate::chess::position::Position::<crate::chess::position::Anti>::of(&pos);
        assert_eq!(syz.probe_wdl_uncached(&board, false), Some(Wdl::Win));
        assert_eq!(
            syz.probe_dtz_bounds_uncached(&board, Some(Wdl::Win)),
            Some((Wdl::Win, 1, 1))
        );
        assert_eq!(
            syz.eval_refutation_cached(&board, board.key(), Wdl::Win, true, 99, None),
            Refutation::None
        );
    }

    #[test]
    fn antichess_changestm_stalemate_child_is_one_ply_loss() {
        // In `7k/7b/8/8/8/1p6/1P6/B7 b - - 0 1` (`KBPvBP`, `FLAG_STM` set so
        // Black-to-move triggers `RawDtz::ChangeStm`), every Black move leaves
        // White stalemated (immediate 1-ply loss, not 2 plies).
        let pieces = [0x01, 0x09, 0x06, 0x03, 0x0B]; // wP, bP, wK, wB, bB (KBPvBP)
        let mut mem = super::Memory::default();
        mem.add(
            "KBPvBP.gtbw",
            synth_pawnful_single_value_wdl(&pieces, true, [0, 4]),
        );
        mem.add(
            "KBPvBP.gtbz",
            // FLAG_SINGLE_VALUE | FLAG_STM -> ChangeStm for side 0 (KBP to move)
            synth_pawnful_single_value_dtz(&pieces, true, 0x81),
        );
        let syz = Syzygy::<Antichess>::from_memory(std::sync::Arc::new(mem)).unwrap();
        let pos: Antichess = crate::chess::parse_fen("7k/7b/8/8/8/1p6/1P6/B7 b - - 0 1").unwrap();
        let board = crate::chess::position::Position::<crate::chess::position::Anti>::of(&pos);
        assert_eq!(syz.probe_wdl_uncached(&board, false), Some(Wdl::Loss));
        assert_eq!(
            syz.probe_dtz_bounds_uncached(&board, Some(Wdl::Loss)),
            Some((Wdl::Loss, 1, 1))
        );
        assert_eq!(
            syz.eval_refutation_cached(&board, board.key(), Wdl::Loss, false, 0, Some(0)),
            Refutation::None
        );
        assert_eq!(
            syz.eval_refutation_cached(&board, board.key(), Wdl::Loss, false, 99, None),
            Refutation::None
        );
    }

    #[test]
    fn antichess_direct_gtbz_overrides_dont_care_on_one_ply_stalemate_loss() {
        // Non-SINGLE_VALUE `.gtbz` tables can fill 1-ply stalemate losses with
        // `res = 1` (`lower_plies = 2`, i.e. DTZ = -3..-4). `probe_dtz` must
        // return `(Loss, 1, 1)` when every move zeroes or stalemates the
        // opponent, while preserving the table value `(Loss, 3, 4)` when the
        // opponent still has moves after a quiet reply.
        let pieces = [0x01, 0x09, 0x06, 0x0B]; // wP, bP, wK, bB (KPvBP)
        let mut mem = super::Memory::default();
        mem.add(
            "KPvBP.gtbw",
            synth_pawnful_single_value_wdl(&pieces, true, [0, 4]),
        );
        mem.add(
            "KPvBP.gtbz",
            synth_pawnful_mapped_loss_one_dtz(&pieces, true),
        );
        let syz = Syzygy::<Antichess>::from_memory(std::sync::Arc::new(mem)).unwrap();

        // Trapped `B@a1` + blocked `P@b2`: every Black king move stalemates White.
        let stale: Antichess = crate::chess::parse_fen("7k/8/8/8/8/1p6/1P6/B7 b - - 0 1").unwrap();
        let stale_board =
            crate::chess::position::Position::<crate::chess::position::Anti>::of(&stale);
        assert_eq!(
            syz.probe_dtz_bounds_uncached(&stale_board, Some(Wdl::Loss)),
            Some((Wdl::Loss, 1, 1))
        );
        assert_eq!(
            syz.eval_refutation_cached(
                &stale_board,
                stale_board.key(),
                Wdl::Loss,
                false,
                0,
                Some(0)
            ),
            Refutation::None
        );

        // Free `B@b1` with `k@a8` (cannot reach `B@b1` or `P@b2` capture
        // squares): not a 1-ply stalemate loss, so the table's `(3, 4)` stands.
        let free: Antichess = crate::chess::parse_fen("k7/8/8/8/8/1p6/1P6/1B6 b - - 0 1").unwrap();
        let free_board =
            crate::chess::position::Position::<crate::chess::position::Anti>::of(&free);
        assert_eq!(
            syz.probe_dtz_bounds_uncached(&free_board, Some(Wdl::Loss)),
            Some((Wdl::Loss, 3, 4))
        );

        // Non-stalemated opponent where the only legal move (`1... Bb7`) creates
        // a 1-ply stalemate loss.
        let forcing_stale: Antichess =
            crate::chess::parse_fen("b7/8/1Pp5/2P5/8/8/8/8 b - - 0 1").unwrap();
        let forcing_board =
            crate::chess::position::Position::<crate::chess::position::Anti>::of(&forcing_stale);
        assert!(super::is_antichess_loss_in_one(&forcing_board));
    }

    #[test]
    fn antichess_dfpn_proves_stalemate_wins_with_dtz() {
        use crate::dfpn::Dfpn;
        use crate::variant;
        use shakmaty::Color;

        let mut mem = super::Memory::default();
        // 1. Single-value RBPPvP (every reply stalemates White, --most 1)
        let rbpp = [0x09, 0x01, 0x01, 0x03, 0x04];
        mem.add(
            "RBPPvP.gtbw",
            synth_pawnful_single_value_wdl(&rbpp, true, [0, 4]),
        );
        mem.add(
            "RBPPvP.gtbz",
            synth_pawnful_single_value_dtz(&rbpp, true, 0x80),
        );
        // 2. ChangeStm KBPvBP (--most 0)
        let kbpbp = [0x01, 0x09, 0x06, 0x03, 0x0B];
        mem.add(
            "KBPvBP.gtbw",
            synth_pawnful_single_value_wdl(&kbpbp, true, [0, 4]),
        );
        mem.add(
            "KBPvBP.gtbz",
            synth_pawnful_single_value_dtz(&kbpbp, true, 0x81),
        );
        // 3. Direct non-single-value KPvBP with loss_map=[1] (--most 0)
        let kpbp = [0x01, 0x09, 0x06, 0x0B];
        mem.add(
            "KPvBP.gtbw",
            synth_pawnful_single_value_wdl(&kpbp, true, [0, 4]),
        );
        mem.add("KPvBP.gtbz", synth_pawnful_mapped_loss_one_dtz(&kpbp, true));
        // 4. Threat + faster winning pawn push at halfmoves = 99 (`1. c6`)
        mem.add(
            "BPvR.gtbw",
            synth_pawnful_single_value_wdl(&[0x01, 0x03, 0x0C], false, [4, 0]),
        );
        mem.add(
            "BPvR.gtbz",
            synth_pawnful_single_value_dtz(&[0x01, 0x03, 0x0C], false, 0x80),
        );
        mem.add(
            "RvP.gtbw",
            synth_pawnful_single_value_wdl(&[0x09, 0x04], false, [0, 4]),
        );

        let syz = Syzygy::<Antichess>::from_memory(std::sync::Arc::new(mem)).unwrap();
        for (fen, most, expected_mate) in [
            ("3r4/8/p7/8/P4p2/7b/8/8 w - - 0 33", Some(1), 1),
            ("7k/7b/8/8/8/1p6/1P6/B7 b - - 0 1", Some(0), 0),
            ("7k/8/8/8/8/1p6/1P6/B7 b - - 0 1", Some(0), 0),
            ("7k/8/8/8/8/1p6/1P6/B7 b - - 99 1", None, 0),
            ("r1B5/8/8/2P5/8/8/8/8 w - - 99 1", None, 2),
        ] {
            let mut dfpn = Dfpn::<variant::Antichess>::for_rules(Color::White, (8, 8), 1).unwrap();
            dfpn.aid().set_syzygy(&syz);
            dfpn.set_bound(most);
            let pos: Antichess = crate::chess::parse_fen(fen).unwrap();
            let mate = dfpn.solve(&pos);
            assert_eq!(mate, Some(expected_mate), "{fen} (most={most:?})");
        }
    }

    fn assert_dtz_matches_oracle<S: super::Variant>(
        native: Option<(Wdl, u32, u32)>,
        oracle: Option<(Wdl, u32, u32)>,
        context: &str,
    ) {
        let (Some((nw, nl, nu)), Some((ow, ol, ou))) = (native, oracle) else {
            assert_eq!(native, oracle, "DTZ presence mismatch at {context}");
            return;
        };
        assert_eq!(nw, ow, "DTZ WDL mismatch at {context}");
        assert!(nl <= nu, "inverted DTZ bounds ({nl}..={nu}) at {context}");
        if S::FORMAT.captures_compulsory {
            // `provari` fixes four soundness bugs in `shakmaty-syzygy`'s
            // Antichess DTZ probing (single-value lower bound, winning pawn
            // before threat, ChangeStm stalemate child, and direct `.gtbz`
            // 1-ply stalemate loss), which can tighten bounds downward.
            assert!(
                nl <= ol && nu <= ou && ol - nl <= 2 && ou - nu <= 3,
                "Antichess DTZ mismatch at {context}: native={native:?}, oracle={oracle:?}"
            );
        } else {
            // Exact interval arithmetic in `ChangeStm` is move-order
            // independent, so `upper` may differ by at most 1 ply when a
            // position has both precise and rounded children of equal lower
            // bound; `lower` always matches identically.
            assert!(
                nl == ol && nu.abs_diff(ou) <= 1,
                "DTZ mismatch at {context}: native={native:?}, oracle={oracle:?}"
            );
        }
    }

    fn dtz_to_bounds(dtz: shakmaty_syzygy::MaybeRounded<shakmaty_syzygy::Dtz>) -> (Wdl, u32, u32) {
        let wdl = Wdl::from_dtz_after_zeroing(dtz);
        let lower = dtz.ignore_rounding().0.unsigned_abs();
        let upper = match dtz {
            shakmaty_syzygy::MaybeRounded::Precise(_) => lower,
            shakmaty_syzygy::MaybeRounded::Rounded(_) => lower.saturating_add(1),
        };
        (wdl, lower, upper)
    }

    fn next_u64(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state
    }

    fn cross_check_variant<S>(
        env_var: &str,
        make_random: impl Fn(&mut u64, usize) -> Option<S>,
        samples: usize,
    ) where
        S: super::Variant + shakmaty_syzygy::Syzygy + std::fmt::Debug,
    {
        use shakmaty::{Board, EnPassantMode};
        let path = std::env::var_os(env_var).unwrap_or_else(|| panic!("{env_var} not set"));
        let dirs: Vec<PathBuf> = std::env::split_paths(&path)
            .filter(|d| !d.as_os_str().is_empty())
            .collect();
        struct TestMmapFile(memmap2::Mmap);
        impl shakmaty_syzygy::filesystem::RandomAccessFile for TestMmapFile {
            fn read_at(
                &self,
                buf: &mut [u8],
                offset: u64,
                _: shakmaty_syzygy::filesystem::ReadHint,
            ) -> std::io::Result<usize> {
                let start = (offset as usize).min(self.0.len());
                let len = buf.len().min(self.0.len() - start);
                buf[..len].copy_from_slice(&self.0[start..start + len]);
                Ok(len)
            }
        }
        struct TestMmapFs;
        impl shakmaty_syzygy::filesystem::Filesystem for TestMmapFs {
            fn regular_file_size(&self, p: &Path) -> std::io::Result<u64> {
                Ok(std::fs::metadata(p)?.len())
            }
            fn read_dir(&self, p: &Path) -> std::io::Result<Vec<PathBuf>> {
                std::fs::read_dir(p)?.map(|e| Ok(e?.path())).collect()
            }
            fn open(
                &self,
                p: &Path,
            ) -> std::io::Result<Box<dyn shakmaty_syzygy::filesystem::RandomAccessFile>>
            {
                let f = std::fs::File::open(p)?;
                let m = unsafe { memmap2::Mmap::map(&f)? };
                Ok(Box::new(TestMmapFile(m)))
            }
        }
        let native = Syzygy::<S>::open_dirs(&dirs).unwrap();
        let mut oracle =
            shakmaty_syzygy::Tablebase::<S>::with_filesystem(std::sync::Arc::new(TestMmapFs));
        for dir in &dirs {
            oracle.add_directory(dir).unwrap();
        }
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut wdl_checked = 0usize;
        let mut dtz_checked = 0usize;
        let mut ep_checked = 0usize;
        let mut attempts = 0usize;
        let mut oracle_wdl_ns = 0u128;
        let mut native_wdl_ns = 0u128;
        let mut oracle_dtz_ns = 0u128;
        let mut native_dtz_ns = 0u128;
        while wdl_checked < samples && attempts < samples * 40 {
            attempts += 1;
            let Some(pos) = make_random(&mut rng, attempts) else {
                continue;
            };
            let _: &Board = pos.board();
            let board = crate::chess::position::Position::<S::DefaultKind>::of(&pos);
            if S::FORMAT.captures_compulsory
                && !board.has_pseudo_capture()
                && !native.has_material_key(board.material_key())
            {
                continue;
            }
            let t0 = std::time::Instant::now();
            let oracle_res = oracle.probe_wdl_after_zeroing(&pos);
            let oracle_dt = t0.elapsed().as_nanos();
            if S::FORMAT.captures_compulsory
                && matches!(
                    oracle_res,
                    Err(shakmaty_syzygy::SyzygyError::MissingTable { .. })
                )
            {
                continue;
            }
            oracle_wdl_ns += oracle_dt;
            let oracle_wdl = oracle_res.ok();
            let t1 = std::time::Instant::now();
            let native_wdl = native.probe_wdl_uncached(&board, false);
            native_wdl_ns += t1.elapsed().as_nanos();
            assert_eq!(
                native_wdl,
                oracle_wdl,
                "WDL mismatch at FEN {}",
                shakmaty::fen::Fen::from_position(&pos, EnPassantMode::Legal)
            );
            if !board.has_pseudo_capture() {
                let quiet_wdl = native.probe_wdl_uncached(&board, true);
                assert_eq!(
                    quiet_wdl,
                    oracle_wdl,
                    "quiet WDL mismatch at FEN {}",
                    shakmaty::fen::Fen::from_position(&pos, EnPassantMode::Legal)
                );
            }
            let cached_wdl = native.probe_wdl_cached(&board, board.key(), false);
            assert_eq!(cached_wdl, oracle_wdl, "cached WDL mismatch");
            if oracle_wdl.is_some() {
                wdl_checked += 1;
                if board.has_ep() {
                    ep_checked += 1;
                }
                if native.has_dtz() {
                    let t2 = std::time::Instant::now();
                    let oracle_dtz_res = oracle.probe_dtz(&pos);
                    let oracle_dtz_dt = t2.elapsed().as_nanos();
                    if !(S::FORMAT.captures_compulsory
                        && matches!(
                            oracle_dtz_res,
                            Err(shakmaty_syzygy::SyzygyError::MissingTable { .. })
                        ))
                    {
                        oracle_dtz_ns += oracle_dtz_dt;
                        let oracle_dtz = oracle_dtz_res.ok().map(dtz_to_bounds);
                        let t3 = std::time::Instant::now();
                        let native_dtz = native.probe_dtz_bounds_uncached(&board, native_wdl);
                        native_dtz_ns += t3.elapsed().as_nanos();
                        assert_dtz_matches_oracle::<S>(
                            native_dtz,
                            oracle_dtz,
                            &shakmaty::fen::Fen::from_position(&pos, EnPassantMode::Legal)
                                .to_string(),
                        );
                        let cached_dtz =
                            native.probe_dtz_bounds_cached(&board, board.key(), native_wdl);
                        assert_eq!(cached_dtz, native_dtz, "cached DTZ mismatch");
                        if oracle_dtz.is_some() {
                            dtz_checked += 1;
                        }
                    }
                }
                // Also step 1-2 legal moves from the position to test captures,
                // promotions, en passant, checkmates, stalemates, and ChangeStm.
                let moves = pos.legal_moves();
                if !moves.is_empty() {
                    let m = moves[(next_u64(&mut rng) as usize) % moves.len()];
                    let mut next = pos.clone();
                    next.play_unchecked(m);
                    let next_board = crate::chess::position::Position::<S::DefaultKind>::of(&next);
                    if S::FORMAT.captures_compulsory
                        && !next_board.has_pseudo_capture()
                        && !native.has_material_key(next_board.material_key())
                    {
                        continue;
                    }
                    let o_res = oracle.probe_wdl_after_zeroing(&next);
                    if S::FORMAT.captures_compulsory
                        && matches!(
                            o_res,
                            Err(shakmaty_syzygy::SyzygyError::MissingTable { .. })
                        )
                    {
                        continue;
                    }
                    let o_wdl = o_res.ok();
                    let n_wdl = native.probe_wdl_uncached(&next_board, false);
                    assert_eq!(
                        n_wdl,
                        o_wdl,
                        "child WDL mismatch at FEN {} after {m:?}",
                        shakmaty::fen::Fen::from_position(&next, EnPassantMode::Legal)
                    );
                    if native.has_dtz() && o_wdl.is_some() {
                        let o_dtz_res = oracle.probe_dtz(&next);
                        if !(S::FORMAT.captures_compulsory
                            && matches!(
                                o_dtz_res,
                                Err(shakmaty_syzygy::SyzygyError::MissingTable { .. })
                            ))
                        {
                            let o_dtz = o_dtz_res.ok().map(dtz_to_bounds);
                            let n_dtz = native.probe_dtz_bounds_uncached(&next_board, n_wdl);
                            assert_dtz_matches_oracle::<S>(
                                n_dtz,
                                o_dtz,
                                &format!(
                                    "{} after {m:?}",
                                    shakmaty::fen::Fen::from_position(&next, EnPassantMode::Legal)
                                ),
                            );
                        }
                    }
                }
            }
        }
        assert!(
            wdl_checked >= samples / 2,
            "too few checked positions: {wdl_checked} (attempts {attempts})"
        );
        eprintln!(
            "{env_var}: verified {wdl_checked} WDL ({:.2}x faster: native {} us vs oracle {} us), \
             {dtz_checked} DTZ ({:.2}x faster: native {} us vs oracle {} us), {ep_checked} EP",
            oracle_wdl_ns as f64 / native_wdl_ns.max(1) as f64,
            native_wdl_ns / 1000,
            oracle_wdl_ns / 1000,
            oracle_dtz_ns as f64 / native_dtz_ns.max(1) as f64,
            native_dtz_ns / 1000,
            oracle_dtz_ns / 1000,
        );
    }

    fn random_setup(
        rng: &mut u64,
        pieces: &[(shakmaty::Color, shakmaty::Role)],
        force_ep: bool,
    ) -> shakmaty::Setup {
        use shakmaty::{Board, Color, Role, Setup, Square};
        let mut board = Board::empty();
        let turn = Color::from_white((next_u64(rng) & 1) == 0);
        let mut setup = Setup::empty();
        setup.turn = turn;

        let mut remaining = pieces.to_vec();
        if force_ep {
            // Place an opposing pawn pair on the 5th/4th rank so an en passant
            // capture is directly available.
            let file = (next_u64(rng) % 7) as u32;
            let (our_sq, their_sq, ep_sq) = if turn.is_white() {
                (
                    Square::new(32 + file),
                    Square::new(32 + file + 1),
                    Square::new(40 + file + 1),
                )
            } else {
                (
                    Square::new(24 + file),
                    Square::new(24 + file + 1),
                    Square::new(16 + file + 1),
                )
            };
            if let Some(i) = remaining.iter().position(|&p| p == (turn, Role::Pawn)) {
                remaining.remove(i);
                board.set_piece_at(our_sq, Role::Pawn.of(turn));
                if let Some(j) = remaining.iter().position(|&p| p == (!turn, Role::Pawn)) {
                    remaining.remove(j);
                    board.set_piece_at(their_sq, Role::Pawn.of(!turn));
                    setup.ep_square = Some(ep_sq);
                }
            }
        }
        for (color, role) in remaining {
            for _ in 0..32 {
                let sq = if role == Role::Pawn {
                    Square::new(8 + (next_u64(rng) % 48) as u32)
                } else {
                    Square::new((next_u64(rng) % 64) as u32)
                };
                if board.piece_at(sq).is_none() && setup.ep_square != Some(sq) {
                    board.set_piece_at(sq, role.of(color));
                    break;
                }
            }
        }
        setup.board = board;
        setup
    }

    #[test]
    #[ignore = "needs the tablebases"]
    fn native_matches_shakmaty_syzygy_atomic() {
        use shakmaty::{CastlingMode, Color, FromSetup as _, Role, variant::Atomic};
        let roles = [
            Role::Pawn,
            Role::Knight,
            Role::Bishop,
            Role::Rook,
            Role::Queen,
        ];
        cross_check_variant::<Atomic>(
            "PROVARI_TABLEBASES",
            |rng, idx| {
                let extra = 1 + (idx % 3); // 3, 4, or 5 pieces total
                let mut pieces = vec![(Color::White, Role::King), (Color::Black, Role::King)];
                // Bias some samples toward symmetric/2-unique & pawnful material
                if idx % 7 == 0 {
                    let r = roles[(next_u64(rng) as usize) % roles.len()];
                    pieces.push((Color::White, r));
                    pieces.push((Color::White, r));
                } else if idx % 7 == 1 {
                    pieces.push((Color::White, Role::Pawn));
                    pieces.push((Color::Black, Role::Pawn));
                    if extra >= 3 {
                        pieces.push((Color::White, Role::Rook));
                    }
                } else {
                    for _ in 0..extra {
                        let c = Color::from_white((next_u64(rng) & 1) == 0);
                        let r = roles[(next_u64(rng) as usize) % roles.len()];
                        pieces.push((c, r));
                    }
                }
                let setup = random_setup(rng, &pieces, idx % 7 == 1);
                Atomic::from_setup(setup, CastlingMode::Standard).ok()
            },
            3000,
        );
    }

    #[test]
    #[ignore = "needs the tablebases"]
    fn native_matches_shakmaty_syzygy_chess() {
        use shakmaty::{CastlingMode, Color, FromSetup as _, Role};
        let roles = [
            Role::Pawn,
            Role::Knight,
            Role::Bishop,
            Role::Rook,
            Role::Queen,
        ];
        cross_check_variant::<Chess>(
            "PROVARI_CHESS_TABLEBASES",
            |rng, idx| {
                let extra = 1 + (idx % 3); // 3, 4, or 5 pieces total
                let mut pieces = vec![(Color::White, Role::King), (Color::Black, Role::King)];
                if idx % 7 == 0 {
                    let r = roles[(next_u64(rng) as usize) % roles.len()];
                    pieces.push((Color::White, r));
                    pieces.push((Color::White, r));
                } else if idx % 7 == 1 {
                    pieces.push((Color::White, Role::Pawn));
                    pieces.push((Color::Black, Role::Pawn));
                    if extra >= 3 {
                        pieces.push((Color::White, Role::Rook));
                    }
                } else {
                    for _ in 0..extra {
                        let c = Color::from_white((next_u64(rng) & 1) == 0);
                        let r = roles[(next_u64(rng) as usize) % roles.len()];
                        pieces.push((c, r));
                    }
                }
                let setup = random_setup(rng, &pieces, idx % 7 == 1);
                Chess::from_setup(setup, CastlingMode::Standard).ok()
            },
            3000,
        );
    }

    #[test]
    #[ignore = "needs the tablebases"]
    fn native_matches_shakmaty_syzygy_antichess() {
        use shakmaty::{CastlingMode, Color, FromSetup as _, Role};
        let path =
            std::env::var_os("PROVARI_ANTICHESS_SYZYGY").expect("PROVARI_ANTICHESS_SYZYGY not set");
        let mut materials: Vec<Vec<(Color, Role)>> = Vec::new();
        for dir in std::env::split_paths(&path).filter(|d| !d.as_os_str().is_empty()) {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let file = entry.unwrap().path();
                if !super::is_wdl_file::<Antichess>(&file) {
                    continue;
                }
                let Some(stem) = file.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                let Some((left, right)) = stem.split_once('v') else {
                    continue;
                };
                let mut pieces = Vec::new();
                for (side, color) in [(left, Color::White), (right, Color::Black)] {
                    for ch in side.chars() {
                        if let Some(role) = Role::from_char(ch) {
                            pieces.push((color, role));
                        }
                    }
                }
                if pieces.len() >= 2 {
                    materials.push(pieces);
                }
            }
        }
        assert!(!materials.is_empty(), "no Antichess WDL files found");
        cross_check_variant::<Antichess>(
            "PROVARI_ANTICHESS_SYZYGY",
            |rng, idx| {
                let template = &materials[idx % materials.len()];
                let flip_colors = (next_u64(rng) & 1) == 0;
                let pieces: Vec<(Color, Role)> = template
                    .iter()
                    .map(|&(c, r)| (if flip_colors { !c } else { c }, r))
                    .collect();
                let force_ep = (next_u64(rng) & 3) == 0;
                let setup = random_setup(rng, &pieces, force_ep);
                Antichess::from_setup(setup, CastlingMode::Standard).ok()
            },
            2000,
        );
    }
}
