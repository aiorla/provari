//! The proof format of every game provari proves wins in (`FORMAT.md`), as
//! the prover writes it from the search's proofs, in version 3 or, where it
//! has to name tables, 4, and reads it back, in version 2 too. `check` reads
//! it with none of this code, and its notes say what a proof must hold to be
//! valid.
//!
//! A file is a header line of JSON, then the attacker's moves in one zstd
//! frame. The header holds the format's version under `provari`, the
//! proof's `variant`, its `root` as a FEN, the `attacker` (`white` or
//! `black`) where it is not the side to move, the piece limit for tablebase
//! wins under `tablebases` (0 for none), in version 4 the endings with more
//! pieces that they decide too under `endings`, the length in attacker moves
//! under `moves`, and how many moves are written under `positions`. Each move is
//! its index among the position's legal moves in the format's order (the
//! checks first, each group by square number), as a little-endian base-128
//! number in its shortest form.
//!
//! The moves come in the order of a walk from the root (`walk`), which
//! follows the attacker's move in each of its positions and then every reply,
//! in square order, depth first. An attacker position writes no move where
//! the walk needs none (`settled`): one that it knows a win for, within the
//! moves left; one the tables win; one where a move wins at once; one where a
//! check wins in two, the first such in order, every defence losing to the
//! tables or to a move that wins at once; and one with a single legal move.
//! Nor does one that is the win itself, where the defender's reply lost the
//! game.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

use serde_json::json;
use shakmaty::Color;

use crate::board::Move;
use crate::chess::position::{Kind, Position};
use crate::chess::{Ending, Rules, packed};
use crate::dfpn::Dfpn;
use crate::tablebase::{ending_name, one_king_each, parse_ending};

mod images;
mod seen;
mod settled;
mod walk;

pub use settled::Walked;
pub use walk::{
    Decided, Decides, Distances, Ends, Outline, Verdicts, Wins, outline, read, write, write_as,
};

/// The format's version that proofs are written in, but for those that name
/// endings, which only the next can.
pub(crate) const VERSION: u8 = 3;
const NAMED: u8 = 4;
/// The versions that are read.
const READ: [u8; 3] = [2, VERSION, NAMED];
/// The most bytes of a header.
const MOST_HEADER: usize = 1 << 16;
/// The zstd level proofs are written at: smaller than the fast levels, and
/// still quick. In WebAssembly, where every allocation shares one 4 GB memory
/// with the search's tables and thread stacks, level 6 keeps zstd's workspace
/// to a few megabytes instead of tens of megabytes.
#[cfg(not(target_arch = "wasm32"))]
const LEVEL: i32 = 19;
#[cfg(target_arch = "wasm32")]
const LEVEL: i32 = 6;
/// The file extension of a proof in this format.
pub const EXTENSION: &str = "pvr";

/// A proof's header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    pub version: u8,
    pub variant: &'static str,
    /// The root, at the 50-move counter it was proven at.
    pub root: String,
    pub attacker: Color,
    /// The most pieces of a position whose tablebase verdict ends a line, 0
    /// for none, but for those of `endings`.
    pub tablebases: usize,
    /// The endings with more pieces whose verdicts do too, by their material
    /// (`Position::material_key`): from version 4 on.
    pub endings: Vec<u64>,
    /// The proof's length: the most attacker moves any line takes.
    pub moves: u32,
    /// The moves written.
    pub positions: u64,
}

impl Header {
    /// Whether lines end at tablebase verdicts.
    pub fn ends_at_tables(&self) -> bool {
        self.tablebases > 0 || !self.endings.is_empty()
    }
}

/// A proof in this format.
pub struct Written {
    pub header: Header,
    /// The attacker positions its walk proves, those without a written move
    /// included, each counted once for each time the walk works it out.
    pub walked: u64,
    pub longest: Longest,
    /// The file's bytes.
    pub bytes: Vec<u8>,
}

/// A longest line of a proof, the attacker's moves against the first of the
/// replies that last longest, and whether it ends at a tablebase verdict.
pub type Longest = (Vec<shakmaty::Move>, bool);

/// Legal moves in square order, as a proof lists a defender's.
pub fn ordered(legal: &[shakmaty::Move]) -> Vec<shakmaty::Move> {
    let mut moves = legal.to_vec();
    moves.sort_unstable_by_key(|&m| settled::rank(packed(m), false));
    moves
}

/// The games a proof may be of, as its header names them.
const VARIANTS: [&str; 6] = {
    use crate::board::Atom;
    use crate::chess::position::{Anti, Chess960, Crazy, Standard, ThreeChecks};
    [
        Standard::NAME,
        Chess960::NAME,
        ThreeChecks::NAME,
        Crazy::NAME,
        Anti::NAME,
        Atom::NAME,
    ]
};

/// A proof's header and moves from its file's bytes, for the prover's tools,
/// which read only what `check` has shown valid; a file that is not in this
/// format is an error.
pub fn decode(bytes: &[u8]) -> Result<(Header, Vec<u32>), String> {
    let end = bytes
        .iter()
        .take(MOST_HEADER)
        .position(|&byte| byte == b'\n')
        .ok_or("not a proof: no header line")?;
    let head: serde_json::Value =
        serde_json::from_slice(&bytes[..end]).map_err(|error| format!("not a proof: {error}"))?;
    let version = READ
        .into_iter()
        .find(|&read| head["provari"] == json!(read));
    let version = version.ok_or_else(|| {
        let [oldest, .., newest] = READ;
        format!("not a proof of version {oldest} to {newest}: {head}")
    })?;
    let text = |key: &str| head[key].as_str().ok_or(format!("a bad {key}"));
    let number = |key: &str| head[key].as_u64().ok_or(format!("a bad {key}"));
    let variant = text("variant")?;
    let tablebases = number("tablebases")? as usize;
    let header = Header {
        version,
        variant: VARIANTS
            .into_iter()
            .find(|&known| known == variant)
            .ok_or_else(|| format!("not a game provari proves: {variant}"))?,
        root: text("root")?.to_owned(),
        attacker: match head.get("attacker") {
            None => to_move(text("root")?)?,
            Some(side) if side == "white" => Color::White,
            Some(side) if side == "black" => Color::Black,
            Some(other) => return Err(format!("a bad attacker: {other}")),
        },
        tablebases,
        endings: match head.get("endings") {
            None if version < NAMED => Vec::new(),
            Some(names) if version >= NAMED && variant != "antichess" => {
                endings(names, tablebases).ok_or("a bad endings")?
            }
            _ => return Err("a bad endings".into()),
        },
        moves: u32::try_from(number("moves")?).map_err(|_| "a bad moves")?,
        positions: number("positions")?,
    };
    let indices = decode_moves(&bytes[end + 1..], header.positions)?;
    Ok((header, indices))
}

/// The endings that a header names, by their material: at least one, in alphabetical
/// order, each with more pieces than its `tablebases`.
fn endings(names: &serde_json::Value, tablebases: usize) -> Option<Vec<u64>> {
    let names = names.as_array()?.iter();
    let names: Vec<&str> = names.map(|name| name.as_str()).collect::<Option<_>>()?;
    let endings = names.iter().map(|name| {
        let (pieces, ending) = parse_ending(name)?;
        let right = pieces as usize > tablebases && one_king_each(ending);
        (right && ending_name(ending) == *name).then_some(ending)
    });
    let sorted = !names.is_empty() && names.is_sorted_by(|one, next| one < next);
    endings.collect::<Option<_>>().filter(|_| sorted)
}

/// Decodes `positions` canonical base-128 move indices from a single zstd
/// frame, bounding allocation by the frame's output so a header cannot claim
/// more moves than memory holds.
pub(crate) fn decode_moves(compressed: &[u8], positions: u64) -> Result<Vec<u32>, String> {
    let count = usize::try_from(positions).map_err(|_| "a bad positions")?;
    // Read as a stream, so that memory follows the data rather than the
    // header: a move takes at most five bytes, and anything longer is not a
    // proof.
    let damaged = |error: std::io::Error| format!("a damaged proof: {error}");
    let mut frame = zstd::stream::read::Decoder::with_buffer(compressed)
        .map_err(damaged)?
        .single_frame();
    let mut body = Vec::new();
    (&mut frame)
        .take(positions.saturating_mul(5).saturating_add(1))
        .read_to_end(&mut body)
        .map_err(damaged)?;
    if !frame.finish().is_empty() {
        return Err("a damaged proof: not one whole zstd frame".into());
    }
    let mut indices = Vec::with_capacity(count.min(body.len()));
    let mut value = 0u64;
    let mut shift = 0;
    for byte in body {
        if byte == 0 && shift > 0 {
            return Err("a damaged proof: a move not in its shortest form".into());
        }
        value |= u64::from(byte & 127) << shift;
        if byte < 128 {
            indices.push(u32::try_from(value).map_err(|_| "a damaged proof: a move too large")?);
            (value, shift) = (0, 0);
        } else {
            shift += 7;
            if shift > 28 {
                return Err("a damaged proof: a move too large".into());
            }
        }
    }
    if shift > 0 || indices.len() != count {
        return Err("a damaged proof: its moves do not match its header".into());
    }
    Ok(indices)
}

/// A game that proofs are written of from its search: one searched on provari's
/// own board.
pub trait Proved:
    Rules<Board = Position<Self::Kind>, Pos = <Self::Kind as Kind>::Shakmaty>
{
    type Kind: Walked;
}

impl<K: Walked, R: Rules<Board = Position<K>, Pos = K::Shakmaty>> Proved for R {
    type Kind = K;
}

/// The proof that the search's attacker wins from `root` within `most` moves, as
/// the search left it, with lines ended by the tables' verdicts where given
/// (`--tablebase-wins`).
pub fn from_search<G: Proved>(
    search: &Dfpn<'_, G>,
    root: &G::Pos,
    most: u32,
    tables: Option<Verdicts<'_, G::Kind>>,
) -> Result<Written, String> {
    from_search_as(VERSION, search, root, most, tables)
}

/// `from_search` in one of the versions that are read.
pub fn from_search_as<G: Proved>(
    version: u8,
    search: &Dfpn<'_, G>,
    root: &G::Pos,
    most: u32,
    tables: Option<Verdicts<'_, G::Kind>>,
) -> Result<Written, String> {
    let (attacker, source) = (search.attacker(), searched(search));
    let told = |pos: &Position<G::Kind>, by_rule| search.distance(pos, by_rule);
    write_as(version, root, attacker, most, tables, Some(&told), source)
}

/// The attacker's move in each position of a proof that a search found and that its
/// tables of distances do not tell: that of the position's shortest proof at its
/// counter.
fn searched<G: Proved>(
    search: &Dfpn<'_, G>,
) -> impl FnMut(&Position<G::Kind>, u32, &[Move]) -> Option<Move> {
    |pos, _, _| search.proof(pos.key(), pos.counter())?.m
}

/// What the proof that `from_search` writes tells, without writing it.
pub fn outline_search<G: Proved>(
    search: &Dfpn<'_, G>,
    root: &G::Pos,
    most: u32,
    tables: Option<Verdicts<'_, G::Kind>>,
) -> Result<Outline, String> {
    let (attacker, source) = (search.attacker(), searched(search));
    let told = |pos: &Position<G::Kind>, by_rule| search.distance(pos, by_rule);
    outline(root, attacker, most, tables, &told, source)
}

/// How many positions `longest_line` looks into before it gives up. Most lines take
/// fewer than a hundred.
const TRIES: u32 = 10_000;

/// A longest line of the win in `moves` attacker moves that a search has found, by the
/// lengths of the proofs that it keeps. That takes less than a millisecond, where
/// `outline_search` walks the whole proof. None where no line takes so many moves: a
/// proof kept since can be shorter than the win counts on, and the next pass of
/// `Dfpn::shorten` then soon finds a shorter win.
pub fn longest_line<G: Proved>(search: &Dfpn<'_, G>, root: &G::Pos, moves: u32) -> Option<Longest> {
    let (mut line, mut tries) = (Vec::new(), TRIES);
    let at_table = lasts(search, &Position::of(root), moves, &mut line, &mut tries)?;
    Some((line, at_table))
}

/// Adds to `line` the moves from `pos` to a win that takes exactly `left` attacker
/// moves, if there are such, and tells whether it is one of the tables'.
fn lasts<G: Proved>(
    search: &Dfpn<'_, G>,
    pos: &Position<G::Kind>,
    left: u32,
    line: &mut Vec<shakmaty::Move>,
    tries: &mut u32,
) -> Option<bool> {
    let kept = search.proof(pos.key(), pos.counter());
    let kept = kept.filter(|proof| proof.length <= left);
    // Most replies lose sooner.
    if kept.is_some_and(|proof| proof.length < left) {
        return None;
    }
    let attacks = pos.turn() == search.attacker();
    let moves = pos.legal_moves_only();
    match pos.ending(moves.as_slice().len()) {
        Ending::Open => {}
        Ending::Won(winner) if winner == search.attacker() => {
            return (left == 0).then_some(false);
        }
        _ => return None,
    }
    let proof = kept.or_else(|| G::recomputed(search, pos))?;
    if proof.length != left || *tries == 0 {
        return None;
    }
    *tries -= 1;
    if attacks && left == 0 {
        return Some(true);
    }
    // Tables of distances tell a win without its move.
    let only = proof.m.as_ref().map(std::slice::from_ref);
    let end = only.unwrap_or(moves.as_slice()).iter().find_map(|&m| {
        line.push(pos.to_shakmaty(m));
        let left = left - u32::from(attacks);
        let end = lasts(search, &pos.play(m), left, line, tries);
        if end.is_none() {
            line.pop();
        }
        end
    });
    end.or((left == 0).then_some(true))
}

/// The side to move of a FEN.
fn to_move(root: &str) -> Result<Color, String> {
    match root.split(' ').nth(1) {
        Some("w") => Ok(Color::White),
        Some("b") => Ok(Color::Black),
        _ => Err(format!("a bad root: {root}")),
    }
}

/// Adds a move's index in its canonical little-endian base-128 encoding.
#[inline(always)]
fn push_index(body: &mut Vec<u8>, mut index: u32) {
    while index >= 128 {
        body.push((index & 127) as u8 | 128);
        index >>= 7;
    }
    body.push(index as u8);
}

fn pack_indices(indices: &[u32]) -> Vec<u8> {
    let mut body = Vec::with_capacity(indices.len());
    for &index in indices {
        push_index(&mut body, index);
    }
    body
}

/// A proof's file: its header line, then its moves in a zstd frame.
pub fn encode(header: &Header, indices: &[u32]) -> Result<Vec<u8>, String> {
    encode_body(header, &pack_indices(indices))
}

/// Compresses packed move bytes and prepends the JSON header line.
fn encode_body(header: &Header, body: &[u8]) -> Result<Vec<u8>, String> {
    // With zstd's checksum, so that a damaged file shows as damaged.
    let body = zstd::bulk::Compressor::new(LEVEL)
        .and_then(|mut compressor| {
            compressor.include_checksum(true)?;
            compressor.compress(body)
        })
        .map_err(|error| format!("cannot compress: {error}"))?;
    // The attacker is named only where it is not the side to move.
    let named = if to_move(&header.root)? == header.attacker {
        String::new()
    } else {
        format!(r#""attacker":{},"#, json!(header.attacker.to_string()))
    };
    let endings = if header.version < NAMED {
        String::new()
    } else {
        let mut names: Vec<_> = header.endings.iter().copied().map(ending_name).collect();
        names.sort_unstable();
        format!(r#""endings":{},"#, json!(names))
    };
    let mut bytes = format!(
        r#"{{"provari":{},"variant":{},"root":{},{named}"tablebases":{},{endings}"moves":{},"positions":{}}}"#,
        header.version,
        json!(header.variant),
        json!(header.root),
        header.tablebases,
        header.moves,
        header.positions
    )
    .into_bytes();
    bytes.push(b'\n');
    bytes.extend(body);
    Ok(bytes)
}

/// Writes a proof's file through a temporary one, so that a proof there is
/// always whole.
pub fn save(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let failed = |error: std::io::Error| format!("cannot write {}: {error}", path.display());
    let partial = path.with_extension("partial");
    let mut out = File::create(&partial).map_err(failed)?;
    out.write_all(bytes).map_err(failed)?;
    out.sync_all().map_err(failed)?;
    fs::rename(&partial, path).map_err(failed)
}
