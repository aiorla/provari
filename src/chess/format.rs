//! The proof format of every game provari proves wins in (`FORMAT.md`,
//! version 2), as the prover writes it from the search's proofs. `check`
//! reads it, with none of this code, and its notes say what a proof must
//! hold to be valid.
//!
//! A file is a header line of JSON, then the attacker's moves in one zstd
//! frame. The header holds the format's version under `provari`, the
//! proof's `variant`, its `root` as a FEN, the `attacker` (`white` or
//! `black`) where it is not the side to move, the piece limit for tablebase
//! wins under `tablebases` (0 for none), the length in attacker moves under
//! `moves`, and how many moves are written under `positions`. Each move is
//! its index among the position's legal moves in the format's order
//! (`attacking`: the checks first, each group by square number), as a
//! little-endian base-128 number in its shortest form.
//!
//! The moves come in the order of a walk from the root, which follows the
//! attacker's move in each of its positions and then every reply, in square
//! order, depth first. An attacker position writes no move where the walk
//! needs none: one proven before at a 50-move counter at least as high,
//! within the moves left; one the tables win; one where a move wins at once;
//! one where a check wins in two, the first such in order, every defence
//! losing to the tables or to a move that wins at once; and one with a
//! single legal move. Nor does one that is the win itself, where the
//! defender's reply lost the game. A game without the 50-move rule has no
//! counter to tell its positions by.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

use serde_json::json;
use shakmaty::{Color, Move, MoveList};

use crate::chess::{Ending, Game, LAST_COUNTER, Rules, counter, ending, fen, key, packed};
use crate::dfpn::Dfpn;

/// The format's version.
const VERSION: u64 = 2;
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
    pub variant: &'static str,
    /// The root, at the 50-move counter it was proven at.
    pub root: String,
    pub attacker: Color,
    /// The most pieces of a position whose tablebase verdict ends a line, 0
    /// for none.
    pub tablebases: usize,
    /// The proof's length: the most attacker moves any line takes.
    pub moves: u32,
    /// The moves written.
    pub positions: u64,
}

/// A proof in this format.
pub struct Written {
    pub header: Header,
    /// The attacker positions its walk proves, those without a written move
    /// included, each counted once for each time the walk works it out.
    pub walked: u64,
    /// The file's bytes.
    pub bytes: Vec<u8>,
}

/// The tablebase verdict for the side to move of a position the format lets
/// the tables decide (Atomic's, at a counter of 0 and without castling
/// rights): true for a win, false for a loss, none for anything else.
pub type Tables<'a, P> = &'a dyn Fn(&P) -> Option<bool>;

/// A move's number in square order: the square it leaves, the square it
/// reaches, and the piece it promotes to (0 for none, then knight, bishop,
/// rook, queen, king). Castling leaves the king's square for its rook's. A
/// drop leaves no square, which counts as 64, so drops come last, by their
/// square and then their piece (pawn 0, then knight, bishop, rook, queen).
fn number(m: Move) -> u32 {
    let (from, piece) = match m {
        Move::Put { role, .. } => (64, role as u32 - 1),
        _ => (
            m.from().map_or(64, |square| square as u32),
            m.promotion().map_or(0, |role| role as u32 - 1),
        ),
    };
    (from * 64 + m.to() as u32) * 8 + piece
}

/// Legal moves in square order, a defender position's order.
pub fn ordered(legal: &MoveList) -> Vec<Move> {
    let mut moves: Vec<Move> = legal.iter().copied().collect();
    moves.sort_unstable_by_key(|&m| number(m));
    moves
}

/// An attacker position's legal moves in the format's order: the moves
/// after which the opponent is in check first, then the others, each group
/// in square order.
pub fn attacking<P: Game>(pos: &P, legal: &MoveList) -> Vec<Move> {
    if !P::HAS_CHECKS {
        return ordered(legal);
    }
    let mut moves: Vec<(Move, bool)> = legal
        .iter()
        .map(|&m| (m, play(pos, m).is_check()))
        .collect();
    moves.sort_unstable_by_key(|&(m, check)| (!check, number(m)));
    moves.into_iter().map(|(m, _)| m).collect()
}

fn play<P: Game>(pos: &P, m: Move) -> P {
    let mut after = pos.clone();
    after.play_unchecked(m);
    after
}

/// Whether the position after a move of `attacker`'s is the attacker's win.
fn won<P: Game>(after: &P, attacker: Color) -> bool {
    // Only a check mates, and what a variant says of a position does not
    // wait for the count, so the replies of other positions are not listed.
    let moves = if after.is_check() {
        after.legal_moves().len()
    } else {
        1
    };
    ending(after, moves) == Ending::Won(attacker)
}

/// Whether the game is open in a position whose legal moves number `moves`,
/// within the 50-move limit.
fn open<P: Game>(pos: &P, moves: usize) -> bool {
    ending(pos, moves) == Ending::Open && counter(pos) <= LAST_COUNTER
}

/// The walk that writes a proof: `source` gives the attacker's move in a
/// position that needs one written, from its key, the attacker moves left
/// there and its legal moves in order.
struct Walk<'t, P, F> {
    attacker: Color,
    tables: Option<Tables<'t, P>>,
    /// The most pieces of a verdict that ended a line.
    pieces: usize,
    source: F,
    indices: Vec<u32>,
    /// Each attacker position proven, by key: the counters and lengths it
    /// was proven at, none at a counter as high with a length as short as
    /// another's.
    proven: HashMap<u64, Proven, ZobristBuildHasher>,
    /// The positions of the line being walked.
    line: HashSet<u64, ZobristBuildHasher>,
    walked: u64,
    /// Where a proof is read back, each attacker position's moves.
    record: Option<Moves<P>>,
}

/// Each attacker position a proof's walk proves, by key, with the 50-move
/// counters it was proven at, each with its length and move: none where the
/// tables win it.
pub type Moves<P> = HashMap<u64, (P, Vec<(u32, u32, Option<Move>)>)>;

/// Outcome of checking whether an attacker position settles without a written
/// move.
enum Settled {
    Won(u32, Option<Move>),
    Open(Vec<Move>),
}

impl<P, F> Walk<'_, P, F>
where
    P: Game,
    F: FnMut(&P, u64, u32, &[Move]) -> Option<Move>,
{
    /// The tables' verdict for the side to move where the format lets them
    /// decide, with the pieces the verdict has.
    fn verdict(&self, pos: &P) -> Option<(bool, usize)> {
        let tables = self.tables?;
        if pos.halfmoves() != 0 || pos.castles().any() {
            return None;
        }
        tables(pos).map(|win| (win, pos.board().occupied().count()))
    }

    /// An attacker position's length, within `budget` attacker moves.
    fn attacks(&mut self, pos: &P, budget: u32) -> Result<u32, String> {
        let legal = pos.legal_moves();
        match ending(pos, legal.len()) {
            // The reply lost the game, as an Antichess move can.
            Ending::Won(winner) if winner == self.attacker => return Ok(0),
            Ending::Open => {}
            _ => return Err(format!("{}: the game ends before the win", fen(pos))),
        }
        let counter = counter(pos);
        if counter > LAST_COUNTER {
            return Err(format!("{}: past the 50-move limit", fen(pos)));
        }
        let key = key(pos);
        if let Some(length) = self.known(key, counter, budget) {
            return Ok(length);
        }
        if !self.line.insert(key) {
            return Err(format!("{}: a line repeats it", fen(pos)));
        }
        let (length, played) = match self.settled(pos, &legal, budget)? {
            Settled::Won(length, played) => (length, played),
            Settled::Open(moves) => {
                let m = if let [only] = moves[..] {
                    only
                } else {
                    let m = (self.source)(pos, key, budget, &moves)
                        .ok_or_else(|| format!("{}: no proof holds at its counter", fen(pos)))?;
                    let index = moves
                        .iter()
                        .position(|&legal| legal == m)
                        .ok_or_else(|| format!("{}: the proof's move is not legal", fen(pos)))?;
                    self.indices.push(index as u32);
                    m
                };
                (1 + self.defends(&play(pos, m), budget - 1)?, Some(m))
            }
        };
        self.line.remove(&key);
        self.walked += 1;
        self.note(pos, key, counter, length, played);
        match self.proven.get_mut(&key) {
            Some(entry) => entry.insert(counter, length),
            None => {
                self.proven.insert(key, Proven::One(counter, length));
            }
        }
        Ok(length)
    }

    /// Notes an attacker position's move where the proof is read back.
    fn note(&mut self, pos: &P, key: u64, counter: u32, length: u32, played: Option<Move>) {
        if let Some(record) = &mut self.record {
            let (_, moves) = record
                .entry(key)
                .or_insert_with(|| (pos.clone(), Vec::new()));
            moves.push((counter, length, played));
        }
    }

    /// The length and move of an attacker position that needs no move
    /// written: won by the tables, with a move that wins at once, or with a
    /// check that wins in two within `budget`; else its legal moves in the
    /// format's order.
    fn settled(&mut self, pos: &P, legal: &MoveList, budget: u32) -> Result<Settled, String> {
        if let Some((true, pieces)) = self.verdict(pos) {
            self.pieces = self.pieces.max(pieces);
            return Ok(Settled::Won(0, None));
        }
        if budget == 0 {
            return Err(format!("{}: its line has no move left", fen(pos)));
        }
        if !P::HAS_CHECKS {
            return Ok(Settled::Open(ordered(legal)));
        }
        let mut moves = Vec::with_capacity(legal.len());
        for &m in legal {
            let after = play(pos, m);
            let check = after.is_check();
            let moves_after = if check { after.legal_moves().len() } else { 1 };
            if ending(&after, moves_after) == Ending::Won(self.attacker) {
                return Ok(Settled::Won(1, Some(m)));
            }
            moves.push((m, after, check));
        }
        moves.sort_unstable_by_key(|&(m, _, check)| (!check, number(m)));
        for (m, after, check) in &moves {
            if !check {
                break;
            }
            if let Some((length, pieces)) = self.wins_in_two(after)
                && length <= budget
            {
                self.pieces = self.pieces.max(pieces);
                if self.record.is_some() {
                    self.note_two(after);
                }
                return Ok(Settled::Won(length, Some(*m)));
            }
        }
        Ok(Settled::Open(moves.into_iter().map(|(m, ..)| m).collect()))
    }

    /// Whether a check, reaching `pos`, leaves the defender lost at once
    /// whatever it does: lost by the tables, or every defence reaching a
    /// tablebase win or a position where a move wins at once; and the
    /// check's length then, with the most pieces of the verdicts it takes.
    fn wins_in_two(&self, pos: &P) -> Option<(u32, usize)> {
        let replies = pos.legal_moves();
        if !open(pos, replies.len()) {
            return None;
        }
        if let Some((false, pieces)) = self.verdict(pos) {
            return Some((1, pieces));
        }
        let (mut longest, mut most) = (0, 0);
        for &reply in &replies {
            let next = play(pos, reply);
            let answers = next.legal_moves();
            if !open(&next, answers.len()) {
                return None;
            }
            if let Some((true, pieces)) = self.verdict(&next) {
                most = most.max(pieces);
                continue;
            }
            // Captures first: most wins at once are, and they are quick to
            // tell, where a mate takes the replies.
            let (captures, quiet): (Vec<Move>, Vec<Move>) =
                answers.iter().partition(|m| m.is_capture());
            if !captures
                .into_iter()
                .chain(quiet)
                .any(|answer| won(&play(&next, answer), self.attacker))
            {
                return None;
            }
            longest = 1;
        }
        Some((1 + longest, most))
    }

    /// Notes the moves inside a check that wins in two, reaching `pos`, where
    /// the proof is read back: each defence's tablebase win, or its first
    /// move in order that wins at once.
    fn note_two(&mut self, pos: &P) {
        if self.verdict(pos).is_some() {
            return;
        }
        for &reply in &pos.legal_moves() {
            let next = play(pos, reply);
            let key = key(&next);
            let counter = counter(&next);
            if self.verdict(&next).is_some() {
                self.note(&next, key, counter, 0, None);
                continue;
            }
            let answers = attacking(&next, &next.legal_moves());
            if let Some(&answer) = answers
                .iter()
                .find(|&&answer| won(&play(&next, answer), self.attacker))
            {
                self.note(&next, key, counter, 1, Some(answer));
            }
        }
    }

    /// The least length a position was proven with at a counter at least
    /// `counter`, if within `budget`.
    fn known(&self, key: u64, counter: u32, budget: u32) -> Option<u32> {
        self.proven.get(&key)?.known(counter, budget)
    }

    /// A defender position's length: the longest of the attacker positions
    /// after its replies, each within `budget` attacker moves, or 0 where the
    /// attacker has won.
    fn defends(&mut self, pos: &P, budget: u32) -> Result<u32, String> {
        let replies = pos.legal_moves();
        match ending(pos, replies.len()) {
            Ending::Won(winner) if winner == self.attacker => return Ok(0),
            Ending::Open => {}
            _ => return Err(format!("{}: the game ends without the win", fen(pos))),
        }
        if counter(pos) > LAST_COUNTER {
            return Err(format!("{}: past the 50-move limit", fen(pos)));
        }
        if let Some((false, pieces)) = self.verdict(pos) {
            self.pieces = self.pieces.max(pieces);
            return Ok(0);
        }
        let key = key(pos);
        if !self.line.insert(key) {
            return Err(format!("{}: a line repeats it", fen(pos)));
        }
        let mut longest = 0;
        for reply in ordered(&replies) {
            longest = longest.max(self.attacks(&play(pos, reply), budget)?);
        }
        self.line.remove(&key);
        Ok(longest)
    }
}

/// Writes a proof that `attacker` wins from `root` within `most` attacker
/// moves, with the move `source` gives in each attacker position that needs
/// one written, and lines ended by the tables' verdicts where given.
pub fn write<P: Game>(
    variant: &'static str,
    root: &P,
    attacker: Color,
    most: u32,
    tables: Option<Tables<'_, P>>,
    source: impl FnMut(&P, u64, u32, &[Move]) -> Option<Move>,
) -> Result<Written, String> {
    // Drop the walk's `proven` map and `line` set before compressing so they
    // do not overlap in memory with zstd's workspace.
    let (pieces, indices, walked, moves) = {
        let mut walk = Walk {
            attacker,
            tables,
            pieces: 0,
            source,
            indices: Vec::new(),
            proven: HashMap::with_hasher(ZobristBuildHasher::default()),
            line: HashSet::with_hasher(ZobristBuildHasher::default()),
            walked: 0,
            record: None,
        };
        // The root's length, within the bound it is written within.
        let moves = if root.turn() == attacker {
            walk.attacks(root, most)?
        } else {
            walk.defends(root, most)?
        };
        (walk.pieces, walk.indices, walk.walked, moves)
    };
    let header = Header {
        variant,
        root: fen(root),
        attacker,
        tablebases: pieces,
        moves,
        positions: indices.len() as u64,
    };
    let body = pack_indices(&indices);
    drop(indices);
    let bytes = encode_body(&header, &body)?;
    Ok(Written {
        header,
        walked,
        bytes,
    })
}

/// The games a proof may be of, as its header names them.
const VARIANTS: [&str; 6] = [
    "chess",
    "chess960",
    "3check",
    "crazyhouse",
    "antichess",
    "atomic",
];

/// A proof's header and moves from its file's bytes, for the prover's tools,
/// which read only what `check` has shown valid; a file that is not in this
/// format is an error.
pub fn decode(bytes: &[u8]) -> Result<(Header, Vec<u32>), String> {
    let end = bytes
        .iter()
        .take(4096)
        .position(|&byte| byte == b'\n')
        .ok_or("not a proof: no header line")?;
    let head: serde_json::Value =
        serde_json::from_slice(&bytes[..end]).map_err(|error| format!("not a proof: {error}"))?;
    if head["provari"] != json!(VERSION) {
        return Err(format!("not a proof of version {VERSION}: {head}"));
    }
    let text = |key: &str| head[key].as_str().ok_or(format!("a bad {key}"));
    let number = |key: &str| head[key].as_u64().ok_or(format!("a bad {key}"));
    let variant = text("variant")?;
    let header = Header {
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
        tablebases: number("tablebases")? as usize,
        moves: u32::try_from(number("moves")?).map_err(|_| "a bad moves")?,
        positions: number("positions")?,
    };
    let indices = decode_moves(&bytes[end + 1..], header.positions)?;
    Ok((header, indices))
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

/// Reads a proof of a game played on `P` back with the prover's own code:
/// its root, and each attacker position its walk proves, with its moves
/// (`Moves`), the tables' verdicts deciding where the proof lets them. A
/// proof that does not walk as written is an error.
pub fn read<P: Game>(
    header: &Header,
    indices: &[u32],
    tables: Option<Tables<'_, P>>,
) -> Result<(P, Moves<P>), String> {
    let root: P = crate::chess::parse_fen_as(&header.root, header.variant == "chess960")?;
    // The tables decide only what the header lets them.
    let limited = |pos: &P| {
        let tables = tables?;
        (pos.board().occupied().count() <= header.tablebases)
            .then(|| tables(pos))
            .flatten()
    };
    let mut next = 0;
    let mut walk = Walk {
        attacker: header.attacker,
        tables: Some(&limited),
        pieces: 0,
        source: |_: &P, _: u64, _: u32, moves: &[Move]| {
            let index = *indices.get(next)? as usize;
            next += 1;
            moves.get(index).copied()
        },
        indices: Vec::new(),
        proven: HashMap::with_hasher(ZobristBuildHasher::default()),
        line: HashSet::with_hasher(ZobristBuildHasher::default()),
        walked: 0,
        record: Some(HashMap::new()),
    };
    let moves = if root.turn() == header.attacker {
        walk.attacks(&root, header.moves)?
    } else {
        walk.defends(&root, header.moves)?
    };
    if moves != header.moves || walk.indices != indices {
        return Err("the proof does not walk as it is written".into());
    }
    Ok((root, walk.record.unwrap_or_default()))
}

/// The proof that the search's attacker wins from `root` within `most`
/// moves, as the search left it: the move of the game's aid where it knows
/// a win (`Aid::plays`, the tables' quickest for Antichess), otherwise each
/// position's shortest proof at its counter.
pub fn from_search<R: Rules>(
    search: &Dfpn<'_, R>,
    root: &R::Pos,
    most: u32,
) -> Result<Written, String> {
    from_search_with_tables(search, root, most, None)
}

/// Like [`from_search`], optionally letting verified zeroing-boundary
/// tablebase verdicts end lines (`--tablebase-wins`).
pub fn from_search_with_tables<R: Rules>(
    search: &Dfpn<'_, R>,
    root: &R::Pos,
    most: u32,
    tables: Option<Tables<'_, R::Pos>>,
) -> Result<Written, String> {
    let mut memo = Default::default();
    write(
        R::NAME,
        root,
        search.attacker(),
        most,
        tables,
        |pos, key, budget, ordered| {
            if let Some(m) = search.plays(&mut memo, pos, budget, ordered) {
                return Some(m);
            }
            let m = search.proof(key, counter(pos))?.m?;
            ordered.iter().copied().find(|&legal| packed(legal) == m)
        },
    )
}

#[inline(always)]
fn packed_number(m: crate::board::Move) -> u32 {
    let piece = m.promotion().map_or(0, |role| role as u32 - 1);
    ((m.from() as u32) * 64 + m.to() as u32) * 8 + piece
}

/// Identity hasher for already-uniform 64-bit Zobrist keys inside `WalkAnti`.
#[derive(Default)]
struct ZobristHasher(u64);

impl std::hash::Hasher for ZobristHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline(always)]
    fn write(&mut self, _bytes: &[u8]) {
        unreachable!("ZobristHasher only hashes u64 keys");
    }

    #[inline(always)]
    fn write_u64(&mut self, key: u64) {
        self.0 = key;
    }
}

type ZobristBuildHasher = std::hash::BuildHasherDefault<ZobristHasher>;

/// Inline single-entry storage for proven `(counter, length)` pairs, avoiding
/// millions of heap `Vec` allocations when a position is proven at one counter.
enum Proven {
    One(u32, u32),
    Many(Vec<(u32, u32)>),
}

impl Proven {
    #[inline(always)]
    fn known(&self, counter: u32, budget: u32) -> Option<u32> {
        match self {
            Proven::One(at, length) => (*at >= counter && *length <= budget).then_some(*length),
            Proven::Many(list) => list
                .iter()
                .filter(|&&(at, length)| at >= counter && length <= budget)
                .map(|&(_, length)| length)
                .min(),
        }
    }

    #[inline(always)]
    fn insert(&mut self, counter: u32, length: u32) {
        match self {
            Proven::One(at, shortest) => {
                if *at <= counter && *shortest >= length {
                    *at = counter;
                    *shortest = length;
                } else {
                    let prev = (*at, *shortest);
                    *self = Proven::Many(vec![prev, (counter, length)]);
                }
            }
            Proven::Many(list) => {
                list.retain(|&(at, shortest)| at > counter || shortest < length);
                list.push((counter, length));
            }
        }
    }
}

/// Tablebase verdict callback for bitboard Antichess positions.
pub type AntiTables<'a> =
    &'a dyn Fn(&crate::chess::position::Position<crate::chess::position::Anti>) -> Option<bool>;

/// Bitboard Antichess walk mirroring [`Walk`] bit-for-bit without `shakmaty`
/// cloning, move generation, or full-board Zobrist rehashing.
struct WalkAnti<'t, F> {
    attacker: Color,
    tables: Option<AntiTables<'t>>,
    pieces: usize,
    source: F,
    indices: Vec<u32>,
    proven: HashMap<u64, Proven, ZobristBuildHasher>,
    line: HashSet<u64, ZobristBuildHasher>,
    walked: u64,
}

impl<F> WalkAnti<'_, F>
where
    F: FnMut(
        &crate::chess::position::Position<crate::chess::position::Anti>,
        u64,
        u32,
        &[crate::board::Move],
    ) -> Option<crate::board::Move>,
{
    #[inline]
    fn verdict(
        &self,
        pos: &crate::chess::position::Position<crate::chess::position::Anti>,
    ) -> Option<(bool, usize)> {
        let tables = self.tables?;
        if pos.halfmoves() != 0 {
            return None;
        }
        tables(pos).map(|win| (win, pos.pieces() as usize))
    }

    #[inline]
    fn known(&self, key: u64, counter: u32, budget: u32) -> Option<u32> {
        self.proven.get(&key)?.known(counter, budget)
    }

    fn pos_fen(pos: &crate::chess::position::Position<crate::chess::position::Anti>) -> String {
        pos.to_antichess().map(|p| fen(&p)).unwrap_or_default()
    }

    fn attacks(
        &mut self,
        pos: &crate::chess::position::Position<crate::chess::position::Anti>,
        budget: u32,
    ) -> Result<u32, String> {
        let mut moves = pos.moves();
        match pos.ending(moves.as_slice().len()) {
            Ending::Won(winner) if winner == self.attacker => return Ok(0),
            Ending::Open => {}
            _ => {
                return Err(format!(
                    "{}: the game ends before the win",
                    Self::pos_fen(pos)
                ));
            }
        }
        let counter = pos.halfmoves();
        if counter > LAST_COUNTER {
            return Err(format!("{}: past the 50-move limit", Self::pos_fen(pos)));
        }
        let key = pos.key();
        if let Some(length) = self.known(key, counter, budget) {
            return Ok(length);
        }
        if !self.line.insert(key) {
            return Err(format!("{}: a line repeats it", Self::pos_fen(pos)));
        }
        let length = if let Some((true, pieces)) = self.verdict(pos) {
            self.pieces = self.pieces.max(pieces);
            0
        } else {
            if budget == 0 {
                return Err(format!("{}: its line has no move left", Self::pos_fen(pos)));
            }
            moves
                .as_mut_slice()
                .sort_unstable_by_key(|&m| packed_number(m));
            let slice = moves.as_slice();
            let m = if let [only] = *slice {
                only
            } else {
                let m = (self.source)(pos, key, budget, slice).ok_or_else(|| {
                    format!("{}: no proof holds at its counter", Self::pos_fen(pos))
                })?;
                let index = slice.iter().position(|&legal| legal == m).ok_or_else(|| {
                    format!("{}: the proof's move is not legal", Self::pos_fen(pos))
                })?;
                self.indices.push(index as u32);
                m
            };
            1 + self.defends(&pos.play(m), budget - 1)?
        };
        self.line.remove(&key);
        self.walked += 1;
        match self.proven.get_mut(&key) {
            Some(entry) => entry.insert(counter, length),
            None => {
                self.proven.insert(key, Proven::One(counter, length));
            }
        }
        Ok(length)
    }

    fn defends(
        &mut self,
        pos: &crate::chess::position::Position<crate::chess::position::Anti>,
        budget: u32,
    ) -> Result<u32, String> {
        let mut replies = pos.moves();
        match pos.ending(replies.as_slice().len()) {
            Ending::Won(winner) if winner == self.attacker => return Ok(0),
            Ending::Open => {}
            _ => {
                return Err(format!(
                    "{}: the game ends without the win",
                    Self::pos_fen(pos)
                ));
            }
        }
        if pos.halfmoves() > LAST_COUNTER {
            return Err(format!("{}: past the 50-move limit", Self::pos_fen(pos)));
        }
        if let Some((false, pieces)) = self.verdict(pos) {
            self.pieces = self.pieces.max(pieces);
            return Ok(0);
        }
        let key = pos.key();
        if !self.line.insert(key) {
            return Err(format!("{}: a line repeats it", Self::pos_fen(pos)));
        }
        replies
            .as_mut_slice()
            .sort_unstable_by_key(|&m| packed_number(m));
        let mut longest = 0;
        for &reply in replies.as_slice() {
            longest = longest.max(self.attacks(&pos.play(reply), budget)?);
        }
        self.line.remove(&key);
        Ok(longest)
    }
}

/// Writes an Antichess proof directly on bitboard `Position<Anti>`, producing
/// bit-for-bit identical `.pvr` output to [`write`].
pub fn write_antichess(
    root: &shakmaty::variant::Antichess,
    attacker: Color,
    most: u32,
    tables: Option<AntiTables<'_>>,
    source: impl FnMut(
        &crate::chess::position::Position<crate::chess::position::Anti>,
        u64,
        u32,
        &[crate::board::Move],
    ) -> Option<crate::board::Move>,
) -> Result<Written, String> {
    let fast_root = crate::chess::position::Position::<crate::chess::position::Anti>::of(root);
    let (pieces, indices, walked, moves) = {
        let mut walk = WalkAnti {
            attacker,
            tables,
            pieces: 0,
            source,
            indices: Vec::new(),
            proven: HashMap::with_hasher(ZobristBuildHasher::default()),
            line: HashSet::with_hasher(ZobristBuildHasher::default()),
            walked: 0,
        };
        let moves = if fast_root.turn() == attacker {
            walk.attacks(&fast_root, most)?
        } else {
            walk.defends(&fast_root, most)?
        };
        (walk.pieces, walk.indices, walk.walked, moves)
    };
    let header = Header {
        variant: "antichess",
        root: fen(root),
        attacker,
        tablebases: pieces,
        moves,
        positions: indices.len() as u64,
    };
    let body = pack_indices(&indices);
    drop(indices);
    let bytes = encode_body(&header, &body)?;
    Ok(Written {
        header,
        walked,
        bytes,
    })
}

/// Fast bitboard counterpart of [`from_search_with_tables`] for Antichess.
pub fn from_search_antichess(
    search: &Dfpn<'_, crate::variant::Antichess>,
    root: &shakmaty::variant::Antichess,
    most: u32,
    tables: Option<AntiTables<'_>>,
) -> Result<Written, String> {
    let dtw = search.aid_kept().tablebases();
    let shared_answers = search.aid_kept().answers();
    let mut answers = HashMap::new();
    write_antichess(
        root,
        search.attacker(),
        most,
        tables,
        |pos, key, budget, ordered| {
            if let Some(dtw) = dtw
                && let Some(m) = crate::antichess::tablebases::quickest_pos(
                    dtw,
                    shared_answers,
                    &mut answers,
                    pos,
                    budget,
                    ordered,
                )
            {
                return Some(m);
            }
            search.proof(key, pos.halfmoves())?.m
        },
    )
}

/// The side to move of a FEN.
fn to_move(root: &str) -> Result<Color, String> {
    match root.split(' ').nth(1) {
        Some("w") => Ok(Color::White),
        Some("b") => Ok(Color::Black),
        _ => Err(format!("a bad root: {root}")),
    }
}

/// Packs move indices in their canonical little-endian base-128 encoding.
fn pack_indices(indices: &[u32]) -> Vec<u8> {
    let mut body = Vec::with_capacity(indices.len());
    for &index in indices {
        let mut value = index;
        while value >= 128 {
            body.push((value & 127) as u8 | 128);
            value >>= 7;
        }
        body.push(value as u8);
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
    let mut bytes = format!(
        r#"{{"provari":{VERSION},"variant":{},"root":{},{named}"tablebases":{},"moves":{},"positions":{}}}"#,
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
