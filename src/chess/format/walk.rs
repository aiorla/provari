//! The walk that writes a proof and reads one back, in every game, on provari's
//! own board (`FORMAT.md`, "The walk").
//!
//! It follows the attacker's move in each of its positions and then every reply,
//! depth first, and works each position out once: it keeps every win it finds with
//! the highest 50-move counter that the win holds at, for all the images of its
//! position (`images`). Where the search has tables of distances a proof is
//! millions of positions, most of which come back at another counter or turned.

use std::cell::LazyCell;
use std::marker::PhantomData;

use shakmaty::Color;

use super::images::{Image, Images};
use super::seen::{Proven, Seen};
use super::settled::{Settled, Walked, rank, ranked_move, settled};
use super::{Header, Longest, NAMED, VERSION, Written, encode_body, push_index};
use crate::board::Move;
use crate::chess::position::{Kind, Movers, Position};
use crate::chess::{Ending, LAST_COUNTER, Take, fen};
use crate::distances::{self, Entry, settle, settle_by_rule};
use crate::lines::Verdicts as Tables;
use crate::tablebase::{ending_name, takes};

/// A tablebase verdict that ends a line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decided {
    /// Whether the side to move wins, and does not lose.
    pub win: bool,
    /// The tables that it takes.
    pub ends: Ends,
}

/// The tablebase verdict for the side to move of a position the format lets the
/// tables decide, at a counter of 0 and without castling rights: none but for a win
/// or a loss.
pub type Decides<'a, K> = dyn Fn(&Position<K>) -> Option<Decided> + 'a;
pub type Verdicts<'a, K> = &'a Decides<'a, K>;

/// The tables that end a proof's lines, as its header tells them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ends {
    /// The most pieces up to which the endings need no name.
    pub pieces: usize,
    /// The endings with more, by their material (`Position::material_key`), in order.
    pub endings: Vec<u64>,
}

impl Ends {
    pub(crate) fn name(&mut self, ending: u64) {
        if let Err(at) = self.endings.binary_search(&ending) {
            self.endings.insert(at, ending);
        }
    }

    pub(super) fn join(&mut self, other: &Ends) {
        self.pieces = self.pieces.max(other.pieces);
        for &ending in &other.endings {
            self.name(ending);
        }
    }

    /// Whether these are all the tables that a position's verdict takes.
    fn decide<K: Kind>(&self, pos: &Position<K>) -> bool {
        let mut named = |ending| self.endings.binary_search(&ending).is_ok();
        takes(pos, self.pieces as u32, &mut named)
    }
}

/// What the search's tables of distances tell of a position, for its side to move,
/// without the 50-move rule or by it.
pub type Distances<'a, K> = &'a dyn Fn(&Position<K>, bool) -> Option<Entry>;

/// A forced win from a position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Win {
    /// The most attacker moves that it takes.
    pub length: u32,
    /// The highest 50-move counter that the position is won so at.
    pub holds: u32,
}

impl Win {
    /// The win as the position before sees it, a move of which reached this one at
    /// `counter`: a capture or a pawn's move starts the counter again.
    #[inline(always)]
    pub(super) fn before(self, counter: u32) -> Win {
        let holds = if counter == 0 {
            LAST_COUNTER
        } else {
            self.holds - 1
        };
        Win { holds, ..self }
    }
}

/// How a walk of a version knows a position: from version 3 on by its class of
/// images, in version 2 by itself.
fn image<K: Kind>(images: Option<&Images>, pos: &Position<K>) -> Image {
    images.map_or_else(|| Image::alone(pos.key()), |images| images.of(pos))
}

/// A defender's reply, with how the walk knows the position after it and whether
/// it starts the 50-move counter again.
#[derive(Clone, Copy)]
struct Reply {
    image: Image,
    zeroes: bool,
    rank: u32,
}

impl Reply {
    /// The 50-move counter after the reply to a position.
    #[inline(always)]
    fn counter<K: Kind>(&self, pos: &Position<K>) -> u32 {
        let quiet = K::FIFTY && !self.zeroes;
        if quiet { pos.halfmoves() + 1 } else { 0 }
    }
}

/// The walk: `source` gives the attacker's move in a position that needs one
/// written and that the tables of distances do not win, from the attacker moves
/// left there and its legal moves in order.
struct Walk<'t, K: Walked, F> {
    attacker: Color,
    /// Those of version 3. Without them the walk is version 2's, which knows a win
    /// for its position alone, up to the counter it was found at.
    images: Option<&'static Images>,
    tables: Option<Verdicts<'t, K>>,
    distances: Option<Distances<'t, K>>,
    /// Whether the walk ends at the wins that `distances` tells, as where only a
    /// line is wanted.
    ends: bool,
    /// The verdicts that ended a line.
    verdicts: Ends,
    source: F,
    /// The moves written, as the file has them, and how many.
    body: Vec<u8>,
    written: u64,
    seen: Seen,
    walked: u64,
    /// Whether a line came back to a position, which releases before 0.10.0 refuse
    /// in version 2.
    returned: bool,
    /// The replies still to walk along the line, the last position's last.
    replies: Vec<Reply>,
    /// Room to list an attacker position's moves in.
    ranked: Vec<u64>,
    moves: Vec<Move>,
}

fn wrong<K: Kind>(pos: &Position<K>, what: &str) -> String {
    format!("{}: {what}", pos.fen())
}

/// The images that a version's walk knows positions by.
fn images(version: u8) -> Option<&'static Images> {
    (version > 2).then(Images::get)
}

impl<'t, K, F> Walk<'t, K, F>
where
    K: Walked,
    F: FnMut(&Position<K>, u32, &[Move]) -> Option<Move>,
{
    fn new(
        version: u8,
        attacker: Color,
        tables: Option<Verdicts<'t, K>>,
        source: F,
    ) -> Result<Self, String> {
        Ok(Walk {
            attacker,
            images: images(version),
            tables,
            distances: None,
            ends: false,
            verdicts: Ends::default(),
            source,
            body: Vec::new(),
            written: 0,
            seen: Seen::new()?,
            walked: 0,
            returned: false,
            replies: Vec::new(),
            ranked: Vec::new(),
            moves: Vec::new(),
        })
    }

    /// The root's win, within the bound it is written within.
    fn root(&mut self, root: &Position<K>, most: u32) -> Result<Win, String> {
        if root.turn() == self.attacker {
            self.attacks(root, image(self.images, root), most)
        } else {
            self.defends(root, most)
        }
    }

    /// The tables' verdict for the side to move where the format lets them
    /// decide.
    #[inline]
    fn verdict(&self, pos: &Position<K>) -> Option<Decided> {
        let tables = self.tables?;
        if pos.counter() != 0 || pos.has_castling() {
            return None;
        }
        tables(pos)
    }

    /// The win of an attacker position that the walk does not know, within
    /// `budget` attacker moves.
    fn attacks(&mut self, pos: &Position<K>, image: Image, budget: u32) -> Result<Win, String> {
        match K::stands(pos) {
            // The reply lost the game, as an Antichess move can.
            Ending::Won(winner) if winner == self.attacker => {
                let holds = LAST_COUNTER + 1;
                return Ok(Win { length: 0, holds });
            }
            Ending::Open => {}
            _ => return Err(wrong(pos, "the game ends before the win")),
        }
        let at = pos.counter();
        if at > LAST_COUNTER {
            return Err(wrong(pos, "past the 50-move limit"));
        }
        if let Some(win) = self.ends_at(pos, budget) {
            return Ok(win);
        }
        let (win, m) = match self.settled(pos, budget)? {
            Some(Settled { win, m, .. }) => (win, m),
            None => {
                let m = self.chosen(pos, budget)?;
                let after = pos.play(m);
                let win = self.defends(&after, budget - 1)?.before(after.counter());
                let length = 1 + win.length;
                (Win { length, ..win }, Some(m))
            }
        };
        debug_assert!(win.holds >= at && win.length <= budget);
        self.walked += 1;
        let known = match self.images {
            Some(_) => win,
            None => {
                // Known by now, it was met again below and won sooner there.
                self.returned |= self.seen.find(image.key, at, budget).is_some();
                Win { holds: at, ..win }
            }
        };
        let m = m.map(|m| image.there(m));
        self.seen.insert(Proven::new(image.key, known, m)?)?;
        Ok(win)
    }

    /// How the tables of distances win an attacker position within `budget` and
    /// before the 50-move rule could draw, if the walk ends there.
    fn ends_at(&self, pos: &Position<K>, budget: u32) -> Option<Win> {
        let distances = self.distances.filter(|_| self.ends)?;
        let counter = pos.counter();
        let settled = settle(distances(pos, false)?, true, counter, budget).or_else(|| {
            let entry = distances(pos, true)?;
            Some(settle_by_rule(entry, true, counter, budget))
        });
        match settled? {
            distances::Settled::Won { need, limit } => Some(Win {
                length: need,
                holds: limit,
            }),
            distances::Settled::Refuted { .. } => None,
        }
    }

    /// How an attacker position is won that needs no move written. Otherwise lists
    /// its legal moves in the format's order.
    fn settled(&mut self, pos: &Position<K>, budget: u32) -> Result<Option<Settled>, String> {
        let won = if let Some(Decided { win: true, ends }) = self.verdict(pos) {
            let (length, holds) = (0, 0);
            let win = Win { length, holds };
            let m = None;
            Some(Settled { win, ends, m })
        } else if budget == 0 {
            return Err(wrong(pos, "its line has no move left"));
        } else {
            let mut ranked = std::mem::take(&mut self.ranked);
            ranked.clear();
            // The tables of distances tell which check can win in two, but where a
            // verdict could end its lines.
            let distances = self.distances.filter(|_| self.tables.is_none());
            let soonest = LazyCell::new(|| distances?(pos, false));
            let may = |after: &Position<K>| match (distances, *soonest) {
                (Some(distances), Some(Entry::Win(plies))) => {
                    plies <= 3 && distances(after, false) == Some(Entry::Loss(plies - 1))
                }
                _ => true,
            };
            let won = settled(pos, budget, |pos| self.verdict(pos), may, &mut ranked);
            self.ranked = ranked;
            won
        };
        if let Some(won) = &won {
            self.verdicts.join(&won.ends);
        } else if self.ranked.is_empty() {
            return Err(wrong(pos, "the game ends before the win"));
        } else {
            self.moves.clear();
            let ranked = self.ranked.iter();
            self.moves.extend(ranked.map(|&rank| ranked_move(rank)));
        }
        Ok(won)
    }

    /// Writes the attacker's move, or leaves out its only one.
    fn chosen(&mut self, pos: &Position<K>, budget: u32) -> Result<Move, String> {
        if let [only] = self.moves[..] {
            return Ok(only);
        }
        let m = self.plays(pos, budget);
        let m = m.ok_or_else(|| wrong(pos, "no proof holds at its counter"))?;
        let index = self.moves.iter().position(|&legal| legal == m);
        let index = index.ok_or_else(|| wrong(pos, "the proof's move is not legal"))?;
        push_index(&mut self.body, index as u32);
        self.written += 1;
        Ok(m)
    }

    /// The attacker's move, of several listed.
    fn plays(&mut self, pos: &Position<K>, budget: u32) -> Option<Move> {
        self.quickest(pos, budget)
            .or_else(|| (self.source)(pos, budget, &self.moves))
    }

    /// The move listed that wins soonest by the tables of distances, within `budget`
    /// and before the 50-move rule could draw. They tell each position after it too,
    /// so a proof plays their win out to its end. Of several, the one that leaves the
    /// fewest positions to prove, and of those the first.
    fn quickest(&mut self, pos: &Position<K>, budget: u32) -> Option<Move> {
        let distances = self.distances?;
        let Entry::Win(soonest) = distances(pos, false)? else {
            return None;
        };
        let may_win = K::may_win(pos);
        // Where the soonest win comes too late, a slower one can still be in time.
        let tries = [(soonest - 1, false), (u32::MAX, true)];
        tries.into_iter().find_map(|(most, by_rule)| {
            let mut best = None;
            for at in 0..self.moves.len() {
                let m = self.moves[at];
                if !may_win(m) {
                    continue;
                }
                let after = pos.play(m);
                let Some(Entry::Loss(plies)) = distances(&after, by_rule) else {
                    continue;
                };
                let in_time = by_rule || after.counter() + plies <= LAST_COUNTER + 1;
                if plies / 2 >= budget
                    || !in_time
                    || plies > best.map_or(most, |(least, _, _)| least)
                {
                    continue;
                }
                let left = self.left(&after, budget - 1);
                if best.is_none_or(|(least, fewest, _)| (plies, left) < (least, fewest)) {
                    best = Some((plies, left, m));
                }
                if plies < soonest && left == 0 {
                    break;
                }
            }
            best.map(|(_, _, m)| m)
        })
    }

    /// How many of a defender position's replies the walk knows no win after yet,
    /// within `budget`. Version 2 does not ask, and so takes the first move, as it
    /// always did.
    fn left(&mut self, pos: &Position<K>, budget: u32) -> usize {
        if self.images.is_none() {
            return 0;
        }
        let start = self.replies.len();
        self.lists(pos);
        self.expects(start);
        let replies = self.replies[start..].iter();
        let left = replies.filter(|reply| self.known(pos, reply, budget).is_none());
        let left = left.count();
        self.replies.truncate(start);
        left
    }

    /// The win that the walk knows of the attacker position after a reply, within
    /// `budget`. The key says so before the reply is played.
    #[inline(always)]
    fn known(&self, pos: &Position<K>, reply: &Reply, budget: u32) -> Option<&Proven> {
        self.seen.find(reply.image.key, reply.counter(pos), budget)
    }

    /// The win of the attacker position after a reply, within `budget`. Most are
    /// known.
    #[inline(always)]
    fn after(&mut self, pos: &Position<K>, reply: Reply, budget: u32) -> Result<Win, String> {
        let win = match self.known(pos, &reply, budget) {
            Some(proven) => proven.win(),
            None => {
                let next = pos.play(ranked_move(reply.rank.into()));
                self.attacks(&next, reply.image, budget)?
            }
        };
        Ok(win.before(reply.counter(pos)))
    }

    /// The win of a defender position: the longest of the attacker positions after
    /// its replies, each within `budget` attacker moves, or at once where the
    /// attacker has won.
    fn defends(&mut self, pos: &Position<K>, budget: u32) -> Result<Win, String> {
        let start = self.replies.len();
        let mut ending = pos.ending(1);
        if ending == Ending::Open {
            self.lists(pos);
            if self.replies.len() == start {
                ending = pos.ending(0);
            }
        }
        let mut win = Win {
            length: 0,
            holds: LAST_COUNTER,
        };
        match ending {
            Ending::Won(winner) if winner == self.attacker => return Ok(win),
            Ending::Open => {}
            _ => return Err(wrong(pos, "the game ends without the win")),
        }
        if pos.counter() > LAST_COUNTER {
            return Err(wrong(pos, "past the 50-move limit"));
        }
        if let Some(Decided { win: false, ends }) = self.verdict(pos) {
            self.verdicts.join(&ends);
            self.replies.truncate(start);
            return Ok(Win { holds: 0, ..win });
        }
        self.replies[start..].sort_unstable_by_key(|reply| reply.rank);
        let end = self.replies.len();
        self.expects(start);
        for at in start..end {
            let walked = self.walked;
            let after = self.after(pos, self.replies[at], budget)?;
            win.length = win.length.max(after.length);
            win.holds = win.holds.min(after.holds);
            // What it fetched may be gone.
            if self.walked != walked {
                self.expects(at + 1);
            }
        }
        self.replies.truncate(start);
        Ok(win)
    }

    /// Lists a defender position's replies.
    fn lists(&mut self, pos: &Position<K>) {
        let images = self.images;
        let beside = images.and_then(|images| images.beside(pos));
        let mover = K::Mover::of_for(pos, false, false);
        pos.each_listed(
            &mover,
            |_| Take::List,
            |m, _, key, zeroes| {
                let image = match images {
                    None => Image::alone(key),
                    Some(images) => beside
                        .as_ref()
                        .and_then(|beside| beside.after(m, key))
                        .unwrap_or_else(|| images.of(&pos.play_to(m, key))),
                };
                let rank = rank(m, false) as u32;
                self.replies.push(Reply {
                    image,
                    zeroes,
                    rank,
                });
            },
        );
    }

    /// Has the processor fetch what the walk knows of the last replies.
    #[inline(always)]
    fn expects(&self, from: usize) {
        for reply in &self.replies[from..] {
            self.seen.expects(reply.image.key);
        }
    }

    /// A longest line from the root walked, `budget` attacker moves long: the
    /// walk's moves against the first of the replies that last longest, and
    /// whether it ends at a tablebase verdict.
    fn longest(&mut self, root: &Position<K>, mut budget: u32) -> Result<Longest, String> {
        let (mut pos, mut line) = (*root, Vec::new());
        loop {
            let moves = pos.legal_moves_only();
            if pos.ending(moves.as_slice().len()) != Ending::Open {
                return Ok((line, false));
            }
            let mut chosen = None;
            if pos.turn() == self.attacker {
                chosen = self.played(&pos, budget)?;
                budget = budget.saturating_sub(1);
            } else if self.verdict(&pos).is_none_or(|told| told.win) {
                let mut longest = None;
                for &m in moves.as_slice() {
                    let reply = Reply {
                        image: image(self.images, &pos.play(m)),
                        zeroes: pos.zeroes(m),
                        rank: rank(m, false) as u32,
                    };
                    let length = self.after(&pos, reply, budget)?.length;
                    if longest.is_none_or(|longest| length > longest) {
                        (longest, chosen) = (Some(length), Some(m));
                    }
                }
                budget = longest.unwrap_or(0);
            }
            let Some(m) = chosen else {
                return Ok((line, true));
            };
            line.push(pos.to_shakmaty(m));
            pos = pos.play(m);
        }
    }

    /// The attacker's move in a position of the walk, within `budget`: the one
    /// walked there, or where the walk ended before, the one it would play. None
    /// where the tables win it.
    fn played(&mut self, pos: &Position<K>, budget: u32) -> Result<Option<Move>, String> {
        let image = image(self.images, pos);
        if let Some(proven) = self.seen.find(image.key, pos.counter(), budget) {
            return Ok(proven.m().map(|m| image.back(m)));
        }
        if let Some(won) = self.settled(pos, budget)? {
            return Ok(won.m);
        }
        if let [only] = self.moves[..] {
            return Ok(Some(only));
        }
        let m = self.plays(pos, budget);
        m.map(Some)
            .ok_or_else(|| wrong(pos, "no move for its line"))
    }
}

/// Writes a proof that `attacker` wins from `root` within `most` attacker moves,
/// with the move that `source` gives in each attacker position that needs one
/// written, from the attacker moves left there and its legal moves in the format's
/// order, and with lines ended by the tables' verdicts where given.
pub fn write<K: Walked>(
    root: &K::Shakmaty,
    attacker: Color,
    most: u32,
    tables: Option<Verdicts<'_, K>>,
    source: impl FnMut(&Position<K>, u32, &[Move]) -> Option<Move>,
) -> Result<Written, String> {
    write_as(VERSION, root, attacker, most, tables, None, source)
}

/// `write` in one of the versions that are read, if it need not name endings, with the
/// wins that the search's tables of `distances` tell played out by them.
pub fn write_as<K: Walked>(
    version: u8,
    root: &K::Shakmaty,
    attacker: Color,
    most: u32,
    tables: Option<Verdicts<'_, K>>,
    distances: Option<Distances<'_, K>>,
    source: impl FnMut(&Position<K>, u32, &[Move]) -> Option<Move>,
) -> Result<Written, String> {
    let ends = false;
    let found = walked(
        version, root, attacker, most, tables, distances, ends, source,
    )?;
    // What the walk knew goes before zstd takes its room.
    drop(found.seen);
    let Ends { pieces, endings } = found.verdicts;
    let version = if endings.is_empty() { version } else { NAMED };
    let header = Header {
        version,
        variant: K::NAME,
        root: fen(root),
        attacker,
        tablebases: pieces,
        endings,
        moves: found.moves,
        positions: found.written,
    };
    let bytes = encode_body(&header, &found.body)?;
    Ok(Written {
        header,
        walked: found.walked,
        longest: found.longest,
        bytes,
    })
}

/// What a walk leaves.
struct Found {
    moves: u32,
    longest: Longest,
    verdicts: Ends,
    body: Vec<u8>,
    written: u64,
    walked: u64,
    seen: Seen,
}

/// Walks from `root` by the source's moves. A walk that wins a position again, and
/// sooner, can have counted a longer win than its longest line then shows. It goes
/// again, by the shortest wins that it found, until it counts no less. So does one of
/// version 2 with a line that comes back to a position, as no line does by those wins.
#[allow(clippy::too_many_arguments)]
fn walked<K: Walked>(
    version: u8,
    root: &K::Shakmaty,
    attacker: Color,
    mut most: u32,
    tables: Option<Verdicts<'_, K>>,
    distances: Option<Distances<'_, K>>,
    ends: bool,
    mut source: impl FnMut(&Position<K>, u32, &[Move]) -> Option<Move>,
) -> Result<Found, String> {
    let root = Position::of(root);
    let starts = usize::from(root.turn() == attacker);
    let mut before: Option<Found> = None;
    loop {
        let known = |pos: &Position<K>, budget| {
            let image = image(images(version), pos);
            let win = before.as_ref()?.seen.find(image.key, pos.counter(), budget);
            win?.m().map(|m| image.back(m))
        };
        let shortest = |pos: &Position<K>, budget, moves: &[Move]| {
            known(pos, budget).or_else(|| source(pos, budget, moves))
        };
        let mut walk = Walk::new(version, attacker, tables, shortest)?;
        (walk.distances, walk.ends) = (distances, ends);
        let moves = walk.root(&root, most)?.length;
        // The line looks into the checks that win in two, which the walk does not.
        let (written, walked, returned) = (walk.written, walk.walked, walk.returned);
        let longest = walk.longest(&root, moves)?;
        debug_assert_eq!(walk.written, written);
        let shown = (longest.0.len() + starts) / 2;
        let found = Found {
            moves,
            longest,
            verdicts: walk.verdicts,
            body: walk.body,
            written,
            walked,
            seen: walk.seen,
        };
        debug_assert!(before.is_none() || !returned);
        let sooner = before.is_none_or(|before| moves < before.moves);
        if !sooner || !returned && shown == moves as usize {
            return Ok(found);
        }
        most = moves;
        before = Some(found);
    }
}

/// What a proof tells without its moves.
pub struct Outline {
    /// Its length in attacker moves.
    pub moves: u32,
    /// Whether a tablebase verdict ends one of its lines.
    pub tablebases: bool,
    pub longest: Longest,
}

/// What the proof that `write_as` gives tells, without writing it: the search's
/// tables of `distances` give the rest of a line that reaches their wins, but where
/// a verdict may end it sooner. The proof holds every position from there on, which
/// can be millions. Where it comes back to one of them, its length may be another,
/// as either is a win's.
pub fn outline<K: Walked>(
    root: &K::Shakmaty,
    attacker: Color,
    most: u32,
    tables: Option<Verdicts<'_, K>>,
    distances: Distances<'_, K>,
    source: impl FnMut(&Position<K>, u32, &[Move]) -> Option<Move>,
) -> Result<Outline, String> {
    let (distances, ends) = (Some(distances), tables.is_none());
    let found = walked(
        VERSION, root, attacker, most, tables, distances, ends, source,
    )?;
    Ok(Outline {
        moves: found.moves,
        tablebases: found.verdicts != Ends::default(),
        longest: found.longest,
    })
}

/// How a proof read back wins each attacker position that its walk proves.
pub struct Wins<K> {
    images: Option<&'static Images>,
    seen: Seen,
    /// The verdicts that the proof lets the tables give.
    verdicts: Ends,
    game: PhantomData<fn() -> K>,
}

impl<K: Walked> Wins<K> {
    /// The key that the proof knows a position by: from version 3 on the same for
    /// all its images.
    pub fn key(&self, pos: &Position<K>) -> u64 {
        image(self.images, pos).key
    }

    /// The tables' verdict on a position where the proof lets them decide.
    pub fn verdict(&self, pos: &Position<K>, tables: &impl Tables<K::Shakmaty>) -> Option<bool> {
        told(pos, &self.verdicts, tables)
    }

    /// The length and the move of an attacker position at its counter, where the
    /// game is open: no move where the tables win it. Of a position that the proof
    /// does not cover it knows only a win at once.
    pub fn of(&self, pos: &Position<K>) -> Option<(u32, Option<Move>)> {
        let (image, at) = (image(self.images, pos), pos.counter());
        if let Some(proven) = self.seen.find(image.key, at, u32::MAX) {
            let m = proven.m().map(|m| image.back(m));
            return Some((proven.win().length, m));
        }
        // The walk leaves out the positions inside a check that wins in two.
        if at > LAST_COUNTER {
            return None;
        }
        K::listed(pos, &mut Vec::new()).map(|m| (1, Some(m)))
    }
}

/// `Wins::verdict`, for a proof that lets the tables give these `verdicts`.
fn told<K: Walked>(
    pos: &Position<K>,
    verdicts: &Ends,
    tables: &impl Tables<K::Shakmaty>,
) -> Option<bool> {
    let decide = pos.counter() == 0 && !pos.has_castling() && verdicts.decide(pos);
    decide.then(|| tables.verdict(&pos.to_game()?)).flatten()
}

/// Reads a proof back with the prover's own code: its root, and how it wins, the
/// tables' verdicts deciding where the proof lets them. A proof that does not walk
/// as it is written is an error.
pub fn read<K: Walked>(
    header: &Header,
    indices: &[u32],
    tables: &impl Tables<K::Shakmaty>,
) -> Result<(K::Shakmaty, Wins<K>), String> {
    let root = crate::chess::parse_fen_as(&header.root, K::CHESS960)?;
    let mut verdicts = Ends {
        pieces: header.tablebases,
        endings: header.endings.clone(),
    };
    verdicts.endings.sort_unstable();
    let decides = |pos: &Position<K>| {
        let win = told(pos, &verdicts, tables)?;
        let ends = Ends::default();
        Some(Decided { win, ends })
    };
    let mut next = 0;
    let source = |_: &Position<K>, _: u32, moves: &[Move]| {
        let index = *indices.get(next)? as usize;
        next += 1;
        moves.get(index).copied()
    };
    let mut walk = Walk::new(header.version, header.attacker, Some(&decides), source)?;
    let win = walk.root(&Position::of(&root), header.moves);
    let win = win.map_err(|error| {
        // A valid proof fails where a table is missing.
        let names = header.endings.iter().copied().map(ending_name);
        let names: Vec<_> = names.collect();
        if names.is_empty() {
            error
        } else {
            format!("{error} (it needs the tables of {})", names.join(", "))
        }
    })?;
    if win.length != header.moves || walk.written != indices.len() as u64 {
        return Err("the proof does not walk as it is written".into());
    }
    let wins = Wins {
        images: walk.images,
        seen: walk.seen,
        verdicts,
        game: PhantomData,
    };
    Ok((root, wins))
}
