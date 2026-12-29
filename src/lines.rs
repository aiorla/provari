//! A proof's lines, in every game, as `provari line` and the browser page
//! show them: the proof's move and every defence with the attacker moves it
//! lasts, a longest line, and the proof's tree as PGN; and for the page, how
//! many attacker moves the proof takes from any position it covers.
//!
//! A proof is read back by its own walk (`chess::format::read`), which tells
//! how it wins each attacker position at each 50-move counter: a position met
//! at two counters can have two moves.

use std::collections::HashMap;

use serde_json::{Value, json};
use shakmaty::san::{San, SanPlus};
use shakmaty::{Color, Move, Position as _, uci::UciMove};

use crate::board;
use crate::chess::format::{Header, Walked, Wins, decode, read};
use crate::chess::position::Position;
use crate::chess::{Ending, fen};

/// The tablebase verdict for the side to move: true for a win, false for a
/// loss, none for anything else or no tables. A proof lets them decide only
/// what its format does (`Wins::verdict`).
pub trait Verdicts<P> {
    fn verdict(&self, pos: &P) -> Option<bool>;
}

/// No tables.
impl<P> Verdicts<P> for () {
    fn verdict(&self, _: &P) -> Option<bool> {
        None
    }
}

impl<P, T: Verdicts<P>> Verdicts<P> for Option<&T> {
    fn verdict(&self, pos: &P) -> Option<bool> {
        self.and_then(|tables| tables.verdict(pos))
    }
}

impl Verdicts<shakmaty::variant::Atomic> for crate::tablebase::Tablebase {
    fn verdict(&self, pos: &shakmaty::variant::Atomic) -> Option<bool> {
        match self.probe(pos)? {
            crate::tablebase::Verdict::Win => Some(true),
            crate::tablebase::Verdict::Loss => Some(false),
            crate::tablebase::Verdict::Other => None,
        }
    }
}

impl Verdicts<shakmaty::Chess> for crate::tablebase::Syzygy<shakmaty::Chess> {
    fn verdict(&self, pos: &shakmaty::Chess) -> Option<bool> {
        match self.probe(pos)? {
            crate::tablebase::Verdict::Win => Some(true),
            crate::tablebase::Verdict::Loss => Some(false),
            crate::tablebase::Verdict::Other => None,
        }
    }
}

impl Verdicts<shakmaty::variant::Antichess>
    for crate::tablebase::Syzygy<shakmaty::variant::Antichess>
{
    fn verdict(&self, pos: &shakmaty::variant::Antichess) -> Option<bool> {
        if crate::antichess::syzygy::may_reach_locked(pos.board()) {
            return None;
        }
        match self.probe(pos)? {
            crate::tablebase::Verdict::Win => Some(true),
            crate::tablebase::Verdict::Loss => Some(false),
            crate::tablebase::Verdict::Other => None,
        }
    }
}

/// A subproof's tree size and length in attacker moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Measure {
    pub tree: u64,
    pub length: u32,
}

/// A proof read for its lines: its game, its attacker, how it wins each
/// attacker position, and the measures of the positions walked so far.
pub struct Proof<K> {
    variant: &'static str,
    attacker: Color,
    wins: Wins<K>,
    measures: HashMap<(u64, u32), Measure>,
}

/// Reads a proof's file for its lines: its root and the proof, with the
/// tables where its lines end at them.
pub fn open<K: Walked>(
    bytes: &[u8],
    tables: &impl Verdicts<K::Shakmaty>,
) -> Result<(K::Shakmaty, Proof<K>), String> {
    let (header, indices) = decode(bytes)?;
    of(&header, &indices, tables)
}

/// A proof from its header and moves.
pub fn of<K: Walked>(
    header: &Header,
    indices: &[u32],
    tables: &impl Verdicts<K::Shakmaty>,
) -> Result<(K::Shakmaty, Proof<K>), String> {
    let (root, wins) = read::<K>(header, indices, tables)?;
    let proof = Proof {
        variant: header.variant,
        attacker: header.attacker,
        wins,
        measures: HashMap::new(),
    };
    Ok((root, proof))
}

/// How the game stands.
fn stands<K: Walked>(pos: &Position<K>) -> Ending {
    pos.ending(usize::from(pos.has_legal_move()))
}

impl<K: Walked> Proof<K> {
    pub fn attacker(&self) -> Color {
        self.attacker
    }

    fn open(&self, pos: &Position<K>) -> bool {
        stands(pos) == Ending::Open
    }

    fn won(&self, pos: &Position<K>) -> bool {
        stands(pos) == Ending::Won(self.attacker)
    }

    /// Whether a line ends in an open defender position: the tables lose it.
    fn lost(&self, pos: &Position<K>, tables: &impl Verdicts<K::Shakmaty>) -> bool {
        self.wins.verdict(pos, tables) == Some(false)
    }

    /// The attacker's move: none at a tablebase win, the proof's otherwise.
    fn attacks(
        &self,
        pos: &Position<K>,
        tables: &impl Verdicts<K::Shakmaty>,
    ) -> Result<Option<board::Move>, String> {
        if self.wins.verdict(pos, tables) == Some(true) {
            return Ok(None);
        }
        match self.wins.of(pos) {
            Some((_, m)) => Ok(m),
            None => Err(format!("the proof has no move for {}", pos.fen())),
        }
    }

    /// The same, as shakmaty has them.
    pub fn proof_move(
        &self,
        pos: &K::Shakmaty,
        tables: &impl Verdicts<K::Shakmaty>,
    ) -> Result<Option<Move>, String> {
        let pos = Position::of(pos);
        Ok(self.attacks(&pos, tables)?.map(|m| pos.to_shakmaty(m)))
    }

    /// The subproof of an attacker position: its tree, the attacker
    /// positions along every line, and its length.
    fn measure(
        &mut self,
        pos: &Position<K>,
        tables: &impl Verdicts<K::Shakmaty>,
    ) -> Result<Measure, String> {
        let at = (self.wins.key(pos), pos.counter());
        if let Some(&measure) = self.measures.get(&at) {
            return Ok(measure);
        }
        let measure = match self.attacks(pos, tables)? {
            None => Measure { tree: 1, length: 0 },
            Some(m) => {
                let after = pos.play(m);
                if self.won(&after) {
                    Measure { tree: 0, length: 1 }
                } else {
                    let replies = self.measure_after(&after, tables)?;
                    Measure {
                        tree: replies.tree.saturating_add(1),
                        length: replies.length + 1,
                    }
                }
            }
        };
        self.measures.insert(at, measure);
        Ok(measure)
    }

    /// The replies' subproofs after an attacker's move: their trees summed
    /// and their longest length.
    fn measure_after(
        &mut self,
        after: &Position<K>,
        tables: &impl Verdicts<K::Shakmaty>,
    ) -> Result<Measure, String> {
        let mut total = Measure { tree: 0, length: 0 };
        if !self.open(after) || self.lost(after, tables) {
            return Ok(total);
        }
        for &reply in after.legal_moves_only().as_slice() {
            let next = after.play(reply);
            if !self.won(&next) {
                let child = self.measure(&next, tables)?;
                total.tree = total.tree.saturating_add(child.tree);
                total.length = total.length.max(child.length);
            }
        }
        Ok(total)
    }

    /// The defender's replies with the attacker moves each lasts, longest
    /// first and the larger subproof first among equals; none once the game
    /// or the tables have decided.
    fn replies(
        &mut self,
        after: &Position<K>,
        tables: &impl Verdicts<K::Shakmaty>,
    ) -> Result<Vec<(u32, board::Move)>, String> {
        if !self.open(after) || self.lost(after, tables) {
            return Ok(Vec::new());
        }
        let mut replies = Vec::new();
        for &reply in after.legal_moves_only().as_slice() {
            let next = after.play(reply);
            let lasts = if self.won(&next) {
                (0, 0)
            } else {
                let measure = self.measure(&next, tables)?;
                (measure.length, measure.tree)
            };
            replies.push((lasts, reply));
        }
        replies.sort_by_key(|&(lasts, _)| std::cmp::Reverse(lasts));
        Ok(replies
            .into_iter()
            .map(|((length, _), reply)| (length, reply))
            .collect())
    }

    /// A longest line from `pos`: the proof's moves against the replies that
    /// last longest, and whether it ends at a tablebase win.
    pub fn longest_line(
        &mut self,
        pos: &K::Shakmaty,
        tables: &impl Verdicts<K::Shakmaty>,
    ) -> Result<(Vec<Move>, bool), String> {
        let mut line = Vec::new();
        let mut here = Position::of(pos);
        while self.open(&here) {
            let m = if here.turn() == self.attacker {
                self.attacks(&here, tables)?
            } else {
                let replies = self.replies(&here, tables)?;
                replies.first().map(|&(_, reply)| reply)
            };
            let Some(m) = m else {
                return Ok((line, true));
            };
            line.push(here.to_shakmaty(m));
            here = here.play(m);
        }
        Ok((line, false))
    }

    /// Whether the attacker's move here ends the game.
    fn wins_at_once(
        &self,
        pos: &Position<K>,
        tables: &impl Verdicts<K::Shakmaty>,
    ) -> Result<bool, String> {
        let m = self.attacks(pos, tables)?;
        Ok(m.is_some_and(|m| self.won(&pos.play(m))))
    }

    /// The whole tree from `root` as a PGN game, as `provari line --pgn`
    /// writes it, handing `report` the moves and comments written so far
    /// every few thousand.
    pub fn pgn(
        &mut self,
        root: &K::Shakmaty,
        tables: &impl Verdicts<K::Shakmaty>,
        report: &mut dyn FnMut(u64),
    ) -> Result<String, String> {
        let mut lines = Lines {
            proof: self,
            tables,
            until: None,
            report,
            written: 0,
        };
        Ok(lines.tree(root.clone(), &fen(root))?.0)
    }

    /// How many attacker moves the proof takes to win from `pos`, whoever
    /// is to move, a tablebase win counted as reached: none where it does not
    /// cover `pos`, and 0 where the attacker has won.
    pub fn value(&mut self, pos: &K::Shakmaty, tables: &impl Verdicts<K::Shakmaty>) -> Option<u32> {
        let pos = Position::of(pos);
        match stands(&pos) {
            Ending::Won(winner) if winner == self.attacker => return Some(0),
            Ending::Open => {}
            _ => return None,
        }
        let measure = if pos.turn() == self.attacker {
            self.measure(&pos, tables)
        } else {
            self.measure_after(&pos, tables)
        };
        measure.ok().map(|measure| measure.length)
    }
}

/// A proof's lines from the position after `played` (SAN or UCI, move
/// numbers allowed), as JSON: against the proof's moves, the most attacker
/// moves the defender can last from there, the proof's move, each defence
/// with the attacker moves it lasts, longest first, and a longest line. With
/// `pgn`, the proof's tree from there too, as PGN, ending its lines where
/// the proof wins within `until` attacker moves.
pub fn show<K: Walked>(
    root: K::Shakmaty,
    proof: &mut Proof<K>,
    tables: &impl Verdicts<K::Shakmaty>,
    played: &str,
    pgn: bool,
    until: Option<u32>,
) -> Result<(Value, Option<String>), String> {
    let attacker = proof.attacker;
    let mut quiet = |_| {};
    let mut lines = Lines {
        proof,
        tables,
        until,
        report: &mut quiet,
        written: 0,
    };
    let mut pos = root;
    let ends = "the proof ends here, at a tablebase win";
    for token in played.split_whitespace() {
        // A move number, alone or before its move: "6.", "6...", "7.e4".
        let text = match token.find(|c: char| !c.is_ascii_digit()) {
            Some(i) if token[i..].starts_with('.') => token[i..].trim_start_matches('.'),
            _ => token,
        };
        if text.is_empty() {
            continue;
        }
        if !lines.open(&pos) {
            return Err("the game is over here".into());
        }
        let m = text
            .parse::<San>()
            .ok()
            .and_then(|san| san.to_move(&pos).ok())
            .or_else(|| text.parse::<UciMove>().ok()?.to_move(&pos).ok())
            .ok_or(format!("{token} is not a legal move here"))?;
        if pos.turn() == attacker {
            match lines.proof_move(&pos)? {
                None => return Err(ends.into()),
                Some(proved) if proved != m => {
                    return Err(format!(
                        "the proof plays {} here, not {token}",
                        SanPlus::from_move(pos.clone(), proved)
                    ));
                }
                Some(_) => {}
            }
        } else if lines.proof.lost(&Position::of(&pos), lines.tables) {
            return Err(ends.into());
        }
        pos.play_unchecked(m);
    }
    if !lines.open(&pos) {
        return Err("the game is over here".into());
    }
    let fen = fen(&pos);
    let mut result = json!({ "fen": fen });
    let mut after = pos.clone();
    if pos.turn() == attacker {
        let Some(m) = lines.proof_move(&pos)? else {
            result["moves"] = json!(0);
            result["line"] = json!("(tablebase win)");
            return Ok((result, None));
        };
        result["move"] = json!(SanPlus::from_move(pos.clone(), m).to_string());
        after.play_unchecked(m);
    }
    let defences = lines.replies(&after)?;
    let longest = defences.first().map_or(0, |d| d.0);
    result["moves"] = json!(longest + u32::from(pos.turn() == attacker));
    result["defences"] = json!(
        defences
            .iter()
            .map(|&(length, reply)| json!([
                SanPlus::from_move(after.clone(), reply).to_string(),
                length
            ]))
            .collect::<Vec<_>>()
    );
    let (longest, at_table) = lines.proof.longest_line(&pos, lines.tables)?;
    let mut line = Vec::new();
    let mut here = pos.clone();
    for (i, &m) in longest.iter().enumerate() {
        line.push(play(&mut here, m, i == 0));
    }
    if at_table {
        line.push("(tablebase win)".to_owned());
    }
    result["line"] = json!(line.join(" "));
    let mut text = None;
    if pgn {
        let (tree, moves) = lines.tree(pos, &fen)?;
        text = Some(tree);
        result["pgn_moves"] = json!(moves);
    }
    Ok((result, text))
}

/// A proof read for its lines from a position, with the tables, and where
/// its PGN tree stops.
struct Lines<'a, K, T> {
    proof: &'a mut Proof<K>,
    tables: &'a T,
    /// Where the tree stops: at positions the proof wins within this many
    /// attacker moves.
    until: Option<u32>,
    /// Hears the moves and comments written so far, every few thousand.
    report: &'a mut dyn FnMut(u64),
    written: u64,
}

impl<K: Walked, T: Verdicts<K::Shakmaty>> Lines<'_, K, T> {
    fn open(&self, pos: &K::Shakmaty) -> bool {
        self.proof.open(&Position::of(pos))
    }

    fn proof_move(&self, pos: &K::Shakmaty) -> Result<Option<Move>, String> {
        self.proof.proof_move(pos, self.tables)
    }

    fn replies(&mut self, after: &K::Shakmaty) -> Result<Vec<(u32, Move)>, String> {
        let after = Position::of(after);
        let replies = self.proof.replies(&after, self.tables)?.into_iter();
        Ok(replies
            .map(|(length, reply)| (length, after.to_shakmaty(reply)))
            .collect())
    }

    /// The proof's tree from `pos`, whose FEN is `fen`, as a PGN game, and
    /// the moves it writes.
    fn tree(&mut self, pos: K::Shakmaty, fen: &str) -> Result<(String, usize), String> {
        let attacker = self.proof.attacker;
        let (us, them) = if attacker.is_white() {
            ("White", "Black")
        } else {
            ("Black", "White")
        };
        let cut = self.until.map_or(String::new(), |until| {
            format!(" Lines end where the proof wins within {until} moves.")
        });
        let mut tokens = vec![format!(
            "{{The proof's tree. The main line is {them}'s longest defence and the \
             variations are its other defences, except those after which {us} wins \
             at once. At each branch, mate in N counts {us}'s moves in the proof \
             from there, a tablebase win counted as reached.{cut}}}"
        )];
        self.pgn(pos, &mut tokens, true)?;
        let outcome = if attacker.is_white() { "1-0" } else { "0-1" };
        let moves = tokens
            .iter()
            .filter(|token| !token.starts_with(['{', '(', ')']))
            .count();
        tokens.push(outcome.to_owned());
        let variant = match pgn_variant(self.proof.variant) {
            Some(name) => format!("[Variant \"{name}\"]\n"),
            None => String::new(),
        };
        let text = format!(
            "[Event \"Proof\"]\n[Site \"?\"]\n[Date \"????.??.??\"]\n[Round \"?\"]\n\
             [White \"?\"]\n[Black \"?\"]\n[Result \"{outcome}\"]\n{variant}\
             [SetUp \"1\"]\n[FEN \"{fen}\"]\n\n{}\n\n",
            movetext(&tokens)
        );
        Ok((text, moves))
    }

    /// Writes a move or a comment of the tree, and reports every few
    /// thousand.
    fn write(&mut self, tokens: &mut Vec<String>, token: String) {
        tokens.push(token);
        self.written += 1;
        if self.written.is_multiple_of(4096) {
            (self.report)(self.written);
        }
    }

    /// Writes the proof's tree from `pos` as PGN movetext: the attacker's
    /// moves, the defence that lasts longest as the main line and the others
    /// as variations, but those after which the attacker wins at once, and at
    /// each branch the attacker moves each defence lasts; with `until`, a
    /// defence that lasts no longer ends its line there.
    fn pgn(
        &mut self,
        mut pos: K::Shakmaty,
        tokens: &mut Vec<String>,
        mut numbered: bool,
    ) -> Result<(), String> {
        while self.open(&pos) {
            if pos.turn() == self.proof.attacker {
                let Some(m) = self.proof_move(&pos)? else {
                    self.write(tokens, "{tablebase win}".to_owned());
                    break;
                };
                self.write(tokens, play(&mut pos, m, numbered));
                numbered = false;
                continue;
            }
            let replies = self.replies(&pos)?;
            let Some(&(lasts, main)) = replies.first() else {
                self.write(tokens, "{tablebase win}".to_owned());
                break;
            };
            let mut others = Vec::new();
            for &(length, reply) in &replies[1..] {
                let mut next = pos.clone();
                next.play_unchecked(reply);
                let next = Position::of(&next);
                if !self.proof.won(&next) && !self.proof.wins_at_once(&next, self.tables)? {
                    others.push((length, reply));
                }
            }
            let until = self.until;
            let short = |length: u32| until.is_some_and(|until| length <= until);
            let ends = short(lasts);
            let before = pos.clone();
            self.write(tokens, play(&mut pos, main, numbered));
            if !others.is_empty() || ends {
                self.write(tokens, format!("{{mate in {lasts}}}"));
            }
            for &(length, reply) in &others {
                let mut next = before.clone();
                tokens.push("(".to_owned());
                self.write(tokens, play(&mut next, reply, true));
                self.write(tokens, format!("{{mate in {length}}}"));
                if !short(length) {
                    self.pgn(next, tokens, false)?;
                }
                tokens.push(")".to_owned());
            }
            if ends {
                break;
            }
            numbered = !others.is_empty();
        }
        Ok(())
    }
}

/// A game's name in a PGN's Variant tag, as Lichess writes it: none for
/// standard chess.
fn pgn_variant(variant: &str) -> Option<&'static str> {
    match variant {
        "atomic" => Some("Atomic"),
        "chess960" => Some("Chess960"),
        "3check" => Some("Three-check"),
        "crazyhouse" => Some("Crazyhouse"),
        "antichess" => Some("Antichess"),
        _ => None,
    }
}

/// Plays a move and writes it in SAN, numbered as PGN numbers it: always for
/// White, for Black where `numbered`.
pub fn play<P: shakmaty::Position>(pos: &mut P, m: Move, numbered: bool) -> String {
    let number = pos.fullmoves().get();
    let white = pos.turn().is_white();
    let san = SanPlus::from_move_and_play_unchecked(pos, m);
    match (white, numbered) {
        (true, _) => format!("{number}. {san}"),
        (false, true) => format!("{number}... {san}"),
        (false, false) => san.to_string(),
    }
}

/// PGN movetext from its tokens, in lines of at most 79 characters where
/// tokens allow, with variations in parentheses that hug their moves.
fn movetext(tokens: &[String]) -> String {
    let mut text = String::new();
    let mut width = 0;
    let mut glued = true;
    for token in tokens {
        if !glued && token != ")" {
            if width + 1 + token.len() > 79 {
                text.push('\n');
                width = 0;
            } else {
                text.push(' ');
                width += 1;
            }
        }
        text.push_str(token);
        width += token.len();
        glued = token == "(";
    }
    text
}

#[cfg(test)]
mod tests {
    use shakmaty::{Chess, Position as _, uci::UciMove};

    use super::{open, show};
    use crate::board::Atom;
    use crate::chess::position::Standard;
    use crate::format::{small, small_defended};

    fn play<P: shakmaty::Position + Clone>(pos: &P, uci: &str) -> P {
        let m = uci.parse::<UciMove>().unwrap().to_move(pos).unwrap();
        let mut next = pos.clone();
        next.play_unchecked(m);
        next
    }

    /// The page's PGN tree is the one `provari line --pgn` writes.
    #[test]
    fn writes_the_tree_as_the_line_command() {
        let (_, bytes) = small();
        let (root, mut proof) = open::<Atom>(&bytes, &()).unwrap();
        let (shown, pgn) = show(root.clone(), &mut proof, &(), "", true, None).unwrap();
        let mut reports = 0;
        assert_eq!(
            proof.pgn(&root, &(), &mut |_| reports += 1).unwrap(),
            pgn.unwrap()
        );
        // Too few moves and comments to report any.
        assert_eq!(
            (reports, shown["pgn_moves"].as_u64().unwrap() < 4096),
            (0, true)
        );
    }

    /// The attacker moves the page shows: 4 at the root, one fewer after the
    /// proof's move, none off the proof, and 0 once its longest line wins.
    #[test]
    fn values_follow_the_proof() {
        let (_, bytes) = small();
        let (root, mut proof) = open::<Atom>(&bytes, &()).unwrap();
        assert_eq!(proof.value(&root, &()), Some(4));
        assert_eq!(proof.value(&play(&root, "g5f7"), &()), Some(3));
        assert_eq!(proof.value(&play(&root, "h4h5"), &()), None);
        // A failed walk leaves the next one unharmed.
        assert_eq!(proof.value(&root, &()), Some(4));
        let (line, at_table) = proof.longest_line(&root, &()).unwrap();
        assert!(!at_table);
        assert_eq!(line.len(), 7);
        let end = line.iter().fold(root, |mut pos, &m| {
            pos.play_unchecked(m);
            pos
        });
        assert_eq!(proof.value(&end, &()), Some(0));
    }

    /// A proof whose root has the defender to move shows its defences
    /// first, with no move of its own there, and its tree starts with
    /// them.
    #[test]
    fn shows_a_proof_from_the_defender_to_move() {
        let (_, bytes) = small_defended();
        let (root, mut proof) = open::<Atom>(&bytes, &()).unwrap();
        let (shown, pgn) = show(root.clone(), &mut proof, &(), "", true, None).unwrap();
        assert_eq!(
            (shown["moves"].as_u64(), shown.get("move")),
            (Some(3), None)
        );
        assert_eq!(shown["defences"][0][1], 3);
        let pgn = pgn.unwrap();
        assert!(
            pgn.contains("[Result \"1-0\"]") && pgn.contains("}\n1... "),
            "{pgn}"
        );
        assert_eq!(proof.value(&root, &()), Some(3));
    }

    /// Standard chess's proofs show as Atomic's do, without a Variant tag:
    /// a back-rank mate.
    #[test]
    fn shows_a_chess_proof() {
        let root: Chess = crate::chess::parse_fen("6k1/5ppp/8/8/8/8/8/R3R1K1 w - - 0 1").unwrap();
        let white = shakmaty::Color::White;
        // Its mates in one need no move written.
        let written =
            crate::chess::format::write::<Standard>(&root, white, 10, None, |_, _, _| None);
        let bytes = written.unwrap().bytes;
        let (root, mut proof) = open::<Standard>(&bytes, &()).unwrap();
        let (shown, pgn) = show(root, &mut proof, &(), "", true, None).unwrap();
        assert_eq!(
            (&shown["moves"], &shown["move"]),
            (&1.into(), &"Ra8#".into()),
            "{shown}"
        );
        let pgn = pgn.unwrap();
        assert!(!pgn.contains("[Variant"), "{pgn}");
    }
}
