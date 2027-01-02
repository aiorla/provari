//! Atomic's wins worked out from a position alone, on the prover's board
//! (`short`), which the search counts as the proofs' walk does, and the
//! bridge from Atomic's search and tools to the proof format every game
//! shares (`chess::format`): a proof written from the search's moves, with
//! Atomic's tablebase verdicts, and read back as one move a board for
//! `line`, `refine`, `uci` and the browser.

use shakmaty::{CastlingSide, Color, Role, variant::Atomic};

use crate::board::{Atom, Move, Position};
#[cfg(test)]
use crate::chess::format::Header;
use crate::chess::format::{self as common, Outline, Written};
use crate::dfpn::Dfpn;
use crate::moves::{self, Mover};
use crate::proofs::SHORT;
#[cfg(test)]
use crate::search::hash;
use crate::tablebase::{Tablebase, Verdict};
#[cfg(test)]
use crate::walk;

/// The file extension of a proof.
pub const EXTENSION: &str = common::EXTENSION;
/// A bound on a proof's length for writing one from moves that hold a win
/// of unknown length: the most attacker moves a check walks.
pub const MOST: u32 = 10_000;

/// How a game stands for the attacker.
#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Won,
    /// Over otherwise, or at the 50-move limit.
    Failed,
    Open,
}

/// How the game stands, as Lichess's rules have it: a king exploded, a
/// mate, a stalemate, too little material for either side to win, the
/// 50-move limit. `legal` holds the side to move's legal moves.
fn judge(pos: &Position, attacker: Color, legal: &[Move]) -> State {
    if pos.king(!attacker).is_none() {
        return State::Won;
    }
    if pos.king(attacker).is_none() {
        return State::Failed;
    }
    if legal.is_empty() {
        return if pos.in_check() && pos.turn() != attacker {
            State::Won
        } else {
            State::Failed
        };
    }
    if moves::cannot_win(pos, Color::White) && moves::cannot_win(pos, Color::Black) {
        return State::Failed;
    }
    if pos.halfmoves() >= 100 {
        return State::Failed;
    }
    State::Open
}

#[cfg(test)]
fn state(pos: &Position, attacker: Color) -> State {
    judge(pos, attacker, &legal_moves(pos))
}

/// Whether the attacker's move just played won at once: the defender's king
/// exploded, which only a capture does, or the defender mated, which only a
/// check does.
fn won_at_once(next: &Position, attacker: Color, capture: bool, check: bool) -> bool {
    (capture && next.king(!attacker).is_none()) || (check && !moves::has_legal_move(next))
}

fn legal_moves(pos: &Position) -> Vec<Move> {
    let pseudo = pos.pseudo_legal();
    let mut legal = Vec::with_capacity(pseudo.as_slice().len());
    legal.extend(pseudo.as_slice().iter().copied().filter(|&m| pos.legal(m)));
    legal
}

/// A move's number in the format's order: the square it leaves, the square it
/// reaches (the king's, castling), its promotion.
fn number(pos: &Position, m: Move) -> u32 {
    let to = if m.is_castle() {
        CastlingSide::from_queen_side(m.to() < m.from()).king_to(pos.turn())
    } else {
        m.to()
    };
    let promotion = match m.promotion() {
        None => 0,
        Some(Role::Knight) => 1,
        Some(Role::Bishop) => 2,
        Some(Role::Rook) => 3,
        Some(_) => 4,
    };
    (m.from() as u32 * 64 + to as u32) * 5 + promotion
}

fn is_capture(pos: &Position, m: Move) -> bool {
    m.is_en_passant()
        || pos
            .piece_at(m.to())
            .is_some_and(|piece| piece.color != pos.turn())
}

/// A defender position's legal moves in the order a walk takes them.
pub fn replies(pos: &Position) -> Vec<Move> {
    let mut replies = legal_moves(pos);
    replies.sort_unstable_by_key(|&m| number(pos, m));
    replies
}

/// A win of at most `SHORT` attacker moves in an open position, worked out
/// from the position alone: its length as the search counts one, a tablebase
/// win counting none where it is reached, and the attacker's move where it
/// is to move, none for a tablebase win. The shortest comes first, so that
/// the lengths shrink along every line these moves follow. For a search whose
/// proofs have dropped their short ones (`Proofs::drop_short`): it works them
/// out again here, and so do the moves it gives a proof's walk.
pub fn short(
    pos: &Position,
    attacker: Color,
    tablebase: Option<&Tablebase>,
) -> Option<(u32, Option<Move>)> {
    if pos.turn() != attacker {
        return (0..=SHORT)
            .find(|&moves| lost_within(pos, attacker, tablebase, moves))
            .map(|moves| (moves, None));
    }
    let legal = legal_moves(pos);
    if judge(pos, attacker, &legal) != State::Open {
        return None;
    }
    if held_verdict(pos, tablebase) == Some(Verdict::Win) {
        return Some((0, None));
    }
    (1..=SHORT).find_map(|moves| {
        win_within(pos, attacker, tablebase, moves, &legal).map(|m| (moves, Some(m)))
    })
}

/// A move with which the attacker wins within `moves` of its moves: at once,
/// or into a position the defender is lost in within one move less.
fn win_within(
    pos: &Position,
    attacker: Color,
    tablebase: Option<&Tablebase>,
    moves: u32,
    legal: &[Move],
) -> Option<Move> {
    legal.iter().copied().find(|&m| {
        let next = pos.play(m);
        won_at_once(&next, attacker, is_capture(pos, m), next.in_check())
            || lost_within(&next, attacker, tablebase, moves - 1)
    })
}

/// Whether the defender, to move in an open position, is lost within `moves`
/// more attacker moves: the tables give the position lost, or its every move
/// reaches a tablebase win or a position the attacker wins from in so many.
/// The answer is a plain truth about the position, so the replies go in any
/// order and each is made only when the ones before have not refuted the
/// win, which the first one usually does.
fn lost_within(pos: &Position, attacker: Color, tablebase: Option<&Tablebase>, moves: u32) -> bool {
    if moves == 0 {
        return tablebase.is_some_and(|tables| lost_at_once(pos, attacker, tables));
    }
    if !open_but_moves(pos, attacker) {
        return false;
    }
    if held_verdict(pos, tablebase) == Some(Verdict::Loss) {
        return moves::has_legal_move(pos);
    }
    let mut any = false;
    for &reply in pos.pseudo_legal().as_slice() {
        if !pos.legal(reply) {
            continue;
        }
        any = true;
        if !wins_within(&pos.play(reply), attacker, tablebase, moves) {
            return false;
        }
    }
    // With no move, the game is over.
    any
}

/// Whether the attacker, to move, has the game open and wins within `moves`
/// of its moves: by the tables, at once, or into a position the defender is
/// lost in within one move less.
fn wins_within(pos: &Position, attacker: Color, tablebase: Option<&Tablebase>, moves: u32) -> bool {
    if moves == 1 {
        return wins_within_one(pos, attacker, tablebase);
    }
    let legal = legal_moves(pos);
    judge(pos, attacker, &legal) == State::Open
        && (held_verdict(pos, tablebase) == Some(Verdict::Win)
            || win_within(pos, attacker, tablebase, moves, &legal).is_some())
}

/// `wins_within` in one move, which a short win's every line asks of its
/// last attacker move, without the moves made: a capture that explodes the
/// king is found from the board, and a move that neither captures nor
/// checks wins only where the tables can come into it.
fn wins_within_one(pos: &Position, attacker: Color, tablebase: Option<&Tablebase>) -> bool {
    if !open_but_moves(pos, attacker) {
        return false;
    }
    // A move can reach the tables, the attacker's capture and then each
    // defence taking ten pieces off the board at most (`lost_at_once`); a
    // plain move takes none.
    let pieces = pos.occupied().count();
    let tables = tablebase.filter(|tables| pieces <= tables.max_pieces() + 20);
    let plain_tables = tables.filter(|tables| pieces <= tables.max_pieces() + 10);
    if tables.is_some_and(|tables| pieces <= tables.max_pieces()) {
        if !moves::has_legal_move(pos) {
            return false;
        }
        if held_verdict(pos, tablebase) == Some(Verdict::Win) {
            return true;
        }
    }
    // Such a capture is legal, so the game is open.
    if moves::exploding_capture(pos, attacker).is_some() {
        return true;
    }
    let mover = Mover::new(pos);
    pos.pseudo_legal().as_slice().iter().any(|&m| {
        let plain = mover.plain(m);
        if (plain && plain_tables.is_none()) || !mover.legal(m) {
            return false;
        }
        let effect = mover.effect(m);
        mover.explodes_them(&effect)
            || (!plain && mover.gives_check(m, &effect) && !moves::has_legal_move(&pos.play(m)))
            || tables.is_some_and(|tables| lost_at_once(&pos.play(m), attacker, tables))
    })
}

/// Whether the defender, to move, is lost to the tables with no attacker
/// move left: the position open and lost, or its every move a capture into
/// a position the tables win. A move that is not such a capture, the usual
/// first, settles it without a probe.
fn lost_at_once(pos: &Position, attacker: Color, tables: &Tablebase) -> bool {
    // A capture takes ten pieces off the board at most, and no other move
    // any.
    let pieces = pos.occupied().count();
    if pieces > tables.max_pieces() + 10 {
        return false;
    }
    if pieces > tables.max_pieces() {
        let base = pos.child_base();
        for &reply in pos.pseudo_legal().as_slice() {
            if !pos.legal(reply) {
                continue;
            }
            let effect = pos.effect(reply, base);
            if !effect.capture || effect.occupied.count() > tables.max_pieces() {
                return false;
            }
        }
    }
    let replies = legal_moves(pos);
    if judge(pos, attacker, &replies) != State::Open {
        return false;
    }
    if held_verdict(pos, Some(tables)) == Some(Verdict::Loss) {
        return true;
    }
    replies.into_iter().all(|reply| {
        let next = pos.play(reply);
        let legal = legal_moves(&next);
        judge(&next, attacker, &legal) == State::Open
            && held_verdict(&next, Some(tables)) == Some(Verdict::Win)
    })
}

/// Whether the game is open by `judge` but for its legal moves: both kings
/// on the board, either side able to win, the 50-move limit not reached.
fn open_but_moves(pos: &Position, attacker: Color) -> bool {
    pos.halfmoves() < 100
        && pos.king(!attacker).is_some()
        && pos.king(attacker).is_some()
        && !(moves::cannot_win(pos, Color::White) && moves::cannot_win(pos, Color::Black))
}

/// The tablebase verdict for the side to move, where a proof written with
/// these tables allows one (`Walk::verdict`).
fn held_verdict(pos: &Position, tablebase: Option<&Tablebase>) -> Option<Verdict> {
    let tables = tablebase?;
    if pos.halfmoves() != 0
        || pos.has_castling_rights()
        || pos.occupied().count() > tables.max_pieces()
    {
        return None;
    }
    tables.probe_held(&pos.to_atomic()).ok()
}

/// The proof that the search's attacker wins from `root` within `moves`, as the
/// search left it, its moves worked out by `threads` threads
/// (`Dfpn::with_moves_ahead`), with lines ended by the tables' verdicts where given.
pub fn from_search(
    search: &Dfpn<'_>,
    root: &Atomic,
    moves: u32,
    tablebase: Option<&Tablebase>,
    threads: usize,
) -> Result<Written, String> {
    let decides = |pos: &Position| tablebase?.decides(pos);
    let tables: Option<common::Verdicts<'_, Atom>> = tablebase.is_some().then_some(&decides);
    // Where a line may end at a verdict, the search's own win can be shorter than the
    // one that the tables of distances tell, and `Dfpn::proof_move` compares them.
    let told = |pos: &Position, by_rule| search.distance(pos, by_rule);
    let distances: Option<common::Distances<'_, Atom>> = tables.is_none().then_some(&told);
    let (version, attacker) = (common::VERSION, search.attacker());
    search.with_moves_ahead(threads, |winning_move| {
        let source = |pos: &Position, _: u32, _: &[Move]| winning_move(pos);
        common::write_as(version, root, attacker, moves, tables, distances, source)
    })
}

/// What the proof that `from_search` gives without verdicts tells, without writing it.
pub fn outline_search(
    search: &Dfpn<'_>,
    root: &Atomic,
    moves: u32,
    threads: usize,
) -> Result<Outline, String> {
    let told = |pos: &Position, by_rule| search.distance(pos, by_rule);
    search.with_moves_ahead(threads, |winning_move| {
        let source = |pos: &Position, _: u32, _: &[Move]| winning_move(pos);
        common::outline(root, search.attacker(), moves, None, &told, source)
    })
}

/// The root, attacker and moves of an Atomic proof, one move a position as
/// `walk` keeps them (`walk::strategy`).
#[cfg(test)]
fn strategy(
    header: &Header,
    indices: &[u32],
    tablebase: Option<&Tablebase>,
) -> Result<(Atomic, Color, walk::Moves), String> {
    if header.variant != "atomic" {
        return Err(format!("a proof of {}, not of atomic", header.variant));
    }
    walk::strategy::<Atom>(header, indices, &tablebase)
}

#[cfg(test)]
pub const CIRCLE: &str = "2Nk1N2/2R4p/3PP3/8/7P/8/8/7K b - - 0 1";

/// White's move in `CIRCLE`'s win, for a position's FEN: below the counter 6
/// A goes to B and B checks; from 6 on, and with `furthest`, as a search
/// asked for the moves that hold furthest gives them, B goes to A and A
/// checks. With White's king on g1 and White to move, a root for proofs of
/// the side to move, which reaches `CIRCLE`.
#[cfg(test)]
pub fn circle_move(fen: &str, furthest: bool) -> Option<&'static str> {
    let mut fields = fen.split(' ');
    let board = fields.next()?;
    let high = furthest || fields.nth(3)?.parse::<u32>().ok()? >= 6;
    Some(match board {
        "2Nk1N2/2R4p/3PP3/8/7P/8/8/6K1" => "g1h1",
        // The king moved first, or after the pawn's single step: the check
        // and the mate.
        "2N1kN2/2R4p/3PP3/8/7P/8/8/7K" | "2N1kN2/2R5/3PP2p/8/7P/8/7K/8" => "c7e7",
        // After the pawn's single step and after its double one, a king
        // move, which tells the two ways to h5 apart.
        "2Nk1N2/2R5/3PP2p/8/7P/8/8/7K" | "2Nk1N2/2R5/3PP3/7p/7P/8/8/7K" => "h1h2",
        // A and B.
        "2N1kN2/2R5/3PP3/7p/7P/8/7K/8" if high => "c7e7",
        "2N1kN2/2R5/3PP3/7p/7P/8/7K/8" => "c7f7",
        "2Nk1N2/5R2/3PP3/7p/7P/8/7K/8" if high => "f7c7",
        "2Nk1N2/5R2/3PP3/7p/7P/8/7K/8" => "f7d7",
        // The rook's way round to B: b7, a7, g7, f7.
        "2Nk1N2/2R5/3PP3/7p/7P/8/7K/8" => "c7b7",
        "2N1kN2/1R6/3PP3/7p/7P/8/7K/8" => "b7a7",
        "2Nk1N2/R7/3PP3/7p/7P/8/7K/8" => "a7g7",
        "2N1kN2/6R1/3PP3/7p/7P/8/7K/8" => "g7f7",
        // The mates.
        _ if board.starts_with("2Nk1N2/4R") => "e7e8",
        _ if board.starts_with("2N1kN2/3R") => "d7d8",
        _ => return None,
    })
}

/// A mate in 4, a position and its move a line: a quiet knight move first.
#[cfg(test)]
pub const SMALL: &str = r#"{"moves":4,"root":"rnbqkb1r/1pp1n1pp/p2p4/3P1pN1/4p2P/2N5/PPP1PPP1/R1BQKB1R w KQkq - 0 1"}
{"fen":"rnbqkb1r/1pp1n1pp/p2p4/3P1pN1/4p2P/2N5/PPP1PPP1/R1BQKB1R w KQkq - 0 1","move":"g5f7"}
{"fen":"rnb1kb1r/1ppqnNpp/p2p4/3P1p2/4p2P/2N5/PPP1PPP1/R1BQKB1R w KQkq - 2 2","move":"c1g5"}
{"fen":"rnb1kbnr/1ppq1Npp/p2p4/3P1pB1/4p2P/2N5/PPP1PPP1/R2QKB1R w KQkq - 4 3","move":"g5e7"}
{"fen":"rnb1kb1r/1ppq1Npp/p2p2n1/3P1pB1/4p2P/2N5/PPP1PPP1/R2QKB1R w KQkq - 4 3","move":"g5e7"}
{"fen":"rnb1kb1r/1ppq1Npp/p1np4/3P1pB1/4p2P/2N5/PPP1PPP1/R2QKB1R w KQkq - 4 3","move":"g5e7"}
{"fen":"rnb1kb1r/1ppq1Npp/p2p4/5pB1/4p2P/2N5/PPP1PPP1/R2QKB1R w KQkq - 0 3","move":"g5e7"}
"#;

/// SMALL's root and its moves, one a board.
#[cfg(test)]
pub fn small_moves() -> (
    Atomic,
    std::collections::HashMap<u64, Option<shakmaty::Move>>,
) {
    let mut lines = SMALL.lines();
    let head: serde_json::Value = serde_json::from_str(lines.next().unwrap()).unwrap();
    let root = crate::position(head["root"].as_str().unwrap()).unwrap();
    let mut moves = std::collections::HashMap::new();
    for line in lines {
        let line: serde_json::Value = serde_json::from_str(line).unwrap();
        let pos = crate::position(line["fen"].as_str().unwrap()).unwrap();
        let uci: shakmaty::uci::UciMove = line["move"].as_str().unwrap().parse().unwrap();
        moves.insert(hash(&pos), Some(uci.to_move(&pos).unwrap()));
    }
    (root, moves)
}

/// The proof of a win from `root` with SMALL's moves.
#[cfg(test)]
pub fn small_from(root: &Atomic) -> (Header, Vec<u8>) {
    let (_, moves) = small_moves();
    let proof = common::write(root, Color::White, MOST, None, |pos, _, _| {
        pos.pack_move(moves.get(&pos.hash()).copied().flatten()?)
    })
    .unwrap();
    (proof.header, proof.bytes)
}

/// SMALL's win, and its win from the position after the attacker's first
/// move, with the defender to move there.
#[cfg(test)]
pub fn small() -> (Header, Vec<u8>) {
    small_from(&small_moves().0)
}

#[cfg(test)]
pub fn small_defended() -> (Header, Vec<u8>) {
    let (root, moves) = small_moves();
    let mut after = root.clone();
    shakmaty::Position::play_unchecked(&mut after, moves[&hash(&root)].unwrap());
    small_from(&after)
}

#[cfg(test)]
mod tests {
    use shakmaty::{Color, KnownOutcome, Outcome, Position as _, uci::UciMove, variant::Atomic};

    use super::{
        CIRCLE, MOST, State, circle_move, common, is_capture, legal_moves, number, short, small,
        small_defended, state, strategy, won_at_once,
    };
    use crate::board::{Move, Position, from_fen};
    use crate::tablebase::Tablebase;

    fn circle(pos: &Position, furthest: bool) -> Option<Move> {
        let pos = pos.to_atomic();
        let uci = circle_move(&crate::chess::fen(&pos), furthest)?;
        let m = uci.parse::<UciMove>().ok()?.to_move(&pos).ok()?;
        Position::of(&pos).pack_move(m)
    }

    /// A win whose positions have two moves at two counters is written as
    /// the search gives its moves: White's rook positions A (rook c7, king
    /// e8) and B (rook f7, king d8) each reach the other by a rook move and
    /// the king's only reply, and each win by a check and a mate; Black's
    /// pawn reaches h5 at once or a move later, so White meets A and B at
    /// the counters 2 and 4 and, after its rook has gone round, at 10 and 8.
    /// Below the counter 6 A goes to B and B checks, and from 6 on, or asked
    /// for the moves that hold furthest, B goes to A and A checks. No line
    /// repeats a position either way, so the checker accepts both.
    #[test]
    fn a_position_may_take_two_moves_at_two_counters() {
        let first = "2Nk1N2/2R4p/3PP3/8/7P/8/8/6K1 w - - 0 1";
        for (root, furthest) in [
            (CIRCLE, false),
            (CIRCLE, true),
            (first, false),
            (first, true),
        ] {
            let root: Atomic = crate::position(root).unwrap();
            let moves = |pos: &Position, _: u32, _: &[Move]| circle(pos, furthest);
            let proof = common::write(&root, Color::White, MOST, None, moves).unwrap();
            let checked = crate::chess::check::check_proof("proof", &proof.bytes, None);
            assert_eq!(checked["valid"], true, "{furthest}: {checked}");
            assert_eq!(checked["moves"], proof.header.moves, "{checked}");
            let (header, indices) = common::decode(&proof.bytes).unwrap();
            strategy(&header, &indices, None).unwrap();
        }
    }

    #[test]
    fn reads_back_what_it_writes() {
        let (header, bytes) = small();
        assert_eq!(header.moves, 4);
        let checked = crate::chess::check::check_proof("proof", &bytes, None);
        assert_eq!(checked["valid"], true, "{checked}");
        let (read, indices) = common::decode(&bytes).unwrap();
        assert_eq!(read, header);
        let (root, attacker, moves) = strategy(&read, &indices, None).unwrap();
        assert_eq!(attacker, Color::White);
        let first = moves[&crate::chess::key(&root)].unwrap();
        assert_eq!(UciMove::from_standard(first).to_string(), "g5f7");
    }

    /// A short win is worked out from the position alone, with its first
    /// move: SMALL's win in two, a bishop move, a reply and a capture that
    /// explodes the king, up to the last counter its three plies fit under;
    /// after the bishop move, the one attacker move left, and after each
    /// reply the capture. SMALL's wins in four and in three are not short.
    #[test]
    fn works_out_short_wins() {
        let white = Color::White;
        let at = |fen: &str, counter| from_fen(fen).unwrap().at_counter(counter);
        for fen in [
            "rnbqkb1r/1pp1n1pp/p2p4/3P1pN1/4p2P/2N5/PPP1PPP1/R1BQKB1R w KQkq - 0 1",
            "rnb1kb1r/1ppqnNpp/p2p4/3P1p2/4p2P/2N5/PPP1PPP1/R1BQKB1R w KQkq - 2 2",
        ] {
            assert_eq!(short(&at(fen, 0), white, None), None, "{fen}");
        }
        let two = "rnb1kbnr/1ppq1Npp/p2p4/3P1pB1/4p2P/2N5/PPP1PPP1/R2QKB1R w KQkq - 4 3";
        for counter in [0, 4, 97] {
            let pos = at(two, counter);
            let (length, m) = short(&pos, white, None).unwrap();
            let m = m.unwrap();
            let uci = UciMove::from_standard(pos.to_shakmaty(m)).to_string();
            assert_eq!((length, uci.as_str()), (2, "g5e7"), "{counter}");
            let after = pos.play(m);
            assert_eq!(short(&after, white, None), Some((1, None)), "{counter}");
            for reply in legal_moves(&after) {
                let last = after.play(reply);
                let (length, m) = short(&last, white, None).unwrap();
                let over = last.play(m.unwrap());
                assert!(length == 1 && over.king(Color::Black).is_none());
            }
        }
        for counter in [98, 99] {
            assert_eq!(short(&at(two, counter), white, None), None, "{counter}");
        }
    }

    /// A proof of a win for the side not to move: the walk starts with the
    /// defences, and the moves are the side to move's proof's but its first.
    #[test]
    fn proves_a_win_for_the_side_not_to_move() {
        let (header, bytes) = small_defended();
        assert_eq!((header.attacker, header.moves), (Color::White, 3));
        let checked = crate::chess::check::check_proof("proof", &bytes, None);
        assert_eq!(checked["valid"], true, "{checked}");
        let (read, indices) = common::decode(&bytes).unwrap();
        let (root, attacker, moves) = strategy(&read, &indices, None).unwrap();
        assert_eq!((root.turn(), attacker), (Color::Black, Color::White));
        let (first, first_bytes) = small();
        let (_, first_indices) = common::decode(&first_bytes).unwrap();
        let (first_root, _, first_moves) = strategy(&first, &first_indices, None).unwrap();
        assert!(!moves.contains_key(&crate::chess::key(&first_root)));
        assert!(moves.iter().all(|(key, m)| first_moves.get(key) == Some(m)));
        // The other side as the attacker walks no proof.
        let mut named = read;
        named.attacker = Color::Black;
        assert!(strategy(&named, &indices, None).is_err());
    }

    /// The format's order of moves, and how the game stands, as the prover's
    /// board works them out, against shakmaty over random games.
    #[test]
    fn orders_and_judges_as_shakmaty() {
        let starts = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rn2k2r/pp3ppp/2p5/3pP3/8/2N5/PPP2PPP/R3K2R w KQkq d6 0 1",
            "r3k2r/1P4pp/8/2pP4/8/8/p5PP/R3K2R w KQkq c6 0 1",
            "rnbqkbnr/ppppp1p1/5p2/7p/8/4PN2/PPPP1PPP/RNBQKB1R w KQkq - 0 1",
            "r3k2r/8/8/3qQ3/8/8/8/R3K2R b KQkq - 0 1",
            "8/2P5/8/3k4/8/3K4/5p2/8 w - - 0 1",
            "rnb1kb1r/p1qppp1p/1pp5/6p1/P2P1QnP/N1P2P2/1P2P1P1/R1B1KBNR b KQkq - 1 10",
            "8/8/8/8/8/2k5/8/K1B5 w - - 98 80",
        ];
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        for start in starts {
            for _ in 0..20 {
                let mut pos: Position = from_fen(start).unwrap();
                for _ in 0..80 {
                    let atomic = pos.to_atomic();
                    let mut ours: Vec<_> = legal_moves(&pos)
                        .into_iter()
                        .map(|m| ((!pos.play(m).in_check(), number(&pos, m)), m))
                        .collect();
                    ours.sort_by_key(|(key, _)| *key);
                    let ours: Vec<String> = ours
                        .iter()
                        .map(|(_, m)| UciMove::from_standard(pos.to_shakmaty(*m)).to_string())
                        .collect();
                    assert_eq!(ours, shakmaty_order(&atomic), "{start}");
                    for &m in &legal_moves(&pos) {
                        let next = pos.play(m);
                        assert_eq!(
                            won_at_once(&next, pos.turn(), is_capture(&pos, m), next.in_check()),
                            state(&next, pos.turn()) == State::Won,
                            "{start}"
                        );
                    }
                    for attacker in [Color::White, Color::Black] {
                        let expected = match atomic.outcome() {
                            Outcome::Known(KnownOutcome::Decisive { winner })
                                if winner == attacker =>
                            {
                                State::Won
                            }
                            Outcome::Known(_) => State::Failed,
                            Outcome::Unknown if atomic.halfmoves() >= 100 => State::Failed,
                            Outcome::Unknown => State::Open,
                        };
                        assert!(state(&pos, attacker) == expected, "{start}");
                    }
                    let moves = legal_moves(&pos);
                    if atomic.outcome().is_known() || moves.is_empty() {
                        break;
                    }
                    seed = seed
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    pos = pos.play(moves[(seed >> 33) as usize % moves.len()]);
                }
            }
        }
    }

    /// Short wins, worked out as `short` does, against the plain search of
    /// every line in `plainly`, over random games, for either side as the
    /// attacker, without the tables.
    #[test]
    fn works_out_short_wins_as_plainly() {
        let (positions, wins) = short_as_plainly(None, &STARTS, 3);
        assert!(positions > 1000 && wins > 100, "{positions} {wins}");
    }

    /// `works_out_short_wins_as_plainly` with the tables, from positions of
    /// few pieces too, where they decide; with the tables up to five pieces
    /// in `PROVARI_TABLEBASES`:
    /// `cargo test --release -- --ignored works_out_short_wins_with_tables`.
    #[test]
    #[ignore = "needs the tablebases"]
    fn works_out_short_wins_with_tables() {
        let path = std::env::var_os("PROVARI_TABLEBASES").expect("PROVARI_TABLEBASES");
        let tables = Tablebase::open(std::path::Path::new(&path)).unwrap();
        let few = [
            "4k3/8/8/2r5/8/3P4/1N6/R3K3 w - - 0 1",
            "1n2k3/8/8/8/8/8/5PP1/K2Q4 w - - 0 1",
            "8/8/3kb3/8/2n5/8/2P1Q3/4K1N1 w - - 0 1",
            "r3k3/1pp5/8/8/8/8/2PPB3/R3K2N w Qq - 0 1",
            "2kr4/ppp5/8/8/8/8/5PPP/2R3K1 b - - 0 1",
        ];
        // A win in two whose last move is a capture into the tables, and
        // then every defence: from 16 pieces with five-piece tables.
        let reach: Position = from_fen("kN6/BR6/K7/3p4/5Q2/3NQR1p/3BRB1R/6N1 b - - 0 1").unwrap();
        for attacker in [Color::White, Color::Black] {
            assert_eq!(
                short(&reach, attacker, Some(&tables)),
                plainly::short(&reach, attacker, Some(&tables))
            );
        }
        assert_eq!(short(&reach, Color::White, Some(&tables)), Some((1, None)));
        let starts: Vec<&str> = STARTS.iter().chain(&few).copied().collect();
        let (positions, wins) = short_as_plainly(Some(&tables), &starts, 10);
        assert!(positions > 1000 && wins > 100, "{positions} {wins}");
    }

    const STARTS: [&str; 8] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rn2k2r/pp3ppp/2p5/3pP3/8/2N5/PPP2PPP/R3K2R w KQkq d6 0 1",
        "r3k2r/1P4pp/8/2pP4/8/8/p5PP/R3K2R w KQkq c6 0 1",
        "rnbqkbnr/ppppp1p1/5p2/7p/8/4PN2/PPPP1PPP/RNBQKB1R w KQkq - 0 1",
        "r3k2r/8/8/3qQ3/8/8/8/R3K2R b KQkq - 0 1",
        "8/2P5/8/3k4/8/3K4/5p2/8 w - - 0 1",
        "rnb1kb1r/p1qppp1p/1pp5/6p1/P2P1QnP/N1P2P2/1P2P1P1/R1B1KBNR b KQkq - 1 10",
        "r3kb1r/1p3Npp/3ppn2/p4p2/8/8/PPPPPPPP/R1BQKB1R w KQkq - 0 1",
    ];

    /// Random games from each start, `games` of them, comparing `short` with
    /// `plainly::short` at every position for either attacker: the positions
    /// compared, and the wins found.
    fn short_as_plainly(
        tables: Option<&Tablebase>,
        starts: &[&str],
        games: usize,
    ) -> (usize, usize) {
        let (mut positions, mut wins) = (0, 0);
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        for start in starts {
            for _ in 0..games {
                let mut pos: Position = from_fen(start).unwrap();
                for _ in 0..60 {
                    for attacker in [Color::White, Color::Black] {
                        let found = short(&pos, attacker, tables);
                        assert_eq!(found, plainly::short(&pos, attacker, tables), "{start}");
                        positions += 1;
                        wins += usize::from(found.is_some());
                    }
                    let moves = legal_moves(&pos);
                    if moves.is_empty() || state(&pos, Color::White) != State::Open {
                        break;
                    }
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    pos = pos.play(moves[(seed >> 33) as usize % moves.len()]);
                }
            }
        }
        (positions, wins)
    }

    /// Short wins as they were first worked out, every line played out in
    /// full: what `short` must agree with.
    mod plainly {
        use shakmaty::Color;

        use super::super::{
            SHORT, State, Verdict, held_verdict, is_capture, judge, legal_moves, won_at_once,
        };
        use crate::board::{Move, Position};
        use crate::tablebase::Tablebase;

        pub fn short(
            pos: &Position,
            attacker: Color,
            tablebase: Option<&Tablebase>,
        ) -> Option<(u32, Option<Move>)> {
            if pos.turn() != attacker {
                return (0..=SHORT)
                    .find(|&moves| lost_within(pos, attacker, tablebase, moves))
                    .map(|moves| (moves, None));
            }
            let legal = legal_moves(pos);
            if judge(pos, attacker, &legal) != State::Open {
                return None;
            }
            if held_verdict(pos, tablebase) == Some(Verdict::Win) {
                return Some((0, None));
            }
            (1..=SHORT).find_map(|moves| {
                win_within(pos, attacker, tablebase, moves, &legal).map(|m| (moves, Some(m)))
            })
        }

        fn win_within(
            pos: &Position,
            attacker: Color,
            tablebase: Option<&Tablebase>,
            moves: u32,
            legal: &[Move],
        ) -> Option<Move> {
            legal.iter().copied().find(|&m| {
                let next = pos.play(m);
                won_at_once(&next, attacker, is_capture(pos, m), next.in_check())
                    || lost_within(&next, attacker, tablebase, moves - 1)
            })
        }

        fn lost_within(
            pos: &Position,
            attacker: Color,
            tablebase: Option<&Tablebase>,
            moves: u32,
        ) -> bool {
            if moves == 0
                && tablebase.is_none_or(|tables| pos.occupied().count() > tables.max_pieces() + 10)
            {
                return false;
            }
            let replies = legal_moves(pos);
            if judge(pos, attacker, &replies) != State::Open {
                return false;
            }
            if held_verdict(pos, tablebase) == Some(Verdict::Loss) {
                return true;
            }
            replies.into_iter().all(|reply| {
                let next = pos.play(reply);
                let legal = legal_moves(&next);
                judge(&next, attacker, &legal) == State::Open
                    && (held_verdict(&next, tablebase) == Some(Verdict::Win)
                        || (moves > 0
                            && win_within(&next, attacker, tablebase, moves, &legal).is_some()))
            })
        }
    }

    /// The format's order as shakmaty sees it: checks first, then by the
    /// standard UCI squares and promotion.
    fn shakmaty_order(pos: &Atomic) -> Vec<String> {
        let mut moves: Vec<_> = pos
            .legal_moves()
            .into_iter()
            .map(|m| {
                let mut next = pos.clone();
                next.play_unchecked(m);
                let uci = UciMove::from_standard(m);
                let UciMove::Normal {
                    from,
                    to,
                    promotion,
                } = uci
                else {
                    unreachable!()
                };
                let promotion = promotion.map_or(0, |role| role as u32);
                (
                    (!next.is_check(), from.to_u32(), to.to_u32(), promotion),
                    uci.to_string(),
                )
            })
            .collect();
        moves.sort();
        moves.into_iter().map(|(_, uci)| uci).collect()
    }
}
