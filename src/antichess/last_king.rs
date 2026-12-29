//! Antichess against a side's last piece, a king. Whoever takes it loses, and
//! a side that can take must: so the king wins as soon as it can go where it
//! can be taken. That leaves few of the attacker's moves, and the search
//! plays no others (`chess::Play::loses`): after each, the king may be taken
//! neither where it stands nor on any square it may go to.

use shakmaty::{Bitboard, Color, Rank, Role, Square, attacks};

use crate::board::Move;
use crate::chess::position::{Anti, Position};

/// The square of `color`'s king where it is all that `color` has left.
#[inline(always)]
pub fn last_king(pos: &Position<Anti>, color: Color) -> Option<Square> {
    let left = pos.by_color(color);
    if left.0.is_power_of_two() && (left & pos.by_role(Role::King)).any() {
        left.first()
    } else {
        None
    }
}

/// Where a king alone may go, `others` being the other side's pieces: a side
/// that can take must.
#[inline(always)]
fn goes(king: Square, others: Bitboard) -> Bitboard {
    let near = attacks::king_attacks(king);
    let takes = near & others;
    if takes.any() { takes } else { near }
}

/// Whether the side to move has its king alone and may go with it where the
/// other side has to take it, and so lose.
#[inline]
pub fn escapes(pos: &Position<Anti>) -> bool {
    let us = pos.turn();
    let Some(king) = last_king(pos, us) else {
        return false;
    };
    let others = pos.by_color(!us);
    // The king has left its square, and a piece it takes attacks others.
    let occupied = pos.occupied() ^ Bitboard::from_square(king);
    let goes = goes(king, others);
    Role::ALL.into_iter().any(|role| {
        (pos.by_role(role) & others)
            .into_iter()
            .any(|at| (attacks::attacks(at, role.of(!us), occupied) & goes).any())
    })
}

/// The moves of a position against a king alone after which that king is not
/// taken next: by the square they leave, and a pawn's promotions by the piece
/// it becomes.
pub struct Kept {
    from: [Bitboard; 64],
    promoted: [Bitboard; 7],
}

impl Kept {
    /// Those of the side to move, if it faces a king alone and has any.
    pub fn of(pos: &Position<Anti>) -> Option<Kept> {
        let king = last_king(pos, !pos.turn())?;
        let mut kept = Kept {
            from: [Bitboard::EMPTY; 64],
            promoted: [Bitboard::EMPTY; 7],
        };
        let mut any = false;
        each(pos, king, |from, promoted, to| {
            any |= to.any();
            match promoted {
                Some(role) => kept.promoted[role as usize] |= to,
                None => kept.from[from as usize] = to,
            }
        });
        any.then_some(kept)
    }

    #[inline(always)]
    pub fn contains(&self, m: Move) -> bool {
        let to = match m.promotion() {
            Some(role) => self.promoted[role as usize],
            None => self.from[m.from() as usize],
        };
        to.contains(m.to())
    }
}

/// How many moves the side to move has that `Kept` holds, if it faces a king
/// alone. Without any it has lost.
#[inline]
pub fn kept(pos: &Position<Anti>) -> Option<u32> {
    let king = last_king(pos, !pos.turn())?;
    let mut count = 0;
    each(pos, king, |_, _, to| count += to.count() as u32);
    Some(count)
}

/// Gives `kept` those moves of the side to move: where a piece stands, what a
/// pawn becomes and the squares it may go to.
#[inline(never)]
fn each(pos: &Position<Anti>, king: Square, mut kept: impl FnMut(Square, Option<Role>, Bitboard)) {
    let us = pos.turn();
    let ours = pos.by_color(us);
    let near = attacks::king_attacks(king);
    // Once the king has left its square.
    let bare = pos.occupied() ^ Bitboard::from_square(king);
    let mut all = [(Square::A1, Role::Pawn, Bitboard::EMPTY); 64];
    let mut n = 0;
    for role in Role::ALL {
        for at in pos.by_role(role) & ours {
            let reach = attacks::attacks(at, role.of(us), bare);
            if reach.contains(king) {
                return;
            }
            all[n] = (at, role, reach);
            n += 1;
        }
    }
    let all = &all[..n];
    for &(from, role, _) in all {
        let quiet = quiet_moves(pos, from, role);
        if quiet.is_empty() {
            continue;
        }
        let occupied = bare ^ Bitboard::from_square(from);
        let beside = ours & near & !Bitboard::from_square(from);
        // What the others reach with this piece off the board. Where that is
        // a square the king may go to, this one has to stand in the way of
        // each piece that reaches one.
        let (mut reach, mut between) = (Bitboard::EMPTY, Bitboard::FULL);
        for &(at, other, mut theirs) in all {
            if at == from {
                continue;
            }
            let slides = matches!(other, Role::Bishop | Role::Rook | Role::Queen);
            if slides && theirs.contains(from) {
                theirs = attacks::attacks(at, other.of(us), occupied);
            }
            if (theirs & near).any() {
                between &= if slides { theirs } else { Bitboard::EMPTY };
            }
            reach |= theirs;
        }
        let safe = |to: Square, becomes: Role| {
            let goes = goes(king, beside | Bitboard::from_square(to));
            let occupied = occupied | Bitboard::from_square(to);
            let apart = |at: Square, role: Role| {
                (attacks::attacks(at, role.of(us), occupied) & goes).is_empty()
            };
            apart(to, becomes)
                && all
                    .iter()
                    .all(|&(at, role, _)| at == from || apart(at, role))
        };
        let moves = |becomes: Role| -> Bitboard {
            if beside.any() {
                return quiet.into_iter().filter(|&to| safe(to, becomes)).collect();
            }
            // Beside the king the piece itself is all that it may take.
            let offered = quiet & near & !reach;
            let away = quiet & !near;
            let away = if (reach & near).is_empty() {
                // Only the piece itself can reach the king's squares.
                near.into_iter().fold(away, |away, at| {
                    away & !attacks::attacks(at, becomes.of(!us), occupied)
                })
            } else {
                (away & between)
                    .into_iter()
                    .filter(|&to| safe(to, becomes))
                    .collect()
            };
            offered | away
        };
        if role == Role::Pawn && (quiet & Bitboard::BACKRANKS).any() {
            for becomes in PROMOTIONS {
                kept(from, Some(becomes), moves(becomes));
            }
        } else {
            kept(from, None, moves(role));
        }
    }
}

const PROMOTIONS: [Role; 5] = [
    Role::Queen,
    Role::Rook,
    Role::Bishop,
    Role::Knight,
    Role::King,
];

/// The empty squares a piece of the side to move may go to.
#[inline(always)]
fn quiet_moves(pos: &Position<Anti>, from: Square, role: Role) -> Bitboard {
    let (us, empty) = (pos.turn(), !pos.occupied());
    if role != Role::Pawn {
        return attacks::attacks(from, role.of(us), pos.occupied()) & empty;
    }
    let (ahead, home) = match us {
        Color::White => (8, Rank::Second),
        Color::Black => (-8, Rank::Seventh),
    };
    let one = Bitboard::from_square(from).shift(ahead) & empty;
    if from.rank() == home {
        one | one.shift(ahead) & empty
    } else {
        one
    }
}

#[cfg(test)]
mod tests {
    use shakmaty::variant::Antichess;
    use shakmaty::{CastlingMode, FromSetup, Piece, Position as _, PositionError, Setup};

    use super::*;
    use crate::chess::packed;

    /// Whether the side to move has to take.
    fn takes(pos: &Antichess) -> bool {
        pos.legal_moves().iter().any(|m| m.is_capture())
    }

    /// Both rules against playing every move out by shakmaty's.
    #[test]
    fn a_king_is_kept_as_played_out() {
        let mut state = 0x1234_5678_9abc_def1u64;
        let mut next = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let (mut seen, mut escaped, mut keep, mut all) = (0, 0, 0, 0);
        while seen < 3000 {
            let us = Color::from_white(next(2) == 0);
            let mut setup = Setup::empty();
            for i in 0..2 + next(6) {
                let square = Square::new(next(64) as u32);
                let role = match i {
                    0 => Role::King,
                    _ => Role::ALL[next(6) as usize],
                };
                let color = if i == 0 { !us } else { us };
                if setup.board.piece_at(square).is_none() {
                    setup.board.set_piece_at(square, Piece { color, role });
                }
            }
            setup.turn = Color::from_white(next(2) == 0);
            let Ok(pos) = Antichess::from_setup(setup, CastlingMode::Standard)
                .or_else(PositionError::ignore_too_much_material)
            else {
                continue;
            };
            if pos.board().by_color(us).is_empty() {
                continue;
            }
            seen += 1;
            let board = Position::<Anti>::of(&pos);
            let brute = |pos: &Antichess| {
                let mut moves = pos.legal_moves().into_iter();
                moves.any(|m| takes(&pos.clone().play(m).unwrap()))
            };
            if pos.turn() != us {
                assert_eq!(escapes(&board), brute(&pos), "{:?}", pos.board());
                escaped += usize::from(brute(&pos));
                continue;
            }
            let moves = pos.legal_moves();
            let good: Vec<bool> = (moves.iter())
                .map(|&m| !m.is_capture() && !brute(&pos.clone().play(m).unwrap()))
                .collect();
            let count = good.iter().filter(|&&good| good).count();
            assert_eq!(kept(&board), Some(count as u32), "{:?}", pos.board());
            let kept = Kept::of(&board);
            assert_eq!(kept.is_some(), count > 0);
            if let Some(kept) = kept {
                for (&m, good) in moves.iter().zip(good) {
                    assert_eq!(kept.contains(packed(m)), good, "{m} in {:?}", pos.board());
                }
            }
            keep += count;
            all += moves.len();
        }
        assert!(
            escaped > 500 && keep > 5000 && all > 3 * keep,
            "{escaped} {keep} {all}"
        );
        // Neither says anything while the other side has more than its king.
        let start = Position::of(&Antichess::default());
        assert!(kept(&start).is_none() && !escapes(&start));
    }
}
