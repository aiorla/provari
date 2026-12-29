//! What the search needs to know of each move of a position, worked out from
//! the position and the move as Atomic-Stockfish works it out, without
//! playing it: legality, checks, and whether either side could then explode
//! the other king at once. Per position an engine keeps pins, the squares
//! that check the other king, and attack maps, which settle most moves with
//! a bit test; the rest are judged from the occupancy the move leaves.

use shakmaty::{Bitboard, ByRole, CastlingSide, Color, Role, Square, attacks};

use crate::board::{Effect, Move, Position};

/// Works out one position's moves.
pub struct Mover<'a> {
    pos: &'a Position,
    us: Color,
    /// The hash every child's hash starts from.
    base: u64,
    our_king: Option<Square>,
    their_king: Option<Square>,
    /// Our pieces whose quiet moves need a legality test: every piece while
    /// our king is in check, the pinned ones otherwise, none while the kings
    /// touch, since touching kings are never in check.
    tested: Bitboard,
    /// The kings touch, so no move but a king's checks the other one.
    touching: bool,
    /// For each role, the squares from which it checks the other king.
    check_squares: ByRole<Bitboard>,
    /// Our pieces alone between one of our sliders and the other king.
    uncovering: Bitboard,
    ours: Bitboard,
    theirs: Bitboard,
    /// The squares beside our king and away from theirs, where a piece of
    /// ours explodes our king when taken, and our pieces on them.
    beside_us: Bitboard,
    exposed: Bitboard,
    beside_them: Bitboard,
    /// What their pawns and knights attack, what their sliders reach, and
    /// their diagonal and straight sliders.
    their_steps: Bitboard,
    their_reach: Bitboard,
    their_diagonal: Bitboard,
    their_straight: Bitboard,
    /// Their pieces beside their king and away from ours, and our pieces
    /// alone between one of our sliders and one of those.
    targets: Bitboard,
    uncovering_targets: Bitboard,
}

impl<'a> crate::chess::position::Movers<'a, crate::board::Atom> for Mover<'a> {
    #[inline(always)]
    fn of(pos: &'a Position) -> Mover<'a> {
        Mover::new(pos)
    }

    #[inline(always)]
    fn of_for(pos: &'a Position, attacking: bool, _need_plain: bool) -> Mover<'a> {
        if attacking {
            Mover::new(pos)
        } else {
            Mover::for_checks(pos)
        }
    }
}

impl<'a> Mover<'a> {
    pub fn new(pos: &'a Position) -> Mover<'a> {
        Self::build::<true, true, true, true>(pos)
    }

    /// A mover for defender scoring: skips threat-target blocker scans, since
    /// defender moves never query `plain` or `threats`.
    pub fn for_checks(pos: &'a Position) -> Mover<'a> {
        Self::build::<true, true, false, true>(pos)
    }

    /// A mover for legality and king-exposure checks (`replies`, `exposed`,
    /// `simulate_defences`): skips Zobrist base, check masks, and threat masks.
    pub fn for_defence(pos: &'a Position) -> Mover<'a> {
        Self::build::<false, false, false, true>(pos)
    }

    /// A mover for mate-in-one checks: skips Zobrist base, threat masks, and
    /// opponent attack maps.
    pub fn for_mate(pos: &'a Position) -> Mover<'a> {
        Self::build::<false, true, false, false>(pos)
    }

    /// A mover for move legality counting alone.
    pub fn for_legality(pos: &'a Position) -> Mover<'a> {
        Self::build::<false, false, false, false>(pos)
    }

    #[inline(always)]
    fn build<const BASE: bool, const CHECKS: bool, const THREATS: bool, const EXPOSES: bool>(
        pos: &'a Position,
    ) -> Mover<'a> {
        let us = pos.turn();
        let ours = pos.by_color(us);
        let theirs = pos.by_color(!us);
        let occupied = pos.occupied();
        let our_king = pos.king(us);
        let their_king = pos.king(!us);
        let touching = matches!((our_king, their_king),
            (Some(ours), Some(theirs)) if attacks::king_attacks(ours).contains(theirs));
        let tested = match our_king {
            _ if touching => Bitboard::EMPTY,
            Some(king) if pos.checked_after(king, !us, occupied) => ours,
            Some(king) => blockers(pos, king, !us) & ours,
            None => ours,
        };
        let mut check_squares = ByRole {
            pawn: Bitboard::EMPTY,
            knight: Bitboard::EMPTY,
            bishop: Bitboard::EMPTY,
            rook: Bitboard::EMPTY,
            queen: Bitboard::EMPTY,
            king: Bitboard::EMPTY,
        };
        let mut uncovering = Bitboard::EMPTY;
        if CHECKS
            && let Some(king) = their_king
            && !touching
        {
            check_squares.pawn = attacks::pawn_attacks(!us, king);
            check_squares.knight = attacks::knight_attacks(king);
            check_squares.bishop = attacks::bishop_attacks(king, occupied);
            check_squares.rook = attacks::rook_attacks(king, occupied);
            check_squares.queen = check_squares.bishop | check_squares.rook;
            uncovering = blockers(pos, king, us) & ours;
        }
        let beside = |king: Option<Square>| king.map_or(Bitboard::EMPTY, attacks::king_attacks);
        let (beside_us, beside_them, their_steps, their_reach, their_diagonal, their_straight) =
            if EXPOSES {
                let beside_them = beside(their_king);
                let beside_us = beside(our_king) & !beside_them;
                let (their_steps, their_reach) = attack_map(pos, !us);
                let queens = pos.by_role(Role::Queen);
                let diagonal = pos.by_role(Role::Bishop) | queens;
                let straight = pos.by_role(Role::Rook) | queens;
                (
                    beside_us,
                    beside_them,
                    their_steps,
                    their_reach,
                    diagonal & theirs,
                    straight & theirs,
                )
            } else {
                (
                    Bitboard::EMPTY,
                    Bitboard::EMPTY,
                    Bitboard::EMPTY,
                    Bitboard::EMPTY,
                    Bitboard::EMPTY,
                    Bitboard::EMPTY,
                )
            };
        let (targets, uncovering_targets) = if THREATS {
            let targets = beside(their_king) & !beside(our_king) & theirs;
            let mut uncovering_targets = Bitboard::EMPTY;
            for target in targets {
                uncovering_targets |= blockers(pos, target, us) & ours;
            }
            (targets, uncovering_targets)
        } else {
            (Bitboard::EMPTY, Bitboard::EMPTY)
        };
        Mover {
            pos,
            us,
            base: if BASE { pos.child_base() } else { 0 },
            our_king,
            their_king,
            tested,
            touching,
            check_squares,
            uncovering,
            ours,
            theirs,
            beside_us,
            exposed: beside_us & ours,
            beside_them,
            their_steps,
            their_reach,
            their_diagonal,
            their_straight,
            targets,
            uncovering_targets,
        }
    }

    pub fn effect(&self, m: Move) -> Effect {
        self.pos.effect(m, self.base)
    }

    /// A legal move's effect with the child's whole hash: the en passant
    /// file, which `effect` leaves out, counts only if taking there is legal,
    /// which needs the child.
    pub fn full_effect(&self, m: Move) -> Effect {
        let mut effect = self.effect(m);
        if effect.en_passant {
            effect.hash ^= self.pos.play(m).ep_hash();
        }
        effect
    }

    /// The squares of a quiet move by a piece other than the king.
    fn quiet(&self, m: Move) -> Option<(Square, Square)> {
        let (from, to) = (m.from(), m.to());
        let quiet = !m.is_castle()
            && !m.is_en_passant()
            && !self.pos.occupied().contains(to)
            && Some(from) != self.our_king;
        quiet.then_some((from, to))
    }

    /// Whether a pseudo-legal move is legal, returning the occupancy after it
    /// and whether it captures without computing Zobrist hashes.
    #[inline]
    pub fn legal_occupied(&self, m: Move) -> Option<(Bitboard, bool)> {
        if let Some((from, to)) = self.quiet(m)
            && !self.tested.contains(from)
        {
            return Some((self.pos.occupied().without(from).with(to), false));
        }
        let (occupied, capture) = self.pos.occupied_after(m);
        let from = m.from();
        let our_king = if m.is_castle() {
            CastlingSide::from_queen_side(m.to() < from).king_to(self.us)
        } else if Some(from) == self.our_king {
            m.to()
        } else {
            self.our_king?
        };
        if !occupied.contains(our_king) {
            return None;
        }
        if let Some(their_king) = self.their_king
            && occupied.contains(their_king)
            && self.pos.checked_after(our_king, !self.us, occupied)
        {
            return None;
        }
        Some((occupied, capture))
    }

    /// Whether a pseudo-legal move is legal: a quiet move by a piece that is
    /// neither the king nor tested always is.
    pub fn legal(&self, m: Move) -> bool {
        self.legal_occupied(m).is_some()
    }

    /// Whether a legal move explodes the other king.
    pub fn explodes_them(&self, effect: &Effect) -> bool {
        self.explodes_them_after(effect.occupied, effect.capture)
    }

    /// Whether a legal move leaving `occupied` and `capture` explodes the
    /// other king.
    #[inline(always)]
    pub fn explodes_them_after(&self, occupied: Bitboard, capture: bool) -> bool {
        capture && self.their_king.is_some_and(|king| !occupied.contains(king))
    }

    /// Where our king stands after a legal move.
    fn our_king_after(&self, m: Move) -> Option<Square> {
        let (from, to) = (m.from(), m.to());
        if m.is_castle() {
            Some(CastlingSide::from_queen_side(to < from).king_to(self.us))
        } else if Some(from) == self.our_king {
            Some(to)
        } else {
            self.our_king
        }
    }

    /// Our pieces after a legal move, by the board's occupancy after it.
    fn ours_after(&self, m: Move, occupied: Bitboard, capture: bool) -> Bitboard {
        let (from, to) = (m.from(), m.to());
        if m.is_castle() {
            let side = CastlingSide::from_queen_side(to < from);
            return self
                .ours
                .without(from)
                .without(to)
                .with(side.king_to(self.us))
                .with(side.rook_to(self.us));
        }
        if capture {
            return self.ours & occupied;
        }
        self.ours.without(from).with(to)
    }

    /// Whether a pseudo-legal move might check the other king: skips quiet
    /// non-promoting moves by non-king pieces that neither land on a check
    /// square nor uncover a slider.
    #[inline(always)]
    pub fn might_check(&self, m: Move) -> bool {
        if let Some((from, to)) = self.quiet(m)
            && m.promotion().is_none()
        {
            let role = self.pos.role_at(from).expect("a piece to move");
            return !self.touching
                && (self.check_squares.get(role).contains(to) || self.uncovering.contains(from));
        }
        true
    }

    /// Whether a legal move checks the other king: for a quiet move other
    /// than a king's or a promotion, from the check squares and the uncovering
    /// pieces; otherwise from the occupancy it leaves.
    pub fn gives_check(&self, m: Move, effect: &Effect) -> bool {
        self.gives_check_after(m, effect.occupied, effect.capture)
    }

    /// `gives_check` from `occupied` and `capture` alone, without an `Effect`.
    pub fn gives_check_after(&self, m: Move, occupied: Bitboard, capture: bool) -> bool {
        let Some(their_king) = self.their_king else {
            return false;
        };
        let (from, to) = (m.from(), m.to());
        if let Some((from, to)) = self.quiet(m)
            && m.promotion().is_none()
        {
            let role = self.pos.role_at(from).expect("a piece to move");
            return !self.touching
                && (self.check_squares.get(role).contains(to)
                    || (self.uncovering.contains(from)
                        && !attacks::aligned(from, to, their_king)));
        }
        // A king checks only by uncovering a slider, unless it leaves the
        // other king, whose attackers then count again.
        if Some(from) == self.our_king && !m.is_castle() && !self.touching {
            return !attacks::king_attacks(to).contains(their_king)
                && self.uncovering.contains(from)
                && !attacks::aligned(from, to, their_king);
        }
        if !occupied.contains(their_king) {
            return false;
        }
        let our_king = self.our_king_after(m);
        if our_king.is_some_and(|king| attacks::king_attacks(king).contains(their_king)) {
            return false;
        }
        // The pieces that stayed where they were, then the one that landed.
        let landed = if m.is_castle() {
            let side = CastlingSide::from_queen_side(to < from);
            Some((side.rook_to(self.us), Role::Rook))
        } else if capture || Some(from) == self.our_king {
            None
        } else {
            let role = self.pos.role_at(from).expect("a piece to move");
            Some((to, m.promotion().unwrap_or(role)))
        };
        let mut vacated = Bitboard::from(from);
        if m.is_castle() {
            vacated.add(to);
        }
        let stayed = self.ours & occupied & !vacated & !self.pos.by_role(Role::King);
        if self
            .pos
            .attacked_by_non_king(their_king, self.us, stayed, occupied)
        {
            return true;
        }
        landed.is_some_and(|(square, role)| {
            piece_attacks(role, self.us, square, occupied).contains(their_king)
        })
    }

    /// Whether, after a legal move, the other side could explode our king at
    /// once. A quiet move takes nothing, so their pawns and knights attack
    /// what they did, and a slider's attacks change only through the squares
    /// the move touches.
    pub fn exposes(&self, m: Move, effect: &Effect) -> bool {
        self.exposes_after(m, effect.occupied, effect.capture)
    }

    /// `exposes` from `occupied` and `capture` alone, without an `Effect`.
    pub fn exposes_after(&self, m: Move, occupied: Bitboard, capture: bool) -> bool {
        let (from, to) = (m.from(), m.to());
        if !capture && !m.is_castle() {
            let exposed = if Some(from) == self.our_king {
                attacks::king_attacks(to) & self.ours.without(from) & !self.beside_them
            } else {
                self.exposed.without(from) | (self.beside_us & Bitboard::from(to))
            };
            if exposed.is_empty() {
                return false;
            }
            if (exposed & self.their_steps).any() {
                return true;
            }
            let candidates = if !self.their_reach.contains(from) {
                let reached = exposed & self.their_reach;
                if !self.their_reach.contains(to) {
                    return reached.any();
                }
                reached
            } else {
                exposed
            };
            if candidates.is_empty() {
                return false;
            }
            let has_diag = self.their_diagonal.any();
            let has_straight = self.their_straight.any();
            return candidates.into_iter().any(|square| {
                (has_diag
                    && (attacks::bishop_attacks(square, occupied) & self.their_diagonal).any())
                    || (has_straight
                        && (attacks::rook_attacks(square, occupied) & self.their_straight).any())
            });
        }
        // A capture or castling: judge the board it leaves.
        let Some(our_king) = self
            .our_king_after(m)
            .filter(|king| occupied.contains(*king))
        else {
            return false;
        };
        let Some(their_king) = self.their_king.filter(|king| occupied.contains(*king)) else {
            return false;
        };
        let ours = self.ours_after(m, occupied, capture);
        let exposed = attacks::king_attacks(our_king) & ours & !attacks::king_attacks(their_king);
        let capturers = self.theirs & occupied & !self.pos.by_role(Role::King);
        exposed.into_iter().any(|square| {
            self.pos
                .attacked_by_non_king(square, !self.us, capturers, occupied)
        })
    }

    /// Whether after a legal move their king touches ours, or can step beside
    /// it, where neither king can be checked or exploded.
    pub fn connectable(&self, m: Move, effect: &Effect) -> bool {
        let (Some(their_king), Some(our_king)) = (self.their_king, self.our_king_after(m)) else {
            return false;
        };
        let theirs = attacks::king_attacks(their_king);
        theirs.contains(our_king)
            || (theirs & attacks::king_attacks(our_king) & !effect.occupied).any()
    }

    /// Whether a pseudo-legal move is plain: quiet, by a piece other than the
    /// king, neither promoting nor uncovering anything, and neither checking
    /// nor threatening to explode their king. Exact, and much cheaper than
    /// scoring the move. Compiled into the loops that ask it of every move:
    /// as a function of its own it saved and restored two registers at each
    /// call, and a loop that kept the move in one of them searched 6% slower
    /// on an M2.
    #[inline(always)]
    pub fn plain(&self, m: Move) -> bool {
        let Some((from, to)) = self.quiet(m) else {
            return false;
        };
        if m.promotion().is_some() || (self.uncovering | self.uncovering_targets).contains(from) {
            return false;
        }
        let role = self.pos.role_at(from).expect("a piece to move");
        if !self.touching && self.check_squares.get(role).contains(to) {
            return false;
        }
        if self.targets.is_empty() {
            return true;
        }
        let occupied = self.pos.occupied() ^ Bitboard::from(from) ^ Bitboard::from(to);
        (piece_attacks(role, self.us, to, occupied) & self.targets).is_empty()
    }

    /// Whether the defender can blow up the piece a quiet move just moved
    /// without losing material, which makes the threat it brings cheap to
    /// parry and a plain move a gift: their cheapest capture on its square,
    /// blast and all.
    pub fn blasted_cheaply(&self, m: Move, effect: &Effect) -> bool {
        let Some((from, to)) = self.quiet(m) else {
            return false;
        };
        let occupied = effect.occupied;
        let ring = attacks::king_attacks(to) & occupied;
        // Taking beside one's own king is suicide, and beside ours a win the
        // search has seen already.
        if self.their_king.is_some_and(|king| ring.contains(king)) {
            return false;
        }
        let theirs = self.theirs & occupied;
        let capturers =
            self.pos.attackers_to(to, occupied) & theirs & !self.pos.by_role(Role::King);
        if capturers.is_empty() {
            return false;
        }
        let role = m
            .promotion()
            .unwrap_or_else(|| self.pos.role_at(from).expect("a piece to move"));
        let destroyed = ring & !self.pos.by_role(Role::Pawn);
        let mut gain = piece_value(role);
        for square in destroyed {
            let value = self.pos.role_at(square).map_or(0, piece_value);
            gain += if theirs.contains(square) {
                -value
            } else {
                value
            };
        }
        // A capturer inside the blast is lost anyway; one outside costs itself.
        let cost = capturers
            .into_iter()
            .map(|square| {
                if destroyed.contains(square) {
                    0
                } else {
                    self.pos.role_at(square).map_or(0, piece_value)
                }
            })
            .min()
            .unwrap_or(0);
        gain - cost >= 0
    }

    /// After a legal move, how many of their pieces we could take to explode
    /// their king at once. A position with such a threat already wins at
    /// once, which makes the answer moot there; elsewhere a quiet move other
    /// than a king's threatens only with the moved piece, or by uncovering a
    /// slider.
    pub fn threats(&self, m: Move, effect: &Effect) -> u32 {
        if let Some((from, to)) = self.quiet(m)
            && !self.uncovering_targets.contains(from)
        {
            if self.targets.is_empty() {
                return 0;
            }
            let role = m
                .promotion()
                .unwrap_or_else(|| self.pos.role_at(from).expect("a piece to move"));
            let attacked = piece_attacks(role, self.us, to, effect.occupied);
            return (attacked & self.targets).count() as u32;
        }
        // Otherwise judge the board the move leaves.
        let occupied = effect.occupied;
        let Some(their_king) = self.their_king.filter(|king| occupied.contains(*king)) else {
            return 0;
        };
        let near_ours = self
            .our_king_after(m)
            .map_or(Bitboard::EMPTY, attacks::king_attacks);
        let targets = attacks::king_attacks(their_king) & self.theirs & occupied & !near_ours;
        if targets.is_empty() {
            return 0;
        }
        let (from, to) = (m.from(), m.to());
        let mut vacated = Bitboard::from(from);
        if m.is_castle() {
            vacated.add(to);
        }
        let stayed = self.ours & occupied & !vacated & !self.pos.by_role(Role::King);
        let landed = if m.is_castle() {
            let side = CastlingSide::from_queen_side(to < from);
            Some((side.rook_to(self.us), Role::Rook))
        } else if effect.capture || Some(from) == self.our_king {
            None
        } else {
            let role = self.pos.role_at(from).expect("a piece to move");
            Some((to, m.promotion().unwrap_or(role)))
        };
        let landed_attacks = landed.map_or(Bitboard::EMPTY, |(square, role)| {
            piece_attacks(role, self.us, square, occupied)
        });
        targets
            .into_iter()
            .filter(|&target| {
                landed_attacks.contains(target)
                    || self
                        .pos
                        .attacked_by_non_king(target, self.us, stayed, occupied)
            })
            .count() as u32
    }

    /// Whether `color` might no longer win after a capture or promotion: only
    /// with at most two pieces besides its king, or bishops alone on the board,
    /// can it be so. Anything else keeps a way to explode the other king.
    pub fn might_end_material(&self, color: Color, effect: &Effect) -> bool {
        let kings = self.pos.by_role(Role::King);
        let pieces = self.pos.by_color(color) & effect.occupied & !kings;
        let bishops_only = (effect.occupied & !kings & !self.pos.by_role(Role::Bishop)).is_empty();
        pieces.count() <= 2 || bishops_only
    }
}

/// Inline role-switched attack bitboard, avoiding out-of-line `attacks::attacks`.
#[inline(always)]
fn piece_attacks(role: Role, color: Color, square: Square, occupied: Bitboard) -> Bitboard {
    match role {
        Role::Pawn => attacks::pawn_attacks(color, square),
        Role::Knight => attacks::knight_attacks(square),
        Role::Bishop => attacks::bishop_attacks(square, occupied),
        Role::Rook => attacks::rook_attacks(square, occupied),
        Role::Queen => attacks::queen_attacks(square, occupied),
        Role::King => attacks::king_attacks(square),
    }
}

/// Atomic-Stockfish's piece values for blasts.
fn piece_value(role: Role) -> i32 {
    match role {
        Role::Pawn => 301,
        Role::Knight => 702,
        Role::Bishop => 738,
        Role::Rook => 1079,
        Role::Queen => 1862,
        Role::King => 0,
    }
}

/// The pieces alone between a square and a slider of `sliders` aimed at it.
fn blockers(pos: &Position, square: Square, sliders: Color) -> Bitboard {
    let side = pos.by_color(sliders);
    let queens = pos.by_role(Role::Queen);
    let diagonal = side & (pos.by_role(Role::Bishop) | queens);
    let straight = side & (pos.by_role(Role::Rook) | queens);
    let mut aimed = Bitboard::EMPTY;
    if straight.any() {
        aimed |= attacks::rook_attacks(square, Bitboard::EMPTY) & straight;
    }
    if diagonal.any() {
        aimed |= attacks::bishop_attacks(square, Bitboard::EMPTY) & diagonal;
    }
    let mut blockers = Bitboard::EMPTY;
    for slider in aimed {
        let between = attacks::between(square, slider) & pos.occupied();
        if !between.more_than_one() {
            blockers |= between;
        }
    }
    blockers
}

/// What a side's pawns and knights attack, and what its sliders reach.
fn attack_map(pos: &Position, side: Color) -> (Bitboard, Bitboard) {
    const FILE_A: u64 = 0x0101_0101_0101_0101;
    const FILE_H: u64 = 0x8080_8080_8080_8080;
    let occupied = pos.occupied();
    let pawns = pos.by_piece(side.pawn()).0;
    let mut steps = Bitboard(if side.is_white() {
        ((pawns & !FILE_A) << 7) | ((pawns & !FILE_H) << 9)
    } else {
        ((pawns & !FILE_A) >> 9) | ((pawns & !FILE_H) >> 7)
    });
    for from in pos.by_piece(side.knight()) {
        steps |= attacks::knight_attacks(from);
    }
    let ours = pos.by_color(side);
    let queens = pos.by_role(Role::Queen) & ours;
    let mut reach = Bitboard::EMPTY;
    for from in (pos.by_role(Role::Bishop) & ours) | queens {
        reach |= attacks::bishop_attacks(from, occupied);
    }
    for from in (pos.by_role(Role::Rook) & ours) | queens {
        reach |= attacks::rook_attacks(from, occupied);
    }
    (steps, reach)
}

/// A capture by `side`, as if it were to move, that explodes the other king:
/// of a piece beside that king, by a piece other than a king, and away from
/// its own king, which the blast would take too. Such a capture is legal
/// whatever else it exposes, since the game ends with it.
pub fn exploding_capture(pos: &Position, side: Color) -> Option<Move> {
    let king = pos.king(!side)?;
    let own = pos
        .king(side)
        .map_or(Bitboard::EMPTY, attacks::king_attacks);
    let targets = attacks::king_attacks(king) & pos.by_color(!side) & !own;
    let capturers = pos.by_color(side) & !pos.by_role(Role::King);
    targets.into_iter().find_map(|to| {
        let from = (pos.attackers_to(to, pos.occupied()) & capturers).first()?;
        Some(pos.capture_move(from, to))
    })
}

/// Whether `color` can no longer win, by Lichess's Atomic rule for the
/// material, each side judged on its own (`Game::cannot_win`).
pub fn cannot_win(pos: &Position, color: Color) -> bool {
    let kings = pos.by_role(Role::King);
    let mine = pos.by_color(color);
    let other = pos.by_color(!color);
    if (other & kings).is_empty() {
        return false;
    }
    if (mine & !kings).is_empty() {
        return true;
    }
    // While the other side has pieces, one of them may explode beside its king,
    // unless only bishops that cannot reach one another remain. Then only a
    // mate wins, which takes two of the other side's to shut its king in.
    if (other & !kings).any() {
        let bishops = pos.by_role(Role::Bishop);
        if pos.occupied() == kings | bishops && !(other & bishops).more_than_one() {
            let white = bishops & pos.by_color(Color::White);
            let black = bishops & pos.by_color(Color::Black);
            if (white & Bitboard::DARK_SQUARES).is_empty() {
                return (black & Bitboard::LIGHT_SQUARES).is_empty();
            }
            if (white & Bitboard::LIGHT_SQUARES).is_empty() {
                return (black & Bitboard::DARK_SQUARES).is_empty();
            }
        }
        return false;
    }
    if pos.by_role(Role::Queen).any() || pos.by_role(Role::Pawn).any() {
        return false;
    }
    let knights = pos.by_role(Role::Knight);
    if (knights | pos.by_role(Role::Bishop) | pos.by_role(Role::Rook)).count() == 1 {
        return true;
    }
    if pos.occupied() == kings | knights {
        return knights.count() <= 2;
    }
    false
}

/// Whether the side to move has a legal move, and how many of its legal
/// moves do not let the other side explode its king at once, counting up to
/// `most`: what a check's scoring needs, in one pass over the moves.
pub fn replies(pos: &Position, most: u32) -> (bool, u32) {
    let mover = Mover::for_defence(pos);
    let mut any = false;
    let mut safe = 0;
    for &m in pos.pseudo_legal().as_slice() {
        if let Some((occupied, capture)) = mover.legal_occupied(m) {
            any = true;
            if !mover.exposes_after(m, occupied, capture) {
                safe += 1;
                if safe >= most {
                    break;
                }
            }
        }
    }
    (any, safe)
}

/// Whether the side to move has a legal move, trying king moves first.
pub fn has_legal_move(pos: &Position) -> bool {
    pos.pseudo_legal()
        .as_slice()
        .iter()
        .rev()
        .any(|m| pos.legal(*m))
}

#[cfg(test)]
mod tests {
    use shakmaty::{Color, EnPassantMode, Position as _, fen::Fen};

    use shakmaty::{Bitboard, Role, attacks};

    use super::{Mover, cannot_win, exploding_capture, has_legal_move, replies};
    use crate::board::{Position, from_fen};
    use crate::chess::Game;

    /// How many of the other side's pieces `side` could take to explode its
    /// king: the plain count the scoring has to match.
    fn exploding_captures(pos: &Position, side: shakmaty::Color) -> u32 {
        let Some(king) = pos.king(!side) else {
            return 0;
        };
        let own = pos
            .king(side)
            .map_or(Bitboard::EMPTY, attacks::king_attacks);
        let capturers = pos.by_color(side) & !pos.by_role(Role::King);
        (attacks::king_attacks(king) & pos.by_color(!side) & !own)
            .into_iter()
            .filter(|&target| (pos.attackers_to(target, pos.occupied()) & capturers).any())
            .count() as u32
    }

    /// Bishops alone beside the kings: which side cannot win, White and then
    /// Black. Where no bishop can take another, a side wins only against a
    /// king with two bishops of its own.
    #[test]
    fn judges_bishops_alone() {
        for (fen, dead) in [
            // One each, on different colors and then on the same.
            ("8/8/3k4/8/8/8/B6b/K7 b - - 0 1", [true, true]),
            ("8/8/3k4/8/8/8/1B5b/K7 b - - 0 1", [false, false]),
            // Two against one, on the other color: 1... Be5#, and 1. Be4#.
            ("8/8/3k4/8/8/8/B6b/KB6 b - - 0 1", [true, false]),
            ("kb6/b6B/8/8/8/3K4/8/8 w - - 0 1", [false, true]),
            // Two against one, on both colors.
            ("8/8/3k4/8/8/8/B6b/K1B5 b - - 0 1", [false, false]),
            // Two each.
            ("8/8/3k4/8/8/8/B6b/KB4b1 b - - 0 1", [false, false]),
        ] {
            let pos: Position = from_fen(fen).unwrap();
            assert_eq!(Color::ALL.map(|c| cannot_win(&pos, c)), dead, "{fen}");
            let atomic = pos.to_atomic();
            assert_eq!(Color::ALL.map(|c| atomic.cannot_win(c)), dead, "{fen}");
        }
    }

    /// Random games, checking every move's scoring against the position it
    /// leads to, and that against shakmaty.
    #[test]
    fn matches_the_played_positions() {
        let starts = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rn2k2r/pp3ppp/2p5/3pP3/8/2N5/PPP2PPP/R3K2R w KQkq d6 0 1",
            "r3k2r/1P4pp/8/2pP4/8/8/p5PP/R3K2R w KQkq c6 0 1",
            "rnbqkbnr/ppppp1p1/5p2/7p/8/4PN2/PPPP1PPP/RNBQKB1R w KQkq - 0 1",
            "r3k2r/8/8/3qQ3/8/8/8/R3K2R b KQkq - 0 1",
            "8/2P5/8/3k4/8/3K4/5p2/8 w - - 0 1",
            "rnb1kb1r/p1qppp1p/1pp5/6p1/P2P1QnP/N1P2P2/1P2P1P1/R1B1KBNR b KQkq - 1 10",
        ];
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut moves = 0;
        for start in starts {
            for _ in 0..40 {
                let mut pos: Position = from_fen(start).unwrap();
                for _ in 0..150 {
                    let mover = Mover::new(&pos);
                    let checks = Mover::for_checks(&pos);
                    let defence = Mover::for_defence(&pos);
                    let mate = Mover::for_mate(&pos);
                    let legality = Mover::for_legality(&pos);
                    let us = pos.turn();
                    let threat_before = exploding_capture(&pos, us).is_some();
                    let fen = Fen::from_position(&pos.to_atomic(), EnPassantMode::Legal);
                    let mut legal = Vec::new();
                    for &m in pos.pseudo_legal().as_slice() {
                        let is_legal = pos.legal(m);
                        assert_eq!(mover.legal(m), is_legal, "{m:?} in {fen}");
                        assert_eq!(checks.legal(m), is_legal, "{m:?} in {fen}");
                        assert_eq!(defence.legal(m), is_legal, "{m:?} in {fen}");
                        assert_eq!(mate.legal(m), is_legal, "{m:?} in {fen}");
                        assert_eq!(legality.legal(m), is_legal, "{m:?} in {fen}");
                        if !is_legal {
                            assert!(defence.legal_occupied(m).is_none(), "{m:?} in {fen}");
                            continue;
                        }
                        let (occ, cap) = defence.legal_occupied(m).expect("legal move");
                        legal.push(m);
                        moves += 1;
                        let effect = mover.effect(m);
                        assert_eq!(
                            (occ, cap),
                            (effect.occupied, effect.capture),
                            "{m:?} in {fen}"
                        );
                        assert_eq!(checks.full_effect(m).hash, mover.full_effect(m).hash);
                        let next = pos.play(m);
                        assert_eq!(mover.full_effect(m).hash, next.hash(), "{m:?} in {fen}");
                        let exploded = next.king(!us).is_none();
                        assert_eq!(mover.explodes_them(&effect), exploded, "{m:?} in {fen}");
                        assert_eq!(
                            defence.explodes_them_after(occ, cap),
                            exploded,
                            "{m:?} in {fen}"
                        );
                        if exploded {
                            continue;
                        }
                        let theirs = next.to_atomic();
                        let check = mover.gives_check(m, &effect);
                        assert_eq!(check, theirs.is_check(), "{m:?} in {fen}");
                        assert_eq!(checks.gives_check(m, &effect), check, "{m:?} in {fen}");
                        assert_eq!(mate.gives_check_after(m, occ, cap), check, "{m:?} in {fen}");
                        if check {
                            assert!(mate.might_check(m), "{m:?} in {fen}");
                        }
                        let exposed = exploding_capture(&next, !us).is_some();
                        assert_eq!(mover.exposes(m, &effect), exposed, "{m:?} in {fen}");
                        assert_eq!(checks.exposes(m, &effect), exposed, "{m:?} in {fen}");
                        assert_eq!(
                            defence.exposes_after(m, occ, cap),
                            exposed,
                            "{m:?} in {fen}"
                        );
                        if !threat_before {
                            let threats = exploding_captures(&next, us);
                            assert_eq!(mover.threats(m, &effect), threats, "{m:?} in {fen}");
                        }
                        // A plain move neither checks nor adds a threat.
                        if mover.plain(m) {
                            assert!(!check, "{m:?} in {fen}");
                            let threats = exploding_captures(&next, us);
                            assert!(threat_before || threats == 0, "{m:?} in {fen}");
                        }
                        for color in Color::ALL {
                            let dead = Game::cannot_win(&theirs, color);
                            assert_eq!(cannot_win(&next, color), dead, "{m:?} in {fen}");
                            let changed = effect.capture || m.promotion().is_some();
                            if changed && !mover.might_end_material(color, &effect) {
                                assert!(!dead, "{m:?} in {fen}");
                            }
                        }
                        let any = !theirs.legal_moves().is_empty();
                        assert_eq!(has_legal_move(&next), any, "{m:?} in {fen}");
                        // After a check, where the search counts them: the
                        // replies that do not let us explode their king at
                        // once, or that explode ours, as the threat replay
                        // and the scoring count them.
                        if check {
                            let safe = theirs
                                .legal_moves()
                                .iter()
                                .filter(|&reply| {
                                    let after = theirs.clone().play(*reply).unwrap();
                                    let after = Position::of(&after);
                                    after.king(us).is_none()
                                        || exploding_capture(&after, us).is_none()
                                })
                                .count() as u32;
                            for most in [1, 8] {
                                let counted = (any, safe.min(most));
                                assert_eq!(replies(&next, most), counted, "{m:?} in {fen}");
                            }
                        }
                    }
                    if legal.is_empty() || pos.king(!us).is_none() {
                        break;
                    }
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    pos = pos.play(legal[(seed % legal.len() as u64) as usize]);
                }
            }
        }
        assert!(moves > 200_000, "{moves}");
    }
}
