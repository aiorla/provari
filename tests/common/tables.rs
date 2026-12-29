//! A few tables of distances of each game, so that the tests need no files: in
//! Antichess all endings of two pieces, and rook and pawn against a king with
//! those that a promotion leads to; in Atomic all endings of three pieces. They
//! are worked out here by shakmaty's rules alone and packed in a simple way.
//! What no lookup should ask for is wrong in them.

#![allow(dead_code)]

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::LazyLock;

use shakmaty::variant::{Antichess, Atomic};
use shakmaty::{
    Bitboard, CastlingMode, Color, EnPassantMode, FromSetup, Move, Position, Role, Setup, Square,
};

use provari::antichess::rules;
use provari::board::{self, Atom};
use provari::chess::check::check_proof;
use provari::chess::fen;
use provari::chess::format::{Walked, Written, write_as};
use provari::chess::position::{self, Anti};
use provari::distances::varibases::{
    ALIGNED, CHECKSUM, Counts, Group, Kind, Leaders, MOST_COVERED, MOST_SYMBOLS, NONE, Order, SPAN,
    VERSION, counts, file_name, name,
};
use provari::distances::{Entry, Tablebases, Tabled};

/// A game's tables, open. They stay mapped once their folder goes, where a mapped
/// file can go at all.
pub fn opened<K: Made>() -> Tablebases<K> {
    let dir = folder::<K>("tables");
    let tables = Tablebases::open(std::slice::from_ref(&dir)).unwrap();
    let _ = std::fs::remove_dir_all(dir);
    tables
}

/// A new folder of this process's that holds a game's tables.
pub fn folder<K: Made>(name: &str) -> PathBuf {
    let name = format!("provari-{}-{name}-{}", K::GAME, std::process::id());
    let dir = std::env::temp_dir().join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for (file, bytes) in K::files() {
        std::fs::write(dir.join(file), bytes).unwrap();
    }
    dir
}

/// The names of tables' files, and the bytes.
type Files = Vec<(String, Vec<u8>)>;

/// A game some of whose tables are made here.
pub trait Made: Tabled {
    fn files() -> &'static Files;

    /// What a position without further play is worth to its side to move: a game
    /// that is over, or that neither side can win.
    fn over(pos: &Self::Shakmaty, moves: &[Move]) -> Option<Score>;

    /// Whether the tables leave what a move leads to to a lookup.
    fn left_out(m: Move) -> bool;
}

impl Made for Anti {
    fn files() -> &'static Files {
        static FILES: LazyLock<Files> = LazyLock::new(|| {
            let mut names = Vec::new();
            let pieces = ['K', 'Q', 'R', 'B', 'N', 'P'];
            for (i, one) in pieces.iter().enumerate() {
                names.extend(pieces[i..].iter().map(|two| format!("{one}v{two}")));
            }
            names.extend(["KRvK", "QRvK", "RRvK", "RBvK", "RNvK", "RPvK"].map(String::from));
            make::<Anti>(names)
        });
        &FILES
    }

    fn over(pos: &Antichess, moves: &[Move]) -> Option<Score> {
        if moves.is_empty() {
            return Some(WON);
        }
        rules::insufficient_material(pos).then_some(0)
    }

    fn left_out(m: Move) -> bool {
        m.is_capture()
    }
}

impl Made for Atom {
    fn files() -> &'static Files {
        static FILES: LazyLock<Files> = LazyLock::new(|| {
            make::<Atom>(
                ["KQvK", "KRvK", "KBvK", "KNvK", "KPvK"]
                    .map(String::from)
                    .into(),
            )
        });
        &FILES
    }

    fn over(pos: &Atomic, moves: &[Move]) -> Option<Score> {
        let exploded = pos.board().king_of(pos.turn()).is_none();
        if exploded || moves.is_empty() && pos.is_check() {
            return Some(-WON);
        }
        (moves.is_empty() || pos.board().occupied().count() == 2).then_some(0)
    }

    fn left_out(m: Move) -> bool {
        m.is_capture() || m.promotion() == Some(Role::Queen)
    }
}

/// The files of some endings, which lead to no others.
fn make<K: Made>(mut names: Vec<String>) -> Files {
    // An ending leads to those of fewer pieces, and of fewer pawns.
    names.sort_by_key(|name| (name.len(), name.matches('P').count()));
    let mut solved = Solved::<K>(HashMap::new());
    let files = names.iter().map(|name| {
        let counts = counts(name).unwrap();
        solved.solve(counts);
        let file = file_name(K::GAME, &counts, Kind::Dtw);
        (file, solved.bytes(&counts))
    });
    files.collect()
}

/// What a side makes of a position: 0 for a draw, `WON` less the plies to its
/// win, or the plies to its loss less `WON`.
type Score = i32;
const WON: Score = 1000;

/// The score a ply earlier, for the other side.
fn before(score: Score) -> Score {
    score.signum() - score
}

/// The groups of an ending in the order that a table has them, each with that
/// of its squares.
pub type Groups = Vec<(Group, Vec<u8>)>;

/// The endings worked out.
struct Solved<K: Made>(HashMap<Counts, Ending<K>>);

struct Ending<K> {
    groups: Groups,
    order: Order,
    /// By the side to move, or for both where they are alike, and by number:
    /// none where no position has it.
    scores: Vec<Vec<Option<Score>>>,
    /// The same of what the table tells, which is what the moves that it doesn't
    /// leave out are worth: none also where there are only others.
    told: Vec<Vec<Option<Score>>>,
    game: std::marker::PhantomData<K>,
}

impl<K: Made> Solved<K> {
    /// The ending of a position, its side to move there and its number.
    fn place(&self, pos: &K::Shakmaty) -> (Counts, usize, usize) {
        let board = pos.board();
        let of = |color| Role::ALL.map(|role| board.by_piece(role.of(color)).count() as u8);
        let (white, black) = (of(Color::White), of(Color::Black));
        let mover = usize::from(pos.turn().is_black());
        let (counts, turned) = if white == black {
            // The side to move stands for both.
            ([white, black], mover)
        } else if self.0.contains_key(&[white, black]) {
            ([white, black], 0)
        } else {
            ([black, white], 1)
        };
        let number = self.0[&counts].order.number(turned == 1, |side, kind| {
            let color = Color::from_white(side == turned);
            board.by_piece(Role::ALL[kind].of(color)).0
        });
        (counts, mover ^ turned, number)
    }

    /// The score of a position whose ending is worked out.
    fn score(&self, pos: &K::Shakmaty) -> Score {
        K::over(pos, &pos.legal_moves()).unwrap_or_else(|| {
            let (counts, to_move, number) = self.place(pos);
            self.0[&counts].scores[to_move][number].expect("a position of the ending")
        })
    }

    /// Works an ending out from those that it leads to: all its positions are
    /// draws at first, and each takes its score from those a move later until
    /// none changes.
    fn solve(&mut self, counts: Counts) {
        let mut groups = Group::all(&counts);
        groups.sort_by_key(|group| !group.is_pawns());
        // The first group's squares have their natural order, and the others'
        // any.
        let mix = |(i, group): (usize, &Group)| {
            let squares = 0..group.board().len();
            let mixed = squares.map(|at| match i {
                0 => at,
                _ => (35 * at + 5) % group.board().len(),
            });
            let squares = mixed.map(|at| group.board().start + at as u8);
            (*group, squares.collect())
        };
        let groups: Groups = groups.iter().enumerate().map(mix).collect();
        let (sets, order) = (sets(&groups), Order::new(&groups, None).unwrap());
        let positions = order.positions();
        let sides = if counts[0] == counts[1] { 1 } else { 2 };
        let ending = Ending {
            scores: vec![vec![None; positions]; sides],
            told: vec![vec![None; positions]; sides],
            groups: groups.clone(),
            order,
            game: std::marker::PhantomData,
        };
        self.0.insert(counts, ending);
        // Those whose game goes on: what the best move left out is worth, and the
        // best other one that leads to another ending, and the numbers that the
        // rest lead to.
        let mut open = Vec::new();
        for to_move in 0..sides {
            for number in 0..positions {
                let Some(pos) = position::<K>(&groups, &sets, to_move, number) else {
                    continue;
                };
                // Its mirror image may have the number of both.
                if self.place(&pos).2 != number {
                    continue;
                }
                let moves = pos.legal_moves();
                let over = K::over(&pos, &moves);
                let (mut out, mut best, mut after) = (None, None, Vec::new());
                for &m in moves.iter().filter(|_| over.is_none()) {
                    let mut next = pos.clone();
                    next.play_unchecked(m);
                    if K::left_out(m) {
                        out = out.max(Some(before(self.score(&next))));
                    } else if m.is_promotion() {
                        best = best.max(Some(before(self.score(&next))));
                    } else {
                        after.push(self.place(&next).2);
                    }
                }
                let ending = self.0.get_mut(&counts).unwrap();
                ending.scores[to_move][number] = over.or(Some(0));
                ending.told[to_move][number] = over;
                if over.is_none() {
                    open.push((to_move, number, out, best, after));
                }
            }
        }
        let Ending { scores, told, .. } = self.0.get_mut(&counts).unwrap();
        let mut changed = true;
        while std::mem::take(&mut changed) {
            for (to_move, number, out, best, after) in &open {
                let other = &scores[(to_move + 1) % sides];
                let after = after.iter().map(|&next| before(other[next].unwrap()));
                let others = after.fold(*best, |best, score| best.max(Some(score)));
                let score = others.max(*out);
                changed |= scores[*to_move][*number] != score;
                scores[*to_move][*number] = score;
                told[*to_move][*number] = others;
            }
        }
    }

    /// The bytes of an ending's table.
    fn bytes(&self, counts: &Counts) -> Vec<u8> {
        let ending = &self.0[counts];
        let sides = ending.told.iter().map(|told| {
            let values = told.iter().map(|&score| (score.map_or(WRONG, value), 1));
            (ending.groups.clone(), vec![Packed::new(values)])
        });
        file(K::GAME, counts, &sides.collect::<Vec<_>>())
    }
}

/// The groups of an ending, pawns first, their squares in the natural order.
pub fn natural(ending: &str) -> Groups {
    let mut groups = Group::all(&counts(ending).unwrap());
    groups.sort_by_key(|group| !group.is_pawns());
    let with_squares = |group: Group| (group, group.board().collect());
    groups.into_iter().map(with_squares).collect()
}

/// Where the pieces of each group stand, by the group's number.
fn sets(groups: &Groups) -> Vec<Vec<Bitboard>> {
    let of = |(group, squares): &(Group, Vec<u8>)| {
        let square = |place| Square::new(squares[place as usize].into());
        let set = |places| Bitboard(places).into_iter().map(square).collect();
        group.sets().into_iter().map(set).collect()
    };
    let mut all: Vec<Vec<Bitboard>> = groups.iter().map(of).collect();
    let kept = &Leaders::of(groups[0].0).kept;
    all[0] = kept.iter().map(|&way| all[0][way as usize]).collect();
    all
}

/// The position of a number, with the first side White. None if two pieces
/// stand on one square, or the rules let no game get there.
fn position<K: Tabled>(
    groups: &Groups,
    sets: &[Vec<Bitboard>],
    to_move: usize,
    mut number: usize,
) -> Option<K::Shakmaty> {
    let mut setup = Setup::empty();
    setup.turn = Color::from_white(to_move == 0);
    let mut pieces = 0;
    for ((group, _), sets) in groups.iter().zip(sets).rev() {
        let piece = Role::ALL[usize::from(group.kind)].of(Color::from_white(group.side == 0));
        for square in sets[number % sets.len()] {
            setup.board.set_piece_at(square, piece);
            pieces += 1;
        }
        number /= sets.len();
    }
    if setup.board.occupied().count() != pieces {
        return None;
    }
    K::Shakmaty::from_setup(setup, CastlingMode::Standard).ok()
}

/// A score as a table holds it, in the moves of the side that wins.
fn value(score: Score) -> u16 {
    let plies = (WON - score.abs()) as u16;
    match score.signum() {
        0 => 0,
        1 => 2 * plies.div_ceil(2) + 1,
        _ => 2 * (plies / 2) + 2,
    }
}

/// A win in 60 moves, which none of these endings has.
const WRONG: u16 = 121;

/// Random numbers from a fixed start.
pub struct Random(pub u64);

impl Random {
    pub fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as usize % n
    }

    /// A position of an ending, either side with either colour and to move.
    pub fn position<P: Position + FromSetup>(&mut self, ending: &str) -> P {
        let first = Color::from_white(self.below(2) == 0);
        loop {
            let mut setup = Setup::empty();
            setup.turn = Color::from_white(self.below(2) == 0);
            let mut color = first;
            for piece in ending.chars() {
                if piece == 'v' {
                    color = !first;
                    continue;
                }
                let square = Square::new(self.below(64) as u32);
                let role = Role::from_char(piece).unwrap();
                setup.board.set_piece_at(square, role.of(color));
            }
            if setup.board.occupied().count() == ending.len() - 1
                && let Ok(pos) = P::from_setup(setup, CastlingMode::Standard)
            {
                return pos;
            }
        }
    }
}

/// The same position at another 50-move counter.
pub fn at_counter<K: Made>(pos: &K::Shakmaty, counter: u32) -> K::Shakmaty {
    let mut setup = pos.to_setup(EnPassantMode::Legal);
    setup.halfmoves = counter;
    K::Shakmaty::from_setup(setup, CastlingMode::Standard).unwrap()
}

/// Those of a position's moves that win within `budget` and before the 50-move rule
/// could draw, each with the plies that the win then takes.
fn in_time<K: Made>(
    tables: Tablebases<K>,
    pos: &position::Position<K>,
    budget: u32,
    moves: &[board::Move],
) -> impl Iterator<Item = (u32, board::Move)> {
    moves.iter().filter_map(move |&m| {
        let after = pos.play(m);
        match tables.probe_position(&after)? {
            Entry::Loss(plies) if plies / 2 < budget && after.halfmoves() + plies <= 100 => {
                Some((plies, m))
            }
            _ => None,
        }
    })
}

/// A proof by the tables plays the quickest win in time, at any counter and with any
/// moves left: also in `late` positions where the soonest comes too late, and a slower
/// one does not. Of several such moves version 2 takes the first, and version 3 the one
/// that leaves the fewest positions to prove, so that its proof holds fewer of them.
pub fn quickest<K: Made + Walked>(
    tables: Tablebases<K>,
    random: &mut Random,
    ending: &str,
    late: u32,
) {
    let told = |pos: &position::Position<K>| tables.probe_position(pos);
    let first = |pos: &position::Position<K>, budget: u32, moves: &[board::Move]| {
        let in_time = in_time(tables, pos, budget, moves);
        in_time.min_by_key(|&(plies, _)| plies).map(|(_, m)| m)
    };
    let (mut walked, mut won, mut slower) = ([0; 2], 0, 0);
    while won < 10 || slower < late {
        let root: K::Shakmaty = random.position(ending);
        let Some(Entry::Win(plies @ 2..)) = tables.probe(&root) else {
            continue;
        };
        won += 1;
        let need = plies.div_ceil(2);
        // Within any moves, just in time, a move too short and a ply too late.
        let all = [
            (0, 100),
            (100 - plies, need),
            (0, need - 1),
            (101 - plies, 100),
        ];
        for &(counter, most) in &all[if won > 10 { 3 } else { 0 }..] {
            let root = at_counter::<K>(&root, counter);
            let (at, attacker) = (fen(&root), root.turn());
            let by_first = |version| write_as(version, &root, attacker, most, None, None, first);
            let by_tables = |version| {
                let none = |_: &position::Position<K>, _: u32, _: &[board::Move]| None;
                write_as(version, &root, attacker, most, None, Some(&told), none)
            };
            let pos = position::Position::<K>::of(&root);
            let moves = pos.moves();
            let in_time = in_time(tables, &pos, most, moves.as_slice());
            let Some(moves) = in_time.map(|(plies, _)| 1 + plies / 2).min() else {
                assert!(won > 10 || by_tables(3).is_err(), "{at} within {most}");
                continue;
            };
            assert_eq!(
                by_first(2).unwrap().bytes,
                by_tables(2).unwrap().bytes,
                "{at}"
            );
            for (proof, walked) in [by_first(3), by_tables(3)].into_iter().zip(&mut walked) {
                let proof = proof.unwrap();
                assert_eq!(proof.header.moves, moves, "{at}");
                let line = check_proof("proof", &proof.bytes, None);
                assert_eq!(line["valid"], true, "{at}: {line}");
                *walked += proof.walked;
            }
            slower += u32::from(moves > need);
        }
    }
    assert!(walked[1] < walked[0], "{walked:?}");
}

/// A proof of a random win that `suits`, by its root and the attacker, whose moves are
/// any that win in time instead of the quickest: it wanders, and comes back to
/// positions at other 50-move counters with other moves left. With the fewest moves
/// that the win takes.
pub fn wandering<K: Made + Walked>(
    tables: Tablebases<K>,
    random: &mut Random,
    version: u8,
    suits: impl Fn(&K::Shakmaty, Color) -> bool,
) -> (Written, u32) {
    let names: Vec<&String> = tables.names().iter().collect();
    let (root, attacker, plies) = loop {
        let ending = names[random.below(names.len())];
        let root: K::Shakmaty = random.position(ending);
        let (attacker, plies) = match tables.probe(&root) {
            Some(Entry::Win(plies)) => (root.turn(), plies),
            Some(Entry::Loss(plies)) => (!root.turn(), plies),
            _ => continue,
        };
        if plies > 6 && suits(&root, attacker) {
            break (root, attacker, plies);
        }
    };
    let root = at_counter::<K>(&root, random.below((101 - plies) as usize) as u32);
    let fewest = plies.div_ceil(2);
    let most = fewest + random.below(12) as u32;
    let source = |pos: &position::Position<K>, budget: u32, moves: &[board::Move]| {
        let in_time: Vec<_> = in_time(tables, pos, budget, moves).collect();
        in_time
            .get(random.below(in_time.len().max(1)))
            .map(|&(_, m)| m)
    };
    let written = write_as::<K>(version, &root, attacker, most, None, None, source).unwrap();
    assert!(written.header.moves <= most, "{}", fen(&root));
    (written, fewest)
}

/// Proofs that wander, in both versions: the checker counts each as the writer did, and
/// it is won against any defence.
pub fn wander<K: Made + Walked>(tables: Tablebases<K>, random: &mut Random) {
    let mut longer = 0;
    for version in [2, 3].repeat(20) {
        let (written, fewest) = wandering::<K>(tables, random, version, |_, _| true);
        let line = check_proof("proof", &written.bytes, None);
        assert_eq!(line["valid"], true, "version {version}: {line}");
        assert_eq!(line["moves"], written.header.moves, "{line}");
        assert_eq!(line["won_positions"], written.walked, "{line}");
        crate::common::check_played_out::<K>(&written, |n| random.below(n));
        longer += u32::from(written.header.moves > fewest);
    }
    assert!(longer > 10, "{longer}");
}

/// What the tables should say of a position by its moves. None if they don't
/// say what those lead to.
pub fn by_moves<K: Made>(tables: Tablebases<K>, pos: &K::Shakmaty) -> Option<Entry> {
    let moves = pos.legal_moves();
    if let Some(score) = K::over(pos, &moves) {
        return Some(match score {
            WON => Entry::Win(0),
            0 => Entry::Draw,
            _ => Entry::Loss(0),
        });
    }
    let after = moves.iter().map(|&m| {
        let mut next = pos.clone();
        next.play_unchecked(m);
        tables.probe(&next)
    });
    let after = after.collect::<Option<Vec<Entry>>>()?;
    let lost = after.iter().filter_map(|entry| match entry {
        Entry::Loss(plies) => Some(plies),
        _ => None,
    });
    let won = after.iter().map(|entry| match entry {
        Entry::Win(plies) => Some(plies),
        _ => None,
    });
    let longest = won
        .collect::<Option<Vec<_>>>()
        .and_then(|won| won.into_iter().max());
    Some(match (lost.min(), longest) {
        (Some(soonest), _) => Entry::Win(soonest + 1),
        (None, Some(longest)) => Entry::Loss(longest + 1),
        (None, None) => Entry::Draw,
    })
}

/// A part of a table, packed in a simple way: symbols, each for some values that
/// follow each other, and the codes, which are the symbols for all its values.
pub struct Packed {
    symbols: Vec<Symbol>,
    codes: Vec<u32>,
    /// The position of each code's first value.
    starts: Vec<usize>,
    positions: usize,
}

/// The two symbols that make one, or a value and `NONE`, and how many values it
/// stands for.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Symbol {
    one: u32,
    two: u32,
    covers: usize,
}

impl Packed {
    /// Packs values, each given with how often it stands there in a row.
    pub fn new(values: impl IntoIterator<Item = (u16, usize)>) -> Packed {
        let mut runs: Vec<(u16, usize)> = Vec::new();
        for (value, count) in values {
            match runs.last_mut() {
                Some(last) if last.0 == value => last.1 += count,
                _ => runs.push((value, count)),
            }
        }
        let (mut symbols, mut numbers) = (Vec::new(), HashMap::new());
        // The number of a symbol, a new one while there is room.
        let mut number = |symbol: Symbol| {
            if symbols.len() < MOST_SYMBOLS && !numbers.contains_key(&symbol) {
                numbers.insert(symbol, symbols.len() as u32);
                symbols.push(symbol);
            }
            numbers.get(&symbol).copied()
        };
        let mut codes: Vec<(u32, usize)> = Vec::new();
        for (value, mut left) in runs {
            while left > 0 {
                let covers = MOST_COVERED.min(1 << left.ilog2());
                let (one, two) = (value.into(), NONE);
                let own = number(Symbol { one, two, covers });
                codes.push((own.expect("room for the values"), covers));
                left -= covers;
            }
        }
        // Each two in a row make a new one, and then those again.
        for _ in 0..4 {
            let mut fewer = Vec::new();
            for two in codes.chunks(2) {
                let pair = match *two {
                    [(one, first), (two, second)] if first + second <= MOST_COVERED => {
                        let covers = first + second;
                        number(Symbol { one, two, covers }).map(|own| (own, covers))
                    }
                    _ => None,
                };
                match pair {
                    Some(own) => fewer.push(own),
                    None => fewer.extend(two),
                }
            }
            codes = fewer;
        }
        let (mut starts, mut positions) = (Vec::new(), 0);
        for &(_, covers) in &codes {
            starts.push(positions);
            positions += covers;
        }
        Packed {
            symbols,
            codes: codes.into_iter().map(|(code, _)| code).collect(),
            starts,
            positions,
        }
    }

    /// The code that holds the value of a position, and how many values it has
    /// before that one.
    fn code(&self, position: usize) -> (usize, usize) {
        let code = self.starts.partition_point(|&start| start <= position) - 1;
        (code, position - self.starts[code])
    }

    /// How many values the first of a symbol's two covers, less one, or 0.
    fn first(&self, symbol: Symbol) -> u32 {
        if symbol.two == NONE {
            return 0;
        }
        self.symbols[symbol.one as usize].covers as u32 - 1
    }

    /// The codes in 12 bits each.
    fn row(&self) -> Vec<u8> {
        let two = |two: &[u32]| (two[0] | two.get(1).map_or(0, |two| two << 12)).to_le_bytes();
        let mut bytes: Vec<u8> = self
            .codes
            .chunks(2)
            .map(two)
            .flat_map(|b| [b[0], b[1], b[2]])
            .collect();
        bytes.truncate((3 * self.codes.len()).div_ceil(2));
        bytes
    }
}

/// An entry of the index is for so many positions, by their bits.
const INDEX_BITS: u32 = 7;

/// The bytes of a game's table: for each side to move, the order of its positions
/// and its parts.
pub fn file(game: &str, counts: &Counts, sides: &[(Groups, Vec<Packed>)]) -> Vec<u8> {
    let line = format!("varibases {VERSION} {game} {} dtw\n", name(counts));
    let mut bytes = line.into_bytes();
    let mut starts = Vec::new();
    for (groups, parts) in sides {
        for (i, (group, squares)) in groups.iter().enumerate() {
            bytes.push(group.letter());
            bytes.extend(squares.iter().filter(|_| i > 0));
        }
        for part in parts {
            starts.push(bytes.len());
            bytes.extend([0; 8]);
            bytes.extend((part.codes.len() as u32).to_le_bytes());
            bytes.extend((part.symbols.len() as u16).to_le_bytes());
            bytes.extend([INDEX_BITS as u8, 0]);
        }
    }
    for (part, at) in sides.iter().flat_map(|(_, parts)| parts).zip(starts) {
        bytes.resize(bytes.len().next_multiple_of(ALIGNED), 0);
        let start = (bytes.len() as u64).to_le_bytes();
        bytes[at..at + 8].copy_from_slice(&start);
        let spans = (0..part.positions).step_by(1 << SPAN);
        let spans: Vec<usize> = spans.map(|first| part.code(first).0).collect();
        bytes.extend(spans.iter().flat_map(|&code| (code as u32).to_le_bytes()));
        for first in (0..part.positions).step_by(1 << INDEX_BITS) {
            let middle = (first + (1 << INDEX_BITS >> 1)).min(part.positions - 1);
            let (code, before) = part.code(middle);
            let entry = (code - spans[first >> SPAN]) | before << SPAN;
            bytes.extend((entry as u32).to_le_bytes());
        }
        for symbol in &part.symbols {
            bytes.extend((symbol.covers as u16 - 1).to_le_bytes());
        }
        for &symbol in &part.symbols {
            let rule = u64::from(symbol.one | symbol.two << 12);
            let rule = rule | u64::from(part.first(symbol)) << 24;
            bytes.extend(&rule.to_le_bytes()[..5]);
        }
        bytes.extend(part.row());
    }
    // A checksum follows, which only varibases reads.
    bytes.resize(bytes.len().next_multiple_of(ALIGNED) + CHECKSUM, 0);
    bytes
}
