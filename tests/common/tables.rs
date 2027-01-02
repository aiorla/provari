//! A few tables of distances of each game, so that the tests need no files: in
//! Antichess all endings of two pieces, and rook and pawn against a king with
//! those that a promotion leads to; in Atomic all endings of three pieces. They
//! are worked out here by shakmaty's rules alone and packed in a simple way.
//! What no lookup should ask for is wrong in them. A few endings have the tables
//! of varibases' other kinds too (`ByRule`).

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
    ALIGNED, CHECKSUM, CODE, Counts, ENTRY_BITS, FIRST_BITS, Group, HASH_BITS, Kind,
    LARGEST_SEGMENT, LATER_BITS, LEAST, LONGEST, Leaders, MOST_FEWER, Order, ROW, RUN, SECOND_BITS,
    TURNS, UNIT, VERSION, WORDS_BITS, counts, file_name, name, row_key, runs, segment, spread,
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
    holding::<K>(name, K::files())
}

/// A new folder of this process's that holds some files.
pub fn holding<K: Made>(name: &str, files: &Files) -> PathBuf {
    let name = format!("provari-{}-{name}-{}", K::GAME, std::process::id());
    let dir = std::env::temp_dir().join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for (file, bytes) in files {
        std::fs::write(dir.join(file), bytes).unwrap();
    }
    dir
}

/// The names of tables' files, and the bytes.
pub type Files = Vec<(String, Vec<u8>)>;

/// The tables of every kind of a few endings without pawns, open, with what they should tell
/// by the 50-move rule. Those that go by it have a folder of their own.
pub fn opened_by_rule<K: Made>() -> (Tablebases<K>, ByRule<K>) {
    let by_rule = ByRule::<K>::new();
    let dirs = [
        folder::<K>("tables-for-rule"),
        holding::<K>("tables-by-rule", &by_rule.files),
    ];
    let tables = Tablebases::open(&dirs).unwrap();
    assert_eq!(tables.names_by_rule().count(), K::BY_RULE.len());
    // They are opened when they are first asked for, while the folder is there.
    let mut random = Random(0x0b1e_0000_0000_0001);
    for ending in K::BY_RULE.repeat(200) {
        let left = 1 + random.below(20) as u32;
        let pos = at_counter::<K>(&random.position(ending), 100 - left);
        tables.by_rule(&position::Position::of(&pos));
    }
    for dir in dirs {
        let _ = std::fs::remove_dir_all(dir);
    }
    (tables, by_rule)
}

/// A game some of whose tables are made here.
pub trait Made: Tabled {
    fn files() -> &'static Files;

    /// The endings that have tables of every kind, each after those that it leads to.
    const BY_RULE: &[&str];
    /// The most plies in which a win shows by a look at the moves (`FORMAT.md` of varibases,
    /// "Half-moves").
    const AT_ONCE: u32;

    /// What a position without further play is worth to its side to move: a game
    /// that is over, or that neither side can win.
    fn over(pos: &Self::Shakmaty, moves: &[Move]) -> Option<Score>;

    /// Whether the tables leave what a move leads to to a lookup.
    fn left_out(m: Move) -> bool;
}

impl Made for Anti {
    const BY_RULE: &[&str] = &["KvR", "RRvK"];
    const AT_ONCE: u32 = 2;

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
    const BY_RULE: &[&str] = &["KQvK", "KRvK"];
    const AT_ONCE: u32 = 1;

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

/// The endings worked out.
struct Solved<K: Made>(HashMap<Counts, Ending<K>>);

struct Ending<K> {
    groups: Vec<Group>,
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
        let groups = groups(&counts);
        let (sets, order) = (sets(&groups), Order::new(&groups, true).unwrap());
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
            let values = told.iter().map(|score| score.map_or(WRONG, value));
            values.collect()
        });
        file(K::GAME, counts, &sides.collect::<Vec<_>>())
    }
}

/// The endings of `Made::BY_RULE` by the 50-move rule, and the files that tell it.
pub struct ByRule<K: Made> {
    solved: Solved<K>,
    /// By ending, and by how many plies are left until the rule draws, the side to move and
    /// the number: as `Ending::scores`.
    left: HashMap<Counts, Vec<Vec<Vec<Option<Score>>>>>,
    pub files: Files,
}

/// What `ByRule` knows of the moves of a position whose game goes on: the best worth of a
/// capture, the same without the rule, and the numbers that the other moves lead to.
type Moves = (Option<Score>, Option<Score>, Vec<usize>);

impl<K: Made> ByRule<K> {
    pub fn new() -> ByRule<K> {
        let mut own = ByRule {
            solved: Solved(HashMap::new()),
            left: HashMap::new(),
            files: Vec::new(),
        };
        for name in K::BY_RULE {
            own.solve(counts(name).unwrap());
        }
        own
    }

    /// The score of a position at its 50-move counter.
    fn score(&self, pos: &K::Shakmaty) -> Score {
        let left = 100usize.saturating_sub(pos.halfmoves() as usize);
        K::over(pos, &pos.legal_moves()).unwrap_or_else(|| {
            let (counts, to_move, number) = self.solved.place(pos);
            self.left[&counts][left][to_move][number].expect("a position of the ending")
        })
    }

    /// What the tables should tell of it.
    pub fn entry(&self, pos: &K::Shakmaty) -> Entry {
        let score = self.score(pos);
        let plies = (WON - score.abs()) as u32;
        match score.signum() {
            0 => Entry::Draw,
            1 => Entry::Win(plies),
            _ => Entry::Loss(plies),
        }
    }

    fn solve(&mut self, counts: Counts) {
        self.solved.solve(counts);
        let Ending { groups, scores, .. } = &self.solved.0[&counts];
        let (sets, sides) = (sets(groups), scores.len());
        let mut moves: Vec<Vec<Option<Moves>>> = vec![Vec::new(); sides];
        for (to_move, moves) in moves.iter_mut().enumerate() {
            for number in 0..scores[to_move].len() {
                let pos = position::<K>(groups, &sets, to_move, number);
                let open = pos.filter(|pos| {
                    self.solved.place(pos).2 == number && K::over(pos, &pos.legal_moves()).is_none()
                });
                moves.push(open.map(|pos| {
                    let (mut anew, mut without, mut after) = (None, None, Vec::new());
                    for m in pos.legal_moves() {
                        let mut next = pos.clone();
                        next.play_unchecked(m);
                        if m.is_capture() {
                            anew = anew.max(Some(before(self.score(&next))));
                            without = without.max(Some(before(self.solved.score(&next))));
                        } else {
                            after.push(self.solved.place(&next).2);
                        }
                    }
                    (anew, without, after)
                }));
            }
        }
        // A draw with nothing left, but where the game is over.
        let over = |to_move: usize, number: usize| match moves[to_move][number] {
            None => scores[to_move][number],
            Some(_) => Some(0),
        };
        let all = (0..sides).map(|side| (0..scores[side].len()).map(|at| over(side, at)).collect());
        let mut left: Vec<Vec<Vec<Option<Score>>>> = vec![all.collect()];
        for _ in 0..100 {
            let mut next = left[0].clone();
            for (to_move, moves) in moves.iter().enumerate() {
                let other = &left[left.len() - 1][(to_move + 1) % sides];
                for (score, moves) in next[to_move].iter_mut().zip(moves) {
                    if let Some((anew, _, after)) = moves {
                        let after = after.iter().map(|&at| other[at].map(before));
                        *score = after.fold(*anew, Option::max);
                    }
                }
            }
            left.push(next);
        }
        let by_left = |side: usize, at: usize| left.iter().map(move |left| left[side][at]);
        let mut wdl = vec![Vec::new(); sides];
        let mut dtz = vec![Vec::new(); 2 * sides];
        let mut steps = vec![Vec::new(); 2 * sides];
        let order = Order::new(groups, false).unwrap();
        for side in 0..sides {
            for at in 0..scores[side].len() {
                let captures = moves[side][at]
                    .as_ref()
                    .and_then(|&(_, without, _)| without);
                let must = !K::ROYAL && captures.is_some();
                // A capture settles it, or there is no such position.
                let Some(score) = scores[side][at].filter(|_| !must) else {
                    wdl[side].push(WRONG);
                    for wins in [0, 1] {
                        dtz[2 * side + wins].push(WRONG);
                    }
                    continue;
                };
                let own = by_left(side, at).map(Option::unwrap);
                let soonest = own.clone().position(|score| score != 0);
                wdl[side].push(match (score.signum(), soonest) {
                    (0, _) => 0,
                    (sign, Some(_)) => [2, 0, 1][(sign + 1) as usize],
                    (sign, None) => [4, 0, 3][(sign + 1) as usize],
                });
                for wins in [true, false] {
                    let place = 2 * side + usize::from(!wins);
                    let soonest = soonest.filter(|_| score != 0 && (score > 0) == wins);
                    // What a look at the moves finds.
                    let told =
                        soonest.filter(|&soonest| soonest as u32 > K::AT_ONCE + u32::from(!wins));
                    dtz[place].push(told.map_or(WRONG, |plies| plies as u16));
                    let plies = |score: Score| (WON - score.abs()) as usize;
                    let Some(soonest) = soonest.filter(|&soonest| plies(score) > soonest) else {
                        continue;
                    };
                    // The look that finds the plies finds the first of these too.
                    let first = own.clone().nth(soonest).unwrap();
                    let known = told.is_none() && plies(first) <= 100;
                    if known && first == score {
                        continue;
                    }
                    let more = own.clone().skip(soonest);
                    let more = more.map(|own| (value(own) - value(score)) / 2);
                    let symbols = symbols(more, known, plies(score) - soonest);
                    let pos = position::<K>(groups, &sets, side, at).unwrap();
                    let number = order.number(false, |side, kind| {
                        let piece = Role::ALL[kind].of(Color::from_white(side == 0));
                        pos.board().by_piece(piece).0
                    });
                    steps[place].push((number, symbols));
                }
            }
        }
        // The wins of the first side at its own turns, or by the other's losses, and so on.
        let (has_dtz, has_steps) = if sides == 2 {
            ([0, 1], [1, 3])
        } else {
            ([0, 0], [1, 1])
        };
        let game = K::GAME;
        let bits = |has: &[usize]| has.iter().fold(0, |all, place| all | 1 << place);
        let file = |kind: Kind, has: Option<&[usize]>, values: &[Vec<u16>]| {
            let places: Vec<usize> = has.map_or((0..sides).collect(), <[usize]>::to_vec);
            let values: Vec<_> = places.iter().map(|&place| values[place].clone()).collect();
            let bytes = file_of(game, &counts, kind, has.map(bits), &values);
            (file_name(game, &counts, kind), bytes)
        };
        self.files.push(file(Kind::Wdl, None, &wdl));
        self.files
            .push(file(Kind::Dtz, Some(&has_dtz[..sides]), &dtz));
        let has = &has_steps[..sides];
        let steps: Vec<_> = has.iter().map(|&place| &steps[place][..]).collect();
        self.files.push((
            file_name(game, &counts, Kind::Dtw50),
            steps_file(game, &counts, bits(has), &steps),
        ));
        self.left.insert(counts, left);
    }
}

/// The symbols that tell how many moves more than without the 50-move rule a win takes, by how
/// many plies more than the least are left. The first one goes without saying if a look at the
/// moves tells it. With so many plies more as `fits` it takes no more.
fn symbols(more: impl Iterator<Item = u16>, known: bool, fits: usize) -> Vec<u16> {
    let (mut all, mut from, mut last) = (Vec::new(), 0, None);
    for (spare, more) in more.enumerate() {
        match last {
            None => all.extend((!known).then_some(more)),
            Some(last) if more < last => {
                assert!(u32::from(last - more) < MOST_FEWER);
                all.push((spare - from) as u16 | (last - more) << LATER_BITS);
                from = spare;
            }
            _ => (),
        }
        last = Some(more);
    }
    // A reader knows by itself that no other comes once none could be of use.
    all.extend((last > Some(0) && fits > from + 1).then_some(0));
    all
}

/// The bytes of a `dtw50` table, by the places that it has: each position's symbols by its
/// number, where a reader asks for any. Others find something else.
fn steps_file(game: &str, counts: &Counts, has: u8, all: &[&[(usize, Vec<u16>)]]) -> Vec<u8> {
    let word = Kind::Dtw50.word();
    let line = format!("varibases {VERSION} {game} {} {word}\n", name(counts));
    let mut bytes = line.into_bytes();
    bytes.push(has);
    let groups = groups(counts);
    let positions = Order::new(&groups, false).unwrap().positions();
    let packed = all.iter().map(|own| packed_steps(positions, own));
    let packed: Vec<(Vec<u16>, Vec<u8>)> = packed.collect();
    let mut begin = bytes.len() + all.len() * (groups.len() + 27);
    for (code, bits) in &packed {
        begin = begin.next_multiple_of(ALIGNED);
        bytes.extend(groups.iter().map(|group| group.letter()));
        bytes.extend((begin as u64).to_le_bytes());
        bytes.extend((bits.len() as u64 / 8).to_le_bytes());
        // There is one node, which leads to the only code.
        bytes.extend(1u32.to_le_bytes());
        bytes.extend((code.len() as u32).to_le_bytes());
        bytes.extend([RANGE as u8, 0, LARGEST_SEGMENT as u8]);
        begin += 4 + 2 * code.len() + bits.len();
    }
    for (code, bits) in packed {
        bytes.resize(bytes.len().next_multiple_of(ALIGNED), 0);
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(code.iter().flat_map(|two| two.to_le_bytes()));
        bytes.extend(bits);
    }
    bytes.resize(bytes.len().next_multiple_of(ALIGNED) + CHECKSUM, 0);
    bytes
}

/// The positions whose numbers only differ in so many of their lowest bits have their bits
/// together.
const RANGE: u32 = 5;

/// One code for all symbols, whose strings are all as long, and the strings of each position
/// packed: an entry for each range of positions, and then their bits.
fn packed_steps(positions: usize, all: &[(usize, Vec<u16>)]) -> (Vec<u16>, Vec<u8>) {
    let mut symbols: Vec<u16> = all.iter().flat_map(|own| &own.1).copied().collect();
    symbols.sort_unstable();
    symbols.dedup();
    let length = symbols.len().next_power_of_two().ilog2();
    let mut code = vec![length as u16];
    code.extend(&symbols);
    // The other strings are of no use.
    code.resize(1 + (1 << length), 0);
    let mut ranges = vec![Vec::new(); ((positions - 1) >> RANGE) + 1];
    for &(number, ref own) in all {
        let strings = own.iter().map(|own| symbols.binary_search(own).unwrap());
        let bits = strings.flat_map(|own| (0..length).rev().map(move |bit| own >> bit & 1 > 0));
        let bits = bits.enumerate().map(|(i, bit)| (number, i as u32, bit));
        ranges[number >> RANGE].extend(bits);
    }
    let (mut index, mut words) = (Vec::new(), Vec::new());
    for wanted in &ranges {
        let (hash, own) = bits(wanted);
        let entry = (own.len() as u64) << (2 * HASH_BITS + WORDS_BITS) | hash << HASH_BITS;
        index.extend((entry | ((ranges.len() + words.len()) as u64) << ENTRY_BITS).to_le_bytes());
        words.extend(own);
    }
    // The first bit of a word is the highest of its first byte.
    index.extend(words.into_iter().flat_map(u64::to_be_bytes));
    (code, index)
}

/// Words of bits in which each number finds its own by a hash, of which this tells the first.
/// Each bit that is wanted is the sum of seven without a carry.
fn bits(wanted: &[(usize, u32, bool)]) -> (u64, Vec<u64>) {
    let least = wanted.len().div_ceil(64);
    let mut ways = (least..).flat_map(|words| (0..1 << HASH_BITS).map(move |hash| (hash, words)));
    let found = ways.find_map(|(hash, words)| {
        let segment = segment(words, LARGEST_SEGMENT);
        let wanted = wanted.iter().map(|&(number, i, bit)| {
            let (runs, other) = runs(number, i / RUN, hash, segment, 64 * words);
            let own = other << (i % RUN) >> (RUN - 1) > 0;
            (
                runs.map(|run| run + (i % RUN) as usize).to_vec(),
                bit != own,
            )
        });
        // The first bit of a word is its highest.
        let word = |bits: &[bool]| bits.iter().fold(0, |all, &bit| all << 1 | u64::from(bit));
        Some((
            hash,
            solved(64 * words, wanted)?.chunks(64).map(word).collect(),
        ))
    });
    found.unwrap()
}

/// The groups of an ending in the order that its table has here: pawns first.
pub fn groups(counts: &Counts) -> Vec<Group> {
    let mut groups = Group::all(counts);
    groups.sort_by_key(|group| !group.is_pawns());
    groups
}

/// Where the pieces of each group stand, by the group's number.
fn sets(groups: &[Group]) -> Vec<Vec<Bitboard>> {
    let of = |group: &Group| {
        let first = group.board().start;
        let set = |places: u64| Bitboard(places << first);
        group.sets().into_iter().map(set).collect()
    };
    let mut all: Vec<Vec<Bitboard>> = groups.iter().map(of).collect();
    let kept = &Leaders::of(groups[0]).kept;
    all[0] = kept.iter().map(|&way| all[0][way as usize]).collect();
    // The last one is a single piece here, which makes a row.
    assert_eq!(groups.last().unwrap().count, 1);
    *all.last_mut().unwrap() = Square::ALL.map(Bitboard::from).to_vec();
    all
}

/// The position of a number, with the first side White. None if two pieces
/// stand on one square, or the rules let no game get there.
fn position<K: Tabled>(
    groups: &[Group],
    sets: &[Vec<Bitboard>],
    to_move: usize,
    mut number: usize,
) -> Option<K::Shakmaty> {
    let mut setup = Setup::empty();
    setup.turn = Color::from_white(to_move == 0);
    let mut pieces = 0;
    for (group, sets) in groups.iter().zip(sets).rev() {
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
/// Of the 50-move rule the tables know here no more than how long each win takes.
pub fn quickest<K: Made + Walked>(
    tables: Tablebases<K>,
    random: &mut Random,
    ending: &str,
    late: u32,
) {
    let told = |pos: &position::Position<K>, by_rule| {
        let entry = tables.probe_position(pos)?;
        let late = |plies| by_rule && pos.halfmoves() + plies > 100;
        let late = matches!(entry, Entry::Win(plies) | Entry::Loss(plies) if late(plies));
        (!late).then_some(entry)
    };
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
            let none = |_: &position::Position<K>, _: u32, _: &[board::Move]| None;
            let by_first = |version| write_as(version, &root, attacker, most, None, None, first);
            let by_tables =
                |version| write_as(version, &root, attacker, most, None, Some(&told), none);
            let pos = position::Position::<K>::of(&root);
            let moves = pos.moves();
            let in_time = in_time(tables, &pos, most, moves.as_slice());
            let moves = in_time.map(|(plies, _)| 1 + plies / 2).min();
            // They do know of a win in time after a capture, which can also be sooner.
            let all = |pos: &position::Position<K>, by_rule| tables.entry(pos, by_rule);
            if let Ok(proof) = write_as(3, &root, attacker, most, None, Some(&all), none) {
                assert!(proof.header.moves <= moves.unwrap_or(most), "{at}");
                let line = check_proof("proof", &proof.bytes, None);
                assert_eq!(line["valid"], true, "{at}: {line}");
            } else {
                assert_eq!(moves, None, "{at}");
            }
            let Some(moves) = moves else {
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

/// Where fewer plies are left than a win takes without the 50-move rule, the tables tell
/// how many it takes by the rule, or that it is a draw. A search from there finds a win of
/// that length at once and none shorter: `solve` tells how many moves its proof takes
/// within so many. Goes on until it met `least` draws, wins that take no longer by the rule,
/// and wins that do.
pub fn late<K: Made>(
    random: &mut Random,
    least: [u32; 3],
    solve: impl Fn(Tablebases<K>, &K::Shakmaty, Color, u32) -> Option<u32>,
) {
    let (tables, by_rule) = opened_by_rule::<K>();
    let mut met = [0; 3];
    while met.iter().zip(&least).any(|(met, least)| met < least) {
        let ending = K::BY_RULE[random.below(K::BY_RULE.len())];
        let root: K::Shakmaty = random.position(ending);
        let (attacker, soonest) = match tables.probe(&root) {
            Some(Entry::Win(plies @ 2..)) => (root.turn(), plies),
            Some(Entry::Loss(plies @ 2..)) => (!root.turn(), plies),
            _ => continue,
        };
        let root = at_counter::<K>(&root, 100 - random.below(soonest as usize) as u32);
        let (at, told) = (fen(&root), by_rule.entry(&root));
        let own = position::Position::<K>::of(&root);
        assert_eq!(tables.by_rule(&own), Some(told), "{at}");
        let (kind, need) = match told {
            Entry::Draw => (0, None),
            Entry::Win(plies) | Entry::Loss(plies) => {
                let need = (plies + u32::from(root.turn() == attacker)) / 2;
                (1 + usize::from(plies > soonest), Some(need))
            }
        };
        met[kind] += 1;
        if met[kind] <= least[kind] {
            let most = need.unwrap_or(100);
            assert_eq!(solve(tables, &root, attacker, most), need, "{at}");
            assert!(
                need.is_none() || solve(tables, &root, attacker, most - 1).is_none(),
                "{at}"
            );
        }
    }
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
        super::common::check_played_out::<K>(&written, |n| random.below(n));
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

/// The bytes of a game's table: for each side to move, the values by the positions' numbers,
/// or a single row of them that stands for all.
pub fn file(game: &str, counts: &Counts, sides: &[Vec<u16>]) -> Vec<u8> {
    file_of(game, counts, Kind::Dtw, None, sides)
}

/// The same for a table of any kind but `dtw50`: with the byte that tells which positions it
/// has, if it has one.
fn file_of(
    game: &str,
    counts: &Counts,
    kind: Kind,
    has: Option<u8>,
    sides: &[Vec<u16>],
) -> Vec<u8> {
    let word = kind.word();
    let line = format!("varibases {VERSION} {game} {} {word}\n", name(counts));
    let mut bytes = line.into_bytes();
    bytes.extend(has);
    let groups = groups(counts);
    let (mut all, about) = (Vec::new(), 20 + 2 * LONGEST as usize);
    let mut begin = bytes.len() + sides.len() * (groups.len() + about);
    for values in sides {
        begin = begin.next_multiple_of(ALIGNED);
        bytes.extend(groups.iter().map(|group| group.letter()));
        let (own, packed) = packed(values, begin);
        bytes.extend(own);
        begin += packed.len();
        all.push(packed);
    }
    for own in all {
        bytes.resize(bytes.len().next_multiple_of(ALIGNED), 0);
        bytes.extend(own);
    }
    // A checksum follows, which only varibases reads.
    bytes.resize(bytes.len().next_multiple_of(ALIGNED) + CHECKSUM, 0);
    bytes
}

/// A block has so many positions, in a logarithm.
const BLOCK: u32 = 11;

/// Values packed in a simple way: what a file's beginning says of them, and the bytes that tell
/// them from `begin` on. Each row that there is has a pattern, and each value a code. So a
/// position has no bits, and a row only a string.
fn packed(values: &[u16], begin: usize) -> (Vec<u8>, Vec<u8>) {
    let (rows, _) = values.as_chunks::<ROW>();
    let (mut codes, mut patterns) = (values.to_vec(), rows.to_vec());
    codes.sort_unstable();
    codes.dedup();
    patterns.sort_unstable();
    patterns.dedup();
    let number = |row| patterns.binary_search(row).unwrap();
    let numbers: Vec<usize> = rows.iter().map(number).collect();
    // All strings are as long. What is left over of them is the last pattern too.
    let count = patterns.len().next_power_of_two().max(2);
    let length = count.ilog2();
    patterns.resize(count, patterns[patterns.len() - 1]);

    let mut bytes = Vec::new();
    for value in &codes {
        // The only value of a code, without a string and without hints.
        bytes.extend([i16::MAX.to_le_bytes(); 32].as_flattened());
        bytes.extend(value.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(CODE), 0);
    }
    let cell = codes.len().next_power_of_two().ilog2() as usize;
    let mut cells = vec![0; count * ROW / 8 * cell];
    for (i, value) in patterns.as_flattened().iter().enumerate() {
        let code = codes.binary_search(value).unwrap();
        for bit in (0..cell).filter(|bit| code >> bit & 1 > 0) {
            let at = i * cell + bit;
            cells[at / 8] |= 1 << (at % 8);
        }
    }
    bytes.extend(cells);

    let shift = if rows.len() == 1 { 63 } else { BLOCK };
    let mut blocks = Vec::new();
    for (i, rows) in numbers.chunks((1 << BLOCK) / ROW).enumerate() {
        // Without bits each row has the first pattern.
        let (turn, own) = if rows.iter().all(|&number| number == 0) {
            (0, Vec::new())
        } else {
            strings(i * (1 << BLOCK) / ROW, rows, length)
        };
        let entry = turn | ((own.len() / UNIT) as u64) << TURNS;
        let at = (blocks.len() / UNIT) as u64;
        bytes.extend((entry | at << (TURNS + FIRST_BITS + SECOND_BITS)).to_le_bytes());
        blocks.extend(own);
    }

    let mut about = (begin as u64).to_le_bytes().to_vec();
    about.extend(((blocks.len() / UNIT) as u64).to_le_bytes());
    about.extend((codes.len() as u16).to_le_bytes());
    about.extend([shift as u8, 0]);
    let of = |bits| if bits == length { count as u16 } else { 0 };
    about.extend((1..=LONGEST).flat_map(|bits| of(bits).to_le_bytes()));
    bytes.extend(blocks);
    (about, bytes)
}

/// The bytes in which rows from the number `first` on find their patterns' numbers by a hash, as
/// strings of so many bits, and which hash that is.
fn strings(first: usize, patterns: &[usize], length: u32) -> (u64, Vec<u8>) {
    let least = (patterns.len() * length as usize / 8)
        .max(LEAST)
        .div_ceil(UNIT);
    let mut ways = (least..).flat_map(|units| (0..1 << TURNS).map(move |turn| (turn, units)));
    let found = ways.find_map(|(turn, units)| {
        let rows = (first..).zip(patterns);
        let wanted = rows.flat_map(|(row, pattern)| {
            let key = row_key(row, 16 * turn);
            let (from, runs, [one, two]) = spread(key, UNIT * units);
            // A string's first bit is the last of `LONGEST`.
            (0..length).map(move |i| {
                let bit = LONGEST - length + i;
                let runs = runs.iter().enumerate().map(|(run, byte)| {
                    let within = if run < 4 { one } else { two } + bit;
                    8 * (from + byte) + within as usize
                });
                let own = key >> 32 >> bit & 1;
                (runs.collect(), (pattern >> i & 1) as u64 != own)
            })
        });
        let bits = solved(8 * UNIT * units, wanted)?;
        let byte = |bits: &[bool]| (0..8).fold(0, |all, i| all | u8::from(bits[i]) << i);
        Some((turn.into(), bits.chunks(8).map(byte).collect()))
    });
    found.unwrap()
}

/// So many bits of which those named add up to what is wanted, without a carry, if there are
/// any.
fn solved(count: usize, wanted: impl Iterator<Item = (Vec<usize>, bool)>) -> Option<Vec<bool>> {
    // By its first bit, what has to add up to what.
    let mut all: Vec<Option<(Vec<u64>, bool)>> = vec![None; count];
    for (bits, mut sum) in wanted {
        let mut own = vec![0u64; count.div_ceil(64)];
        bits.iter().for_each(|bit| own[bit / 64] ^= 1 << (bit % 64));
        loop {
            let Some(word) = own.iter().position(|&word| word > 0) else {
                if sum {
                    return None;
                }
                break;
            };
            match &mut all[64 * word + own[word].trailing_zeros() as usize] {
                Some((other, its)) => {
                    let both = own.iter_mut().zip(other);
                    both.for_each(|(own, other)| *own ^= *other);
                    sum ^= *its;
                }
                open => {
                    *open = Some((own, sum));
                    break;
                }
            }
        }
    }
    // From the last one on, where those after the first bit are settled.
    let mut found = vec![false; count];
    for (at, own) in all.iter().enumerate().rev() {
        if let Some((own, sum)) = own {
            let later = (at + 1..count).filter(|bit| own[bit / 64] >> (bit % 64) & 1 > 0);
            found[at] = later.fold(*sum, |sum, bit| sum ^ found[bit]);
        }
    }
    Some(found)
}
