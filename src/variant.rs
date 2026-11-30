//! The variants provari proves, each a type that names it: the search takes
//! one as a type parameter, by its rules (`chess::Rules`), so that each
//! variant compiles to its own search and none tests at run time which
//! variant it searches.

use std::convert::Infallible;
use std::marker::PhantomData;

/// Atomic chess under Lichess's rules, with its own scoring of moves and its
/// own techniques where the other games run the common ones (`dfpn::atomic`).
pub enum Atomic {}

/// Standard chess (`dfpn::chess`), whose board the variants played with
/// chess's pieces share (`chess::Rules`).
pub enum Chess {}

/// Chess960: standard chess but for castling, from the king's and its rook's
/// own squares, on chess's board (`chess::Rules`).
pub enum Chess960 {}

/// Three-check under Lichess's rules, on chess's board (`chess::Rules`).
pub enum ThreeCheck {}

/// Crazyhouse under Lichess's rules, on chess's board (`chess::Rules`).
pub enum Crazyhouse {}

/// Antichess under Lichess's rules, on chess's board (`chess::Rules`).
pub enum AntichessLayer {}

/// Atomic searched by the common code alone, on the board `Atomic`'s search
/// plays on, provari's own (`board::Atom`): what `Atomic`'s search comes to
/// as the common code takes its techniques in, one at a time, and until
/// then the measure of what they are worth.
pub enum AtomicLayer {}

/// A game searched with varifish's network for it as its guide
/// (`dfpn::Networked`): `Guided<Chess>`, `Guided<ThreeCheck>` and
/// `Guided<Crazyhouse>`, by the game's rules (`chess::Networks`). A type of
/// its own, so that the game without a network compiles to its plain
/// search, with nothing of the guide's in it, and with one to a search of
/// its own.
pub struct Guided<G>(Infallible, PhantomData<G>);
