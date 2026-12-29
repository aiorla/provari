//! The attacker positions that a proof's walk has proven.

use std::cmp::Reverse;

use super::walk::Win;
use crate::board::Move;
use crate::chess::LAST_COUNTER;
use crate::table::{Zeroed, large, prefetch};

/// A win of an attacker position, by the key that the walk knows it by.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Proven {
    pub key: u64,
    length: u16,
    /// No move at all where the tables win.
    m: Move,
    /// One more than the highest counter that the walk takes the win at, or 0
    /// for a free place, and `MORE` where another place further on has the same
    /// key.
    up_to: u8,
}

const MORE: u8 = 128;

const _: () = assert!(size_of::<Proven>() == 16 && LAST_COUNTER + 1 < MORE as u32);

// SAFETY: numbers.
unsafe impl Zeroed for Proven {}

impl Proven {
    pub fn new(key: u64, win: Win, m: Option<Move>) -> Result<Proven, String> {
        Ok(Proven {
            key,
            length: u16::try_from(win.length).map_err(|_| "a line too long for a proof")?,
            m: m.unwrap_or_default(),
            up_to: win.holds as u8 + 1,
        })
    }

    #[inline(always)]
    pub fn win(&self) -> Win {
        Win {
            length: self.length.into(),
            holds: u32::from(self.up_to & !MORE) - 1,
        }
    }

    pub fn m(&self) -> Option<Move> {
        (self.m != Move::default()).then_some(self.m)
    }
}

/// The wins, each in the first free place from the one its key begins with. A
/// position won in fewer moves at the lower counters has several.
pub(super) struct Seen {
    places: Vec<Proven>,
    used: usize,
}

impl Seen {
    pub fn new() -> Result<Seen, String> {
        Ok(Seen {
            places: places(1 << 10)?,
            used: 0,
        })
    }

    /// Where the search for a key begins. The least of several keys is mostly a
    /// low one, so its bits are mixed first.
    #[inline(always)]
    fn first(&self, key: u64) -> usize {
        let mixed = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (mixed >> (64 - self.places.len().ilog2())) as usize
    }

    #[inline(always)]
    fn next(&self, at: usize) -> usize {
        (at + 1) & (self.places.len() - 1)
    }

    /// Has the processor fetch what `find` reads.
    #[inline(always)]
    pub fn expects(&self, key: u64) {
        prefetch(&self.places[self.first(key)]);
    }

    /// The shortest win of a position at a counter, if within `budget`, and of
    /// those as short the one up to the highest counter.
    #[inline(always)]
    pub fn find(&self, key: u64, counter: u32, budget: u32) -> Option<&Proven> {
        let mut at = self.first(key);
        let mut found: Option<(Win, &Proven)> = None;
        loop {
            let place = &self.places[at];
            if place.up_to == 0 {
                break;
            }
            if place.key == key {
                let win = place.win();
                let order = |win: Win| (win.length, Reverse(win.holds));
                if win.holds >= counter
                    && win.length <= budget
                    && found.is_none_or(|(best, _)| order(win) < order(best))
                {
                    found = Some((win, place));
                }
                if place.up_to & MORE == 0 {
                    break;
                }
            }
            at = self.next(at);
        }
        found.map(|(_, place)| place)
    }

    /// Adds a win, in place of those of the position that are no shorter and hold
    /// no further.
    pub fn insert(&mut self, new: Proven) -> Result<(), String> {
        let (mut at, mut last, mut taken) = (self.first(new.key), None, false);
        loop {
            let place = &mut self.places[at];
            if place.up_to == 0 {
                break;
            }
            if place.key == new.key {
                let more = place.up_to & MORE;
                if place.win().holds <= new.win().holds && place.length >= new.length {
                    *place = Proven {
                        up_to: new.up_to | more,
                        ..new
                    };
                    taken = true;
                }
                last = Some(at);
                if taken && more == 0 {
                    return Ok(());
                }
            }
            at = self.next(at);
        }
        if let Some(last) = last {
            if taken {
                return Ok(());
            }
            self.places[last].up_to |= MORE;
        }
        self.places[at] = new;
        self.used += 1;
        if self.used > self.places.len() / 4 * 3 {
            self.grow()?;
        }
        Ok(())
    }

    /// Doubles the places. Those of each position stay in their order.
    fn grow(&mut self) -> Result<(), String> {
        let more = places(2 * self.places.len())?;
        // From a free place on, so that none comes before the one it followed.
        let free = self.places.iter().position(|place| place.up_to == 0);
        let old = std::mem::replace(&mut self.places, more);
        let (end, begin) = old.split_at(free.unwrap_or(0));
        for place in begin.iter().chain(end).filter(|place| place.up_to != 0) {
            let mut at = self.first(place.key);
            while self.places[at].up_to != 0 {
                at = self.next(at);
            }
            self.places[at] = *place;
        }
        Ok(())
    }
}

/// Free places, a power of two of them.
fn places(count: usize) -> Result<Vec<Proven>, String> {
    large(count).map_err(|error| format!("no memory for the proof's positions: {error}"))
}
