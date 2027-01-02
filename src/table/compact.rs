//! Six entries per cache line. Each has a check and two numbers in one
//! word, then the original low byte of metadata, seven bits of work and
//! one bit for a refutation. A refutation needs all 32 bits of the numbers
//! for its ancestor. A mate has proof zero and keeps its move unchanged.

use std::sync::atomic::{AtomicU16, AtomicU64, Ordering::Relaxed};

use super::{Cluster, Known, Zeroed};
use crate::dfpn::INFINITY;

pub(super) const SLOTS: usize = 6;

#[derive(Default)]
#[repr(C, align(64))]
pub(super) struct Compact {
    words: [AtomicU64; SLOTS],
    meta: [AtomicU16; SLOTS],
}

// SAFETY: only atomic integers, whose default is zero.
unsafe impl Zeroed for Compact {}

// A table's clusters become compact lines where they are (`Table::compact`).
const _: () = assert!(
    size_of::<Compact>() == size_of::<Cluster>() && align_of::<Compact>() == align_of::<Cluster>()
);

/// Keep a leading one and B more bits. Round up so a number that
/// met its parent's threshold still meets it on the next visit.
#[inline(always)]
const fn rounded<const B: u32>(n: u32) -> u32 {
    let shift = (31 - B).saturating_sub(n.saturating_sub(1).leading_zeros());
    n.div_ceil(1 << shift) + (shift << B)
}

/// Spend half the codes on small integers, exactly. The rest take the
/// rounded values above that point, starting with the very next code.
const EXACT: u32 = 1 << 15;
const OFFSET: u32 = EXACT - rounded::<11>(EXACT);

#[inline(always)]
fn pack(n: u32) -> u32 {
    if n <= EXACT {
        n
    } else {
        rounded::<11>(n) + OFFSET
    }
}

#[inline(always)]
fn unpack(code: u16) -> u32 {
    let code = u32::from(code);
    if code <= EXACT {
        return code;
    }
    let n = code - OFFSET;
    let shift = ((n - 1) >> 11) - 1;
    ((n - (shift << 11)) << shift).min(INFINITY - 1)
}

/// Work stays exact through eight nodes, then has four steps per doubling.
pub(super) fn rank(work: u64) -> u16 {
    rounded::<2>(work.min(super::WORK_MAX) as u32) as u16
}

const REFUTED: u16 = 1 << 15;

/// A shared slot couples the word to its metadata.
fn mix(meta: u16) -> u32 {
    u32::from(meta).wrapping_mul(0x85eb_ca6b)
}

fn score(meta: u16) -> u16 {
    (meta & !REFUTED) >> 8
}

impl Compact {
    /// Reads a slot once, unmixing its check.
    #[inline(always)]
    fn read(&self, i: usize, shared: bool) -> (u32, u32, u16) {
        let word = self.words[i].load(Relaxed);
        let meta = self.meta[i].load(Relaxed);
        let check = word as u32 ^ if shared { mix(meta) } else { 0 };
        (check, (word >> 32) as u32, meta)
    }

    #[inline(always)]
    pub(super) fn get(&self, check: u32, shared: bool) -> Option<Known> {
        (0..SLOTS).find_map(|i| {
            let word = self.words[i].load(Relaxed);
            if shared {
                let meta = self.meta[i].load(Relaxed);
                (word as u32 ^ mix(meta) == check).then(|| decode((word >> 32) as u32, meta))
            } else {
                (word as u32 == check)
                    .then(|| decode((word >> 32) as u32, self.meta[i].load(Relaxed)))
            }
        })
    }

    /// The same words as an ordinary slot, with the rank in place of work.
    pub(super) fn entry(&self, i: usize, shared: bool) -> (u64, u64) {
        let (check, numbers, meta) = self.read(i, shared);
        if check == 0 {
            return (0, 0);
        }
        let (first, second) = numbers_of(numbers, meta);
        (
            u64::from(check) | u64::from(first) << 32,
            u64::from(second) | u64::from(meta & !REFUTED) << 32,
        )
    }

    /// Writes a new slot or restores one from a checkpoint.
    #[inline(always)]
    pub(super) fn store(&self, i: usize, shared: bool, check: u32, known: Known, rank: u16) {
        let (numbers, flags) = match known {
            Known::Open {
                proof,
                disproof,
                began,
            } => {
                debug_assert!(proof > 0 && proof < INFINITY && disproof < INFINITY);
                (pack(proof) | pack(disproof.max(1)) << 16, u16::from(began))
            }
            Known::Refuted { cycle, from } => {
                debug_assert_ne!(cycle, Some(0));
                (
                    cycle.unwrap_or(0),
                    REFUTED | from.min(super::WHOLE_KEY - 1) as u16,
                )
            }
            Known::Mate(m) => (u32::from(m) << 16, 0),
        };
        let meta = flags | rank << 8;
        let kept = check ^ if shared { mix(meta) } else { 0 };
        self.words[i].store(u64::from(kept) | u64::from(numbers) << 32, Relaxed);
        self.meta[i].store(meta, Relaxed);
    }

    #[inline(always)]
    pub(super) fn put(&self, shared: bool, check: u32, known: Known, work: u64) {
        let mut target = 0;
        let mut best = (true, u16::MAX);
        for i in 0..SLOTS {
            let (held, _, meta) = self.read(i, shared);
            if held == check {
                target = i;
                break;
            }
            let key = (held != 0, score(meta));
            if key < best {
                target = i;
                best = key;
            }
        }
        self.store(target, shared, check, known, rank(work));
    }
}

fn numbers_of(numbers: u32, meta: u16) -> (u32, u32) {
    if meta & REFUTED != 0 {
        (numbers, 0)
    } else if numbers as u16 == 0 {
        (0, numbers >> 16)
    } else {
        (unpack(numbers as u16), unpack((numbers >> 16) as u16))
    }
}

fn decode(numbers: u32, meta: u16) -> Known {
    let (first, second) = numbers_of(numbers, meta);
    Known::of(
        u64::from(first) << 32,
        u64::from(second) | u64::from(meta) << 32,
    )
}

#[cfg(test)]
mod tests {
    use super::{Compact, INFINITY, Known, SLOTS, pack, rank, unpack};

    #[test]
    fn rounding_keeps_every_open_interval_and_threshold() {
        // Both ends of every interval, including the last, truncated one.
        let mut previous = 0;
        for code in 1..=pack(INFINITY - 1) {
            let upper = unpack(u16::try_from(code).unwrap());
            assert!(previous < upper && upper < INFINITY);
            for n in [previous + 1, upper] {
                assert_eq!(pack(n), code);
                assert!(n <= upper);
            }
            previous = upper;
        }
        assert_eq!(previous, INFINITY - 1);
        assert!(rank(u64::MAX) < 128);
    }

    #[test]
    fn a_shared_read_rejects_the_wrong_metadata() {
        use std::sync::atomic::Ordering::Relaxed;

        let line = Compact::default();
        line.put(true, 17, Known::Mate(1234), 1);
        assert!(matches!(line.get(17, true), Some(Known::Mate(1234))));
        for bits in [super::REFUTED, 1, 255, 1 << 8] {
            line.meta[0].fetch_xor(bits, Relaxed);
            assert!(line.get(17, true).is_none());
            line.meta[0].fetch_xor(bits, Relaxed);
        }
    }

    #[test]
    fn only_the_cheapest_entry_gives_way() {
        for shared in [false, true] {
            let line = Compact::default();
            for i in 1..=SLOTS as u32 {
                line.put(shared, i, Known::Mate(i as u16), u64::from(i));
            }
            // Updating the first entry leaves the second as the cheapest.
            line.put(
                shared,
                1,
                Known::Refuted {
                    cycle: Some(u32::MAX),
                    from: 17,
                },
                u64::MAX,
            );
            line.put(shared, 7, Known::Mate(7), 1);
            assert!(line.get(2, shared).is_none());
            assert!(matches!(
                line.get(1, shared),
                Some(Known::Refuted {
                    cycle: Some(u32::MAX),
                    from: 17
                })
            ));
            for i in 3..=7 {
                assert!(matches!(line.get(i, shared), Some(Known::Mate(m)) if u32::from(m) == i));
            }
        }
    }
}
