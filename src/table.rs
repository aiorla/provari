//! The search's bounded memory: a fixed-size table of proof and disproof
//! numbers, in clusters of four entries that share a cache line, behind a
//! filter of the positions it may hold while the filter is sparse. A new
//! entry replaces the one whose search took the least work, the cheapest to
//! redo. A search that is very short of memory can have six entries share a
//! line instead (`compact`). Then open numbers round up, work has four steps
//! per doubling, and mates and refutations keep all their bits.
//!
//! Threads may share a table (`shared`). An entry is two words, written one
//! after the other, so a thread can read one word of an entry that another
//! is writing; shared, an entry's check bits are kept mixed with the data
//! in its second word, so that a slot read half old and half new reads as another
//! position's, a miss. The filter's bits are then set by atomic operations,
//! so that none is lost, and not counted, which would have the threads wait
//! on one another for the count: they look at a sample of the filter now and
//! then instead (`filter_is_dense`).
//!
//! Whether the filter is read changes only in `note`, `put` and
//! `rebuild_filter` for a table of its own, which return it, and, while the
//! threads that share one wait, in `drop_filter` and `rebuild_filter`: a
//! thread takes it again from `filtering` after those, and passes it to the
//! reads. A flag read at every lookup would cost threads in WebKit, which
//! compiles WebAssembly's atomic reads as atomic adds of zero: each read takes
//! the flag's cache line from the other threads' caches, as a write does.

mod compact;

use self::compact::Compact;
use std::collections::TryReserveError;
#[cfg(not(target_arch = "wasm32"))]
use std::io::{self, Read, Write};
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

/// What the table knows about a position.
#[derive(Clone, Copy, Debug)]
pub enum Known {
    Open {
        proof: u32,
        disproof: u32,
        /// How the position began, for a search that learns from it
        /// (`dfpn::learned`), or 0.
        began: u8,
    },
    /// The attacker cannot win from here: on any line, or only while the
    /// single repeated ancestor with these check bits is on the line, and from
    /// this 50-move counter upward. Refutations relying on more than one
    /// ancestor are never cached in the table (avoiding GHI false refutations).
    Refuted { cycle: Option<u32>, from: u32 },
    /// The attacker mates at once with the move of these bits, believed only
    /// once checked: another position can share the entry.
    Mate(u16),
}

impl Known {
    /// What a taken slot's two words say.
    #[inline(always)]
    fn of(head: u64, tail: u64) -> Known {
        let (first, disproof, meta) = ((head >> 32) as u32, tail as u32, (tail >> 32) as u32);
        if disproof != 0 {
            if first != 0 {
                Known::Open {
                    proof: first,
                    disproof,
                    began: meta as u8,
                }
            } else {
                Known::Mate(disproof as u16)
            }
        } else {
            Known::Refuted {
                cycle: (first != 0 && meta & WHOLE_KEY == 0).then_some(first),
                from: meta & (WHOLE_KEY - 1),
            }
        }
    }

    /// Whether a slot with a key's check holds a refutation made for another
    /// key (`Table::keep_whole_keys`).
    #[inline(always)]
    fn is_foreign(head: u64, tail: u64, key: u64) -> bool {
        tail as u32 == 0
            && (tail >> 32) as u32 & WHOLE_KEY != 0
            && (head >> 32) as u32 != key as u32
    }
}

/// Marks a refutation whose first number is its key's low half, above its
/// counter, which the 50-move rule keeps smaller.
const WHOLE_KEY: u32 = 1 << 7;

/// Bits of a hash that tell positions in the same cluster apart; never zero,
/// which marks an empty slot.
pub fn check(hash: u64) -> u32 {
    ((hash >> 32) as u32).max(1)
}

/// The most bits of a check that pick a filter's bit: a filter of up to 4 MB,
/// which stays in the cache.
const FILTER_BITS: u32 = 25;

/// How many consecutive numbers of attacker moves left share a cluster in
/// `bounded` keys: as many as an ordinary cluster has slots.
pub const BOUNDS: u32 = 4;

/// The fewest clusters `Table::new` makes, 16 KB: enough that no two numbers of
/// moves left with the same `bound` share a cluster, up to the 1,023 moves that
/// a proof can record.
pub const LEAST_CLUSTERS: usize = 256;

/// What tells a number of moves left from the 126 above and below it, in the 7
/// bits of a check that the filter does not read: never zero, which leaves a
/// position's own check.
fn bound(left: u32) -> u32 {
    left % ((1 << (u32::BITS - FILTER_BITS)) - 1) + 1
}

/// The key of a position with `left` attacker moves left, from its hash. Its
/// cluster is the same for `BOUNDS` consecutive numbers, so that one read
/// brings what the table holds of the position at all of them. Its check tells
/// these apart by the bits the filter does not read, so that the filter knows
/// the position, whatever the number. Only the cluster tells numbers 127 apart
/// from each other (`LEAST_CLUSTERS`).
#[inline(always)]
pub fn bounded(hash: u64, left: u32) -> u64 {
    let cluster = (left / BOUNDS).wrapping_mul(0x85EB_CA6B);
    hash ^ (u64::from(bound(left)) << (32 + FILTER_BITS) | u64::from(cluster))
}

/// One entry, in two words: the check bits and the first number, then the
/// disproof number and the meta, the work behind the entry, saturating,
/// above the refutation's counter or the byte for how an open position
/// began. The first number is the proof number, for a refutation (disproof
/// zero) the single repeated ancestor's check bits (or, for any line, zero or
/// under `WHOLE_KEY` the key's low half), and for a mate in one zero, with its
/// move's bits as the disproof number.
#[derive(Default)]
#[repr(C)]
struct Slot {
    head: AtomicU64,
    tail: AtomicU64,
}

const WORK_MAX: u64 = (1 << 24) - 1;

/// The work behind an entry, from its second word.
fn work_of(tail: u64) -> u32 {
    (tail >> 40) as u32
}

/// What an entry's second word mixes into its check bits when threads share
/// the table.
fn mix(tail: u64) -> u32 {
    tail as u32 ^ (tail >> 32) as u32
}

#[derive(Default)]
#[repr(C, align(64))]
struct Cluster {
    slots: [Slot; 4],
}

enum Clusters {
    Full(Vec<Cluster>),
    Compact(Vec<Compact>),
}

impl Clusters {
    fn len(&self) -> usize {
        match self {
            Self::Full(lines) => lines.len(),
            Self::Compact(lines) => lines.len(),
        }
    }

    fn slots(&self) -> usize {
        match self {
            Self::Full(_) => 4,
            Self::Compact(_) => compact::SLOTS,
        }
    }
}

pub struct Table {
    clusters: Clusters,
    /// The bits `index` turns a hash's low half by: as many as the clusters
    /// have where they are a power of two, so that the half's lowest bits
    /// pick the cluster, as a mask would; else none.
    turn: u32,
    filter: Filter,
    /// Filter insertions since it was last rebuilt from the table: evicted
    /// positions leave their bits behind. Shared, the threads count their own
    /// and add them up now and then (`count`).
    inserted: AtomicUsize,
    /// Whether the filter is read. Once a quarter of its bits are set, it
    /// turns away too few positions to pay for the wait on its word before
    /// the tables' reads, and it is dropped: every position may then be held.
    /// A rebuild that comes out sparser takes it back. Read now and then
    /// (`filtering`).
    filtering: AtomicBool,
    /// Whether threads share the table.
    shared: bool,
    /// Whether refutations keep their whole keys (`keep_whole_keys`).
    whole_keys: bool,
}

impl Table {
    /// A table of at most `megabytes`, and at least `LEAST_CLUSTERS`, for
    /// threads to share or not, unless its memory cannot be had.
    pub fn new(megabytes: usize, shared: bool) -> Result<Table, TryReserveError> {
        Table::with_clusters(Self::clusters_for(megabytes), shared)
    }

    pub(crate) fn clusters_for(megabytes: usize) -> usize {
        (megabytes.saturating_mul(1 << 20) / size_of::<Cluster>()).max(LEAST_CLUSTERS)
    }

    /// A table of `clusters` clusters (clamped to the indexable range), for
    /// threads to share or not, unless its memory cannot be had.
    pub fn with_clusters(clusters: usize, shared: bool) -> Result<Table, TryReserveError> {
        // No more than `index` reaches, 2^32 (256 GB).
        let clusters = clusters.clamp(1, usize::try_from(1u64 << 32).unwrap_or(usize::MAX));
        let turn = if clusters.is_power_of_two() {
            clusters.trailing_zeros()
        } else {
            0
        };
        // 32 bits a cluster, as long as the filter stays in the cache.
        let bits = (clusters * 32)
            .next_power_of_two()
            .clamp(1 << 20, 1 << FILTER_BITS);
        Ok(Table {
            clusters: Clusters::Full(large(clusters)?),
            turn,
            filter: Filter::new(bits)?,
            inserted: AtomicUsize::new(0),
            filtering: AtomicBool::new(true),
            shared,
            whole_keys: false,
        })
    }

    /// Has six entries share each line from now on, in the same memory, for a
    /// table that holds none yet. In a browser new lines would come on top of
    /// the old ones, whose memory its allocator doesn't reuse for them, and
    /// pass WebAssembly's 4 GB.
    pub(crate) fn compact(&mut self) {
        let Clusters::Full(lines) = &mut self.clusters else {
            return;
        };
        let mut lines = ManuallyDrop::new(std::mem::take(lines));
        let (start, count, room) = (lines.as_mut_ptr(), lines.len(), lines.capacity());
        // SAFETY: the memory is a vector's, which gives it up, and both kinds of
        // lines have the same size and alignment (`compact`). They are atomic
        // integers, so that any bytes are values of theirs, here still zeros.
        let lines = unsafe { Vec::from_raw_parts(start.cast(), count, room) };
        self.clusters = Clusters::Compact(lines);
    }

    /// Has each refutation on any line keep all 64 bits of its key from now on,
    /// so that it counts for no other position, in a table that isn't compact.
    /// By the check and the cluster alone a full table takes one position for
    /// another about once in a billion lookups.
    #[cfg(any(feature = "known", test))]
    pub(crate) fn keep_whole_keys(&mut self) {
        self.whole_keys = true;
    }

    /// How many clusters the table holds.
    pub fn clusters_len(&self) -> usize {
        self.clusters.len()
    }

    /// Bytes taken by `clusters` clusters.
    pub fn bytes_for_clusters(clusters: usize) -> usize {
        clusters.saturating_mul(size_of::<Cluster>())
    }

    /// Forgets every entry, as a new table of the same size.
    pub fn clear(&mut self) {
        match &mut self.clusters {
            Clusters::Compact(lines) => zero(lines),
            Clusters::Full(lines) => zero(lines),
        }
        zero(&mut self.filter.words);
        *self.filter.set.get_mut() = 0;
        *self.inserted.get_mut() = 0;
        *self.filtering.get_mut() = true;
    }

    /// Starts loading the cluster a position would be in, so that a lookup
    /// soon after does not wait for memory.
    pub fn prefetch(&self, hash: u64) {
        let index = self.index(hash);
        match &self.clusters {
            Clusters::Full(lines) => prefetch(&lines[index]),
            Clusters::Compact(lines) => prefetch(&lines[index]),
        }
    }

    /// Starts loading the filter's word for a position, so that `may_hold`
    /// soon after does not wait for memory: while the filter is read.
    pub fn prefetch_filter(&self, hash: u64) {
        self.filter.prefetch(check(hash));
    }

    /// Whether the table, or anything noted with `note`, may hold the
    /// position; `filtering` is whether the filter is read, as `filtering`
    /// last said, and so for every method that takes it.
    pub fn may_hold(&self, hash: u64, filtering: bool) -> bool {
        !filtering || self.filter.contains(check(hash))
    }

    /// Whether the filter is still read: for a thread to take again after
    /// each change (see above).
    pub fn filtering(&self) -> bool {
        self.filtering.load(Relaxed)
    }

    /// Marks a position held elsewhere, such as among the proofs. Returns
    /// whether the filter is still read.
    pub fn note(&self, hash: u64, filtering: bool) -> bool {
        self.insert(check(hash), filtering)
    }

    /// Sets a position's bit while the filter is read, and for a table of its
    /// own drops the filter once a quarter of its bits are set; shared, the
    /// search drops it once a sample says so (`filter_is_dense`). Returns
    /// whether the filter is still read.
    fn insert(&self, check: u32, filtering: bool) -> bool {
        if !filtering {
            return false;
        }
        if self.shared {
            self.filter.insert_shared(check);
        } else {
            self.filter.insert(check);
            if self.filter.set.load(Relaxed) * 4 > self.filter.bits() {
                self.filtering.store(false, Relaxed);
                return false;
            }
        }
        true
    }

    pub fn get(&self, hash: u64, filtering: bool) -> Option<Known> {
        if !self.may_hold(hash, filtering) {
            return None;
        }
        let check = check(hash);
        let index = self.index(hash);
        let cluster = match &self.clusters {
            Clusters::Full(lines) => &lines[index],
            Clusters::Compact(lines) => return lines[index].get(check, self.shared),
        };
        let (head, tail) = cluster.slots.iter().find_map(|slot| {
            let head = slot.head.load(Relaxed);
            if self.shared {
                let tail = slot.tail.load(Relaxed);
                (head as u32 ^ mix(tail) == check).then_some((head, tail))
            } else {
                (head as u32 == check).then(|| (head, slot.tail.load(Relaxed)))
            }
        })?;
        (!Known::is_foreign(head, tail, hash)).then(|| Known::of(head, tail))
    }

    /// The work behind a position's entry (its rank in a compact table), 0 without one.
    #[inline(always)]
    pub fn work(&self, hash: u64, filtering: bool) -> u64 {
        if !self.may_hold(hash, filtering) {
            return 0;
        }
        let check = check(hash);
        self.entries(self.index(hash))
            .find_map(|(head, tail)| (head as u32 == check).then(|| u64::from(work_of(tail))))
            .unwrap_or(0)
    }

    /// Whether the table holds anything of a position for `left` attacker moves
    /// left or for a number whose key shares its cluster (`bounded`).
    #[inline(always)]
    pub fn holds_near(&self, hash: u64, left: u32, filtering: bool) -> bool {
        self.may_hold(hash, filtering)
            && self
                .entries(self.index(bounded(hash, left)))
                .any(|(head, _)| {
                    (head as u32 ^ (hash >> 32) as u32) << (u32::BITS - FILTER_BITS) == 0
                })
    }

    /// What the table holds of a position for the other numbers of attacker
    /// moves left whose keys share the cluster of its key with `left`
    /// (`bounded`), each with its number.
    pub fn others(&self, hash: u64, left: u32) -> impl Iterator<Item = (u32, Known)> + '_ {
        let first = left - left % BOUNDS;
        // All numbers that share the cluster share the key's low half.
        let key = bounded(hash, left);
        self.entries(self.index(key))
            .filter_map(move |(head, tail)| {
                let held = head as u32;
                let other = (first..first + BOUNDS)
                    .find(|&other| other != left && check(bounded(hash, other)) == held)?;
                (!Known::is_foreign(head, tail, key)).then(|| (other, Known::of(head, tail)))
            })
    }

    /// Stores what is known with the work behind it, over the position's old
    /// entry, an empty slot, or the entry with the least work. Returns
    /// whether the filter is still read.
    #[inline(always)]
    pub fn put(&self, hash: u64, known: Known, work: u64, filtering: bool) -> bool {
        let check = check(hash);
        let index = self.index(hash);
        match &self.clusters {
            Clusters::Compact(lines) => lines[index].put(self.shared, check, known, work),
            Clusters::Full(lines) => self.put_full(&lines[index], hash, known, work),
        }
        let filtering = self.insert(check, filtering);
        if !self.shared {
            add(&self.inserted, 1, false);
        }
        filtering
    }

    #[inline(always)]
    fn put_full(&self, cluster: &Cluster, hash: u64, known: Known, work: u64) {
        let check = check(hash);
        let (first, disproof, last) = match known {
            Known::Open {
                proof,
                disproof,
                began,
            } => {
                debug_assert!(proof != 0, "a win is a mate in one or kept as a proof");
                (proof, disproof.max(1), u32::from(began))
            }
            Known::Refuted { cycle, from } => {
                debug_assert_ne!(cycle, Some(0), "table::check is never zero");
                let from = from.min(WHOLE_KEY - 1);
                match cycle {
                    None if self.whole_keys => (hash as u32, 0, from | WHOLE_KEY),
                    _ => (cycle.unwrap_or(0), 0, from),
                }
            }
            // A move's bits are never zero.
            Known::Mate(m) => (0, u32::from(m), 0),
        };
        let meta = ((work.min(WORK_MAX) as u32) << 8) | last;
        let tail = u64::from(disproof) | u64::from(meta) << 32;
        let kept = if self.shared {
            check ^ mix(tail)
        } else {
            check
        };
        let head = u64::from(kept) | u64::from(first) << 32;
        let slots = &cluster.slots;
        let mut target = 0;
        let mut best_key = (true, u32::MAX);
        for (i, slot) in slots.iter().enumerate() {
            let head = slot.head.load(Relaxed) as u32;
            let (slot_check, tail) = if self.shared {
                let tail = slot.tail.load(Relaxed);
                (head ^ mix(tail), tail)
            } else {
                (head, 0)
            };
            if slot_check == check {
                target = i;
                break;
            }
            let tail = if self.shared {
                tail
            } else {
                slot.tail.load(Relaxed)
            };
            let rank = (slot_check != 0, work_of(tail));
            if rank < best_key {
                best_key = rank;
                target = i;
            }
        }
        slots[target].head.store(head, Relaxed);
        slots[target].tail.store(tail, Relaxed);
    }

    /// Adds a thread's filter insertions to the count since the last
    /// rebuild, as threads that share the table do now and then.
    pub fn count(&self, insertions: usize) {
        add(&self.inserted, insertions, self.shared);
    }

    /// Shared: whether the filter is still read though a sample of it is a
    /// quarter set, so that it should be dropped (`drop_filter`).
    pub fn filter_is_dense(&self) -> bool {
        self.filtering() && self.filter.dense()
    }

    /// Shared: stops reading the filter, while the other threads wait.
    pub fn drop_filter(&self) {
        self.filtering.store(false, Relaxed);
    }

    /// Unmixed entries for a whole line. Each word is read just once.
    fn entries(&self, index: usize) -> impl Iterator<Item = (u64, u64)> + '_ {
        (0..self.clusters.slots()).map(move |i| match &self.clusters {
            Clusters::Full(lines) => {
                let slot = &lines[index].slots[i];
                let mut head = slot.head.load(Relaxed);
                let tail = slot.tail.load(Relaxed);
                if self.shared {
                    head ^= u64::from(mix(tail));
                }
                (head, tail)
            }
            Clusters::Compact(lines) => lines[index].entry(i, self.shared),
        })
    }

    /// The share of slots taken, from up to 65,536 clusters spread over the table.
    pub fn fill(&self) -> f64 {
        let step = (self.clusters.len() / 65_536).max(1);
        let sampled = (0..self.clusters.len()).step_by(step);
        let slots = sampled.len() * self.clusters.slots();
        let taken = sampled
            .flat_map(|i| self.entries(i))
            .filter(|&(head, _)| head as u32 != 0)
            .count();
        taken as f64 / slots as f64
    }

    /// Whether enough has been stored since the filter was last rebuilt to
    /// rebuild it: evicted positions leave their bits behind, and a dropped
    /// filter may come out sparse enough to read again.
    pub fn filter_is_stale(&self) -> bool {
        self.inserted.load(Relaxed) > self.clusters.len() * 8
    }

    /// Rebuilds the filter from the table and the positions held elsewhere,
    /// given by their checks (`check`), at most `held` of them, and reads it
    /// if it comes out sparse. A dropped filter is rebuilt only if it may: a
    /// quarter of its bits set takes about 0.29 positions a bit, and a large
    /// table holds far more. Shared, only while the other threads wait.
    /// Returns whether the filter is read.
    pub fn rebuild_filter(&self, elsewhere: impl Iterator<Item = u32>, held: usize) -> bool {
        self.inserted.store(0, Relaxed);
        let positions =
            self.fill() * (self.clusters.len() * self.clusters.slots()) as f64 + held as f64;
        if !self.filtering() && positions > 0.29 * self.filter.bits() as f64 {
            return false;
        }
        self.filter.clear();
        for index in 0..self.clusters.len() {
            for (head, _) in self.entries(index) {
                let check = head as u32;
                if check != 0 {
                    self.filter.insert(check);
                }
            }
        }
        for check in elsewhere {
            self.filter.insert(check);
        }
        let sparse = self.filter.set.load(Relaxed) * 4 <= self.filter.bits();
        self.filtering.store(sparse, Relaxed);
        sparse
    }

    /// A position's cluster, from the low half of its hash, which its check
    /// leaves: the half's share of the clusters, by a multiply and a shift.
    fn index(&self, hash: u64) -> usize {
        let low = (hash as u32).rotate_right(self.turn);
        ((u64::from(low) * self.clusters.len() as u64) >> 32) as usize
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn occupied(&self, index: usize) -> bool {
        self.entries(index).any(|(head, _)| head as u32 != 0)
    }

    /// Streams the number of slots per cluster, then occupied slots in
    /// canonical (unmixed, little-endian) form as dense cluster runs, ending
    /// with a `(0, 0)` sentinel. Shared, only while no other thread writes.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn write_entries(&self, out: &mut impl Write) -> io::Result<()> {
        out.write_all(&[self.clusters.slots() as u8])?;
        let total = self.clusters.len();
        let mut i = 0;
        while i < total {
            let start = i;
            while i < total && !self.occupied(i) {
                i += 1;
            }
            let skip = (i - start) as u64;
            if i == total {
                break;
            }
            let run_start = i;
            while i < total && self.occupied(i) {
                i += 1;
            }
            let run = (i - run_start) as u64;
            out.write_all(&skip.to_le_bytes())?;
            out.write_all(&run.to_le_bytes())?;
            for index in run_start..i {
                let mut mask = 0u8;
                let mut buf = [0u8; 1 + compact::SLOTS * 16];
                let mut pos = 1;
                for (bit, (head, tail)) in self.entries(index).enumerate() {
                    if head as u32 == 0 {
                        continue;
                    }
                    mask |= 1 << bit;
                    buf[pos..pos + 8].copy_from_slice(&head.to_le_bytes());
                    buf[pos + 8..pos + 16].copy_from_slice(&tail.to_le_bytes());
                    pos += 16;
                }
                buf[0] = mask;
                out.write_all(&buf[..pos])?;
            }
        }
        out.write_all(&0u64.to_le_bytes())?;
        out.write_all(&0u64.to_le_bytes())
    }

    /// Reads canonical dense cluster runs written by `write_entries` into a
    /// freshly allocated table (applying `mix` when `self.shared`), or skips
    /// applying them while still validating the stream when `skip_apply` is
    /// true. Leaves `filtering` false so the caller can rebuild or drop the
    /// filter once `Proofs` are also loaded.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_entries(
        &mut self,
        input: &mut impl Read,
        saved_clusters: usize,
        skip_apply: bool,
    ) -> Result<(), String> {
        if !skip_apply && saved_clusters != self.clusters.len() {
            return Err(format!(
                "table size mismatch: checkpoint has {saved_clusters} clusters, expected {}",
                self.clusters.len()
            ));
        }
        let damaged = |error: io::Error| format!("damaged checkpoint table: {error}");
        let mut width = [0];
        input.read_exact(&mut width).map_err(damaged)?;
        let width = usize::from(width[0]);
        if !matches!(width, 4 | compact::SLOTS) {
            return Err("damaged checkpoint table: invalid cluster width".into());
        }
        if !skip_apply && width > self.clusters.slots() {
            self.compact();
        }
        let mut index = 0usize;
        let mut pair = [0u8; 16];
        loop {
            input.read_exact(&mut pair).map_err(damaged)?;
            let skip = u64::from_le_bytes(pair[0..8].try_into().unwrap());
            let run = u64::from_le_bytes(pair[8..16].try_into().unwrap());
            if run == 0 {
                if skip != 0 {
                    return Err("damaged checkpoint table: invalid sentinel".into());
                }
                break;
            }
            let skip =
                usize::try_from(skip).map_err(|_| "damaged checkpoint table: skip overflow")?;
            let run = usize::try_from(run).map_err(|_| "damaged checkpoint table: run overflow")?;
            index = index
                .checked_add(skip)
                .ok_or("damaged checkpoint table: index overflow")?;
            let end = index
                .checked_add(run)
                .ok_or("damaged checkpoint table: run exceeds table")?;
            if end > saved_clusters {
                return Err("damaged checkpoint table: cluster index out of range".into());
            }
            for cluster_idx in index..end {
                let mut mask = [0u8; 1];
                input.read_exact(&mut mask).map_err(damaged)?;
                let mask = mask[0];
                if mask == 0 || mask >> width != 0 {
                    return Err("damaged checkpoint table: invalid cluster mask".into());
                }
                let mut raw = [0u8; 16];
                for bit in 0..width {
                    if mask & (1 << bit) == 0 {
                        continue;
                    }
                    input.read_exact(&mut raw).map_err(damaged)?;
                    let mut head = u64::from_le_bytes(raw[0..8].try_into().unwrap());
                    let tail = u64::from_le_bytes(raw[8..16].try_into().unwrap());
                    if head as u32 == 0 {
                        return Err("damaged checkpoint table: zero check bits".into());
                    }
                    if skip_apply {
                        continue;
                    }
                    match &self.clusters {
                        Clusters::Full(lines) => {
                            if self.shared {
                                head ^= u64::from(mix(tail));
                            }
                            let slot = &lines[cluster_idx].slots[bit];
                            slot.head.store(head, Relaxed);
                            slot.tail.store(tail, Relaxed);
                        }
                        Clusters::Compact(lines) => {
                            // A search can turn out short of memory only on resume.
                            let work = work_of(tail);
                            let rank = if width == 4 {
                                compact::rank(u64::from(work))
                            } else if work <= 127 {
                                work as u16
                            } else {
                                return Err("damaged checkpoint table: invalid rank".into());
                            };
                            let known = Known::of(head, tail);
                            if matches!(known, Known::Open { proof, disproof, .. }
                                if proof >= crate::dfpn::INFINITY || disproof >= crate::dfpn::INFINITY)
                            {
                                return Err("damaged checkpoint table: invalid open numbers".into());
                            }
                            lines[cluster_idx].store(bit, self.shared, head as u32, known, rank);
                        }
                    }
                }
            }
            index = end;
        }
        *self.inserted.get_mut() = 0;
        *self.filtering.get_mut() = false;
        Ok(())
    }
}

/// A value on cache lines of its own: 128 bytes, as processors fetch lines in
/// pairs or have lines that long, so that threads that change it often do not
/// take the lines from those that read what would sit beside it.
#[derive(Default)]
#[repr(align(128))]
pub struct Padded<T>(pub T);

impl<T> std::ops::Deref for Padded<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

/// Adds to a count: by an atomic step where threads share it, else by a
/// plain one, which costs one thread nothing.
fn add(count: &AtomicUsize, value: usize, shared: bool) {
    if shared {
        count.fetch_add(value, Relaxed);
    } else {
        count.store(count.load(Relaxed) + value, Relaxed);
    }
}

/// Asks the processor to start loading the cache line holding `item`, without
/// waiting for it: lookups of a position's children overlap their memory
/// latencies instead of paying each in turn, which matters once the tables
/// are larger than the caches and the filter no longer turns misses away.
pub fn prefetch<T>(item: &T) {
    let address = std::ptr::from_ref(item).cast::<u8>();
    #[cfg(target_arch = "aarch64")]
    // SAFETY: a prefetch is a hint that reads nothing and cannot fault.
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{address}]",
            address = in(reg) address,
            options(nostack, preserves_flags, readonly)
        );
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: as above.
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(address.cast());
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = address;
}

/// The types of the search's large tables, whose all-zero bytes are their
/// default value, which `large` sets up by writing zeros.
///
/// # Safety
///
/// All-zero bytes must be a value of the type, and its default.
pub unsafe trait Zeroed: Default {}

// SAFETY: an atomic integer has its integer's bytes, and defaults to zero.
unsafe impl Zeroed for AtomicU64 {}
// SAFETY: two atomic integers, which default to zero.
unsafe impl Zeroed for Slot {}
// SAFETY: four slots.
unsafe impl Zeroed for Cluster {}

/// `count` default values for one of the search's large tables, unless the
/// memory cannot be had, as a browser may refuse it. On Linux their pages are
/// first asked to be huge, as Stockfish asks for its hash: with small pages a
/// table of a gigabyte misses the processor's address translations on almost
/// every lookup, and Linux gives transparent huge pages by default only to
/// memory that asks for them. Where the kernel declines, the pages are the
/// usual ones.
pub fn large<T: Zeroed>(count: usize) -> Result<Vec<T>, TryReserveError> {
    let mut values = Vec::<T>::new();
    values.try_reserve_exact(count)?;
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    advise_huge_pages(values.as_mut_ptr().cast(), count * size_of::<T>());
    // SAFETY: the memory for `count` values is reserved, and zeros are the
    // default value of `T`.
    unsafe {
        values.as_mut_ptr().write_bytes(0, count);
        values.set_len(count);
    }
    Ok(values)
}

/// Sets every value back to its default, zero.
pub fn zero<T: Zeroed>(values: &mut [T]) {
    // SAFETY: zeros are the default value of `T`.
    unsafe { values.as_mut_ptr().write_bytes(0, values.len()) }
}

/// Asks Linux to back the whole huge pages inside these bytes with huge
/// pages, before anything is written to them.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
fn advise_huge_pages(start: *mut u8, length: usize) {
    use std::ffi::{c_int, c_void};
    unsafe extern "C" {
        fn madvise(address: *mut c_void, length: usize, advice: c_int) -> c_int;
    }
    /// Linux's value on x86-64 and aarch64.
    const MADV_HUGEPAGE: c_int = 14;
    const HUGE: usize = 2 << 20;
    let first = start.addr().next_multiple_of(HUGE);
    let end = (start.addr() + length) / HUGE * HUGE;
    if end > first {
        // SAFETY: the range lies inside the allocation, and the advice
        // changes how its pages are backed, never what they hold. A kernel
        // without transparent huge pages refuses it, which changes nothing.
        unsafe {
            madvise(
                start.wrapping_add(first - start.addr()).cast(),
                end - first,
                MADV_HUGEPAGE,
            )
        };
    }
}

/// The words of the filter that `Filter::dense` reads: 4,096 bits, whose
/// share set is off the whole filter's by some 0.7 points at a quarter.
const SAMPLE: usize = 64;

/// A one-hash Bloom filter over check bits: a clear bit means a position is
/// held nowhere, which a bit in the cache tells sooner than the table.
struct Filter {
    words: Vec<AtomicU64>,
    mask: u32,
    /// The bits set.
    set: AtomicUsize,
}

impl Filter {
    fn new(bits: usize) -> Result<Filter, TryReserveError> {
        Ok(Filter {
            words: large(bits / 64)?,
            mask: (bits - 1) as u32,
            set: AtomicUsize::new(0),
        })
    }

    fn bits(&self) -> usize {
        self.words.len() * 64
    }

    /// Sets a position's bit, and counts it if it is new.
    fn insert(&self, check: u32) {
        let (word, mask) = self.bit(check);
        let old = word.load(Relaxed);
        word.store(old | mask, Relaxed);
        if old & mask == 0 {
            self.set.store(self.set.load(Relaxed) + 1, Relaxed);
        }
    }

    /// `insert` for threads that share the filter, which counts nothing: by an
    /// atomic step, so that two threads setting bits of one word keep both,
    /// and only for a clear bit, as the step takes the word's line from the
    /// other threads' caches.
    fn insert_shared(&self, check: u32) {
        let (word, mask) = self.bit(check);
        if word.load(Relaxed) & mask == 0 {
            word.fetch_or(mask, Relaxed);
        }
    }

    /// Whether a quarter of the bits are set, as far as `SAMPLE` words spread
    /// over the filter tell: positions' check bits fall anywhere alike.
    fn dense(&self) -> bool {
        let step = (self.words.len() / SAMPLE).max(1);
        let (set, words) = self
            .words
            .iter()
            .step_by(step)
            .fold((0, 0), |(set, words), word| {
                (set + word.load(Relaxed).count_ones() as usize, words + 1)
            });
        set * 4 > words * 64
    }

    /// A position's word and its bit in it.
    fn bit(&self, check: u32) -> (&AtomicU64, u64) {
        let bit = check & self.mask;
        (&self.words[(bit >> 6) as usize], 1 << (bit & 63))
    }

    fn prefetch(&self, check: u32) {
        prefetch(&self.words[((check & self.mask) >> 6) as usize]);
    }

    fn contains(&self, check: u32) -> bool {
        let bit = check & self.mask;
        self.words[(bit >> 6) as usize].load(Relaxed) & (1 << (bit & 63)) != 0
    }

    fn clear(&self) {
        for word in &self.words {
            word.store(0, Relaxed);
        }
        self.set.store(0, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::{BOUNDS, Clusters, Known, Table, bound, bounded, check};

    /// A hash whose check bits, and so whose filter bit, are `check`.
    fn hash(check: u64) -> u64 {
        check << 32 | 0x5bd1
    }

    /// A table of so many clusters, for threads to share or not, compact or
    /// not.
    fn made(clusters: usize, shared: bool, compact: bool) -> Table {
        let mut table = Table::with_clusters(clusters, shared).unwrap();
        if compact {
            table.compact();
        }
        table
    }

    /// The `i`th of hashes whose filter bits are spread as positions' are,
    /// each of the first 2^19 a bit of its own in a filter of 2^20, never
    /// 2^19's.
    fn spread(i: u64) -> u64 {
        hash(u64::from((i as u32).wrapping_mul(0x9e37_79b9)))
    }

    /// An open entry comes back with the byte its search gave it, whatever the
    /// work beside it, and a refutation's counter is not taken for one.
    #[test]
    fn an_open_entry_keeps_how_it_began() {
        for shared in [false, true] {
            let table = Table::new(1, shared).unwrap();
            for (check, began, work) in [(1, 0, 5), (2, 255, 1), (3, 129, u64::MAX)] {
                let known = Known::Open {
                    proof: 3,
                    disproof: 9,
                    began,
                };
                table.put(hash(check), known, work, false);
                let found = table.get(hash(check), false);
                assert!(
                    matches!(found, Some(Known::Open { proof: 3, disproof: 9, began: kept }) if kept == began),
                    "{found:?}"
                );
            }
        }
    }

    /// The compact lines are where the clusters were, as a browser has no
    /// memory for both.
    #[test]
    fn compact_lines_take_the_clusters_place() {
        let place = |table: &Table| match &table.clusters {
            Clusters::Full(lines) => (lines.as_ptr().cast::<u8>(), lines.len()),
            Clusters::Compact(lines) => (lines.as_ptr().cast::<u8>(), lines.len()),
        };
        let mut table = made(1000, true, false);
        let before = place(&table);
        table.compact();
        assert!(matches!(table.clusters, Clusters::Compact(_)));
        assert_eq!(place(&table), before);
    }

    /// A refutation that keeps its whole key counts for no other position with
    /// the same cluster and check, whether asked for by its key or by `others`.
    #[test]
    fn a_whole_key_tells_every_position_apart() {
        for shared in [false, true] {
            let mut table = made(64, shared, false);
            let position = 0x0123_4567_89ab_cdef;
            let foreign = position ^ 1 << 31;
            let key = bounded(position, 5);
            assert_eq!(check(key), check(bounded(foreign, 5)));
            assert_eq!(table.index(key), table.index(bounded(foreign, 5)));
            for whole in [false, true] {
                // One that relies on an ancestor keeps that instead.
                for cycle in [Some(17), None] {
                    table.put(key, Known::Refuted { cycle, from: 60 }, 1, false);
                    match table.get(key, false) {
                        Some(Known::Refuted { cycle: kept, from }) => {
                            assert_eq!((kept, from), (cycle, 60));
                        }
                        found => panic!("{found:?}"),
                    }
                }
                assert_eq!(table.others(position, 6).count(), 1);
                let found = [
                    table.get(bounded(foreign, 5), false).is_some(),
                    table.others(foreign, 6).count() == 1,
                ];
                assert_eq!(found, [!whole; 2]);
                table.keep_whole_keys();
            }
        }
    }

    /// A position's entries for the numbers of moves left that share a
    /// cluster are each found by their own key and by `others`, which finds
    /// neither the number asked for, nor those of another cluster, nor
    /// another position's.
    #[test]
    fn neighbouring_bounds_share_a_cluster() {
        for (shared, compact) in [(false, false), (true, false), (false, true), (true, true)] {
            let table = made(Table::clusters_for(1), shared, compact);
            let position = 0x0123_4567_89ab_cdef;
            let known = |left| Known::Open {
                proof: left + 1,
                disproof: 7,
                began: 0,
            };
            let first = 3 * BOUNDS;
            for left in first..first + BOUNDS {
                let key = bounded(position, left);
                assert_eq!(table.index(key), table.index(bounded(position, first)));
                table.put(key, known(left), 1, false);
            }
            for left in first..first + BOUNDS {
                let found = table.get(bounded(position, left), false);
                assert!(matches!(found, Some(Known::Open { proof, .. }) if proof == left + 1));
                let mut others: Vec<_> = table
                    .others(position, left)
                    .map(|(other, known)| match known {
                        Known::Open { proof, .. } => (other, proof),
                        _ => panic!("{known:?}"),
                    })
                    .collect();
                others.sort_unstable();
                let expected: Vec<_> = (first..first + BOUNDS)
                    .filter(|&other| other != left)
                    .map(|other| (other, other + 1))
                    .collect();
                assert_eq!(others, expected);
            }
            assert_eq!(table.others(position, first - 1).count(), 0);
            assert_eq!(table.others(position, first + BOUNDS).count(), 0);
            // Another position of the same cluster.
            assert_eq!(table.others(position ^ 1 << 40, first).count(), 0);
        }
    }

    /// No position has the same check and cluster at two numbers of moves left,
    /// in the smallest table or in larger ones: a refutation within the one
    /// would pass for a refutation within the other.
    #[test]
    fn distant_bounds_never_share_a_cluster() {
        for megabytes in [0, 1, 3] {
            let table = Table::new(megabytes, false).unwrap();
            for left in 0..1024 {
                for other in (left + 1..1024).filter(|&other| bound(other) == bound(left)) {
                    // Where the size is no power of two, the nearest clusters
                    // that any position has at the two numbers.
                    let apart = (bounded(0, left) ^ bounded(0, other)) as u32;
                    let nearest = apart ^ 1 << apart.ilog2();
                    let position = bounded(u64::from(nearest), left);
                    let [one, two] = [left, other].map(|left| bounded(position, left));
                    assert_eq!((check(one), one as u32), (check(two), nearest));
                    assert_ne!(
                        table.index(one),
                        table.index(two),
                        "{left} and {other} in {megabytes} MB"
                    );
                }
            }
        }
    }

    /// The filter turns away positions while it is sparse, and is dropped
    /// once a quarter of its bits are set; held positions are found either
    /// way.
    #[test]
    fn drops_a_filled_filter() {
        // One megabyte: 16,384 clusters, so the filter's least 2^20 bits.
        let table = Table::new(1, false).unwrap();
        let held = hash(3);
        let mut filtering = table.put(
            held,
            Known::Open {
                proof: 2,
                disproof: 7,
                began: 0,
            },
            1,
            true,
        );
        let absent = hash(1 << 19);
        assert!(filtering && table.may_hold(held, filtering) && !table.may_hold(absent, filtering));
        // With the held position's, a quarter of the 2^20 bits: still read.
        for check in 4..(1 << 18) + 3 {
            filtering = table.note(hash(check), filtering);
        }
        assert!(filtering && table.filtering() && !table.may_hold(absent, filtering));
        // One bit more drops it.
        filtering = table.note(hash((1 << 18) + 3), filtering);
        assert!(!filtering && !table.filtering() && table.may_hold(absent, filtering));
        assert!(matches!(
            table.get(held, filtering),
            Some(Known::Open {
                proof: 2,
                disproof: 7,
                began: 0,
            })
        ));
        assert!(table.get(absent, filtering).is_none());
    }

    /// Shared, the filter is dense once a sample of it is a quarter set: not
    /// at a fifth, at a third. Dropped, it holds back no position.
    #[test]
    fn drops_a_shared_filter_by_a_sample() {
        let table = Table::new(1, true).unwrap();
        let held = hash(3);
        table.put(
            held,
            Known::Open {
                proof: 2,
                disproof: 7,
                began: 0,
            },
            1,
            true,
        );
        let absent = hash(1 << 19);
        for i in 0..(1 << 20) / 5 {
            assert!(table.note(spread(i), true));
        }
        assert!(!table.filter_is_dense() && !table.may_hold(absent, true));
        for i in (1 << 20) / 5..(1 << 20) / 3 {
            table.note(spread(i), true);
        }
        assert!(table.filtering() && table.filter_is_dense());
        table.drop_filter();
        assert!(!table.filtering() && !table.filter_is_dense() && table.may_hold(absent, false));
        assert!(matches!(
            table.get(held, false),
            Some(Known::Open {
                proof: 2,
                disproof: 7,
                began: 0,
            })
        ));
    }

    /// A table of any size spreads positions over its clusters evenly, by the
    /// low half of their hash, and tells apart those in one cluster by the
    /// high half; at a power of two, the lowest bits pick the cluster.
    #[test]
    fn takes_any_size() {
        // Three megabytes: 49,152 clusters, not a power of two.
        let table = Table::new(3, false).unwrap();
        let clusters = table.clusters.len();
        assert_eq!(clusters, 49_152);
        let mut held = vec![0; clusters];
        for i in 0..clusters as u64 * 4 {
            let low = (2 * i + 1) * (1 << 31) / (clusters as u64 * 4);
            held[table.index(i << 32 | low)] += 1;
        }
        assert!(held.iter().all(|&positions| positions == 4));
        let last = |check: u64| check << 32 | 0xffff_ffff;
        assert_eq!(table.index(last(1)), clusters - 1);
        for check in 1..=4 {
            let proof = check as u32;
            table.put(
                last(check),
                Known::Open {
                    proof,
                    disproof: 1,
                    began: 0,
                },
                1,
                true,
            );
        }
        for check in 1..=4 {
            let known = table.get(last(check), true);
            assert!(matches!(known, Some(Known::Open { proof, .. }) if u64::from(proof) == check));
        }
        assert!(table.get(last(5), true).is_none());
        // One megabyte: 16,384 clusters, which the lowest 14 bits pick.
        let table = Table::new(1, false).unwrap();
        let mut hash = 0x1234_5678_9abc_def0_u64;
        for _ in 0..10_000 {
            assert_eq!(table.index(hash), hash as usize & 0x3fff);
            hash = hash.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
        }
    }

    /// A dropped filter is rebuilt and read again when the positions held
    /// would set at most a quarter of its bits, and stays dropped otherwise.
    #[test]
    fn a_rebuild_takes_back_a_sparse_filter() {
        for shared in [false, true] {
            let table = Table::new(1, shared).unwrap();
            let held = hash(3);
            let mut filtering = table.put(
                held,
                Known::Open {
                    proof: 2,
                    disproof: 7,
                    began: 0,
                },
                1,
                true,
            );
            // A third of the bits: the filter is dropped, shared once found
            // dense.
            for i in 0..(1 << 20) / 3 {
                filtering = table.note(spread(i), filtering);
            }
            if table.filter_is_dense() {
                table.drop_filter();
            }
            assert!(!table.filtering());
            // Held elsewhere: too many for a quarter of the bits.
            let many = 0.3 * f64::from(1 << 20);
            assert!(!table.rebuild_filter(std::iter::empty(), many as usize));
            assert!(!table.filtering());
            // Few: the filter holds the table's position and the one elsewhere.
            let elsewhere = hash(5);
            assert!(
                table.rebuild_filter(std::iter::once(check(elsewhere)), 1) && table.filtering()
            );
            assert!(table.may_hold(held, true) && table.may_hold(elsewhere, true));
            assert!(!table.may_hold(hash(1 << 19), true) && !table.may_hold(hash(4), true));
        }
    }

    /// Shared, every kind of entry comes back as stored, a slot written over
    /// by another position's entry is a miss for the first, and an entry read
    /// half from one write and half from another is a miss too.
    #[test]
    fn shared_entries_come_back_whole() {
        let table = Table::new(1, true).unwrap();
        let (open, refuted, mate) = (hash(7), hash(8), hash(9));
        table.put(
            open,
            Known::Open {
                proof: 5,
                disproof: 11,
                began: 0,
            },
            300,
            true,
        );
        table.put(
            refuted,
            Known::Refuted {
                cycle: Some(42),
                from: 17,
            },
            2,
            true,
        );
        table.put(mate, Known::Mate(0x1234), 1, true);
        assert!(matches!(
            table.get(open, true),
            Some(Known::Open {
                proof: 5,
                disproof: 11,
                began: 0,
            })
        ));
        assert!(matches!(
            table.get(refuted, true),
            Some(Known::Refuted {
                cycle: Some(42),
                from: 17
            })
        ));
        assert!(matches!(table.get(mate, true), Some(Known::Mate(0x1234))));
        // The open entry's slot, its first word from another write.
        let super::Clusters::Full(lines) = &table.clusters else {
            unreachable!()
        };
        let slot = &lines[table.index(open)].slots[0];
        let tail = slot.tail.load(std::sync::atomic::Ordering::Relaxed);
        slot.tail
            .store(tail ^ (1 << 33), std::sync::atomic::Ordering::Relaxed);
        assert!(table.get(open, true).is_none());
        assert!(table.get(refuted, true).is_some() && table.get(mate, true).is_some());
    }

    /// Threads storing and reading at once lose no filter bit and read no
    /// entry but whole ones: every entry found is one some thread stored for
    /// that position.
    #[test]
    fn threads_share_a_table() {
        for compact in [false, true] {
            let table = made(Table::clusters_for(1), true, compact);
            share_table(&table);
        }
    }

    fn share_table(table: &Table) {
        let (threads, each) = (4u64, 50_000u64);
        // Keep all four values for each check exact, even in a compact
        // line. With fewer checks, use fewer clusters to force replacement.
        let (positions, shift) = match table.clusters {
            super::Clusters::Full(_) => (4096, 52),
            super::Clusters::Compact(_) => (1023, 58),
        };
        // A few positions, so that threads meet in their slots, with check
        // bits spread as a hash's are; each entry's numbers tell its position.
        let position = |p: u64| u64::from(((2 * p + 1) as u32).wrapping_mul(0x9e37_79b9)) << 32;
        std::thread::scope(|scope| {
            for thread in 0..threads {
                scope.spawn(move || {
                    let mut x = 0x9e37_79b9_7f4a_7c15_u64 ^ thread;
                    for i in 0..each * 4 {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        let p = x % positions;
                        let proof = (p as u32 + 1) * 4 + (i % 4) as u32;
                        let entry = Known::Open {
                            proof,
                            disproof: proof,
                            began: (i % 4) as u8,
                        };
                        table.put(position(p) | x >> shift, entry, i, true);
                        if i % 4 == 0 {
                            table.note(hash(4096 + thread * each + i / 4), true);
                        }
                        let p = (x >> 20) % positions;
                        if let Some(known) = table.get(position(p) | x >> shift, true) {
                            let Known::Open {
                                proof,
                                disproof,
                                began,
                            } = known
                            else {
                                panic!("only open entries were stored");
                            };
                            assert_eq!((proof, u64::from(proof / 4 - 1)), (disproof, p));
                            assert_eq!(u32::from(began), proof % 4);
                        }
                    }
                });
            }
        });
        // Under a quarter of the filter's bits: it is still read, and holds
        // every noted position.
        assert!(table.filtering() && !table.filter_is_dense());
        for position in 4096..4096 + threads * each {
            assert!(table.may_hold(hash(position), true));
        }
    }

    #[test]
    fn compact_checkpoints_keep_every_slot_and_rank() {
        for shared in [false, true] {
            let src = made(1, shared, true);
            let open = Known::Open {
                proof: 32769,
                disproof: crate::dfpn::INFINITY - 1,
                began: 255,
            };
            let cycle = Known::Refuted {
                cycle: Some(u32::MAX),
                from: 99,
            };
            for (i, entry) in [
                open,
                cycle,
                Known::Mate(501),
                Known::Refuted {
                    cycle: None,
                    from: 1,
                },
                open,
                open,
            ]
            .into_iter()
            .enumerate()
            {
                src.put(hash(i as u64 + 1), entry, (i + 1) as u64, false);
            }
            src.put(hash(7), open, 7, false);
            let mut bytes = Vec::new();
            src.write_entries(&mut bytes).unwrap();
            // A table that isn't compact yet becomes so.
            let mut dst = made(1, !shared, shared);
            dst.read_entries(&mut &bytes[..], 1, false).unwrap();
            let filtering = dst.rebuild_filter(std::iter::empty(), 0);
            assert!(filtering && dst.get(hash(1), filtering).is_none());
            assert!(matches!(
                dst.get(hash(2), filtering),
                Some(Known::Refuted {
                    cycle: Some(u32::MAX),
                    from: 99
                })
            ));
            assert!(matches!(
                dst.get(hash(3), filtering),
                Some(Known::Mate(501))
            ));
            assert!(matches!(
                dst.get(hash(4), filtering),
                Some(Known::Refuted {
                    cycle: None,
                    from: 1
                })
            ));
            for i in 5..=7 {
                assert!(matches!(dst.get(hash(i), filtering),
                        Some(Known::Open { proof: 32784, disproof, began: 255 })
                        if disproof == crate::dfpn::INFINITY - 1));
            }
            assert!(src.entries(0).eq(dst.entries(0)));
            dst.clear();
            assert_eq!(dst.fill(), 0.);
        }
    }

    /// A larger proof allocation on resume can turn every four-slot
    /// cluster into a six-slot one. All entries still have their place.
    #[test]
    fn a_wide_checkpoint_can_resume_compact() {
        for shared in [false, true] {
            let src = Table::with_clusters(13, shared).unwrap();
            for i in 1..=52 {
                let hash = hash(i) + (i - 1) * (1 << 32) / 52;
                src.put(hash, Known::Mate(i as u16), i * 100, true);
            }
            assert_eq!(src.fill(), 1.);
            let mut bytes = Vec::new();
            src.write_entries(&mut bytes).unwrap();
            let mut dst = made(13, !shared, true);
            dst.read_entries(&mut &bytes[..], 13, false).unwrap();
            let filtering = dst.rebuild_filter(std::iter::empty(), 0);
            assert_eq!(dst.fill(), 4. / 6.);
            for i in 1..=52 {
                let hash = hash(i) + (i - 1) * (1 << 32) / 52;
                assert!(
                    matches!(dst.get(hash, filtering), Some(Known::Mate(m)) if u64::from(m) == i)
                );
                assert_eq!(
                    dst.work(hash, filtering),
                    u64::from(super::compact::rank(i * 100))
                );
            }
        }
    }

    /// Entries stream out in canonical form and reload identically across both
    /// single-threaded and shared tables, preserving open numbers, refutations
    /// and mate hints.
    #[test]
    fn round_trips_entries_across_shared_modes() {
        let entries = [
            (
                hash(7) | 0x0001_2345,
                Known::Open {
                    proof: 13,
                    disproof: 29,
                    began: 0,
                },
                500,
            ),
            (
                hash(8) | 0x0001_2345,
                Known::Refuted {
                    cycle: Some(42),
                    from: 17,
                },
                9,
            ),
            (
                hash(9) | 0x0001_2345,
                Known::Refuted {
                    cycle: None,
                    from: 0,
                },
                0,
            ),
            (hash(10) | 0x0001_2345, Known::Mate(0x1234), 1),
            (
                hash(11) | 0xdead_beef,
                Known::Open {
                    proof: 1,
                    disproof: 999,
                    began: 0,
                },
                123_456,
            ),
        ];
        for saved_shared in [false, true] {
            let src = Table::new(1, saved_shared).unwrap();
            for &(h, known, work) in &entries {
                src.put(h, known, work, true);
            }
            let mut bytes = Vec::new();
            src.write_entries(&mut bytes).unwrap();
            for loaded_shared in [false, true] {
                let mut dst = Table::with_clusters(src.clusters_len(), loaded_shared).unwrap();
                dst.read_entries(&mut &bytes[..], src.clusters_len(), false)
                    .unwrap();
                let filtering = dst.rebuild_filter(std::iter::empty(), 0);
                assert!(filtering);
                for &(h, expected, _) in &entries {
                    let got = dst.get(h, filtering);
                    match (got, expected) {
                        (
                            Some(Known::Open {
                                proof: p1,
                                disproof: d1,
                                began: 0,
                            }),
                            Known::Open {
                                proof: p2,
                                disproof: d2,
                                began: 0,
                            },
                        ) => assert_eq!((p1, d1), (p2, d2)),
                        (
                            Some(Known::Refuted {
                                cycle: c1,
                                from: f1,
                            }),
                            Known::Refuted {
                                cycle: c2,
                                from: f2,
                            },
                        ) => assert_eq!((c1, f1), (c2, f2)),
                        (Some(Known::Mate(m1)), Known::Mate(m2)) => assert_eq!(m1, m2),
                        other => panic!("mismatch for {saved_shared}->{loaded_shared}: {other:?}"),
                    }
                }
                assert!(dst.get(hash(999), filtering).is_none());
            }
        }
    }
}
