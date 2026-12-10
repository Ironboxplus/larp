//! The direct feed's writer. An announcement does not write the card
//! buffer itself: it marks the heap's 256-byte blocks it covers dirty, one
//! atomic OR a 64-block word, on the announcing thread. A feeder thread
//! writes marked blocks from title memory into the mapped card buffer,
//! whole, and each host submission writes what is still marked before its
//! lists go ([`Feeder::flush`]), so the title's threads never wait on the
//! PCIe bus or on each other.
//!
//! The words are split into [`PARTS`] contiguous partitions (`part_range`),
//! each written by one thread at a time under its lock. A block's bit is
//! cleared before its bytes are read, so an announcement after that marks
//! it again, and the partition's next writer, which comes after this one,
//! reads the newer bytes: the newest read of a block lands last.
//!
//! `pending` is incremented BEFORE `dirty[w].fetch_or(mask, SeqCst)` and
//! decremented back when `dirty[w]` was already non-zero. That guarantees
//! `pending` never dips below zero and is strictly positive whenever any
//! dirty word is non-zero, making [`Feeder::flush`]'s fast-path check
//! linearizable.
//!
//! The card's own ranges are cut out when blocks are written, under their
//! read lock ([`super::CARDS_OWN`]), as the copies cut them under the
//! feed's lock: a flip that makes a range the card's waits for bytes already
//! cut for it.
use super::*;

/// Bytes a dirty bit covers: 256.
const SHIFT: u32 = 8;
/// Partitions of the words, one writer each at a time.
const PARTS: usize = 8;
/// Parallel feeder workers draining disjoint partition subsets (`p % WORKERS`).
/// Two threads overlap PCIe write-combined bursts without saturating CPU cores.
const WORKERS: usize = 2;

pub(super) struct Feeder {
    /// The heap's range in title memory, and the mapping's address of its
    /// first byte.
    hs: usize,
    he: usize,
    base: usize,
    /// The card's own ranges ([`super::CARDS_OWN`]; a test passes its own).
    cards: &'static std::sync::RwLock<Vec<(usize, usize)>>,
    dirty: Box<[AtomicU64]>,
    locks: [Mutex<()>; PARTS],
    /// Per-worker count of dirty words currently non-zero (plus any in-flight
    /// `mark` probes before their rollback); guaranteed `>= 0` and `> 0`
    /// whenever any dirty word in worker `i`'s partitions is non-zero.
    pending: [std::sync::atomic::AtomicIsize; WORKERS],
    sleeping: [AtomicBool; WORKERS],
    threads: [OnceLock<std::thread::Thread>; WORKERS],
}

static FEEDER: OnceLock<Feeder> = OnceLock::new();

pub(super) fn get() -> Option<&'static Feeder> {
    FEEDER.get()
}

/// The feeder over the heap `[hs, he)` mapped at `base`, made before the
/// direct feed is published ([`fill`] stores [`DIRECT`] after this),
/// so every announcement the direct feed takes marks. Its worker threads, when
/// they can be made; without them each submission writes all that is marked.
pub(super) fn start(hs: usize, he: usize, base: usize) {
    if FEEDER.set(Feeder::new(hs, he, base, &CARDS_OWN)).is_err() {
        return;
    }
    for worker in 0..WORKERS {
        let spawned = std::thread::Builder::new()
            .name(format!("larp-heapfeeder-{worker}"))
            .spawn(move || {
                if let Some(f) = FEEDER.get() {
                    let _ = f.threads[worker].set(std::thread::current());
                    f.run_worker(worker);
                }
            });
        if spawned.is_err() {
            tracing::warn!(worker, "the fed graphics heap: a feeder thread could not be made; submissions write the announced blocks");
        }
    }
}

/// Contiguous word range owned by partition `p` out of `PARTS` partitions.
#[inline]
fn part_range(p: usize, total: usize) -> std::ops::Range<usize> {
    let start = p * total / PARTS;
    let end = (p + 1) * total / PARTS;
    start..end
}

/// Partition index owning dirty word `w` out of `total` words (exact inverse
/// of [`part_range`]). Contiguous partitioning keeps sequential game buffer
/// writes inside one partition/worker instead of striding across cache lines.
#[inline]
fn part_of(w: usize, total: usize) -> usize {
    ((w + 1) * PARTS - 1) / total.max(1)
}

impl Feeder {
    fn new(hs: usize, he: usize, base: usize, cards: &'static std::sync::RwLock<Vec<(usize, usize)>>) -> Feeder {
        Feeder {
            hs,
            he,
            base,
            cards,
            dirty: (0..(he - hs).div_ceil(1 << SHIFT).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            locks: [const { Mutex::new(()) }; PARTS],
            pending: [const { std::sync::atomic::AtomicIsize::new(0) }; WORKERS],
            sleeping: [const { AtomicBool::new(false) }; WORKERS],
            threads: [const { OnceLock::new() }; WORKERS],
        }
    }

    /// The announcement: title bytes `[from, to)`, inside the heap, changed.
    pub(super) fn mark(&self, from: usize, to: usize) {
        let total = self.dirty.len();
        let (mut blk, last) = ((from - self.hs) >> SHIFT, (to - 1 - self.hs) >> SHIFT);
        while blk <= last {
            let w = blk / 64;
            let worker = part_of(w, total) % WORKERS;
            let lo = blk % 64;
            let hi = (last - w * 64).min(63);
            let n = hi - lo + 1;
            let mask = if n == 64 { !0 } else { ((1u64 << n) - 1) << lo };
            // Pre-increment `pending[worker]` before publishing the dirty bits so a
            // concurrent claim can never drive `pending` negative or mask
            // another dirty word from `flush()`.
            self.pending[worker].fetch_add(1, Ordering::SeqCst);
            // Always the read-modify-write, never a load first: the title's
            // stores before it must be visible to whoever clears the bit
            // and reads them (a load would let them sit in the store buffer).
            if self.dirty[w].fetch_or(mask, Ordering::SeqCst) == 0 {
                if self.sleeping[worker].swap(false, Ordering::SeqCst) {
                    if let Some(t) = self.threads[worker].get() {
                        t.unpark();
                    }
                }
            } else {
                self.pending[worker].fetch_sub(1, Ordering::SeqCst);
            }
            blk = w * 64 + hi + 1;
        }
    }

    /// Partition `p`'s marked blocks written; its lock held by the caller.
    /// Coalesces consecutive dirty runs across word boundaries, acquires
    /// `self.cards` at most once, streams with non-temporal WC stores, and
    /// issues a single `store_fence()` before releasing the partition lock.
    fn pass_locked(&self, p: usize) -> bool {
        let worker = p % WORKERS;
        let range = part_range(p, self.dirty.len());
        let mut own: Option<std::sync::RwLockReadGuard<'_, Vec<(usize, usize)>>> = None;
        let mut pending_span: Option<(usize, usize)> = None;
        let (mut wrote_total, mut cut_total, mut words_written) = (0u64, 0u64, 0u64);

        let emit_span = |a: usize,
                         b: usize,
                         own_slice: &[(usize, usize)],
                         wrote_total: &mut u64,
                         cut_total: &mut u64| {
            let mut kept = 0usize;
            for (x, y) in outside(a, b, own_slice) {
                let dst = (self.base + (x - self.hs)) as *mut u8;
                // Tests: read, wait a little, then write, to widen the window
                // in which an older read could land after a newer one.
                #[cfg(test)]
                {
                    let mut read = vec![0u8; y - x];
                    take(x, read.as_mut_ptr(), y - x);
                    if ((a >> SHIFT) ^ x) & 3 == 0 {
                        for _ in 0..2000 {
                            std::hint::spin_loop();
                        }
                        std::thread::yield_now();
                    }
                    // SAFETY: `[x, y)` lies in the heap the test's card buffer holds.
                    unsafe { std::ptr::copy_nonoverlapping(read.as_ptr(), dst, y - x) };
                }
                #[cfg(not(test))]
                take_wc(x, dst, y - x);
                kept += y - x;
            }
            *wrote_total += kept as u64;
            *cut_total += (b - a - kept) as u64;
        };

        for w in range {
            if self.dirty[w].load(Ordering::Relaxed) == 0 {
                if let Some((pa, pb)) = pending_span.take() {
                    if let Some(ref guard) = own {
                        emit_span(pa, pb, guard, &mut wrote_total, &mut cut_total);
                    }
                }
                continue;
            }
            let mut bits = self.dirty[w].swap(0, Ordering::SeqCst);
            if bits == 0 {
                if let Some((pa, pb)) = pending_span.take() {
                    if let Some(ref guard) = own {
                        emit_span(pa, pb, guard, &mut wrote_total, &mut cut_total);
                    }
                }
                continue;
            }
            self.pending[worker].fetch_sub(1, Ordering::SeqCst);
            words_written += 1;
            let guard = own.get_or_insert_with(|| self.cards.read().unwrap_or_else(|e| e.into_inner()));
            while bits != 0 {
                let lo = bits.trailing_zeros() as usize;
                let run = (bits >> lo).trailing_ones() as usize;
                bits &= if run == 64 { 0 } else { !(((1u64 << run) - 1) << lo) };
                let a = (self.hs + ((w * 64 + lo) << SHIFT)).min(self.he);
                let b = (self.hs + ((w * 64 + lo + run) << SHIFT)).min(self.he);
                if a >= b {
                    continue;
                }
                match pending_span {
                    Some((pa, pb)) if pb == a => pending_span = Some((pa, b)),
                    Some((pa, pb)) => {
                        emit_span(pa, pb, guard, &mut wrote_total, &mut cut_total);
                        pending_span = Some((a, b));
                    }
                    None => pending_span = Some((a, b)),
                }
            }
        }
        if let Some((pa, pb)) = pending_span.take() {
            if let Some(ref guard) = own {
                emit_span(pa, pb, guard, &mut wrote_total, &mut cut_total);
            }
        }
        if words_written == 0 {
            return false;
        }
        if wrote_total > 0 {
            store_fence();
        }
        drop(own);
        DIRECT_BYTES.fetch_add(wrote_total, Ordering::Relaxed);
        count(WRITTEN, words_written);
        count(WRITTEN + 1, wrote_total);
        if cut_total > 0 {
            count(REFUSED, 1);
            count(REFUSED + 1, cut_total);
        }
        true
    }

    fn sweep_worker(&self, worker: usize) -> bool {
        let mut any = false;
        let mut p = worker;
        while p < PARTS {
            let _held = self.locks[p].lock().unwrap_or_else(|e| e.into_inner());
            any |= self.pass_locked(p);
            p += WORKERS;
        }
        any
    }

    fn sweep(&self) -> bool {
        let mut any = false;
        for (p, lock) in self.locks.iter().enumerate() {
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            any |= self.pass_locked(p);
        }
        any
    }

    fn run_worker(&self, worker: usize) {
        loop {
            if self.pending[worker].load(Ordering::SeqCst) > 0 {
                let busy = std::time::Instant::now();
                self.sweep_worker(worker);
                count(FEEDER_NS, busy.elapsed().as_nanos() as u64);
                continue;
            }
            self.sleeping[worker].store(true, Ordering::SeqCst);
            if self.pending[worker].load(Ordering::SeqCst) > 0 {
                self.sleeping[worker].store(false, Ordering::SeqCst);
                continue;
            }
            std::thread::park_timeout(std::time::Duration::from_millis(5));
            self.sleeping[worker].store(false, Ordering::SeqCst);
        }
    }

    /// Ahead of a host submission's lists: back once every block marked
    /// before it is in the card buffer. What is still marked it writes
    /// itself, partition by partition beside the feeders; with nothing marked
    /// it only waits for writes under way (each partition's lock taken once).
    pub(super) fn flush(&self) {
        let waited = std::time::Instant::now();
        let has_backlog = self.pending.iter().any(|p| p.load(Ordering::SeqCst) > 0);
        count(FLUSHES, 1);
        if !has_backlog {
            for lock in &self.locks {
                drop(lock.lock().unwrap_or_else(|e| e.into_inner()));
            }
        } else {
            count(FLUSHES + 1, 1);
            // A single full sweep acquires every partition lock once and drains
            // every dirty word marked before `flush()` began (either flushed
            // directly here or already claimed and fenced by a feeder thread
            // before this sweep acquired that partition's lock), without
            // livelocking against concurrent next-frame announcements.
            self.sweep();
        }
        count(FLUSH_NS, waited.elapsed().as_nanos() as u64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU8;

    /// The card's own ranges for one test: its own lock, kept for the run.
    fn cards(ranges: Vec<(usize, usize)>) -> &'static std::sync::RwLock<Vec<(usize, usize)>> {
        Box::leak(Box::new(std::sync::RwLock::new(ranges)))
    }

    fn atomics(len: usize, value: impl Fn(usize) -> u8) -> Vec<AtomicU8> {
        (0..len).map(|i| AtomicU8::new(value(i))).collect()
    }

    /// Writers race over overlapping ranges of title memory, announcing what
    /// they wrote, beside two threads sweeping as the feeder does; after each
    /// flush the card buffer equals title memory everywhere: the newest bytes
    /// always land, never an older read after them.
    #[test]
    fn the_newest_bytes_land() {
        let len = 1 << 20;
        let title = atomics(len, |_| 0);
        let card = atomics(len, |_| 0);
        let f = Feeder::new(title.as_ptr() as usize, title.as_ptr() as usize + len, card.as_ptr() as usize, cards(Vec::new()));
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            for _ in 0..2 {
                let (f, stop) = (&f, &stop);
                s.spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        f.sweep();
                        std::thread::yield_now();
                    }
                });
            }
            for round in 0..200u64 {
                std::thread::scope(|w| {
                    for t in 0..6u64 {
                        let (f, title) = (&f, &title);
                        w.spawn(move || {
                            let mut x = 0x9E37_79B9u64 ^ (round << 8) ^ (t + 1);
                            for i in 0..300u64 {
                                x ^= x << 13;
                                x ^= x >> 7;
                                x ^= x << 17;
                                let a = (x as usize) % (len - 4096);
                                let b = a + 1 + (x >> 32) as usize % 4095;
                                let v = ((t * 31 + i + round) % 255 + 1) as u8;
                                for byte in &title[a..b] {
                                    byte.store(v, Ordering::Relaxed);
                                }
                                f.mark(f.hs + a, f.hs + b);
                            }
                        });
                    }
                });
                f.flush();
                let wrong = (0..len).find(|&i| card[i].load(Ordering::Relaxed) != title[i].load(Ordering::Relaxed));
                if let Some(i) = wrong {
                    stop.store(true, Ordering::Relaxed);
                    panic!(
                        "byte {i}, round {round}: card {} title {}",
                        card[i].load(Ordering::Relaxed),
                        title[i].load(Ordering::Relaxed)
                    );
                }
            }
            stop.store(true, Ordering::Relaxed);
        });
    }

    /// Marks cover exactly the blocks the range meets, across words, and a
    /// flush clears them.
    #[test]
    fn marks_cover_the_blocks_met() {
        let len = 64 * 256 * 3;
        let title = atomics(len, |_| 1);
        let card = atomics(len, |_| 0);
        let f = Feeder::new(title.as_ptr() as usize, title.as_ptr() as usize + len, card.as_ptr() as usize, cards(Vec::new()));
        f.mark(f.hs + 255, f.hs + 257);
        assert_eq!(f.dirty[0].load(Ordering::Relaxed), 0b11);
        f.mark(f.hs + 63 * 256, f.hs + 65 * 256 + 1);
        assert_eq!(f.dirty[0].load(Ordering::Relaxed), 0b11 | 1 << 63);
        assert_eq!(f.dirty[1].load(Ordering::Relaxed), 0b11);
        assert_eq!(f.pending.iter().map(|p| p.load(Ordering::Relaxed)).sum::<isize>(), 2);
        f.flush();
        assert!(f.dirty.iter().all(|d| d.load(Ordering::Relaxed) == 0));
        assert_eq!(f.pending.iter().map(|p| p.load(Ordering::Relaxed)).sum::<isize>(), 0);
    }

    #[test]
    fn two_feeder_workers_drain_disjoint_partitions_completely() {
        let len = 64 * 256 * 16;
        let title = atomics(len, |i| ((i * 7) % 251) as u8 + 1);
        let card = atomics(len, |_| 0);
        let hs = title.as_ptr() as usize;
        let f = Feeder::new(hs, hs + len, card.as_ptr() as usize, cards(Vec::new()));
        f.mark(hs, hs + len);
        assert!(f.pending[0].load(Ordering::Relaxed) > 0);
        assert!(f.pending[1].load(Ordering::Relaxed) > 0);
        assert!(f.sweep_worker(0));
        assert_eq!(f.pending[0].load(Ordering::Relaxed), 0);
        assert!(f.pending[1].load(Ordering::Relaxed) > 0);
        assert!(f.sweep_worker(1));
        assert_eq!(f.pending[1].load(Ordering::Relaxed), 0);
        assert!(f.dirty.iter().all(|d| d.load(Ordering::Relaxed) == 0));
        for i in 0..len {
            assert_eq!(card[i].load(Ordering::Relaxed), title[i].load(Ordering::Relaxed));
        }
    }

    /// With no feeder thread, a submission's flush writes everything marked;
    /// the ranges the card owns are left as they are, though whole blocks
    /// around them are written.
    #[test]
    fn written_blocks_skip_the_cards_own_ranges() {
        let len = 4 * 64 * 256;
        let title = atomics(len, |i| (i % 251) as u8 + 1);
        let card = atomics(len, |_| 0xEE);
        let hs = title.as_ptr() as usize;
        // Inside a block, across a block boundary, across a word boundary.
        let owned = vec![(hs + 100, hs + 200), (hs + 1000, hs + 1100), (hs + 64 * 256 - 40, hs + 64 * 256 + 40)];
        let f = Feeder::new(hs, hs + len, card.as_ptr() as usize, cards(owned.clone()));
        f.mark(hs, hs + len);
        f.flush();
        for i in 0..len {
            let mine = owned.iter().any(|&(a, b)| (a - hs..b - hs).contains(&i));
            let got = card[i].load(Ordering::Relaxed);
            if mine {
                assert_eq!(got, 0xEE, "byte {i} is the card's and was written");
            } else {
                assert_eq!(got, title[i].load(Ordering::Relaxed), "byte {i} was not written");
            }
        }
    }

    /// Announcements over the whole heap and sweeps race with flips that
    /// make a range the card's: once a flip's write lock is let go (as
    /// [`cards_own`] does), no block is written into the range it owns, until
    /// the next flip gives it back.
    #[test]
    fn no_block_lands_in_a_range_while_the_card_owns_it() {
        let len = 3 * 64 * 256;
        let title = atomics(len, |i| (i % 251) as u8 + 1);
        let card = atomics(len, |_| 0);
        let hs = title.as_ptr() as usize;
        let own = cards(Vec::new());
        let f = Feeder::new(hs, hs + len, card.as_ptr() as usize, own);
        // The owned range: across a block and a word boundary.
        let (oa, ob) = (64 * 256 - 300, 64 * 256 + 300);
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            for t in 0..4usize {
                let (f, stop) = (&f, &stop);
                s.spawn(move || {
                    let mut n = 0usize;
                    while !stop.load(Ordering::Relaxed) {
                        let (a, b) = if (n + t) % 2 == 0 { (hs, hs + len) } else { (hs + 128, hs + len - 8) };
                        f.mark(a, b);
                        if t < 2 {
                            f.sweep();
                        }
                        n += 1;
                    }
                });
            }
            let at = |i: usize| card[i].load(Ordering::Relaxed);
            for _ in 0..200 {
                // The flip: the range is the card's from here on.
                own.write().unwrap().clone_from(&vec![(hs + oa, hs + ob)]);
                // The card writes its own bytes (0 is never a title byte), and
                // they must stay while it owns them.
                for i in oa..ob {
                    card[i].store(0, Ordering::Relaxed);
                }
                for _ in 0..20 {
                    std::thread::yield_now();
                    if !(oa..ob).all(|i| at(i) == 0) {
                        stop.store(true, Ordering::Relaxed);
                        panic!("a block landed in a range the card owns");
                    }
                }
                // The next flip gives it back.
                own.write().unwrap().clear();
                std::thread::yield_now();
            }
            stop.store(true, Ordering::Relaxed);
        });
    }

    #[test]
    fn contiguous_partition_bijection_covers_all_sizes() {
        for total in (1..=64usize).chain([127, 128, 1000, 11_136]) {
            let mut seen = vec![0usize; total];
            for p in 0..PARTS {
                let r = part_range(p, total);
                for w in r.clone() {
                    assert_eq!(part_of(w, total), p, "total={total} w={w} p={p} range={r:?}");
                    seen[w] += 1;
                }
            }
            assert!(seen.iter().all(|&c| c == 1), "total={total}: non-bijective coverage");
        }
    }
}
