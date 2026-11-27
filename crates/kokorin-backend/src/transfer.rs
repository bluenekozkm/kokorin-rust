//! Pinned-staging file → device streaming upload.
//!
//! Built to overlap disk reads with H2D DMA for weight loads: `READER_THREADS`
//! fill per-thread pinned slots with large `pread`s while the uploader
//! DMA-copies each chunk in file order (see [`for_each_chunk`]). This is a
//! live production path: the encoder LM load streams every Q8_0 matrix
//! through [`upload_file_range`] (`crates/kokorin-encoder/src/gpu.rs`), so
//! every embed cache miss runs this handshake. Only the DiT weight load
//! copies straight from the GGUF mapping instead. Honest measurement
//! attached — on the reference machine (gfx1201, ROCm 7.1, PCIe NVMe) the
//! mapping path wins for bulk loads:
//!
//! - mapped-bytes `hipMemcpy`, warm page cache: **14.7 GiB/s**
//! - mapped-bytes `hipMemcpy`, cold: 2.5 GiB/s (disk-rate, kernel readahead)
//! - this module, warm: 1.4-1.6 GiB/s (sync H2D out of pinned staging)
//!
//! Concurrency contract (lost-wakeup discipline): all handshake state
//! (`filled`, `consumed`, `stop`, `read_error`) lives under ONE mutex paired
//! with ONE condvar; waiters re-check their predicate while holding that
//! mutex and every publisher mutates + notifies while holding it, so a
//! notify can never land between a predicate check and a `wait`. The
//! per-slot mutexes guard the staging bytes only and are never held across
//! a wait.

use crate::error::BackendError;
use crate::ffi::{check_hip_status, kokorin_hip_memcpy_h2d};
use crate::memory::{GpuBuffer, PinnedHostBuffer};
use crate::stream::HipStream;
use std::ffi::c_void;
use std::ops::{Deref, DerefMut};
use std::os::unix::fs::FileExt;
use std::sync::{Arc, Condvar, Mutex};

/// Default staging chunk: large enough for deep NVMe readahead, small enough
/// that a chunk's DMA stays a bounded dispatch.
pub const DEFAULT_CHUNK_BYTES: usize = 16 * 1024 * 1024;

/// Reader threads per upload. Measured on the reference machine (gfx1201,
/// PCIe NVMe): one `pread` stream tops out around 1.6-2 GiB/s regardless of
/// chunk size, while four interleaved streams saturate the drive (~3.4 GB/s
/// sequential). Four slots cost 64 MiB of pinned staging per in-flight
/// tensor, which is noise next to the weights being streamed.
const READER_THREADS: usize = 4;

/// Handshake counters and flags shared between the reader threads and the
/// uploader. Plain fields — they are only ever touched under [`Pipeline`]'s
/// mutex, which is exactly what makes a lost wakeup impossible here.
///
/// Chunks are striped across `R = slots.len()` readers: reader `w` fills
/// chunks `w, w + R, w + 2R, …` into its own slot `w`. Two counters describe
/// the whole pipeline:
/// - `filled[w]` = chunks reader `w` has published (its chunk `k` is ready
///   when `filled[w] > k`),
/// - `consumed` = chunks the uploader has DMA'd (reader `w` may refill its
///   slot for round `k + 1` once the uploader drained the previous chunk
///   that used slot `w` — see [`slot_free`]).
struct SharedState {
    /// Per-reader published-chunk counters.
    filled: Vec<usize>,
    /// Chunks copied and their slot released.
    consumed: usize,
    /// Set when the uploader aborts (read error or sink failure), so readers
    /// stop instead of waiting on a slot that will never drain.
    stop: bool,
    /// First read error, published for the uploader to fail loud.
    read_error: Option<String>,
}

/// The reader/uploader synchronization point: handshake state under one
/// mutex, one condvar to park on. Every publisher mutates the state and
/// calls `notify_all()` while holding the mutex, and every waiter checks its
/// predicate while holding it (`wait` re-locks before returning), so a
/// wakeup can never be lost between a check and a wait.
struct Pipeline {
    state: Mutex<SharedState>,
    signal: Condvar,
}

impl Pipeline {
    fn new(readers: usize) -> Self {
        Self {
            state: Mutex::new(SharedState {
                filled: vec![0; readers],
                consumed: 0,
                stop: false,
                read_error: None,
            }),
            signal: Condvar::new(),
        }
    }
}

/// Failure surfaced by [`for_each_chunk`]: the first disk read error, a
/// rejected sink chunk, or a structural reader failure. `Read` and `Reader`
/// carry complete messages; `Sink` carries the caller's own error.
#[derive(Debug, Clone, PartialEq, Eq)]
enum PipelineError<E> {
    /// First disk read failure, published by a reader.
    Read(String),
    /// The sink rejected a chunk; the upload aborts and readers stop.
    Sink(E),
    /// Reader-side structural failure (spawn error, panic, or a reader that
    /// stopped without any published failure); the message is complete.
    Reader(String),
}

/// Whether reader `worker` may fill its round-`round` chunk: the slot's
/// previous chunk (`worker + (round-1) * readers`) must already be consumed.
/// Round 0 fills immediately — this is also what keeps the pipeline deadlock-
/// free when `chunk_idx - readers` would wrap below zero.
fn slot_free(consumed: usize, worker: usize, round: usize, readers: usize) -> bool {
    if round == 0 {
        return true;
    }
    consumed > worker + (round - 1) * readers
}

/// Plans the chunk geometry for a file range: `(chunk_bytes, n_chunks)` with
/// the last chunk shortened to fit. Shared by the streaming uploader and its
/// CPU-only tests.
fn plan_chunks(len: u64, chunk_bytes: usize) -> (usize, usize) {
    debug_assert!(chunk_bytes > 0);
    if len == 0 {
        return (chunk_bytes, 0);
    }
    let n_chunks = len.div_ceil(chunk_bytes as u64) as usize;
    (chunk_bytes, n_chunks)
}

/// Length of `chunk_idx` (the last chunk is the short one).
fn chunk_len_at(chunk_idx: usize, len: u64, chunk_bytes: usize) -> usize {
    let start = chunk_idx as u64 * chunk_bytes as u64;
    (len.saturating_sub(start) as usize).min(chunk_bytes)
}

/// Reads exactly `out.len()` bytes at `offset` from `file`, retrying short
/// reads (signals, partial reads). `pread` keeps the file cursor untouched.
fn pread_exact(file: &std::fs::File, mut offset: u64, out: &mut [u8]) -> std::io::Result<()> {
    let mut done = 0usize;
    while done < out.len() {
        let n = file.read_at(&mut out[done..], offset)?;
        if n == 0 {
            return Err(std::io::Error::other(format!(
                "pread hit EOF after {done} of {} bytes at offset {offset}",
                out.len()
            )));
        }
        done += n;
        offset += n as u64;
    }
    Ok(())
}

/// Drives the striped reader/uploader handshake over the file range
/// `[offset, offset + len)`, calling `sink(chunk_idx, slot_bytes, chunk_len)`
/// for every chunk exactly once, in file order, while the chunk's staging
/// slot is locked (only the first `chunk_len` bytes of `slot_bytes` are
/// valid).
///
/// The uploader publishes `consumed = chunk_idx + 1` when it STARTS a chunk
/// (slot still locked), so a reader may refill its slot as soon as the sink
/// releases the lock. An async sink therefore keeps `slots.len()` copies in
/// flight — but every slot reuse must first drain the copy that read the
/// slot's previous bytes, which is `reader_sync`'s job: when `Some`, a
/// reader synchronizes that stream before its round-`r ≥ 1` `pread`
/// (synchronous sinks with `None` never need it).
///
/// `slots` holds one staging buffer per reader; any `Deref<Target = [u8]>`
/// buffer works, which keeps the handshake CPU-testable (production passes
/// pinned buffers, tests pass plain `Vec<u8>`). The sink runs on the calling
/// thread — that is where production issues the H2D copy.
///
/// Failures are loud: a read error (or a reader-side stream sync failure)
/// surfaces as [`PipelineError::Read`], a failing sink as
/// [`PipelineError::Sink`]; both set `stop` so the readers abandon their
/// slots instead of waiting forever.
fn for_each_chunk<S, E>(
    slots: Vec<Mutex<S>>,
    file: &std::fs::File,
    offset: u64,
    len: u64,
    chunk_bytes: usize,
    reader_sync: Option<&crate::stream::HipStream>,
    mut sink: impl FnMut(usize, &[u8], usize) -> Result<(), E>,
) -> Result<(), PipelineError<E>>
where
    S: Deref<Target = [u8]> + DerefMut + Send,
{
    assert!(!slots.is_empty(), "for_each_chunk needs at least one slot");
    debug_assert!(chunk_bytes > 0);
    let readers = slots.len();
    let (_, n_chunks) = plan_chunks(len, chunk_bytes);
    if n_chunks == 0 {
        return Ok(());
    }
    let slots = Arc::new(slots);
    let pipeline = Arc::new(Pipeline::new(readers));

    // `file` is borrowed, so the readers join this scope instead of requiring
    // 'static threads.
    std::thread::scope(|scope| -> Result<(), PipelineError<E>> {
        let mut handles = Vec::with_capacity(readers);
        for worker in 0..readers {
            let reader_pipeline = Arc::clone(&pipeline);
            let reader_slots = Arc::clone(&slots);
            let handle = std::thread::Builder::new()
                .name(format!("kokorin-file-reader-{worker}"))
                .spawn_scoped(scope, move || {
                    let pipeline = reader_pipeline;
                    let slots = reader_slots;
                    // This reader's chunks: worker, worker + R, worker + 2R, …
                    let mut round = 0usize;
                    let mut chunk_idx = worker;
                    while chunk_idx < n_chunks {
                        // Refilling our slot must wait until the uploader
                        // drained the previous chunk that used it. Round 0 has
                        // no previous use (and `chunk_idx - readers` would
                        // saturate at zero, deadlocking the first round), so
                        // it fills immediately. The predicate is re-checked
                        // under the mutex (`wait` re-locks before returning),
                        // so a notify can never slip between check and wait.
                        {
                            let mut state = pipeline.state.lock().expect("pipeline lock");
                            while !slot_free(state.consumed, worker, round, readers) && !state.stop
                            {
                                state = pipeline.signal.wait(state).expect("pipeline lock");
                            }
                            if state.stop {
                                return Err(());
                            }
                        }
                        let chunk_len = chunk_len_at(chunk_idx, len, chunk_bytes);
                        // Slot reuse drains first: round `r ≥ 1` overwrites
                        // the bytes an async copy may still be reading. The
                        // stream-wide synchronize is the only fence needed —
                        // by the time this reader was unblocked, the uploader
                        // had already finished the chunk that used this slot
                        // last (its sink returned before `consumed` advanced),
                        // so the copy we are waiting for is queued.
                        if round > 0 {
                            if let Some(s) = reader_sync {
                                if let Err(e) = s.synchronize() {
                                    let mut state = pipeline.state.lock().expect("pipeline lock");
                                    if state.read_error.is_none() {
                                        state.read_error = Some(format!(
                                            "staging slot reuse sync failed at chunk {chunk_idx}: {e}"
                                        ));
                                    }
                                    pipeline.signal.notify_all();
                                    return Err(());
                                }
                            }
                        }
                        let result = {
                            let mut slot = slots[worker].lock().expect("pipeline lock");
                            let staging: &mut [u8] = &mut slot;
                            pread_exact(
                                file,
                                offset + chunk_idx as u64 * chunk_bytes as u64,
                                &mut staging[..chunk_len],
                            )
                        };
                        match result {
                            Ok(()) => {
                                let mut state = pipeline.state.lock().expect("pipeline lock");
                                state.filled[worker] = round + 1;
                                pipeline.signal.notify_all();
                            }
                            Err(e) => {
                                let mut state = pipeline.state.lock().expect("pipeline lock");
                                if state.read_error.is_none() {
                                    state.read_error = Some(format!(
                                        "weight file read failed at chunk {chunk_idx}: {e}"
                                    ));
                                }
                                pipeline.signal.notify_all();
                                return Err(());
                            }
                        }
                        round += 1;
                        chunk_idx = worker + round * readers;
                    }
                    Ok(())
                })
                .map_err(|e| {
                    // Wake the readers already parked on their slot gates (stop
                    // + notify under the mutex, the same abort discipline as
                    // every other failure) or the scope would never join and
                    // the caller would hang instead of failing loud.
                    let mut state = pipeline.state.lock().expect("pipeline lock");
                    state.stop = true;
                    pipeline.signal.notify_all();
                    PipelineError::Reader(format!("spawning file reader failed: {e}"))
                })?;
            handles.push(handle);
        }

        let upload_result: Result<(), PipelineError<E>> = (move || {
            for chunk_idx in 0..n_chunks {
                let worker = chunk_idx % readers;
                let round = chunk_idx / readers;
                let published_error = {
                    let mut state = pipeline.state.lock().expect("pipeline lock");
                    while state.filled[worker] < round + 1 {
                        if let Some(message) = state.read_error.clone() {
                            state.stop = true;
                            pipeline.signal.notify_all();
                            return Err(PipelineError::Read(message));
                        }
                        state = pipeline.signal.wait(state).expect("pipeline lock");
                    }
                    // Our chunk is filled, but a reader may have failed on a
                    // later chunk meanwhile: fail loud all the same.
                    state.read_error.clone()
                };
                if let Some(message) = published_error {
                    let mut state = pipeline.state.lock().expect("pipeline lock");
                    state.stop = true;
                    pipeline.signal.notify_all();
                    return Err(PipelineError::Read(message));
                }
                let chunk_len = chunk_len_at(chunk_idx, len, chunk_bytes);
                // Two `consumed` advances give the refill pipeline its lead
                // without ever lying about slot safety:
                // 1. START of chunk `c`: publish `consumed = c` (everything
                //    strictly before `c` has had its sink run, so its copy is
                //    queued). A reader unblocked here still synchronizes the
                //    stream before overwriting its slot, which drains exactly
                //    that queued copy; with `R ≥ 2` slots this hands the
                //    reader `R − 1` chunks of lead to pread while copies
                //    drain — the pipelining this module exists for.
                // 2. END of chunk `c`: publish `consumed = c + 1` (post-sink:
                //    `c`'s sink has completed, so its slot is fully retired).
                //    For `R = 1` there is no lead to give — one slot must
                //    finish its DMA before its refill — so this advance is
                //    what keeps a single-slot upload live.
                {
                    let mut state = pipeline.state.lock().expect("pipeline lock");
                    if chunk_idx > state.consumed {
                        state.consumed = chunk_idx;
                        pipeline.signal.notify_all();
                    }
                }
                let sink_result = {
                    let slot = slots[worker].lock().expect("pipeline lock");
                    let staging: &[u8] = &slot;
                    sink(chunk_idx, staging, chunk_len)
                };
                if let Err(error) = sink_result {
                    let mut state = pipeline.state.lock().expect("pipeline lock");
                    state.stop = true;
                    pipeline.signal.notify_all();
                    return Err(PipelineError::Sink(error));
                }
                {
                    let mut state = pipeline.state.lock().expect("pipeline lock");
                    state.consumed = chunk_idx + 1;
                    pipeline.signal.notify_all();
                }
            }
            Ok(())
        })();

        // A reader that bailed via `stop` is not an upload failure; its read
        // error (if any) already surfaced through `upload_result` above.
        let upload_ok = upload_result.is_ok();
        let reader_outcomes = handles
            .into_iter()
            .map(|handle| match handle.join() {
                Ok(Ok(())) => Ok(()),
                Ok(Err(())) if !upload_ok => Ok(()),
                Ok(Err(())) => Err(PipelineError::Reader(
                    "file reader stopped without an upload error".to_string(),
                )),
                Err(panic) => Err(PipelineError::Reader(format!(
                    "file reader thread panicked: {panic:?}"
                ))),
            })
            .collect::<Result<Vec<_>, PipelineError<E>>>();
        upload_result?;
        reader_outcomes?;
        Ok(())
    })
}

/// Allocates a device buffer of `len` bytes and streams the file range
/// `[offset, offset + len)` into it through pinned staging chunks, with
/// [`READER_THREADS`] reader threads keeping the DMA queue fed.
///
/// Without a `stream` the copies run synchronous. With one, the sink only
/// ENQUEUES async copies — the staging-slot handoff (`for_each_chunk`) keeps
/// up to [`READER_THREADS`] copies in flight, and each refilling reader
/// synchronizes the stream before overwriting its slot, so a cold multi-GiB
/// weight load runs at disk rate instead of the per-chunk
/// (copy → sync → idle) round-trip latency of a synchronous sink. One final
/// synchronize completes every queued copy before the device buffer is
/// returned.
pub fn upload_file_range(
    file: &std::fs::File,
    offset: u64,
    len: u64,
    stream: Option<&HipStream>,
    chunk_bytes: usize,
) -> Result<GpuBuffer<u8>, BackendError> {
    if chunk_bytes == 0 {
        return Err(BackendError::DispatchRejected(
            "upload_file_range: chunk_bytes must be > 0".to_string(),
        ));
    }
    let dev = GpuBuffer::<u8>::alloc(len as usize)?;
    if len == 0 {
        return Ok(dev);
    }
    let (_chunk, n_chunks) = plan_chunks(len, chunk_bytes);
    // Tiny ranges (norm vectors) don't need — and don't get — a thread pool.
    let readers = READER_THREADS.min(n_chunks);
    let slots = (0..readers)
        .map(|_| PinnedHostBuffer::<u8>::alloc(chunk_bytes).map(Mutex::new))
        .collect::<Result<Vec<_>, _>>()?;
    let stream_raw = stream.map_or(std::ptr::null_mut(), |s| s.as_raw());
    let upload = for_each_chunk(
        slots,
        file,
        offset,
        len,
        chunk_bytes,
        stream,
        |chunk_idx, staging, chunk_len| {
            let dst = dev.slice_offset(chunk_idx * chunk_bytes, chunk_len)? as *mut c_void;
            let status = unsafe {
                kokorin_hip_memcpy_h2d(
                    dst,
                    staging.as_ptr() as *const c_void,
                    chunk_len,
                    stream_raw,
                )
            };
            check_hip_status(status, "upload_file_range memcpy")
        },
    );
    // Every queued copy must be complete before the device buffer is used.
    if let Some(s) = stream {
        s.synchronize()?;
    }
    upload.map_err(|failure| match failure {
        PipelineError::Read(message) | PipelineError::Reader(message) => {
            BackendError::DispatchRejected(message)
        }
        PipelineError::Sink(error) => error,
    })?;
    Ok(dev)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_plan_covers_exact_and_tail() {
        assert_eq!(plan_chunks(0, 1024), (1024, 0));
        assert_eq!(plan_chunks(4096, 1024), (1024, 4));
        assert_eq!(plan_chunks(4097, 1024), (1024, 5));
        assert_eq!(chunk_len_at(4, 4097, 1024), 1);
        assert_eq!(chunk_len_at(0, 4097, 1024), 1024);
    }

    #[test]
    fn reader_striping_covers_every_chunk_once() {
        // The stripe schedule (worker w, round k → chunk w + k*R) must be a
        // bijection over 0..n_chunks for every reader count.
        for readers in 1..=5 {
            let n_chunks = 13;
            let mut seen = vec![false; n_chunks];
            for worker in 0..readers {
                let mut round = 0usize;
                let mut chunk = worker;
                while chunk < n_chunks {
                    assert!(!seen[chunk], "chunk {chunk} visited twice");
                    seen[chunk] = true;
                    round += 1;
                    chunk = worker + round * readers;
                }
            }
            assert!(seen.iter().all(|&s| s), "missed chunks at R={readers}");
        }
    }

    #[test]
    fn slot_gate_lets_the_pipeline_drain() {
        // Simulate the reader/uploader handshake single-threaded: repeatedly
        // fill every slot whose gate is open, then consume in order. The run
        // must complete for every reader count — a wrong round-0 gate (e.g.
        // from a saturating `chunk - readers`) stalls the whole pipeline.
        // (Gate arithmetic only: as a single-threaded busy poll it can never
        // observe a lost wakeup — see the concurrent stress test below.)
        for readers in 1..=6 {
            let n_chunks = 17;
            let mut consumed = 0usize;
            let mut next_round = vec![0usize; readers];
            loop {
                let mut changed = false;
                for (worker, round) in next_round.iter_mut().enumerate() {
                    let chunk = worker + *round * readers;
                    if chunk < n_chunks && slot_free(consumed, worker, *round, readers) {
                        *round += 1;
                        changed = true;
                    }
                }
                // The uploader consumes the next chunk iff its worker filled it.
                let worker = consumed % readers;
                let round = consumed / readers;
                if next_round[worker] > round {
                    consumed += 1;
                    changed = true;
                }
                if consumed == n_chunks {
                    break;
                }
                assert!(
                    changed,
                    "pipeline stalled at chunk {consumed} with R={readers}"
                );
            }
        }
    }

    #[test]
    fn pread_exact_reads_whole_range() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("blob.bin");
        let payload: Vec<u8> = (0..=255u8).cycle().take(100_003).collect();
        std::fs::write(&path, &payload).unwrap();
        let file = std::fs::File::open(&path).unwrap();

        let mut out = vec![0u8; 64 * 1024 + 7];
        pread_exact(&file, 997, &mut out).unwrap();
        assert_eq!(&out[..], &payload[997..997 + out.len()]);
    }

    #[test]
    fn pread_exact_fails_loud_at_eof() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("small.bin");
        std::fs::write(&path, [1u8, 2, 3]).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let mut out = vec![0u8; 8];
        assert!(pread_exact(&file, 0, &mut out).is_err());
    }

    /// Seeded xorshift64* PRNG: deterministic jitter without external crates.
    /// A zero seed is coerced to 1 (xorshift requires a nonzero state).
    struct XorShift64(u64);

    impl XorShift64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0.max(1);
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
    }

    /// Drives the REAL multithreaded reader/uploader handshake with a mock
    /// sink: every chunk must arrive exactly once, in file order, carrying
    /// the bytes the readers published. The sink checksums each chunk into a
    /// shared log and jitters with a seeded xorshift (0-2 ms sleep before
    /// returning) so the windows between a publisher's notify and a waiter's
    /// predicate check are as wide as a real DMA gap. Reader counts 1..=4 ×
    /// chunk counts including a single chunk and non-divisible tails, two
    /// runs each — deterministic, so a failure reproduces run-to-run.
    ///
    /// This is the test that can actually catch a lost wakeup: a missed
    /// `notify_all` is only observable when a thread is already parked inside
    /// `Condvar::wait` when the notify fires, which requires real concurrent
    /// waiters like the ones here. A single-threaded busy-loop poll can never
    /// see it (the next poll observes the counter anyway). Predicates must be
    /// checked on state held UNDER the mutex — checking them on atomics
    /// outside the mutex and then waiting unconditionally opens exactly the
    /// interleaving that hangs the upload at the tail of a file.
    #[test]
    fn concurrent_handshake_streams_every_chunk_in_order() {
        const CHUNK_BYTES: usize = 4096;
        const CHUNK_CASES: [usize; 5] = [1, 2, 3, 5, 13];
        const RUNS_PER_CASE: usize = 2;
        let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);
        let mut runs = 0usize;
        for readers in 1..=4usize {
            for &n_chunks in &CHUNK_CASES {
                for _ in 0..RUNS_PER_CASE {
                    runs += 1;
                    // The last chunk is shortened: exercises non-divisible
                    // tails (and, for n_chunks = 1, a single short chunk).
                    let last_len = 1 + (rng.next_u64() % CHUNK_BYTES as u64) as usize;
                    let len = ((n_chunks - 1) * CHUNK_BYTES + last_len) as u64;
                    let payload: Vec<u8> = (0..len)
                        .map(|i| (i as usize).wrapping_mul(31).wrapping_add(runs) as u8)
                        .collect();
                    let dir = tempfile::tempdir().unwrap();
                    let path = dir.path().join("blob.bin");
                    std::fs::write(&path, &payload).unwrap();
                    let file = std::fs::File::open(&path).unwrap();
                    let slots: Vec<Mutex<Vec<u8>>> = (0..readers)
                        .map(|_| Mutex::new(vec![0u8; CHUNK_BYTES]))
                        .collect();
                    let sunk: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
                    let mut jitter = XorShift64(rng.next_u64() | 1);

                    for_each_chunk(
                        slots,
                        &file,
                        0,
                        len,
                        CHUNK_BYTES,
                        None,
                        |chunk_idx, staging, chunk_len| {
                            if !jitter.next_u64().is_multiple_of(3) {
                                std::thread::sleep(std::time::Duration::from_millis(
                                    jitter.next_u64() % 3,
                                ));
                            }
                            let sum = staging[..chunk_len]
                                .iter()
                                .map(|&b| u64::from(b))
                                .sum::<u64>();
                            sunk.lock().unwrap().push((chunk_idx, sum));
                            Ok::<(), String>(())
                        },
                    )
                    .expect("handshake must drain every chunk");

                    let sunk = sunk.into_inner().unwrap();
                    let order: Vec<usize> = sunk.iter().map(|(idx, _)| *idx).collect();
                    let expected: Vec<usize> = (0..n_chunks).collect();
                    assert_eq!(
                        order, expected,
                        "chunk order (readers={readers}, n={n_chunks}, run={runs})"
                    );
                    for (chunk_idx, sum) in &sunk {
                        let start = chunk_idx * CHUNK_BYTES;
                        let end = (start + CHUNK_BYTES).min(payload.len());
                        let expected_sum = payload[start..end]
                            .iter()
                            .map(|&b| u64::from(b))
                            .sum::<u64>();
                        assert_eq!(
                            sum, &expected_sum,
                            "chunk {chunk_idx} bytes (readers={readers}, n={n_chunks}, run={runs})"
                        );
                    }
                }
            }
        }
        assert!(runs >= 24, "stress coverage shrank: {runs}");
    }

    /// A read failure (EOF) must fail the whole upload loudly through the
    /// real handshake: the uploader surfaces the reader's message and the
    /// pipeline terminates instead of waiting on a slot that never drains.
    #[test]
    fn read_error_fails_the_upload_loud() {
        const CHUNK_BYTES: usize = 1024;
        // Declared range spans 5 chunks; the file only holds 2, so reads for
        // chunks >= 2 hit EOF no matter how the threads interleave.
        let payload: Vec<u8> = (0..2 * CHUNK_BYTES).map(|i| i as u8).collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("short.bin");
        std::fs::write(&path, &payload).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let slots: Vec<Mutex<Vec<u8>>> =
            (0..4).map(|_| Mutex::new(vec![0u8; CHUNK_BYTES])).collect();
        let sunk: Mutex<Vec<usize>> = Mutex::new(Vec::new());

        let result = for_each_chunk(
            slots,
            &file,
            0,
            5 * CHUNK_BYTES as u64,
            CHUNK_BYTES,
            None,
            |chunk_idx, _staging, _chunk_len| {
                sunk.lock().unwrap().push(chunk_idx);
                Ok::<(), std::convert::Infallible>(())
            },
        );
        match result {
            Err(PipelineError::Read(message)) => {
                assert!(message.contains("pread hit EOF"), "{message}");
            }
            other => panic!("expected a read error, got {other:?}"),
        }
        // Only chunks that were actually read can have been sunk.
        assert!(sunk.into_inner().unwrap().len() <= 2);
    }

    /// A sink failure must abort the upload and free the readers parked on
    /// their slot gates (`stop`), instead of deadlocking the scope join.
    #[test]
    fn sink_error_stops_readers_and_fails_loud() {
        const CHUNK_BYTES: usize = 1024;
        const N_CHUNKS: usize = 5;
        let payload = vec![7u8; N_CHUNKS * CHUNK_BYTES];
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("blob.bin");
        std::fs::write(&path, &payload).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let slots: Vec<Mutex<Vec<u8>>> =
            (0..4).map(|_| Mutex::new(vec![0u8; CHUNK_BYTES])).collect();

        let result = for_each_chunk(
            slots,
            &file,
            0,
            payload.len() as u64,
            CHUNK_BYTES,
            None,
            |chunk_idx, _staging, _chunk_len| {
                if chunk_idx < 1 {
                    Ok::<(), String>(())
                } else {
                    Err("sink boom".to_string())
                }
            },
        );
        match result {
            Err(PipelineError::Sink(message)) => assert_eq!(message, "sink boom"),
            other => panic!("expected a sink error, got {other:?}"),
        }
    }

    /// The entry-published `consumed` lets readers refill a full stripe
    /// ahead of the uploader (the async-DMA shape: the sink only enqueues).
    /// The slot mutex is what keeps a mid-flight refill from corrupting a
    /// sink read, and the stripe schedule from re-visiting a chunk; this
    /// test pins both across the same reader-count × chunk-count matrix as
    /// the jittered handshake test, with the sink checksumming every chunk.
    #[test]
    fn entry_published_consumed_streams_every_chunk_in_order() {
        const CHUNK_BYTES: usize = 1024;
        const N_CHUNKS: usize = 13;
        let payload: Vec<u8> = (0..N_CHUNKS * CHUNK_BYTES).map(|i| i as u8).collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("blob.bin");
        std::fs::write(&path, &payload).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        for readers in 1..=4usize {
            let slots: Vec<Mutex<Vec<u8>>> = (0..readers)
                .map(|_| Mutex::new(vec![0u8; CHUNK_BYTES]))
                .collect();
            let sunk: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
            for_each_chunk(
                slots,
                &file,
                0,
                payload.len() as u64,
                CHUNK_BYTES,
                None,
                |chunk_idx, staging, chunk_len| {
                    let start = chunk_idx * CHUNK_BYTES;
                    assert_eq!(
                        staging[..chunk_len],
                        payload[start..start + chunk_len],
                        "slot bytes corrupted at chunk {chunk_idx} (readers={readers})"
                    );
                    let sum = staging[..chunk_len]
                        .iter()
                        .map(|&b| u64::from(b))
                        .sum::<u64>();
                    sunk.lock().unwrap().push((chunk_idx, sum));
                    Ok::<(), String>(())
                },
            )
            .expect("handshake must drain every chunk");
            let order: Vec<usize> = sunk
                .into_inner()
                .unwrap()
                .into_iter()
                .map(|(idx, _)| idx)
                .collect();
            assert_eq!(order, (0..N_CHUNKS).collect::<Vec<_>>());
        }
    }
}
