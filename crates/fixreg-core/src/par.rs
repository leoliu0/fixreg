//! Scoped thread pool and deterministic parallel primitives (plan D3, D4).
//!
//! Rules every kernel follows:
//! - Orchestration runs on the calling thread; only kernels enter [`Pool::install`].
//! - Work is split into fixed-size chunks ([`CHUNK`]) independent of the thread count, and
//!   per-chunk results are combined in chunk order, so results are bit-identical for any
//!   number of threads.
//! - Every thread fixreg starts (pool workers, [`spawn_scoped`]) runs with the floating-point
//!   control state of the thread that starts it ([`FpEnv`]).
//! - On Linux, a pool with one worker per physical core keeps each worker on its own core
//!   (the `cores` module).

use std::mem::{ManuallyDrop, MaybeUninit};
use std::ops::Range;
#[cfg(target_arch = "x86_64")]
use std::sync::atomic::AtomicU8;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::Mutex;

use rayon::prelude::*;

use crate::error::RfError;

/// Fixed reduction/scatter chunk size (rows or cells).
pub const CHUNK: usize = 16_384;

enum PoolInner<'a> {
    Serial,
    /// Single-thread scoped rayon pool: `threads() == 1` and `rayon() == None`, while `install`
    /// still runs inside a 1-worker pool so any unguarded `par_iter` never wakes rayon's global pool.
    SerialPool(&'a rayon::ThreadPool),
    Rayon(&'a rayon::ThreadPool),
}

/// A live scoped worker pool. Every worker is joined when [`with_pool`] returns.
pub struct Pool<'a>(PoolInner<'a>);

impl<'a> Pool<'a> {
    /// A single-thread pool for sequential sub-tasks inside outer parallel loops.
    pub fn serial() -> Pool<'static> {
        Pool(PoolInner::Serial)
    }

    pub fn threads(&self) -> usize {
        match self.0 {
            PoolInner::Serial | PoolInner::SerialPool(_) => 1,
            PoolInner::Rayon(pool) => pool.current_num_threads(),
        }
    }

    /// Runs `f` inside the pool (rayon parallel iterators inside `f` use these workers).
    /// Runs inside a 1-thread scoped pool when `with_pool(1, ...)` is active so rayon's global
    /// pool is never started.
    pub fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        match self.0 {
            PoolInner::Serial => f(),
            PoolInner::SerialPool(pool) | PoolInner::Rayon(pool) => pool.install(f),
        }
    }

    /// The underlying rayon pool when `threads > 1`, for APIs that need it (e.g. `faer::Par::rayon`).
    pub fn rayon(&self) -> Option<&'a rayon::ThreadPool> {
        match self.0 {
            PoolInner::Serial | PoolInner::SerialPool(_) => None,
            PoolInner::Rayon(pool) => Some(pool),
        }
    }
}

/// Resolves a requested thread count (0 = all logical CPUs).
pub fn resolve_threads(threads: usize) -> usize {
    if threads == 0 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    } else {
        threads
    }
}

/// Threads worth starting for `work` rows or cells: at most one per [`CHUNK`], since chunks are
/// the unit of parallel work. A 16-thread scoped pool costs ~=0.2 ms to build and join, which
/// dominates small problems. Results do not depend on the thread count (D3), so capping is safe.
pub fn threads_for(requested: usize, work: usize) -> usize {
    resolve_threads(requested).min(work.div_ceil(CHUNK)).max(1)
}

#[inline]
pub(crate) fn chunk_for(n: usize, nt: usize, min_chunk: usize) -> usize {
    n.div_ceil(nt.max(1)).max(min_chunk)
}

/// Threads for a call that also runs `reps` independent replications in parallel (bootstrap
/// draws or refits, jackknife refits): the row cap of [`threads_for`] alone would leave them to a
/// few workers on small samples. Results do not depend on the thread count either way.
pub fn threads_for_reps(requested: usize, work: usize, reps: usize) -> usize {
    resolve_threads(requested).min(work.div_ceil(CHUNK).max(reps)).max(1)
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
type PoolKey = (usize, FpEnv, Option<crate::cores::CpuSet>);
#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
type PoolKey = (usize, FpEnv);

static POOL_CACHE: Mutex<Vec<(PoolKey, rayon::ThreadPool)>> = Mutex::new(Vec::new());

/// Runs `body` on the calling thread with a pool of `threads` workers (0 = all CPUs), reusing a
/// matching cached pool across calls so thread creation/teardown does not sit on every call.
/// Workers take the calling thread's [`FpEnv`] and, on Linux, one physical core each when there are
/// as many workers as cores (the `cores` module).
pub fn with_pool<R>(threads: usize, body: impl FnOnce(&Pool) -> R) -> Result<R, RfError> {
    let threads = resolve_threads(threads).max(1);
    let env = FpEnv::current();
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    let key: PoolKey = (threads, env, if threads > 1 { crate::cores::CpuSet::allowed() } else { None });
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    let key: PoolKey = (threads, env);

    let cached = {
        let mut cache = POOL_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        cache.iter().position(|(k, _)| *k == key).map(|i| cache.swap_remove(i).1)
    };
    let pool = match cached {
        Some(pool) => pool,
        None => {
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            let cores = if threads > 1 { crate::cores::worker_sets(threads) } else { None };
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|i| format!("fixreg-{i}"))
                .start_handler(move |_idx| {
                    env.apply();
                    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
                    if let Some(sets) = &cores {
                        sets[_idx].bind();
                    }
                })
                .build()
                .map_err(|e| RfError::Internal(format!("cannot start thread pool: {e}")))?
        }
    };
    let handle = if threads <= 1 { Pool(PoolInner::SerialPool(&pool)) } else { Pool(PoolInner::Rayon(&pool)) };
    let res = body(&handle);
    let evicted = {
        let mut cache = POOL_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let ev = if cache.len() >= 4 { Some(cache.remove(0)) } else { None };
        cache.push((key, pool));
        ev
    };
    drop(evicted);
    Ok(res)
}

/// Spawns `f` on a new thread of the scope `s`, with the calling thread's [`FpEnv`].
pub(crate) fn spawn_scoped<'scope, T: Send + 'scope>(
    s: &'scope std::thread::Scope<'scope, '_>,
    f: impl FnOnce() -> T + Send + 'scope,
) -> std::thread::ScopedJoinHandle<'scope, T> {
    let env = FpEnv::current();
    s.spawn(move || {
        env.apply();
        f()
    })
}

/// Floating-point control state of a thread: the x87 control word and MXCSR (x86-64; nothing
/// elsewhere). POSIX threads inherit it from the thread that creates them; Windows threads start
/// from the system default instead (x87 precision 53 bits), which is not the state of the R main
/// thread (mingw-w64 programs start with 64-bit x87 precision). The C runtime's x87 code, such as
/// mingw-w64's `exp()` behind the logit link, then rounds differently on fixreg's threads than on
/// the calling thread. Serial code runs on either (the calling thread is one of the CRV3 refit and
/// jackknife subpanel workers, and which subpanel it takes is a race), so without this state the
/// results of the R package on Windows depend on the thread count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FpEnv {
    #[cfg(target_arch = "x86_64")]
    x87: u16,
    #[cfg(target_arch = "x86_64")]
    mxcsr: u32,
}

impl FpEnv {
    /// The calling thread's state.
    pub(crate) fn current() -> FpEnv {
        #[cfg(target_arch = "x86_64")]
        {
            let mut x87 = 0u16;
            let mut mxcsr = 0u32;
            // SAFETY: both instructions only store a control register into the local.
            unsafe {
                std::arch::asm!("fnstcw word ptr [{}]", in(reg) &mut x87, options(nostack, preserves_flags));
                std::arch::asm!("stmxcsr dword ptr [{}]", in(reg) &mut mxcsr, options(nostack, preserves_flags));
            }
            FpEnv { x87, mxcsr }
        }
        #[cfg(not(target_arch = "x86_64"))]
        FpEnv {}
    }

    /// Makes this the calling thread's state.
    pub(crate) fn apply(self) {
        // SAFETY: the values were read from a thread of this process, so this thread's code runs
        // in a floating-point environment that code already runs in there.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::asm!("fldcw word ptr [{}]", in(reg) &self.x87, options(nostack, preserves_flags, readonly));
            std::arch::asm!("ldmxcsr dword ptr [{}]", in(reg) &self.mxcsr, options(nostack, preserves_flags, readonly));
        }
    }
}

/// Number of chunks of size `chunk` covering `0..n`.
pub fn n_chunks(n: usize, chunk: usize) -> usize {
    n.div_ceil(chunk)
}

/// Range of chunk `c`.
pub fn chunk_range(c: usize, n: usize, chunk: usize) -> Range<usize> {
    let lo = c * chunk;
    lo..(lo + chunk).min(n)
}

/// Maps every chunk of `0..n` in parallel; the results are returned in chunk order.
pub fn map_chunks<T: Send>(
    pool: &Pool,
    n: usize,
    chunk: usize,
    f: impl Fn(usize, Range<usize>) -> T + Sync,
) -> Vec<T> {
    let nc = n_chunks(n, chunk);
    if nc == 0 {
        return Vec::new();
    }
    if nc == 1 || pool.threads() <= 1 {
        return (0..nc).map(|c| f(c, chunk_range(c, n, chunk))).collect();
    }
    par_map_strided(pool, nc, |c| f(c, chunk_range(c, n, chunk)))
}

/// Runs `f(i)` across `0..n` using `rayon::ThreadPool::broadcast` when available so short
/// parallel stages avoid `rayon::iter` / `crossbeam_epoch` work-stealing overhead.
pub fn par_for_strided<F: Fn(usize) + Sync>(pool: &Pool, n: usize, f: F) {
    if n == 0 {
        return;
    }
    if n == 1 || pool.threads() <= 1 {
        for i in 0..n {
            f(i);
        }
        return;
    }
    if let Some(rp) = pool.rayon().filter(|rp| rp.current_thread_index().is_none()) {
        let nt = rp.current_num_threads().min(n);
        if nt <= 1 {
            for i in 0..n {
                f(i);
            }
            return;
        }
        rp.broadcast(|bctx| {
            let tid = bctx.index();
            if tid < nt {
                let mut i = tid;
                while i < n {
                    f(i);
                    i += nt;
                }
            }
        });
        return;
    }
    pool.install(|| (0..n).into_par_iter().for_each(|i| f(i)));
}

/// Evaluates `f(i)` for `i in 0..n` via [`par_for_strided`] and returns results in index order.
pub fn par_map_strided<T: Send, F: Fn(usize) -> T + Sync>(pool: &Pool, n: usize, f: F) -> Vec<T> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 || pool.threads() <= 1 {
        return (0..n).map(f).collect();
    }
    #[derive(Clone, Copy)]
    struct SyncUninitPtr<U>(*mut MaybeUninit<U>);
    // SAFETY: each index `i in 0..n` is written exclusively by the worker owning `i`.
    unsafe impl<U> Send for SyncUninitPtr<U> {}
    // SAFETY: each index `i in 0..n` is written exclusively by the worker owning `i`.
    unsafe impl<U> Sync for SyncUninitPtr<U> {}

    let mut out: Vec<MaybeUninit<T>> = Vec::with_capacity(n);
    // SAFETY: capacity is `n` and `MaybeUninit<T>` requires no initialization; if `f` panics,
    // written slots remain inside `MaybeUninit<T>` without invoking destructors.
    unsafe { out.set_len(n) };
    let ptr = SyncUninitPtr(out.as_mut_ptr());
    par_for_strided(pool, n, |i| {
        let _ = &ptr;
        let val = f(i);
        // SAFETY: `i < n` is unique to this worker and `ptr.0` covers `0..n`.
        unsafe { (*ptr.0.add(i)).write(val) };
    });
    // SAFETY: `par_for_strided` initialized every slot `0..n`.
    unsafe { assume_init(out) }
}

/// Evaluates `f(&mut state, i)` for `i in 0..n` via [`Pool`], allocating one `B::default()` per worker thread.
pub fn par_map_strided_with<B: Default, T: Send, F: Fn(&mut B, usize) -> T + Sync>(pool: &Pool, n: usize, f: F) -> Vec<T> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 || pool.threads() <= 1 {
        let mut state = B::default();
        return (0..n).map(|i| f(&mut state, i)).collect();
    }
    #[derive(Clone, Copy)]
    struct SyncUninitPtr<U>(*mut MaybeUninit<U>);
    // SAFETY: each index `i in 0..n` is written exclusively by the worker owning `i`.
    unsafe impl<U> Send for SyncUninitPtr<U> {}
    // SAFETY: each index `i in 0..n` is written exclusively by the worker owning `i`.
    unsafe impl<U> Sync for SyncUninitPtr<U> {}

    if let Some(rp) = pool.rayon().filter(|rp| rp.current_thread_index().is_none()) {
        let nt = rp.current_num_threads().min(n);
        if nt <= 1 {
            let mut state = B::default();
            return (0..n).map(|i| f(&mut state, i)).collect();
        }
        let mut out: Vec<MaybeUninit<T>> = Vec::with_capacity(n);
        // SAFETY: capacity is `n` and `MaybeUninit<T>` requires no initialization; if `f` panics,
        // written slots remain inside `MaybeUninit<T>` without invoking destructors.
        unsafe { out.set_len(n) };
        let ptr = SyncUninitPtr(out.as_mut_ptr());
        rp.broadcast(|bctx| {
            let _ = &ptr;
            let tid = bctx.index();
            if tid < nt {
                let mut state = B::default();
                let mut i = tid;
                while i < n {
                    let val = f(&mut state, i);
                    // SAFETY: `i < n` is unique to this worker and `ptr.0` covers `0..n`.
                    unsafe { (*ptr.0.add(i)).write(val) };
                    i += nt;
                }
            }
        });
        // SAFETY: every slot `0..n` was initialized above.
        return unsafe { assume_init(out) };
    }
    pool.install(|| (0..n).into_par_iter().map_init(B::default, |s, i| f(s, i)).collect())
}

#[derive(Clone, Copy)]
struct SyncUninitSlicePtr<U>(*mut MaybeUninit<U>);
// SAFETY: callers assign strictly disjoint ranges of `[0..len)` to each chunk index.
unsafe impl<U> Send for SyncUninitSlicePtr<U> {}
// SAFETY: callers assign strictly disjoint ranges of `[0..len)` to each chunk index.
unsafe impl<U> Sync for SyncUninitSlicePtr<U> {}

#[derive(Clone, Copy)]
struct SyncConstPtr<U>(*const U);
// SAFETY: shared immutable buffer pointer valid for the duration of `par_for_strided`.
unsafe impl<U: Sync> Send for SyncConstPtr<U> {}
// SAFETY: shared immutable buffer pointer valid for the duration of `par_for_strided`.
unsafe impl<U: Sync> Sync for SyncConstPtr<U> {}

/// Zero-initializes all bytes of `v` using `par_for_strided` above `min_par`.
///
/// # Safety
/// All-zero bytes must be a valid bit pattern for `T`.
pub(crate) unsafe fn par_zero_uninit<T>(v: &mut [MaybeUninit<T>], min_par: usize, pool: &Pool) {
    let len = v.len();
    if len == 0 {
        return;
    }
    if len <= min_par || pool.threads() <= 1 {
        // SAFETY: `v` owns `len` contiguous `MaybeUninit<T>` elements and all-zero bytes are valid for `T`.
        unsafe { std::ptr::write_bytes(v.as_mut_ptr(), 0, len) };
        return;
    }
    let ch = chunk_for(len, pool.threads(), CHUNK);
    let nc = n_chunks(len, ch);
    let ptr = SyncUninitSlicePtr(v.as_mut_ptr());
    par_for_strided(pool, nc, |c| {
        let _ = &ptr;
        let r = chunk_range(c, len, ch);
        // SAFETY: `r` is disjoint per `c in 0..nc` and within `0..len`.
        unsafe { std::ptr::write_bytes(ptr.0.add(r.start), 0, r.end - r.start) };
    });
}

/// Fills `v` with `value` using `par_for_strided` above `min_par`.
pub(crate) fn par_fill_uninit<T: Copy + Send + Sync>(v: &mut [MaybeUninit<T>], value: T, min_par: usize, pool: &Pool) {
    let len = v.len();
    if len == 0 {
        return;
    }
    if len <= min_par || pool.threads() <= 1 {
        v.fill(MaybeUninit::new(value));
        return;
    }
    let ch = chunk_for(len, pool.threads(), CHUNK);
    let nc = n_chunks(len, ch);
    let ptr = SyncUninitSlicePtr(v.as_mut_ptr());
    par_for_strided(pool, nc, |c| {
        let _ = &ptr;
        let r = chunk_range(c, len, ch);
        // SAFETY: `r` is disjoint per `c in 0..nc` and within `0..len`.
        let sub = unsafe { std::slice::from_raw_parts_mut(ptr.0.add(r.start), r.end - r.start) };
        sub.fill(MaybeUninit::new(value));
    });
}

/// Copies `src` into uninitialized `dst` using `par_for_strided` above `CHUNK`.
pub(crate) fn par_copy_uninit<T: Copy + Send + Sync>(dst: &mut [MaybeUninit<T>], src: &[T], pool: &Pool) {
    let len = dst.len().min(src.len());
    if len == 0 {
        return;
    }
    if len <= CHUNK || pool.threads() <= 1 {
        // SAFETY: `dst` and `src` do not overlap and both have at least `len` elements.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<T>(), len) };
        return;
    }
    let ch = chunk_for(len, pool.threads(), CHUNK);
    let nc = n_chunks(len, ch);
    let dptr = SyncUninitSlicePtr(dst.as_mut_ptr());
    let sptr = SyncConstPtr(src.as_ptr());
    par_for_strided(pool, nc, |c| {
        let _ = (&dptr, &sptr);
        let r = chunk_range(c, len, ch);
        // SAFETY: `r` is disjoint per `c in 0..nc`, within `0..len`, and `dst` cannot alias `src`.
        unsafe { std::ptr::copy_nonoverlapping(sptr.0.add(r.start), dptr.0.add(r.start).cast::<T>(), r.end - r.start) };
    });
}

/// Deterministic sum of a length-`k` accumulator: `f` adds the contribution of a chunk into a
/// zeroed buffer; chunk buffers are combined in chunk order.
pub fn sum_chunks(
    pool: &Pool,
    n: usize,
    chunk: usize,
    k: usize,
    f: impl Fn(Range<usize>, &mut [f64]) + Sync,
) -> Vec<f64> {
    let nc = n_chunks(n, chunk);
    if nc == 0 || k == 0 {
        return vec![0.0; k];
    }
    if nc == 1 {
        let mut out = vec![0.0; k];
        f(0..n, &mut out);
        return out;
    }
    if pool.threads() <= 1 {
        let mut out = vec![0.0; k];
        let mut acc = vec![0.0; k];
        for c in 0..nc {
            acc.fill(0.0);
            f(chunk_range(c, n, chunk), &mut acc);
            for (o, &v) in out.iter_mut().zip(&acc) {
                *o += v;
            }
        }
        return out;
    }
    let parts = map_chunks(pool, n, chunk, |_, range| {
        let mut acc = vec![0.0; k];
        f(range, &mut acc);
        acc
    });
    let mut out = vec![0.0; k];
    for part in parts {
        for (o, v) in out.iter_mut().zip(part) {
            *o += v;
        }
    }
    out
}

/// Fallible allocation of `n` copies of `value` (plan D4: large buffers return r(909) on failure).
pub fn alloc_vec<T: Clone>(n: usize, value: T) -> Result<Vec<T>, RfError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| RfError::OutOfMemory)?;
    v.resize(n, value);
    Ok(v)
}

/// The highest instruction set that the checks below may report: 0 none, 1 AVX2, 2 AVX-512.
#[cfg(all(target_arch = "x86_64", not(feature = "test-isa")))]
const fn max_isa() -> u8 {
    2
}

/// As above, but set by the environment variable `FIXREG_TEST_ISA`, so that one computer can test every path.
/// Libraries with their own checks (faer) keep using what the processor has.
#[cfg(all(target_arch = "x86_64", feature = "test-isa"))]
fn max_isa() -> u8 {
    match std::env::var("FIXREG_TEST_ISA").as_deref() {
        Ok("plain") => 0,
        Ok("avx2") => 1,
        Ok("avx512") | Err(std::env::VarError::NotPresent) => 2,
        other => panic!("FIXREG_TEST_ISA must be plain, avx2 or avx512, not {other:?}"),
    }
}

/// Cached runtime check for AVX2 + FMA on x86-64 (`false` elsewhere). Constant across all threads
/// of a process, so dispatching on it preserves bitwise thread-count invariance and keeps the
/// binary portable to baseline `x86-64-v2` hosts.
#[inline(always)]
pub fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static FLAG: AtomicU8 = AtomicU8::new(0);
        match FLAG.load(Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => {
                let ok = max_isa() >= 1
                    && std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma");
                FLAG.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
                ok
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Cached runtime check for AVX-512 (`avx512f + avx512dq + avx512vl`) on x86-64 (`false` elsewhere).
#[inline(always)]
pub fn has_avx512() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static FLAG: AtomicU8 = AtomicU8::new(0);
        match FLAG.load(Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => {
                let ok = max_isa() >= 2
                    && std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512dq")
                    && std::arch::is_x86_feature_detected!("avx512vl");
                FLAG.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
                ok
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Cached runtime check for AVX-512CD (`has_avx512() && avx512cd`) on x86-64 (`false` elsewhere).
#[inline(always)]
pub(crate) fn has_avx512cd() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static FLAG: AtomicU8 = AtomicU8::new(0);
        match FLAG.load(Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => {
                let ok = has_avx512() && std::arch::is_x86_feature_detected!("avx512cd");
                FLAG.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
                ok
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// 64-byte aligned stack buffer for aligned 512-bit AVX-512 loads and stores.
#[repr(align(64))]
pub(crate) struct Align64<const N: usize>(pub [f64; N]);

/// 32-byte aligned stack buffer for aligned 256-bit AVX2 loads and stores.
#[repr(align(32))]
pub(crate) struct Align32<const N: usize>(pub [f64; N]);

/// Single 256-bit unaligned load (`vmovupd`), bypassing LLVM's `x86-64-v2` 128-bit lane split.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn loadu_pd256(p: *const f64) -> std::arch::x86_64::__m256d {
    let out: std::arch::x86_64::__m256d;
    // SAFETY: caller guarantees `p` is valid for a 32-byte (4 x f64) unaligned read and AVX2 is available.
    unsafe {
        std::arch::asm!(
            "vmovupd {out}, [{p}]",
            p = in(reg) p,
            out = out(ymm_reg) out,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    out
}

/// Single 256-bit unaligned store (`vmovupd`), bypassing LLVM's `x86-64-v2` 128-bit lane split.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn storeu_pd256(p: *mut f64, v: std::arch::x86_64::__m256d) {
    // SAFETY: caller guarantees `p` is valid for a 32-byte (4 x f64) unaligned write and AVX2 is available.
    unsafe {
        std::arch::asm!(
            "vmovupd [{p}], {v}",
            p = in(reg) p,
            v = in(ymm_reg) v,
            options(nostack, preserves_flags),
        );
    }
}

/// Maximum compile-time column width specialized by [`dispatch_width!`].
pub(crate) const MAX_DISPATCH_WIDTH: usize = 12;

/// Width of a kernel instance: the const `R`, or the runtime `r` when `R = 0`.
#[inline(always)]
pub(crate) fn width<const R: usize>(r: usize) -> usize {
    if R == 0 { r } else { R }
}

/// Calls `f::<R, B>(args)` with `R` = `$r` as a constant (1..=12; 0 = runtime width, see
/// [`width`]) and the const bool `B` = `$b`, so per-row loops over the columns are unrolled and
/// a flag-dependent branch (e.g. unit weights, where w*v = v exactly) disappears.
macro_rules! dispatch_width {
    ($r:expr, $b:expr, $f:ident($($a:expr),* $(,)?)) => {
        match ($r, $b) {
            (1, true) => $f::<1, true>($($a),*),
            (1, false) => $f::<1, false>($($a),*),
            (2, true) => $f::<2, true>($($a),*),
            (2, false) => $f::<2, false>($($a),*),
            (3, true) => $f::<3, true>($($a),*),
            (3, false) => $f::<3, false>($($a),*),
            (4, true) => $f::<4, true>($($a),*),
            (4, false) => $f::<4, false>($($a),*),
            (5, true) => $f::<5, true>($($a),*),
            (5, false) => $f::<5, false>($($a),*),
            (6, true) => $f::<6, true>($($a),*),
            (6, false) => $f::<6, false>($($a),*),
            (7, true) => $f::<7, true>($($a),*),
            (7, false) => $f::<7, false>($($a),*),
            (8, true) => $f::<8, true>($($a),*),
            (8, false) => $f::<8, false>($($a),*),
            (9, true) => $f::<9, true>($($a),*),
            (9, false) => $f::<9, false>($($a),*),
            (10, true) => $f::<10, true>($($a),*),
            (10, false) => $f::<10, false>($($a),*),
            (11, true) => $f::<11, true>($($a),*),
            (11, false) => $f::<11, false>($($a),*),
            (12, true) => $f::<12, true>($($a),*),
            (12, false) => $f::<12, false>($($a),*),
            (_, true) => $f::<0, true>($($a),*),
            (_, false) => $f::<0, false>($($a),*),
        }
    };
}
pub(crate) use dispatch_width;
/// Minimum element count for pooling large allocations (above typical OS `mmap` thresholds).
const POOL_MIN_ELEMS: usize = 16_384;
/// Minimum element count for pooling byte buffers (`>= 64 KiB`).
const POOL_MIN_U8: usize = 65_536;
/// Minimum element count for pooling `u16` buffers (`>= 64 KiB`).
const POOL_MIN_U16: usize = 32_768;
/// Maximum cached bytes in [`BUF_POOL`].
#[cfg(test)]
const POOL_MAX_BYTES: usize = 256_000_000;
#[cfg(not(test))]
const POOL_MAX_BYTES: usize = 3_000_000_000;

/// Maximum per-thread L1 buffer cache bytes and single-buffer cap.
const TLS_MAX_BYTES: usize = 4 << 20;
const TLS_MAX_SINGLE: usize = 2 << 20;

struct BufPool {
    bytes: usize,
    f64s: Vec<Vec<f64>>,
    u64s: Vec<Vec<u64>>,
    u32s: Vec<Vec<u32>>,
    i32s: Vec<Vec<i32>>,
    u16s: Vec<Vec<u16>>,
    u8s: Vec<Vec<u8>>,
    f32s: Vec<Vec<f32>>,
}

impl BufPool {
    const fn new() -> Self {
        Self {
            bytes: 0,
            f64s: Vec::new(),
            u64s: Vec::new(),
            u32s: Vec::new(),
            i32s: Vec::new(),
            u16s: Vec::new(),
            u8s: Vec::new(),
            f32s: Vec::new(),
        }
    }
}

static BUF_POOL: Mutex<BufPool> = Mutex::new(BufPool::new());

thread_local! {
    static TLS_BUF_POOL: std::cell::RefCell<BufPool> = const { std::cell::RefCell::new(BufPool::new()) };
}

fn clear_buf_pool(p: &mut BufPool) {
    p.f64s.clear();
    p.u64s.clear();
    p.u32s.clear();
    p.i32s.clear();
    p.u16s.clear();
    p.u8s.clear();
    p.f32s.clear();
    p.bytes = 0;
}

fn evict_one(p: &mut BufPool) -> bool {
    if !p.f64s.is_empty() {
        let old = p.f64s.remove(0);
        p.bytes -= old.capacity() * std::mem::size_of::<f64>();
        true
    } else if !p.u64s.is_empty() {
        let old = p.u64s.remove(0);
        p.bytes -= old.capacity() * std::mem::size_of::<u64>();
        true
    } else if !p.u32s.is_empty() {
        let old = p.u32s.remove(0);
        p.bytes -= old.capacity() * std::mem::size_of::<u32>();
        true
    } else if !p.i32s.is_empty() {
        let old = p.i32s.remove(0);
        p.bytes -= old.capacity() * std::mem::size_of::<i32>();
        true
    } else if !p.u16s.is_empty() {
        let old = p.u16s.remove(0);
        p.bytes -= old.capacity() * std::mem::size_of::<u16>();
        true
    } else if !p.u8s.is_empty() {
        let old = p.u8s.remove(0);
        p.bytes -= old.capacity() * std::mem::size_of::<u8>();
        true
    } else if !p.f32s.is_empty() {
        let old = p.f32s.remove(0);
        p.bytes -= old.capacity() * std::mem::size_of::<f32>();
        true
    } else {
        false
    }
}

fn vec_to_uninit<T>(mut v: Vec<T>, len: usize) -> Vec<MaybeUninit<T>> {
    v.clear();
    let mut m = ManuallyDrop::new(v);
    // SAFETY: `MaybeUninit<T>` has identical size and alignment to `T`, and `len <= m.capacity()`.
    unsafe { Vec::from_raw_parts(m.as_mut_ptr().cast::<MaybeUninit<T>>(), len, m.capacity()) }
}

fn pop_from_pool<T>(
    p: &mut BufPool,
    get: fn(&mut BufPool) -> &mut Vec<Vec<T>>,
    len: usize,
    max_cap: usize,
) -> Option<Vec<MaybeUninit<T>>> {
    let bufs = get(p);
    let best = bufs
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= len && v.capacity() <= max_cap)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let idx = best?;
    let v = bufs.swap_remove(idx);
    p.bytes -= v.capacity() * std::mem::size_of::<T>();
    Some(vec_to_uninit(v, len))
}

fn push_into_pool<T>(
    p: &mut BufPool,
    get: fn(&mut BufPool) -> &mut Vec<Vec<T>>,
    mut v: Vec<T>,
    add: usize,
    max_bytes: usize,
) -> Option<Vec<T>> {
    while p.bytes + add > max_bytes && evict_one(p) {}
    if p.bytes + add <= max_bytes {
        v.clear();
        p.bytes += add;
        get(p).push(v);
        None
    } else {
        Some(v)
    }
}

fn pop_pooled_min<T>(get: fn(&mut BufPool) -> &mut Vec<Vec<T>>, len: usize, min_elems: usize) -> Result<Vec<MaybeUninit<T>>, RfError> {
    if len >= min_elems {
        let max_cap = len.saturating_mul(2).saturating_add(1 << 20);
        if len.saturating_mul(std::mem::size_of::<T>()) <= TLS_MAX_SINGLE {
            if let Ok(Some(v)) = TLS_BUF_POOL.try_with(|c| {
                c.try_borrow_mut().ok().and_then(|mut p| pop_from_pool(&mut p, get, len, max_cap))
            }) {
                return Ok(v);
            }
        }
        let mut p = BUF_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = pop_from_pool(&mut p, get, len, max_cap) {
            return Ok(v);
        }
    }
    match alloc_uninit(len) {
        Ok(v) => Ok(v),
        Err(e) => {
            // Reclaim cached pages on OOM before reporting `RfError::OutOfMemory`.
            let _ = TLS_BUF_POOL.try_with(|c| {
                if let Ok(mut p) = c.try_borrow_mut() {
                    clear_buf_pool(&mut p);
                }
            });
            {
                let mut p = BUF_POOL.lock().unwrap_or_else(|e| e.into_inner());
                clear_buf_pool(&mut p);
            }
            alloc_uninit(len).map_err(|_| e)
        }
    }
}

fn push_pooled_min<T>(get: fn(&mut BufPool) -> &mut Vec<Vec<T>>, v: Vec<T>, min_elems: usize) {
    let cap = v.capacity();
    if cap < min_elems {
        return;
    }
    let add = cap.saturating_mul(std::mem::size_of::<T>());
    if add > (POOL_MAX_BYTES / 4) * 3 {
        return;
    }
    let mut v_opt = Some(v);
    if add <= TLS_MAX_SINGLE {
        let _ = TLS_BUF_POOL.try_with(|c| {
            if let Ok(mut p) = c.try_borrow_mut() {
                if let Some(v) = v_opt.take() {
                    v_opt = push_into_pool(&mut p, get, v, add, TLS_MAX_BYTES);
                }
            }
        });
    }
    let Some(v) = v_opt else {
        return;
    };
    let mut p = BUF_POOL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = push_into_pool(&mut p, get, v, add, POOL_MAX_BYTES);
}

fn uninit_to_empty<T>(v: Vec<MaybeUninit<T>>) -> Vec<T> {
    let mut m = ManuallyDrop::new(v);
    // SAFETY: `MaybeUninit<T>` has identical size and alignment to `T`, and `len == 0`
    // exposes no uninitialized elements while preserving the backing capacity.
    unsafe { Vec::from_raw_parts(m.as_mut_ptr().cast::<T>(), 0, m.capacity()) }
}

/// Uninitialized buffer of `len` `f64` elements, reusing an already-faulted buffer from the
/// process pool when one of matching size is available.
pub fn take_f64_uninit(len: usize) -> Result<Vec<MaybeUninit<f64>>, RfError> {
    pop_pooled_min(|p| &mut p.f64s, len, POOL_MIN_ELEMS)
}

/// Empty `f64` buffer with at least `min_cap` capacity, reusing a pooled allocation when available.
pub fn take_f64_empty(min_cap: usize) -> Result<Vec<f64>, RfError> {
    pop_pooled_min(|p| &mut p.f64s, min_cap, POOL_MIN_ELEMS).map(uninit_to_empty)
}

/// Returns a large `f64` buffer to the process pool so future calls avoid `mmap`/page-faults.
pub fn recycle_f64(v: Vec<f64>) {
    push_pooled_min(|p| &mut p.f64s, v, POOL_MIN_ELEMS);
}

/// Returns an uninitialized (or partially initialized) `f64` buffer to the process pool.
pub fn recycle_f64_uninit(v: Vec<MaybeUninit<f64>>) {
    let mut v = ManuallyDrop::new(v);
    // SAFETY: `MaybeUninit<f64>` has identical layout to `f64`, and length 0 requires no
    // elements to be initialized before returning the capacity to `f64s`.
    let empty = unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast::<f64>(), 0, v.capacity()) };
    push_pooled_min(|p| &mut p.f64s, empty, POOL_MIN_ELEMS);
}

/// Uninitialized buffer of `len` `u32` elements, reusing a pooled allocation when available.
pub fn take_u32_uninit(len: usize) -> Result<Vec<MaybeUninit<u32>>, RfError> {
    pop_pooled_min(|p| &mut p.u32s, len, POOL_MIN_ELEMS)
}

/// Empty `u32` buffer with at least `min_cap` capacity, reusing a pooled allocation when available.
pub fn take_u32_empty(min_cap: usize) -> Result<Vec<u32>, RfError> {
    pop_pooled_min(|p| &mut p.u32s, min_cap, POOL_MIN_ELEMS).map(uninit_to_empty)
}

/// Returns a large `u32` buffer to the process pool.
pub fn recycle_u32(v: Vec<u32>) {
    push_pooled_min(|p| &mut p.u32s, v, POOL_MIN_ELEMS);
}

/// Pops `count` uninitialized `u32` buffers of `len` elements under a single pool lock.
pub fn take_u32_uninit_batch(count: usize, len: usize) -> Result<Vec<Vec<MaybeUninit<u32>>>, RfError> {
    let mut out = Vec::with_capacity(count);
    if len >= POOL_MIN_ELEMS && count > 0 {
        let max_cap = len.saturating_mul(2).saturating_add(1 << 20);
        let mut p = BUF_POOL.lock().unwrap_or_else(|e| e.into_inner());
        while out.len() < count {
            let best = p
                .u32s
                .iter()
                .enumerate()
                .filter(|(_, v)| v.capacity() >= len && v.capacity() <= max_cap)
                .min_by_key(|(_, v)| v.capacity())
                .map(|(i, _)| i);
            let Some(idx) = best else { break };
            let v = p.u32s.swap_remove(idx);
            p.bytes -= v.capacity() * std::mem::size_of::<u32>();
            out.push(vec_to_uninit(v, len));
        }
    }
    while out.len() < count {
        match alloc_uninit(len) {
            Ok(v) => out.push(v),
            Err(e) => {
                {
                    let mut p = BUF_POOL.lock().unwrap_or_else(|e| e.into_inner());
                    clear_buf_pool(&mut p);
                }
                out.push(alloc_uninit(len).map_err(|_| e)?);
            }
        }
    }
    Ok(out)
}

/// Returns multiple `u32` buffers to the process pool under a single lock.
pub fn recycle_u32_batch(vecs: Vec<Vec<u32>>) {
    let max_single = (POOL_MAX_BYTES / 4) * 3;
    let mut p = BUF_POOL.lock().unwrap_or_else(|e| e.into_inner());
    for mut v in vecs {
        let cap = v.capacity();
        if cap < POOL_MIN_ELEMS {
            continue;
        }
        let add = cap.saturating_mul(std::mem::size_of::<u32>());
        if add > max_single {
            continue;
        }
        while p.bytes + add > POOL_MAX_BYTES && evict_one(&mut p) {}
        if p.bytes + add <= POOL_MAX_BYTES {
            v.clear();
            p.bytes += add;
            p.u32s.push(v);
        }
    }
}

/// Returns an uninitialized (or partially initialized) `u32` buffer to the process pool.
pub fn recycle_u32_uninit(v: Vec<MaybeUninit<u32>>) {
    let mut v = ManuallyDrop::new(v);
    // SAFETY: `MaybeUninit<u32>` has identical layout to `u32`, and length 0 requires no
    // elements to be initialized before returning the capacity to `u32s`.
    let empty = unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast::<u32>(), 0, v.capacity()) };
    push_pooled_min(|p| &mut p.u32s, empty, POOL_MIN_ELEMS);
}

/// Uninitialized buffer of `len` `i32` elements, reusing a pooled allocation when available.
pub fn take_i32_uninit(len: usize) -> Result<Vec<MaybeUninit<i32>>, RfError> {
    pop_pooled_min(|p| &mut p.i32s, len, POOL_MIN_ELEMS)
}

/// Returns a large `i32` buffer to the process pool.
pub fn recycle_i32(v: Vec<i32>) {
    push_pooled_min(|p| &mut p.i32s, v, POOL_MIN_ELEMS);
}

/// Uninitialized buffer of `len` `u16` elements, reusing a pooled allocation when available.
pub fn take_u16_uninit(len: usize) -> Result<Vec<MaybeUninit<u16>>, RfError> {
    pop_pooled_min(|p| &mut p.u16s, len, POOL_MIN_U16)
}

/// Returns a large `u16` buffer to the process pool.
pub fn recycle_u16(v: Vec<u16>) {
    push_pooled_min(|p| &mut p.u16s, v, POOL_MIN_U16);
}

/// Uninitialized buffer of `len` `u8` elements, reusing a pooled allocation when available.
pub fn take_u8_uninit(len: usize) -> Result<Vec<MaybeUninit<u8>>, RfError> {
    pop_pooled_min(|p| &mut p.u8s, len, POOL_MIN_U8)
}

/// Returns a large `u8` buffer to the process pool.
pub fn recycle_u8(v: Vec<u8>) {
    push_pooled_min(|p| &mut p.u8s, v, POOL_MIN_U8);
}

/// Returns an uninitialized (or partially initialized) `u8` buffer to the process pool.
pub fn recycle_u8_uninit(v: Vec<MaybeUninit<u8>>) {
    let mut v = ManuallyDrop::new(v);
    // SAFETY: `MaybeUninit<u8>` has identical layout to `u8`, and length 0 requires no
    // elements to be initialized before returning the capacity to `u8s`.
    let empty = unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast::<u8>(), 0, v.capacity()) };
    push_pooled_min(|p| &mut p.u8s, empty, POOL_MIN_U8);
}

/// Uninitialized buffer of `len` `f32` elements, reusing a pooled allocation when available.
pub fn take_f32_uninit(len: usize) -> Result<Vec<MaybeUninit<f32>>, RfError> {
    pop_pooled_min(|p| &mut p.f32s, len, POOL_MIN_ELEMS)
}

/// Returns a large `f32` buffer to the process pool.
pub fn recycle_f32(v: Vec<f32>) {
    push_pooled_min(|p| &mut p.f32s, v, POOL_MIN_ELEMS);
}

/// Returns an uninitialized (or partially initialized) `f32` buffer to the process pool.
pub fn recycle_f32_uninit(v: Vec<MaybeUninit<f32>>) {
    let mut v = ManuallyDrop::new(v);
    // SAFETY: `MaybeUninit<f32>` has identical layout to `f32`, and length 0 requires no
    // elements to be initialized before returning the capacity to `f32s`.
    let empty = unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast::<f32>(), 0, v.capacity()) };
    push_pooled_min(|p| &mut p.f32s, empty, POOL_MIN_ELEMS);
}

/// Zero-initialized `u64` buffer of length `len`, reusing a pooled buffer when available.
pub fn take_u64_zeroed(len: usize, pool: &Pool) -> Result<Vec<u64>, RfError> {
    let mut v = take_u64_uninit(len)?;
    // SAFETY: all-zero bytes represent `0u64`.
    unsafe { par_zero_uninit(&mut v, CHUNK, pool) };
    // SAFETY: every slot of `0..len` was initialized above.
    Ok(unsafe { assume_init(v) })
}

/// Uninitialized buffer of `len` `u64` elements, reusing a pooled allocation when available.
pub fn take_u64_uninit(len: usize) -> Result<Vec<MaybeUninit<u64>>, RfError> {
    pop_pooled_min(|p| &mut p.u64s, len, POOL_MIN_ELEMS)
}

/// Returns a large `u64` buffer to the process pool.
pub fn recycle_u64(v: Vec<u64>) {
    push_pooled_min(|p| &mut p.u64s, v, POOL_MIN_ELEMS);
}

/// Pops `count` uninitialized `u64` buffers of `len` elements under a single pool lock.
pub fn take_u64_uninit_batch(count: usize, len: usize) -> Result<Vec<Vec<MaybeUninit<u64>>>, RfError> {
    let mut out = Vec::with_capacity(count);
    if len >= POOL_MIN_ELEMS && count > 0 {
        let max_cap = len.saturating_mul(2).saturating_add(1 << 20);
        let mut p = BUF_POOL.lock().unwrap_or_else(|e| e.into_inner());
        while out.len() < count {
            let best = p
                .u64s
                .iter()
                .enumerate()
                .filter(|(_, v)| v.capacity() >= len && v.capacity() <= max_cap)
                .min_by_key(|(_, v)| v.capacity())
                .map(|(i, _)| i);
            let Some(idx) = best else { break };
            let v = p.u64s.swap_remove(idx);
            p.bytes -= v.capacity() * std::mem::size_of::<u64>();
            out.push(vec_to_uninit(v, len));
        }
    }
    while out.len() < count {
        match alloc_uninit(len) {
            Ok(v) => out.push(v),
            Err(e) => {
                {
                    let mut p = BUF_POOL.lock().unwrap_or_else(|e| e.into_inner());
                    clear_buf_pool(&mut p);
                }
                out.push(alloc_uninit(len).map_err(|_| e)?);
            }
        }
    }
    Ok(out)
}

/// Returns multiple `u64` buffers to the process pool under a single lock.
pub fn recycle_u64_batch(vecs: Vec<Vec<u64>>) {
    let max_single = (POOL_MAX_BYTES / 4) * 3;
    let mut p = BUF_POOL.lock().unwrap_or_else(|e| e.into_inner());
    for mut v in vecs {
        let cap = v.capacity();
        if cap < POOL_MIN_ELEMS {
            continue;
        }
        let add = cap.saturating_mul(std::mem::size_of::<u64>());
        if add > max_single {
            continue;
        }
        while p.bytes + add > POOL_MAX_BYTES && evict_one(&mut p) {}
        if p.bytes + add <= POOL_MAX_BYTES {
            v.clear();
            p.bytes += add;
            p.u64s.push(v);
        }
    }
}

/// Returns an uninitialized (or partially initialized) `u64` buffer to the process pool.
pub fn recycle_u64_uninit(v: Vec<MaybeUninit<u64>>) {
    let mut v = ManuallyDrop::new(v);
    // SAFETY: `MaybeUninit<u64>` has identical layout to `u64`, and length 0 requires no
    // elements to be initialized before returning the capacity to `u64s`.
    let empty = unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast::<u64>(), 0, v.capacity()) };
    push_pooled_min(|p| &mut p.u64s, empty, POOL_MIN_ELEMS);
}

/// Zero-initialized `u32` buffer of length `len`, reusing a pooled buffer when available.
pub fn take_u32_zeroed(len: usize, pool: &Pool) -> Result<Vec<u32>, RfError> {
    let mut v = take_u32_uninit(len)?;
    // SAFETY: all-zero bytes represent `0u32`.
    unsafe { par_zero_uninit(&mut v, CHUNK, pool) };
    // SAFETY: every slot of `0..len` was initialized above.
    Ok(unsafe { assume_init(v) })
}

/// Zero-initialized `f64` buffer of length `len`, reusing a pooled buffer when available.
pub fn take_f64_zeroed(len: usize, pool: &Pool) -> Result<Vec<f64>, RfError> {
    let mut v = take_f64_uninit(len)?;
    // SAFETY: all-zero bytes represent `+0.0f64`.
    unsafe { par_zero_uninit(&mut v, CHUNK, pool) };
    // SAFETY: every slot of `0..len` was initialized above.
    Ok(unsafe { assume_init(v) })
}

/// Fallible buffer of `n` uninitialized values (no zeroing pass): kernels write every element,
/// typically in parallel (so the first touch of the pages is spread over the workers), then
/// [`assume_init`] it.
pub fn alloc_uninit<T>(n: usize) -> Result<Vec<MaybeUninit<T>>, RfError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| RfError::OutOfMemory)?;
    // SAFETY: the capacity is at least n, and `MaybeUninit` values need no initialization.
    unsafe { v.set_len(n) };
    Ok(v)
}

/// The values of a fully written [`alloc_uninit`] buffer.
///
/// # Safety
/// Every element of `v` must have been written.
pub unsafe fn assume_init<T>(v: Vec<MaybeUninit<T>>) -> Vec<T> {
    let mut v = std::mem::ManuallyDrop::new(v);
    // SAFETY: same allocation, capacity and length; `MaybeUninit<T>` has the layout of `T`, and
    // the caller guarantees that every element is initialized.
    unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast::<T>(), v.len(), v.capacity()) }
}

/// [`alloc_vec`] filled in parallel chunks instead of serially on the calling thread.
pub fn alloc_par<T: Copy + Send + Sync>(n: usize, value: T, pool: &Pool) -> Result<Vec<T>, RfError> {
    let mut v = alloc_uninit(n)?;
    par_fill_uninit(&mut v, value, CHUNK, pool);
    // SAFETY: every element was written above.
    Ok(unsafe { assume_init(v) })
}

/// Zero-initialized `f64` buffer whose data slice starts on a 64-byte cache-line boundary,
/// backed by the process [`BUF_POOL`] and automatically recycled on drop.
pub(crate) struct AlignedF64 {
    buf: Vec<f64>,
    off: usize,
    len: usize,
}

impl AlignedF64 {
    pub fn zeroed(len: usize, pool: &Pool) -> Result<Self, RfError> {
        if len == 0 {
            return Ok(Self { buf: Vec::new(), off: 0, len: 0 });
        }
        let need = len + 8;
        let mut raw = take_f64_uninit(need)?;
        let off = (8 - (((raw.as_ptr() as usize) / 8) & 7)) & 7;
        // SAFETY: all-zero bytes represent `+0.0f64`.
        unsafe { par_zero_uninit(&mut raw, CHUNK, pool) };
        // SAFETY: every element of `0..need` was initialized above.
        let buf = unsafe { assume_init(raw) };
        debug_assert_eq!((buf[off..off + len].as_ptr() as usize) & 63, 0);
        Ok(Self { buf, off, len })
    }

    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.buf[self.off..self.off + self.len]
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.buf[self.off..self.off + self.len]
    }
}

impl Drop for AlignedF64 {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.buf);
        if !buf.is_empty() {
            recycle_f64(buf);
        }
    }
}

/// `src` copied into `buf` when it has the same length (no allocation, its pages are already
/// mapped), else into a new buffer; parallel chunks either way.
pub fn copy_into(buf: Option<Vec<f64>>, src: &[f64], pool: &Pool) -> Result<Vec<f64>, RfError> {
    let mut out = match buf {
        Some(b) if b.len() == src.len() => b,
        _ => {
            let mut v = alloc_uninit(src.len())?;
            par_copy_uninit(&mut v, src, pool);
            // SAFETY: `par_copy_uninit` copied every element (same length as `src`).
            return Ok(unsafe { assume_init(v) });
        }
    };
    let len = src.len();
    if len <= CHUNK || pool.threads() <= 1 {
        out.copy_from_slice(src);
    } else {
        #[derive(Clone, Copy)]
        struct SyncF64Ptr(*mut f64);
        // SAFETY: disjoint ranges per chunk index.
        unsafe impl Send for SyncF64Ptr {}
        // SAFETY: disjoint ranges per chunk index.
        unsafe impl Sync for SyncF64Ptr {}
        let ch = chunk_for(len, pool.threads(), CHUNK);
        let nc = n_chunks(len, ch);
        let dptr = SyncF64Ptr(out.as_mut_ptr());
        let sptr = SyncConstPtr(src.as_ptr());
        par_for_strided(pool, nc, |c| {
            let _ = (&dptr, &sptr);
            let r = chunk_range(c, len, ch);
            // SAFETY: `r` is disjoint per `c in 0..nc`, within `0..len`, and `out` cannot alias `src`.
            unsafe { std::ptr::copy_nonoverlapping(sptr.0.add(r.start), dptr.0.add(r.start), r.end - r.start) };
        });
    }
    Ok(out)
}

/// Every value is finite and strictly positive (valid observation weights).
pub fn all_positive(v: &[f64], pool: &Pool) -> bool {
    if v.len() <= CHUNK || pool.threads() <= 1 {
        return v.iter().all(|x| x.is_finite() && *x > 0.0);
    }
    let ch = chunk_for(v.len(), pool.threads(), CHUNK);
    pool.install(|| v.par_chunks(ch).all(|c| c.iter().all(|x| x.is_finite() && *x > 0.0)))
}

/// Root of `a` in a lock-free union-find forest (`parent[x] <= x`; the root of a set is its
/// smallest member), with path halving.
#[inline]
pub(crate) fn find_atomic(parent: &[AtomicU32], mut a: u32) -> u32 {
    loop {
        let p = parent[a as usize].load(Ordering::Relaxed);
        if p == a {
            return a;
        }
        let gp = parent[p as usize].load(Ordering::Relaxed);
        if gp != p {
            parent[a as usize].store(gp, Ordering::Relaxed);
        }
        a = gp;
    }
}

/// Joins the sets of `a` and `b`: the larger root is linked under the smaller one, so the
/// partition and its roots do not depend on the order of the calls or on the threads making them.
#[inline]
pub(crate) fn union_atomic(parent: &[AtomicU32], a: u32, b: u32) {
    if parent[a as usize].load(Ordering::Relaxed) == parent[b as usize].load(Ordering::Relaxed) {
        return;
    }
    let (mut ra, mut rb) = (find_atomic(parent, a), find_atomic(parent, b));
    while ra != rb {
        let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
        if parent[hi as usize].compare_exchange_weak(hi, lo, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
            return;
        }
        ra = find_atomic(parent, lo);
        rb = find_atomic(parent, hi);
    }
}

#[inline]
pub(crate) fn union_atomic_counted(parent: &[AtomicU32], a: u32, b: u32) -> (u32, bool) {
    let mut ra = find_atomic(parent, a);
    let mut rb = find_atomic(parent, b);
    while ra != rb {
        let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
        if parent[hi as usize].compare_exchange_weak(hi, lo, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
            return (lo, true);
        }
        ra = find_atomic(parent, lo);
        rb = find_atomic(parent, hi);
    }
    (ra, false)
}

#[repr(align(64))]
pub(crate) struct CachePadded<T>(pub(crate) T);

/// Spinning epoch barrier for fixed-size persistent `rayon::ThreadPool::broadcast` waves.
pub(crate) struct SpinBarrier {
    n: usize,
    arrived: CachePadded<AtomicUsize>,
    epoch: CachePadded<AtomicUsize>,
}

impl SpinBarrier {
    pub(crate) fn new(n: usize) -> Self {
        Self { n, arrived: CachePadded(AtomicUsize::new(0)), epoch: CachePadded(AtomicUsize::new(0)) }
    }

    #[inline(always)]
    pub(crate) fn wait(&self) {
        let g = self.epoch.0.load(Ordering::Acquire);
        if self.arrived.0.fetch_add(1, Ordering::AcqRel) + 1 == self.n {
            self.arrived.0.store(0, Ordering::Relaxed);
            self.epoch.0.fetch_add(1, Ordering::Release);
        } else {
            let mut spins = 0u32;
            while self.epoch.0.load(Ordering::Acquire) == g {
                spins += 1;
                if spins < 4096 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                    spins = 0;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sum_chunks_is_thread_count_invariant() {
        let x: Vec<f64> = (0..100_003).map(|i| ((i * 7919) % 1000) as f64 * 1e-3 + 1e-9 * i as f64).collect();
        let run = |t| {
            with_pool(t, |pool| {
                sum_chunks(pool, x.len(), 1000, 2, |r, acc| {
                    for &v in &x[r] {
                        acc[0] += v;
                        acc[1] += v * v;
                    }
                })
            })
            .unwrap()
        };
        let a = run(1);
        assert_eq!(a, run(3));
        assert_eq!(a, run(8));
    }

    /// Pool workers and scoped threads run with the creating thread's x87 precision (64 bits here,
    /// as on the R main thread on Windows, where new threads would start with 53 bits).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn threads_take_the_creators_floating_point_state() {
        let saved = FpEnv::current();
        let caller = FpEnv { x87: saved.x87 | 0x0300, ..saved };
        caller.apply();
        let here = FpEnv::current();
        let workers = with_pool(3, |pool| pool.rayon().expect("multi-thread pool").broadcast(|_| FpEnv::current())).unwrap();
        let spawned = std::thread::scope(|s| spawn_scoped(s, FpEnv::current).join().unwrap());
        saved.apply();
        assert_eq!(here, caller);
        assert_eq!(workers, vec![caller; 3]);
        assert_eq!(spawned, caller);
    }

    #[test]
    fn with_pool_one_never_uses_global_rayon_pool() {
        let nt = with_pool(1, |pool| {
            assert_eq!(pool.threads(), 1);
            assert!(pool.rayon().is_none());
            pool.install(rayon::current_num_threads)
        })
        .unwrap();
        assert_eq!(nt, 1);
    }

    /// A test run on a chosen path must not pass on another one, say because the processor lacks AVX-512.
    #[cfg(feature = "test-isa")]
    #[test]
    fn the_chosen_isa_is_in_use() {
        let isa = if has_avx512() {
            "avx512"
        } else if has_avx2_fma() {
            "avx2"
        } else {
            "plain"
        };
        println!("processor path: {isa}");
        if let Ok(chosen) = std::env::var("FIXREG_TEST_ISA") {
            assert_eq!(isa, chosen);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn loadu_storeu_pd256_match_scalar_across_alignments() {
        if !has_avx2_fma() {
            return;
        }
        #[target_feature(enable = "avx2")]
        unsafe fn copy4(src: *const f64, dst: *mut f64) {
            unsafe { storeu_pd256(dst, loadu_pd256(src)) };
        }
        let mut src_buf = Align32([0.0f64; 16]);
        for (i, v) in src_buf.0.iter_mut().enumerate() {
            *v = (i as f64) * 1.25 - 3.5;
        }
        for off in 0..4usize {
            let mut dst_buf = Align32([-999.0f64; 16]);
            unsafe { copy4(src_buf.0.as_ptr().add(off), dst_buf.0.as_mut_ptr().add(off)) };
            for j in 0..4usize {
                assert_eq!(dst_buf.0[off + j].to_bits(), src_buf.0[off + j].to_bits(), "off={off} j={j}");
            }
        }
    }
}
