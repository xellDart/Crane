//! A tiny "parallel for" pool for many very short parallel regions.
//!
//! Workers spin while a session is open (so a region starts in well under a microsecond
//! instead of a futex wake-up per region) and park between sessions.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex};

type Task = *const (dyn Fn(usize) + Sync);

struct Job {
    epoch: u64,
    n: usize,
    f: Option<Task>,
}
// SAFETY: the pointer is only dereferenced while `run` keeps the closure alive.
unsafe impl Send for Job {}

struct Shared {
    job: Mutex<Job>,
    epoch: AtomicU64,
    /// (epoch << 32) | next task index
    next: AtomicU64,
    pending: AtomicUsize,
    busy: AtomicUsize,
    active: AtomicBool,
    stop: AtomicBool,
    park: Mutex<()>,
    cv: Condvar,
}

pub struct SpinPool {
    shared: Arc<Shared>,
    workers: Vec<std::thread::JoinHandle<()>>,
    threads: usize,
}

fn claim(s: &Shared, epoch: u64, n: usize, f: Task) {
    loop {
        let v = s.next.load(SeqCst);
        let i = (v & 0xffff_ffff) as usize;
        if v >> 32 != epoch & 0xffff_ffff || i >= n {
            return;
        }
        if s.next.compare_exchange(v, v + 1, SeqCst, SeqCst).is_ok() {
            // SAFETY: a task of the current epoch was claimed, so `run` is still waiting.
            unsafe { (*f)(i) };
            s.pending.fetch_sub(1, SeqCst);
        }
    }
}

impl SpinPool {
    /// `threads` includes the caller.
    pub fn new(threads: usize) -> Self {
        let threads = threads.max(1);
        let shared = Arc::new(Shared {
            job: Mutex::new(Job { epoch: 0, n: 0, f: None }),
            epoch: AtomicU64::new(0), next: AtomicU64::new(0), pending: AtomicUsize::new(0), busy: AtomicUsize::new(0),
            active: AtomicBool::new(false), stop: AtomicBool::new(false), park: Mutex::new(()), cv: Condvar::new(),
        });
        let workers = (1..threads).map(|_| {
            let s = shared.clone();
            std::thread::spawn(move || {
                let mut seen = 0u64;
                loop {
                    let mut spins = 0u32;
                    while s.epoch.load(SeqCst) == seen {
                        if s.stop.load(SeqCst) { return; }
                        if s.active.load(SeqCst) && spins < 2_000_000 {
                            std::hint::spin_loop();
                            spins += 1;
                        } else {
                            let g = s.park.lock().unwrap();
                            if s.epoch.load(SeqCst) == seen && !s.stop.load(SeqCst) {
                                let _ = s.cv.wait_timeout(g, std::time::Duration::from_millis(2)).unwrap();
                            }
                            spins = 0;
                        }
                    }
                    s.busy.fetch_add(1, SeqCst);
                    let (e, n, f) = { let j = s.job.lock().unwrap(); (j.epoch, j.n, j.f) };
                    seen = e;
                    if let Some(f) = f { claim(&s, e, n, f); }
                    s.busy.fetch_sub(1, SeqCst);
                }
            })
        }).collect();
        Self { shared, workers, threads }
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Keep the workers spinning between regions until `end`.
    pub fn begin(&self) {
        self.shared.active.store(true, SeqCst);
        self.shared.cv.notify_all();
    }

    pub fn end(&self) {
        self.shared.active.store(false, SeqCst);
    }

    /// Run `f(0..n)` across the pool; returns when all are done. One caller at a time.
    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if n == 0 { return; }
        let s = &*self.shared;
        // SAFETY: only the lifetime is erased; this call outlives every use (see `claim`).
        let fp: Task = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(f) };
        let e = {
            let mut j = s.job.lock().unwrap();
            let e = j.epoch + 1;
            s.pending.store(n, SeqCst);
            s.next.store((e & 0xffff_ffff) << 32, SeqCst);
            *j = Job { epoch: e, n, f: Some(fp) };
            s.epoch.store(e, SeqCst);
            e
        };
        claim(s, e, n, fp);
        while s.pending.load(SeqCst) != 0 || s.busy.load(SeqCst) != 0 {
            std::hint::spin_loop();
        }
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, SeqCst);
        self.shared.cv.notify_all();
        for w in self.workers.drain(..) { let _ = w.join(); }
    }
}
