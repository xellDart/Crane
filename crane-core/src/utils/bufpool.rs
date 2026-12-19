//! A small process-wide pool of byte buffers. Page-sized buffers (several MB) cost more to
//! get fresh from the system (one page fault per 4 KB) than to fill, so image decoding and
//! resizing recycle theirs here.

use std::sync::Mutex;

static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
const KEEP: usize = 48;
const KEEP_BYTES: usize = 64 << 20;

/// A buffer of length `n`; its contents are unspecified (whatever the last user left).
pub fn take(n: usize) -> Vec<u8> {
    let mut v = {
        let mut p = POOL.lock().unwrap();
        // Smallest buffer that fits, else the largest (it will grow).
        let pick = p.iter().enumerate().filter(|(_, b)| b.capacity() >= n).min_by_key(|(_, b)| b.capacity()).map(|(i, _)| i)
            .or_else(|| p.iter().enumerate().max_by_key(|(_, b)| b.capacity()).map(|(i, _)| i));
        pick.map(|i| p.swap_remove(i)).unwrap_or_default()
    };
    v.truncate(n);
    v.resize(n, 0);
    v
}

/// A buffer of length `n`, all zeros.
pub fn take_zeroed(n: usize) -> Vec<u8> {
    let mut v = take(0);
    v.resize(n, 0);
    v
}

/// Return a buffer for reuse (dropped when the pool is full or the buffer is huge).
pub fn give(v: Vec<u8>) {
    if v.capacity() == 0 || v.capacity() > KEEP_BYTES {
        return;
    }
    let mut p = POOL.lock().unwrap();
    if p.len() < KEEP {
        p.push(v);
    }
}
