//! What shaders write into the card's copies of big write-combined title
//! buffers stays on the card (`XTP_WC_NO_BACK`), instead of being compared,
//! fetched and merged into title memory after each submission.
//!
//! Write-combined memory (the console's 0x400 protection bit) is what the
//! title's CPU writes and the GPU reads: read back it is uncached on the
//! console, and results the CPU reads go to cacheable memory. Of what a
//! gameplay frame compared, about 360 of 730 MB a frame lay in two
//! write-combined regions of 2.2 and 3.2 GB, and 36 MB a frame of it came
//! back; a world frame on a host of 16 GiB spent 36 to 38 ms copying back.
//!
//! The list still knows of the write for its own hazards (later inputs,
//! indirect arguments: `HostList::defer_gpu_write`). What it risks:
//! - the title's CPU reading what shaders wrote there reads older bytes;
//! - a page the title writes goes up whole from title memory and takes back
//!   what shaders wrote in the same 4 KiB page since;
//! - another host copy of the same bytes does not see what shaders wrote.
//!
//! Small copies keep coming back ([`min_bytes`]): results the title reads
//! back from write-combined memory, such as exposure, lie in copies of 64
//! to 256 bytes, and leaving every copy made cutscenes near black.
//!
//! Ported from VIctory-NVIDIA (commit 5fabb46, `crates/victory-gpu/src/
//! shadow.rs`: `wc_no_back`, `wc_no_back_min`, `title_memory_write_combined`,
//! `is_write_combined`, and their use in `Shadow::gpu_writes`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, OnceLock, RwLock};

/// The switch, read per frame: `1` on, `ab` alternates (off by default).
static ON: LazyLock<xtp_core::ab::Switch<bool>> =
    LazyLock::new(|| xtp_core::ab::switch("XTP_WC_NO_BACK", false));

/// The smallest copy left, by default: VIctory's shipped 1 MiB.
const MIN_BYTES: u64 = 1 << 20;

/// Title memory the title asked for write-combined, as `[start, end)`.
static REGIONS: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());

/// Bytes declared written and left on the card, since the last line.
static LEFT: AtomicU64 = AtomicU64::new(0);

/// The title asked for `[at, at + len)` write-combined.
pub fn title_memory_write_combined(at: usize, len: usize) {
    add(
        &mut REGIONS.write().unwrap_or_else(|e| e.into_inner()),
        at,
        len,
    );
}

/// The title released the allocation `[at, at + len)`: write-combined
/// regions in it are forgotten.
pub fn title_memory_released(at: usize, len: usize) {
    remove(
        &mut REGIONS.write().unwrap_or_else(|e| e.into_inner()),
        at,
        len,
    );
}

fn add(all: &mut Vec<(u64, u64)>, at: usize, len: usize) {
    let (from, to) = (at as u64, at.saturating_add(len) as u64);
    if len != 0 && !all.iter().any(|&(a, b)| a <= from && to <= b) {
        all.push((from, to));
    }
}

fn remove(all: &mut Vec<(u64, u64)>, at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let (from, to) = (at as u64, at.saturating_add(len) as u64);
    let mut next = Vec::with_capacity(all.len());
    for &(a, b) in all.iter() {
        if b <= from || a >= to {
            next.push((a, b));
        } else {
            if a < from {
                next.push((a, from));
            }
            if b > to {
                next.push((to, b));
            }
        }
    }
    *all = next;
}

fn inside(all: &[(u64, u64)], start: u64, len: u64) -> bool {
    all.iter()
        .any(|&(a, b)| a <= start && start.saturating_add(len) <= b)
}

/// The smallest copy whose shader writes are left on the card:
/// `XTP_WC_NO_BACK_MIN_BYTES`, else [`MIN_BYTES`].
fn min_bytes() -> u64 {
    static MIN: OnceLock<u64> = OnceLock::new();
    *MIN.get_or_init(|| parse_min(std::env::var("XTP_WC_NO_BACK_MIN_BYTES").ok().as_deref()))
}

fn parse_min(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(MIN_BYTES)
}

/// Whether what shaders write into `[address, address + bytes)` of
/// `shadow` stays in it, on the card: counted when it does.
pub(crate) fn leaves(shadow: &crate::shadow::Shadow, address: u64, bytes: u64) -> bool {
    if !shadow.carded() || !ON.get() {
        return false;
    }
    let start = address - shadow.offset(address);
    let len = shadow.offset(address) + shadow.left(address);
    let all = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    if !leaves_for(true, len, min_bytes(), || inside(&all, start, len)) {
        return false;
    }
    LEFT.fetch_add(bytes, Ordering::Relaxed);
    true
}

/// [`leaves`]'s rule, pure: on, a copy of at least `min` bytes all in
/// write-combined memory.
fn leaves_for(on: bool, len: u64, min: u64, write_combined: impl FnOnce() -> bool) -> bool {
    on && len >= min && write_combined()
}

/// For the frame-rate line, over `frames` frames: MB a frame left on the
/// card, when any was.
pub(crate) fn line(frames: f64) {
    let left = LEFT.swap(0, Ordering::Relaxed);
    if left != 0 {
        tracing::info!(
            "{:.1} MB/frame declared written in write-combined title memory left on the card \
             (XTP_WC_NO_BACK, copies of {} bytes and more)",
            left as f64 / 1e6 / frames,
            min_bytes()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regions_are_added_once_and_released_with_their_allocation() {
        let mut all = Vec::new();
        add(&mut all, 0x10_0000, 0x10_0000);
        add(&mut all, 0x14_0000, 0x1000);
        add(&mut all, 0x30_0000, 0);
        assert_eq!(all, vec![(0x10_0000, 0x20_0000)]);
        assert!(inside(&all, 0x10_0000, 0x10_0000));
        assert!(inside(&all, 0x18_0000, 0x1000));
        assert!(!inside(&all, 0x1f_f000, 0x2000));
        assert!(!inside(&all, 0x0f_f000, 0x2000));
        add(&mut all, 0x40_0000, 0x1000);
        remove(&mut all, 0x10_0000, 0x10_0000);
        assert_eq!(all, vec![(0x40_0000, 0x40_1000)]);
        remove(&mut all, 0x41_0000, 0x1000);
        assert_eq!(all, vec![(0x40_0000, 0x40_1000)]);
        // Decommitting a sub-range splits the region without dropping the rest.
        add(&mut all, 0x50_0000, 0x30_0000);
        remove(&mut all, 0x60_0000, 0x10_0000);
        assert!(inside(&all, 0x50_0000, 0x10_0000));
        assert!(!inside(&all, 0x60_0000, 0x1000));
        assert!(inside(&all, 0x70_0000, 0x10_0000));
        remove(&mut all, 0x50_0000, 0);
        assert!(inside(&all, 0x50_0000, 0x10_0000));
    }

    #[test]
    fn only_big_write_combined_copies_are_left() {
        assert!(leaves_for(true, 1 << 20, MIN_BYTES, || true));
        assert!(!leaves_for(false, 1 << 20, MIN_BYTES, || true));
        assert!(!leaves_for(true, (1 << 20) - 1, MIN_BYTES, || true));
        assert!(!leaves_for(true, 1 << 30, MIN_BYTES, || false));
        // A small copy, or one with the switch off, is not looked up.
        assert!(!leaves_for(false, 1 << 30, MIN_BYTES, || panic!(
            "looked up"
        )));
        assert!(!leaves_for(true, 256, 257, || panic!("looked up")));
        assert!(leaves_for(true, 256, 256, || true));
    }

    #[test]
    fn the_floor_is_read_in_bytes() {
        assert_eq!(parse_min(None), MIN_BYTES);
        assert_eq!(parse_min(Some(" 256 ")), 256);
        assert_eq!(parse_min(Some("0")), 0);
        assert_eq!(parse_min(Some("1k")), MIN_BYTES);
    }
}
