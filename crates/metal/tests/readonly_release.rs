//! `ReadOnlyMap::release` drops a read-only file view's resident pages without changing a byte
//! of it or of another private mapping of the same file. Its own test binary (one process, one
//! test) so the resident-set reading is not perturbed by other tests.

#[path = "../../rustmlx/tests/support/tmp_path.rs"]
mod tmp_path;

use metal::{HostMem, PAGE_SIZE, ReadOnlyMap, sys};
use tmp_path::TmpPath;

#[test]
fn release_drops_resident_pages_and_keeps_every_byte() {
    let len = 128 << 20;
    let data: Vec<u8> = (0..len).map(|i: usize| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
    let p = TmpPath::new("rustmlx-ro-release", "data.bin");
    std::fs::write(&p, &data).unwrap();
    let f = std::fs::File::open(&p).unwrap();
    let ro = ReadOnlyMap::map_file(&f).unwrap();
    // a second, writable private view of the same file (the shape of a zero-copy Metal buffer)
    let (mut rw, _) = HostMem::map_file(&f).unwrap();
    rw.as_mut_slice::<u8>()[5 * PAGE_SIZE + 1] ^= 0xff;
    drop(f); // the map keeps its own descriptor for the remap

    assert_eq!(ro.as_bytes(), &data[..], "fault every page in");
    let before = sys::resident_size().unwrap();
    // an unaligned range: rounded outward to whole pages
    ro.release(PAGE_SIZE + 7, len - PAGE_SIZE - 7);
    let after = sys::resident_size().unwrap();
    assert!(
        before.saturating_sub(after) >= (len as u64) * 9 / 10,
        "resident set {before} -> {after}: the file view's pages were not released"
    );
    assert_eq!(ro.released_bytes(), len - PAGE_SIZE - 7);
    assert_eq!(ro.as_bytes(), &data[..], "every byte reads back unchanged");
    let rw = &rw.as_slice::<u8>()[..len];
    assert_eq!(rw[5 * PAGE_SIZE + 1], data[5 * PAGE_SIZE + 1] ^ 0xff, "the other view's copy-on-write page is untouched");
    assert_eq!(&rw[..5 * PAGE_SIZE], &data[..5 * PAGE_SIZE]);

    // empty and out-of-range requests do nothing
    ro.release(0, 0);
    ro.release(len + PAGE_SIZE, 10);
    assert_eq!(ro.released_bytes(), len - PAGE_SIZE - 7);
}
