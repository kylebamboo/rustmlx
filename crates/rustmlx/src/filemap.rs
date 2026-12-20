//! A weight file's bytes as GPU-visible storage, shared by the safetensors and GGUF readers.
//!
//! The whole file is mapped privately (copy-on-write). If its data section starts on an
//! 8-byte boundary, the page-aligned mapping is wrapped as one Metal buffer and tensors are
//! arrays over that shared storage at an element offset (zero-copy). Otherwise the file is
//! copied once into page-aligned memory shifted so the data section is 8-byte aligned, and
//! tensors share that copy. A tensor whose position is still not a multiple of its element
//! size, or whose element range exceeds the kernels' 32-bit indexing, is copied on its own.
//! A file larger than one Metal buffer keeps its host image and copies each tensor on use.
//!
//! Host-side byte slices ([`FileImage::slice`]) never borrow from a mutable [`Storage`] /
//! `metal::Buffer`; they borrow either from a separate hardware write-protected [`ReadOnlyMap`]
//! (sharing clean unified page-cache pages with zero physical RAM overhead) or from owned host
//! memory (`Backing::Host` / fallback byte box).
//!
//! Once a block-quantised tensor's bytes are repacked into their own storage, the loaders call
//! [`FileImage::release`] so the read-only view's resident pages of that range are dropped.

use crate::alloc::Storage;
use crate::{Array, Device, Dtype, Error, Result};
use kernels::metal::{HostMem, ReadOnlyMap};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Whether weight files are mapped (the default) or read into memory ([`set_map_weight_files`]).
static MAP_FILES: AtomicBool = AtomicBool::new(true);

/// Choose how weight files are opened from now on: `true` (the default) maps them privately, so tensors
/// are views of the page cache (resident on demand, evictable) and a file that is truncated, deleted from
/// a volume that goes away, or rewritten in place while a model is loaded raises `SIGBUS` (or changes the
/// weights) in the process; `false` (`--no-mmap`) reads each file into page-aligned anonymous memory once,
/// so nothing reads the file again after loading: use it for a network or removable volume, at the price of
/// the file's size in memory that the OS cannot drop. The CLIs call this once at startup.
pub fn set_map_weight_files(map: bool) {
    MAP_FILES.store(map, Ordering::Relaxed);
}

/// Whether [`Gguf::open`](crate::gguf::Gguf::open) asks the kernel to read the weights into the page cache ahead of use.
static PREFETCH: AtomicBool = AtomicBool::new(false);

/// Turn the sequential readahead hint of [`Gguf::prefetch_weights`](crate::gguf::Gguf::prefetch_weights) on for every
/// GGUF opened from now on (`--prefetch`; off by default).
pub fn set_prefetch_weight_files(on: bool) {
    PREFETCH.store(on, Ordering::Relaxed);
}

pub(crate) fn prefetch_weight_files() -> bool {
    PREFETCH.load(Ordering::Relaxed)
}

/// The setting of [`set_map_weight_files`].
pub fn map_weight_files() -> bool {
    MAP_FILES.load(Ordering::Relaxed)
}

/// Largest element index the kernels address (`uint`).
const MAX_ELEMENT: usize = u32::MAX as usize;

/// Immutable host view for [`FileImage::slice`] when `Backing::Shared` owns the Metal `Storage`.
enum ReadOnlyBytes {
    Mapped(ReadOnlyMap),
    Owned(Box<[u8]>),
}

impl ReadOnlyBytes {
    fn as_bytes(&self) -> &[u8] {
        match self {
            ReadOnlyBytes::Mapped(m) => m.as_bytes(),
            ReadOnlyBytes::Owned(b) => b,
        }
    }
}

/// Where tensor bytes live.
enum Backing {
    /// One Metal buffer holding the file image (the mapping itself, or one aligned copy);
    /// the data section starts at byte `data_start` of `storage`, and `raw_data_start` of `ro`.
    Shared {
        storage: Arc<Storage>,
        data_start: usize,
        ro: ReadOnlyBytes,
        raw_data_start: usize,
    },
    /// The file is larger than one Metal buffer may be: the host image is kept and each
    /// tensor is copied into its own buffer on use.
    Host {
        image: HostMem,
        file_len: usize,
        data_start: usize,
    },
}

/// An opened weight file. Byte ranges below are relative to the data section.
pub(crate) struct FileImage {
    backing: Backing,
    mapped: bool,
}

pub(crate) fn format_err(path: &Path, m: impl std::fmt::Display) -> Error {
    Error::Format(format!("{}: {m}", path.display()))
}

impl FileImage {
    /// Map (or read) `path` and run `parse` on the complete file bytes; it returns the data
    /// section's start and whatever the format needs. Parse errors become `Error::Format`
    /// naming the file. `max` is the largest Metal buffer. `lazy` (a metadata-only open) maps the file even when
    /// [`set_map_weight_files`] is off: nothing is read beyond the header.
    pub(crate) fn open<T>(
        path: &Path,
        max: usize,
        lazy: bool,
        parse: impl Fn(&[u8], usize) -> std::result::Result<(usize, T), String>,
    ) -> Result<(FileImage, T)> {
        let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
        let mut file = std::fs::File::open(path).map_err(io)?;
        let read_all = !map_weight_files() && !lazy;
        let (image, file_len, ro_map) = if !read_all {
            match HostMem::map_file(&file) {
                Ok((m, len)) => (m, len, Some(ReadOnlyMap::map_file(&file)?)),
                Err(Error::InvalidArgument(m)) => return Err(format_err(path, m)),
                // e.g. a VM page size other than 16 KiB: read the file instead
                Err(Error::Unsupported(_)) if lazy => return Self::open_prefix(path, &mut file, &parse),
                Err(Error::Unsupported(_)) => {
                    let (m, len) = HostMem::read_file(&mut file, 0)?;
                    (m, len, None)
                }
                Err(e) => return Err(e),
            }
        } else {
            // `--no-mmap`: the file is read once into anonymous memory and kept as the host image the loaders copy
            // tensors out of: no mapping of the file exists, so nothing can fault on it later
            let (m, len) = HostMem::read_file(&mut file, 0)?;
            (m, len, None)
        };
        let (data_start, parsed) =
            parse(&image.as_slice::<u8>()[..file_len], file_len).map_err(|m| format_err(path, m))?;
        if data_start > file_len {
            return Err(Error::Internal(format!(
                "{}: data section starts past the end of the file",
                path.display()
            )));
        }
        let shift = (8 - data_start % 8) % 8;
        let from_map = ro_map.is_some();
        let make_ro = |ro_map: Option<ReadOnlyMap>, img: &HostMem| -> ReadOnlyBytes {
            match ro_map {
                Some(m) => ReadOnlyBytes::Mapped(m),
                None => ReadOnlyBytes::Owned(img.as_slice::<u8>()[..file_len].to_vec().into_boxed_slice()),
            }
        };
        let (backing, mapped) = if read_all {
            (Backing::Host { image, file_len, data_start }, false)
        } else if shift == 0 && image.len() <= max {
            let ro = make_ro(ro_map, &image);
            let storage = if from_map { Storage::from_mapped_file(image)? } else { Storage::from_host_mem(image)? };
            (
                Backing::Shared {
                    storage: Arc::new(storage),
                    data_start,
                    ro,
                    raw_data_start: data_start,
                },
                from_map,
            )
        } else if shift + file_len <= max {
            let ro = make_ro(ro_map, &image);
            let mut copy = HostMem::zeroed(shift + file_len)?;
            copy.as_mut_slice::<u8>()[shift..shift + file_len]
                .copy_from_slice(&image.as_slice::<u8>()[..file_len]);
            drop(image);
            (
                Backing::Shared {
                    storage: Arc::new(Storage::from_host_mem(copy)?),
                    data_start: shift + data_start,
                    ro,
                    raw_data_start: data_start,
                },
                false,
            )
        } else {
            drop(ro_map);
            (Backing::Host { image, file_len, data_start }, false)
        };
        Ok((FileImage { backing, mapped }, parsed))
    }

    /// A metadata-only open of a file that cannot be mapped (a VM page size other than 16 KiB): read a prefix, growing
    /// it until the header parses (`parse` gets the prefix and the file's length), never the whole file unless the
    /// header is that long. The image holds the prefix only: it is for reading the header, not tensors.
    fn open_prefix<T>(
        path: &Path,
        file: &mut std::fs::File,
        parse: &impl Fn(&[u8], usize) -> std::result::Result<(usize, T), String>,
    ) -> Result<(FileImage, T)> {
        let mut want = 1usize << 20;
        loop {
            let (image, n, file_len) = HostMem::read_prefix(file, want)?;
            match parse(&image.as_slice::<u8>()[..n], file_len) {
                Ok((data_start, parsed)) => {
                    return Ok((FileImage { backing: Backing::Host { image, file_len: n, data_start: data_start.min(n) }, mapped: false }, parsed));
                }
                Err(m) if n >= file_len => return Err(format_err(path, m)),
                Err(_) => want = want.saturating_mul(4),
            }
        }
    }

    /// `true` if arrays are views of the file mapping itself (zero-copy).
    pub(crate) fn is_mapped(&self) -> bool {
        self.mapped
    }

    /// Whether bytes `[begin, end)` can be viewed in place as elements of `esize` bytes.
    pub(crate) fn is_shared(&self, begin: usize, end: usize, esize: usize) -> bool {
        let Backing::Shared { data_start, .. } = &self.backing else { return false };
        let abs = data_start + begin;
        esize > 0
            && abs.is_multiple_of(esize)
            && (end - begin).is_multiple_of(esize)
            && (abs + end - begin) / esize <= MAX_ELEMENT
    }

    /// Bytes `[begin, end)` as a row-major `dt` array of `shape`: a view of the shared
    /// storage when [`FileImage::is_shared`], otherwise a copy.
    pub(crate) fn array(
        &self,
        dt: Dtype,
        shape: &[usize],
        begin: usize,
        end: usize,
        device: Device,
    ) -> Result<Array> {
        if self.is_shared(begin, end, dt.size())
            && let Backing::Shared { storage, data_start, .. } = &self.backing
        {
            return Array::from_storage(
                storage.clone(),
                dt,
                shape,
                (data_start + begin) / dt.size(),
                device,
            );
        }
        let data = self.bytes(begin, end)?;
        let mut s = Storage::alloc(data.len())?;
        s.write(0, &data)?;
        Array::from_storage(Arc::new(s), dt, shape, 0, device)
    }

    /// Bytes `[begin, end)` as a `U32` array of `shape` viewing the shared storage in place (no copy), or `None`
    /// when the file is not one mapped buffer (an image larger than a Metal buffer, or a copy of the file: a view
    /// would keep the whole copy alive for the sake of its tensors) or the range is not 16-byte aligned (the
    /// quantised kernels load a super-block's header words as one 16-byte vector).
    pub(crate) fn words_view(&self, shape: &[usize], begin: usize, end: usize, device: Device) -> Result<Option<Array>> {
        let Backing::Shared { storage, data_start, .. } = &self.backing else { return Ok(None) };
        let abs = data_start + begin;
        // element indices are 32-bit (`is_shared`): a view past 2^32 words (16 GiB into the file) could not be
        // concatenated, sliced or copied, so those tensors are repacked
        if !self.mapped || !abs.is_multiple_of(16) || !(end - begin).is_multiple_of(4) || (abs + end - begin) / 4 > MAX_ELEMENT {
            return Ok(None);
        }
        Array::from_storage(storage.clone(), Dtype::U32, shape, abs / 4, device).map(Some)
    }

    /// A zero-copy read-only view of bytes `[begin, end)` in the immutable file mapping / host image.
    pub(crate) fn slice(&self, begin: usize, end: usize) -> Result<&[u8]> {
        if end < begin {
            return Err(Error::Internal(format!("inverted byte range [{begin}, {end})")));
        }
        let (bytes, ds) = match &self.backing {
            Backing::Shared { ro, raw_data_start, .. } => (ro.as_bytes(), *raw_data_start),
            Backing::Host { image, file_len, data_start } => {
                (&image.as_slice::<u8>()[..*file_len], *data_start)
            }
        };
        let lo = ds
            .checked_add(begin)
            .ok_or_else(|| Error::Internal(format!("byte offset overflow at {begin}")))?;
        let hi = ds
            .checked_add(end)
            .ok_or_else(|| Error::Internal(format!("byte offset overflow at {end}")))?;
        bytes
            .get(lo..hi)
            .ok_or_else(|| Error::Internal(format!("byte range [{begin}, {end}) outside the file image")))
    }

    /// Drop the process's resident pages of bytes `[begin, end)` of the read-only file view once
    /// they have been copied elsewhere (a repacked quantised tensor). [`FileImage::slice`] keeps
    /// returning the same bytes (read again from the file); the shared storage that float tensors
    /// view is a separate mapping and is not touched. A no-op for an owned host image.
    pub(crate) fn release(&self, begin: usize, end: usize) {
        if let Some((m, off, len)) = self.release_target(begin, end) {
            m.release(off, len);
        }
    }

    /// The read-only view and its byte range that [`FileImage::release`] of `[begin, end)` would
    /// release (for worker threads: a [`ReadOnlyMap`] is `Sync`, a `FileImage` is not).
    pub(crate) fn release_target(&self, begin: usize, end: usize) -> Option<(&ReadOnlyMap, usize, usize)> {
        match &self.backing {
            Backing::Shared { ro: ReadOnlyBytes::Mapped(m), raw_data_start, .. } if end > begin => {
                Some((m, raw_data_start + begin, end - begin))
            }
            _ => None,
        }
    }

    /// Bytes released by [`FileImage::release`] so far.
    pub(crate) fn released_bytes(&self) -> usize {
        match &self.backing {
            Backing::Shared { ro: ReadOnlyBytes::Mapped(m), .. } => m.released_bytes(),
            _ => 0,
        }
    }

    /// Ask the kernel to read the whole file into the page cache ahead of use (`madvise(MADV_WILLNEED)`,
    /// asynchronous, sequential): a cold first token otherwise pages the weights in on demand, in the order
    /// the model touches them. A no-op for a file that was read into memory.
    pub(crate) fn prefetch(&self) {
        if let Backing::Shared { ro: ReadOnlyBytes::Mapped(m), raw_data_start, .. } = &self.backing {
            m.advise_willneed(*raw_data_start, m.as_bytes().len().saturating_sub(*raw_data_start));
        }
    }

    /// A copy of bytes `[begin, end)`.
    pub(crate) fn bytes(&self, begin: usize, end: usize) -> Result<Vec<u8>> {
        self.slice(begin, end).map(<[u8]>::to_vec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A metadata-only open of a file that cannot be mapped reads a growing prefix until the header parses, not the file.
    #[test]
    fn header_prefix_open_reads_only_what_the_header_needs() {
        let path = std::env::temp_dir().join(format!("rustmlx-prefix-{}.bin", std::process::id()));
        let len = 12usize << 20;
        let mut bytes = vec![0u8; len];
        bytes[..4].copy_from_slice(b"HEAD");
        bytes[(2 << 20)..(2 << 20) + 4].copy_from_slice(b"END!"); // the header ends at 2 MiB + 4
        std::fs::write(&path, &bytes).unwrap();
        let mut file = std::fs::File::open(&path).unwrap();
        let parse = |p: &[u8], total: usize| -> std::result::Result<(usize, usize), String> {
            assert_eq!(total, len);
            if p.len() >= (2 << 20) + 4 && &p[(2 << 20)..(2 << 20) + 4] == b"END!" { Ok(((2 << 20) + 4, p.len())) } else { Err("truncated".into()) }
        };
        let (img, seen) = FileImage::open_prefix(&path, &mut file, &parse).unwrap();
        std::fs::remove_file(&path).ok();
        assert!(seen < len, "read {seen} of {len} bytes");
        assert!(!img.is_mapped());
        // a file whose header never parses is read up to its end, then refused
        let mut file = std::fs::File::open(std::env::current_exe().unwrap()).unwrap();
        assert!(FileImage::open_prefix(Path::new("x"), &mut file, &|_: &[u8], _| Err::<(usize, ()), _>("bad".to_string())).is_err());
    }
}
