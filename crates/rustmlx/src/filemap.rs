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

use crate::alloc::Storage;
use crate::{Array, Device, Dtype, Error, Result};
use kernels::metal::{HostMem, ReadOnlyMap};
use std::path::Path;
use std::sync::Arc;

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
    /// naming the file. `max` is the largest Metal buffer.
    pub(crate) fn open<T>(
        path: &Path,
        max: usize,
        parse: impl FnOnce(&[u8]) -> std::result::Result<(usize, T), String>,
    ) -> Result<(FileImage, T)> {
        let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
        let mut file = std::fs::File::open(path).map_err(io)?;
        let (image, file_len, ro_map) = match HostMem::map_file(&file) {
            Ok((m, len)) => (m, len, Some(ReadOnlyMap::map_file(&file)?)),
            Err(Error::InvalidArgument(m)) => return Err(format_err(path, m)),
            // e.g. a VM page size other than 16 KiB: read the file instead
            Err(Error::Unsupported(_)) => {
                let (m, len) = HostMem::read_file(&mut file, 0)?;
                (m, len, None)
            }
            Err(e) => return Err(e),
        };
        let (data_start, parsed) =
            parse(&image.as_slice::<u8>()[..file_len]).map_err(|m| format_err(path, m))?;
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
        let (backing, mapped) = if shift == 0 && image.len() <= max {
            let ro = make_ro(ro_map, &image);
            (
                Backing::Shared {
                    storage: Arc::new(Storage::from_host_mem(image)?),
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

    /// A copy of bytes `[begin, end)`.
    pub(crate) fn bytes(&self, begin: usize, end: usize) -> Result<Vec<u8>> {
        self.slice(begin, end).map(<[u8]>::to_vec)
    }
}
