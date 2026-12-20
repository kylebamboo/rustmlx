//! Persistent prompt (prefix) cache across server restarts (`--cache-disk DIR`).
//!
//! Write-through: every prefix entry published into the in-RAM [`RadixPrefixCache`] (system /
//! shared anchors, completed prompts) is offered to the disk cache at the end of the tick. It is
//! written (serialised on the engine thread, the file written by a background thread) when it
//! holds at least `min_tokens` tokens and extends the best prefix the disk already covers by at
//! least `min_tokens` more, so a batch job's shared system prompt is written once rather than
//! once per document. A stateless entry supersedes (deletes) shorter stateless entries it
//! extends. On startup the directory is indexed (headers only; files of another model or
//! configuration are ignored, never deleted). At admission, a disk entry whose usable prefix
//! (longest common prefix for stateless models, an exact prefix for recurrent ones) beats both
//! the slot's own reuse and the RAM cache is loaded into the RAM cache instead of prefilling.
//! Disk usage is bounded by deleting least-recently-used files (`--cache-disk-max-size`).

use super::radix::RadixPrefixCache;
use super::radix::common_prefix_len;
use super::slot_store::{decode_state, encode_state, peek_header, write_atomic};
use crate::kvcache::{KvCacheConfig, KvSharedPrefix};
use crate::nn::LlamaModel;
use crate::mtp::MtpState;
use crate::{Array, Result};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::SystemTime;

const EXT: &str = "rmxkv";
const KIND_STATELESS: &str = "prompt";
const KIND_EXACT: &str = "prompt-exact";

/// A prefix entry offered for spilling: tokens, the CoW KV prefix and optional MTP state.
pub(in crate::serve) type SpillItem = (Vec<u32>, KvSharedPrefix, Option<(MtpState, Option<Array>)>);

#[derive(Clone)]
struct DiskEntry {
    path: PathBuf,
    tokens: Vec<u32>,
    /// Usable at any common-prefix length (pure attention); else only as an exact prefix.
    stateless: bool,
    bytes: u64,
    last_used: SystemTime,
}

impl DiskEntry {
    fn match_len(&self, prompt: &[u32], max_reuse: usize) -> usize {
        if self.stateless {
            common_prefix_len(&self.tokens, prompt).min(max_reuse)
        } else if self.tokens.len() <= max_reuse && prompt.starts_with(&self.tokens) {
            self.tokens.len()
        } else {
            0
        }
    }
}

pub(in crate::serve) struct DiskPromptCache {
    dir: PathBuf,
    max_bytes: u64,
    min_tokens: usize,
    fingerprint: String,
    index: Vec<DiskEntry>,
    writers: Vec<JoinHandle<()>>,
    /// Files whose background write failed (removed from the index at the next drain).
    failed: Arc<Mutex<Vec<PathBuf>>>,
}

fn token_hash(tokens: &[u32]) -> u64 {
    let mut h = crate::kvcache::persist::StateHash::new();
    for t in tokens {
        h.update(&t.to_le_bytes());
    }
    h.digest()
}

impl DiskPromptCache {
    /// Open (creating) `dir` and index the entries written for `fingerprint`.
    pub(in crate::serve) fn open(dir: &Path, max_bytes: u64, min_tokens: usize, fingerprint: String) -> Result<Self> {
        std::fs::create_dir_all(dir).map_err(|e| crate::Error::Io(format!("--cache-disk {}: {e}", dir.display())))?;
        let mut index = Vec::new();
        let mut ignored = 0usize;
        for e in std::fs::read_dir(dir).map_err(|e| crate::Error::Io(format!("--cache-disk {}: {e}", dir.display())))?.flatten() {
            let path = e.path();
            if path.extension().is_none_or(|x| x != EXT) || !path.is_file() {
                continue;
            }
            match peek_header(&path) {
                Ok(h) if h.fingerprint == fingerprint && (h.kind == KIND_STATELESS || h.kind == KIND_EXACT) => {
                    let md = e.metadata().ok();
                    index.push(DiskEntry {
                        tokens: h.tokens,
                        stateless: h.kind == KIND_STATELESS,
                        bytes: md.as_ref().map_or(0, std::fs::Metadata::len),
                        last_used: md.and_then(|m| m.modified().ok()).unwrap_or(SystemTime::UNIX_EPOCH),
                        path,
                    });
                }
                _ => ignored += 1,
            }
        }
        let total: u64 = index.iter().map(|e| e.bytes).sum();
        eprintln!(
            "rustmlx serve disk prompt cache: {} ({} entries, {:.1} MiB; {ignored} files of other models/configs ignored; min_tokens={min_tokens}, max_size={})",
            dir.display(),
            index.len(),
            total as f64 / (1024.0 * 1024.0),
            if max_bytes == 0 { "unbounded".to_string() } else { max_bytes.to_string() }
        );
        Ok(DiskPromptCache { dir: dir.to_path_buf(), max_bytes, min_tokens, fingerprint, index, writers: Vec::new(), failed: Arc::new(Mutex::new(Vec::new())) })
    }

    fn reap_failed(&mut self) {
        let failed: Vec<PathBuf> = self.failed.lock().map(|mut g| std::mem::take(&mut *g)).unwrap_or_default();
        if !failed.is_empty() {
            self.index.retain(|e| !failed.contains(&e.path));
        }
        self.writers.retain(|h| !h.is_finished());
    }

    /// The best usable disk prefix of `prompt` (`<= max_reuse`): (index, tokens).
    fn best(&self, prompt: &[u32], max_reuse: usize) -> Option<(usize, usize)> {
        self.index
            .iter()
            .enumerate()
            .map(|(i, e)| (i, e.match_len(prompt, max_reuse)))
            .filter(|&(_, m)| m > 0)
            .max_by_key(|&(_, m)| m)
    }

    /// Load the best disk entry for `prompt` into `radix` when it beats `beat` reusable tokens.
    /// Returns the tokens it makes reusable.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::serve) fn promote(
        &mut self, model: &LlamaModel, kv_cfg: KvCacheConfig, mtp_cfg: Option<KvCacheConfig>, radix: &mut RadixPrefixCache,
        prompt: &[u32], max_reuse: usize, beat: usize, clock: u64,
    ) -> Option<usize> {
        self.reap_failed();
        let (i, m) = self.best(prompt, max_reuse)?;
        if m <= beat {
            return None;
        }
        let path = self.index[i].path.clone();
        let t0 = std::time::Instant::now();
        let loaded = std::fs::File::open(&path)
            .map_err(|e| crate::Error::Io(e.to_string()))
            .and_then(|f| decode_state(std::io::BufReader::with_capacity(1 << 20, f), &self.fingerprint, model, kv_cfg, mtp_cfg))
            .and_then(|(st, _)| Ok((st.cache.export_shared_prefix()?, st.tokens, st.mtp)));
        match loaded {
            Ok((shared, tokens, mtp)) => {
                let now = SystemTime::now();
                if let Ok(f) = std::fs::File::options().write(true).open(&path) {
                    let _ = f.set_modified(now);
                }
                self.index[i].last_used = now;
                eprintln!("disk prompt cache: loaded {} ({} tokens, {m} usable) in {:.2?}", path.display(), tokens.len(), t0.elapsed());
                radix.insert_from_disk(tokens, shared, mtp, clock);
                Some(m)
            }
            Err(e) => {
                eprintln!("disk prompt cache: dropping unreadable {}: {e}", path.display());
                self.index.swap_remove(i);
                let _ = std::fs::remove_file(&path);
                None
            }
        }
    }

    /// Offer the entries published into the RAM cache this tick (see the module docs).
    pub(in crate::serve) fn drain_spills(&mut self, model: &LlamaModel, kv_cfg: KvCacheConfig, items: Vec<SpillItem>) {
        self.reap_failed();
        for (tokens, prefix, mtp) in items {
            // prefixes holding images stay in RAM (image ids are valid for one run)
            if tokens.len() < self.min_tokens || tokens.iter().any(|&t| crate::vision::media::is_media(t)) {
                continue;
            }
            let covered = self.index.iter().map(|e| e.match_len(&tokens, tokens.len())).max().unwrap_or(0);
            if tokens.len() - covered < self.min_tokens {
                continue;
            }
            if let Err(e) = self.spill_one(model, kv_cfg, tokens, &prefix, mtp) {
                eprintln!("disk prompt cache: spill failed: {e}");
            }
        }
    }

    fn spill_one(&mut self, model: &LlamaModel, kv_cfg: KvCacheConfig, tokens: Vec<u32>, prefix: &KvSharedPrefix, mtp: Option<(MtpState, Option<Array>)>) -> Result<()> {
        // MTP state does not make an entry prompt-exact: a shorter common-prefix hit gets the MTP
        // state cut to the hit from the RAM cache and re-derives its last hidden state.
        let stateless = !prefix.has_recurrent_state();
        let kind = if stateless { KIND_STATELESS } else { KIND_EXACT };
        let mut scratch = model.new_cache_with(kv_cfg)?;
        scratch.import_shared_prefix(prefix)?;
        let (bytes, _) = encode_state(Vec::new(), kind, &self.fingerprint, &tokens, &scratch, mtp.as_ref().map(|(ms, hc)| (ms, hc.as_ref())))?;
        drop(scratch);
        // the fingerprint hash keeps entries of different models sharing one directory apart
        let fp_hash = token_hash(&self.fingerprint.bytes().map(u32::from).collect::<Vec<u32>>());
        let path = self.dir.join(format!("{:08x}-{:016x}-{}.{EXT}", fp_hash as u32, token_hash(&tokens), tokens.len()));
        let size = bytes.len() as u64;
        // superseded: shorter stateless entries this stateless entry extends
        if stateless {
            let (gone, keep): (Vec<DiskEntry>, Vec<DiskEntry>) =
                self.index.drain(..).partition(|e| e.stateless && e.path != path && tokens.starts_with(&e.tokens));
            self.index = keep;
            for e in gone {
                let _ = std::fs::remove_file(&e.path);
            }
        }
        self.index.retain(|e| e.path != path);
        self.index.push(DiskEntry { path: path.clone(), tokens, stateless, bytes: size, last_used: SystemTime::now() });
        self.enforce_limit();
        let failed = Arc::clone(&self.failed);
        self.writers.push(std::thread::spawn(move || {
            let res = write_atomic(&path, |mut w| {
                w.write_all(&bytes).map_err(|e| crate::Error::Io(e.to_string()))?;
                w.flush().map_err(|e| crate::Error::Io(e.to_string()))?;
                Ok(size)
            });
            match res {
                Ok(_) => eprintln!("disk prompt cache: wrote {} ({:.1} MiB)", path.display(), size as f64 / (1024.0 * 1024.0)),
                Err(e) => {
                    eprintln!("disk prompt cache: write {} failed: {e}", path.display());
                    if let Ok(mut g) = failed.lock() {
                        g.push(path);
                    }
                }
            }
        }));
        Ok(())
    }

    /// Delete least-recently-used entries until the index fits `max_bytes` (never the newest).
    fn enforce_limit(&mut self) {
        if self.max_bytes == 0 {
            return;
        }
        while self.index.len() > 1 && self.index.iter().map(|e| e.bytes).sum::<u64>() > self.max_bytes {
            let last = self.index.len() - 1;
            let Some((i, _)) = self.index[..last].iter().enumerate().min_by_key(|(_, e)| e.last_used) else { break };
            let e = self.index.remove(i);
            let _ = std::fs::remove_file(&e.path);
        }
    }
}

impl Drop for DiskPromptCache {
    /// Finish pending background writes (a clean shutdown leaves complete files only).
    fn drop(&mut self) {
        for h in self.writers.drain(..) {
            let _ = h.join();
        }
    }
}
