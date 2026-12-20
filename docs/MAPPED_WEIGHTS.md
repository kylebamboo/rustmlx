# Weights used in place from the mapped file

A GGUF load used to copy every block-quantised tensor into new anonymous memory (a repack), so a 72 GB model
held 72 GB of anonymous memory next to its page cache: it loaded in minutes and, on a 96 GB machine, swapped. Q4_K
tensors are now **the file's own bytes** ([QUANT_LAYOUT.md](QUANT_LAYOUT.md)), so the mapped file serves as the weight:
no copy, no load time, the pages are clean file pages (resident on demand, shared with the page cache, evictable
under pressure, not part of the process footprint).

## What is used in place

| Tensor | In place? |
|---|---|
| Q4_K matrices and expert stacks (`[E, N, K]`, one tensor of the file) | yes, unless the loader stacks them (below) |
| F32 / F16 / BF16 tensors | yes (as before), when aligned |
| Q6_K, Q5_K, Q8_0, Q4_0 ... | no: repacked into planes (anonymous memory, the file pages of the range released); each format moves here when its stored words become the file's bytes |
| Q4_K rows that must be permuted at load (Llama `attn_q` / `attn_k` un-permute, Qwen3.5 tiled value heads) | no: copied |
| `Linear::fuse` stacks (fused QKV, gate/up of a dense layer) and legacy per-expert tensors stacked into one | no: a stack of tensors that sit apart in the file is a copy by construction (Qwen3-8B Q4_K_M: 2.5 of its 4.7 GiB) |
| Fused `ffn_gate_up_exps` (`[E, 2I, D]`, gate rows then up rows per expert; Mistral Small 4, Gemma 4 MoE) | yes, Q4_K: gate and up are row ranges of every expert of the one stack (`GgufWeight::try_split_expert_rows`), read by the gathered kernels with an expert stride (below); other formats are split by a byte copy |

A weight is `GgufWeight` over `Array`s; for a mapped tensor the array is a view of the file's `Storage` at an element
offset (`FileImage::words_view`), exactly as the float tensors have always been. The whole file is one Metal buffer
(`newBufferWithBytesNoCopy` over the page-aligned private mapping; `maxBufferLength` is 62.6 GB on an M3 Ultra, so
the 39 GB and 33 GB shards of a split GGUF each fit); the kernels bind a tensor by byte offset, but every element-indexed array operation (slice, concatenate, copy) counts in
32-bit words, so a tensor must lie within the first 2^32 words (16 GiB) of its file to be a view. Requirements for a tensor to be used in place, otherwise it is copied and counted as owned:

- the file is one shared buffer (not larger than the device's largest buffer, not read in pieces);
- the tensor ends within the first 2^32 words (16 GiB) of the file: element indices are 32-bit, and a view further in could not be concatenated, sliced or copied, so it is repacked. Mistral Small 4 Q4_K_M (39 GB and 33 GB shards): **only 25.7 GB of its 72.6 GB stay mapped**, the Q4_K inside the first 16 GiB of each shard (11.8 GB in shard 1, 13.9 GB in shard 2, the first 16 GiB of each) and 29.0 GB of Q4_K, mostly the later layers' fused gate/up stacks, are copied, next to 18 GB of other formats; a window per buffer would lift this;
- the tensor starts on a 16-byte boundary of the file (the kernels load a super-block's header words as one 16-byte
  vector; the default GGUF alignment is 32, and the `Q4_K` row size 144 is a multiple of 16, so every row and every
  expert keeps it);
- rows were not permuted (no `owned_raw`).

Everything else that consumes a weight sees the same arrays as before: slicing and row gathers are views or copies as
they were; `Linear::fuse`, the CPU executors, the T2 and T1 kernels, MoE gathers, MTP, tensor splits, abliterate and
LoRA / DoRA read it (LoRA keeps the base frozen: an adapter never writes into a weight; a merge builds new arrays).
Results are bit for bit those of the repacked load: `tests/q4k_layout.rs` and `tests/q4k_fast_golden.rs` pin every
consumer (hashes recorded before the layout change), `tests/mapped_q4k.rs` loads a Q4_K GGUF both in place and through
the copying path (a file split into more than one buffer) and compares logits on GPU and CPU, and greedy generation of
Qwen3-8B Q4_K_M and GLM-4.7-Flash UD-Q4_K_XL (`--exact` and the default tier) produces the same text as the build before.

### Fused gate/up expert stacks

`try_split_expert_rows(&[I, I])` returns two `[E, I, K]` weights whose planes are the stack's storage. The gathered
GGUF kernels (T2 `gather_gguf_*`, T1 `t1_moe_gguf_*` including the bucketed and the fused-activation kernels, the
transposed product of the autodiff, the CPU executor) take the expert stride in rows from the weight's array strides
(`GatherParams::w_es`, 0 = the expert's own rows) and offset expert `e` by `e * stride` rows; the up half starts `I` rows
in through the buffer offset. Everything else that reads such a weight's planes (`planes()`, `try_dequantize`: LoRA
and DoRA merges, abliterate, per-expert reads) gets contiguous planes copied once from the rows and kept: the copy is
paid only by a consumer that needs it, never by the decode and prefill kernels. `tests/q4k_expert_views.rs` compares a
view with the separately built gate and up weights, bit for bit, on the decode, bucketed and prefill row counts of
both tiers, the fused SwiGLU, dequantisation, the autodiff and a move to the CPU stream, on GPU and CPU (reverting
the stride in either the Metal dispatch or the CPU executor fails it).

## Accounting

| Quantity | Meaning |
|---|---|
| `alloc::owned_bytes()` | buffers this process owns: repacked or copied weights, KV, activations |
| `alloc::mapped_bytes()` | the mapped weight files (whole files, page-rounded), part of `live_bytes()` |
| `LlamaModel::weight_bytes_split()` | `(owned, mapped)` weight bytes of one model; `weight_bytes()` is their sum |

`weight_bytes()` counts, for a mapped file, the bytes of the tensors the model views (deduplicated by storage and
offset), not the file: a tensor that was repacked or fused out of the file no longer counts, so the file's unused
rest is not counted twice (counting the whole file next to the tensors copied out of it gave 8.9 GB for Qwen3-8B Q4_K_M, whose weights are 5.0 GB). `check_memory` (the context
check of `generate` and `serve`, 90 % of the recommended working set), `--slots auto` and the router's memory-budget
reservations use `weight_bytes()`: mapped bytes count in full, because the
decode step reads them all, but they are resident on demand: a model whose weights exceed the free memory runs by
paging (slowly) instead of failing at load. `batch_prefill.rs` sized its chunk ceiling from `alloc::live_bytes()`, which counted every mapped file whole; it now uses the
owned bytes of the process plus `alloc::mapped_view_bytes()`, a process-wide count of the quantised weights viewed in place
by every loaded model (registered when a weight is made, released with its last clone), or this model's own mapped
bytes if more, so several mapped models in a router add up. A router that evicts a
model drops its `Storage`: the mapping is unmapped and its pages leave the process; they stay in the page cache until
the OS needs the memory.

## Loading flags

| Flag | Effect |
|---|---|
| (default) | map each weight file privately; first touch of a weight reads its pages from the file |
| `--prefetch` | after opening a GGUF, `madvise(MADV_WILLNEED)` over all of its tensor data: the kernel reads the file into the page cache in the background, sequentially. Advisory, never waits; it evicts other cached files if the weights do not fit |
| `--no-mmap` | read each weight file into page-aligned anonymous memory instead of mapping it (`rustmlx::set_map_weight_files(false)`); the image is the loaders' only source (the file is not mapped at all), every tensor is copied or repacked out of it as the load did before tensors were used in place, and the image is freed when loading ends: nothing reads the file afterwards, the steady memory is the weights, the load peaks near twice the file (Qwen3-8B Q4_K_M: 4.7 GiB owned afterwards, footprint peak 10.5 GB) |

Metadata-only opens (`Gguf::open_header_only`: the router's memory estimates, the encoder architecture sniff) map the file and touch only the header whatever these flags say, so a router config of many GGUFs reads and prefetches only the models it loads. Both flags are on `rustmlx generate`, `rustmlx serve` (single model, router and `--models-config`) and `rustmlx eval-ppl`;
`rustmlx::set_prefetch_weight_files` / `set_map_weight_files` are the library switches.

## Safety

- The mapping is `MAP_PRIVATE`: a write by the process would land in an anonymous copy-on-write page and never reach
  the file. The loaders and kernels never write to a weight (verified by `tests/mapped_q4k.rs`, which hashes the file
  before and after a load and two forward passes). The read-only view the loaders parse from is `PROT_READ`.
- **A file that is truncated, deleted from a volume that goes away, or overwritten in place while a model is loaded
  breaks the model.** Truncation or an unplugged volume raises `SIGBUS` in the first thread that touches a missing page
  (a GPU read of an unavailable page of a no-copy buffer is a device fault: a failed command buffer or a killed
  process); an in-place rewrite silently changes weights the process has not copied yet. The workspace's own writers
  replace files by rename, which leaves a mapping intact; `rm` of a mapped file is safe (the inode lives until unmapped).
- **Models on an external, network or removable volume: use `--no-mmap`** (or copy the file to the internal disk).
  Mapped weights are read lazily for as long as the process runs, so a disconnected volume kills a server hours after
  it loaded; `--no-mmap` reads the file once at load (a disconnect then fails the load with an I/O error). The
  file is never mapped in this mode, so a volume lost during the load is an I/O error and nothing touches it afterwards. Cost: the
  weights as anonymous memory the OS cannot drop, and at load the image plus the copies at once (about twice the
  file): a model over half the memory cannot load this way.
- Memory is never wired (`mlock` is not used): mapped weights can be paged out and read again under pressure, which is
  the designed behaviour; a model larger than the available memory is slow, not refused.

## Measurements

M3 Ultra 96 GB, shared machine (load average 8 to 13, other agents running), release builds of the commit before and after,
interleaved runs, `/usr/bin/time -l`, load plus 128 (Qwen3) or 64 (GLM) greedy tokens, `RX_STATS=1`:

| Model | | load | peak footprint | max RSS | decode tok/s | weights counted |
|---|---|---|---|---|---|
| Qwen3-8B Q4_K_M (4.9 GiB) | before | 1.2 to 1.6 s | 5.62 GB | 5.12 GB | 59.8 to 75.5 (best 75.5) | 4.7 GiB owned |
| | after | 0.73 to 1.08 s | 4.42 GB | 1.46 GB | 58.7 to 76.1 (best 76.1) | 3.57 owned + 1.12 mapped |
| GLM-4.7-Flash UD-Q4_K_XL (15.2 GiB, MoE) | before | 13.9, 23.6 s | 18.99 GB | 17.3, 8.5 GB | 45.8, 44.0 | 16.97 GiB owned |
| | after | 6.8, 3.9 s | 4.09 GB | 2.46 GB | 45.7, 50.6 | 3.14 owned + mapped experts |

The footprint falls by the size of the Q4_K tensors that are not fused (Qwen3-8B: embedding, `o_proj`, `down_proj`
= 1.2 GB; the experts of a MoE are the bulk and are all unfused). Greedy text equals the build before in every run.

## A model larger than the free memory

Mapping removes the second copy and the load-time repack; it does not make the GPU read weights it has not been
given. The GPU takes no page faults: a mapped buffer that a command buffer binds is paged in and wired before the
command buffer runs, so a decode step needs every weight it binds resident, mapped or not. What the mapping changes
is who holds them: clean file pages (evictable once the process is idle, no swap writes for weights, no repack copy
next to the page cache) instead of dirty anonymous pages. A 73 GB model (Mistral Small 4 Q4_K_M, 72.97 GB counted)
therefore needs about 73 GB free while it decodes, as with any engine that maps the file. Observed on the shared
96 GB machine with other processes holding 30 to 45 GB wired (test runs of other work): the system wired memory rose
from 42 to 78 GB during our prefill, swap-ins ran at about 0.3 GB/s and the first prefill had not finished after 7
minutes; the run was stopped to not disturb the other work, so no decode number exists for this model on this build.
The load itself took 62.7 s (the build before: 201 s), and the model was not refused: `check_memory` counts the
mapped weights (72.97 GB) against 90 % of the recommended working set (75.1 GB), which leaves 2.1 GB of KV cache.

## What remains

- **Q6_K and Q5_K stay repacked** (checked against the merged interleaved layouts of [QUANT_LAYOUT.md](QUANT_LAYOUT.md)): their rows are not the file's blocks (Q6_K: 53 words = 212 bytes against the file's 210-byte `ql[128] qh[64] scales[16] d`, with the high pairs and scales regrouped into header words and the quants nibble-split; Q5_K: the fifth bits regrouped into 8 words and the quants nibble-split), so `verbatim()` is false for them. A mapped Q6_K path needs rows that are the file's 210-byte blocks, i.e. kernels reading blocks that are only 2-byte aligned (`ql` low nibbles and `qh` pairs extracted per element, `d` at the block's end). Mistral Small 4's 31 GB of `down_exps` are Q6_K: they are what a mapped Q6_K would add to the mapped bytes.
- **Q8_0 and the other formats** are repacked until their stored words are the file's bytes (the same
  change as Q4_K: `GgufFormat::verbatim()` names it, a format that has it is mapped by `Gguf::mapped_weight`
  with no loader change; `interleaved()` alone, rows in one array but repacked, does not map). Q4_K_M files carry Q6_K for `output`, half of `attn_v` / `ffn_down`; Q5_K and Q8_0 hold
  the attention and shared experts of a Mistral Small 4 file.
- **Fused tensors.** The decode projection fusions (QKV, dense gate/up) copy their parts; an activation or matvec kernel
  that took two or three weight buffers would keep the parts in the file.
- First-token latency on a cold, large mapped model is the read of the experts it touches (random-ish): `--prefetch`
  starts the sequential read at open.
