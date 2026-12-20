"""Zero-dependency Python `ctypes` bindings for `rustmlx` (`librustmlx_capi`).

Exposes Tier-2 bit-exact Metal GPU & CPU reference tensors (`Array`), tokenizers (`Tokenizer`,
BPE / SentencePiece / WordPiece), causal decoders (`LlamaModel` + `KvCache`, sampled generation
with `SamplerParams`, LoRA adapters, `ExecMode`), and bidirectional encoders (`BertModel`: BERT &
`nomic-bert`).
"""

from __future__ import annotations

import ctypes
from ctypes import (
    POINTER,
    byref,
    c_bool,
    c_char,
    c_char_p,
    c_float,
    c_int32,
    c_size_t,
    c_ssize_t,
    c_uint32,
    c_uint64,
    c_void_p,
)
from enum import IntEnum
import os
from pathlib import Path
import sys
from typing import Iterable, Sequence

__all__ = [
    "RustMlxError",
    "Device",
    "Dtype",
    "Pooling",
    "ExecMode",
    "SamplerParams",
    "Array",
    "Tokenizer",
    "KvCache",
    "LlamaModel",
    "BertModel",
    "version",
]


class RustMlxError(RuntimeError):
    """Exception raised when a `librustmlx_capi` call returns a non-zero `rx_status_t`."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"[rx_status={status}] {message}")
        self.status = status
        self.message = message


class Device(IntEnum):
    GPU = 0
    CPU = 1


class Dtype(IntEnum):
    F32 = 0
    F16 = 1
    BF16 = 2
    U32 = 3


class Pooling(IntEnum):
    DEFAULT = -1
    NONE = 0
    MEAN = 1
    CLS = 2
    LAST = 3


class ExecMode(IntEnum):
    EXACT = 0
    FAST = 1


class SamplerParams(ctypes.Structure):
    """`rx_sampler_params_t`: the `SamplerChainParams` sampler chain plus seed (see `rustmlx.h`).

    Construct with keyword overrides of the library defaults, e.g.
    `SamplerParams(temperature=0.8, top_k=40, seed=7)`. `max_new_tokens`, stop tokens, DRY
    breakers and the DRY tokenizer are passed to `LlamaModel.generate` instead.
    """

    _fields_ = [
        ("struct_size", c_uint32),
        ("mirostat", c_uint32),
        ("seed", c_uint64),
        ("max_new_tokens", c_uint64),
        ("stop_tokens", POINTER(c_uint32)),
        ("stop_len", c_uint64),
        ("dry_tokenizer", c_uint64),
        ("dry_sequence_breakers", POINTER(c_char_p)),
        ("dry_sequence_breakers_len", c_uint64),
        ("temperature", c_float),
        ("top_k", c_uint32),
        ("top_p", c_float),
        ("min_keep", c_uint32),
        ("repeat_last_n", c_int32),
        ("repeat_penalty", c_float),
        ("frequency_penalty", c_float),
        ("presence_penalty", c_float),
        ("dry_multiplier", c_float),
        ("dry_base", c_float),
        ("dry_allowed_length", c_uint32),
        ("dry_penalty_last_n", c_int32),
        ("top_n_sigma", c_float),
        ("typical_p", c_float),
        ("min_p", c_float),
        ("xtc_probability", c_float),
        ("xtc_threshold", c_float),
        ("mirostat_tau", c_float),
        ("mirostat_eta", c_float),
        ("reserved", c_uint32),
    ]
    _PASSED_SEPARATELY = ("struct_size", "max_new_tokens", "stop_tokens", "stop_len", "dry_tokenizer",
                          "dry_sequence_breakers", "dry_sequence_breakers_len", "reserved")

    def __init__(self, **overrides: float) -> None:
        super().__init__()
        _check(_lib().rx_sampler_params_default(byref(self), ctypes.sizeof(self)))
        names = {f[0] for f in self._fields_}
        for key, value in overrides.items():
            if key not in names or key in self._PASSED_SEPARATELY:
                raise TypeError(f"SamplerParams has no settable field {key!r}")
            setattr(self, key, value)


def _default_lib_candidates() -> list[Path]:
    ext = ".dylib" if sys.platform == "darwin" else (".dll" if os.name == "nt" else ".so")
    prefix = "" if os.name == "nt" else "lib"
    name = f"{prefix}rustmlx_capi{ext}"
    out: list[Path] = []
    env = os.environ.get("RUSTMLX_CAPI_LIB")
    if env:
        out.append(Path(env))
    pkg_dir = Path(__file__).resolve().parent
    out.append(pkg_dir / name)
    # Workspace target/{release,debug} fallback when running directly from a git checkout
    repo_root = pkg_dir.parents[3]
    for profile in ("release", "debug"):
        out.append(repo_root / "target" / profile / name)
        out.append(repo_root / "target" / profile / "deps" / name)
    return out


def _bind_library() -> ctypes.CDLL:
    for candidate in _default_lib_candidates():
        if candidate.is_file():
            lib = ctypes.CDLL(str(candidate))
            _configure_signatures(lib)
            return lib
    searched = ", ".join(str(p) for p in _default_lib_candidates())
    raise FileNotFoundError(
        f"Could not locate librustmlx_capi shared library (set RUSTMLX_CAPI_LIB; searched: {searched})"
    )


def _configure_signatures(lib: ctypes.CDLL) -> None:
    u64_p = POINTER(c_uint64)
    sz_p = POINTER(c_size_t)
    i32_p = POINTER(c_int32)
    f32_p = POINTER(c_float)
    u32_p = POINTER(c_uint32)

    specs = [
        ("rx_version", [], c_char_p),
        ("rx_last_error", [], c_char_p),
        ("rx_clear_error", [], None),
        ("rx_array_from_f32", [f32_p, c_size_t, sz_p, c_size_t, c_int32, u64_p], c_int32),
        ("rx_array_from_u32", [u32_p, c_size_t, sz_p, c_size_t, c_int32, u64_p], c_int32),
        ("rx_array_eval", [c_uint64], c_int32),
        ("rx_array_ndim", [c_uint64, sz_p], c_int32),
        ("rx_array_size", [c_uint64, sz_p], c_int32),
        ("rx_array_dtype", [c_uint64, i32_p], c_int32),
        ("rx_array_device", [c_uint64, i32_p], c_int32),
        ("rx_array_shape", [c_uint64, sz_p, c_size_t], c_int32),
        ("rx_array_astype", [c_uint64, c_int32, u64_p], c_int32),
        ("rx_array_to_device", [c_uint64, c_int32, u64_p], c_int32),
        ("rx_array_to_f32", [c_uint64, f32_p, c_size_t], c_int32),
        ("rx_array_to_bits", [c_uint64, u32_p, c_size_t], c_int32),
        ("rx_array_free", [c_uint64], c_int32),
        ("rx_array_add", [c_uint64, c_uint64, u64_p], c_int32),
        ("rx_array_mul", [c_uint64, c_uint64, u64_p], c_int32),
        ("rx_array_matmul", [c_uint64, c_uint64, u64_p], c_int32),
        ("rx_array_softmax", [c_uint64, c_ssize_t, u64_p], c_int32),
        ("rx_array_rms_norm", [c_uint64, c_uint64, c_float, u64_p], c_int32),
        ("rx_array_layer_norm", [c_uint64, c_uint64, c_uint64, c_float, u64_p], c_int32),
        ("rx_array_swiglu", [c_uint64, c_uint64, u64_p], c_int32),
        ("rx_tokenizer_from_file", [c_char_p, u64_p], c_int32),
        ("rx_tokenizer_from_json", [c_char_p, c_size_t, u64_p], c_int32),
        ("rx_tokenizer_from_gguf", [c_char_p, u64_p], c_int32),
        ("rx_tokenizer_vocab_size", [c_uint64, sz_p], c_int32),
        ("rx_tokenizer_encode", [c_uint64, c_char_p, c_size_t, c_bool, u32_p, c_size_t, sz_p], c_int32),
        ("rx_tokenizer_decode", [c_uint64, u32_p, c_size_t, c_bool, POINTER(c_char), c_size_t, sz_p], c_int32),
        ("rx_tokenizer_free", [c_uint64], c_int32),
        ("rx_model_load_safetensors", [c_char_p, c_int32, u64_p], c_int32),
        ("rx_model_load_gguf", [c_char_p, c_int32, u64_p], c_int32),
        ("rx_model_vocab_size", [c_uint64, sz_p], c_int32),
        ("rx_model_hidden_size", [c_uint64, sz_p], c_int32),
        ("rx_cache_new", [c_uint64, u64_p], c_int32),
        ("rx_cache_len", [c_uint64, sz_p], c_int32),
        ("rx_cache_free", [c_uint64], c_int32),
        ("rx_model_forward", [c_uint64, c_uint64, u32_p, c_size_t, c_bool, u64_p], c_int32),
        (
            "rx_model_generate_greedy",
            [c_uint64, u32_p, c_size_t, c_size_t, u32_p, c_size_t, u32_p, c_size_t, sz_p],
            c_int32,
        ),
        ("rx_sampler_params_default", [c_void_p, c_size_t], c_int32),
        ("rx_model_generate", [c_uint64, u32_p, c_size_t, c_void_p, u32_p, c_size_t, sz_p], c_int32),
        ("rx_model_lora_load", [c_uint64, c_char_p], c_int32),
        ("rx_model_lora_detach", [c_uint64, POINTER(c_bool)], c_int32),
        ("rx_model_has_lora", [c_uint64, POINTER(c_bool)], c_int32),
        ("rx_model_set_exec_mode", [c_uint64, c_int32], c_int32),
        ("rx_model_exec_mode", [c_uint64, i32_p], c_int32),
        ("rx_model_free", [c_uint64], c_int32),
        ("rx_bert_load_safetensors", [c_char_p, c_int32, u64_p], c_int32),
        ("rx_bert_load_gguf", [c_char_p, c_int32, u64_p], c_int32),
        ("rx_bert_embedding_dim", [c_uint64, sz_p], c_int32),
        ("rx_bert_forward", [c_uint64, u32_p, c_size_t, u64_p], c_int32),
        ("rx_bert_embed", [c_uint64, u32_p, c_size_t, c_int32, c_size_t, c_bool, u64_p], c_int32),
        ("rx_bert_free", [c_uint64], c_int32),
    ]
    for fn_name, argtypes, restype in specs:
        fn = getattr(lib, fn_name)
        fn.argtypes = argtypes
        fn.restype = restype


_LIB: ctypes.CDLL | None = None


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _bind_library()
    return _LIB


def _check(status: int) -> None:
    if status != 0:
        raw = _lib().rx_last_error()
        msg = raw.decode("utf-8", errors="replace") if raw else "unknown error"
        raise RustMlxError(status, msg)


def version() -> str:
    raw = _lib().rx_version()
    return raw.decode("utf-8") if raw else ""


class Array:
    """Lazy Tier-2 bit-exact tensor backed by a `librustmlx_capi` handle."""

    def __init__(self, handle: int) -> None:
        self._handle = int(handle)

    @classmethod
    def from_f32(cls, values: Sequence[float], shape: Sequence[int], device: Device = Device.GPU) -> Array:
        c_vals = (c_float * len(values))(*values)
        c_shape = (c_size_t * len(shape))(*shape)
        out = c_uint64(0)
        _check(_lib().rx_array_from_f32(c_vals, len(values), c_shape, len(shape), int(device), byref(out)))
        return cls(out.value)

    @classmethod
    def from_u32(cls, values: Sequence[int], shape: Sequence[int], device: Device = Device.GPU) -> Array:
        c_vals = (c_uint32 * len(values))(*values)
        c_shape = (c_size_t * len(shape))(*shape)
        out = c_uint64(0)
        _check(_lib().rx_array_from_u32(c_vals, len(values), c_shape, len(shape), int(device), byref(out)))
        return cls(out.value)

    def close(self) -> None:
        if self._handle != 0:
            h, self._handle = self._handle, 0
            _lib().rx_array_free(h)

    def __del__(self) -> None:
        if getattr(self, "_handle", 0) != 0 and _LIB is not None:
            h, self._handle = self._handle, 0
            _LIB.rx_array_free(h)

    def __enter__(self) -> Array:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def eval(self) -> Array:
        _check(_lib().rx_array_eval(self._handle))
        return self

    @property
    def ndim(self) -> int:
        n = c_size_t(0)
        _check(_lib().rx_array_ndim(self._handle, byref(n)))
        return int(n.value)

    @property
    def size(self) -> int:
        n = c_size_t(0)
        _check(_lib().rx_array_size(self._handle, byref(n)))
        return int(n.value)

    @property
    def dtype(self) -> Dtype:
        d = c_int32(0)
        _check(_lib().rx_array_dtype(self._handle, byref(d)))
        return Dtype(d.value)

    @property
    def device(self) -> Device:
        d = c_int32(0)
        _check(_lib().rx_array_device(self._handle, byref(d)))
        return Device(d.value)

    @property
    def shape(self) -> tuple[int, ...]:
        nd = self.ndim
        buf = (c_size_t * nd)()
        _check(_lib().rx_array_shape(self._handle, buf, nd))
        return tuple(int(buf[i]) for i in range(nd))

    def astype(self, dtype: Dtype) -> Array:
        out = c_uint64(0)
        _check(_lib().rx_array_astype(self._handle, int(dtype), byref(out)))
        return Array(out.value)

    def on(self, device: Device) -> Array:
        out = c_uint64(0)
        _check(_lib().rx_array_to_device(self._handle, int(device), byref(out)))
        return Array(out.value)

    def to_list(self) -> list[float]:
        sz = self.size
        buf = (c_float * sz)()
        _check(_lib().rx_array_to_f32(self._handle, buf, sz))
        return [float(buf[i]) for i in range(sz)]

    def to_bits(self) -> list[int]:
        sz = self.size
        buf = (c_uint32 * sz)()
        _check(_lib().rx_array_to_bits(self._handle, buf, sz))
        return [int(buf[i]) for i in range(sz)]

    def __add__(self, other: Array) -> Array:
        out = c_uint64(0)
        _check(_lib().rx_array_add(self._handle, other._handle, byref(out)))
        return Array(out.value)

    def __mul__(self, other: Array) -> Array:
        out = c_uint64(0)
        _check(_lib().rx_array_mul(self._handle, other._handle, byref(out)))
        return Array(out.value)

    def __matmul__(self, other: Array) -> Array:
        return self.matmul(other)

    def matmul(self, other: Array) -> Array:
        out = c_uint64(0)
        _check(_lib().rx_array_matmul(self._handle, other._handle, byref(out)))
        return Array(out.value)

    def softmax(self, axis: int = -1) -> Array:
        out = c_uint64(0)
        _check(_lib().rx_array_softmax(self._handle, axis, byref(out)))
        return Array(out.value)

    def rms_norm(self, weight: Array, eps: float = 1e-5) -> Array:
        out = c_uint64(0)
        _check(_lib().rx_array_rms_norm(self._handle, weight._handle, eps, byref(out)))
        return Array(out.value)

    def layer_norm(self, weight: Array, bias: Array, eps: float = 1e-12) -> Array:
        out = c_uint64(0)
        _check(_lib().rx_array_layer_norm(self._handle, weight._handle, bias._handle, eps, byref(out)))
        return Array(out.value)

    @staticmethod
    def swiglu(gate: Array, up: Array) -> Array:
        out = c_uint64(0)
        _check(_lib().rx_array_swiglu(gate._handle, up._handle, byref(out)))
        return Array(out.value)


class Tokenizer:
    """Hugging Face (`tokenizer.json`) or GGUF tokenizer (BPE, SPM-BPE, or WordPiece)."""

    def __init__(self, handle: int) -> None:
        self._handle = int(handle)

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> Tokenizer:
        out = c_uint64(0)
        _check(_lib().rx_tokenizer_from_file(os.fsencode(path), byref(out)))
        return cls(out.value)

    @classmethod
    def from_json(cls, json_text: str) -> Tokenizer:
        raw = json_text.encode("utf-8")
        out = c_uint64(0)
        _check(_lib().rx_tokenizer_from_json(raw, len(raw), byref(out)))
        return cls(out.value)

    @classmethod
    def from_gguf(cls, path: str | os.PathLike[str]) -> Tokenizer:
        out = c_uint64(0)
        _check(_lib().rx_tokenizer_from_gguf(os.fsencode(path), byref(out)))
        return cls(out.value)

    def close(self) -> None:
        if self._handle != 0:
            h, self._handle = self._handle, 0
            _lib().rx_tokenizer_free(h)

    def __del__(self) -> None:
        if getattr(self, "_handle", 0) != 0 and _LIB is not None:
            h, self._handle = self._handle, 0
            _LIB.rx_tokenizer_free(h)

    @property
    def vocab_size(self) -> int:
        n = c_size_t(0)
        _check(_lib().rx_tokenizer_vocab_size(self._handle, byref(n)))
        return int(n.value)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        raw = text.encode("utf-8")
        need = c_size_t(0)
        _check(_lib().rx_tokenizer_encode(self._handle, raw, len(raw), add_special_tokens, None, 0, byref(need)))
        buf = (c_uint32 * need.value)()
        _check(_lib().rx_tokenizer_encode(self._handle, raw, len(raw), add_special_tokens, buf, need.value, byref(need)))
        return [int(buf[i]) for i in range(need.value)]

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        seq = list(ids)
        c_ids = (c_uint32 * len(seq))(*seq)
        need = c_size_t(0)
        _check(_lib().rx_tokenizer_decode(self._handle, c_ids, len(seq), skip_special_tokens, None, 0, byref(need)))
        buf = (c_char * max(need.value, 1))()
        _check(
            _lib().rx_tokenizer_decode(
                self._handle, c_ids, len(seq), skip_special_tokens, buf, need.value, byref(need)
            )
        )
        return ctypes.string_at(buf, need.value).decode("utf-8", errors="replace")


class KvCache:
    """KV / recurrent state cache associated with a `LlamaModel`."""

    def __init__(self, handle: int) -> None:
        self._handle = int(handle)

    def close(self) -> None:
        if self._handle != 0:
            h, self._handle = self._handle, 0
            _lib().rx_cache_free(h)

    def __del__(self) -> None:
        if getattr(self, "_handle", 0) != 0 and _LIB is not None:
            h, self._handle = self._handle, 0
            _LIB.rx_cache_free(h)

    def __len__(self) -> int:
        n = c_size_t(0)
        _check(_lib().rx_cache_len(self._handle, byref(n)))
        return int(n.value)


class LlamaModel:
    """Causal decoder model (Llama, Qwen2/3/3.5/4, Mixtral, Phi-4, Gemma 4, etc.)."""

    def __init__(self, handle: int) -> None:
        self._handle = int(handle)

    @classmethod
    def load_safetensors(cls, directory: str | os.PathLike[str], device: Device = Device.GPU) -> LlamaModel:
        out = c_uint64(0)
        _check(_lib().rx_model_load_safetensors(os.fsencode(directory), int(device), byref(out)))
        return cls(out.value)

    @classmethod
    def load_gguf(cls, path: str | os.PathLike[str], device: Device = Device.GPU) -> LlamaModel:
        out = c_uint64(0)
        _check(_lib().rx_model_load_gguf(os.fsencode(path), int(device), byref(out)))
        return cls(out.value)

    def close(self) -> None:
        if self._handle != 0:
            h, self._handle = self._handle, 0
            _lib().rx_model_free(h)

    def __del__(self) -> None:
        if getattr(self, "_handle", 0) != 0 and _LIB is not None:
            h, self._handle = self._handle, 0
            _LIB.rx_model_free(h)

    @property
    def vocab_size(self) -> int:
        n = c_size_t(0)
        _check(_lib().rx_model_vocab_size(self._handle, byref(n)))
        return int(n.value)

    @property
    def hidden_size(self) -> int:
        n = c_size_t(0)
        _check(_lib().rx_model_hidden_size(self._handle, byref(n)))
        return int(n.value)

    def new_cache(self) -> KvCache:
        out = c_uint64(0)
        _check(_lib().rx_cache_new(self._handle, byref(out)))
        return KvCache(out.value)

    def forward(self, tokens: Sequence[int], cache: KvCache, last_only: bool = True) -> Array:
        c_toks = (c_uint32 * len(tokens))(*tokens)
        out = c_uint64(0)
        _check(_lib().rx_model_forward(self._handle, cache._handle, c_toks, len(tokens), last_only, byref(out)))
        return Array(out.value)

    def generate_greedy(
        self, prompt: Sequence[int], max_new_tokens: int, stop_tokens: Sequence[int] = ()
    ) -> list[int]:
        c_pr = (c_uint32 * len(prompt))(*prompt)
        c_st = (c_uint32 * len(stop_tokens))(*stop_tokens)
        out_buf = (c_uint32 * max(max_new_tokens, 1))()
        out_len = c_size_t(0)
        _check(
            _lib().rx_model_generate_greedy(
                self._handle,
                c_pr,
                len(prompt),
                max_new_tokens,
                c_st,
                len(stop_tokens),
                out_buf,
                max_new_tokens,
                byref(out_len),
            )
        )
        return [int(out_buf[i]) for i in range(out_len.value)]

    def generate(
        self,
        prompt: Sequence[int],
        max_new_tokens: int,
        params: SamplerParams | None = None,
        stop_tokens: Sequence[int] = (),
        dry_tokenizer: Tokenizer | None = None,
        dry_sequence_breakers: Sequence[str] | None = None,
    ) -> list[int]:
        """Sampled generation (`rx_model_generate`): equal to the Rust
        `LlamaModel::generate_with_sampler` for the same parameters and seed."""
        p = SamplerParams()
        if params is not None:
            ctypes.memmove(byref(p), byref(params), ctypes.sizeof(p))
        c_st = (c_uint32 * len(stop_tokens))(*stop_tokens)
        p.max_new_tokens, p.stop_tokens, p.stop_len = max_new_tokens, c_st, len(stop_tokens)
        p.dry_tokenizer = dry_tokenizer._handle if dry_tokenizer is not None else 0
        c_br = None
        if dry_sequence_breakers is not None:
            raw = [b.encode("utf-8") for b in dry_sequence_breakers]
            c_br = (c_char_p * max(len(raw), 1))(*raw)
            p.dry_sequence_breakers, p.dry_sequence_breakers_len = c_br, len(raw)
        c_pr = (c_uint32 * len(prompt))(*prompt)
        out_buf = (c_uint32 * max(max_new_tokens, 1))()
        out_len = c_size_t(0)
        _check(_lib().rx_model_generate(self._handle, c_pr, len(prompt), byref(p), out_buf, max_new_tokens, byref(out_len)))
        del c_st, c_br
        return [int(out_buf[i]) for i in range(out_len.value)]

    def load_lora(self, path: str | os.PathLike[str]) -> None:
        """Attach a PEFT adapter directory or GGUF LoRA file (replacing any attached adapter)."""
        _check(_lib().rx_model_lora_load(self._handle, os.fsencode(path)))

    def detach_lora(self) -> bool:
        """Detach the adapter, restoring the base weights; returns whether one was attached."""
        was = c_bool(False)
        _check(_lib().rx_model_lora_detach(self._handle, byref(was)))
        return bool(was.value)

    @property
    def has_lora(self) -> bool:
        has = c_bool(False)
        _check(_lib().rx_model_has_lora(self._handle, byref(has)))
        return bool(has.value)

    @property
    def exec_mode(self) -> ExecMode:
        m = c_int32(0)
        _check(_lib().rx_model_exec_mode(self._handle, byref(m)))
        return ExecMode(m.value)

    @exec_mode.setter
    def exec_mode(self, mode: ExecMode) -> None:
        _check(_lib().rx_model_set_exec_mode(self._handle, int(mode)))


class BertModel:
    """Bidirectional BERT / `nomic-bert` encoder model."""

    def __init__(self, handle: int) -> None:
        self._handle = int(handle)

    @classmethod
    def load_safetensors(cls, directory: str | os.PathLike[str], device: Device = Device.GPU) -> BertModel:
        out = c_uint64(0)
        _check(_lib().rx_bert_load_safetensors(os.fsencode(directory), int(device), byref(out)))
        return cls(out.value)

    @classmethod
    def load_gguf(cls, path: str | os.PathLike[str], device: Device = Device.GPU) -> BertModel:
        out = c_uint64(0)
        _check(_lib().rx_bert_load_gguf(os.fsencode(path), int(device), byref(out)))
        return cls(out.value)

    def close(self) -> None:
        if self._handle != 0:
            h, self._handle = self._handle, 0
            _lib().rx_bert_free(h)

    def __del__(self) -> None:
        if getattr(self, "_handle", 0) != 0 and _LIB is not None:
            h, self._handle = self._handle, 0
            _LIB.rx_bert_free(h)

    @property
    def embedding_dim(self) -> int:
        n = c_size_t(0)
        _check(_lib().rx_bert_embedding_dim(self._handle, byref(n)))
        return int(n.value)

    def forward(self, tokens: Sequence[int]) -> Array:
        c_toks = (c_uint32 * len(tokens))(*tokens)
        out = c_uint64(0)
        _check(_lib().rx_bert_forward(self._handle, c_toks, len(tokens), byref(out)))
        return Array(out.value)

    def embed(
        self,
        tokens: Sequence[int],
        pooling: Pooling = Pooling.DEFAULT,
        truncate_dim: int = 0,
        normalize: bool = True,
    ) -> Array:
        c_toks = (c_uint32 * len(tokens))(*tokens)
        out = c_uint64(0)
        _check(
            _lib().rx_bert_embed(
                self._handle,
                c_toks,
                len(tokens),
                int(pooling),
                int(truncate_dim),
                bool(normalize),
                byref(out),
            )
        )
        return Array(out.value)
