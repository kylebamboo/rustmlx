#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::models::*;
use super::*;
use std::ffi::CStr;

fn last_err_str() -> String {
    // SAFETY: `rx_last_error()` always returns a valid NUL-terminated thread-local or static string.
    unsafe { CStr::from_ptr(rx_last_error()).to_str().unwrap().to_string() }
}

#[test]
fn handle_safety_null_guards_and_gpu_cpu_bit_parity() {
    // SAFETY: `rx_version` returns a static NUL-terminated string.
    let ver = unsafe { CStr::from_ptr(rx_version()).to_str().unwrap() };
    assert_eq!(ver, env!("CARGO_PKG_VERSION"));

    // Forged, zero, and double-freed handles fail cleanly with RX_ERR_INVALID_HANDLE (never UB)
    assert_eq!(rx_array_eval(0), RX_ERR_INVALID_HANDLE);
    assert!(last_err_str().contains("null handle"));
    assert_eq!(rx_array_free(999_999_999), RX_ERR_INVALID_HANDLE);

    // Null pointer guards
    let mut h: u64 = 0;
    let dims = [2usize, 3];
    // SAFETY: Testing intentional null `data` pointer rejection with non-zero length.
    assert_eq!(unsafe { rx_array_from_f32(std::ptr::null(), 6, dims.as_ptr(), 2, 0, &mut h) }, RX_ERR_INVALID_ARGUMENT);
    let vals_a = [1.0f32, -2.0, 0.5, 3.0, -1.5, 2.25];
    let vals_b = [0.25f32, 1.5, -0.5, 2.0, 0.75, -1.25];
    assert_eq!(
        // SAFETY: Testing intentional null `out_handle` rejection.
        unsafe { rx_array_from_f32(vals_a.as_ptr(), 6, dims.as_ptr(), 2, 0, std::ptr::null_mut()) },
        RX_ERR_INVALID_ARGUMENT
    );

    // GPU == CPU bit parity through the C ABI across matmul, layer_norm, softmax, and swiglu
    let run_on = |dev: i32| -> Vec<u32> {
        let (mut a, mut b, mut b_t, mut mm, mut w, mut bi, mut ln, mut sm, mut sg) =
            (0u64, 0, 0, 0, 0, 0, 0, 0, 0);
        let dims_bt = [3usize, 2];
        let dims_w = [2usize];
        let w_vals = [1.25f32, 0.85];
        let bi_vals = [0.1f32, -0.2];
        // SAFETY: All slices and output pointers are valid local stack variables with matching lengths.
        unsafe {
            assert_eq!(rx_array_from_f32(vals_a.as_ptr(), 6, dims.as_ptr(), 2, dev, &mut a), RX_OK);
            assert_eq!(rx_array_from_f32(vals_b.as_ptr(), 6, dims.as_ptr(), 2, dev, &mut b), RX_OK);
            assert_eq!(rx_array_from_f32(vals_b.as_ptr(), 6, dims_bt.as_ptr(), 2, dev, &mut b_t), RX_OK);
            assert_eq!(rx_array_matmul(a, b_t, &mut mm), RX_OK);
            assert_eq!(rx_array_from_f32(w_vals.as_ptr(), 2, dims_w.as_ptr(), 1, dev, &mut w), RX_OK);
            assert_eq!(rx_array_from_f32(bi_vals.as_ptr(), 2, dims_w.as_ptr(), 1, dev, &mut bi), RX_OK);
            assert_eq!(rx_array_layer_norm(mm, w, bi, 1e-5, &mut ln), RX_OK);
            assert_eq!(rx_array_softmax(ln, -1, &mut sm), RX_OK);
            assert_eq!(rx_array_swiglu(ln, sm, &mut sg), RX_OK);
        }
        let mut sz = 0usize;
        let mut sh = [0usize; 2];
        // SAFETY: Valid stack output pointers.
        unsafe {
            assert_eq!(rx_array_size(sg, &mut sz), RX_OK);
            assert_eq!(rx_array_shape(sg, sh.as_mut_ptr(), 2), RX_OK);
        }
        assert_eq!((sz, sh), (4, [2, 2]));
        let mut out_bits = vec![0u32; sz];
        // SAFETY: `out_bits` has capacity `sz`.
        unsafe {
            assert_eq!(rx_array_to_bits(sg, out_bits.as_mut_ptr(), sz), RX_OK);
        }
        for handle in [a, b, b_t, mm, w, bi, ln, sm, sg] {
            assert_eq!(rx_array_free(handle), RX_OK);
        }
        // Double-free returns RX_ERR_INVALID_HANDLE cleanly
        assert_eq!(rx_array_free(sg), RX_ERR_INVALID_HANDLE);
        out_bits
    };
    assert_eq!(run_on(0), run_on(1), "C ABI GPU == CPU 0-ULP parity");
}

#[test]
fn tokenizer_wordpiece_encode_and_decode_through_c_abi() {
    let tok_json = r###"{
        "added_tokens": [
            {"id": 0, "content": "[PAD]", "special": true},
            {"id": 1, "content": "[UNK]", "special": true},
            {"id": 2, "content": "[CLS]", "special": true},
            {"id": 3, "content": "[SEP]", "special": true}
        ],
        "normalizer": {"type": "BertNormalizer", "lowercase": true},
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "vocab": {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "rust": 4, "##mlx": 5, "!": 6}
        },
        "post_processor": {
            "type": "BertProcessing",
            "sep": ["[SEP]", 3],
            "cls": ["[CLS]", 2]
        },
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true}
    }"###;
    let mut th = 0u64;
    // SAFETY: `tok_json` is valid UTF-8 with length `tok_json.len()`.
    assert_eq!(unsafe { rx_tokenizer_from_json(tok_json.as_ptr().cast::<c_char>(), tok_json.len(), &mut th) }, RX_OK);
    let mut vs = 0usize;
    // SAFETY: Valid stack pointer `vs`.
    assert_eq!(unsafe { rx_tokenizer_vocab_size(th, &mut vs) }, RX_OK);
    assert_eq!(vs, 7);

    let text = "RustMLX!";
    let mut need = 0usize;
    // Size query (out_ids = null, capacity = 0)
    assert_eq!(
        // SAFETY: `text` is valid UTF-8; `out_ids` is null with `capacity == 0` for size query.
        unsafe { rx_tokenizer_encode(th, text.as_ptr().cast::<c_char>(), text.len(), true, std::ptr::null_mut(), 0, &mut need) },
        RX_OK
    );
    assert_eq!(need, 5);
    let mut ids = vec![0u32; need];
    assert_eq!(
        // SAFETY: `ids` has capacity `need`.
        unsafe { rx_tokenizer_encode(th, text.as_ptr().cast::<c_char>(), text.len(), true, ids.as_mut_ptr(), ids.len(), &mut need) },
        RX_OK
    );
    assert_eq!(ids, vec![2, 4, 5, 6, 3]);

    let mut byte_len = 0usize;
    assert_eq!(
        // SAFETY: `ids` is valid; `out_utf8` is null with `capacity == 0` for size query.
        unsafe { rx_tokenizer_decode(th, ids.as_ptr(), ids.len(), true, std::ptr::null_mut(), 0, &mut byte_len) },
        RX_OK
    );
    let mut buf = vec![0u8; byte_len];
    assert_eq!(
        // SAFETY: `buf` has capacity `byte_len`.
        unsafe { rx_tokenizer_decode(th, ids.as_ptr(), ids.len(), true, buf.as_mut_ptr().cast::<c_char>(), buf.len(), &mut byte_len) },
        RX_OK
    );
    assert_eq!(std::str::from_utf8(&buf).unwrap(), "rustmlx!");
    assert_eq!(rx_tokenizer_free(th), RX_OK);
    assert_eq!(rx_tokenizer_free(th), RX_ERR_INVALID_HANDLE);
}

#[test]
fn sampler_params_struct_is_versioned_and_validated() {
    use super::generate::*;
    assert_eq!(
        std::mem::size_of::<RxSamplerParams>(),
        RX_SAMPLER_PARAMS_V1_SIZE
    );
    assert_eq!(std::mem::align_of::<RxSamplerParams>(), 8);
    let mut buf = [0u64; 20]; // 160 bytes: a "newer" caller struct
    buf[19] = u64::MAX;
    let p = buf.as_mut_ptr().cast::<RxSamplerParams>();
    // All later accesses go through `p` / `tail` so they stay valid aliases of `buf`.
    // SAFETY: index 19 is in bounds of the 20-element `buf`.
    let tail = unsafe { p.cast::<u64>().add(19) };
    // SAFETY: `buf` is 160 aligned bytes, more than the 144-byte struct.
    unsafe {
        assert_eq!(rx_sampler_params_default(p, 143), RX_ERR_INVALID_ARGUMENT);
        assert_eq!(
            rx_sampler_params_default(std::ptr::null_mut(), 144),
            RX_ERR_INVALID_ARGUMENT
        );
        assert_eq!(rx_sampler_params_default(p, 160), RX_OK);
        assert_eq!(
            ((*p).struct_size, *tail),
            (160, 0),
            "tail past v1 is zeroed"
        );
        assert_eq!(
            ((*p).top_p, (*p).repeat_last_n, (*p).mirostat_eta),
            (1.0, 64, 0.1)
        );
    }
    let mut n = 0usize;
    let prompt = [1u32];
    // Parameter validation happens before the model handle is touched, so handle 0 shows parameter
    // errors; a size query still needs a live handle (tests_model.rs covers the live-handle query).
    // SAFETY: `p` points to an initialised 160-byte params struct; `n` is a valid output.
    unsafe {
        (*p).max_new_tokens = 5;
        assert_eq!(
            rx_model_generate(0, prompt.as_ptr(), 1, p, std::ptr::null_mut(), 0, &mut n),
            RX_ERR_INVALID_HANDLE
        );
        *tail = 1;
        assert_eq!(
            rx_model_generate(0, prompt.as_ptr(), 1, p, std::ptr::null_mut(), 0, &mut n),
            RX_ERR_UNSUPPORTED
        );
        *tail = 0;
        (*p).struct_size = 100;
        assert_eq!(
            rx_model_generate(0, prompt.as_ptr(), 1, p, std::ptr::null_mut(), 0, &mut n),
            RX_ERR_INVALID_ARGUMENT
        );
        (*p).struct_size = 160;
        (*p).top_p = 1.5;
        assert_eq!(
            rx_model_generate(0, prompt.as_ptr(), 1, p, std::ptr::null_mut(), 0, &mut n),
            RX_ERR_INVALID_ARGUMENT
        );
        assert!(last_err_str().contains("top_p"));
        (*p).top_p = 1.0;
        (*p).mirostat = 258; // would wrap to 2 as u8
        assert_eq!(
            rx_model_generate(0, prompt.as_ptr(), 1, p, std::ptr::null_mut(), 0, &mut n),
            RX_ERR_INVALID_ARGUMENT
        );
        (*p).mirostat = 0;
        (*p).dry_sequence_breakers_len = 2; // null array with a length
        assert_eq!(
            rx_model_generate(0, prompt.as_ptr(), 1, p, std::ptr::null_mut(), 0, &mut n),
            RX_ERR_INVALID_ARGUMENT
        );
        (*p).dry_sequence_breakers_len = 0;
        let mut out = [0u32; 5];
        assert_eq!(
            rx_model_generate(0, prompt.as_ptr(), 1, p, out.as_mut_ptr(), 5, &mut n),
            RX_ERR_INVALID_HANDLE
        );
    }
    assert_eq!(
        rx_model_set_exec_mode(0, RX_EXEC_MODE_FAST),
        RX_ERR_INVALID_HANDLE
    );
    assert_eq!(rx_model_set_exec_mode(0, 9), RX_ERR_INVALID_ARGUMENT);
    // SAFETY: Intentional invalid-handle / null-path calls.
    unsafe {
        assert_eq!(
            rx_model_lora_detach(0, std::ptr::null_mut()),
            RX_ERR_INVALID_HANDLE
        );
        assert_eq!(
            rx_model_lora_load(0, std::ptr::null()),
            RX_ERR_INVALID_ARGUMENT
        );
    }
}
