// Dev harness for the GGUF encoder agreement test (crates/reference/tests/gguf_quant_reference.rs):
// drives the installed GGUF reference ggml-base library's own quantisers directly.
//
// Build (Homebrew ggml):
//   cc -O2 -o /tmp/ggml_quant_harness scripts/ggml_quant_harness.c \
//      -L"$(brew --prefix ggml)/lib" -lggml-base -Wl,-rpath,"$(brew --prefix ggml)/lib"
// Usage:
//   ggml_quant_harness fp16                       exhaustive: ggml_fp32_to_fp16 == hardware RNE on all finite f32
//   ggml_quant_harness <q8_0|q4_0|q5_0|q5_1|q3_K|q4_K|q5_K|q6_K> in out
//                                                 quantise the f32 values in `in` (whole blocks) into `out`
//                                                 with the reference quantisers (`quantize_row_*_ref`, no imatrix)
//   ggml_quant_harness <q8_0|q4_0|q5_0|q5_1|q3_K|q4_K|q5_K|q6_K> in out weights n_per_row
//                                                 the same through `quantize_<type>(src, dst, nrow, n_per_row,
//                                                 quant_weights)` with the n_per_row f32 importance weights in
//                                                 `weights` (one per column, as the reference quantiser passes an imatrix):
//                                                 the weighted `quantize_row_*_impl` path
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

extern uint16_t ggml_fp32_to_fp16(float x);
extern void quantize_row_q8_0_ref(const float *x, void *y, int64_t k);
extern void quantize_row_q4_0_ref(const float *x, void *y, int64_t k);
extern void quantize_row_q5_0_ref(const float *x, void *y, int64_t k);
extern void quantize_row_q5_1_ref(const float *x, void *y, int64_t k);
extern void quantize_row_q2_K_ref(const float *x, void *y, int64_t k);
extern void quantize_row_q3_K_ref(const float *x, void *y, int64_t k);
extern void quantize_row_q4_K_ref(const float *x, void *y, int64_t k);
extern void quantize_row_q5_K_ref(const float *x, void *y, int64_t k);
extern void quantize_row_q6_K_ref(const float *x, void *y, int64_t k);
extern void quantize_row_iq4_xs_ref(const float *x, void *y, int64_t k);
extern size_t quantize_q8_0(const float *src, void *dst, int64_t nrow, int64_t n_per_row, const float *qw);
extern size_t quantize_q4_0(const float *src, void *dst, int64_t nrow, int64_t n_per_row, const float *qw);
extern size_t quantize_q5_0(const float *src, void *dst, int64_t nrow, int64_t n_per_row, const float *qw);
extern size_t quantize_q5_1(const float *src, void *dst, int64_t nrow, int64_t n_per_row, const float *qw);
extern size_t quantize_q2_K(const float *src, void *dst, int64_t nrow, int64_t n_per_row, const float *qw);
extern size_t quantize_q3_K(const float *src, void *dst, int64_t nrow, int64_t n_per_row, const float *qw);
extern size_t quantize_q4_K(const float *src, void *dst, int64_t nrow, int64_t n_per_row, const float *qw);
extern size_t quantize_q5_K(const float *src, void *dst, int64_t nrow, int64_t n_per_row, const float *qw);
extern size_t quantize_q6_K(const float *src, void *dst, int64_t nrow, int64_t n_per_row, const float *qw);
extern size_t quantize_iq4_nl(const float *src, void *dst, int64_t nrow, int64_t n_per_row, const float *qw);
extern size_t quantize_iq4_xs(const float *src, void *dst, int64_t nrow, int64_t n_per_row, const float *qw);

static void quantize_iq4_nl_plain(const float *x, void *y, int64_t k) {
    // ggml_quantize_chunk calls quantize_iq4_nl(..., NULL) (ntry = 7), not quantize_row_iq4_nl_ref (ntry = -1)
    quantize_iq4_nl(x, y, 1, k, NULL);
}

static float *read_f32(const char *path, long *n) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); *n = ftell(f) / 4; fseek(f, 0, SEEK_SET);
    float *x = malloc(*n * 4);
    if (fread(x, 4, *n, f) != (size_t)*n) { fclose(f); return NULL; }
    fclose(f);
    return x;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "fp16")) {
        uint64_t bad = 0;
        for (uint64_t b = 0; b <= 0xffffffffu; b++) {
            uint32_t u = (uint32_t)b; float f; memcpy(&f, &u, 4);
            if (isnan(f)) continue;
            __fp16 h = (__fp16)f; uint16_t hb; memcpy(&hb, &h, 2);
            uint16_t g = ggml_fp32_to_fp16(f);
            if (g != hb) { if (bad < 5) printf("diff %08x: ggml %04x hw %04x\n", u, g, hb); bad++; }
        }
        printf("fp16 mismatches: %llu\n", (unsigned long long)bad);
        return 0;
    }
    if (argc != 4 && argc != 6) { fprintf(stderr, "usage\n"); return 2; }
    long n = 0;
    float *x = read_f32(argv[2], &n); if (!x) return 1;
    size_t bytes; void (*q)(const float *, void *, int64_t);
    size_t (*qw_fn)(const float *, void *, int64_t, int64_t, const float *);
    if (!strcmp(argv[1], "q8_0")) { bytes = n / 32 * 34; q = quantize_row_q8_0_ref; qw_fn = quantize_q8_0; }
    else if (!strcmp(argv[1], "q4_0")) { bytes = n / 32 * 18; q = quantize_row_q4_0_ref; qw_fn = quantize_q4_0; }
    else if (!strcmp(argv[1], "q5_0")) { bytes = n / 32 * 22; q = quantize_row_q5_0_ref; qw_fn = quantize_q5_0; }
    else if (!strcmp(argv[1], "q5_1")) { bytes = n / 32 * 24; q = quantize_row_q5_1_ref; qw_fn = quantize_q5_1; }
    else if (!strcmp(argv[1], "q2_K")) { bytes = n / 256 * 84; q = quantize_row_q2_K_ref; qw_fn = quantize_q2_K; }
    else if (!strcmp(argv[1], "q3_K")) { bytes = n / 256 * 110; q = quantize_row_q3_K_ref; qw_fn = quantize_q3_K; }
    else if (!strcmp(argv[1], "q4_K")) { bytes = n / 256 * 144; q = quantize_row_q4_K_ref; qw_fn = quantize_q4_K; }
    else if (!strcmp(argv[1], "q5_K")) { bytes = n / 256 * 176; q = quantize_row_q5_K_ref; qw_fn = quantize_q5_K; }
    else if (!strcmp(argv[1], "q6_K")) { bytes = n / 256 * 210; q = quantize_row_q6_K_ref; qw_fn = quantize_q6_K; }
    else if (!strcmp(argv[1], "iq4_nl")) { bytes = n / 32 * 18; q = quantize_iq4_nl_plain; qw_fn = quantize_iq4_nl; }
    else if (!strcmp(argv[1], "iq4_xs")) { bytes = n / 256 * 136; q = quantize_row_iq4_xs_ref; qw_fn = quantize_iq4_xs; }
    else return 2;
    void *y = calloc(1, bytes);
    if (argc == 4) {
        q(x, y, n);
    } else {
        long nw = 0;
        float *w = read_f32(argv[4], &nw); if (!w) return 1;
        long n_per_row = atol(argv[5]);
        if (n_per_row <= 0 || nw != n_per_row || n % n_per_row) { fprintf(stderr, "bad weights or n_per_row\n"); return 2; }
        size_t got = qw_fn(x, y, n / n_per_row, n_per_row, w);
        if (got != bytes) { fprintf(stderr, "size %zu != %zu\n", got, bytes); return 1; }
    }
    FILE *fo = fopen(argv[3], "wb"); fwrite(y, 1, bytes, fo); fclose(fo);
    return 0;
}
