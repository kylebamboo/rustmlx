// Dev harness for the GGUF encoder agreement test (crates/reference/tests/gguf_quant_llama.rs):
// drives the installed llama.cpp ggml-base library's reference quantisers directly.
//
// Build (Homebrew ggml):
//   cc -O2 -o /tmp/ggml_quant_harness scripts/ggml_quant_harness.c \
//      -L"$(brew --prefix ggml)/lib" -lggml-base -Wl,-rpath,"$(brew --prefix ggml)/lib"
// Usage:
//   ggml_quant_harness fp16                       exhaustive: ggml_fp32_to_fp16 == hardware RNE on all finite f32
//   ggml_quant_harness <q8_0|q4_K|q6_K> in out    quantise the f32 values in `in` (whole blocks) into `out`
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

extern uint16_t ggml_fp32_to_fp16(float x);
extern void quantize_row_q8_0_ref(const float *x, void *y, int64_t k);
extern void quantize_row_q4_K_ref(const float *x, void *y, int64_t k);
extern void quantize_row_q6_K_ref(const float *x, void *y, int64_t k);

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
    if (argc != 4) { fprintf(stderr, "usage\n"); return 2; }
    FILE *fi = fopen(argv[2], "rb"); if (!fi) return 1;
    fseek(fi, 0, SEEK_END); long n = ftell(fi) / 4; fseek(fi, 0, SEEK_SET);
    float *x = malloc(n * 4); if (fread(x, 4, n, fi) != (size_t)n) return 1; fclose(fi);
    size_t bytes; void (*q)(const float *, void *, int64_t);
    if (!strcmp(argv[1], "q8_0")) { bytes = n / 32 * 34; q = quantize_row_q8_0_ref; }
    else if (!strcmp(argv[1], "q4_K")) { bytes = n / 256 * 144; q = quantize_row_q4_K_ref; }
    else if (!strcmp(argv[1], "q6_K")) { bytes = n / 256 * 210; q = quantize_row_q6_K_ref; }
    else return 2;
    void *y = calloc(1, bytes);
    q(x, y, n);
    FILE *fo = fopen(argv[3], "wb"); fwrite(y, 1, bytes, fo); fclose(fo);
    return 0;
}
