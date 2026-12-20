/*
 * C11 consumer for crates/capi/tests/c_and_python_sampling_lora.rs.
 * argv: model.gguf lora.gguf greedy A B stop A_stop lora_greedy fast_greedy fast_logits m2s_peft_dir
 * (comma-separated token ids / f32 logits bits computed by the Rust API; the last is a PEFT adapter
 * directory with a trained modules_to_save norm).
 */
#include "rustmlx.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_NEW 12
#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            fprintf(stderr, "%s:%d: CHECK(%s) failed; last error: %s\n", __FILE__, __LINE__, \
                    #cond, rx_last_error());                                              \
            exit(1);                                                                      \
        }                                                                                 \
    } while (0)

typedef struct {
    uint32_t ids[64];
    size_t len;
} toks_t;

static toks_t parse(const char *s) {
    toks_t t = {{0}, 0};
    while (*s != '\0' && t.len < 64) {
        char *end = NULL;
        t.ids[t.len++] = (uint32_t)strtoul(s, &end, 10);
        s = (*end == ',') ? end + 1 : end;
    }
    return t;
}

static int same(const uint32_t *got, size_t n, toks_t want) {
    return n == want.len && memcmp(got, want.ids, n * sizeof(uint32_t)) == 0;
}

static const uint32_t PROMPT[3] = {1, 4, 7};

static void params_a(rx_sampler_params_t *p) {
    CHECK(rx_sampler_params_default(p, sizeof *p) == RX_OK);
    p->temperature = 0.9f;
    p->top_k = 10;
    p->top_p = 0.95f;
    p->min_p = 0.1f;
    p->typical_p = 0.98f;
    p->repeat_last_n = 16;
    p->repeat_penalty = 1.15f;
    p->frequency_penalty = 0.05f;
    p->presence_penalty = 0.1f;
    p->top_n_sigma = 3.0f;
    p->xtc_probability = 0.5f;
    p->xtc_threshold = 0.1f;
    p->seed = 20261218u;
    p->max_new_tokens = MAX_NEW;
}

static size_t gen(rx_model_handle m, const rx_sampler_params_t *p, uint32_t *out) {
    size_t n = 0;
    CHECK(rx_model_generate(m, PROMPT, 3, p, out, MAX_NEW, &n) == RX_OK);
    return n;
}

/* Last-position logits bits of PROMPT on a fresh cache. */
static void logits(rx_model_handle m, uint32_t bits[16]) {
    rx_cache_handle c = 0;
    rx_array_handle l = 0;
    CHECK(rx_cache_new(m, &c) == RX_OK);
    CHECK(rx_model_forward(m, c, PROMPT, 3, true, &l) == RX_OK);
    CHECK(rx_array_to_bits(l, bits, 16) == RX_OK);
    CHECK(rx_array_free(l) == RX_OK && rx_cache_free(c) == RX_OK);
}

int main(int argc, char **argv) {
    CHECK(argc == 12);
    toks_t greedy = parse(argv[3]), a = parse(argv[4]), b = parse(argv[5]), stop = parse(argv[6]);
    toks_t a_stop = parse(argv[7]), lora_greedy = parse(argv[8]), fast_greedy = parse(argv[9]);
    toks_t fast_logits = parse(argv[10]);
    rx_model_handle gpu = 0, cpu = 0;
    CHECK(rx_model_load_gguf(argv[1], RX_DEVICE_GPU, &gpu) == RX_OK);
    CHECK(rx_model_load_gguf(argv[1], RX_DEVICE_CPU, &cpu) == RX_OK);
    uint32_t out[MAX_NEW];
    size_t n = 0;

    /* Versioned params struct: defaults mirror SamplerChainParams::default(). */
    rx_sampler_params_t p;
    CHECK(sizeof p == 144);
    CHECK(rx_sampler_params_default(&p, sizeof p) == RX_OK);
    CHECK(p.struct_size == sizeof p && p.temperature == 0.0f && p.top_p == 1.0f && p.typical_p == 1.0f);
    CHECK(p.repeat_penalty == 1.0f && p.repeat_last_n == 64 && p.min_keep == 1 && p.mirostat == 0);
    CHECK(p.mirostat_tau == 5.0f && p.top_n_sigma == -1.0f && p.dry_base == 1.75f && p.reserved == 0);
    CHECK(rx_sampler_params_default(&p, 100) == RX_ERR_INVALID_ARGUMENT);
    CHECK(rx_sampler_params_default(NULL, sizeof p) == RX_ERR_INVALID_ARGUMENT);

    /* Defaults (temperature 0) equal greedy decoding. */
    CHECK(rx_sampler_params_default(&p, sizeof p) == RX_OK);
    p.max_new_tokens = MAX_NEW;
    n = gen(cpu, &p, out);
    CHECK(same(out, n, greedy));

    /* Size query, capacity and validation errors. */
    params_a(&p);
    CHECK(rx_model_generate(cpu, PROMPT, 3, &p, NULL, 0, &n) == RX_OK && n == MAX_NEW);
    CHECK(rx_model_generate(cpu, PROMPT, 3, &p, out, MAX_NEW - 1, &n) == RX_ERR_INVALID_ARGUMENT);
    CHECK(rx_model_generate(cpu, PROMPT, 3, NULL, out, MAX_NEW, &n) == RX_ERR_INVALID_ARGUMENT);
    CHECK(rx_model_generate(0, PROMPT, 3, &p, out, MAX_NEW, &n) == RX_ERR_INVALID_HANDLE);
    p.struct_size = 64;
    CHECK(rx_model_generate(cpu, PROMPT, 3, &p, out, MAX_NEW, &n) == RX_ERR_INVALID_ARGUMENT);
    params_a(&p);
    p.mirostat = 1;
    CHECK(rx_model_generate(cpu, PROMPT, 3, &p, out, MAX_NEW, &n) == RX_ERR_INVALID_ARGUMENT);
    CHECK(strstr(rx_last_error(), "mirostat") != NULL);
    params_a(&p);
    p.reserved = 1;
    CHECK(rx_model_generate(cpu, PROMPT, 3, &p, out, MAX_NEW, &n) == RX_ERR_INVALID_ARGUMENT);

    /* Chain A on both devices, chain A with a stop token, chain B (Mirostat v2 + DRY). */
    params_a(&p);
    n = gen(cpu, &p, out);
    CHECK(same(out, n, a));
    n = gen(gpu, &p, out);
    CHECK(same(out, n, a));
    p.stop_tokens = stop.ids;
    p.stop_len = stop.len;
    n = gen(gpu, &p, out);
    CHECK(same(out, n, a_stop));
    CHECK(rx_sampler_params_default(&p, sizeof p) == RX_OK);
    p.temperature = 1.0f;
    p.mirostat = 2;
    p.mirostat_tau = 2.0f;
    p.mirostat_eta = 0.5f;
    p.dry_multiplier = 0.8f;
    p.dry_allowed_length = 1;
    p.seed = 7;
    p.max_new_tokens = MAX_NEW;
    n = gen(cpu, &p, out);
    CHECK(same(out, n, b));

    /* A newer caller's larger struct: zero tail accepted, non-zero tail refused. */
    struct {
        rx_sampler_params_t p;
        uint64_t future;
    } big;
    big.future = 99;
    CHECK(rx_sampler_params_default(&big.p, sizeof big) == RX_OK && big.future == 0);
    params_a(&p);
    memcpy(&big.p, &p, sizeof p);
    big.p.struct_size = (uint32_t)sizeof big;
    n = gen(cpu, &big.p, out);
    CHECK(same(out, n, a));
    big.future = 1;
    CHECK(rx_model_generate(cpu, PROMPT, 3, &big.p, out, MAX_NEW, &n) == RX_ERR_UNSUPPORTED);

    /* Exec mode: default exact; fast matches Rust's ExecMode::Fast; back to exact is bit-exact. */
    uint32_t base_gpu[16], base_cpu[16], cur[16];
    logits(gpu, base_gpu);
    logits(cpu, base_cpu);
    CHECK(memcmp(base_gpu, base_cpu, sizeof cur) == 0);
    rx_exec_mode_t mode = RX_EXEC_MODE_FAST;
    CHECK(rx_model_exec_mode(gpu, &mode) == RX_OK && mode == RX_EXEC_MODE_EXACT);
    CHECK(rx_model_set_exec_mode(gpu, (rx_exec_mode_t)7) == RX_ERR_INVALID_ARGUMENT);
    CHECK(rx_model_set_exec_mode(0, RX_EXEC_MODE_FAST) == RX_ERR_INVALID_HANDLE);
    CHECK(rx_model_set_exec_mode(gpu, RX_EXEC_MODE_FAST) == RX_OK);
    CHECK(rx_model_exec_mode(gpu, &mode) == RX_OK && mode == RX_EXEC_MODE_FAST);
    CHECK(rx_model_generate_greedy(gpu, PROMPT, 3, MAX_NEW, NULL, 0, out, MAX_NEW, &n) == RX_OK);
    CHECK(same(out, n, fast_greedy));
    logits(gpu, cur);
    CHECK(same(cur, 16, fast_logits) && memcmp(cur, base_gpu, sizeof cur) != 0);
    CHECK(rx_model_set_exec_mode(gpu, RX_EXEC_MODE_EXACT) == RX_OK);
    logits(gpu, cur);
    CHECK(memcmp(cur, base_gpu, sizeof cur) == 0);

    /* LoRA: GGUF adapter changes the output on both devices; detach restores it bit for bit. */
    bool flag = true;
    CHECK(rx_model_has_lora(cpu, &flag) == RX_OK && !flag);
    CHECK(rx_model_lora_detach(cpu, &flag) == RX_OK && !flag);
    CHECK(rx_model_lora_load(cpu, "/nonexistent/adapter") == RX_ERR_IO);
    CHECK(rx_model_lora_load(cpu, NULL) == RX_ERR_INVALID_ARGUMENT);
    CHECK(rx_model_lora_load(0, argv[2]) == RX_ERR_INVALID_HANDLE);
    CHECK(rx_model_has_lora(cpu, &flag) == RX_OK && !flag);
    rx_model_handle models[2] = {cpu, gpu};
    for (int i = 0; i < 2; i++) {
        CHECK(rx_model_lora_load(models[i], argv[2]) == RX_OK);
        CHECK(rx_model_has_lora(models[i], &flag) == RX_OK && flag);
        logits(models[i], cur);
        CHECK(memcmp(cur, base_cpu, sizeof cur) != 0);
        CHECK(rx_model_generate_greedy(models[i], PROMPT, 3, MAX_NEW, NULL, 0, out, MAX_NEW, &n) == RX_OK);
        CHECK(same(out, n, lora_greedy));
        CHECK(rx_model_lora_load(models[i], argv[2]) == RX_OK); /* replaces the attached adapter */
        CHECK(rx_model_lora_detach(models[i], &flag) == RX_OK && flag);
        CHECK(rx_model_lora_detach(models[i], NULL) == RX_OK);
        logits(models[i], cur);
        CHECK(memcmp(cur, base_cpu, sizeof cur) == 0);
        n = gen(models[i], &p, out); /* p is chain A here */
        CHECK(same(out, n, a));
        /* modules_to_save replaces the norm weight in place; detach must restore it. */
        CHECK(rx_model_lora_load(models[i], argv[11]) == RX_OK);
        logits(models[i], cur);
        CHECK(memcmp(cur, base_cpu, sizeof cur) != 0);
        CHECK(rx_model_lora_detach(models[i], &flag) == RX_OK && flag);
        logits(models[i], cur);
        CHECK(memcmp(cur, base_cpu, sizeof cur) == 0);
    }

    CHECK(rx_model_free(gpu) == RX_OK && rx_model_free(cpu) == RX_OK);
    CHECK(rx_model_exec_mode(cpu, &mode) == RX_ERR_INVALID_HANDLE);
    return 0;
}
