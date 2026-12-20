// Dev-only oracle (never a dependency): the GGUF reference's MoE routing on WikiText chunks, for
// `examples/moe_route_cmp.rs` (docs/moe.md "Why the MoE's KLD is higher"). Links the
// installed reference library; an eval callback copies each layer's `ffn_moe_logits`, `ffn_moe_probs`
// and `ffn_moe_topk` tensors, and the logits of the scored positions (256..510) are saved.
// Sizes are Qwen3-30B-A3B's (requires NL = 48 layers, all MoE, 128 experts, top-8) and
// the reference perplexity tool's -c 512.
//
//   cc -O2 -I$(brew --prefix)/include scripts/moe_dump.c -L$(brew --prefix)/lib -lllama -lggml -lggml-base -o moe_dump
//   ./moe_dump MODEL.gguf wiki.test.raw CHUNKS OUT_DIR   # writes tokens.bin, ref_c{i}_{route,logits}.bin
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define NL 48
#define E 128
#define K 8
#define CTX 512
static float rl[NL][CTX][E], pr[NL][CTX][E];
static int tk[NL][CTX][K];
static int seen[3][NL];
static void die(const char *what, const char *arg) {
    fprintf(stderr, "moe_dump: %s %s\n", what, arg ? arg : "");
    exit(1);
}
static FILE *open_or_die(const char *path, const char *mode) {
    FILE *f = fopen(path, mode);
    if (!f) die("cannot open", path);
    return f;
}
static void write_or_die(const void *p, size_t size, size_t n, FILE *f, const char *path) {
    if (!p) die("no data to write to", path);
    if (fwrite(p, size, n, f) != n) die("short write to", path);
}
static void close_or_die(FILE *f, const char *path) {
    if (fclose(f) != 0) die("cannot close", path);
}
static int layer_of(const char *n, const char *p) {
    size_t l = strlen(p);
    if (strncmp(n, p, l) || n[l] != '-') return -1;
    char *end;
    long v = strtol(n + l + 1, &end, 10);
    return end == n + l + 1 || *end != 0 || v < 0 || v > 1000000 ? -1 : (int)v;
}
static bool cb(struct ggml_tensor *t, bool ask, void *ud) {
    (void)ud;
    const char *n = t->name;
    int L, which = -1;
    if ((L = layer_of(n, "ffn_moe_logits")) >= 0) which = 0;
    else if ((L = layer_of(n, "ffn_moe_probs")) >= 0) which = 1;
    else if ((L = layer_of(n, "ffn_moe_topk")) >= 0) which = 2;
    if (strchr(n, ' ')) which = -1;
    if (ask) return which >= 0;
    if (which < 0) return true;
    if (L >= NL) die("layer beyond the dumped count in", n);
    const enum ggml_type want_type = which == 2 ? GGML_TYPE_I32 : GGML_TYPE_F32;
    if (t->type != want_type) die("unexpected tensor element type in", n);
    if (t->ne[2] != 1 || t->ne[3] != 1) die("unexpected higher dimensions (ne[2..3] != 1) in", n);
    if (t->ne[0] != (which == 2 ? K : E)) die("unexpected row width (experts or top-k) in", n);
    int T = (int)t->ne[1];
    if (T != CTX) { fprintf(stderr, "tensor %s ne1=%lld ne0=%lld\n", n, (long long)t->ne[1], (long long)t->ne[0]); exit(1); }
    struct ggml_tensor *src = t;
    size_t off = 0;
    if (t->view_src) { src = t->view_src; off = t->view_offs; }
    size_t nb = ggml_nbytes(src);
    char *buf = malloc(nb);
    if (!buf) die("out of memory copying", n);
    ggml_backend_tensor_get(src, buf, 0, nb);
    for (int r = 0; r < T; r++)
        for (int c = 0; c < t->ne[0]; c++) {
            char *p = buf + off + r * t->nb[1] + c * t->nb[0];
            if (which == 0) rl[L][r][c] = *(float *)p;
            else if (which == 1) pr[L][r][c] = *(float *)p;
            else tk[L][r][c] = *(int *)p;
        }
    free(buf);
    seen[which][L]++;
    return true;
}
int main(int argc, char **argv) {
    const char *usage = "usage: moe_dump model corpus nchunks outdir (nchunks >= 1)\n";
    if (argc < 5) { fputs(usage, stderr); return 2; }
    const char *model = argv[1], *corpus = argv[2], *out = argv[4];
    char *nch_end;
    long nch_l = strtol(argv[3], &nch_end, 10);
    if (nch_end == argv[3] || *nch_end != 0 || nch_l < 1 || nch_l > 1000000) { fputs(usage, stderr); return 2; }
    int nch = (int)nch_l;
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    struct llama_model *m = llama_model_load_from_file(model, mp);
    if (!m) die("cannot load the model", model);
    if (llama_model_n_layer(m) != NL) die("model must have NL = 48 layers (all MoE):", model);
    const struct llama_vocab *v = llama_model_get_vocab(m);
    FILE *f = open_or_die(corpus, "rb");
    // a regular file only: a pipe cannot seek, and the size must fit the tokenizer call's int
    if (fseek(f, 0, SEEK_END) != 0) die("cannot seek (not a regular file?)", corpus);
    long sz = ftell(f);
    if (sz < 0 || sz > 0x7fffffffL - 16 || fseek(f, 0, SEEK_SET) != 0) die("cannot size (or larger than 2 GB)", corpus);
    char *txt = malloc((size_t)sz + 1);
    if (!txt || fread(txt, 1, (size_t)sz, f) != (size_t)sz) die("cannot read", corpus);
    close_or_die(f, corpus);
    if (sz > 0 && txt[sz - 1] == '\n') sz--;
    txt[sz] = 0;
    int cap = (int)sz + 16;
    llama_token *toks = malloc((size_t)cap * sizeof(llama_token));
    if (!toks) die("out of memory", NULL);
    int nt = llama_tokenize(v, txt, (int)sz, toks, cap, true, false);
    if (nt < 0) die("tokenization failed (or overflowed the buffer)", corpus);
    if (nch > nt / CTX) nch = nt / CTX; // whole chunks only, as the reference perplexity tool
    if (nch < 1) die("fewer tokens than one chunk in", corpus);
    fprintf(stderr, "tokens %d add_bos %d chunks %d\n", nt, llama_vocab_get_add_bos(v), nch);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = CTX; cp.n_batch = CTX; cp.n_ubatch = CTX; cp.cb_eval = cb; cp.cb_eval_user_data = NULL; cp.n_seq_max = 1;
    struct llama_context *ctx = llama_init_from_model(m, cp);
    if (!ctx) die("cannot create a context for", model);
    int nv = llama_vocab_n_tokens(v);
    char path[1024];
    if (snprintf(path, sizeof path, "%s/tokens.bin", out) >= (int)sizeof path) die("path too long:", out);
    f = open_or_die(path, "wb");
    for (int c = 0; c < nch; c++) {
        if (llama_vocab_get_add_bos(v)) toks[c * CTX] = llama_vocab_bos(v);
        write_or_die(toks + c * CTX, 4, CTX, f, path);
    }
    close_or_die(f, path);
    struct llama_batch b = llama_batch_init(CTX, 0, 1);
    for (int c = 0; c < nch; c++) {
        llama_memory_clear(llama_get_memory(ctx), true);
        memset(seen, 0, sizeof seen);
        b.n_tokens = CTX;
        for (int i = 0; i < CTX; i++) { b.token[i] = toks[c * CTX + i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
        if (llama_decode(ctx, b)) die("decode failed", NULL);
        for (int w = 0; w < 3; w++)
            for (int L = 0; L < NL; L++)
                if (seen[w][L] != 1) die("a routing tensor was not captured exactly once (stale arrays)", NULL);
        if (snprintf(path, sizeof path, "%s/ref_c%d_route.bin", out, c) >= (int)sizeof path) die("path too long:", out);
        f = open_or_die(path, "wb");
        write_or_die(rl, 4, NL * CTX * E, f, path);
        write_or_die(pr, 4, NL * CTX * E, f, path);
        write_or_die(tk, 4, NL * CTX * K, f, path);
        close_or_die(f, path);
        if (snprintf(path, sizeof path, "%s/ref_c%d_logits.bin", out, c) >= (int)sizeof path) die("path too long:", out);
        f = open_or_die(path, "wb");
        for (int i = CTX / 2; i < CTX - 1; i++) write_or_die(llama_get_logits_ith(ctx, i), 4, (size_t)nv, f, path);
        close_or_die(f, path);
        fprintf(stderr, "chunk %d done\n", c);
    }
    return 0;
}
