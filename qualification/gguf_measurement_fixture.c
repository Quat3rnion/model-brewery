/* Deterministic test process. Runs without a shell in the offline sandbox. */
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef REFERENCE
#define REFERENCE 7.0
#endif
#ifndef CANDIDATE
#define CANDIDATE 17.5
#endif
#ifndef CLIPPED
#define CLIPPED REFERENCE
#endif
#ifndef RECEIPT
#define RECEIPT 1
#endif
#ifndef SCORE_DELTA
#define SCORE_DELTA 0
#endif

int main(int argc, char **argv) {
    int ctx = 0, chunks = 0, kl = 0, save = 0, threads = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--version")) {
            puts("version: 1.1.0-dev (build 12974, commit 72a780e6a)");
            return 0;
        }
        if (!strcmp(argv[i], "--brewery-measurement-version")) {
            puts("brewery.llama.measurement.v1");
            return 0;
        }
        if (!strcmp(argv[i], "-c")) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t")) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--chunks")) chunks = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--save-all-logits")) save = 1;
        else if (!strcmp(argv[i], "--kl-divergence")) kl = 1;
    }
    if (ctx <= 0 || chunks <= 0) return 2;
    int tokens = chunks * (ctx / 2 - 1);
    if (save) {
        FILE *f = fopen("reference.logits", "wb");
        uint32_t header[] = {ctx, 4, chunks};
        if (!f) return 2;
        if (fwrite("_logits_", 1, 8, f) != 8 || fwrite(header, 4, 3, f) != 3 ||
            fflush(f) || ftruncate(fileno(f), 20 + 4 * ctx * chunks + 16 * tokens) ||
            fclose(f)) return 2;
    }
    if (kl) {
        printf("Mean PPL(Q)                   : %g\nMean PPL(base)                : %g\n",
               (double) CANDIDATE, (double) CLIPPED);
        puts("Mean    KLD: 0.23\n99.0%   KLD: 2.10\nSame top p: 71.25");
    } else {
        printf("perplexity: calculating perplexity over %d chunks, n_ctx=%d, batch_size=%d, n_seq=1\n",
               chunks, ctx, ctx);
        printf("Final estimate: PPL = %g +/- 0.1\n", (double) REFERENCE);
    }
    const char *out = getenv("BREWERY_LLAMA_METRICS_FILE");
    if (out && RECEIPT) {
        FILE *f = fopen(out, "w");
        if (!f) return 2;
        fprintf(f, "{\"schema\":\"brewery.llama.measurement.v1\",\"status\":\"complete\","
                   "\"mode\":\"%s\",\"ctx\":%d,\"chunks\":%d,\"scored_tokens\":%d,\"scoring_threads\":%d,\"ppl\":%g%s}\n",
                kl ? "kl" : "ppl", ctx, chunks, tokens + SCORE_DELTA, threads,
                kl ? (double) CANDIDATE : (double) REFERENCE,
                kl ? ",\"mean_kl\":0.23,\"p99_kl\":2.10,\"top_token_agreement\":0.7125" : "");
        return fclose(f) ? 2 : 0;
    }
    return 0;
}
