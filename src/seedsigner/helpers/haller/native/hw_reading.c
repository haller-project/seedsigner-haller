/*
 * Reading of the words of a layout: every crop read by the word decoder, the least probable words read again on their
 * other crops, the seed chosen among the orders of the layout, and the analysis of the seed (BIP39 checksum).
 */
#include "hw_read.h"

/* ---------- the analysis of a seed ---------- */

/* analysis of the readings of a seed: n positions, each a word reading (candidates, scores); doubtful: one flag per
   position. The state lives in the search arena. */
int hw_analyze(hw_ctx *ctx, const hw_word_reading *words, int n, const uint8_t *doubtful, double min_seed_probability,
               hw_analysis *out)
{
    const hw_settings *s = ctx->s;
    int stride = 0;
    for (int k = 0; k < n; k++)
        if (words[k].n > stride)
            stride = words[k].n;
    if (stride < 1)
        stride = 1;
    hw_arena *A = &ctx->search;
#ifdef HW_LEAN_SEARCH
    /* board: the inputs and the run in the scratch part, only the compact state kept in the search part (the state
       holds no pointer: it is read from its header wherever it lies) */
    hw_arena scratch = hw_scratch(ctx);
    if (!ctx->analysis_whole)
        A = &scratch;
#endif
    int32_t *counts = hw_take(A, (size_t)n * sizeof(int32_t)), *ids = hw_take(A, (size_t)n * stride * sizeof(int32_t));
    double *scores = hw_take(A, (size_t)n * stride * sizeof(double));
    int32_t *marked = hw_take(A, (size_t)(n + 1) * sizeof(int32_t));
    if (!counts || !ids || !scores || !marked)
        return HW_FAIL;
    for (int k = 0; k < n; k++) {
        counts[k] = words[k].n;
        for (int j = 0; j < stride; j++) {
            ids[k * stride + j] = j < words[k].n ? words[k].word[j] : 0;
            scores[k * stride + j] = j < words[k].n ? words[k].score[j] : 0.0;
        }
    }
    int nd = 0;
    for (int k = 0; k < n; k++)   /* doubtful positions in increasing order */
        if (doubtful[k])
            marked[nd++] = k;
    const hw_analysis_settings as = {s->max_readings, s->beam_width, s->compensated_sum, s->min_alternative,
                                     s->max_log_ratio, s->min_confident_word, min_seed_probability,
                                     s->min_plausible_seed, ctx->words_only != 0};
    /* the state made compact once computed, the rest given back (hw_analysis_compact: 0.4 MB -> about 30 KB for
       24 words, the same values read), except with analysis_whole: a review keeps the whole state */
    const size_t size = hw_analysis_size(n, stride, s->max_readings, s->beam_width);
    void *state = hw_take(A, size + 8);
    if (!state)
        return HW_FAIL;
    memset(state, 0, size + 8);
    if (hw_analysis_run(state, size, n, stride, counts, ids, scores, &as, marked, nd))
        return HW_FAIL;
#ifdef HW_LEAN_SEARCH
    /* board: the compact state copied to the search part only when a later step reads it (analysis_keep: the pool of
       a layout); else the result is read from the compact state in the scratch part and out->state is NULL */
    if (!ctx->analysis_whole) {
        const size_t kept = hw_analysis_compact(state);
        if (ctx->analysis_keep) {
            void *moved = hw_take(&ctx->search, kept + 8);
            if (!moved)
                return HW_FAIL;
            memcpy(moved, state, kept);
            state = moved;
        }
        A = &ctx->search;
    }
#else
    if (!ctx->analysis_whole)
        hw_shrink(A, state, size + 8, hw_analysis_compact(state));
#endif
    out->state = state;
    out->n = n;
    out->mnemonic = hw_take(A, (size_t)n * sizeof(int32_t));
    if (!out->mnemonic)
        return HW_FAIL;
    int32_t nmarked;
    out->status = hw_analysis_result(state, out->mnemonic, &out->confidence, &nmarked);
#ifdef HW_LEAN_SEARCH
    if (!ctx->analysis_whole && !ctx->analysis_keep)
        out->state = NULL;
#endif
    return 0;
}

/* 1 if the seed is valid or uncertain with a confidence of at least min_plausible_seed */
static int is_plausible(const hw_ctx *ctx, const hw_analysis *a)
{
    return a->status != 0 && a->confidence >= ctx->s->min_plausible_seed;
}

/* ---------- reading of one crop ---------- */

/* scores of the full words, then of their abbreviated forms (raw), for the outputs of a memo entry: the space merged
   into the blank unless space_grammar, digits and space paying prefix_cost. The work is taken from `a`. */
static int word_raw(hw_ctx *ctx, hw_arena a, const hw_line_memo *m, float *raw)
{
    const hw_engine *e = ctx->e;
    const hw_settings *s = ctx->s;
    const int frames = m->frames;
    float *lp = hw_take(&a, (size_t)e->classes * frames * sizeof(float));
    void *work = hw_take(&a, hw_decoder_work_size(e->trie) + 8);
    if (a.failed)
        return HW_FAIL;
    int classes = e->classes;
    const float *in = m->log_probs;
    if (!s->space_grammar && classes != HW_NUM_CLASSES) {
        hw_merge_space(m->log_probs, classes, frames, lp);
        classes = HW_NUM_CLASSES;
        in = lp;
    }
    if (s->prefix_cost) {
        /* a copy whose digits (and space) pay the prefix cost, subtracted in float32 */
        if (in != lp)
            memcpy(lp, in, (size_t)classes * frames * sizeof(float));
        const float cost = (float)s->prefix_cost;
        for (int c = HW_FIRST_DIGIT; c < HW_FIRST_DIGIT + 10; c++)
            for (int t = 0; t < frames; t++)
                lp[(size_t)c * frames + t] -= cost;
        if (classes > HW_NUM_CLASSES)
            for (int t = 0; t < frames; t++)
                lp[(size_t)HW_SPACE_CLASS * frames + t] -= cost;
        in = lp;
    }
    if (classes == HW_NUM_CLASSES)
        hw_word_scores(e->trie, in, frames, e->beam, work, raw);
    else
        hw_word_scores_classes(e->trie, in, classes, frames, e->beam, work, raw);
    return 0;
}

typedef struct {
    float score;
    int index;
} ranked;

/* the `cand` highest of n scores, decreasing, ties in word order: the head of a stable sort (the scores of the decoder
   hold no NaN). best: room for cand. Returns their number. */
static int highest(const float *score, int n, int cand, ranked *best)
{
    int m = 0;
    for (int i = 0; i < n; i++) {
        const float v = score[i];
        if (m == cand && !(cand > 0 && v > best[m - 1].score))
            continue;
        int at = m < cand ? m++ : m - 1;
        for (; at > 0 && v > best[at - 1].score; at--)
            best[at] = best[at - 1];
        best[at] = (ranked){v, i};
    }
    return m;
}

#ifdef HW_RECUT_CROPS
/* the crop (k, variant) of the layout, without its pixels */
static void word_crop(const hw_layout *l, int k, int variant, hw_crop *crop)
{
    memset(crop, 0, sizeof *crop);
    crop->box = -1;
    memcpy(crop->quad, l->quads + ((size_t)variant * l->count + k) * 8, sizeof crop->quad);
    crop->fill = l->fill;
    crop->framed = 2;
    hw_crop_size(crop->quad, &crop->w, &crop->h);
}
#endif

/* the crop (k, variant) of the layout: 0 and its memo entry (ink or not), < 0 on error */
static int crop_memo(hw_ctx *ctx, const hw_layout *l, int k, int variant, hw_crop *crop, hw_line_memo **m)
{
#ifdef HW_RECUT_CROPS
    /* board: the pixels go back to the arena once read; cut again when read again, unless the memo holds the outputs */
    word_crop(l, k, variant, crop);
    uint8_t *px;
    const int done = hw_line_crop(ctx, crop, 0, crop->h, &px);
    if (done)
        return done;
    const int r = hw_line_outputs(ctx, px, crop->w, crop->h, 0, m);
    hw_line_crop_done(ctx, crop, px);
    return r < 0 ? HW_FAIL : 0;
#else
    const double *q = l->quads + ((size_t)variant * l->count + k) * 8;
    crop->box = -1;
    const int done = hw_crop_reduced(ctx, 1, q, l->fill, &crop->pixels, &crop->h, &crop->w);
    if (done)
        return done;
    crop->framed = 0;
    return hw_line_outputs(ctx, crop->pixels, crop->w, crop->h, 0, m) < 0 ? HW_FAIL : 0;
#endif
}

#ifdef HW_KEPT_READINGS
_Static_assert(HW_CANDIDATES == 30 && HW_CANDIDATES <= 32, "hw_kept_reading holds HW_CANDIDATES candidates, one bit each");

/*
 * A second search (attempt, hw_seed.c) often finds the words of the first one again, in the same places: their readings
 * are kept, when the host lends room for them, instead of being computed again. The first ones are kept until the room
 * is full: a second search reads in the same order. The key is a hash of 64 bits, as for the crops of the memo.
 */
static uint64_t kept_key(const double *quad, int fill, double penalty)
{
    struct { double quad[8], penalty; int64_t fill; } k;
    memcpy(k.quad, quad, sizeof k.quad);
    k.penalty = penalty;
    k.fill = fill;
    return hw_crop_hash((const uint8_t *)&k, sizeof k, 1);
}

static int kept_get(const hw_ctx *ctx, uint64_t key, hw_word_reading *out, double *evidence)
{
    for (int i = 0; i < ctx->nkept; i++) {
        const hw_kept_reading *r = &ctx->kept[i];
        if (r->key != key)
            continue;
        out->ink = r->ink;
        out->n = r->n;
        out->digits = r->digits;
        out->fit = r->fit;
        for (int j = 0; j < r->n; j++) {
            out->word[j] = r->word[j];
            out->score[j] = (double)r->score[j];
            if (r->abbreviated >> j & 1)
                out->abbreviated[out->nabbreviated++] = r->word[j];
        }
        *evidence = (double)r->evidence;
        return 1;
    }
    return 0;
}

static void kept_put(hw_ctx *ctx, uint64_t key, const hw_word_reading *w, double evidence)
{
    if (ctx->nkept >= ctx->kept_capacity)
        return;
    hw_kept_reading *r = &ctx->kept[ctx->nkept++];
    r->key = key;
    r->ink = (int8_t)w->ink;
    r->n = (int8_t)w->n;
    r->digits = w->digits;
    r->fit = w->fit;
    r->evidence = (float)evidence;   /* a float, or NaN */
    r->abbreviated = 0;
    for (int j = 0, a = 0; j < w->n; j++) {
        r->word[j] = w->word[j];
        r->score[j] = (float)w->score[j];   /* a float, or 0 */
        if (a < w->nabbreviated && w->abbreviated[a] == w->word[j]) {   /* in the order of the candidates */
            r->abbreviated |= 1u << j;
            a++;
        }
    }
}
#endif

/*
 * Reading of the crop (k, variant) with the penalty of the abbreviated forms: the `candidates` most likely words (ties
 * in word order), or the first `candidates` words with equal scores without ink. evidence: best abbreviated form less
 * best full word (NaN without ink).
 */
static int compute_word(hw_ctx *ctx, const hw_layout *l, int k, int variant, double penalty, hw_word_reading *out,
                        double *evidence)
{
    const hw_settings *s = ctx->s;
    const hw_engine *e = ctx->e;
    memset(out, 0, sizeof *out);
    hw_line_memo *m;
    hw_crop image;
    memset(&image, 0, sizeof image);
    if (crop_memo(ctx, l, k, variant, &image, &m))
        return HW_FAIL;
    hw_word_crop_put(&out->image, &image, l->quads + ((size_t)variant * l->count + k) * 8);
    const int cand = s->candidates < HW_CANDIDATES ? s->candidates : HW_CANDIDATES;
    *evidence = __builtin_nan("");
    out->digits = 1;
    if (!m->ink_width) {
        out->n = cand;
        for (int i = 0; i < cand; i++)
            out->word[i] = i, out->score[i] = 0.0;
        return 0;
    }
    out->ink = 1;
    const int n = e->words;
    /* the scores of the words stay in the scratch part (16 KB: kept in the memo they would empty it, a cache of the
       reader's outputs); a word is seldom read twice from the same crop */
    double free;
    int digits;
    if (hw_free_reading_of(ctx, m, &free) || hw_free_digits(ctx, m, &digits))
        return HW_FAIL;
    out->digits = (int8_t)(1 + (digits < 100 ? digits : 100));
    hw_arena a = hw_scratch(ctx);
    float *model = hw_take(&a, (size_t)(n + e->abbreviated) * sizeof(float));
    if (!model || word_raw(ctx, a, m, model))
        return HW_FAIL;
    float *shortf = hw_take(&a, (size_t)n * sizeof(float)), *lead = hw_take(&a, (size_t)n * sizeof(float));
    ranked *r = hw_take(&a, (size_t)(cand > 0 ? cand : 1) * sizeof(ranked));
    if (a.failed)
        return HW_FAIL;
    for (int i = 0; i < n; i++)
        shortf[i] = -__builtin_inff();
    for (int k = 0; k < e->abbreviated; k++)
        shortf[e->abbreviable[k]] = model[n + k];
    /* evidence of an abbreviation: best abbreviated form less best full word (float32) */
    float best_full = model[0], best_short = shortf[0];
    for (int i = 1; i < n; i++) {
        if (model[i] > best_full)
            best_full = model[i];
        if (shortf[i] > best_short)
            best_short = shortf[i];
    }
    *evidence = (double)(best_short - best_full);
    hw_combine_forms(model, shortf, n, (float)penalty, s->abbreviations, model, lead);
    const float temperature = (float)s->temperature;
    float *scaled = shortf;   /* (done with) */
    for (int i = 0; i < n; i++)
        scaled[i] = model[i] / temperature;
    out->n = highest(scaled, n, cand, r);
    out->nabbreviated = 0;
    for (int i = 0; i < out->n; i++) {
        out->word[i] = r[i].index;
        out->score[i] = (double)r[i].score;
        if (lead[r[i].index] > 0)
            out->abbreviated[out->nabbreviated++] = r[i].index;
    }
    /* fit: the best word less the free reading of the network (space merged into the blank) */
    out->fit = (double)model[r[0].index] - free;
    return 0;
}

/* compute_word, or the same reading made before of the same crop of the photo */
static int read_word(hw_ctx *ctx, const hw_layout *l, int k, int variant, double penalty, hw_word_reading *out,
                     double *evidence)
{
#ifdef HW_KEPT_READINGS
    if (ctx->kept_capacity) {
        const double *quad = l->quads + ((size_t)variant * l->count + k) * 8;
        const uint64_t key = kept_key(quad, l->fill, penalty);
        memset(out, 0, sizeof *out);
        if (kept_get(ctx, key, out, evidence)) {
            hw_crop image;
            word_crop(l, k, variant, &image);
            hw_word_crop_put(&out->image, &image, quad);
            return 0;
        }
        if (compute_word(ctx, l, k, variant, penalty, out, evidence))
            return HW_FAIL;
        kept_put(ctx, key, out, *evidence);
        return 0;
    }
#endif
    return compute_word(ctx, l, k, variant, penalty, out, evidence);
}

/* ---------- probability of the best candidate, fusion of two readings ---------- */

/* probability of the best candidate: 1 / sum(exp(s - s0)), summed by hw_py_sum */
static double top_probability(hw_ctx *ctx, const hw_word_reading *w)
{
    double x[2 * HW_CANDIDATES];
    for (int i = 0; i < w->n; i++)
        x[i] = hw_exp(w->score[i] - w->score[0]);
    return 1 / hw_py_sum(x, w->n, ctx->s->compensated_sum);
}

/* log-probabilities of the candidates: s - (top + log(sum(exp(s - top)))) */
static void log_probabilities(hw_ctx *ctx, const hw_word_reading *w, double *out)
{
    const double top = w->score[0];
    double x[2 * HW_CANDIDATES];
    for (int i = 0; i < w->n; i++)
        x[i] = hw_exp(w->score[i] - top);
    const double total = top + hw_log(hw_py_sum(x, w->n, ctx->s->compensated_sum));
    for (int i = 0; i < w->n; i++)
        out[i] = w->score[i] - total;
}

typedef struct {
    int32_t word;
    double value;
} scored;

static int scored_compare(const void *x, const void *y, const void *context)
{
    (void)context;
    const double a = -((const scored *)x)->value, b = -((const scored *)y)->value;
    return a < b ? -1 : (b < a ? 1 : 0);
}

static int find(const int32_t *words, int n, int32_t w)
{
    for (int i = 0; i < n; i++)
        if (words[i] == w)
            return i;
    return -1;
}

/* position of word w among the n words of a reading, or -1 */
static int find_word(const hw_word_id *words, int n, int32_t w)
{
    for (int i = 0; i < n; i++)
        if (words[i] == w)
            return i;
    return -1;
}

/* fusion of two readings of a word: the sum of their log-probabilities (fusion_floor for a word missing from one),
   the `candidates` best (ties: a, then b) */
static void combine(hw_ctx *ctx, const hw_word_reading *a, const hw_word_reading *b, hw_word_reading *out)
{
    double la[2 * HW_CANDIDATES], lb[2 * HW_CANDIDATES];
    log_probabilities(ctx, a, la);
    log_probabilities(ctx, b, lb);
    scored c[4 * HW_CANDIDATES], tmp[4 * HW_CANDIDATES];
    int n = 0;
    const double floor = ctx->s->fusion_floor;
    for (int i = 0; i < a->n; i++) {
        const int j = find_word(b->word, b->n, a->word[i]);
        c[n].word = a->word[i];
        c[n++].value = la[i] + (j >= 0 ? lb[j] : floor);
    }
    for (int j = 0; j < b->n; j++)
        if (find_word(a->word, a->n, b->word[j]) < 0) {
            c[n].word = b->word[j];
            c[n++].value = floor + lb[j];
        }
    hw_stable_sort(c, (size_t)n, sizeof(scored), scored_compare, NULL, tmp);
    const int cand = ctx->s->candidates < n ? ctx->s->candidates : n;
    out->n = cand;
    for (int i = 0; i < cand; i++)
        out->word[i] = c[i].word, out->score[i] = c[i].value;
}

/* ---------- reading of a layout ---------- */


/* the seed reading of the words in `order`: its words, doubtful positions (all of them for an incomplete layout) and
   analysis; the words copied in order into room (n words), or into a copy of their own when room is NULL */
static int seed_reading(hw_ctx *ctx, const hw_layout *l, const hw_word_reading *words, const int32_t *order,
                        double min_seed_probability, hw_word_reading *room, hw_seed_reading *out)
{
    const int n = l->count;
    memset(out, 0, sizeof *out);
    out->n = n;
    out->fingerprint = l->fingerprint;
    out->fingerprint_other = l->fingerprint_other;
    out->layout = l;
    out->words = room ? room : hw_take(&ctx->search, (size_t)n * sizeof(hw_word_reading));
    out->doubtful = hw_take(&ctx->search, (size_t)n);
    if (!out->words || !out->doubtful)
        return HW_FAIL;
    for (int p = 0; p < n; p++) {
        out->words[p] = words[order[p]];
        out->doubtful[p] = !l->complete;
    }
    out->order = order;
    out->min_seed_probability = min_seed_probability;
    out->ambiguous_order = out->numbered = 0;
    return hw_analyze(ctx, out->words, n, out->doubtful, min_seed_probability, &out->analysis);
}

/* the line number read on the crop of a word: the most probable number 1..count (0 without ink) and its probability */
typedef struct {
    double probability;
    int value;
} line_number;

static int number_of(hw_ctx *ctx, const hw_layout *l, int k, line_number *out)
{
    memset(out, 0, sizeof *out);
    hw_crop crop;
    hw_line_memo *m;
    if (crop_memo(ctx, l, k, 0, &crop, &m))
        return HW_FAIL;
    if (!m->ink_width)
        return 0;
    hw_arena a = hw_scratch(ctx);
    const int count = l->count;
    double *work = hw_take(&a, hw_number_work_size(m->frames, count) + 8), *p = hw_take(&a, (size_t)count * sizeof(double));
    if (a.failed)
        return HW_FAIL;
    hw_number_probabilities(m->log_probs, ctx->e->classes, m->frames, count, work, p);
    int best = 0;
    for (int i = 1; i < count; i++)
        if (p[i] > p[best])
            best = i;
    out->value = best + 1;
    out->probability = p[best];
    return 0;
}

/* the index of the order fixed by the line numbers (numbers of probability >= number_probability, at least
   min_number_votes votes and none for another order), -1 if none */
static int numbered_order(hw_ctx *ctx, const hw_layout *l, const line_number *number)
{
    const hw_settings *s = ctx->s;
    int votes[3] = {0, 0, 0};
    for (int k = 0; k < l->count; k++) {
        const int value = number[k].value;
        int positions[3], same = 1;
        for (int o = 0; o < l->orders.n; o++) {
            positions[o] = find(l->orders.order[o], l->count, k) + 1;
            same &= positions[o] == positions[0];
        }
        if (!value || number[k].probability < s->number_probability || same)
            continue;
        for (int o = 0; o < l->orders.n; o++)
            votes[o] += positions[o] == value;
    }
    int best = 0;
    for (int o = 1; o < l->orders.n; o++)
        if (votes[o] > votes[best])
            best = o;
    if (votes[best] < s->min_number_votes)
        return -1;
    for (int o = 0; o < l->orders.n; o++)
        if (o != best && votes[o])
            return -1;
    return best;
}

/* the words of a seed reading back in its order (its copy may have been filled for another order since) */
static void in_order(const hw_word_reading *words, hw_seed_reading *r)
{
    for (int p = 0; p < r->n; p++)
        r->words[p] = words[r->order[p]];
}

static void stage_word(hw_ctx *ctx, const char *name, int done, int total)
{
    if (ctx->stage)
        ctx->stage(ctx->user, name, done, total);
}

#ifdef HW_LEAN_SEARCH
/*
 * Board, layouts of several orders: the seed reading r of one order done. Its most probable valid seeds go to the
 * pool (as in hw_read_layout), then its analysis state is given back when it lies on top of the search part (the
 * mnemonic kept, state NULL): one state at a time instead of one per order. The reading chosen keeps its result
 * (status, confidence, mnemonic): no later step reads its state.
 */
static int order_done(hw_ctx *ctx, const hw_layout *l, const hw_word_reading *words, hw_seed_reading *r,
                      hw_pool *pool)
{
    const int count = l->count, want = ctx->s->fingerprint_candidates, pooled = pool && l->fingerprint;
    double log_p[64];
    int m = 0;
    hw_arena a = hw_scratch(ctx);
    int32_t *ids = NULL;
    if (pooled) {
        ids = hw_take(&a, (size_t)want * count * sizeof(int32_t) + 4);
        if (!ids)
            return HW_FAIL;
        m = hw_analysis_valid(r->analysis.state, want, log_p, ids);
    }
    uint8_t *state = r->analysis.state, *end = (uint8_t *)(r->analysis.mnemonic + count);
    if (state && count <= 64 && (uint8_t *)r->analysis.mnemonic > state && end <= ctx->search.next
        && ctx->search.next - end < 8) {
        int32_t mnemonic[64];
        memcpy(mnemonic, r->analysis.mnemonic, (size_t)count * sizeof(int32_t));
#ifdef HW_KEEP_POISON
        memset(state, 0xA5, (size_t)(ctx->search.next - state));
#endif
        hw_rewind(&ctx->search, state);
        int32_t *kept = hw_take(&ctx->search, (size_t)count * sizeof(int32_t));
        if (!kept)
            return HW_FAIL;
        memcpy(kept, mnemonic, (size_t)count * sizeof(int32_t));
        r->analysis.mnemonic = kept;
        r->analysis.state = NULL;
    }
    if (pooled) {
        int32_t *seeds = hw_take(&ctx->search, (size_t)want * count * sizeof(int32_t) + 4);
        if (!seeds)
            return HW_FAIL;
        memcpy(seeds, ids, (size_t)m * count * sizeof(int32_t));
        for (int i = 0; i < m && pool->n < HW_POOL; i++) {
            hw_pool_entry *e = &pool->entry[pool->n++];
            e->rank = i;
            e->seed = seeds + (size_t)i * count;
            e->words = words;
            e->order = r->order;
            e->count = count;
            e->log_p = log_p[i];
        }
    }
    return 0;
}
#endif

/*
 * Reading of a layout (hw_find_words gives a single layout, no alternative): the reading kept (out), the plausible
 * seeds of its orders (plausible: mnemonics, appended) and, with a fingerprint line, the most probable valid seeds of
 * each order (pool).
 */
static int read_layout(hw_ctx *ctx, const hw_layout *l, double min_seed_probability, hw_seed_reading *out,
                       hw_pool *pool, hw_plausible *plausible)
{
    const hw_settings *s = ctx->s;
    const int count = l->count;
    hw_word_reading *words = hw_take(&ctx->search, (size_t)count * sizeof(hw_word_reading));
    double *evidence = hw_take(&ctx->search, (size_t)count * sizeof(double));
    /* several orders: the line numbers, read with the words, when the outputs of their crops are in the memo */
    line_number *number = l->orders.n > 1 ? hw_take(&ctx->search, (size_t)count * sizeof(line_number)) : NULL;
    if (!words || !evidence || (l->orders.n > 1 && !number))
        return HW_FAIL;
    double penalty = s->abbreviation_penalty;
    for (int k = 0; k < count; k++) {
        stage_word(ctx, "words", k + 1, count);
        if (read_word(ctx, l, k, 0, penalty, &words[k], &evidence[k]) || (number && number_of(ctx, l, k, &number[k])))
            return HW_FAIL;
        if (ctx->event)
            ctx->event(ctx->user, HW_EVENT_WORD, l, k, &words[k]);
        if (ctx->step)
            ctx->step(ctx->user, s->word_cost);
    }
    /* a list read as abbreviated (abbreviation evidence on at least max(abbreviated_min_words, abbreviated_share *
       count) words): its words read again with abbreviated_page_penalty */
    if (s->abbreviations) {
        int found = 0;
        for (int k = 0; k < count; k++)
            found += words[k].ink && evidence[k] >= s->abbreviation_evidence;
        const double least = s->abbreviated_min_words > s->abbreviated_share * count ? s->abbreviated_min_words
                                                                                      : s->abbreviated_share * count;
        if (!(found < least)) {
            penalty = s->abbreviated_page_penalty;
            for (int k = 0; k < count; k++)
                if (read_word(ctx, l, k, 0, penalty, &words[k], &evidence[k]))
                    return HW_FAIL;
        }
    }
    hw_seed_reading reading;
    /* board: the seed readings of the layout share one copy of the words in order, filled again for each reading
       analysed; the reading kept gets its order back at the end (the analyses keep no pointer to the words) */
    hw_word_reading *room = NULL;
#ifdef HW_LEAN_SEARCH
    room = hw_take(&ctx->search, (size_t)count * sizeof(hw_word_reading));
    if (!room)
        return HW_FAIL;
    uint8_t *reading_start = ctx->search.next;
#endif
    if (seed_reading(ctx, l, words, l->orders.order[0], min_seed_probability, room, &reading))
        return HW_FAIL;
#ifdef HW_LEAN_SEARCH
    uint8_t *reading_end = ctx->search.next;
#endif
    /* the least probable words read again on their other crops */
    if (l->variants > 1) {
        int least[64];
        double tp[64];
        for (int k = 0; k < count; k++) {
            tp[k] = top_probability(ctx, &words[k]);
            int at = k;
            while (at > 0 && tp[least[at - 1]] > tp[k]) {
                least[at] = least[at - 1];
                at--;
            }
            least[at] = k;
        }
        const int rereads = s->max_rereads < count ? s->max_rereads : count;
        for (int i = 0; i < rereads; i++) {
            if (reading.analysis.status == 2)
                break;
            const int k = least[i];
            stage_word(ctx, "reread", i + 1, rereads);
            hw_word_reading best, other;
            int have = 0;
            double best_tp = 0;
            for (int v = 1; v < l->variants; v++) {
                double ev;
                if (read_word(ctx, l, k, v, penalty, &other, &ev))
                    return HW_FAIL;
                const double t = top_probability(ctx, &other);
                if (!have || t > best_tp)
                    best = other, best_tp = t, have = 1;
            }
            if (ctx->step)
                ctx->step(ctx->user, s->reread_cost);
            if (!have)
                continue;
            hw_word_reading merged = words[k];
            combine(ctx, &words[k], &best, &merged);
            /* abbreviated: those of the word, and those of the other crop that were not among its candidates */
            for (int j = 0; j < best.nabbreviated; j++)
                if (find_word(words[k].word, words[k].n, best.abbreviated[j]) < 0
                    && find_word(merged.abbreviated, merged.nabbreviated, best.abbreviated[j]) < 0)
                    merged.abbreviated[merged.nabbreviated++] = best.abbreviated[j];
            merged.fit = best.fit > words[k].fit ? best.fit : words[k].fit;
            words[k] = merged;
#ifdef HW_LEAN_SEARCH
            /* board: the reading replaced is given back when nothing was taken after it (its words, flags and
               analysis are read by nothing else) */
            if (ctx->search.next == reading_end)
                hw_rewind(&ctx->search, reading_start);
            reading_start = ctx->search.next;
#endif
            if (seed_reading(ctx, l, words, l->orders.order[0], min_seed_probability, room, &reading))
                return HW_FAIL;
#ifdef HW_LEAN_SEARCH
            reading_end = ctx->search.next;
#endif
        }
    }
    /* the readings of every order */
#ifdef HW_LEAN_SEARCH
    const int drop = !ctx->analysis_whole && l->orders.n > 1;
    if (drop && order_done(ctx, l, words, &reading, pool))
        return HW_FAIL;
#else
    const int drop = 0;
#endif
    hw_seed_reading *readings = hw_take(&ctx->search, (size_t)l->orders.n * sizeof(hw_seed_reading));
    if (!readings)
        return HW_FAIL;
    readings[0] = reading;
    for (int o = 1; o < l->orders.n; o++) {
        if (seed_reading(ctx, l, words, l->orders.order[o], min_seed_probability, room, &readings[o]))
            return HW_FAIL;
#ifdef HW_LEAN_SEARCH
        if (drop && order_done(ctx, l, words, &readings[o], pool))
            return HW_FAIL;
#endif
    }
    if (pool && l->fingerprint && !drop)
        for (int o = 0; o < l->orders.n; o++) {
            const int want = s->fingerprint_candidates;
            double log_p[64];
            int32_t *ids = hw_take(&ctx->search, (size_t)want * count * sizeof(int32_t) + 4);
            if (!ids)
                return HW_FAIL;
            const int m = hw_analysis_valid(readings[o].analysis.state, want, log_p, ids);
            for (int r = 0; r < m && pool->n < HW_POOL; r++) {
                hw_pool_entry *e = &pool->entry[pool->n++];
                e->rank = r;
                e->seed = ids + (size_t)r * count;
                e->words = words;
                e->order = readings[o].order;
                e->count = count;
                e->log_p = log_p[r];
            }
        }
#ifdef HW_LEAN_SEARCH
    ctx->analysis_keep = 0;   /* the pool made: no later step reads an analysis state */
#endif
    int any = 0;
    for (int o = 1; o < l->orders.n; o++)
        any |= readings[o].analysis.status != 0;
    if (any) {
        stage_word(ctx, "order", -1, -1);
        const int o = numbered_order(ctx, l, number);
        if (o >= 0) {
            *out = readings[o];
            in_order(words, out);
            out->numbered = 1;
#ifndef HW_LEAN_SEARCH
            if (!out->analysis.state
                && hw_analyze(ctx, out->words, count, out->doubtful, out->min_seed_probability, &out->analysis))
                return HW_FAIL;
#endif
            if (plausible && is_plausible(ctx, &out->analysis) && plausible->n < HW_PLAUSIBLE)
                plausible->seed[plausible->n++] = out->analysis.mnemonic;
            return 0;
        }
    }
    int nseeds = 0;
    for (int o = 0; o < l->orders.n; o++)
        if (is_plausible(ctx, &readings[o].analysis)) {
            nseeds++;
            if (plausible && plausible->n < HW_PLAUSIBLE)
                plausible->seed[plausible->n++] = readings[o].analysis.mnemonic;
        }
    *out = readings[0];
    for (int o = 1; o < l->orders.n; o++)
        if (out->analysis.status == 0 && readings[o].analysis.status != 0)
            *out = readings[o];
    in_order(words, out);
    if (nseeds > 1) {
        out->ambiguous_order = 1;
        for (int p = 0; p < count; p++)
            out->doubtful[p] = 1;
        if (hw_analyze(ctx, out->words, count, out->doubtful, out->min_seed_probability, &out->analysis))
            return HW_FAIL;
    }
#ifndef HW_LEAN_SEARCH
    if (!out->analysis.state
        && hw_analyze(ctx, out->words, count, out->doubtful, out->min_seed_probability, &out->analysis))
        return HW_FAIL;
#endif
    return 0;
}

int hw_read_layout(hw_ctx *ctx, const hw_layout *l, double min_seed_probability, hw_seed_reading *out, hw_pool *pool,
                   hw_plausible *plausible)
{
#ifdef HW_LEAN_SEARCH
    /* board: an analysis state is kept only while the pool of the layout may read it */
    ctx->analysis_keep = pool && l->fingerprint;
    const int r = read_layout(ctx, l, min_seed_probability, out, pool, plausible);
    ctx->analysis_keep = 0;
    return r;
#else
    return read_layout(ctx, l, min_seed_probability, out, pool, plausible);
#endif
}

