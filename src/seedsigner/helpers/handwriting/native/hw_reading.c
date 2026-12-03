/*
 * Reading of the words of a layout in C (stage O3): reading.py (LayoutReader,
 * read_layout, combine, top_probability) and the analysis of the seed (checksum.Analysis, SeedReading.analyze).
 */
#include "hw_read.h"

/* ---------- the analysis of a seed (checksum.Analysis) ---------- */

/* the readings of a seed: n positions, each a word reading (candidates, scores) */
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
    for (int k = 0; k < n; k++)   /* (the iteration of a Python set of small integers: increasing) */
        if (doubtful[k])
            marked[nd++] = k;
    const hw_analysis_settings as = {s->max_readings, s->beam_width, s->compensated_sum, s->min_alternative,
                                     s->max_log_ratio, s->min_confident_word, min_seed_probability,
                                     s->min_plausible_seed};
    /* the state made compact once computed, the rest given back (hw_analysis_compact: 0.4 MB -> about 30 KB for
       24 words, the same values read), but in the memory of a review */
    const size_t size = hw_analysis_size(n, stride, s->max_readings, s->beam_width);
    void *state = hw_take(A, size + 8);
    if (!state)
        return HW_FAIL;
    memset(state, 0, size + 8);
    if (hw_analysis_run(state, size, n, stride, counts, ids, scores, &as, marked, nd))
        return HW_FAIL;
    if (!ctx->analysis_whole)
        hw_shrink(A, state, size + 8, hw_analysis_compact(state));
    out->state = state;
    out->n = n;
    out->mnemonic = hw_take(A, (size_t)n * sizeof(int32_t));
    if (!out->mnemonic)
        return HW_FAIL;
    int32_t nmarked;
    out->status = hw_analysis_result(state, out->mnemonic, &out->confidence, &nmarked);
    return 0;
}

/* SeedReading.is_plausible */
static int is_plausible(const hw_ctx *ctx, const hw_analysis *a)
{
    return a->status != 0 && a->confidence >= ctx->s->min_plausible_seed;
}

/* ---------- reading of one crop (LayoutReader.read) ---------- */

/* Decoder.raw(log_probs, PREFIX_COST) of a memo entry, kept in it: 0, 1 if the memo is exhausted (nothing kept),
   HW_FAIL on error */
static int word_raw(hw_ctx *ctx, hw_line_memo *m)
{
    if (m->raw_full)
        return 0;
    const hw_engine *e = ctx->e;
    const hw_settings *s = ctx->s;
    const int n = e->words, frames = m->frames;
    hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
    float *raw = hw_take(&a, (size_t)(n + e->abbreviated) * sizeof(float));
    float *lp = hw_take(&a, (size_t)e->classes * frames * sizeof(float));
    void *work = hw_take(&a, hw_decoder_work_size(e->trie) + 8);
    if (a.failed)
        return HW_FAIL;
    /* the two arrays kept in the memo entry; the memo full: emptied by the caller, then the crop again */
    float *full = hw_take(&ctx->arena, (size_t)n * sizeof(float)), *shortf = hw_take(&ctx->arena, (size_t)n * sizeof(float));
    if (!full || !shortf)
        return 1;
    int classes = e->classes;
    const float *in = m->log_probs;
    if (!s->space_grammar && classes != HW_NUM_CLASSES) {
        hw_merge_space(m->log_probs, classes, frames, lp);
        classes = HW_NUM_CLASSES;
        in = lp;
    }
    if (s->prefix_cost) {
        /* a copy whose digits (and space) pay the prefix cost (float32, as numpy subtracts in place) */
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
    memcpy(full, raw, (size_t)n * sizeof(float));
    for (int i = 0; i < n; i++)
        shortf[i] = -__builtin_inff();
    for (int k = 0; k < e->abbreviated; k++)
        shortf[e->abbreviable[k]] = raw[n + k];
    m->raw_full = full;
    m->raw_short = shortf;
    return 0;
}

typedef struct {
    float score;
    int index;
} ranked;

static int ranked_compare(const void *x, const void *y, const void *context)
{
    (void)context;
    const float a = -((const ranked *)x)->score, b = -((const ranked *)y)->score;   /* np.argsort(-scores) */
    return a < b ? -1 : (b < a ? 1 : 0);
}

/* the crop (k, variant) of the layout: 0 and its memo entry (ink or not), < 0 on error */
static int crop_memo(hw_ctx *ctx, const hw_layout *l, int k, int variant, hw_crop *crop, hw_line_memo **m)
{
    const double *q = l->quads + ((size_t)variant * l->count + k) * 8;
    const int done = hw_crop_reduced(ctx, 1, q, l->fill, &crop->pixels, &crop->h, &crop->w);
    if (done)
        return done;
    crop->box = -1;
    return hw_line_outputs(ctx, crop->pixels, crop->w, crop->h, 0, m) < 0 ? HW_FAIL : 0;
}

/*
 * LayoutReader.read(k, variant) with the penalty of the abbreviated forms: the CANDIDATES most likely words, or
 * CANDIDATES words of equal scores without ink. evidence: abbreviation_evidence of the crop (NaN without ink).
 */
static int read_word(hw_ctx *ctx, const hw_layout *l, int k, int variant, double penalty, hw_word_reading *out,
                     double *evidence)
{
    const hw_settings *s = ctx->s;
    const hw_engine *e = ctx->e;
    memset(out, 0, sizeof *out);
    hw_line_memo *m;
    if (crop_memo(ctx, l, k, variant, &out->image, &m))
        return HW_FAIL;
    const int cand = s->candidates < HW_CANDIDATES ? s->candidates : HW_CANDIDATES;
    *evidence = __builtin_nan("");
    if (!m->ink_width) {
        out->n = cand;
        for (int i = 0; i < cand; i++)
            out->word[i] = i, out->score[i] = 0.0;
        return 0;
    }
    out->ink = 1;
    int raw = word_raw(ctx, m);
    if (raw == 1) {
        /* the memo is a cache: emptied when exhausted, then the crop again */
        hw_ctx_clear(ctx);
        if (hw_line_outputs(ctx, out->image.pixels, out->image.w, out->image.h, 0, &m) <= 0)
            return HW_FAIL;
        raw = word_raw(ctx, m);
    }
    if (raw)
        return HW_FAIL;
    const int n = e->words;
    hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
    float *model = hw_take(&a, (size_t)n * sizeof(float)), *lead = hw_take(&a, (size_t)n * sizeof(float));
    ranked *r = hw_take(&a, (size_t)n * sizeof(ranked)), *tmp = hw_take(&a, (size_t)n * sizeof(ranked));
    float *merged = hw_take(&a, (size_t)HW_NUM_CLASSES * m->frames * sizeof(float));
    float *work = hw_take(&a, (size_t)(m->frames + 1) * sizeof(float));
    if (a.failed)
        return HW_FAIL;
    hw_combine_forms(m->raw_full, m->raw_short, n, (float)penalty, s->abbreviations, model, lead);
    /* abbreviation_evidence: best abbreviated form less best full word (float32) */
    float best_full = m->raw_full[0], best_short = m->raw_short[0];
    for (int i = 1; i < n; i++) {
        if (m->raw_full[i] > best_full)
            best_full = m->raw_full[i];
        if (m->raw_short[i] > best_short)
            best_short = m->raw_short[i];
    }
    *evidence = (double)(best_short - best_full);
    const float temperature = (float)s->temperature;
    for (int i = 0; i < n; i++)
        r[i].score = model[i] / temperature, r[i].index = i;
    hw_stable_sort(r, (size_t)n, sizeof(ranked), ranked_compare, NULL, tmp);
    out->n = cand;
    out->nabbreviated = 0;
    for (int i = 0; i < cand; i++) {
        out->word[i] = r[i].index;
        out->score[i] = (double)r[i].score;
        if (lead[r[i].index] > 0)
            out->abbreviated[out->nabbreviated++] = r[i].index;
    }
    /* fit: the best word less the free reading of the network (space merged into the blank) */
    const float *lp = m->log_probs;
    if (e->classes != HW_NUM_CLASSES) {
        hw_merge_space(m->log_probs, e->classes, m->frames, merged);
        lp = merged;
    }
    out->fit = (double)model[r[0].index] - hw_free_reading(lp, HW_NUM_CLASSES, m->frames, e->word.numpy2, work);
    return 0;
}

/* ---------- top_probability, combine ---------- */

/* top_probability(candidates): 1 / sum(exp(s - s0)) (Python's sum) */
static double top_probability(hw_ctx *ctx, const hw_word_reading *w)
{
    double x[2 * HW_CANDIDATES];
    for (int i = 0; i < w->n; i++)
        x[i] = hw_exp(w->score[i] - w->score[0]);
    return 1 / hw_py_sum(x, w->n, ctx->s->compensated_sum);
}

/* log_probabilities(candidates) of combine: s - (top + log(sum(exp(s - top)))) */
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

/* combine(a, b): the sum of the log-probabilities of two readings of a word, CANDIDATES best (ties: a, then b) */
static void combine(hw_ctx *ctx, const hw_word_reading *a, const hw_word_reading *b, hw_word_reading *out)
{
    double la[2 * HW_CANDIDATES], lb[2 * HW_CANDIDATES];
    log_probabilities(ctx, a, la);
    log_probabilities(ctx, b, lb);
    scored c[4 * HW_CANDIDATES], tmp[4 * HW_CANDIDATES];
    int n = 0;
    const double floor = ctx->s->fusion_floor;
    for (int i = 0; i < a->n; i++) {
        const int j = find(b->word, b->n, a->word[i]);
        c[n].word = a->word[i];
        c[n++].value = la[i] + (j >= 0 ? lb[j] : floor);
    }
    for (int j = 0; j < b->n; j++)
        if (find(a->word, a->n, b->word[j]) < 0) {
            c[n].word = b->word[j];
            c[n++].value = floor + lb[j];
        }
    hw_stable_sort(c, (size_t)n, sizeof(scored), scored_compare, NULL, tmp);
    const int cand = ctx->s->candidates < n ? ctx->s->candidates : n;
    out->n = cand;
    for (int i = 0; i < cand; i++)
        out->word[i] = c[i].word, out->score[i] = c[i].value;
}

/* ---------- read_layout ---------- */

typedef struct {
    const hw_layout *l;
    double penalty;               /* ABBREVIATION_PENALTY, or ABBREVIATED_PAGE_PENALTY once the list reads abbreviated */
    int abbreviated_page;
    hw_word_reading *first;       /* readings of variant 0, by position k */
    double *evidence;             /* their abbreviation evidence */
    uint8_t *have;
} reader;

/* a reading of `order` (SeedReading): its words, doubtful positions */
static int seed_reading(hw_ctx *ctx, const hw_layout *l, const hw_word_reading *words, const int32_t *order,
                        double min_seed_probability, hw_seed_reading *out)
{
    const int n = l->count;
    memset(out, 0, sizeof *out);
    out->n = n;
    out->fingerprint = l->fingerprint;
    out->fingerprint_other = l->fingerprint_other;
    out->layout = l;
    out->words = hw_take(&ctx->search, (size_t)n * sizeof(hw_word_reading));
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

/* LayoutReader.number(k) on the crop of word k: the most probable number 1..count and its probability; 0 without ink */
static int number_of(hw_ctx *ctx, const hw_layout *l, int k, int *value, double *probability)
{
    hw_crop crop;
    hw_line_memo *m;
    if (crop_memo(ctx, l, k, 0, &crop, &m))
        return HW_FAIL;
    if (!m->ink_width)
        return 0;
    hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
    const int count = l->count;
    double *work = hw_take(&a, hw_number_work_size(m->frames, count) + 8), *p = hw_take(&a, (size_t)count * sizeof(double));
    if (a.failed)
        return HW_FAIL;
    hw_number_probabilities(m->log_probs, ctx->e->classes, m->frames, count, work, p);
    int best = 0;
    for (int i = 1; i < count; i++)
        if (p[i] > p[best])
            best = i;
    *value = best + 1;
    *probability = p[best];
    return 1;
}

/* LayoutReader.numbered_order: the index of the order fixed by the line numbers, or -1 */
static int numbered_order(hw_ctx *ctx, const hw_layout *l)
{
    const hw_settings *s = ctx->s;
    int votes[3] = {0, 0, 0};
    for (int k = 0; k < l->count; k++) {
        int value = 0;
        double p = 0;
        const int found = number_of(ctx, l, k, &value, &p);
        if (found < 0)
            return -2;
        int positions[3], same = 1;
        for (int o = 0; o < l->orders.n; o++) {
            positions[o] = find(l->orders.order[o], l->count, k) + 1;
            same &= positions[o] == positions[0];
        }
        if (!found || p < s->number_probability || same)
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

static void stage_word(hw_ctx *ctx, const char *name, int done, int total)
{
    if (ctx->stage)
        ctx->stage(ctx->user, name, done, total);
}

/*
 * read_layout(reader, min_seed_probability, plausible, pool) of a layout (no alternative layout: find_words gives
 * none): the reading kept (out), the plausible seeds of its orders (plausible: mnemonics, appended) and, with a
 * fingerprint line, the most probable valid seeds of each order (pool).
 */
int hw_read_layout(hw_ctx *ctx, const hw_layout *l, double min_seed_probability, hw_seed_reading *out, hw_pool *pool,
                   hw_plausible *plausible)
{
    const hw_settings *s = ctx->s;
    const int count = l->count;
    hw_word_reading *words = hw_take(&ctx->search, (size_t)count * sizeof(hw_word_reading));
    double *evidence = hw_take(&ctx->search, (size_t)count * sizeof(double));
    if (!words || !evidence)
        return HW_FAIL;
    double penalty = s->abbreviation_penalty;
    for (int k = 0; k < count; k++) {
        stage_word(ctx, "words", k + 1, count);
        if (read_word(ctx, l, k, 0, penalty, &words[k], &evidence[k]))
            return HW_FAIL;
        if (ctx->event)
            ctx->event(ctx->user, HW_EVENT_WORD, l, k, &words[k]);
        if (ctx->step)
            ctx->step(ctx->user, s->word_cost);
    }
    /* abbreviated_list: the list read as abbreviated, its words read again with the lower penalty */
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
    if (seed_reading(ctx, l, words, l->orders.order[0], min_seed_probability, &reading))
        return HW_FAIL;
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
                if (find(words[k].word, words[k].n, best.abbreviated[j]) < 0
                    && find(merged.abbreviated, merged.nabbreviated, best.abbreviated[j]) < 0)
                    merged.abbreviated[merged.nabbreviated++] = best.abbreviated[j];
            merged.fit = best.fit > words[k].fit ? best.fit : words[k].fit;   /* max(words[k].fit, best.fit) */
            words[k] = merged;
            if (seed_reading(ctx, l, words, l->orders.order[0], min_seed_probability, &reading))
                return HW_FAIL;
        }
    }
    /* the readings of every order */
    hw_seed_reading *readings = hw_take(&ctx->search, (size_t)l->orders.n * sizeof(hw_seed_reading));
    if (!readings)
        return HW_FAIL;
    readings[0] = reading;
    for (int o = 1; o < l->orders.n; o++)
        if (seed_reading(ctx, l, words, l->orders.order[o], min_seed_probability, &readings[o]))
            return HW_FAIL;
    if (pool && l->fingerprint)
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
                e->words = readings[o].words;
                e->count = count;
                e->log_p = log_p[r];
            }
        }
    int any = 0;
    for (int o = 1; o < l->orders.n; o++)
        any |= readings[o].analysis.status != 0;
    if (any) {
        stage_word(ctx, "order", -1, -1);
        const int o = numbered_order(ctx, l);
        if (o == -2)
            return HW_FAIL;
        if (o >= 0) {
            *out = readings[o];
            out->numbered = 1;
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
    if (nseeds > 1) {
        out->ambiguous_order = 1;
        for (int p = 0; p < count; p++)
            out->doubtful[p] = 1;
        if (hw_analyze(ctx, out->words, count, out->doubtful, out->min_seed_probability, &out->analysis))
            return HW_FAIL;
    }
    return 0;
}

/* ---------- tests: find_words then read_layout, exported as doubles (identity with the Python) ---------- */

static int put(double *out, int *n, int cap, double v)
{
    if (*n >= cap)
        return -1;
    out[(*n)++] = v;
    return 0;
}

static int put_reading(double *out, int *n, int cap, const hw_word_reading *w)
{
    int e = put(out, n, cap, w->ink) | put(out, n, cap, w->n);
    for (int i = 0; i < w->n; i++)
        e |= put(out, n, cap, w->word[i]) | put(out, n, cap, w->score[i]);
    /* abbreviated: as a sorted set */
    int32_t a[2 * HW_CANDIDATES];
    const int m = w->nabbreviated;
    memcpy(a, w->abbreviated, (size_t)m * sizeof(int32_t));
    for (int i = 1; i < m; i++)
        for (int j = i; j > 0 && a[j - 1] > a[j]; j--) {
            const int32_t t = a[j];
            a[j] = a[j - 1];
            a[j - 1] = t;
        }
    e |= put(out, n, cap, m);
    for (int i = 0; i < m; i++)
        e |= put(out, n, cap, a[i]);
    return e | put(out, n, cap, w->fit);
}

int hw_test_read(hw_ctx *ctx, double *out, int cap)
{
    hw_layout l;
    hw_not_found nf;
    ctx->judge = HW_JUDGE_ALL;
    int n = 0;
    const int r = hw_find_words(ctx, 0, 0, &l, &nf);
    if (put(out, &n, cap, r) || r != 1)
        return n;
    hw_seed_reading reading;
    hw_pool pool = {0};
    hw_plausible plausible = {0};
    if (hw_read_layout(ctx, &l, ctx->s->min_seed_probability, &reading, &pool, &plausible)) {
        out[0] = -1;
        return n;
    }
    int e = put(out, &n, cap, reading.n);
    for (int p = 0; p < reading.n; p++)
        e |= put(out, &n, cap, reading.order[p]);
    for (int p = 0; p < reading.n; p++)
        e |= put_reading(out, &n, cap, &reading.words[p]) | put(out, &n, cap, reading.doubtful[p]);
    e |= put(out, &n, cap, reading.ambiguous_order) | put(out, &n, cap, reading.numbered);
    e |= put(out, &n, cap, reading.analysis.status) | put(out, &n, cap, reading.analysis.confidence);
    for (int p = 0; p < reading.n; p++)
        e |= put(out, &n, cap, reading.analysis.mnemonic[p]);
    e |= put(out, &n, cap, pool.n);
    for (int i = 0; i < pool.n; i++) {
        e |= put(out, &n, cap, pool.entry[i].rank) | put(out, &n, cap, pool.entry[i].log_p);
        for (int p = 0; p < pool.entry[i].count; p++)
            e |= put(out, &n, cap, pool.entry[i].seed[p]);
    }
    e |= put(out, &n, cap, plausible.n);
    for (int i = 0; i < plausible.n; i++)
        for (int p = 0; p < reading.n; p++)
            e |= put(out, &n, cap, plausible.seed[i][p]);
    return e ? -1 : n;
}
