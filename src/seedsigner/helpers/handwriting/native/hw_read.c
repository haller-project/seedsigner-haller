/*
 * Reading of a seed by the harness in C (hw_read.h). Stage O1: the outputs of the
 * networks on a crop, kept once per crop for the reading of a photo (reading.line_outputs), and the reading of a line
 * as a fingerprint (line_roles.line_llr) or a check code (code_lines.read_code_line).
 */
#include "hw_read.h"
#ifdef HW_MEM_TRACE
#include "hw_trace.h"
#endif

/* ---------- lattice tables of fingerprint.Lattice (fingerprint.lattice_tables) ---------- */

/* class of the reader of a character of native.ALPHABET (a-z, 0-9) */
static int class_of(char c)
{
    return c >= 'a' && c <= 'z' ? 1 + (c - 'a') : HW_FIRST_DIGIT + (c - '0');
}

/* fingerprint.PREFIXES, checkcode.CODE_PREFIXES, the 16 symbols of each (HEX, checkcode.ALPHABET) */
static const char *const FP_PREFIXES[] = {"", "fp", "xfp", "mfp", "fingerprint"};
static const char *const CODE_PREFIXES[] = {"", "code", "checkcode", "check", "cc", "mcc"};
static const char FP_SYMBOLS[] = "0123456789abcdef";
static const char CODE_SYMBOLS[] = "ghjkmnpqrstuwxyz";
#define FP_LENGTH 8
#define CODE_LENGTH 6

static void lattice_tables(hw_lattice_tables *t, const char *const *prefixes, int count, const char *symbols,
                           int length)
{
    memset(t, 0, sizeof *t);
    t->count = count;
    t->length = length;
    int longest = 1;
    for (int k = 0; k < count; k++) {
        const int n = (int)strlen(prefixes[k]);
        if (n > longest)
            longest = n;
    }
    t->longest = longest;
    for (int j = 0; j < 16; j++)
        t->classes[j] = class_of(symbols[j]);
    for (int k = 0; k < count; k++) {
        const char *p = prefixes[k];
        const int n = (int)strlen(p);
        for (int i = 0; i < n; i++) {
            t->labels[k * longest + i] = class_of(p[i]);
            t->valid[k * longest + i] = 1.0;
            t->differs[k * longest + i] = (i > 0 && p[i] != p[i - 1]) ? 1.0 : 0.0;
        }
        t->last[k] = n - 1;
        const int last = n - 1 > 0 ? n - 1 : 0;
        for (int j = 0; j < 16; j++)
            t->same_as_last[k * 16 + j] = n > 0 && t->classes[j] == t->labels[k * longest + last];
    }
}

static hw_lattice_tables FP_TABLES, CODE_TABLES, FP7_TABLES, FP9_TABLES;
static int tables_ready;

static void ensure_tables(void)
{
    if (!tables_ready) {
        lattice_tables(&FP_TABLES, FP_PREFIXES, 5, FP_SYMBOLS, FP_LENGTH);
        lattice_tables(&CODE_TABLES, CODE_PREFIXES, 6, CODE_SYMBOLS, CODE_LENGTH);
        lattice_tables(&FP7_TABLES, FP_PREFIXES, 5, FP_SYMBOLS, FP_LENGTH - 1);
        lattice_tables(&FP9_TABLES, FP_PREFIXES, 5, FP_SYMBOLS, FP_LENGTH + 1);
        tables_ready = 1;
    }
}

/* the tables of the fingerprint lattice of `length` digits (7, 8 or 9), or of the check code (length 6) */
const hw_lattice_tables *hw_lattice(int length)
{
    ensure_tables();
    return length == 6 ? &CODE_TABLES : length == 7 ? &FP7_TABLES : length == 9 ? &FP9_TABLES : &FP_TABLES;
}

/* ---------- failures ---------- */

const char *hw_fail_file;
int hw_fail_line;

int hw_fail(const char *file, int line)
{
    if (!hw_fail_file) {
        hw_fail_file = file;
        hw_fail_line = line;
    }
    return -1;
}

const char *hw_test_failure(int *line, int reset)
{
    const char *f = hw_fail_file;
    *line = hw_fail_line;
    if (reset)
        hw_fail_file = NULL;
    return f ? f : "";
}

/* ---------- context ---------- */

int hw_ctx_init(hw_ctx *ctx, const hw_settings *s, const hw_engine *e, void *buffer, size_t size, void *search,
                size_t search_size, void *scratch, size_t scratch_size)
{
    memset(ctx, 0, sizeof *ctx);
    ctx->s = s;
    ctx->e = e;
    ctx->base = buffer;
    ctx->size = size;
    ctx->search_base = search;
    ctx->search_size = search_size;
    ctx->scratch = scratch;
    ctx->scratch_size = scratch_size;
#ifdef HW_MEM_TRACE
    hw_trace_ranges(search, search_size, scratch, scratch_size);
#endif
    ensure_tables();
    hw_ctx_clear(ctx);
    if (!ctx->memo || hw_ctx_photo(ctx, NULL, 0, 0))
        return -1;
    return 0;
}

/* the most memory used so far: memo, objects of a photo, boxes (diagnosis) */
static size_t peak_memo, peak_search, peak_boxes, peak_crops;

static void note_peaks(const hw_ctx *ctx)
{
    if (ctx->arena.next && ctx->size - ctx->arena.left > peak_memo)
        peak_memo = ctx->size - ctx->arena.left;
    if (ctx->search.next && ctx->search_size - ctx->search.left > peak_search)
        peak_search = ctx->search_size - ctx->search.left;
    if ((size_t)ctx->nboxes > peak_boxes)
        peak_boxes = (size_t)ctx->nboxes;
    if ((size_t)ctx->ncrops > peak_crops)
        peak_crops = (size_t)ctx->ncrops;
}

void hw_test_peaks(hw_ctx *ctx, double *out)
{
    note_peaks(ctx);
    out[0] = (double)peak_memo;
    out[1] = (double)peak_search;
    out[2] = (double)peak_boxes;
    out[3] = (double)peak_crops;
}

void hw_ctx_search_memory(hw_ctx *ctx, void *search, size_t size)
{
    note_peaks(ctx);
    ctx->search_base = search;
    ctx->search_size = size;
    ctx->search = hw_arena_of(NULL, 0);
}

/* tests: the objects of a photo bounded to a few bytes (0: no bound), from the next photo */
static size_t search_bound;

void hw_test_search_bound(size_t bytes) { search_bound = bytes; }

int hw_ctx_photo(hw_ctx *ctx, const uint8_t *photo, int pw, int ph)
{
    note_peaks(ctx);
#ifdef HW_MEM_TRACE
    hw_trace_reset();
#endif
    ctx->search = hw_arena_of(ctx->search_base, search_bound && search_bound < ctx->search_size ? search_bound
                                                                                              : ctx->search_size);
    ctx->photo = photo;
    ctx->pw = pw;
    ctx->ph = ph;
    ctx->det = NULL;
    ctx->nreduced = 0;
    ctx->stats = NULL;
    ctx->crops = NULL;
    ctx->ncrops = 0;
    ctx->crop_capacity = 0;
    ctx->fitted = NULL;
    ctx->analysis_whole = 0;
    ctx->tried_lines = 0;
    ctx->judge = HW_JUDGE_ALL;
    ctx->fill = 0;
    ctx->nboxes = 0;
    ctx->box_capacity = HW_BOX_CAPACITY;
    ctx->boxes = hw_take(&ctx->search, HW_BOX_CAPACITY * sizeof(hw_obox));
    return ctx->boxes ? 0 : -1;
}

/* tests: the memo bounded to a few bytes, to empty it often (0: no bound); the number of times it was emptied */
static size_t memo_bound, memo_used;
static long memo_clears;

void hw_test_memo_bound(size_t bytes) { memo_bound = bytes; }
long hw_test_memo_clears(void) { return memo_clears; }

size_t hw_test_memo_used(int reset)
{
    const size_t used = memo_used;
    if (reset)
        memo_used = 0;
    return used;
}

void hw_ctx_clear(hw_ctx *ctx)
{
    if (ctx->arena.next && (size_t)(ctx->arena.next - ctx->base) > memo_used)
        memo_used = (size_t)(ctx->arena.next - ctx->base);
    if (ctx->memos)
        memo_clears++;
    ctx->arena = hw_arena_of(ctx->base, memo_bound && memo_bound < ctx->size ? memo_bound : ctx->size);
    ctx->memo = hw_take(&ctx->arena, HW_LINE_MEMOS * sizeof(hw_line_memo));
    ctx->memos = 0;
}

void hw_ctx_callbacks(hw_ctx *ctx, void (*step)(void *, double), void (*stage)(void *, const char *, int, int),
                      void (*on_network)(void *), void *user)
{
    ctx->step = step;
    ctx->stage = stage;
    ctx->on_network = on_network;
    ctx->user = user;
}

void hw_ctx_expect(hw_ctx *ctx, void (*expect)(void *, double))
{
    ctx->expect = expect;
}

void hw_ctx_random(hw_ctx *ctx, const uint8_t *random32)
{
    memcpy(ctx->random32, random32, 32);
}

/* ---------- outputs of the networks on a crop ---------- */

static uint64_t crop_hash(const uint8_t *p, int w, int h)
{
    uint64_t x = 1469598103934665603ULL;
    const uint32_t dims[2] = {(uint32_t)w, (uint32_t)h};
    const uint8_t *d = (const uint8_t *)dims;
    for (size_t i = 0; i < sizeof dims; i++)
        x = (x ^ d[i]) * 1099511628211ULL;
    const size_t n = (size_t)w * (size_t)h;
    for (size_t i = 0; i < n; i++)
        x = (x ^ p[i]) * 1099511628211ULL;
    return x;
}

/* Decoder.scores(log_probs): combine_forms(*raw(log_probs, 0), ABBREVIATION_PENALTY)[0] */
static int word_scores(hw_ctx *ctx, const float *lp, int frames, float *out)
{
    const hw_engine *e = ctx->e;
    const hw_settings *s = ctx->s;
    hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
    const int n = e->words;
    float *raw = hw_take(&a, (size_t)(n + e->abbreviated) * sizeof(float));
    float *shortf = hw_take(&a, (size_t)n * sizeof(float));
    float *lead = hw_take(&a, (size_t)n * sizeof(float));
    void *work = hw_take(&a, hw_decoder_work_size(e->trie) + 8);
    if (a.failed)
        return -1;
    const float *in = lp;
    int classes = e->classes;
    if (!s->space_grammar && classes != HW_NUM_CLASSES) {
        float *merged = hw_take(&a, (size_t)HW_NUM_CLASSES * frames * sizeof(float));
        if (!merged)
            return -1;
        hw_merge_space(lp, classes, frames, merged);
        in = merged;
        classes = HW_NUM_CLASSES;
    }
    if (classes == HW_NUM_CLASSES)
        hw_word_scores(e->trie, in, frames, e->beam, work, raw);
    else
        hw_word_scores_classes(e->trie, in, classes, frames, e->beam, work, raw);
    for (int i = 0; i < n; i++)
        shortf[i] = -__builtin_inff();
    for (int k = 0; k < e->abbreviated; k++)
        shortf[e->abbreviable[k]] = raw[n + k];
    hw_combine_forms(raw, shortf, n, (float)s->abbreviation_penalty, s->abbreviations, out, lead);
    return 0;
}

static hw_line_memo *find_memo(hw_ctx *ctx, const uint8_t *pixels, int w, int h, uint64_t hash)
{
    const size_t n = (size_t)w * (size_t)h;
    for (int i = 0; i < ctx->memos; i++) {
        hw_line_memo *m = &ctx->memo[i];
        if (m->hash == hash && m->w == w && m->h == h && !memcmp(m->pixels, pixels, n))
            return m;
    }
    return NULL;
}

static int new_memo(hw_ctx *ctx, const uint8_t *pixels, int w, int h, uint64_t hash, hw_line_memo **out)
{
    const hw_engine *e = ctx->e;
    if (ctx->memos >= HW_LINE_MEMOS)
        return -1;
    hw_line_memo m;
    memset(&m, 0, sizeof m);
    m.hash = hash;
    m.w = w;
    m.h = h;
    uint8_t *copy = hw_take(&ctx->arena, (size_t)w * (size_t)h);
    if (!copy)
        return -1;
    memcpy(copy, pixels, (size_t)w * (size_t)h);
    m.pixels = copy;
    /* normalize_word */
    hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
    const size_t wsize = hw_word_work_size(w, h, &e->word);
    void *work = hw_take(&a, wsize);
    uint8_t *ink = hw_take(&a, (size_t)e->word.input_height * e->word.max_input_width);
    if (a.failed)
        return -1;
    int box[4];
    const int width = hw_locate_word(pixels, w, h, &e->word, work, wsize, ink, box);
    if (width < 0)
        return -1;
    if (width > 0 && !e->net)
        return -1;   /* (tests without a network: hw_line_inject) */
    if (width > 0) {
        m.ink_width = width;
        m.ink = hw_take(&ctx->arena, (size_t)e->word.input_height * width);
        const int frames = width / 4 > 1 ? width / 4 : 1;
        m.log_probs = hw_take(&ctx->arena, (size_t)e->classes * frames * sizeof(float));
        if (!m.ink || !m.log_probs)
            return -1;
        memcpy(m.ink, ink, (size_t)e->word.input_height * width);
        /* WordModel.log_probs */
        hw_arena b = hw_arena_of(ctx->scratch, ctx->scratch_size);
        void *nwork = hw_take(&b, hw_network_work_size(e->net, width) + 8);
        if (!nwork)
            return -1;
        m.frames = hw_network_logits(e->net, m.ink, width, nwork, m.log_probs);
        if (m.frames != frames)
            return -1;
        if (e->classes == HW_NUM_CLASSES)
            hw_log_softmax(m.log_probs, frames);
        else
            hw_log_softmax_classes(m.log_probs, e->classes, frames);
    }
    ctx->memo[ctx->memos] = m;
    *out = &ctx->memo[ctx->memos++];
    return 0;
}

int hw_line_outputs(hw_ctx *ctx, const uint8_t *pixels, int w, int h, int scores, hw_line_memo **out)
{
    if (w <= 0 || h <= 0 || !pixels || !ctx->memo)
        return -1;
    const uint64_t hash = crop_hash(pixels, w, h);
    hw_line_memo *m = find_memo(ctx, pixels, w, h, hash);
    if (!m && new_memo(ctx, pixels, w, h, hash, &m)) {
        /* the memo is a cache: emptied when the memory is exhausted, then the crop again */
        hw_ctx_clear(ctx);
        if (new_memo(ctx, pixels, w, h, hash, &m))
            return -1;
    }
    *out = m;
    if (!m->ink_width)
        return 0;
    if (scores && !m->scores) {
        float *sc = hw_take(&ctx->arena, (size_t)ctx->e->words * sizeof(float));
        if (!sc) {
            /* memory exhausted: the memo emptied, the crop computed again with its scores */
            hw_ctx_clear(ctx);
            if (new_memo(ctx, pixels, w, h, hash, &m))
                return -1;
            *out = m;
            if (!m->ink_width)
                return 0;
            sc = hw_take(&ctx->arena, (size_t)ctx->e->words * sizeof(float));
            if (!sc)
                return -1;
        }
        if (word_scores(ctx, m->log_probs, m->frames, sc))
            return -1;
        m->scores = sc;
    }
    return 1;
}

/*
 * A copy of the outputs of a memo entry in the objects of the photo, for a reading that keeps them after other crops
 * are read: the memo is a cache, emptied when exhausted, and its entries then hold other crops.
 */
const hw_line_memo *hw_memo_keep(hw_ctx *ctx, const hw_line_memo *m)
{
    hw_line_memo *k = hw_take(&ctx->search, sizeof *k);
    float *lp = hw_take(&ctx->search, (size_t)ctx->e->classes * m->frames * sizeof(float) + 1);
    if (!k || !lp)
        return NULL;
    memset(k, 0, sizeof *k);
    k->hash = m->hash;
    k->w = m->w;
    k->h = m->h;
    k->ink_width = m->ink_width;
    k->frames = m->frames;
    memcpy(lp, m->log_probs, (size_t)ctx->e->classes * m->frames * sizeof(float));
    k->log_probs = lp;
    return k;
}

/* ---------- lattices on a memo entry ---------- */

/* the log-probabilities with the space merged into the blank (decoder.merge_space), from `a` */
static const float *merged_space(hw_ctx *ctx, hw_arena *a, const hw_line_memo *m)
{
    if (ctx->e->classes == HW_NUM_CLASSES)
        return m->log_probs;
    float *out = hw_take(a, (size_t)HW_NUM_CLASSES * m->frames * sizeof(float));
    if (out)
        hw_merge_space(m->log_probs, ctx->e->classes, m->frames, out);
    return out;
}

/* free_reading(merge_space(log_probs)) */
static int free_reading_of(hw_ctx *ctx, const hw_line_memo *m, double *out)
{
    hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
    const float *lp = merged_space(ctx, &a, m);
    float *work = hw_take(&a, (size_t)(m->frames + 1) * sizeof(float));
    if (!lp || !work)
        return -1;
    *out = hw_free_reading(lp, HW_NUM_CLASSES, m->frames, ctx->e->word.numpy2, work);
    return 0;
}

/* fingerprint.forward(log_probs, every mask, tables)[0]: the line read as a prefix and `length` symbols */
static int every_string(hw_ctx *ctx, const hw_line_memo *m, const hw_lattice_tables *t, double *out)
{
    hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
    double *mask = hw_take(&a, (size_t)t->length * 16 * sizeof(double));
    const size_t size = hw_fp_forward_work_size(m->frames, 1, t->length, t->count, t->longest);
    double *work = hw_take(&a, size + 8);
    if (a.failed)
        return -1;
    for (int i = 0; i < t->length * 16; i++)
        mask[i] = 1.0;
    hw_fp_forward(m->log_probs, ctx->e->classes, m->frames, mask, 1, t->length, t->count, t->longest, t->labels,
                  t->valid, t->differs, t->last, t->same_as_last, t->classes, work, out);
    return 0;
}

/* float(np.max(word_scores)): the first highest float32 (no NaN among the scores of the decoder) */
static double max_score(const float *scores, int n)
{
    float best = scores[0];
    for (int i = 1; i < n; i++)
        if (scores[i] > best)
            best = scores[i];
    return (double)best;
}

int hw_fp_margins(hw_ctx *ctx, const hw_line_memo *m, double *margin, double *fit)
{
    double hexadecimal, free;
    if (every_string(ctx, m, &FP_TABLES, &hexadecimal) || free_reading_of(ctx, m, &free))
        return -1;
    *margin = hexadecimal - max_score(m->scores, ctx->e->words);
    *fit = hexadecimal - free;
    return 0;
}

int hw_line_llr(hw_ctx *ctx, const uint8_t *pixels, int w, int h, double *llr)
{
    hw_line_memo *m;
    const int found = hw_line_outputs(ctx, pixels, w, h, 1, &m);
    if (found <= 0)
        return found;
    if (ctx->on_network)
        ctx->on_network(ctx->user);
    double margin, fit;
    if (hw_fp_margins(ctx, m, &margin, &fit))
        return -1;
    /* min(margin, fit + OTHER_TEXT_PENALTY), as Python's min */
    double r = margin;
    const double other = fit + ctx->s->other_text_penalty;
    if (other < r)
        r = other;
    *llr = r;
    return 1;
}

int hw_read_code_line(hw_ctx *ctx, const uint8_t *pixels, int w, int h, double *llr, double *log_likelihood,
                      double *letters)
{
    const hw_settings *s = ctx->s;
    hw_line_memo *m;
    const int found = hw_line_outputs(ctx, pixels, w, h, 1, &m);
    if (found < 0)
        return -1;
    if (!found || (double)m->ink_width < s->code_min_length * (double)ctx->e->word.input_height) {
        *llr = -__builtin_inf();
        return 0;
    }
    /* checkcode.CodeReading: letter_posteriors */
    hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
    const hw_lattice_tables *t = &CODE_TABLES;
    const size_t size = hw_digit_posteriors_work_size(m->frames, t->length, t->count, t->longest);
    double *work = hw_take(&a, size + 8);
    if (!work)
        return -1;
    double ll;
    hw_digit_posteriors(m->log_probs, ctx->e->classes, m->frames, t->length, t->count, t->longest, t->labels,
                        t->valid, t->differs, t->last, t->same_as_last, t->classes, work, &ll, letters);
    /* CodeReading.margins */
    double free;
    if (free_reading_of(ctx, m, &free))
        return -1;
    const double margin = ll - max_score(m->scores, ctx->e->words), fit = ll - free;
    double bound = margin;
    if (fit + s->code_other_text_penalty < bound)
        bound = fit + s->code_other_text_penalty;
    *log_likelihood = ll;
    if (bound < s->code_llr) {
        /* not a code whatever its fingerprint reading: the bound is returned */
        *llr = bound;
        return 0;
    }
    double hexadecimal;
    if (every_string(ctx, m, &FP_TABLES, &hexadecimal))
        return -1;
    /* checkcode.code_llr: min(margin, fit + CODE_OTHER_TEXT_PENALTY, log_likelihood - hexadecimal), Python's min */
    double r = margin;
    if (fit + s->code_other_text_penalty < r)
        r = fit + s->code_other_text_penalty;
    if (ll - hexadecimal < r)
        r = ll - hexadecimal;
    *llr = r;
    return r >= s->code_llr;
}

/* ---------- tests: outputs of the reader given for a crop (fuzzing without a network) ---------- */

int hw_line_inject(hw_ctx *ctx, const uint8_t *pixels, int w, int h, int ink_width, int frames, const float *log_probs)
{
    if (w <= 0 || h <= 0 || ink_width < 0 || (ink_width && frames <= 0) || ctx->memos >= HW_LINE_MEMOS)
        return -1;
    const uint64_t hash = crop_hash(pixels, w, h);
    if (find_memo(ctx, pixels, w, h, hash))
        return -1;
    hw_line_memo m;
    memset(&m, 0, sizeof m);
    m.hash = hash;
    m.w = w;
    m.h = h;
    uint8_t *copy = hw_take(&ctx->arena, (size_t)w * (size_t)h);
    if (!copy)
        return -1;
    memcpy(copy, pixels, (size_t)w * (size_t)h);
    m.pixels = copy;
    if (ink_width) {
        const int classes = ctx->e->classes, height = ctx->e->word.input_height;
        m.ink_width = ink_width;
        m.frames = frames;
        m.ink = hw_take(&ctx->arena, (size_t)height * ink_width);
        m.log_probs = hw_take(&ctx->arena, (size_t)classes * frames * sizeof(float));
        if (!m.ink || !m.log_probs)
            return -1;
        memset(m.ink, 0, (size_t)height * ink_width);
        memcpy(m.log_probs, log_probs, (size_t)classes * frames * sizeof(float));
    }
    ctx->memo[ctx->memos++] = m;
    return 0;
}

/* ---------- sizes, for the bindings (native/__init__.py checks its structures against them) ---------- */

size_t hw_ctx_sizeof(void) { return sizeof(hw_ctx); }
size_t hw_engine_sizeof(void) { return sizeof(hw_engine); }
size_t hw_settings_sizeof(void) { return sizeof(hw_settings); }
size_t hw_line_memo_sizeof(void) { return sizeof(hw_line_memo); }
