/*
 * haller.h: the reading of a seed by the
 * harness in C (hw_read_seed, hw_seed.c) behind one entry point, a context on the memory of the caller, a plain
 * result, the corrections of the user computed on the readings kept.
 */
#if !defined(ESP_PLATFORM) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L   /* clock_gettime: the pace of the progress, display only */
#endif
#include "haller.h"
#include "haller_bench.h"
#include "hw_read.h"
#ifdef ESP_PLATFORM
#include "esp_timer.h"
#else
#include <time.h>
#endif

/* ---------- model and context ---------- */

struct haller_model {
    hw_engine engine;
};

struct haller_ctx {
    hw_ctx hw;
    hw_settings settings;
    const haller_model *model;
    uint8_t *memory;              /* the block of the caller after this struct */
    size_t size;
    /* progress of the reading in course (display only) */
    haller_progress_fn fn;
    void *user;
    haller_fingerprint_fn fingerprint;   /* of the host, or NULL (haller_set_fingerprint) */
    void *fingerprint_user;
    haller_progress progress;
    int64_t reported;             /* time of the last call (microseconds, monotonic) */
    int attempts, documents;
    double remaining;
};

/* the parts of the block: the cache of the outputs of the networks, the work of a
   call, the objects of the photo (and a copy of a photo whose rows are not contiguous). Each may be set at build
   time (-DMEMO_BYTES=...). The cache is emptied when full and its size changes no result, only the time: 16 MB, as
   context.MEMORY, holds the most measured on the benches (11.7 MB, a photo of the site) */
#ifndef MEMO_BYTES
#define MEMO_BYTES ((size_t)16 << 20)
#endif
#ifndef SCRATCH_BYTES
#define SCRATCH_BYTES ((size_t)12 << 20) /* the work of the Haller-2 detector: 9.6 MB; a narrower detector: 6.5 MB */
#endif
#ifndef SEARCH_BYTES
#define SEARCH_BYTES ((size_t)16 << 20)
#endif
#define SEARCH_PER_PIXEL 4
/* the analysis of the candidates kept (finish, haller_confirm, haller_choices): hw_analysis_size of 24 words of 30
   candidates, 409 KB with the default settings, and the 24 readings it is made of (16 KB) */
#define REVIEW_BYTES ((size_t)512 << 10)
#define ALIGN(n) (((n) + 15) & ~(size_t)15)

size_t haller_review_memory_size(void)
{
    return ALIGN(sizeof(struct haller_ctx)) + REVIEW_BYTES;
}

size_t haller_memory_size(int width, int height)
{
    if (width <= 0 || height <= 0)
        return 0;
    const size_t pixels = (size_t)width * height;
    return ALIGN(sizeof(struct haller_ctx)) + MEMO_BYTES + SCRATCH_BYTES + SEARCH_BYTES + SEARCH_PER_PIXEL * pixels
           + ALIGN(pixels);
}

int haller_bench_model(haller_model **model, const hw_engine *engine, void *memory, size_t memory_size)
{
    if (!model || !engine || !memory || memory_size < sizeof(haller_model))
        return HALLER_ERR_ARGUMENT;
    if (!engine->detector || engine->channels[HW_CH_FINGERPRINT] < 0)
        return HALLER_ERR_MODEL;   /* as haller_model_open: the detector of Haller-1 is not read by the C */
    haller_model *m = memory;
    m->engine = *engine;
    *model = m;
    return HALLER_OK;
}

/* ---------- the blob of the weights (HWB1, seedsigner.helpers.haller.blob) ---------- */

struct haller_model_storage {
    haller_model model;
    hw_network reader;
    hw_detector detector;
    hw_trie trie;
};

static const uint8_t *entry(const uint8_t *blob, size_t size, const char *name, size_t *length)
{
    if (size < 8 || memcmp(blob, "HWB1", 4))
        return NULL;
    uint32_t count;
    memcpy(&count, blob + 4, 4);
    if ((size_t)count > (size - 8) / 48)
        return NULL;
    for (uint32_t i = 0; i < count; i++) {
        const uint8_t *e = blob + 8 + 48 * (size_t)i;
        char n[41];
        memcpy(n, e, 40);
        n[40] = 0;
        if (strcmp(n, name))
            continue;
        uint32_t at, len;
        memcpy(&at, e + 40, 4);
        memcpy(&len, e + 44, 4);
        if ((size_t)at > size || (size_t)len > size - at || at % 16)
            return NULL;   /* every array starts on 16 bytes (the blob itself is aligned): int16 and int32 loads */
        *length = len;
        return blob + at;
    }
    return NULL;
}

/* an array of the blob of exactly `bytes` bytes, or NULL */
static const void *array(const uint8_t *blob, size_t size, const char *prefix, const char *name, size_t bytes)
{
    char full[48];
    size_t len, p = strlen(prefix), n = strlen(name);
    if (p + n >= sizeof full)
        return NULL;
    memcpy(full, prefix, p);
    memcpy(full + p, name, n + 1);
    const uint8_t *a = entry(blob, size, full, &len);
    return a && (bytes == (size_t)-1 || len == bytes) ? a : NULL;
}

static size_t length_of(const uint8_t *blob, size_t size, const char *name)
{
    size_t len = 0;
    return entry(blob, size, name, &len) ? len : 0;
}

/* need not NULL: the bytes of memory needed by the model in *need, memory holding the storage only */
static int model_open(haller_model **model, const void *blob_, size_t size, void *memory, size_t memory_size,
                      size_t *need)
{
    const uint8_t *blob = blob_;
    if (!model || !blob || !memory || memory_size < sizeof(struct haller_model_storage) || ((uintptr_t)blob & 15))
        return HALLER_ERR_ARGUMENT;
    struct haller_model_storage *st = memory;
    memset(st, 0, sizeof *st);
    uint8_t *spare = (uint8_t *)memory + ALIGN(sizeof *st);
    size_t left = memory_size - ALIGN(sizeof *st);
    /* the reader (native.network): channels from the biases, classes from the output rows */
    static const char *const layers[6] = {"b1", "b2", "b3", "b4", "t1", "t2"};
    const int c1 = (int)(length_of(blob, size, "R.b1.bias") / 4), c2 = (int)(length_of(blob, size, "R.b2.bias") / 4);
    const int c3 = (int)(length_of(blob, size, "R.b3.bias") / 4), hidden = (int)(length_of(blob, size, "R.t1.bias") / 4);
    if (c1 <= 0 || c2 <= 0 || c3 <= 0 || hidden <= 0 || c1 % 2 || c2 % 2 || c3 % 2 || hidden % 2)
        return HALLER_ERR_MODEL;
    const size_t rows = length_of(blob, size, "R.out.weight") / (2 * (size_t)hidden);
    const int classes = rows == HW_MAX_CLASSES ? HW_MAX_CLASSES : HW_NUM_CLASSES;
    const int shapes[6][3] = {{c1, 9, 1}, {c2, 9, c1}, {c3, 9, c2}, {c3, 9, c3}, {hidden, 3, 2 * c3},
                              {hidden, 3, hidden}};
    hw_network *net = &st->reader;
    net->c1 = c1, net->c2 = c2, net->c3 = c3, net->hidden = hidden, net->classes = classes;
    for (int i = 0; i < 6; i++) {
        char name[16];
        const size_t outputs = (size_t)shapes[i][0];
        memcpy(name, layers[i], 3);
        strcpy(name + 2, ".weight");
        net->w[i] = array(blob, size, "R.", name, outputs * shapes[i][1] * shapes[i][2] * 2);
        strcpy(name + 2, ".bias");
        net->b[i] = array(blob, size, "R.", name, outputs * 4);
        strcpy(name + 2, ".mul");
        net->m[i] = array(blob, size, "R.", name, outputs * 4);
        if (!net->w[i] || !net->b[i] || !net->m[i])
            return HALLER_ERR_MODEL;
    }
    net->wo = array(blob, size, "R.", "out.weight", (size_t)classes * hidden * 2);
    net->so = array(blob, size, "R.", "out.scale", (size_t)classes * 4);
    net->bo = array(blob, size, "R.", "out.bias", (size_t)classes * 4);
    if (!net->wo || !net->so || !net->bo)
        return HALLER_ERR_MODEL;
    /* the detector (native.detector) */
    static const char *const dl[HW_DETECTOR_LAYERS] = {"e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8",
                                                       "d4", "d3", "d2", "d1"};
    hw_detector *det = &st->detector;
    int ch[HW_DETECTOR_LAYERS];
    for (int i = 0; i < HW_DETECTOR_LAYERS; i++) {
        char name[16];
        memcpy(name, "D.", 2);
        memcpy(name + 2, dl[i], 2);
        strcpy(name + 4, ".bias");
        ch[i] = (int)(length_of(blob, size, name) / 4);
        if (ch[i] <= 0 || ch[i] % 4)
            return HALLER_ERR_MODEL;
        det->channels[i] = ch[i];
    }
    const int inputs[HW_DETECTOR_LAYERS] = {1, ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[5] + ch[7],
                                            ch[2] + ch[8], ch[1] + ch[9], ch[0] + ch[10]};
    for (int i = 0; i < HW_DETECTOR_LAYERS; i++) {
        char name[16];
        memcpy(name, dl[i], 2);
        strcpy(name + 2, ".weight");
        det->w[i] = array(blob, size, "D.", name, (size_t)ch[i] * 9 * inputs[i] * 2);
        strcpy(name + 2, ".bias");
        det->b[i] = array(blob, size, "D.", name, (size_t)ch[i] * 4);
        strcpy(name + 2, ".mul");
        det->m[i] = array(blob, size, "D.", name, (size_t)ch[i] * 4);
        if (!det->w[i] || !det->b[i] || !det->m[i])
            return HALLER_ERR_MODEL;
    }
    det->wo = array(blob, size, "D.", "head.weight", (size_t)HW_DETECTOR_OUTPUTS * 9 * ch[11] * 2);
    det->so = array(blob, size, "D.", "head.scale", HW_DETECTOR_OUTPUTS * 4);
    det->bo = array(blob, size, "D.", "head.bias", HW_DETECTOR_OUTPUTS * 4);
    if (!det->wo || !det->so || !det->bo)
        return HALLER_ERR_MODEL;
    /* the weights reordered for the scalar path (ARM), in the memory of the model */
    const size_t pn = hw_network_pack_size(net), pd = hw_detector_pack_size(det);
    if (need) {
        *need = ALIGN(sizeof *st) + ALIGN(pn) + ALIGN(pd);
        return HALLER_OK;
    }
    if (ALIGN(pn) + ALIGN(pd) > left)
        return HALLER_ERR_MEMORY;
    if (pn)
        hw_network_pack(net, spare);
    if (pd)
        hw_detector_pack(det, spare + ALIGN(pn));
    /* the dictionary: prefix tree of the full words then their abbreviated forms, the abbreviable words */
    const size_t nodes = length_of(blob, size, "trie_parent") / 4, ends = length_of(blob, size, "trie_word_end") / 4;
    const size_t abbreviated = length_of(blob, size, "abbrev") / 4;
    st->trie.nodes = (int)nodes;
    st->trie.words = (int)ends;
    st->trie.parent = array(blob, size, "", "trie_parent", nodes * 4);
    st->trie.letter = array(blob, size, "", "trie_letter", nodes * 2);
    st->trie.word_end = array(blob, size, "", "trie_word_end", ends * 4);
    const int32_t *abbrev = array(blob, size, "", "abbrev", abbreviated * 4);
    if (!nodes || !st->trie.parent || !st->trie.letter || !st->trie.word_end || !abbrev || ends != 2048 + abbreviated)
        return HALLER_ERR_MODEL;
    /* the channels of the detector (word, number, card, height, card kernel, link, fingerprint, code, other text) */
    const int32_t *channels = array(blob, size, "", "channels", 9 * 4);
    if (!channels || channels[HW_CH_FINGERPRINT] < 0)
        return HALLER_ERR_MODEL;   /* (a detector without reassigned channels: Haller-1, not read by the C) */
    hw_engine *e = &st->model.engine;
    e->net = net;
    e->classes = classes;
    e->trie = &st->trie;
    e->words = 2048;
    e->abbreviable = abbrev;
    e->abbreviated = (int)abbreviated;
    e->beam = 30.0f;              /* decoder.DEFAULT_BEAM */
    e->word.numpy2 = 1;
    e->word.input_height = HW_INPUT_HEIGHT;
    e->word.max_input_width = 256;   /* preprocess.MAX_INPUT_WIDTH, WORKING_HEIGHT, RULE_TEXT_HEIGHTS, RULE_CROP_HEIGHTS */
    e->word.working_height = 64;
    e->word.rule_text_heights = 3.0;
    e->word.rule_crop_heights = 1.6;
    e->detector = det;
    for (int i = 0; i < 9; i++)
        e->channels[i] = channels[i];
    /* the factor of the height map of the detector (detector_height_factor of the manifest): 1 without the entry */
    const double *factor = array(blob, size, "", "height_factor", sizeof(double));
    e->height_factor = 1.0;
    if (factor) {
        double f;
        memcpy(&f, factor, sizeof f);
        if (!(f > 0 && f < 100))
            return HALLER_ERR_MODEL;
        e->height_factor = f;
    }
    *model = &st->model;
    return HALLER_OK;
}

int haller_model_open(haller_model **model, const void *blob, size_t size, void *memory, size_t memory_size)
{
    return model_open(model, blob, size, memory, memory_size, NULL);
}

size_t haller_model_memory_size(const void *blob, size_t size)
{
    struct haller_model_storage st;
    haller_model *model;
    size_t need = 0;
    return model_open(&model, blob, size, &st, sizeof st, &need) ? 0 : need;
}

int haller_init(haller_ctx **ctx, const haller_model *model, void *memory, size_t size)
{
    if (!ctx || !model || !memory)
        return HALLER_ERR_ARGUMENT;
    if (size < haller_review_memory_size())   /* haller_read checks the size it needs */
        return HALLER_ERR_MEMORY;
    haller_ctx *c = memory;
    memset(c, 0, sizeof *c);
    c->model = model;
    c->settings = hw_settings_default;
    c->memory = (uint8_t *)memory + ALIGN(sizeof *c);
    c->size = size - ALIGN(sizeof *c);
    *ctx = c;
    return HALLER_OK;
}

void haller_set_fingerprint(haller_ctx *ctx, haller_fingerprint_fn fn, void *user)
{
    if (!ctx)
        return;
    ctx->fingerprint = fn;
    ctx->fingerprint_user = user;
}

void haller_wipe(haller_ctx *ctx)
{
    if (!ctx)
        return;
    /* the whole block, by wide stores (memset); the barrier keeps the compiler from leaving out the stores to memory
     * that is not read afterwards (a byte loop through a volatile pointer took 0.36 s for 13.6 MB on the ESP32-P4) */
    memset(ctx->memory, 0, ctx->size);
    __asm__ __volatile__("" : : "r"(ctx->memory) : "memory");
    volatile uint8_t *q = (volatile uint8_t *)ctx;
    for (size_t i = 0; i < sizeof *ctx; i++)
        q[i] = 0;
}

hw_settings *haller_bench_settings(haller_ctx *ctx)
{
    return &ctx->settings;
}

/* ---------- progress (handwriting.Progress, as one event) ---------- */

/* the clock of the pace of the calls: nothing of the reading depends on it */
static int64_t now_us(void)
{
#ifdef ESP_PLATFORM
    return esp_timer_get_time();
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000 + t.tv_nsec / 1000;
#endif
}

#define PACE_US 100000 /* the bar alone: at most one call every 0.1 s */

static void report(haller_ctx *c)
{
    if (c->fn) {
        c->reported = now_us();
        c->fn(&c->progress, c->user);
    }
}

static void on_step(void *user, double cost)
{
    haller_ctx *c = user;
    const double share = c->remaining <= 2 * cost ? 0.5 : cost / c->remaining;
    c->remaining = c->remaining - cost > 0.0 ? c->remaining - cost : 0.0;
    c->progress.fraction = (float)(c->progress.fraction + (1 - c->progress.fraction) * share);
    if (c->fn && now_us() - c->reported >= PACE_US)
        report(c);
}

static void quad_points(const double *q, haller_point *out)
{
    for (int j = 0; j < 4; j++)
        out[j].x = (float)q[2 * j], out[j].y = (float)q[2 * j + 1];
}

/* an attempt, the document it found (outline: the box of its words on the photo), the first reading of a word */
static void on_event(void *user, int what, const hw_layout *l, int k, const hw_word_reading *w)
{
    haller_ctx *c = user;
    haller_progress *p = &c->progress;
    if (what == HW_EVENT_ATTEMPT) {
        p->attempt = ++c->attempts;
        p->attempt_kind = k;
        p->document = p->document_kind = p->word = -1;
        p->document_count = 0;
        p->document_settled = 0;
    } else if (what == HW_EVENT_DOCUMENT) {
        p->document = c->documents++;
        p->document_kind = l->kind == 1 ? 0 : l->kind == 2 ? 1 : 2;   /* card12, card24, list */
        p->document_count = l->count;
        p->document_settled = 0;
        double x0 = l->quads[0], y0 = l->quads[1], x1 = x0, y1 = y0;
        for (int i = 0; i < 4 * l->count; i++) {
            const double x = l->quads[2 * i], y = l->quads[2 * i + 1];
            x0 = x < x0 ? x : x0, x1 = x > x1 ? x : x1, y0 = y < y0 ? y : y0, y1 = y > y1 ? y : y1;
        }
        const double box[8] = {x0, y0, x1, y0, x1, y1, x0, y1};
        quad_points(box, p->document_outline);
        p->word = -1;
    } else {
        p->document_settled = 1;   /* its words are being read */
        p->word = k;
        p->word_read = w->n > 0 ? (uint16_t)w->word[0] : HALLER_NO_WORD;
        quad_points(l->quads + 8 * k, p->word_outline);
    }
    report(c);
}

static void on_expect(void *user, double remaining)
{
    ((haller_ctx *)user)->remaining = remaining;
}

static void on_stage(void *user, const char *name, int done, int total)
{
    static const struct {
        const char *name;
        haller_stage stage;
    } stages[] = {{"find", HALLER_STAGE_FIND}, {"closer", HALLER_STAGE_CLOSER}, {"lines", HALLER_STAGE_LINES},
                  {"numbers", HALLER_STAGE_NUMBERS}, {"order", HALLER_STAGE_ORDER}, {"words", HALLER_STAGE_WORDS},
                  {"reread", HALLER_STAGE_REREAD}, {"spare", HALLER_STAGE_FINGERPRINT},
                  {"fp_read", HALLER_STAGE_FINGERPRINT}, {"fp_check", HALLER_STAGE_FINGERPRINT},
                  {"code", HALLER_STAGE_CODE}};
    haller_ctx *c = user;
    for (size_t i = 0; i < sizeof stages / sizeof stages[0]; i++)
        if (!strcmp(name, stages[i].name)) {
            const int changed = c->progress.stage != stages[i].stage;
            c->progress.stage = stages[i].stage;
            c->progress.done = done;
            c->progress.total = total;
            /* a new stage at once; its counts (numbers, fingerprints) at the pace of the bar; the words: on_event */
            if (changed || (c->fn && now_us() - c->reported >= PACE_US))
                report(c);
            return;
        }
}

/* ---------- the private state of a result (read by haller_confirm) ---------- */

typedef struct {
    uint32_t magic;
    uint32_t doubtful;            /* positions doubtful in the reading (SeedReading.doubtful) */
    uint32_t fit_low;             /* positions read where the reader sees no BIP39 word (fit < WORD_FIT_LOW) */
    uint8_t verified, mismatch, incoherent, cut_across, ambiguous, code_match, code_corrected, pad;
    double min_seed_probability;
    uint16_t code_checked[HALLER_MAX_WORDS];
} state;

#define MAGIC 0x48414c52u   /* "HALR" */

typedef char state_fits[sizeof(state) <= sizeof(((haller_result *)0)->state) ? 1 : -1];

/* the memory of the analysis of the candidates kept: the start of the block, which holds nothing of a reading once
   it is read (the crops cached are dropped by the next reading) */
static void use_review_memory(haller_ctx *c)
{
    c->hw.search_base = c->memory;
    c->hw.search_size = c->size;
    c->hw.search = hw_arena_of(c->memory, c->size);
    c->hw.analysis_whole = 1;   /* one analysis: its state where it is computed, within REVIEW_BYTES */
}

/* the result from the words (candidates kept), the words confirmed and the state: analysis, status, caveat,
   doubtful words, review */
static int finish(haller_ctx *c, haller_result *r)
{
    const hw_settings *s = &c->settings;
    state st;
    memcpy(&st, r->state, sizeof st);
    const int n = r->count;
    uint8_t doubtful[HALLER_MAX_WORDS] = {0};
    int confirmed = 0, all_verified = 1;
    /* the readings in the memory of the review, not on the stack (16 KB) */
    c->hw.s = &c->settings;
    use_review_memory(c);
    hw_word_reading *words = hw_take(&c->hw.search, (size_t)HALLER_MAX_WORDS * sizeof(hw_word_reading));
    if (!words)
        return HALLER_ERR_MEMORY;
    for (int k = 0; k < n; k++) {
        const haller_word *w = &r->words[k];
        memset(&words[k], 0, sizeof words[k]);
        if (w->confirmed) {
            words[k].n = 1;
            words[k].word[0] = w->word;
            words[k].score[0] = 0.0;
            confirmed++;
            if (!st.verified || w->word != w->candidate[0])
                all_verified = 0;
        } else {
            words[k].n = w->candidates;
            for (int j = 0; j < w->candidates; j++)
                words[k].word[j] = w->candidate[j], words[k].score[j] = w->log_likelihood[j];
        }
        doubtful[k] = (st.doubtful >> k) & 1;
    }
    hw_analysis a;
    if (hw_analyze(&c->hw, words, n, doubtful, st.min_seed_probability, &a))
        return HALLER_ERR_MEMORY;
    /* the seed proposed, the positions uncertain (Analysis.uncertain) */
    int32_t position, others[8];
    double confidence;
    int32_t marked;
    int32_t mnemonic[HALLER_MAX_WORDS];
    const int status = hw_analysis_result(a.state, mnemonic, &confidence, &marked);
    for (int k = 0; k < n; k++) {
        r->words[k].word = (uint16_t)mnemonic[k];
        r->words[k].doubtful = 0;
    }
    for (int i = 0; i < marked; i++) {
        hw_analysis_uncertain(a.state, i, &position, others);
        r->words[position].doubtful = 1;
    }
    r->checksum_valid = status != 0;
    /* trust(confirmed) and the caveat, in the order of the contract; the confidence of the reader is the same level
       without the verification by the fingerprint (haller_result.confidence) */
    int fit_low = 0;
    for (int k = 0; k < n; k++)
        fit_low |= (st.fit_low >> k) & 1;
    const int ambiguous = st.ambiguous && confirmed < n;
    int unverified;
    if (st.mismatch || st.incoherent || st.cut_across || ambiguous || fit_low)
        unverified = 1;
    else if (status == 2)
        unverified = 3;
    else if (status == 1 && confidence >= s->min_medium_seed_probability)
        unverified = 2;
    else
        unverified = 1;
    const int level = st.verified && all_verified ? 4 : unverified;
    if (level < 4)
        r->caveat = st.mismatch ? HALLER_CAVEAT_FINGERPRINT_MISMATCH : st.cut_across ? HALLER_CAVEAT_CARD_AT_EDGE
                    : ambiguous ? HALLER_CAVEAT_AMBIGUOUS_ORDER : st.incoherent ? HALLER_CAVEAT_NUMBERS_DISAGREE
                    : fit_low ? HALLER_CAVEAT_UNKNOWN_WORD : HALLER_CAVEAT_NO_FINGERPRINT;
    static const haller_status levels[5] = {HALLER_LOW, HALLER_LOW, HALLER_MEDIUM, HALLER_HIGH, HALLER_VERIFIED};
    r->status = levels[level];
    r->confidence = levels[unverified];
    if (level == 4)
        r->caveat = HALLER_CAVEAT_NONE;
    /* review: optional when the checksum passes, the seed is verified and the code read matches it, uncorrected */
    int same_code = st.code_match && !st.code_corrected && status != 0 && level == 4;
    for (int k = 0; k < n && same_code; k++)
        same_code = st.code_checked[k] == mnemonic[k];
    r->review_optional = same_code;
    int at = 0;
    for (int pass = 0; pass < 3; pass++)
        for (int k = 0; k < n; k++) {
            const int suggested = r->suggestion[k] != HALLER_NO_WORD, doubt = r->words[k].doubtful;
            if ((pass == 0 && suggested) || (pass == 1 && !suggested && doubt) || (pass == 2 && !suggested && !doubt))
                r->review_order[at++] = (uint8_t)k;
        }
    return HALLER_OK;
}

/* ---------- haller_read ---------- */

int haller_read(haller_ctx *ctx, const uint8_t *gray, int width, int height, int stride, haller_progress_fn progress,
                void *user, haller_result *result)
{
    if (!ctx || !gray || !result || width < 8 || height < 8 || stride < width)
        return HALLER_ERR_ARGUMENT;
    const size_t pixels = (size_t)width * height;
    const size_t copy = stride != width ? ALIGN(pixels) : 0;   /* a copy of a photo whose rows are not contiguous */
    if (ctx->size < MEMO_BYTES + SCRATCH_BYTES + SEARCH_BYTES + SEARCH_PER_PIXEL * pixels + copy)
        return HALLER_ERR_MEMORY;
    memset(result, 0, sizeof *result);
    uint8_t *memo = ctx->memory, *scratch = memo + MEMO_BYTES, *photo = scratch + SCRATCH_BYTES;
    uint8_t *search = photo + copy;
    const size_t search_size = ctx->size - MEMO_BYTES - SCRATCH_BYTES - copy;
    const uint8_t *rows = gray;
    if (stride != width) {
        for (int y = 0; y < height; y++)
            memcpy(photo + (size_t)y * width, gray + (size_t)y * stride, (size_t)width);
        rows = photo;
    }
    hw_engine engine = ctx->model->engine;
    engine.word.numpy2 = 1; /* the arithmetic profile of production */
    if (hw_ctx_init(&ctx->hw, &ctx->settings, &engine, memo, MEMO_BYTES, search, search_size, scratch, SCRATCH_BYTES)
        || hw_ctx_photo(&ctx->hw, rows, width, height))
        return HALLER_ERR_MEMORY;
    /* the context of libsecp256k1 (fingerprints of seeds) randomized from the photo itself */
    uint64_t x = 1469598103934665603ULL;
    for (size_t i = 0; i < pixels; i += 97)
        x = (x ^ rows[i]) * 1099511628211ULL;
    for (int i = 0; i < 32; i++) {
        x = (x ^ (uint64_t)i) * 1099511628211ULL;
        ctx->hw.random32[i] = (uint8_t)(x >> 56);
    }
    ctx->hw.fingerprint = ctx->fingerprint;
    ctx->hw.fingerprint_user = ctx->fingerprint_user;
    ctx->fn = progress;
    ctx->user = user;
    memset(&ctx->progress, 0, sizeof ctx->progress);
    ctx->progress.done = ctx->progress.total = -1;
    ctx->progress.attempt = 1;
    ctx->attempts = ctx->documents = 0;
    ctx->progress.document = ctx->progress.document_kind = ctx->progress.word = -1;
    ctx->remaining = ctx->settings.detector_cost + 12 * ctx->settings.word_cost;
    hw_ctx_callbacks(&ctx->hw, on_step, on_stage, NULL, ctx);
    ctx->hw.expect = on_expect;
    ctx->hw.event = on_event;
    ctx->progress.stage = HALLER_STAGE_FIND;
    report(ctx);
    hw_seed_reading r;
    hw_not_found nf;
    const int found = hw_read_seed(&ctx->hw, &r, &nf);
    hw_ctx_callbacks(&ctx->hw, NULL, NULL, NULL, NULL);
    ctx->hw.expect = NULL;
    ctx->hw.event = NULL;
    if (found < 0)
        return HALLER_ERR_MEMORY;
    for (int k = 0; k < HALLER_MAX_WORDS; k++)
        result->suggestion[k] = HALLER_NO_WORD;
    if (!found) {
        result->status = HALLER_NOT_FOUND;
        result->failure = nf.at_edge && nf.card ? HALLER_FAILURE_CARD_CUT_OFF : nf.at_edge ? HALLER_FAILURE_WORDS_CUT_OFF
                          : nf.small ? HALLER_FAILURE_TOO_SMALL : nf.line_count ? HALLER_FAILURE_WRONG_COUNT
                          : HALLER_FAILURE_NO_WORDS;
        result->found_count = nf.line_count;
        ctx->progress.fraction = 1.0f;
        report(ctx);
        return HALLER_OK;
    }
    const hw_layout *l = r.layout;
    result->count = r.n;
    state st;
    memset(&st, 0, sizeof st);
    st.magic = MAGIC;
    st.min_seed_probability = r.min_seed_probability;
    st.verified = (uint8_t)r.verified;
    st.mismatch = r.check && r.check->status == HW_FP_MISMATCH;
    st.incoherent = (uint8_t)r.numbers_incoherent;
    for (int i = 0; i < l->cut_after_n; i++)
        st.cut_across |= l->cut_after[i] == 0;
    st.ambiguous = (uint8_t)r.ambiguous_order;
    for (int k = 0; k < r.n; k++) {
        haller_word *w = &result->words[k];
        const hw_word_reading *v = &r.words[k];
        w->candidates = (uint8_t)v->n;
        for (int j = 0; j < v->n; j++)
            w->candidate[j] = (uint16_t)v->word[j], w->log_likelihood[j] = v->score[j];
        quad_points(l->quads + 8 * r.order[k], w->outline);
        w->paper = (uint8_t)l->fill;
        st.doubtful |= (uint32_t)(r.doubtful[k] != 0) << k;
        st.fit_low |= (uint32_t)(v->fit < ctx->settings.word_fit_low) << k;
    }
    result->fingerprint = !r.fingerprint && !r.check ? HALLER_LINE_ABSENT
                          : !r.check ? HALLER_LINE_UNREADABLE
                          : r.check->status == HW_FP_VERIFIED ? HALLER_LINE_MATCH : HALLER_LINE_MISMATCH;
    if (r.check)
        memcpy(result->fingerprint_text, r.check->text, 9);
    if (r.code) {
        result->check_code = r.code->status == 1 ? HALLER_LINE_MATCH : HALLER_LINE_MISMATCH;
        memcpy(result->check_code_text, r.code->text, 8);
        st.code_match = r.code->status == 1;
        for (int k = 0; k < r.code->nchecked && k < HALLER_MAX_WORDS; k++)
            st.code_checked[k] = (uint16_t)r.code->checked[k];
        if (r.code->has_suggestion)
            for (int i = 0; i < r.code->npositions; i++)
                result->suggestion[r.code->positions[i]] = (uint16_t)r.code->suggestion[r.code->positions[i]];
    } else if (ctx->settings.check_code && r.code_traces) {
        /* a line at least as likely a check code as other text, not read as one (hw_seed_reading.code_traces) */
        result->check_code = HALLER_LINE_UNREADABLE;
    }
    memcpy(result->state, &st, sizeof st);
    const int done = finish(ctx, result);
    ctx->progress.fraction = 1.0f;
    report(ctx);
    return done;
}

/* ---------- corrections of the user ---------- */

int haller_confirm(haller_ctx *ctx, const haller_result *in, int position, uint16_t word, haller_result *out)
{
    state st;
    if (!ctx || !in || !out || position < 0 || position >= in->count || word >= 2048)
        return HALLER_ERR_ARGUMENT;
    memcpy(&st, in->state, sizeof st);
    if (st.magic != MAGIC)
        return HALLER_ERR_ARGUMENT;
    if (out != in)
        *out = *in;
    out->words[position].confirmed = 1;
    out->words[position].word = word;
    /* the word confirmed is kept by finish: its readings stay for a later change */
    const uint16_t keep = word;
    const int done = finish(ctx, out);
    out->words[position].word = keep;
    return done;
}

int haller_choices(haller_ctx *ctx, const haller_result *result, int position, haller_choice *out, int max)
{
    if (!ctx || !result || !out || position < 0 || position >= result->count || max < 0)
        return HALLER_ERR_ARGUMENT;
    state st;
    memcpy(&st, result->state, sizeof st);
    if (st.magic != MAGIC)
        return HALLER_ERR_ARGUMENT;
    const int n = result->count;
    uint8_t doubtful[HALLER_MAX_WORDS] = {0};
    ctx->hw.s = &ctx->settings;
    use_review_memory(ctx);
    hw_word_reading *words = hw_take(&ctx->hw.search, (size_t)HALLER_MAX_WORDS * sizeof(hw_word_reading));
    if (!words)
        return HALLER_ERR_MEMORY;
    for (int k = 0; k < n; k++) {
        const haller_word *w = &result->words[k];
        memset(&words[k], 0, sizeof words[k]);
        if (w->confirmed && k != position) {
            words[k].n = 1;
            words[k].word[0] = w->word;
        } else {
            words[k].n = w->candidates;
            for (int j = 0; j < w->candidates; j++)
                words[k].word[j] = w->candidate[j], words[k].score[j] = w->log_likelihood[j];
        }
        doubtful[k] = (st.doubtful >> k) & 1;
    }
    hw_analysis a;
    if (hw_analyze(&ctx->hw, words, n, doubtful, st.min_seed_probability, &a))
        return HALLER_ERR_MEMORY;
    int32_t ids[HALLER_MAX_CANDIDATES + 1];
    double p[HALLER_MAX_CANDIDATES + 1];
    const int m = hw_analysis_options(a.state, position, max < HALLER_MAX_CANDIDATES ? max : HALLER_MAX_CANDIDATES,
                                      ids, p);
    for (int i = 0; i < m; i++)
        out[i].word = (uint16_t)ids[i], out[i].probability = (float)p[i];
    return m;
}

/* ---------- the image of a word, the words ---------- */

int haller_word_image(const uint8_t *gray, int width, int height, int stride, const haller_word *word, uint8_t *out,
                      int out_width, int out_height)
{
    if (!gray || !word || !out || width <= 0 || height <= 0 || stride < width || out_width <= 0 || out_height <= 0)
        return HALLER_ERR_ARGUMENT;
    double src[8], dst[8] = {0, 0, out_width, 0, out_width, out_height, 0, out_height}, a[8];
    for (int j = 0; j < 4; j++)
        src[2 * j] = word->outline[j].x, src[2 * j + 1] = word->outline[j].y;
    if (hw_homography(src, dst, a))
        return HALLER_ERR_ARGUMENT;
    /* (rows `stride` bytes apart: the columns beyond the width are read as the photo) */
    hw_transform_perspective(gray, stride, height, a, out_width, out_height, word->paper, out);
    return HALLER_OK;
}

int haller_check_code(const uint16_t *words, int count, char out[8])
{
    static const char letters[] = "GHJKMNPQRSTUWXYZ";   /* checkcode.ALPHABET */
    if (!words || !out || count < 12 || count > HALLER_MAX_WORDS || count % 3)
        return HALLER_ERR_ARGUMENT;
    int32_t indices[HALLER_MAX_WORDS], parity[2];
    for (int k = 0; k < count; k++) {
        if (words[k] >= 2048)
            return HALLER_ERR_ARGUMENT;
        indices[k] = words[k];
    }
    if (hw_cc_parity(indices, count, 2, parity))
        return HALLER_ERR_ARGUMENT;
    /* each parity symbol of 12 bits: three letters of 4 bits, most significant first */
    int at = 0;
    for (int g = 0; g < 2; g++) {
        if (g)
            out[at++] = ' ';
        for (int shift = 8; shift >= 0; shift -= 4)
            out[at++] = letters[(parity[g] >> shift) & 15];
    }
    out[at] = 0;
    return HALLER_OK;
}

const char *haller_bip39_word(uint16_t index)
{
    return index < 2048 ? hw_bip39_words[index] : "";
}

int haller_bip39_index(const char *word)
{
    if (!word)
        return -1;
    int lo = 0, hi = 2047;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2, c = strcmp(hw_bip39_words[mid], word);
        if (!c)
            return mid;
        if (c < 0)
            lo = mid + 1;
        else
            hi = mid - 1;
    }
    return -1;
}

const char *haller_error_text(int error)
{
    switch (error) {
    case HALLER_OK:
        return "ok";
    case HALLER_ERR_ARGUMENT:
        return "invalid argument";
    case HALLER_ERR_MEMORY:
        return "memory block too small";
    case HALLER_ERR_MODEL:
        return "weights of another format or version";
    }
    return "unknown error";
}
