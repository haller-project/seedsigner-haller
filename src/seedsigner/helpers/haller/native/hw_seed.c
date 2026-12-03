/*
 * Reading of a seed on the photo of the context: the search and reading of the words, a second search without the
 * words that may be scribbled over, the guards of a valid seed, the check of the fingerprint line and the check code
 * below the words.
 */
#include "hw_read.h"

/* ---------- guards of a valid seed ---------- */

/* a handwritten word left out of the layout makes every word uncertain; else the seed must reach
   min_detector_seed_probability */
static int guard(hw_ctx *ctx, hw_seed_reading *r)
{
    const hw_settings *s = ctx->s;
    const hw_layout *l = r->layout;
    for (int i = 0; i < l->left; i++)
        if (l->left_out[5 * i] >= s->left_out_score && l->left_out[5 * i + 1] >= s->left_out_length) {
            r->disputed = 1;
            for (int k = 0; k < r->n; k++)
                r->doubtful[k] = 1;
            return hw_analyze(ctx, r->words, r->n, r->doubtful, r->min_seed_probability, &r->analysis);
        }
    if (s->min_detector_seed_probability > r->min_seed_probability)
        r->min_seed_probability = s->min_detector_seed_probability;
    return hw_analyze(ctx, r->words, r->n, r->doubtful, r->min_seed_probability, &r->analysis);
}

/* positions whose crop reads as no single word (digits after the first letter of the free reading) */
static int word_roles(hw_ctx *ctx, const hw_seed_reading *r, uint8_t *found)
{
    const hw_settings *s = ctx->s;
    const int classes = ctx->e->classes;
    for (int k = 0; k < r->n; k++) {
        found[k] = 0;
        const hw_crop *c = &r->words[k].image;
        if (!c->pixels || !c->w || !c->h)
            continue;
        hw_line_memo *m;
        const int ink = hw_line_outputs(ctx, c->pixels, c->w, c->h, 0, &m);
        if (ink < 0)
            return HW_FAIL;
        if (!ink)
            continue;
        /* the best class at each frame (space merged into the blank), repeats and blanks collapsed: the free reading */
        hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
        float *lp = hw_take(&a, (size_t)HW_NUM_CLASSES * m->frames * sizeof(float));
        int *text = hw_take(&a, (size_t)(m->frames + 1) * sizeof(int));
        if (a.failed)
            return HW_FAIL;
        if (classes == HW_NUM_CLASSES)
            memcpy(lp, m->log_probs, (size_t)HW_NUM_CLASSES * m->frames * sizeof(float));
        else
            hw_merge_space(m->log_probs, classes, m->frames, lp);
        int n = 0, previous = -1;
        for (int t = 0; t < m->frames; t++) {
            int best = 0;
            for (int cl = 1; cl < HW_NUM_CLASSES; cl++)
                if (lp[(size_t)cl * m->frames + t] > lp[(size_t)best * m->frames + t])
                    best = cl;
            if (best != previous && best > 0)
                text[n++] = best;
            previous = best;
        }
        int first_letter = -1, digits = 0;
        for (int i = 0; i < n && first_letter < 0; i++)
            if (text[i] < HW_FIRST_DIGIT)
                first_letter = i;
        if (first_letter >= 0)
            for (int i = first_letter; i < n; i++)
                digits += text[i] >= HW_FIRST_DIGIT;
        if (digits >= s->digit_words) {
            found[k] = 1;
        } else if (digits >= 1) {
            /* one digit after a letter: the crop read as a fingerprint against its best word (loose margin) */
            if (hw_line_outputs(ctx, c->pixels, c->w, c->h, 1, &m) < 0)
                return HW_FAIL;
            double margin, fit;
            if (hw_fp_margins(ctx, m, &margin, &fit))
                return HW_FAIL;
            double v = margin;
            if (fit + s->other_text_penalty < v)
                v = fit + s->other_text_penalty;
            found[k] = v >= s->loose_fingerprint_llr;
        }
    }
    return 0;
}

/* words of a valid seed that read as no single word become uncertain */
static int guard_roles(hw_ctx *ctx, hw_seed_reading *r)
{
    if (r->verified)
        return 0;
    uint8_t found[64];
    if (word_roles(ctx, r, found))
        return HW_FAIL;
    int more = 0;
    for (int k = 0; k < r->n; k++)
        if (found[k] && !r->doubtful[k])
            r->doubtful[k] = 1, more = 1;
    return more ? hw_analyze(ctx, r->words, r->n, r->doubtful, r->min_seed_probability, &r->analysis) : 0;
}

/* ---------- the check code: two parity symbols of the words, written as 6 letters below them ---------- */

static const char CODE_LETTERS[] = "GHJKMNPQRSTUWXYZ";

/* probability of one code (6 letter indices) under the reading of the code line (hw_fp_mixture, no shift) */
static int code_probability(hw_ctx *ctx, const hw_code_check *c, const int32_t *code, double *out)
{
    const hw_lattice_tables *t = hw_lattice(6);
    double score = 0.0;
    if (c->ll == c->ll && c->ll - c->ll == 0) {
        hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
        double *mask = hw_take(&a, 6 * 16 * sizeof(double));
        const size_t size = hw_fp_forward_work_size(c->memo->frames, 1, 6, t->count, t->longest);
        double *work = hw_take(&a, size + 8);
        if (a.failed)
            return HW_FAIL;
        for (int j = 0; j < 6; j++)
            for (int v = 0; v < 16; v++)
                mask[j * 16 + v] = code[j] == v;
        hw_fp_forward(c->memo->log_probs, ctx->e->classes, c->memo->frames, mask, 1, 6, t->count, t->longest,
                      t->labels, t->valid, t->differs, t->last, t->same_as_last, t->classes, work, &score);
    }
    const double none = 0.0;
    const int32_t nofp = 0;
    hw_fp_mixture(&score, 1, 6, c->ll, 0, &none, &none, &none, &nofp, 0.0, 0, out);
    return 0;
}

/* reading of a crop as a code line (hw_read_code_line): 1 and the reading (c), 0 if not a code (c->llr set all the
   same), < 0 on error */
static int read_code(hw_ctx *ctx, hw_crop *crop, hw_code_check *c)
{
    memset(c, 0, sizeof *c);
    const int r = hw_read_code_line(ctx, crop->pixels, crop->w, crop->h, &c->llr, &c->ll, c->letters);
    if (r <= 0)
        return r;
    hw_line_memo *m;
    if (hw_line_outputs(ctx, crop->pixels, crop->w, crop->h, 0, &m) <= 0)
        return HW_FAIL;
    c->memo = hw_memo_keep(ctx, m);   /* kept for the check (the memo may be emptied meanwhile) */
    if (!c->memo)
        return HW_FAIL;
    c->crop = crop;
    /* the most probable letter at each position, written in two groups ("RGN KXR") */
    for (int j = 0, at = 0; j < 6; j++) {
        int best = 0;
        for (int v = 1; v < 16; v++)
            if (c->letters[j * 16 + v] > c->letters[j * 16 + best])
                best = v;
        c->code[j] = best;
        if (j == 3)
            c->text[at++] = ' ';
        c->text[at++] = CODE_LETTERS[best];
    }
    c->text[7] = 0;
    return 1;
}

/* the code read compared with the parity of the words (status 1 if its probability reaches code_match_probability,
   else 2), then, when it does not match, the correction of the words by the code read */
static int check_code(hw_ctx *ctx, hw_code_check *c, const int32_t *words, int n)
{
    int32_t parity[2], code[6];
    if (hw_cc_parity(words, n, 2, parity))
        return HW_FAIL;
    for (int g = 0; g < 2; g++)
        for (int i = 0; i < 3; i++)
            code[3 * g + i] = (parity[g] >> (8 - 4 * i)) & 15;
    if (code_probability(ctx, c, code, &c->match_probability))
        return HW_FAIL;
    memcpy(c->checked, words, (size_t)n * sizeof(int32_t));
    c->nchecked = n;
    c->status = c->match_probability >= ctx->s->code_match_probability ? 1 : 2;
    if (c->status == 1)
        return 0;
    /* the correction of the words by the code read (no erasure: both groups of the code were read) */
    int32_t symbols[2], out_sym[2];
    for (int g = 0; g < 2; g++)
        symbols[g] = c->code[3 * g] << 8 | c->code[3 * g + 1] << 4 | c->code[3 * g + 2];
    int npos = 0;
    const int found = hw_cc_decode(words, n, symbols, 2, NULL, 0, NULL, 0, c->suggestion, out_sym, c->positions, &npos);
    if (found < 0)
        return HW_FAIL;
    c->has_suggestion = found;
    c->npositions = npos;
    return 0;
}

/* 1 if the point lies in the convex quad (corners clockwise on the photo) */
static int inside(const double *q, double x, double y)
{
    for (int i = 0; i < 4; i++) {
        const double ax = q[2 * i], ay = q[2 * i + 1], bx = q[2 * ((i + 1) % 4)], by = q[2 * ((i + 1) % 4) + 1];
        if ((bx - ax) * (y - ay) - (by - ay) * (x - ax) < 0)
            return 0;
    }
    return 1;
}

static double norm(double x, double y)
{
    return __builtin_sqrt(x * x + y * y);
}

/* the crops of the line below the last word read (only where a word box was left out) */
static int below_last_word(hw_ctx *ctx, const hw_seed_reading *r, hw_crop *out)
{
    const hw_settings *s = ctx->s;
    const hw_layout *l = r->layout;
    if (!l || !r->order || r->n < 2)
        return 0;
    const double *last = l->quads + 8 * r->order[r->n - 1], *before = l->quads + 8 * r->order[r->n - 2];
    double pitch[2];
    for (int d = 0; d < 2; d++) {
        const double ml = ((((0.0 + last[d]) + last[2 + d]) + last[4 + d]) + last[6 + d]) / 4;
        const double mb = ((((0.0 + before[d]) + before[2 + d]) + before[4 + d]) + before[6 + d]) / 4;
        pitch[d] = ml - mb;
    }
    const double height = (norm(last[6] - last[0], last[7] - last[1]) + norm(last[4] - last[2], last[5] - last[3])) / 2;
    if (height < 1)
        return 0;
    const double ap = pitch[0] < 0 ? -pitch[0] : pitch[0];
    if (!(0.8 * height < pitch[1] && pitch[1] < 4 * height && ap < 2 * height))
        pitch[0] = 0.0, pitch[1] = 1.8 * height;
    const double len = norm(last[2] - last[0], last[3] - last[1]);
    const double scale = 1e-6 > len ? 1e-6 : len;
    const double along[2] = {(last[2] - last[0]) / scale, (last[3] - last[1]) / scale};
    double width = len;
    if (s->code_line_width * height > width)
        width = s->code_line_width * height;
    const double tl[2] = {last[0] - 0.3 * height * along[0], last[1] - 0.3 * height * along[1]};
    const double reach = width + 0.6 * height;
    const double quad[8] = {tl[0], tl[1], tl[0] + reach * along[0], tl[1] + reach * along[1],
                            tl[0] + reach * along[0] + (last[6] - last[0]), tl[1] + reach * along[1] + (last[7] - last[1]),
                            last[6], last[7]};
    int n = 0;
    for (int st = 0; st < s->code_line_steps_count; st++) {
        double q[8];
        for (int j = 0; j < 4; j++)
            q[2 * j] = quad[2 * j] + s->code_line_steps[st] * pitch[0],
            q[2 * j + 1] = quad[2 * j + 1] + s->code_line_steps[st] * pitch[1];
        const double gx = 0.25 * (q[6] - q[0]), gy = 0.25 * (q[7] - q[1]);
        const double sign[4] = {-1, -1, 1, 1};
        for (int j = 0; j < 4; j++)
            q[2 * j] += sign[j] * gx, q[2 * j + 1] += sign[j] * gy;
        double xmin = q[0], xmax = q[0], ymin = q[1], ymax = q[1];
        for (int j = 1; j < 4; j++) {
            if (q[2 * j] < xmin) xmin = q[2 * j];
            if (q[2 * j] > xmax) xmax = q[2 * j];
            if (q[2 * j + 1] < ymin) ymin = q[2 * j + 1];
            if (q[2 * j + 1] > ymax) ymax = q[2 * j + 1];
        }
        if (xmin < 0 || ymin < 0 || xmax > ctx->pw || ymax > ctx->ph)
            continue;
        int any = 0;
        for (int i = 0; i < l->left && !any; i++)
            any = inside(q, l->left_out[5 * i + 3], l->left_out[5 * i + 4]);
        if (!any)
            continue;
        if (hw_crop_reduced(ctx, 1, q, l->fill, &out[n].pixels, &out[n].h, &out[n].w))
            return HW_FAIL;
        out[n++].box = -1;
    }
    return n;
}

/* the line of the check code read and compared with the seed: the code crops of the reading, then, for a verified
   seed, the other candidate lines of the layout (the most likely code kept), else the first line below the last
   word that reads as a code */
static int attach_check_code(hw_ctx *ctx, hw_seed_reading *r)
{
    hw_code_check *best = NULL, c;
    hw_crop **lists[2] = {r->code_crops, r->layout ? r->layout->code_more : NULL};
    const int counts[2] = {r->ncode_crops, r->layout ? r->layout->codes_more : 0};
    r->code_traces = 0;
    for (int t = 0; t < 2 && !best; t++) {
        if (t == 1 && !r->verified)
            break;
        for (int i = 0; i < counts[t]; i++) {
            const int f = read_code(ctx, lists[t][i], &c);
            if (f < 0)
                return HW_FAIL;
            r->code_traces += !f && c.llr >= 0.0;
            if (f && (!best || c.llr > best->llr)) {
                if (!best && !(best = hw_take(&ctx->search, sizeof c)))
                    return HW_FAIL;
                *best = c;
            }
        }
    }
    if (!best) {
        hw_crop below[8];
        const int n = below_last_word(ctx, r, below);
        if (n < 0)
            return HW_FAIL;
        for (int i = 0; i < n && !best; i++) {
            hw_crop *crop = hw_take(&ctx->search, sizeof(hw_crop));
            if (!crop)
                return HW_FAIL;
            *crop = below[i];
            const int f = read_code(ctx, crop, &c);
            if (f < 0)
                return HW_FAIL;
            r->code_traces += !f && c.llr >= 0.0;
            if (f) {
                if (!(best = hw_take(&ctx->search, sizeof c)))
                    return HW_FAIL;
                *best = c;
            }
        }
    }
    if (!best)
        return 0;
    if (check_code(ctx, best, r->analysis.mnemonic, r->n))
        return HW_FAIL;
    r->code = best;
    return 0;
}

/* the second fingerprint line that reads as a code becomes a code line */
static int set_aside_code_lines(hw_ctx *ctx, hw_seed_reading *r)
{
    const hw_layout *l = r->layout;
    const int n = l->codes + 1;
    r->code_crops = hw_take(&ctx->search, (size_t)n * sizeof(hw_crop *));
    if (!r->code_crops)
        return HW_FAIL;
    r->ncode_crops = 0;
    for (int i = 0; i < l->codes; i++)
        r->code_crops[r->ncode_crops++] = l->code_crops[i];
    if (r->fingerprint_other) {
        hw_code_check c;
        const int f = read_code(ctx, r->fingerprint_other, &c);
        if (f < 0)
            return HW_FAIL;
        if (f) {
            r->code_crops[r->ncode_crops++] = r->fingerprint_other;
            r->fingerprint_other = NULL;
        }
    }
    return 0;
}

/* ---------- reading of a seed ---------- */

/* the words found (hw_find_words) and read; 1, 0 and nf when no words are found, < 0 on error */
static int search_and_read(hw_ctx *ctx, int crossed, int merged, hw_seed_reading *out, hw_pool *pool,
                           hw_not_found *nf)
{
    hw_layout *l = hw_take(&ctx->search, sizeof(hw_layout));
    if (!l)
        return HW_FAIL;
    if (ctx->event)
        ctx->event(ctx->user, HW_EVENT_ATTEMPT, NULL,
                   merged ? HW_ATTEMPT_LIST : crossed ? HW_ATTEMPT_CROSSED : HW_ATTEMPT_FIRST, NULL);
    const int f = hw_find_words(ctx, crossed, merged, l, nf);
    if (f <= 0)
        return f;
    if (ctx->event)
        ctx->event(ctx->user, HW_EVENT_DOCUMENT, l, -1, NULL);
    if (ctx->expect)
        ctx->expect(ctx->user, l->count * ctx->s->word_cost);
    if (hw_read_layout(ctx, l, ctx->s->min_seed_probability, out, pool, NULL))
        return HW_FAIL;
    int any = 0;
    for (int k = 0; k < l->count; k++)
        any |= l->doubtful[k];
    if (any) {
        /* words found only on the word map are never certain */
        for (int p = 0; p < out->n; p++)
            if (l->orders.n > 1 || l->doubtful[out->order[p]])
                out->doubtful[p] = 1;
        if (hw_analyze(ctx, out->words, out->n, out->doubtful, out->min_seed_probability, &out->analysis))
            return HW_FAIL;
    }
    return 1;
}

static int mark_disputed(hw_ctx *ctx, hw_seed_reading *r)
{
    r->disputed = 1;
    for (int k = 0; k < r->n; k++)
        r->doubtful[k] = 1;
    return hw_analyze(ctx, r->words, r->n, r->doubtful, r->min_seed_probability, &r->analysis);
}

/* one attempt of the reading of a seed (crossed: without the words that may be scribbled over): 1 and the reading,
   0 and nf, < 0 on error */
static int attempt(hw_ctx *ctx, int crossed, hw_budget *budget, hw_seed_reading *out, hw_not_found *nf)
{
    const hw_settings *s = ctx->s;
    hw_pool *pool = hw_take(&ctx->search, sizeof(hw_pool));
    if (!pool)
        return HW_FAIL;
    pool->n = 0;
    int f = search_and_read(ctx, crossed, 0, out, pool, nf);
    if (f < 0)
        return f;
    if (f && !crossed && out->layout->numbers_incoherent) {
        if (!out->layout->cards_held) {
            out->numbers_incoherent = 1;
            if (mark_disputed(ctx, out))
                return HW_FAIL;
        } else {
            /* read again as one list with the words of every document */
            hw_seed_reading other;
            hw_pool *merged = hw_take(&ctx->search, sizeof(hw_pool));
            hw_not_found ignored;
            if (!merged)
                return HW_FAIL;
            merged->n = 0;
            const int g = search_and_read(ctx, 0, 1, &other, merged, &ignored);
            if (g < 0)
                return g;
            if (g && !other.layout->numbers_incoherent && other.layout->numbers_checked >= s->min_numbers_read) {
                *out = other;
                pool = merged;
            } else {
                out->numbers_incoherent = 1;
                if (mark_disputed(ctx, out))
                    return HW_FAIL;
            }
        }
    }
    if (!f)
        return 0;
    if (s->check_code && set_aside_code_lines(ctx, out))
        return HW_FAIL;
    if (out->analysis.status == 2) {
        if (ctx->stage)
            ctx->stage(ctx->user, "guard", -1, -1);
        if (guard(ctx, out))
            return HW_FAIL;
    }
    if (out->fingerprint) {
        hw_seed_reading checked;
        const int now = crossed ? 0 : s->first_search_checks;
        if (hw_check_fingerprint(ctx, out, pool, !out->layout->single, budget, now, &checked))
            return HW_FAIL;
        *out = checked;
    }
    return 1;
}

/* 1 if reading a ranks above b: verified, then status, then confidence of the seed */
static int better(const hw_seed_reading *a, int have_a, const hw_seed_reading *b, int have_b)
{
    if (!have_a)
        return 0;
    if (!have_b)
        return 1;
    if (a->verified != b->verified)
        return a->verified > b->verified;
    if (a->analysis.status != b->analysis.status)
        return a->analysis.status > b->analysis.status;
    return a->analysis.confidence > b->analysis.confidence;
}

/*
 * Reading of a seed on the photo of the context (its detection made by the first search): 1 and the reading, 0
 * and the cause when no words are found, < 0 on error.
 */
int hw_read_seed(hw_ctx *ctx, hw_seed_reading *out, hw_not_found *nf)
{
    const hw_settings *s = ctx->s;
    hw_budget *budget = hw_take(&ctx->search, sizeof(hw_budget));
    if (!budget)
        return HW_FAIL;
    memset(budget, 0, sizeof *budget);
    budget->left = s->fingerprint_candidates;
    hw_seed_reading reading, other;
    int have = attempt(ctx, 0, budget, &reading, nf);
    if (have < 0)
        return have;
    if (!(have && (reading.verified || reading.analysis.status == 2))) {
        /* a second search without the words that may be scribbled over */
        hw_not_found ignored;
        const int o = attempt(ctx, 1, budget, &other, &ignored);
        if (o < 0)
            return o;
        if (better(&other, o, &reading, have)) {
            reading = other;
            have = 1;
        }
    }
    hw_seed_reading verified;
    const int v = hw_resolve_fingerprints(ctx, budget, &verified);
    if (v < 0)
        return HW_FAIL;
    if (v) {
        reading = verified;
        have = 1;
    }
    if (have && !reading.verified && reading.analysis.status == 2 && guard_roles(ctx, &reading))
        return HW_FAIL;
    if (have && s->check_code) {
        if (ctx->stage)
            ctx->stage(ctx->user, "code", -1, -1);
        if (attach_check_code(ctx, &reading))
            return HW_FAIL;
    }
    if (!have)
        return 0;
    *out = reading;
    return 1;
}


