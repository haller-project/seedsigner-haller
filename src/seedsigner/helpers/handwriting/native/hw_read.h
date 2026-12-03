/*
 * Reading of a seed by the harness in C: the context of a reading and its parts, ported
 * from the Python modules of the package one stage after the other (O1: the reading of a line as a fingerprint, a
 * label or a check code, line_roles.py and code_lines.py, with the outputs of the networks kept once per crop).
 *
 * C99, compiled with -ffp-contract=off, no function of the C math library (hw_math.h), no allocation: the memory of
 * a reading is one arena given by the caller.
 */
#ifndef HW_READ_H
#define HW_READ_H

#include <stddef.h>
#include <stdint.h>

#include "handwriting.h"
#include "harness.h"
#include "hw_base.h"
#include "hw_settings.h"

/* The reader and the dictionary decoder (engine.load_engine), loaded by the caller. */
typedef struct {
    const hw_network *net;
    int classes;                  /* outputs of the reader: HW_NUM_CLASSES or HW_MAX_CLASSES */
    const hw_trie *trie;          /* the full words, then their abbreviated forms */
    int words;                    /* full words (2 048) */
    const int32_t *abbreviable;   /* index of the word of each abbreviated form */
    int abbreviated;              /* abbreviated forms */
    float beam;                   /* decoder.Decoder.beam */
    hw_word_settings word;        /* preprocess.py */
    const hw_detector *detector;  /* detector.load_detector (NULL: no search in C) */
    int channels[9];              /* channels.Channels: word, number, card, height, card_kernel, link, fingerprint,
                                     code, other_text (-1: not given by the detector) */
    double height_factor;         /* detector.height_factor (manifest key detector_height_factor); 0 is read as 1 */
} hw_engine;

enum { HW_CH_WORD, HW_CH_NUMBER, HW_CH_CARD, HW_CH_HEIGHT, HW_CH_CARD_KERNEL, HW_CH_LINK, HW_CH_FINGERPRINT,
       HW_CH_CODE, HW_CH_OTHER_TEXT };
/* roles of the lines of a reassigned detector, in the order of search.LINE_ROLES */
enum { HW_LINE_FINGERPRINT, HW_LINE_CODE, HW_LINE_OTHER_TEXT, HW_LINE_ROLES };

/* ---------- boxes (boxes.Box) and detections (detector.Detection), stage O2 ---------- */

/* A box of the search; identity of the Python objects (is, id) = index in the table of the context. */
typedef struct {
    double ux, uy, a0, a1, c, h, score;
    int64_t pixels;
    double ink;                   /* Box.ink, NaN for None */
    double cover[HW_LINE_ROLES];  /* Box.cover (0 for a channel absent from it) */
    double k;                     /* slope of a SlantedBox (slanted = 1) */
    int slanted;
} hw_obox;

/* a list of boxes (or of other indices), in the arena */
typedef struct {
    int32_t *id;
    int n;
} hw_ids;

typedef struct hw_det {
    const float *maps;            /* HW_DETECTOR_OUTPUTS x mh x mw */
    int mh, mw;
    double s;                     /* to_photo: ((2u - ox) / s + x0, (2v - oy) / s + y0) */
    int ox, oy, x0, y0;
    int frames;                   /* sides of the photo seen (frame), in the order of the dict of detect */
    int frame_side[4];            /* 0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0) */
    double frame_at[4];
    hw_ids words, numbers, set_aside, lines[HW_LINE_ROLES];
    int cards;                    /* card kernels: pixels ((y, x) pairs), ends (cumulated, without a leading 0) */
    intptr_t *card_pixels;
    int32_t *card_ends;
    double *card_centers;         /* hw_card_centers */
    int32_t *labels;              /* mh x mw */
    uint8_t *card_area;           /* mh x mw */
    int reassigned;
    struct hw_det *first;         /* detection on the whole photo when this one is on the document region */
} hw_det;

/* tables of fingerprint.Lattice (fingerprint.lattice_tables), see hw_lattice */
#define HW_LATTICE_PREFIXES 8
#define HW_LATTICE_LONGEST 16
typedef struct {
    int count, longest, length;
    int32_t labels[HW_LATTICE_PREFIXES * HW_LATTICE_LONGEST];
    double valid[HW_LATTICE_PREFIXES * HW_LATTICE_LONGEST];
    double differs[HW_LATTICE_PREFIXES * HW_LATTICE_LONGEST];
    int32_t last[HW_LATTICE_PREFIXES];
    uint8_t same_as_last[HW_LATTICE_PREFIXES * 16];
    int32_t classes[16];
} hw_lattice_tables;

const hw_lattice_tables *hw_lattice(int length);

/* Outputs of the networks on one crop (reading._line_cache), kept for the reading of a photo. */
typedef struct {
    uint64_t hash;
    int w, h;
    const uint8_t *pixels;        /* copy of the crop */
    int ink_width;                /* 0: no ink found (normalize_word gives None) */
    uint8_t *ink;                 /* HW_INPUT_HEIGHT x ink_width */
    int frames;
    float *log_probs;             /* classes x frames, the outputs of the reader */
    float *scores;                /* Decoder.scores of log_probs (engine words), NULL until asked */
    float *raw_full, *raw_short;  /* Decoder.raw(log_probs, PREFIX_COST) of a word crop, NULL until asked */
} hw_line_memo;

#define HW_LINE_MEMOS 4096

struct hw_layout_s;
struct hw_word_reading_s;

/* Context of the reading of a photo. */
typedef struct {
    const hw_settings *s;
    const hw_engine *e;
    hw_arena arena;               /* memo of the crops (a cache: emptied when exhausted) */
    uint8_t *base;
    size_t size;
    hw_arena search;              /* objects of the reading of the photo (boxes, detections, layouts) */
    uint8_t *search_base;
    size_t search_size;
    void *scratch;                /* work memory of one call (networks, decoder, lattices) */
    size_t scratch_size;
    hw_line_memo *memo;
    int memos;
    hw_obox *boxes;               /* boxes of the search of the photo */
    int nboxes, box_capacity;
    const uint8_t *photo;         /* the photo read, gray, pw x ph */
    int pw, ph;
    hw_det *det;                  /* detector.detections of the photo (NULL until made) */
    int fill;                     /* gray of the paper (search.find_words: median of the photo reduced 16 times) */
    struct {                      /* boxes.ReducedPhoto of the photo, by factor (InkStats, InkReach) */
        int factor;
        uint8_t *cache, *known;
    } reduced[24];
    int nreduced;
    struct hw_stats_crop *stats;  /* InkStats: crop of each box (by its index), for one search */
    struct hw_crop *crops;        /* crops of lines tried as the fingerprint (FingerprintSearch.crop), for one search */
    int ncrops, crop_capacity;
    int32_t *fitted;              /* FingerprintSearch.fitted: the fitted box of each box (-1: not yet), one search */
    int keep_first_detection;     /* hw_detections keeps the first detection when a closer one replaces it (tests) */
    int analysis_whole;           /* hw_analyze keeps the whole state of an analysis (the memory of a review) */
    void (*step)(void *, double); /* progress (display only): a step of this cost is done */
    void (*stage)(void *, const char *, int, int);   /* what the reading does: name, done, total (-1: none) */
    void (*expect)(void *, double); /* progress (display only): new estimate of the cost left */
    uint8_t random32[32];         /* randomization of the context of libsecp256k1 (hw_bip32_fingerprint) */
    int tried_lines;              /* lines read as a fingerprint so far (Judge.tried[0], display only) */
    int judge;                    /* the fingerprint judge of the search: 0 none, else HW_JUDGE_* flags */
    void (*on_network)(void *);   /* called before each network reading of a line tried (display only) */
    /* what the reading tries (display only): HW_EVENT_ATTEMPT (k: its kind), HW_EVENT_DOCUMENT (the layout found),
       HW_EVENT_WORD (the first reading of the word k of the layout) */
    void (*event)(void *, int, const struct hw_layout_s *, int, const struct hw_word_reading_s *);
    void *user;
    /* the BIP32 fingerprint of a mnemonic computed by the host (haller_fingerprint_fn);
       NULL: the copy of the cryptography in the library (hw_bip32_fingerprint, left out of a HW_HOST_CRYPTO build) */
    int (*fingerprint)(const char *mnemonic, size_t length, uint8_t *out, void *user);
    void *fingerprint_user;
} hw_ctx;

/*
 * Context on `buffer` (`size` bytes: the memo of the crops), `search` (`search_size` bytes: the objects of the reading
 * of a photo) and `scratch` (`scratch_size` bytes: work of one call). Returns 0, or -1 if the buffers are too small.
 * hw_ctx_clear empties the memo (reading.clear_caches); hw_ctx_photo starts the reading of a photo (gray, pw x ph,
 * kept by the caller during the reading): its objects are dropped. Returns 0, or -1.
 */
int hw_ctx_init(hw_ctx *ctx, const hw_settings *s, const hw_engine *e, void *buffer, size_t size, void *search,
                size_t search_size, void *scratch, size_t scratch_size);
void hw_ctx_clear(hw_ctx *ctx);
int hw_ctx_photo(hw_ctx *ctx, const uint8_t *photo, int pw, int ph);
void hw_test_peaks(hw_ctx *ctx, double *out);
/* 32 random bytes for the context of libsecp256k1 (fingerprints of seeds), given by the caller */
void hw_ctx_random(hw_ctx *ctx, const uint8_t *random32);
void hw_ctx_expect(hw_ctx *ctx, void (*expect)(void *, double));
/* kinds of the attempts (HW_EVENT_ATTEMPT), as haller_progress.attempt_kind */
enum { HW_EVENT_ATTEMPT, HW_EVENT_DOCUMENT, HW_EVENT_WORD };
enum { HW_ATTEMPT_FIRST, HW_ATTEMPT_LIST, HW_ATTEMPT_CROSSED };
/* a new area for the objects of the photos (a larger photo needs more: copies of its region, reductions); the next
   hw_ctx_photo starts in it */
void hw_ctx_search_memory(hw_ctx *ctx, void *search, size_t size);
/* the callbacks of the context (display only; NULL: none) */
void hw_ctx_callbacks(hw_ctx *ctx, void (*step)(void *, double), void (*stage)(void *, const char *, int, int),
                      void (*on_network)(void *), void *user);

/* boxes of a photo: at most 2 167 on the benches of 02/12/2026 (345 pages). The table, the ink statistics and the fitted
   boxes are taken at this capacity for each photo; a build with less memory (the ESP32-P4) sets a smaller one. A photo
   with more boxes fails to read (HALLER_ERR_MEMORY), it is never read with boxes left out. */
#ifndef HW_BOX_CAPACITY
#define HW_BOX_CAPACITY 16384
#endif

/* what the fingerprint judge of find_words does (handwriting.Judge: all; a plain function of the tests: strict) */
enum { HW_JUDGE_STRICT = 1, HW_JUDGE_MARGIN = 2, HW_JUDGE_CODE = 4, HW_JUDGE_ALL = 7 };

/* the first failure of a reading (file and line), for the diagnosis; HW_FAIL is -1 */
extern const char *hw_fail_file;
extern int hw_fail_line;
int hw_fail(const char *file, int line);
#define HW_FAIL hw_fail(__FILE__, __LINE__)

/*
 * reading.line_outputs of a crop (h x w gray bytes): the memo entry of the crop, its ink map and the outputs of the
 * reader, and with `scores` the scores of the words on them. Returns 1 with ink, 0 without (normalize_word gives
 * None: no outputs), -1 if the memory of the context is exhausted (the memo is then emptied: call again) or for an
 * invalid crop.
 */
int hw_line_outputs(hw_ctx *ctx, const uint8_t *pixels, int w, int h, int scores, hw_line_memo **out);

/*
 * A memo entry is valid until the next call that may read a crop (the memo is a cache, emptied when exhausted).
 * hw_memo_keep copies its outputs (frames, log_probs) in the objects of the photo, for a reading kept longer;
 * NULL if that memory is exhausted.
 */
const hw_line_memo *hw_memo_keep(hw_ctx *ctx, const hw_line_memo *m);

/* tests: the objects of a photo bounded to `bytes` (0: the whole buffer) from the next photo */
void hw_test_search_bound(size_t bytes);
/* tests: the memo bounded to `bytes` (0: the whole buffer) from its next emptying; the times it was emptied */
void hw_test_memo_bound(size_t bytes);
long hw_test_memo_clears(void);
/* tests: the most bytes of the memo used before an emptying since the last reset (reset != 0: then set to 0) */
size_t hw_test_memo_used(int reset);

/*
 * line_roles.line_llr: 1 and *llr if the crop has ink, 0 if not, -1 on error; ctx->on_network is called after the
 * network reading (display only). (line_roles.line_role and label_margins serve only the detector of Haller-1:
 * not ported, § 7 bis.)
 */
int hw_line_llr(hw_ctx *ctx, const uint8_t *pixels, int w, int h, double *llr);

/*
 * code_lines.read_code_line: returns 1 if the line reads as a check code (llr of at least CODE_LLR), 0 if not, -1 on
 * error; *llr as Python returns it (-inf without ink or for a line too short). With 1: the reading of the line
 * (checkcode.CodeReading): *log_likelihood and letters (6 x 16 probabilities).
 */
int hw_read_code_line(hw_ctx *ctx, const uint8_t *pixels, int w, int h, double *llr, double *log_likelihood,
                      double *letters);

/* fingerprint.margins (word margin, fit) of a memo entry with scores. Returns 0, or -1 if the scratch memory is too
 * small. */
int hw_fp_margins(hw_ctx *ctx, const hw_line_memo *m, double *margin, double *fit);

/* a crop of the reduced photo kept by InkStats (gray bytes, rows x cols) */
typedef struct hw_stats_crop {
    uint8_t *pixels;
    int rows, cols, known;
} hw_stats_crop;

/* a crop of the photo under a box tried as a line (FingerprintSearch.crop): its frame is kept for read_crop */
typedef struct hw_crop {
    uint8_t *pixels;
    int w, h;
    int box;                      /* -1: a crop of no frame kept */
    double margins[3];
} hw_crop;

#define HW_CROP_CAPACITY 4096

/* fingerprint_lines.FingerprintLine (with a reassigned detector: one other line at most) */
typedef struct {
    int line;                     /* -1: none */
    hw_crop *crop;
    hw_crop *other_crop;          /* a second fingerprint line (with and without a passphrase), or NULL */
    int other_line;
    int hypothesis, optional;
    int loose;                    /* the line of an optional check, -1 if none */
} hw_fp_line;

/* reading orders: n orders of `count` word indices */
typedef struct {
    int32_t **order;
    int n, count;
} hw_orders;

/* page.WordsNotFound */
typedef struct {
    char message[48];
    int at_edge, line_count, card, small;
} hw_not_found;

/* page.WordLayout as search.find_words fills it (the crops are cut by the reading from the quads) */
typedef struct hw_layout_s {
    int kind;                     /* 0 list, 1 card12, 2 card24 */
    int count, variants;
    hw_orders orders;
    int orders_found;
    double *quads;                /* variants x count quads (8 photo coordinates each) */
    int complete;
    uint8_t *doubtful;            /* count flags */
    hw_crop *fingerprint, *fingerprint_other;   /* read crops (FingerprintSearch.read_crop), or NULL */
    int hypothesis, optional, single;
    int has_not_found;            /* (with hypothesis) the WordsNotFound describing the list with the line */
    hw_not_found not_found;
    double *lengths;              /* count values */
    int left;                     /* word boxes left out: score, length, other document, center x, y on the photo */
    double *left_out;
    int numbers_linked, numbers_read, anchored, numbers_incoherent, numbers_checked;
    int cut_after_n, cut_after[4];   /* 0 "across", 1 "below" */
    int cut_gaps_n;
    double cut_gaps[4];
    int merged, cards_held;
    int codes;                    /* lines of the code channel: outline (8 values each) and crop */
    double *code_outlines;
    hw_crop **code_crops;
    int codes_more;
    hw_crop **code_more;
    int fill;                     /* gray of the paper: outside the photo in its crops */
} hw_layout;

/* ---------- reading of the words (hw_reading.c, stage O3) ---------- */

#define HW_CANDIDATES 30          /* at most settings.CANDIDATES readings kept per word */

/* reading.WordReading: candidates (BIP39 indices, calibrated scores), abbreviated ones, fit, the crop */
typedef struct hw_word_reading_s {
    int ink;
    int n;
    int32_t word[HW_CANDIDATES];
    double score[HW_CANDIDATES];
    int nabbreviated;
    int32_t abbreviated[2 * HW_CANDIDATES];
    double fit;
    hw_crop image;
} hw_word_reading;

/* checksum.Analysis of a reading: its state (harness.c), status (0 invalid, 1 uncertain, 2 valid), seed */
typedef struct {
    void *state;
    int n, status;
    double confidence;
    int32_t *mnemonic;
} hw_analysis;

/* reading.SeedReading as read_layout makes it */
typedef struct {
    int n;
    hw_word_reading *words;       /* in the order read */
    uint8_t *doubtful;
    const int32_t *order;
    double min_seed_probability;
    int ambiguous_order, numbered;
    hw_analysis analysis;
    /* the lines of the fingerprint read with the words, the check of the fingerprint, the code lines */
    hw_crop *fingerprint, *fingerprint_other;
    struct hw_fp_check *check;    /* NULL before a check */
    int verified;
    const hw_layout *layout;
    hw_crop **code_crops;
    int ncode_crops;
    int disputed, extra_lines, numbers_incoherent;
    struct hw_code_check *code;   /* the check code read (code_lines.attach_check_code), or NULL */
    int code_traces;              /* candidate lines of the check code not read as a code but at least as likely a
                                     code as other text (0 <= llr < code_llr): a code that may be there, not read */
} hw_seed_reading;

/* checkcode.CodeReading of a line and its CodeCheck */
typedef struct hw_code_check {
    const hw_line_memo *memo;
    hw_crop *crop;
    double ll, letters[6 * 16], llr;
    int32_t code[6];              /* the most probable letter at each position (index in checkcode.ALPHABET) */
    char text[8];                 /* as written: "RGN KXR" */
    int status;                   /* 0 before a check, 1 match, 2 mismatch */
    double match_probability;
    int32_t checked[24];
    int nchecked;
    int has_suggestion, npositions;
    int32_t suggestion[24], positions[8];
} hw_code_check;

/* candidates of the fingerprint check (read_layout's pool): rank, seed (BIP39 indices), its word readings, log p */
typedef struct {
    int rank, count;
    const int32_t *seed;
    const hw_word_reading *words;
    double log_p;
} hw_pool_entry;

#define HW_POOL 64
typedef struct {
    int n;
    hw_pool_entry entry[HW_POOL];
} hw_pool;

#define HW_PLAUSIBLE 16
typedef struct {
    int n;
    const int32_t *seed[HW_PLAUSIBLE];
} hw_plausible;

/* the English BIP39 word list (hw_bip39.c) */
extern const char *const hw_bip39_words[2048];

/* ---------- verification by the fingerprint (hw_verify.c, stage O4) ---------- */

#define HW_FP_READINGS 6          /* readings of a line: 3 crops of each of 2 lines */
#define HW_MAX_GROUP 64
#define HW_PENDING 8
#define HW_COMPARED 64

/* fingerprint.FingerprintReading of a crop */
typedef struct {
    const hw_line_memo *memo;
    double ll, digits[8 * 16];
    int shifts;
    double ll7, digits7[7 * 16], ll9, digits9[9 * 16];
} hw_fp_reading;

enum { HW_FP_UNCHECKED = 0, HW_FP_VERIFIED = 1, HW_FP_MISMATCH = 2 };

/* fingerprint.FingerprintCheck */
typedef struct hw_fp_check {
    int n;
    hw_fp_reading readings[HW_FP_READINGS];
    double digits[8 * 16];
    char text[9];
    int status, checked, rank;
    double match_probability;
    char matched[9];
} hw_fp_check;

/* a line in the budget: the sizes and bytes of its crops */
typedef struct {
    int n, w[HW_FP_READINGS], h[HW_FP_READINGS];
    const uint8_t *pixels[HW_FP_READINGS];
} hw_line_key;

/* verification.PendingCheck */
typedef struct {
    hw_fp_check *check;
    const hw_line_key *line;
    const hw_pool_entry *candidates[HW_POOL];
    int ncandidates;
    const int32_t *order;
    double min_seed_probability;
    int numbered;
    hw_crop *fingerprint, *fingerprint_other;
    const hw_layout *layout;
    hw_crop **code_crops;
    int ncode_crops;
} hw_pending;

/* verification.FingerprintBudget */
typedef struct {
    int left;
    int npending;
    hw_pending *pending[HW_PENDING];
    int ncompared;
    struct {
        const int32_t *seed;
        int n;
        const hw_line_key *line;
    } compared[HW_COMPARED];
} hw_budget;

int hw_check_fingerprint(hw_ctx *ctx, hw_seed_reading *reading, const hw_pool *pool, int trim, hw_budget *budget,
                         int now, hw_seed_reading *out);
int hw_resolve_fingerprints(hw_ctx *ctx, hw_budget *budget, hw_seed_reading *out);
/* fingerprints of seeds computed since the last call (reset: start again from 0) */
long hw_fingerprints_computed(int reset);

/* handwriting.read_seed and the trust of a reading (hw_seed.c) */
int hw_read_seed(hw_ctx *ctx, hw_seed_reading *out, hw_not_found *nf);
int hw_trust(const hw_ctx *ctx, const hw_seed_reading *r);
int hw_test_seed(hw_ctx *ctx, double *out, int cap);
int hw_seed_export(hw_ctx *ctx, double *out, int cap, uint8_t *pix, size_t pixcap);

int hw_analyze(hw_ctx *ctx, const hw_word_reading *words, int n, const uint8_t *doubtful, double min_seed_probability,
               hw_analysis *out);
int hw_read_layout(hw_ctx *ctx, const hw_layout *l, double min_seed_probability, hw_seed_reading *out, hw_pool *pool,
                   hw_plausible *plausible);
int hw_test_read(hw_ctx *ctx, double *out, int cap);

/* columns of lines (grouping.Columns) */
typedef struct {
    hw_ids *col;
    int n;
} hw_cols;

/* numbers.AnchoredSlots */
typedef struct {
    hw_cols columns;
    int count;
    hw_orders orders;
    int32_t *number_of;           /* the number box of each word */
    uint8_t *synthetic;           /* words found by no word box */
} hw_anchored;

/* boxes and detections (hw_search.c) */
int hw_box_new(hw_ctx *ctx);
int hw_box_copy(hw_ctx *ctx, int id);
void hw_box_quad(const hw_obox *b, const double *margins, double *q);
void hw_box_center(const hw_obox *b, double *x, double *y);
hw_ids hw_ids_take(hw_ctx *ctx, int n);
void hw_to_photo(const hw_det *d, double u, double v, double *x, double *y);
void hw_from_photo(const hw_det *d, double x, double y, double *u, double *v);
int hw_detect(hw_ctx *ctx, const int *region, hw_det *d);
int hw_detections(hw_ctx *ctx, hw_det **out);
/* geometry, ink (hw_search.c) */
int hw_covers(const hw_obox *line, double x, double y, double margin, double across);
int hw_covered(const hw_ctx *ctx, const hw_ids *lines, int box);
double hw_median_height(hw_ctx *ctx, const hw_ids *boxes);
int hw_touches_frame(const double *q, double w, double h, double margin);
int hw_column_at_edge(hw_ctx *ctx, const hw_ids *lines, double w, double h);
void hw_row_bounds(const hw_ctx *ctx, int b, const hw_ids *others, double following, double *before, double *after);
int hw_band_max(hw_ctx *ctx, const float *logits, int h, int w, int box, double *out);
int hw_crop_reduced(hw_ctx *ctx, int factor, const double *quad, int fill, uint8_t **out, int *rows, int *cols);
#ifdef HW_MEM_TRACE   /* the crop counted at the place of its caller (hw_trace.c) */
void hw_trace_site(const char *file, int line);
#define hw_crop_reduced(...) (hw_trace_site(__FILE__, __LINE__), hw_crop_reduced(__VA_ARGS__))
#endif
int hw_stats_background(hw_ctx *ctx, const hw_det *d, int box, double *out);
int hw_off_sheet(hw_ctx *ctx, const hw_det *d, const hw_ids *boxes, uint8_t *flags);
int hw_crossed_out(hw_ctx *ctx, const hw_det *d, const hw_ids *boxes, uint8_t *flags);
int hw_ink_strip(hw_ctx *ctx, const hw_det *d, int box, double a0, double a1, double span, uint8_t **out,
                 int *rows, int *cols);
int hw_ink_reach(hw_ctx *ctx, const hw_det *d, int box, double before, double after, double gap, double *out);
int hw_ink_slot(hw_ctx *ctx, const hw_det *d, int box, double *out);
int hw_ink_line(hw_ctx *ctx, const hw_det *d, int b, const hw_ids *others, double following, double gap, double *out);
int hw_ink_extend(hw_ctx *ctx, const hw_det *d, const hw_cols *cols, const hw_ids *others, const uint8_t *skip,
                  double gap);

/* lines, columns, grids of the boxes (hw_layout.c) */
int hw_copies(hw_ctx *ctx, const hw_ids *boxes, hw_ids *out);
int hw_word_count(const hw_cols *cols);
int hw_valid_count(const hw_ctx *ctx, int n);
int hw_group_boxes(hw_ctx *ctx, const hw_ids *boxes, hw_cols *out);
void hw_sort_ids(hw_ctx *ctx, hw_ids *ids, int by_a0);
int hw_rows_boxes(hw_ctx *ctx, const hw_ids *boxes, double h, hw_cols *out);
int hw_piece_count(const hw_ctx *ctx, const hw_ids *row, double h);
int hw_grid_boxes(hw_ctx *ctx, const hw_ids *boxes, hw_cols *out);
int hw_aligned_boxes(hw_ctx *ctx, const hw_ids *boxes, hw_cols *out);
int hw_row_words_boxes(hw_ctx *ctx, const hw_ids *boxes, int chained, hw_cols *out);
int hw_merged_line(hw_ctx *ctx, const hw_ids *row);
int hw_word_columns(hw_ctx *ctx, const hw_ids *boxes, hw_cols *out);
int hw_closes(hw_ctx *ctx, double *spans, int n, double c0, double c1, double h);
int hw_bridged_columns(hw_ctx *ctx, const hw_ids *boxes, hw_cols *columns, hw_cols *removed_rows);
int hw_double_lines(hw_ctx *ctx, const hw_cols *columns, const hw_ids *boxes);

/* line numbers (hw_numbers.c) */
int hw_numbers_before_boxes(hw_ctx *ctx, const hw_ids *lines, const hw_ids *numbers);
int hw_link_numbers_boxes(hw_ctx *ctx, const hw_det *d, const hw_ids *lines, const hw_ids *numbers, int32_t **pairs);
int hw_split_at_numbers_boxes(hw_ctx *ctx, const hw_ids *words, const hw_ids *numbers, hw_ids *out);
int hw_candidate_orders(hw_ctx *ctx, const hw_cols *columns, hw_orders *out);
int hw_numbers_contradict(const hw_orders *orders, const int *values);
int hw_order_by_numbers(hw_ctx *ctx, const hw_orders *orders, double *const *probabilities, const int *lengths);
int hw_numbered_columns(hw_ctx *ctx, const hw_ids *words_in, const hw_ids *numbers, hw_cols *out);
int hw_anchored_slots(hw_ctx *ctx, const hw_det *d, const hw_ids *words_in, const hw_ids *numbers, int use_reach,
                      int fill_slots, hw_anchored *out);

/* lines tried as the fingerprint or the code (hw_find.c) */
int hw_judge(hw_ctx *ctx, const hw_crop *c);
int hw_judge_margin(hw_ctx *ctx, const hw_crop *c);
int hw_judge_code(hw_ctx *ctx, const hw_crop *c);
hw_crop *hw_fp_crop(hw_ctx *ctx, const hw_det *d, int box, const double *margins, int *err);
hw_crop *hw_read_crop(hw_ctx *ctx, const hw_det *d, hw_crop *c, int *err);
int hw_with_number(hw_ctx *ctx, int line, const hw_ids *numbers, int after);
int hw_among_lines(hw_ctx *ctx, const hw_det *d, const hw_cols *columns, int count, const hw_ids *boxes,
                   const hw_ids *numbers, hw_cols *out_columns, hw_fp_line *found);
void hw_sort_longest_first(hw_ctx *ctx, hw_ids *ids);
int hw_in_document(const hw_ctx *ctx, const hw_det *d, double x, double y, int g);
int hw_channel_fingerprint(hw_ctx *ctx, const hw_det *d, int g, const hw_cols *columns, int loose, int role,
                           const double (*margins)[3], int nm, int left_out, hw_fp_line *found);
int hw_code_among_lines(hw_ctx *ctx, const hw_det *d, const hw_cols *columns, int count, hw_cols *out, int *line,
                        hw_crop **crop);

/* search.find_words (hw_words.c): 1 and the layout, 0 and the cause, < 0 on error (-2: a singular crop) */
int hw_find_words(hw_ctx *ctx, int crossed, int merged, hw_layout *out, hw_not_found *nf);
int hw_test_find(hw_ctx *ctx, int crossed, int merged, double *out, int cap);
int hw_find_export(hw_ctx *ctx, int crossed, int merged, int judge, double *out, int cap, uint8_t *pix,
                   size_t pixcap);

/* tests of the functions of the search (hw_search.c, hw_numbers.c) */
int hw_test_layout(hw_ctx *ctx, int what, const int32_t *ids, int n, const int32_t *ids2, int n2, int flag,
                   const double *args, const int32_t *lengths, int nl, double *out, int cap);
int hw_test_box(hw_ctx *ctx, const double *f);
int hw_test_ink(hw_ctx *ctx, int what, int box, const int32_t *others, int n, const double *args, double *out);
void hw_test_fill(hw_ctx *ctx, int fill);
int hw_test_mark(hw_ctx *ctx, int set);
int hw_test_maps(hw_ctx *ctx, const float *maps);
void hw_fill_polygon(const double *quad, int count, int w, int h, uint8_t *m);
/* tests: the detection of the photo of the context exported as doubles (see hw_search.c), its length or -1 */
int hw_test_detection(hw_ctx *ctx, double *out, int cap);

/* Tests: the outputs of the reader on a crop given (ink_width 0: no ink), as if the networks had read it. Returns 0,
 * or -1 (crop already known, memory exhausted). */
int hw_line_inject(hw_ctx *ctx, const uint8_t *pixels, int w, int h, int ink_width, int frames,
                   const float *log_probs);

/* sizes of the structures, for the bindings */
size_t hw_ctx_sizeof(void);
size_t hw_engine_sizeof(void);
size_t hw_settings_sizeof(void);
size_t hw_line_memo_sizeof(void);

#endif
