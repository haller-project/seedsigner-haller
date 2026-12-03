/*
 * Harness of the handwriting reader ported to C: the
 * same operations in the same order as the Python modules of the package,
 * with the same results bit for bit. Compiled into libhandwriting.so with
 * handwriting.c; no allocation (work buffers given by the caller) and no
 * function of the C math library, for the ESP32-P4.
 *
 * The Python reference does not give the same bits under numpy 1 and
 * numpy 2 (promotion of Python scalars, NEP 50): the functions take the
 * semantics to follow (numpy2 = 0 for numpy 1, as on the Raspberry Pi).
 */
#ifndef HW_HARNESS_H
#define HW_HARNESS_H

#include <stddef.h>
#include <stdint.h>

/*
 * Image.reduce(factor) of Pillow for a grayscale image (h x w bytes), square
 * factor >= 1 (libImaging/Reduce.c, unchanged from Pillow 9.4 to 13.0, with
 * its specialized loops for factors 2 to 5 and the partial last row and
 * column). out: ((h - 1) / factor + 1) x ((w - 1) / factor + 1) bytes.
 */
void hw_reduce_l(const uint8_t *in, int w, int h, int factor, uint8_t *out);

/*
 * Settings of preprocess.py (module constants, read at each call on the
 * Python side so that a bench may change them).
 */
typedef struct {
    int numpy2;                /* semantics of numpy 2 (1) or numpy 1 (0) */
    int input_height;          /* INPUT_HEIGHT */
    int max_input_width;       /* MAX_INPUT_WIDTH */
    int working_height;        /* WORKING_HEIGHT */
    double rule_text_heights;  /* RULE_TEXT_HEIGHTS, or < 0 for None */
    double rule_crop_heights;  /* RULE_CROP_HEIGHTS */
} hw_word_settings;

/*
 * preprocess.locate_word of a grayscale line (h x w bytes): the ink map of
 * the word (input_height rows of width bytes, written contiguously to out,
 * width returned) and its box (left, top, right, bottom) in line
 * coordinates. Returns 0 if no word is found (None), -1 for an invalid
 * argument or too small a work. out: input_height x max_input_width bytes.
 * hw_word_work_size: bytes of work for a line of these sizes.
 */
size_t hw_word_work_size(int w, int h, const hw_word_settings *s);
int hw_locate_word(const uint8_t *gray, int w, int h, const hw_word_settings *s, void *work, size_t work_size,
                   uint8_t *out, int *box);

/*
 * preprocess.unread_ink(line, share) of a grayscale line (h x w bytes),
 * written to *out. Returns 0, or -1 for an invalid argument or too small a
 * work (hw_word_work_size).
 */
int hw_unread_ink(const uint8_t *gray, int w, int h, double share, const hw_word_settings *s, void *work,
                  size_t work_size, double *out);


/*
 * decoder.merge_space: the HW_NUM_CLASSES x frames log-probabilities of
 * outputs of `classes` rows (float32), the space of a multitask reader
 * merged into the blank (np.logaddexp in float32, as numpy computes it).
 */
void hw_merge_space(const float *lp, int classes, int frames, float *out);

/*
 * decoder.combine_forms of n words: scores (out) and leads of the
 * abbreviated forms (penalty already in float32; abbreviations: the module
 * switch ABBREVIATIONS).
 */
void hw_combine_forms(const float *full, const float *shortf, int n, float penalty, int abbreviations, float *out,
                      float *lead);

/*
 * decoder.number_probabilities of numbers 1 to count (out, doubles) on the
 * outputs lp (classes x frames, float32). work: hw_number_work_size bytes.
 */
size_t hw_number_work_size(int frames, int count);
void hw_number_probabilities(const float *lp, int classes, int frames, int count, double *work, double *out);

/*
 * fingerprint.digit_posteriors on the outputs lp (classes x frames,
 * float32): log-likelihood and (length x 16) posteriors, the lattice tables
 * being those of fingerprint.Lattice (count prefixes of at most longest
 * letters; see hw_fp_lattice). work: hw_digit_posteriors_work_size bytes.
 */
size_t hw_digit_posteriors_work_size(int frames, int length, int count, int longest);
int hw_digit_posteriors(const float *lp, int classes, int frames, int length, int count, int longest,
                        const int32_t *labels, const double *valid, const double *differs, const int32_t *last,
                        const uint8_t *same_as_last, const int32_t *hex_classes, double *work,
                        double *log_likelihood, double *posterior);

/*
 * boxes.rectified_crop of a grayscale photo (h x w bytes): the quad (x, y of
 * its 4 corners, clockwise from the top left, doubles) cut out and
 * straightened, as Image.transform(PERSPECTIVE, BILINEAR, fillcolor=fill)
 * of Pillow does it (Geometry.c, the same from Pillow 10.0 to 13.0) with
 * the coefficients of page.homography. size: width and height of the crop
 * (hw_crop_size); out: at least capacity bytes. Returns 0, 1 for a singular
 * system (Python falls back), 2 if the crop exceeds capacity.
 * hw_homography: page.homography of 4 points (src, dst as x, y pairs).
 * hw_transform_perspective: the transform alone, coefficients a[8].
 */
void hw_crop_size(const double *quad, int *w, int *h);
int hw_homography(const double *src, const double *dst, double *coefficients);
void hw_transform_perspective(const uint8_t *in, int w, int h, const double *a, int ow, int oh, int fill,
                              uint8_t *out);
int hw_rectified_crop(const uint8_t *photo, int w, int h, const double *quad, int fill, int capacity, uint8_t *out,
                      int *size);

/*
 * ink.InkReach.columns of a strip (rows x width gray levels, bytes): inked
 * and dark columns (bytes 0 or 1) and the height of the strokes of each
 * column (InkReach.middle, NaN without ink). top, bottom: rows of the
 * central band; c0, c1: columns of the reference part (numpy slices).
 * Returns 1, 0 if the strip has too little contrast (None), -1 for an
 * invalid argument. work: hw_ink_work_size bytes.
 */
typedef struct {
    int numpy2;
    double level, contrast, rule, dark, thick, edge;   /* INK_LEVEL, INK_CONTRAST, INK_RULE, INK_DARK, INK_THICK, INK_EDGE */
} hw_ink_settings;

size_t hw_ink_work_size(int rows, int width);
int hw_ink_columns(const uint8_t *strip, int rows, int width, int top, int bottom, int c0, int c1,
                   const hw_ink_settings *s, void *work, size_t work_size, uint8_t *inked, uint8_t *dark,
                   double *middle);

/*
 * fingerprint.forward on the outputs lp (classes x frames, float32): the
 * log-likelihood of the line under each of `batch` masks (batch x length x
 * 16 doubles, 0 or 1), written to out. Tables: see hw_digit_posteriors.
 * work: hw_fp_forward_work_size bytes.
 */
size_t hw_fp_forward_work_size(int frames, int batch, int length, int count, int longest);
void hw_fp_forward(const float *lp, int classes, int frames, const double *mask, int batch, int length, int count,
                   int longest, const int32_t *labels, const double *valid, const double *differs,
                   const int32_t *last, const uint8_t *same_as_last, const int32_t *hex_classes, double *work,
                   double *out);

/*
 * fingerprint.text_log_likelihood of a text of `length` labels (classes) on
 * merged outputs lp (HW_NUM_CLASSES x frames, float32). work: 2 * (2 *
 * length + 1) doubles.
 * hw_number_ctc: numbers.number_probabilities after the reading of the ink:
 * probabilities of the values 1 to max_number (out) from the CTC
 * probability of `count` digit strings (labels: 2 classes each, lengths 1
 * or 2; values: value - 1 of each). work: max_number + 10 doubles.
 */
double hw_text_log_likelihood(const float *lp, int frames, const int32_t *labels, int length, double *work);
void hw_number_ctc(const float *lp, int frames, int count, const int32_t *labels, const int32_t *lengths,
                   const int32_t *values, int max_number, double *work, double *out);

/*
 * checksum.Analysis: choice of the seed among the readings of its words, the
 * same operations in the same order as its Python code (sum() of Python
 * plain or compensated: `compensated` for Python 3.12 and later).
 * hw_analysis_size: bytes of the state for n positions (3 to 24, by 3), at
 * most `stride` readings per position, max_readings and width as in s.
 * hw_analysis_compact: after hw_analysis_run, the state made smaller in place
 * (the beams that are not valid seeds and the work of the run left out), for
 * the functions below; returns its size in bytes.
 * hw_analysis_run: readings of position k: counts[k] words (ids[k * stride +
 * j], their index in the BIP39 list, or >= 2048 for another word) and
 * calibrated scores (scores[k * stride + j]); doubtful: positions in the
 * order of iteration of the Python set. Returns 0, -1 for an invalid
 * argument or too small a state, -2 if a word followed by the beam is not a
 * BIP39 word.
 * Then, on the state: hw_analysis_result (word ids of the mnemonic, status:
 * 0 invalid, 1 uncertain, 2 valid), hw_analysis_uncertain (i-th uncertain
 * position in the order of marking, and its other words), hw_analysis_readings
 * (words and probabilities of position k, in the order of the Python dict),
 * hw_analysis_valid (the `count` first valid seeds), and the methods
 * word_probability and options.
 */
typedef struct {
    int max_readings, width, compensated;   /* MAX_READINGS, BEAM_WIDTH */
    double min_alternative, max_log_ratio;   /* MIN_ALTERNATIVE, MAX_LOG_RATIO */
    double min_confident_word, min_seed_probability, min_plausible_seed;
} hw_analysis_settings;

size_t hw_analysis_size(int n, int stride, int max_readings, int width);
int hw_analysis_run(void *state, size_t size, int n, int stride, const int32_t *counts, const int32_t *ids,
                    const double *scores, const hw_analysis_settings *s, const int32_t *doubtful, int ndoubtful);
size_t hw_analysis_compact(void *state);
int hw_analysis_result(void *state, int32_t *mnemonic, double *confidence, int32_t *uncertain_count);
int hw_analysis_uncertain(void *state, int i, int32_t *position, int32_t *others);
int hw_analysis_readings(void *state, int k, int32_t *ids, double *probabilities);
int hw_analysis_valid(void *state, int count, double *log_p, int32_t *ids);
double hw_analysis_word_probability(void *state, int k, int32_t id);
int hw_analysis_options(void *state, int k, int count, int32_t *ids, double *probabilities);

/*
 * boxes.Box.__init__ of a kernel of n pixels ((y, x) pairs, int64) on maps of map_h x map_w (probability and
 * height, float32 or float64), text direction (ux, uy) = (cos, sin) of its angle, computed by the caller, means as
 * numpy 2 (numpy2 = 1) or numpy 1 computes them (hw_sum_np_v): out = (h,
 * a0, a1, c, score). Returns 0, or -1 for an invalid argument (no pixel, pixel outside the maps, too small a work).
 * work: hw_box_work_size(n) bytes.
 */
size_t hw_box_work_size(int n);
int hw_box_init(const int64_t *pixels, int n, const void *probability, int probability_double, const void *height,
                int height_double, int map_h, int map_w, double ux, double uy, double height_scale, int numpy2,
                void *work, size_t work_size, double *out);

/*
 * detector.components: hw_components, then the (y, x) pixels of components 1..n one after the other in raster order
 * (pixels: 2 values per pixel of a component, intptr_t as numpy's intp), component k from ends[k - 1] to ends[k]
 * (ends[0] = 0). labels, work: h * w int32 values; ends: h * w / 2 + 2 values at most (n + 1). Returns n.
 * hw_sigmoid_f, hw_sigmoid: boxes.sigmoid, 1 / (1 + exp(-clip(z, -50, 50))) in float32 or float64 (numpy).
 */
int hw_component_pixels(const uint8_t *mask, int h, int w, int32_t *labels, int32_t *work, intptr_t *pixels,
                        int32_t *ends);
void hw_sigmoid_f(const float *z, size_t n, float *out);
void hw_sigmoid(const double *z, size_t n, double *out);

/*
 * detector.principal_angle: out = (x.var(), y.var(), covariance) of n pixels ((y, x) pairs, intptr_t), as numpy 2
 * (numpy2 = 1) or numpy 1 computes them. work: 3 * n doubles. Returns 0, or -1 without pixel.
 */
int hw_principal_moments(const intptr_t *pixels, int n, int numpy2, double *work, double *out);

/*
 * numbers.anchored_slots, gap and on_line of every word with every number: words and numbers as (a0, a1, c, h)
 * quadruples, following[j]: start of the next column after number j (inf for the last one). gap[k * nn + j] = |b.c -
 * n.c - slope * (b.middle - n.middle) - offset|; on[t * nw * nn + k * nn + j] = 1 if the word is on the line of the
 * number with tolerance[t] (gap < tolerance * max(b.h, n.h), b.a1 > n.a1, b.middle < following - 0.3 n.h).
 */
void hw_line_matrix(const double *words, int nw, const double *numbers, int nn, const double *following,
                    double drift_slope, double drift_offset, const double *tolerance, int nt, double *gap,
                    uint8_t *on);

/*
 * grouping.rows_across of n boxes sorted by their center c (heights bh): a box joins the row above it if |c - mean c of
 * that row| < same_line * max(h, its height), the mean as numpy 2 (numpy2 = 1) or numpy 1 computes it. Writes the row
 * of each box, returns the number of rows.
 */
int hw_rows_across(const double *c, const double *bh, int n, double h, double same_line, int numpy2, int32_t *row);

/*
 * hw_rectified_crop on Image.reduce(factor) of the photo (w x h), its pixels computed only where the crop reads them
 * (the arithmetic of hw_reduce_l), quad in reduced pixels. cache, known: (w - 1) / factor + 1 by (h - 1) / factor + 1
 * bytes kept between the crops of the same photo and factor, known zeroed at first (1 where cache holds the pixel).
 * Returns as hw_rectified_crop, or 3 for an invalid size or factor.
 */
int hw_rectified_crop_reduced(const uint8_t *photo, int w, int h, int factor, const double *quad, int fill,
                              int capacity, uint8_t *out, int *size, uint8_t *cache, uint8_t *known);

/*
 * ink.follow_strokes on n columns (inked, dark: bytes 0 or 1): out = (first, last). hw_reduced_median:
 * int(np.median(np.asarray(photo.reduce(factor)))) of a grayscale photo (w x h), or -1 for an invalid argument;
 * work: ((w - 1) / factor + 1) * ((h - 1) / factor + 1) bytes.
 */
void hw_follow_strokes(const uint8_t *inked, const uint8_t *dark, int n, int first, int last, double gap, int *out);
int hw_reduced_median(const uint8_t *photo, int w, int h, int factor, uint8_t *work);

/*
 * fingerprint.FingerprintReading.probabilities of `count` fingerprints (fps: count x L digit values 0..15): from the
 * log-likelihood of each under the line read as exactly L digits (scores, fingerprint.forward), the log-likelihood of
 * the line (log_likelihood), and with `shifts` the reading of the line as L - 1 and L + 1 digits (shift_ll: their
 * log-likelihoods; digits_minus, digits_plus: (L - 1) x 16 and (L + 1) x 16 digit probabilities), mixed with the prior
 * shift_prior per shift. sum() of Python plain or compensated (compensated), as checksum. Writes out[count].
 */
void hw_fp_mixture(const double *scores, int count, int L, double log_likelihood, int shifts, const double *shift_ll,
                   const double *digits_minus, const double *digits_plus, const int32_t *fps, double shift_prior,
                   int compensated, double *out);

/*
 * grouping.group_lines of n boxes (a0, a1, c, h and pixels of each, merged in place as Box.merge does): columns of
 * lines separated by an empty corridor of column_gap median heights, lines merged within same_word heights across
 * the text, or same_line heights when not stacked. Writes the boxes heading each line (heads), column after column,
 * and the number of lines of each column (column_lengths); returns the number of columns (-1: work too small).
 * A box may head lines of two columns (its middle moved into the next column by a merge), as in the Python code.
 * heads: n * n values at most; column_lengths: n; work: n * 32 + 64 bytes.
 */
int hw_group_lines(int n, double *a0, double *a1, double *c, double *h, int64_t *px, double column_gap,
                   double same_word, double same_line, int32_t *heads, int32_t *column_lengths, void *work,
                   size_t work_size);

/*
 * grouping.split_row of n boxes of a row: sorted by a0 (stable), merged in place into pieces unless separated by
 * more than gap * hm along the text or stacked. Writes the head of each piece (heads, n at most), returns their
 * count. work: 2 * n int32 values.
 */
int hw_split_row(int n, double *a0, double *a1, double *c, double *h, int64_t *px, double gap, double hm,
                 int32_t *heads, int32_t *work);

/*
 * grouping.grid_columns of n boxes (copies, merged in place): rows across the document (hw_rows_across), split into
 * words (split_row, grid_word_gap), every row but a shorter last one holding the same number m >= 2 of words, at
 * least min_rows_share of them in full, columns not overlapping (medians of their starts and ends). Returns m and
 * writes the word of row r and column j to cells[r * m + j] (-1 past the end of the last row) and the number of rows;
 * 0 for None, -1 for too small a work. cells: n * n values at most; work: n * 56 + 128 bytes.
 */
int hw_grid_columns(int n, double *a0, double *a1, double *c, double *h, int64_t *px, double grid_word_gap,
                    double min_rows_share, double same_line, int numpy2, int32_t *cells, int32_t *rows_out,
                    void *work, size_t work_size);

/*
 * grouping.row_words of n boxes (copies): rows of boxes on one line split into words (split_row), or with `chained`
 * the rows followed from box to box (chained_rows) with every box a word; every row but the last holds at least
 * min_row_words words, every word is at least min_row_word_length heights long. Returns the number of rows and
 * writes their words one row after the other (words, n values) and the length of each row; 0 for None, -1 for too
 * small a work. work: n * n * 4 + n * 64 + 256 bytes.
 */
/*
 * grouping.aligned_columns of n boxes (copies): records 0..n-1 are the boxes, the pieces cut at the start of a column
 * are new records (Box.part of the piece, origin: the box they come from), up to `capacity` records (fields arrays of
 * that size); merges in place. Returns the number of columns m and writes the record of row r and column j to
 * cells[r * m + j] (-1 past the end of the last row), the number of rows and of records; 0 for None, -1 for too
 * small a work or capacity. work: capacity * 96 + n * 16 + 256 bytes.
 */
int hw_aligned_columns(int n, int capacity, double *a0, double *a1, double *c, double *h, int64_t *px, int32_t *origin,
                       double piece_gap, double alignment, double min_rows_share, double min_cut_length,
                       double min_word_length, double same_line, int numpy2, int32_t *cells, int32_t *rows_out,
                       int32_t *records_out, void *work, size_t work_size);

int hw_row_words(int n, double *a0, double *a1, double *c, double *h, int64_t *px, int chained, int min_row_words,
                 double min_row_word_length, double grid_word_gap, double same_line, int numpy2, int32_t *words,
                 int32_t *lengths, void *work, size_t work_size);

/*
 * detector.Detection: hw_kernel_cover, the share of each of `count` kernels (pixels and ends of hw_component_pixels)
 * on a mask (h x w bytes, row length w); hw_card_centers, the mean column and row of each card kernel; hw_card_of,
 * Detection.card_of of the point (x, y) (centers of hw_card_centers, labels and card_area of the detection, h x w,
 * shrink: KERNEL_SHRINK); hw_link_score, Detection.link_score from a to b on the link logits (float32, h x w),
 * work: hypot(b - a) + 2 floats.
 */
void hw_kernel_cover(const intptr_t *pixels, const int32_t *ends, int count, const uint8_t *mask, int w, double *out);
void hw_card_centers(const intptr_t *pixels, const int32_t *ends, int count, double *out);
int hw_card_of(double x, double y, int count, const double *centers, const int32_t *labels, const uint8_t *card_area,
               int h, int w, double shrink);
double hw_link_score(const float *link, int h, int w, double ax, double ay, double bx, double by, int numpy2,
                     void *work);

/*
 * numbers.py on boxes given as rows of 6 doubles (a0, a1, c, h, ux, uy):
 * hw_numbers_before: numbers_before (1 if at least three numbers lie just before a word);
 * hw_link_numbers: link_numbers, the (line, number) pairs linked, in the order of the Python dict (out: 2 values per
 *   pair; link: the link logits, float32 h x w; work: nl * nn * 48 + nl + nn + 16 448 bytes), or -1;
 * hw_split_at_numbers: split_at_numbers, the pieces in order: source word (src), its span (spans, NaN for the
 *   whole word itself) and pixels (out_pixels, -1 for the whole word); nw * (nn + 1) pieces at most; tmp: nn values.
 */
int hw_numbers_before(const double *lines, int nl, const double *numbers, int nn, double same_line);
int hw_link_numbers(const double *lines, int nl, const double *numbers, int nn, const float *link, int h, int w,
                    int link_channel, double link_threshold, double number_gap, double same_line, int numpy2,
                    int32_t *out, void *work, size_t work_size);
int hw_split_at_numbers(const double *words, const int64_t *pixels, int nw, const double *numbers, int nn,
                        double same_line, int32_t *src, double *spans, int64_t *out_pixels, int32_t *tmp);

/*
 * checkcode.py, Reed-Solomon over GF(2^12) (x^12 + x^6 + x^4 + x + 1), message: version tag, number of words, word
 * indices: hw_cc_parity (r parity symbols), hw_cc_syndromes, hw_cc_decode (correction mode: the unique codeword
 * differing on the erased positions and at most (r - f) / 2 other symbols, whose words pass the BIP39 checksum;
 * returns 1 with its indices, symbols and the word positions changed, 0 if none or several). All return -1 for
 * more than 64 words, a number of symbols r outside 1..8, or an erasure outside the words or symbols.
 */
int hw_cc_parity(const int32_t *idx, int n, int r, int32_t *out);
int hw_cc_syndromes(const int32_t *idx, int n, const int32_t *sym, int r, int32_t *out);
int hw_cc_decode(const int32_t *idx, int n, const int32_t *symbols_in, int r, const int32_t *erasures_in, int ne,
                 const int32_t *parity_erasures_in, int npe, int32_t *out_idx, int32_t *out_sym, int32_t *out_pos,
                 int *npos);

/*
 * hw_free_reading: lp.max(0).sum() of reader outputs (classes x frames, float32), as numpy 2 (numpy2 = 1) or 1
 * sums them; work: frames floats. hw_cc_top_beam: CodeReading.top before the exact probabilities: beam of `width`
 * codes over the `length` positions on log(max(letters, 1e-30)) (letters: length x 16), most probable first (stable);
 * writes the letter indices of each code, returns their count. work: length * width * 16 * 32 bytes.
 */
double hw_free_reading(const float *lp, int classes, int frames, int numpy2, float *work);
int hw_cc_top_beam(const double *letters, int length, int width, int32_t *codes, void *work, size_t work_size);

/*
 * fingerprint.seed_fingerprint (hw_fingerprint.c, primitives of vendor/ unchanged): hw_bip32_fingerprint, the 4 bytes
 * of the fingerprint of the BIP32 master key of a BIP39 mnemonic (bytes, NFKD) and passphrase (at most 1 024 bytes);
 * hw_bip32_seed_fingerprint, the same from the 16 to 64 bytes of a BIP32 seed. random32: 32 random bytes that
 * randomize the context of libsecp256k1 when it is created (first call), or NULL. Returns 0, -1 for an invalid
 * argument, -2 for a master key out of range (BIP32: invalid seed).
 */
int hw_bip32_fingerprint(const uint8_t *mnemonic, int mnemonic_len, const uint8_t *passphrase, int passphrase_len,
                         const uint8_t *random32, uint8_t *out);
int hw_bip32_seed_fingerprint(const uint8_t *seed, int seed_len, const uint8_t *random32, uint8_t *out);

/* np.median of n doubles, NaN if n is 0 or a value is NaN (boxes.median_height). work: 2 * n doubles. */
double hw_median(const double *x, int n, double *work);

/* sum() of Python over n floats: plain (up to 3.11) or compensated (Neumaier, from 3.12) */
double hw_py_sum(const double *x, int n, int compensated);

/* Entry points of the tests of the base library (hw_base.h): np.median (float64, float32), mean, float32 sum,
   stable argsort. */
int hw_test_median(const double *x, int n, double *work, double *out);
int hw_test_median_f(const float *x, int n, float *work, float *out);
double hw_test_mean(const double *x, int n);
float hw_test_sum_f(const float *x, int n);
void hw_test_argsort(const double *keys, int n, int32_t *out, int32_t *tmp);

/*
 * Trace of the intermediate state of the modules (hw_base.h, HW_TRACE): hw_trace_begin sets the buffer that
 * receives the records until hw_trace_end, which returns the bytes used and the number of records dropped (buffer
 * full). Read by native.trace on the Python side. One trace at a time (not thread safe).
 */
void hw_trace_begin(void *buffer, size_t size);
size_t hw_trace_end(int *dropped);

#endif
