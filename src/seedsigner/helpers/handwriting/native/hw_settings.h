/*
 * Settings of the harness read by the handwriting library (generated from native/hw_settings.py:
 * do not edit; python -m seedsigner.helpers.handwriting.native.hw_settings writes it).
 */
#ifndef HW_SETTINGS_H
#define HW_SETTINGS_H

typedef struct {
    double height_scale;  /* settings.HEIGHT_SCALE */
    int min_kernel_pixels;  /* settings.MIN_KERNEL_PIXELS */
    int line_kernel_pixels;  /* settings.LINE_KERNEL_PIXELS */
    double cover_share;  /* settings.COVER_SHARE */
    double kernel_shrink;  /* settings.KERNEL_SHRINK */
    int min_card_kernel;  /* settings.MIN_CARD_KERNEL */
    int min_group_words;  /* settings.MIN_GROUP_WORDS */
    int all;  /* settings.ALL */
    int min_other_words;  /* settings.MIN_OTHER_WORDS */
    double zoom_share;  /* settings.ZOOM_SHARE */
    double zoom_margin;  /* settings.ZOOM_MARGIN */
    double cut_after_gap;  /* settings.CUT_AFTER_GAP */
    double beyond_text;  /* settings.BEYOND_TEXT */
    double same_line;  /* settings.SAME_LINE */
    double same_word;  /* settings.SAME_WORD */
    double min_height_share;  /* settings.MIN_HEIGHT_SHARE */
    double column_gap;  /* settings.COLUMN_GAP */
    double edge_lines;  /* settings.EDGE_LINES */
    int min_column_lines;  /* settings.MIN_COLUMN_LINES */
    double grid_word_gap;  /* settings.GRID_WORD_GAP */
    double min_grid_rows_share;  /* settings.MIN_GRID_ROWS_SHARE */
    double piece_gap;  /* settings.PIECE_GAP */
    double min_cut_length;  /* settings.MIN_CUT_LENGTH */
    double alignment;  /* settings.ALIGNMENT */
    double min_word_length;  /* settings.MIN_WORD_LENGTH */
    int min_row_words;  /* settings.MIN_ROW_WORDS */
    double min_row_word_length;  /* settings.MIN_ROW_WORD_LENGTH */
    double band_gap;  /* settings.BAND_GAP */
    double anchor_left_out_length;  /* settings.ANCHOR_LEFT_OUT_LENGTH */
    double double_lines_gap;  /* settings.DOUBLE_LINES_GAP */
    double double_lines_share;  /* settings.DOUBLE_LINES_SHARE */
    int min_anchor_numbers;  /* settings.MIN_ANCHOR_NUMBERS */
    double written;  /* settings.WRITTEN */
    double slot_length;  /* settings.SLOT_LENGTH */
    int min_drift_words;  /* settings.MIN_DRIFT_WORDS */
    double max_drift;  /* settings.MAX_DRIFT */
    double slot_slack;  /* settings.SLOT_SLACK */
    double number_word_gap;  /* settings.NUMBER_WORD_GAP */
    double link_threshold;  /* settings.LINK_THRESHOLD */
    int link_channel;  /* settings.LINK_CHANNEL */
    double number_gap;  /* settings.NUMBER_GAP */
    double number_crop_margins[3];  /* settings.NUMBER_CROP_MARGINS */
    int max_number;  /* settings.MAX_NUMBER */
    double number_trust;  /* settings.NUMBER_TRUST */
    int min_numbers_read;  /* settings.MIN_NUMBERS_READ */
    double order_margin;  /* settings.ORDER_MARGIN */
    double number_sure;  /* settings.NUMBER_SURE */
    double number_probability;  /* settings.NUMBER_PROBABILITY */
    int min_number_votes;  /* settings.MIN_NUMBER_VOTES */
    double crop_variants[8][3];  /* settings.CROP_VARIANTS */
    int crop_variants_count;
    double off_sheet;  /* settings.OFF_SHEET */
    double off_sheet_percentile;  /* settings.OFF_SHEET_PERCENTILE */
    double max_height_share;  /* settings.MAX_HEIGHT_SHARE */
    int stats_reduce;  /* settings.STATS_REDUCE */
    double stats_margin;  /* settings.STATS_MARGIN */
    double speck;  /* settings.SPECK */
    double crossed_out;  /* settings.CROSSED_OUT */
    double small_word_probability;  /* settings.SMALL_WORD_PROBABILITY */
    int small_pixels;  /* settings.SMALL_PIXELS */
    double small_height;  /* settings.SMALL_HEIGHT */
    double ink_reach;  /* settings.INK_REACH */
    double ink_gap;  /* settings.INK_GAP */
    double ink_band;  /* settings.INK_BAND */
    int ink_strip;  /* settings.INK_STRIP */
    double ink_level;  /* settings.INK_LEVEL */
    double ink_contrast;  /* settings.INK_CONTRAST */
    double ink_rule;  /* settings.INK_RULE */
    double ink_dark;  /* settings.INK_DARK */
    double ink_thick;  /* settings.INK_THICK */
    double ink_edge;  /* settings.INK_EDGE */
    double ink_shift;  /* settings.INK_SHIFT */
    double ink_align;  /* settings.INK_ALIGN */
    double ink_min_lead;  /* settings.INK_MIN_LEAD */
    double ink_min_growth;  /* settings.INK_MIN_GROWTH */
    double ink_min_word;  /* settings.INK_MIN_WORD */
    double fingerprint_crops[8][3];  /* settings.FINGERPRINT_CROPS */
    int fingerprint_crops_count;
    double fingerprint_min_length;  /* settings.FINGERPRINT_MIN_LENGTH */
    int fingerprint_max_lines;  /* settings.FINGERPRINT_MAX_LINES */
    double ink_digit_gap;  /* settings.INK_DIGIT_GAP */
    double tail_gap;  /* settings.TAIL_GAP */
    double fingerprint_number_gap;  /* settings.FINGERPRINT_NUMBER_GAP */
    int max_extra_row_pieces;  /* settings.MAX_EXTRA_ROW_PIECES */
    double fp_fit_min_slope;  /* settings.FP_FIT_MIN_SLOPE */
    double fp_fit_max_slope;  /* settings.FP_FIT_MAX_SLOPE */
    double fp_fit_band;  /* settings.FP_FIT_BAND */
    double fp_fit_reach;  /* settings.FP_FIT_REACH */
    double fp_fit_gap;  /* settings.FP_FIT_GAP */
    double fp_fit_min_growth;  /* settings.FP_FIT_MIN_GROWTH */
    double fp_fit_max_extent;  /* settings.FP_FIT_MAX_EXTENT */
    int candidates;  /* settings.CANDIDATES */
    int max_rereads;  /* settings.MAX_REREADS */
    double fusion_floor;  /* settings.FUSION_FLOOR */
    double temperature;  /* settings.TEMPERATURE */
    double prefix_cost;  /* settings.PREFIX_COST */
    double abbreviated_page_penalty;  /* settings.ABBREVIATED_PAGE_PENALTY */
    double abbreviation_evidence;  /* settings.ABBREVIATION_EVIDENCE */
    int abbreviated_min_words;  /* settings.ABBREVIATED_MIN_WORDS */
    double abbreviated_share;  /* settings.ABBREVIATED_SHARE */
    double fingerprint_llr;  /* settings.FINGERPRINT_LLR */
    double other_text_penalty;  /* settings.OTHER_TEXT_PENALTY */
    double loose_fingerprint_llr;  /* settings.LOOSE_FINGERPRINT_LLR */
    double label_margin;  /* settings.LABEL_MARGIN */
    double label_fit;  /* settings.LABEL_FIT */
    double no_word_fit;  /* settings.NO_WORD_FIT */
    int fingerprint_candidates;  /* settings.FINGERPRINT_CANDIDATES */
    int first_search_checks;  /* settings.FIRST_SEARCH_CHECKS */
    double fingerprint_trim;  /* settings.FINGERPRINT_TRIM */
    double min_detector_seed_probability;  /* settings.MIN_DETECTOR_SEED_PROBABILITY */
    double left_out_score;  /* settings.LEFT_OUT_SCORE */
    double left_out_length;  /* settings.LEFT_OUT_LENGTH */
    int digit_words;  /* settings.DIGIT_WORDS */
    double min_medium_seed_probability;  /* settings.MIN_MEDIUM_SEED_PROBABILITY */
    double word_fit_low;  /* settings.WORD_FIT_LOW */
    double detector_cost;  /* settings.DETECTOR_COST */
    double number_cost;  /* settings.NUMBER_COST */
    double load_cost;  /* settings.LOAD_COST */
    double word_cost;  /* settings.WORD_COST */
    double reread_cost;  /* settings.REREAD_COST */
    double fingerprint_cost;  /* settings.FINGERPRINT_COST */
    int space_grammar;  /* decoder.SPACE_GRAMMAR */
    int abbreviations;  /* decoder.ABBREVIATIONS */
    int abbreviation_letters;  /* decoder.ABBREVIATION_LETTERS */
    double abbreviation_penalty;  /* decoder.ABBREVIATION_PENALTY */
    double min_match_probability;  /* fingerprint.MIN_MATCH_PROBABILITY */
    int shifts;  /* fingerprint.SHIFTS */
    double shift_prior;  /* fingerprint.SHIFT_PRIOR */
    double code_match_probability;  /* checkcode.CODE_MATCH_PROBABILITY */
    double code_llr;  /* checkcode.CODE_LLR */
    double code_other_text_penalty;  /* checkcode.CODE_OTHER_TEXT_PENALTY */
    int check_code;  /* code_lines.CHECK_CODE */
    double code_line_steps[8];  /* code_lines.CODE_LINE_STEPS */
    int code_line_steps_count;
    double code_line_width;  /* code_lines.CODE_LINE_WIDTH */
    double code_min_length;  /* code_lines.CODE_MIN_LENGTH */
    double min_seed_probability;  /* checksum.MIN_SEED_PROBABILITY */
    double min_plausible_seed;  /* checksum.MIN_PLAUSIBLE_SEED */
    double min_alternative;  /* checksum.MIN_ALTERNATIVE */
    int max_readings;  /* checksum.MAX_READINGS */
    int beam_width;  /* checksum.BEAM_WIDTH */
    double max_log_ratio;  /* checksum.MAX_LOG_RATIO */
    double min_confident_word;  /* checksum.MIN_CONFIDENT_WORD */
    int compensated_sum;  /* checksum.COMPENSATED_SUM */
    double trust_rates[5];  /* settings.TRUST_RATES */
    double seed_lengths[8];  /* page.SEED_LENGTHS */
    int seed_lengths_count;
} hw_settings;

/* the settings of the package (hw_settings_default.c) */
extern const hw_settings hw_settings_default;

#endif
