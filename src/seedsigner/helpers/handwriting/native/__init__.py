"""
    C library of the handwriting reader (handwriting.c): word network,
    dictionary decoding, word detector, and the flood fill and connected
    components used to find the card and the words. It is the only
    implementation of these steps. harness.c holds the parts of the harness
    ported to C, their reference since 02/12/2026. SeedSigner OS cross-compiles it with
    the image; elsewhere, run `make` in this directory.

    This module does not use numpy: the reference vectors are checked with it
    alone (tests/test_handwriting_vectors.py).
"""
import ctypes
import hashlib
import json
import logging
import os

logger = logging.getLogger(__name__)

LIBRARY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libhandwriting.so")
# SHA-256 of every weight file, by file name (haller-weights.json, next to the weight files)
WEIGHTS_MANIFEST = "haller-weights.json"

# Output classes of the word network: 0 is the CTC blank, then the letters and the digits
ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"
NUM_CLASSES = 1 + len(ALPHABET)
FIRST_DIGIT_CLASS = 1 + ALPHABET.index("0")
# Multitask readers have one class more, the space between two written tokens (a line number and its word, the
# groups of a fingerprint), after the digits
SPACE_CLASS = NUM_CLASSES
MAX_CLASSES = NUM_CLASSES + 1

# Layers of the word network with int16 weights, int32 biases and requantization multipliers
LAYERS = ("b1", "b2", "b3", "b4", "t1", "t2")

_library = []




class LibraryNotBuilt(RuntimeError):
    pass



class WeightsError(ValueError):
    """
        A weight file that is not listed in WEIGHTS_MANIFEST, does not match
        its SHA-256 there, or whose arrays do not have the sizes the C library
        reads.
    """



class Network(ctypes.Structure):
    _fields_ = [
        ("c1", ctypes.c_int), ("c2", ctypes.c_int), ("c3", ctypes.c_int), ("hidden", ctypes.c_int),
        ("w", ctypes.c_void_p * 6), ("b", ctypes.c_void_p * 6), ("m", ctypes.c_void_p * 6),
        ("wo", ctypes.c_void_p), ("so", ctypes.c_void_p), ("bo", ctypes.c_void_p),
        ("classes", ctypes.c_int),
        ("wp", ctypes.c_void_p * 6),
    ]



# Layers of the word detector, in the order of handwriting.h
DETECTOR_LAYERS = ("e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "d4", "d3", "d2", "d1")
DETECTOR_SIZE = (288, 384)  # width, height of the input
DETECTOR_OUTPUTS = 11



class Detector(ctypes.Structure):
    _fields_ = [
        ("channels", ctypes.c_int * 12),
        ("w", ctypes.c_void_p * 12), ("b", ctypes.c_void_p * 12), ("m", ctypes.c_void_p * 12),
        ("wo", ctypes.c_void_p), ("so", ctypes.c_void_p), ("bo", ctypes.c_void_p),
        ("wp", ctypes.c_void_p * 12),
    ]



class Trie(ctypes.Structure):
    _fields_ = [
        ("nodes", ctypes.c_int), ("words", ctypes.c_int),
        ("parent", ctypes.c_void_p), ("letter", ctypes.c_void_p), ("word_end", ctypes.c_void_p),
    ]



class WordSettings(ctypes.Structure):
    """ hw_word_settings of harness.h: the constants of preprocess.py. """
    _fields_ = [
        ("numpy2", ctypes.c_int), ("input_height", ctypes.c_int), ("max_input_width", ctypes.c_int),
        ("working_height", ctypes.c_int), ("rule_text_heights", ctypes.c_double), ("rule_crop_heights", ctypes.c_double),
    ]



class Engine(ctypes.Structure):
    """ hw_engine of hw_read.h: the reader and the decoder of engine.load_engine. """
    _fields_ = [("net", ctypes.c_void_p), ("classes", ctypes.c_int), ("trie", ctypes.c_void_p), ("words", ctypes.c_int),
                ("abbreviable", ctypes.c_void_p), ("abbreviated", ctypes.c_int), ("beam", ctypes.c_float),
                ("word", WordSettings), ("detector", ctypes.c_void_p), ("channels", ctypes.c_int * 9),
                ("height_factor", ctypes.c_double)]



class LineMemo(ctypes.Structure):
    """ hw_line_memo of hw_read.h: outputs of the networks on one crop. """
    _fields_ = [("hash", ctypes.c_uint64), ("w", ctypes.c_int), ("h", ctypes.c_int), ("pixels", ctypes.c_void_p),
                ("ink_width", ctypes.c_int), ("ink", ctypes.c_void_p), ("frames", ctypes.c_int),
                ("log_probs", ctypes.c_void_p), ("scores", ctypes.c_void_p), ("raw_full", ctypes.c_void_p),
                ("raw_short", ctypes.c_void_p)]



class AnalysisSettings(ctypes.Structure):
    """ hw_analysis_settings of harness.h: the constants of checksum.py. """
    _fields_ = [("max_readings", ctypes.c_int), ("width", ctypes.c_int), ("compensated", ctypes.c_int)] + \
        [(n, ctypes.c_double) for n in ("min_alternative", "max_log_ratio", "min_confident_word",
                                        "min_seed_probability", "min_plausible_seed")]



class InkSettings(ctypes.Structure):
    """ hw_ink_settings of harness.h: the settings of ink.InkReach.columns. """
    _fields_ = [("numpy2", ctypes.c_int)] + [(n, ctypes.c_double) for n in
                                             ("level", "contrast", "rule", "dark", "thick", "edge")]



def load() -> ctypes.CDLL:
    """
        The shared library, loaded once. Raises LibraryNotBuilt if it has not
        been built.
    """
    if not _library:
        try:
            lib = ctypes.CDLL(LIBRARY_PATH)
        except OSError as e:
            message = f"Handwriting library not loaded ({e}): run make in {os.path.dirname(LIBRARY_PATH)}"
            logger.error(message)
            raise LibraryNotBuilt(message) from e
        for name, struct in (("hw_network_pack", Network), ("hw_detector_pack", Detector)):
            if hasattr(lib, name):   # (absent from older libraries)
                getattr(lib, name + "_size").restype = ctypes.c_size_t
                getattr(lib, name + "_size").argtypes = [ctypes.POINTER(struct)]
                getattr(lib, name).restype = None
                getattr(lib, name).argtypes = [ctypes.POINTER(struct), ctypes.c_void_p]
        lib.hw_network_work_size.restype = ctypes.c_size_t
        lib.hw_network_work_size.argtypes = [ctypes.POINTER(Network), ctypes.c_int]
        lib.hw_network_logits.restype = ctypes.c_int
        lib.hw_network_logits.argtypes = [ctypes.POINTER(Network), ctypes.c_void_p, ctypes.c_int,
                                          ctypes.c_void_p, ctypes.c_void_p]
        lib.hw_log_softmax.restype = None
        lib.hw_log_softmax.argtypes = [ctypes.c_void_p, ctypes.c_int]
        if hasattr(lib, "hw_word_scores_classes"):   # (absent from older libraries: 37 classes only)
            lib.hw_network_classes.restype = ctypes.c_int
            lib.hw_network_classes.argtypes = [ctypes.POINTER(Network)]
            lib.hw_log_softmax_classes.restype = None
            lib.hw_log_softmax_classes.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            lib.hw_word_scores_classes.restype = None
            lib.hw_word_scores_classes.argtypes = [ctypes.POINTER(Trie), ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                                   ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p]
        lib.hw_decoder_work_size.restype = ctypes.c_size_t
        lib.hw_decoder_work_size.argtypes = [ctypes.POINTER(Trie)]
        lib.hw_word_scores.restype = None
        lib.hw_word_scores.argtypes = [ctypes.POINTER(Trie), ctypes.c_void_p, ctypes.c_int, ctypes.c_float,
                                       ctypes.c_void_p, ctypes.c_void_p]
        lib.hw_detector_work_size.restype = ctypes.c_size_t
        lib.hw_detector_work_size.argtypes = [ctypes.POINTER(Detector)]
        lib.hw_detector_maps.restype = None
        lib.hw_detector_maps.argtypes = [ctypes.POINTER(Detector), ctypes.c_void_p, ctypes.c_void_p,
                                         ctypes.c_void_p]
        lib.hw_components.restype = ctypes.c_int
        lib.hw_components.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                      ctypes.c_void_p]
        lib.hw_fp_lattice.restype = None
        lib.hw_fp_lattice.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                      ctypes.c_int, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 15
        if hasattr(lib, "hw_seed_beam"):   # (absent from older libraries: checksum.native_beam falls back)
            lib.hw_seed_beam_work_size.restype = ctypes.c_size_t
            lib.hw_seed_beam_work_size.argtypes = [ctypes.c_int] * 3
            lib.hw_seed_beam.restype = ctypes.c_int
            lib.hw_seed_beam.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 3 + \
                [ctypes.c_int, ctypes.c_double] + [ctypes.c_void_p] * 7
        if hasattr(lib, "hw_box_mean"):   # (absent from older libraries: preprocess falls back to numpy)
            lib.hw_box_mean.restype = None
            lib.hw_box_mean.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                        ctypes.c_void_p]
            lib.hw_remove_long_runs.restype = None
            lib.hw_remove_long_runs.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                                ctypes.c_void_p]
        if hasattr(lib, "hw_resample_l"):   # (absent from older libraries: preprocess.resize falls back to Pillow)
            lib.hw_resample_work_size.restype = ctypes.c_size_t
            lib.hw_resample_work_size.argtypes = [ctypes.c_int] * 5
            lib.hw_resample_l.restype = ctypes.c_int
            lib.hw_resample_l.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 5 + [ctypes.c_void_p] * 2
        if hasattr(lib, "hw_order_pair"):   # (absent from older libraries: preprocess.percentile falls back to numpy)
            lib.hw_order_pair.restype = ctypes.c_int
            lib.hw_order_pair.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                          ctypes.c_void_p]
        if hasattr(lib, "hw_locate_word"):   # (absent from older libraries: preprocess keeps its Python code)
            lib.hw_reduce_l.restype = None
            lib.hw_reduce_l.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            lib.hw_word_work_size.restype = ctypes.c_size_t
            lib.hw_word_work_size.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(WordSettings)]
            lib.hw_locate_word.restype = ctypes.c_int
            lib.hw_locate_word.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(WordSettings),
                                           ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
            lib.hw_unread_ink.restype = ctypes.c_int
            lib.hw_unread_ink.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_double,
                                          ctypes.POINTER(WordSettings), ctypes.c_void_p, ctypes.c_size_t,
                                          ctypes.c_void_p]
        if hasattr(lib, "hw_digit_posteriors"):   # (absent from older libraries: Python code)
            lib.hw_merge_space.restype = None
            lib.hw_merge_space.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            lib.hw_combine_forms.restype = None
            lib.hw_combine_forms.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_float,
                                             ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
            lib.hw_number_work_size.restype = ctypes.c_size_t
            lib.hw_number_work_size.argtypes = [ctypes.c_int, ctypes.c_int]
            lib.hw_number_probabilities.restype = None
            lib.hw_number_probabilities.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 3 + [ctypes.c_void_p] * 2
            lib.hw_digit_posteriors_work_size.restype = ctypes.c_size_t
            lib.hw_digit_posteriors_work_size.argtypes = [ctypes.c_int] * 4
            lib.hw_digit_posteriors.restype = ctypes.c_int
            lib.hw_digit_posteriors.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 5 + [ctypes.c_void_p] * 9
        if hasattr(lib, "hw_rectified_crop"):   # (absent from older libraries: Python code)
            lib.hw_crop_size.restype = None
            lib.hw_crop_size.argtypes = [ctypes.c_void_p] * 3
            lib.hw_homography.restype = ctypes.c_int
            lib.hw_homography.argtypes = [ctypes.c_void_p] * 3
            lib.hw_transform_perspective.restype = None
            lib.hw_transform_perspective.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                                     ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            lib.hw_rectified_crop.restype = ctypes.c_int
            lib.hw_rectified_crop.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                              ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        if hasattr(lib, "hw_fp_forward"):   # (absent from older libraries: Python code)
            lib.hw_fp_forward_work_size.restype = ctypes.c_size_t
            lib.hw_fp_forward_work_size.argtypes = [ctypes.c_int] * 5
            lib.hw_fp_forward.restype = None
            lib.hw_fp_forward.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p] + \
                [ctypes.c_int] * 4 + [ctypes.c_void_p] * 8
        if hasattr(lib, "hw_number_ctc"):   # (absent from older libraries: Python code)
            lib.hw_text_log_likelihood.restype = ctypes.c_double
            lib.hw_text_log_likelihood.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                                   ctypes.c_void_p]
            lib.hw_number_ctc.restype = None
            lib.hw_number_ctc.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 3 + \
                [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        if hasattr(lib, "hw_ink_columns"):   # (absent from older libraries: Python code)
            lib.hw_ink_work_size.restype = ctypes.c_size_t
            lib.hw_ink_work_size.argtypes = [ctypes.c_int, ctypes.c_int]
            lib.hw_ink_columns.restype = ctypes.c_int
            lib.hw_ink_columns.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 6 + [ctypes.POINTER(InkSettings),
                                                                                    ctypes.c_void_p, ctypes.c_size_t] \
                + [ctypes.c_void_p] * 3
        if hasattr(lib, "hw_component_pixels"):   # detector.components, boxes.sigmoid
            lib.hw_component_pixels.restype = ctypes.c_int
            lib.hw_component_pixels.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 4
            lib.hw_principal_moments.restype = ctypes.c_int
            lib.hw_principal_moments.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                                 ctypes.c_void_p]
            for name in ("hw_sigmoid_f", "hw_sigmoid"):
                getattr(lib, name).restype = None
                getattr(lib, name).argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        if hasattr(lib, "hw_rectified_crop_reduced"):   # boxes.rectified_reduced
            lib.hw_rectified_crop_reduced.restype = ctypes.c_int
            lib.hw_rectified_crop_reduced.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 3 + [ctypes.c_void_p] + \
                [ctypes.c_int] * 2 + [ctypes.c_void_p] * 4
        if hasattr(lib, "hw_atan2"):   # mathematical functions of hw_math.h (tests)
            for name, count in (("hw_atan2", 2), ("hw_hypot", 2), ("hw_sin", 1), ("hw_cos", 1), ("hw_exp", 1),
                                ("hw_log", 1)):
                getattr(lib, name).restype = ctypes.c_double
                getattr(lib, name).argtypes = [ctypes.c_double] * count
        if hasattr(lib, "hw_fp_mixture"):   # fingerprint.FingerprintReading.probabilities
            lib.hw_fp_mixture.restype = None
            lib.hw_fp_mixture.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int] \
                + [ctypes.c_void_p] * 4 + [ctypes.c_double, ctypes.c_int, ctypes.c_void_p]
        if hasattr(lib, "hw_follow_strokes"):   # ink.follow_strokes, code_lines.below_last_word
            lib.hw_follow_strokes.restype = None
            lib.hw_follow_strokes.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                              ctypes.c_int, ctypes.c_double, ctypes.c_void_p]
            lib.hw_reduced_median.restype = ctypes.c_int
            lib.hw_reduced_median.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        if hasattr(lib, "hw_card_of"):   # detector.Detection
            lib.hw_kernel_cover.restype = None
            lib.hw_kernel_cover.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                            ctypes.c_int, ctypes.c_void_p]
            lib.hw_card_centers.restype = None
            lib.hw_card_centers.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
            lib.hw_card_of.restype = ctypes.c_int
            lib.hw_card_of.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_int] + [ctypes.c_void_p] * 3 + \
                [ctypes.c_int, ctypes.c_int, ctypes.c_double]
            lib.hw_link_score.restype = ctypes.c_double
            lib.hw_link_score.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int] + [ctypes.c_double] * 4 + \
                [ctypes.c_int, ctypes.c_void_p]
        if hasattr(lib, "hw_link_numbers"):   # numbers.py
            lib.hw_numbers_before.restype = ctypes.c_int
            lib.hw_numbers_before.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                              ctypes.c_double]
            lib.hw_link_numbers.restype = ctypes.c_int
            lib.hw_link_numbers.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int] + \
                [ctypes.c_double] * 3 + [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            lib.hw_split_at_numbers.restype = ctypes.c_int
            lib.hw_split_at_numbers.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                                ctypes.c_int, ctypes.c_double] + [ctypes.c_void_p] * 4
        if hasattr(lib, "hw_cc_decode"):   # checkcode.py
            lib.hw_bip39_checksum_ok.restype = ctypes.c_int
            lib.hw_bip39_checksum_ok.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.hw_cc_parity.restype = ctypes.c_int
            lib.hw_cc_parity.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            lib.hw_cc_syndromes.restype = ctypes.c_int
            lib.hw_cc_syndromes.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                            ctypes.c_void_p]
            lib.hw_free_reading.restype = ctypes.c_double
            lib.hw_free_reading.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            lib.hw_cc_top_beam.restype = ctypes.c_int
            lib.hw_cc_top_beam.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                           ctypes.c_void_p, ctypes.c_size_t]
            lib.hw_cc_decode.restype = ctypes.c_int
            lib.hw_cc_decode.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                         ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int] + \
                [ctypes.c_void_p] * 4
        if hasattr(lib, "hw_bip32_fingerprint"):   # fingerprint.seed_fingerprint
            lib.hw_bip32_fingerprint.restype = ctypes.c_int
            lib.hw_bip32_fingerprint.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
                                                 ctypes.c_char_p, ctypes.c_char_p]
            lib.hw_bip32_seed_fingerprint.restype = ctypes.c_int
            lib.hw_bip32_seed_fingerprint.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p,
                                                      ctypes.c_char_p]
        if hasattr(lib, "hw_median"):   # boxes.median_height
            lib.hw_median.restype = ctypes.c_double
            lib.hw_median.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        if hasattr(lib, "hw_group_lines"):   # grouping.group_lines
            lib.hw_group_lines.restype = ctypes.c_int
            lib.hw_group_lines.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 5 + [ctypes.c_double] * 3 + \
                [ctypes.c_void_p] * 3 + [ctypes.c_size_t]
            lib.hw_grid_columns.restype = ctypes.c_int
            lib.hw_grid_columns.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 5 + [ctypes.c_double] * 3 + \
                [ctypes.c_int] + [ctypes.c_void_p] * 3 + [ctypes.c_size_t]
            lib.hw_aligned_columns.restype = ctypes.c_int
            lib.hw_aligned_columns.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 6 + \
                [ctypes.c_double] * 6 + [ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.c_size_t]
            lib.hw_row_words.restype = ctypes.c_int
            lib.hw_row_words.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + \
                [ctypes.c_double] * 3 + [ctypes.c_int] + [ctypes.c_void_p] * 3 + [ctypes.c_size_t]
            lib.hw_split_row.restype = ctypes.c_int
            lib.hw_split_row.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 5 + [ctypes.c_double] * 2 + \
                [ctypes.c_void_p] * 2
        if hasattr(lib, "hw_rows_across"):   # grouping.rows_across
            lib.hw_rows_across.restype = ctypes.c_int
            lib.hw_rows_across.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double,
                                           ctypes.c_double, ctypes.c_int, ctypes.c_void_p]
        if hasattr(lib, "hw_line_matrix"):   # numbers.anchored_slots
            lib.hw_line_matrix.restype = None
            lib.hw_line_matrix.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                           ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_void_p,
                                           ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        if hasattr(lib, "hw_box_init"):   # boxes.Box
            lib.hw_box_work_size.restype = ctypes.c_size_t
            lib.hw_box_work_size.argtypes = [ctypes.c_int]
            lib.hw_box_init.restype = ctypes.c_int
            lib.hw_box_init.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
                                        ctypes.c_double, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t,
                                        ctypes.c_void_p]
        if hasattr(lib, "hw_analysis_run"):   # checksum.Analysis
            lib.hw_analysis_size.restype = ctypes.c_size_t
            lib.hw_analysis_size.argtypes = [ctypes.c_int] * 4
            lib.hw_analysis_run.restype = ctypes.c_int
            lib.hw_analysis_run.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int] + \
                [ctypes.c_void_p] * 3 + [ctypes.POINTER(AnalysisSettings), ctypes.c_void_p, ctypes.c_int]
            lib.hw_analysis_result.restype = ctypes.c_int
            lib.hw_analysis_result.argtypes = [ctypes.c_void_p] * 4
            lib.hw_analysis_uncertain.restype = ctypes.c_int
            lib.hw_analysis_uncertain.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
            lib.hw_analysis_readings.restype = ctypes.c_int
            lib.hw_analysis_readings.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
            lib.hw_analysis_valid.restype = ctypes.c_int
            lib.hw_analysis_valid.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
            lib.hw_analysis_word_probability.restype = ctypes.c_double
            lib.hw_analysis_word_probability.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int32]
            lib.hw_analysis_options.restype = ctypes.c_int
            lib.hw_analysis_options.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                                ctypes.c_void_p]
        if hasattr(lib, "hw_trace_begin"):   # trace of the intermediate state of the harness in C
            lib.hw_trace_begin.restype = None
            lib.hw_trace_begin.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            lib.hw_trace_end.restype = ctypes.c_size_t
            lib.hw_trace_end.argtypes = [ctypes.POINTER(ctypes.c_int)]
        if hasattr(lib, "hw_test_argsort"):   # tests of the base library of the harness (hw_base.h)
            lib.hw_test_median.restype = ctypes.c_int
            lib.hw_test_median.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
            lib.hw_test_median_f.restype = ctypes.c_int
            lib.hw_test_median_f.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
            lib.hw_test_mean.restype = ctypes.c_double
            lib.hw_test_mean.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.hw_test_sum_f.restype = ctypes.c_float
            lib.hw_test_sum_f.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.hw_test_argsort.restype = None
            lib.hw_test_argsort.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        lib.hw_border_connected.restype = None
        lib.hw_border_connected.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                            ctypes.c_void_p]
        if hasattr(lib, "hw_ctx_init"):   # reading in C (hw_read.c)
            for name in ("hw_ctx_sizeof", "hw_engine_sizeof", "hw_settings_sizeof", "hw_line_memo_sizeof"):
                getattr(lib, name).restype = ctypes.c_size_t
                getattr(lib, name).argtypes = []
            lib.hw_ctx_init.restype = ctypes.c_int
            lib.hw_ctx_init.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                                                                 ctypes.c_void_p, ctypes.c_size_t]
            lib.hw_ctx_callbacks.restype = None
            lib.hw_ctx_callbacks.argtypes = [ctypes.c_void_p] * 5
            lib.hw_ctx_search_memory.restype = None
            lib.hw_ctx_search_memory.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            lib.hw_ctx_expect.restype = None
            lib.hw_ctx_expect.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            lib.hw_ctx_random.restype = None
            lib.hw_ctx_random.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            lib.hw_test_peaks.restype = None
            lib.hw_test_peaks.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            lib.hw_ctx_photo.restype = ctypes.c_int
            lib.hw_ctx_photo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            lib.hw_ctx_clear.restype = None
            lib.hw_ctx_clear.argtypes = [ctypes.c_void_p]
            lib.hw_line_outputs.restype = ctypes.c_int
            lib.hw_line_outputs.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                            ctypes.c_void_p]
            lib.hw_line_llr.restype = ctypes.c_int
            lib.hw_line_llr.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            lib.hw_test_box.restype = ctypes.c_int
            lib.hw_test_box.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            lib.hw_test_ink.restype = ctypes.c_int
            lib.hw_test_ink.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                        ctypes.c_void_p, ctypes.c_void_p]
            lib.hw_test_layout.restype = ctypes.c_int
            lib.hw_test_layout.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                           ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                           ctypes.c_void_p, ctypes.c_int]
            lib.hw_find_export.restype = ctypes.c_int
            lib.hw_find_export.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                           ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
            lib.hw_fingerprints_computed.restype = ctypes.c_long
            lib.hw_fingerprints_computed.argtypes = [ctypes.c_int]
            lib.hw_seed_export.restype = ctypes.c_int
            lib.hw_seed_export.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                           ctypes.c_size_t]
            lib.hw_test_seed.restype = ctypes.c_int
            lib.hw_test_seed.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            lib.hw_test_read.restype = ctypes.c_int
            lib.hw_test_read.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            lib.hw_test_find.restype = ctypes.c_int
            lib.hw_test_find.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
            lib.hw_test_failure.restype = ctypes.c_char_p
            lib.hw_test_failure.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.hw_test_mark.restype = ctypes.c_int
            lib.hw_test_mark.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.hw_test_fill.restype = None
            lib.hw_test_fill.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.hw_test_detection.restype = ctypes.c_int
            lib.hw_test_detection.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            lib.hw_read_code_line.restype = ctypes.c_int
            lib.hw_read_code_line.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int] + \
                [ctypes.c_void_p] * 3
        _library.append(lib)
    return _library[0]



class TraceRecord:
    """ An intermediate array recorded by the harness in C: name, element type (struct code), shape, raw bytes. """
    TYPES = {1: "B", 2: "i", 3: "f", 4: "d"}

    def __init__(self, name: str, code: str, shape: tuple, data: bytes):
        self.name, self.code, self.shape, self.data = name, code, shape, data

    def array(self):
        """ The record as a numpy array (numpy imported here only: this module does not need it). """
        import numpy as np
        return np.frombuffer(self.data, np.dtype(self.code)).reshape(self.shape).copy()

    def __repr__(self):
        return f"TraceRecord({self.name!r}, {self.code!r}, {self.shape})"



class trace:
    """
        Context in which the functions of the harness in C record their
        intermediate arrays (HW_TRACE in native/hw_base.h), for the diagnostic
        tools:

            with native.trace() as t:
                preprocess.locate_word(line)
            t.records        # [TraceRecord('locate_word.line', 'B', (h, w)), ...]
            t.arrays()       # {name: [numpy arrays, in the order of the calls]}

        `dropped`: records that did not fit in the buffer (`size` bytes).
    """
    def __init__(self, size: int = 64 << 20):
        self.size = size
        self.records = []
        self.dropped = 0

    def __enter__(self):
        self.buffer = ctypes.create_string_buffer(self.size)
        load().hw_trace_begin(ctypes.addressof(self.buffer), self.size)
        return self

    def __exit__(self, *exc):
        import struct
        dropped = ctypes.c_int()
        used = load().hw_trace_end(ctypes.byref(dropped))
        self.dropped = dropped.value
        raw = self.buffer.raw[:used]
        at = 0
        while at < used:
            magic, length = struct.unpack_from("<II", raw, at)
            if magic != 0x52545748:
                raise ValueError(f"trace damaged at byte {at}")
            padded = (length + 7) & ~7
            name = raw[at + 8:at + 8 + length].decode()
            kind, ndim, d0, d1, d2, _ = struct.unpack_from("<6i", raw, at + 8 + padded)
            shape = tuple(d for d in (d0, d1, d2)[:ndim])
            code = TraceRecord.TYPES[kind]
            count = 1
            for d in shape:
                count *= d
            nbytes = count * struct.calcsize(code)
            start = at + 8 + padded + 24
            self.records.append(TraceRecord(name, code, shape, raw[start:start + nbytes]))
            at = start + ((nbytes + 7) & ~7)
        self.buffer = None
        return False

    def arrays(self) -> dict:
        out = {}
        for r in self.records:
            out.setdefault(r.name, []).append(r.array())
        return out



def read_weights(path: str) -> bytes:
    """
        Content of the weight file `path`, checked against its SHA-256 in
        WEIGHTS_MANIFEST (in the same directory) before anything is read from
        it. Raises WeightsError if the file is not listed there or does not
        match.
    """
    directory, name = os.path.split(os.path.abspath(path))
    manifest = os.path.join(directory, WEIGHTS_MANIFEST)
    try:
        with open(manifest) as f:
            expected = json.load(f)["weights"].get(name)
    except (OSError, ValueError, KeyError, AttributeError) as e:
        raise WeightsError(f"Handwriting weights {name}: manifest {manifest} not read ({e})") from e
    if expected is None:
        raise WeightsError(f"Handwriting weights {name}: not listed in {manifest}")
    with open(path, "rb") as f:
        content = f.read()
    digest = hashlib.sha256(content).hexdigest()
    if digest != expected:
        message = f"Handwriting weights {name}: SHA-256 {digest} instead of {expected} ({manifest}); file corrupted or replaced"
        logger.error(message)
        raise WeightsError(message)
    return content



def check_sizes(arrays: dict, sizes: dict, what: str):
    """
        Raises WeightsError unless every buffer of `sizes` (name -> number of
        values, size of a value in bytes) is in `arrays`, C-contiguous, with
        exactly that many bytes: the C library reads that many from its
        address.
    """
    for name, (count, itemsize) in sizes.items():
        if name not in arrays:
            raise WeightsError(f"{what}: array {name} missing")
        view = memoryview(arrays[name])
        if not view.c_contiguous or view.nbytes != count * itemsize:
            raise WeightsError(f"{what}: array {name} has {view.nbytes} bytes, {count} values of {itemsize} bytes "
                               f"({count * itemsize} bytes) expected")



def address(buffer) -> int:
    """
        Address of a writable C-contiguous buffer (numpy array, bytearray, ctypes array).
    """
    view = memoryview(buffer).cast("B")
    return ctypes.addressof(ctypes.c_char.from_buffer(view)) if view.nbytes else 0



def network(arrays: dict) -> Network:
    """
        Network structure pointing to the weight arrays (name -> writable
        buffer in the layout of handwriting.h, as written by haller.quantize),
        which it keeps referenced.
    """
    for name in ("b1.bias", "b2.bias", "b3.bias", "t1.bias"):
        if name not in arrays:
            raise WeightsError(f"Word network: array {name} missing")
    count = lambda name: memoryview(arrays[name]).nbytes // 4  # int32 biases: one per output channel
    c1, c2, c3, hidden = (count(name) for name in ("b1.bias", "b2.bias", "b3.bias", "t1.bias"))
    if not all(c > 0 and c % 2 == 0 for c in (c1, c2, c3, hidden)):
        raise WeightsError(f"Word network: channels {c1}, {c2}, {c3}, {hidden} (even, positive numbers expected)")
    # outputs and inputs of each layer (handwriting.h): 3x3 convolutions, then 1-d convolutions of width 3 on the
    # columns of 2 * c3 values
    shapes = {"b1": (c1, 9, 1), "b2": (c2, 9, c1), "b3": (c3, 9, c2), "b4": (c3, 9, c3),
              "t1": (hidden, 3, 2 * c3), "t2": (hidden, 3, hidden)}
    # output classes: NUM_CLASSES, or MAX_CLASSES for a multitask reader (rows of hidden int16 weights in out.weight)
    rows = memoryview(arrays["out.weight"]).nbytes / (2 * hidden) if "out.weight" in arrays else NUM_CLASSES
    classes = MAX_CLASSES if rows == MAX_CLASSES else NUM_CLASSES
    sizes = {"out.weight": (classes * hidden, 2), "out.scale": (classes, 4), "out.bias": (classes, 4)}
    for layer, (outputs, taps, inputs) in shapes.items():
        sizes.update({layer + ".weight": (outputs * taps * inputs, 2), layer + ".bias": (outputs, 4),
                      layer + ".mul": (outputs, 4)})
    check_sizes(arrays, sizes, "Word network")
    net = Network(c1, c2, c3, hidden)
    net.classes = classes
    for i, layer in enumerate(LAYERS):
        net.w[i], net.b[i], net.m[i] = (address(arrays[layer + k]) for k in (".weight", ".bias", ".mul"))
    net.wo, net.so, net.bo = (address(arrays[k]) for k in ("out.weight", "out.scale", "out.bias"))
    net.arrays = arrays
    pack(net, "hw_network_pack")
    return net



def pack(net, function: str):
    """
        Weights of `net` (Network or Detector) reordered by the library for its scalar path (ARM smlad): same
        outputs, fewer loads per multiplication. Nothing to do on the x86 vector path (size 0) or with a library
        older than the function; the buffer stays referenced by `net`.
    """
    lib = load()
    if not hasattr(lib, function):
        return
    size = getattr(lib, function + "_size")(ctypes.byref(net))
    if size:
        net.packed = (ctypes.c_uint32 * (size // 4))()
        getattr(lib, function)(ctypes.byref(net), net.packed)



def detector(arrays: dict) -> Detector:
    """
        Detector structure pointing to the weight arrays (name -> writable
        buffer in the layout of handwriting.h, as written by
        haller.detector.quantize), which it keeps referenced.
    """
    channels = []
    for layer in DETECTOR_LAYERS:
        if layer + ".bias" not in arrays:
            raise WeightsError(f"Word detector: array {layer}.bias missing")
        channels.append(memoryview(arrays[layer + ".bias"]).nbytes // 4)
    if not all(c > 0 and c % 4 == 0 for c in channels):
        raise WeightsError(f"Word detector: channels {channels} (positive multiples of 4 expected)")
    # inputs of each layer (handwriting.h): the previous one, and for d4-d1 the encoder layer concatenated
    c = dict(zip(DETECTOR_LAYERS, channels))
    inputs = {"e1": 1, "e2": c["e1"], "e3": c["e2"], "e4": c["e3"], "e5": c["e4"], "e6": c["e5"], "e7": c["e6"],
              "e8": c["e7"], "d4": c["e6"] + c["e8"], "d3": c["e3"] + c["d4"], "d2": c["e2"] + c["d3"],
              "d1": c["e1"] + c["d2"]}
    sizes = {"head.weight": (DETECTOR_OUTPUTS * 9 * c["d1"], 2), "head.scale": (DETECTOR_OUTPUTS, 4),
             "head.bias": (DETECTOR_OUTPUTS, 4)}
    for layer in DETECTOR_LAYERS:
        sizes.update({layer + ".weight": (c[layer] * 9 * inputs[layer], 2), layer + ".bias": (c[layer], 4),
                      layer + ".mul": (c[layer], 4)})
    check_sizes(arrays, sizes, "Word detector")
    net = Detector()
    for i, layer in enumerate(DETECTOR_LAYERS):
        net.channels[i] = channels[i]
        net.w[i], net.b[i], net.m[i] = (address(arrays[layer + k]) for k in (".weight", ".bias", ".mul"))
    net.wo, net.so, net.bo = (address(arrays[k]) for k in ("head.weight", "head.scale", "head.bias"))
    net.arrays = arrays
    pack(net, "hw_detector_pack")
    return net



def trie(words: list[str]) -> Trie:
    """
        Prefix tree of `words` (letters of ALPHABET), nodes stored parent before
        child, node 0 being the root.
    """
    index = {"": 0}
    parent, letter = [0], [0]
    for prefix in sorted({w[:i] for w in words for i in range(1, len(w) + 1)}, key=lambda s: (len(s), s)):
        index[prefix] = len(parent)
        parent.append(index[prefix[:-1]])
        letter.append(ALPHABET.index(prefix[-1]) + 1)
    arrays = ((ctypes.c_int32 * len(parent))(*parent), (ctypes.c_int16 * len(letter))(*letter),
              (ctypes.c_int32 * len(words))(*(index[w] for w in words)))
    t = Trie(len(parent), len(words), *(ctypes.addressof(a) for a in arrays))
    t.arrays = arrays
    return t
