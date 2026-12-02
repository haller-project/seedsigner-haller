"""
    Dictionary decoding: CTC log-likelihood of every BIP39 word given the
    log-probabilities computed by the word recognizer, by the C library
    (native/handwriting.c).

    A prefix of blanks and digits is allowed before the word, so that a line
    number written before the word does not need to be removed; with the
    outputs of a multitask reader (native.MAX_CLASSES classes), spaces as well
    (the space between the number and the word), the word itself taking
    blanks only between its letters. The words share
    a prefix tree (12 491 nodes instead of 24 184 CTC states). States that fall
    more than `beam` below the best state of the previous frame are dropped,
    which only affects words far behind the best one.

    Each word of more than ABBREVIATION_LETTERS letters may also be written
    abbreviated to its first ABBREVIATION_LETTERS letters, as on many metal
    and card backups: the English BIP39 list is built so that these letters
    identify the word (the 2 048 forms are distinct, and no abbreviated form is
    another word). The abbreviated forms are nodes of the same prefix tree, so
    that they cost no state of the decoder. The score of such a word is the sum
    of the likelihoods of both forms, the abbreviated one weighted by
    exp(-penalty): an a priori odds, ABBREVIATION_PENALTY by default, high so
    that words written in full read as before; a list read as abbreviated gets
    a lower one (see handwriting.ABBREVIATED_PAGE_PENALTY).
"""
import ctypes

import numpy as np
from embit.bip39 import WORDLIST

from . import native

DEFAULT_BEAM = 30.0

# Outputs of a multitask reader: with SPACE_GRAMMAR, the space is allowed in the prefix of the word only (see above);
# without it, the space is merged into the blank (merge_space) before the decoder, as for the other readings.
SPACE_GRAMMAR = True

# Abbreviated forms (see above); ABBREVIATIONS False reads full words only.
ABBREVIATIONS = True
ABBREVIATION_LETTERS = 4
ABBREVIATION_PENALTY = 9.0



class Decoder:
    """
        `scores(log_probs)`: log-likelihood of every word of `words`, in order,
        written in full or abbreviated; `forms(log_probs)`: the same and the
        lead of the abbreviated form over the full one.
        Raises native.LibraryNotBuilt if the C library has not been built.
    """
    def __init__(self, words: list[str] = WORDLIST, beam: float = DEFAULT_BEAM):
        self.lib = native.load()
        self.words = list(words)
        self.beam = beam
        self.abbreviable = np.array([i for i, w in enumerate(self.words) if len(w) > ABBREVIATION_LETTERS], np.intp)
        abbreviated = [self.words[i][:ABBREVIATION_LETTERS] for i in self.abbreviable]
        self.trie = native.trie(self.words + abbreviated)
        self.work = np.zeros(self.lib.hw_decoder_work_size(ctypes.byref(self.trie)) // 4, np.float32)


    def raw(self, log_probs: np.ndarray, prefix_cost: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """
            log_probs: (NUM_CLASSES, frames) float32. Returns the log-likelihood
            of the full form of every word, and that of its abbreviated form
            (-inf for words that have none), both (len(words),) float32.
            `prefix_cost`: cost, per frame, of a digit or a space; a word has
            neither, so that only its prefix pays it (see
            handwriting.PREFIX_COST).
        """
        if not SPACE_GRAMMAR:
            log_probs = merge_space(log_probs)
        if prefix_cost:
            log_probs = np.array(log_probs, np.float32)
            log_probs[native.FIRST_DIGIT_CLASS:native.FIRST_DIGIT_CLASS + 10] -= prefix_cost
            if log_probs.shape[0] > native.NUM_CLASSES:
                log_probs[native.SPACE_CLASS] -= prefix_cost
        lp = np.ascontiguousarray(log_probs, np.float32)
        n = len(self.words)
        out = np.empty(n + len(self.abbreviable), np.float32)
        if lp.shape[0] == native.NUM_CLASSES:
            self.lib.hw_word_scores(ctypes.byref(self.trie), lp.ctypes.data, lp.shape[1], self.beam,
                                    self.work.ctypes.data, out.ctypes.data)
        else:
            self.lib.hw_word_scores_classes(ctypes.byref(self.trie), lp.ctypes.data, lp.shape[0], lp.shape[1],
                                            self.beam, self.work.ctypes.data, out.ctypes.data)
        short = np.full(n, -np.inf, np.float32)
        short[self.abbreviable] = out[n:]
        return out[:n].copy(), short


    def forms(self, log_probs: np.ndarray, penalty: float = None) -> tuple[np.ndarray, np.ndarray]:
        """
            log_probs: (NUM_CLASSES, frames) float32. Returns the scores of
            `scores` and, for every word, the log-likelihood of its abbreviated
            form, penalized, less that of its full form (-inf for words that
            have none, or when ABBREVIATIONS is False): positive when the word
            reads as abbreviated. Both (len(words),) float32. `penalty`:
            ABBREVIATION_PENALTY by default.
        """
        return combine_forms(*self.raw(log_probs), penalty)


    def scores(self, log_probs: np.ndarray) -> np.ndarray:
        """
            log_probs: (NUM_CLASSES, frames) float32. Returns (len(words),) float32;
            words dropped by the beam get about -1e30.
        """
        return self.forms(log_probs)[0]



def _float32(log_probs: np.ndarray) -> np.ndarray:
    """
        Contiguous float32 outputs of a reader: the reader gives float32, and
        the computations of the library are defined on it; outputs of another
        type (tests, tools) are rounded to float32 first.
    """
    return np.ascontiguousarray(log_probs, np.float32)



def merge_space(log_probs: np.ndarray) -> np.ndarray:
    """
        (NUM_CLASSES, frames) log-probabilities from the outputs of any reader:
        those of a multitask reader (MAX_CLASSES classes) with the space merged
        into the blank (log-sum of both, np.logaddexp in float32: a space is a
        frame with no character), the others unchanged. Computed by the
        handwriting library (native/harness.c, hw_merge_space).
    """
    if log_probs.shape[0] == native.NUM_CLASSES:
        return log_probs
    lp = _float32(log_probs)
    out = np.empty((native.NUM_CLASSES, lp.shape[1]), np.float32)
    native.load().hw_merge_space(lp.ctypes.data, lp.shape[0], lp.shape[1], out.ctypes.data)
    return out



def combine_forms(full: np.ndarray, short: np.ndarray, penalty: float = None) -> tuple[np.ndarray, np.ndarray]:
    """
        Scores and leads of Decoder.forms from the outputs of Decoder.raw, the
        abbreviated forms weighted by exp(-penalty) (ABBREVIATION_PENALTY by
        default): for each word with an abbreviated form, lead = short -
        penalty - full and score = logaddexp(full, short - penalty), in float32;
        leads -inf otherwise. Computed by the handwriting library
        (hw_combine_forms).
    """
    full, short = _float32(full), _float32(short)
    out, lead = np.empty(len(full), np.float32), np.empty(len(full), np.float32)
    native.load().hw_combine_forms(full.ctypes.data, short.ctypes.data, len(full),
                                   float(np.float32(ABBREVIATION_PENALTY if penalty is None else penalty)),
                                   int(bool(ABBREVIATIONS)), out.ctypes.data, lead.ctypes.data)
    return out, lead



def abbreviation_evidence(full: np.ndarray, short: np.ndarray) -> float:
    """
        Log-likelihood of the best abbreviated form less that of the best full
        word (outputs of Decoder.raw): positive when the word reads better as
        some abbreviation than as any word written in full.
    """
    return float(short.max() - full.max())



def number_probabilities(log_probs: np.ndarray, count: int) -> np.ndarray:
    """
        Probability that the digits read on an ink map (blank, letters and
        punctuation being ignored) are exactly those of each number 1 to
        `count` (array of `count` values): the sum over every frame alignment of
        the network outputs, log_probs (NUM_CLASSES, frames). The probabilities
        of all digit strings, the empty one included, sum to 1, so that a
        number is only probable if no other digits are. Numbers of one or two
        digits. Computed by the handwriting library (hw_number_probabilities):
        for each frame, the mass in or after the run of the first digit and of
        the second one, the digits read against the blank and letters.
    """
    if count <= 0:
        return np.zeros(max(count, 0))
    lp = _float32(log_probs)
    lib = native.load()
    work = np.empty(lib.hw_number_work_size(lp.shape[1], count) // 8 + 1, np.float64)
    out = np.empty(count, np.float64)
    lib.hw_number_probabilities(lp.ctypes.data, lp.shape[0], lp.shape[1], count, work.ctypes.data, out.ctypes.data)
    return out



def free_reading(log_probs: np.ndarray) -> float:
    """
        Log-likelihood of the free reading of reader outputs (classes,
        frames): the best class at each frame, summed (log_probs.max(0).sum(),
        in the type of the outputs). By the handwriting library for float32
        outputs (hw_free_reading), numpy for others (tests).
    """
    if log_probs.dtype != np.float32:
        return float(log_probs.max(0).sum())
    from .preprocess import NUMPY_2
    lp = np.ascontiguousarray(log_probs)
    work = np.empty(lp.shape[1] + 1, np.float32)
    return float(native.load().hw_free_reading(lp.ctypes.data, lp.shape[0], lp.shape[1], NUMPY_2, work.ctypes.data))
