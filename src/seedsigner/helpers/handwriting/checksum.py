"""
    Choice of the seed among the possible readings of its words.

    The BIP39 checksum has only 4 bits for 12 words (8 for 24): a random
    combination of words passes it once in 16. It rules readings out, but only
    designates the right one when no other plausible combination passes it.
    The analysis therefore enumerates the plausible combinations and keeps the
    valid ones. Word scores are calibrated log-likelihoods (see
    handwriting.TEMPERATURES), so that the probability of a seed given the
    photo and the checksum can be estimated: its reading probability divided
    by that of all the valid seeds, enumerated or not. A position is uncertain
    when the probability of its word given the checksum is low; every word is
    uncertain when the seed is invalid or itself improbable.
"""
import ctypes
import hashlib
import math
import sys

import numpy as np
from embit import bip39

from . import native

# Readings of a word considered: probability at least MIN_ALTERNATIVE, at most
# MAX_READINGS per word; at most BEAM_WIDTH combinations are followed, and none
# less probable than the best one by a factor of MAX_LOG_RATIO. The share of the
# combinations left out counts as passing the checksum by chance. On the test
# photos, 512 combinations give the same results as 4096, ten times faster.
# Multitask reader: 8 readings of probability at least 0.001 per word, chosen
# on the tuning pages only (4 and 0.01 with the two networks of Haller-1, whose second reading caught the words left
# out of the beam).
MIN_ALTERNATIVE = 0.001
MAX_READINGS = 8
BEAM_WIDTH = 512
MAX_LOG_RATIO = math.log(1e6)

# A chosen word whose probability given the checksum is below MIN_CONFIDENT_WORD
# is uncertain. A seed less probable than MIN_SEED_PROBABILITY is not declared
# valid: if none of its words is uncertain, the least probable one becomes so.
# Below MIN_PLAUSIBLE_SEED, the seed is often a chance agreement of misread
# words with the checksum: every word not confirmed by the user is uncertain,
# as for an invalid seed. Chosen on simulated photos kept apart from the test
# photos: no wrong seed declared valid, as many right ones as possible.
MIN_CONFIDENT_WORD = 0.95
MIN_SEED_PROBABILITY = 0.5
MIN_PLAUSIBLE_SEED = 0.1

WORDS = tuple(bip39.WORDLIST)
WORD_INDEX = {w: i for i, w in enumerate(WORDS)}

# Python's sum() of floats is compensated (Neumaier) from 3.12: the C follows the sum of the running interpreter
COMPENSATED_SUM = sys.version_info >= (3, 12)



def checksum_ok(words: list[str]) -> bool:
    """
        True if the BIP39 checksum of `words` (12 to 24 English words) is valid.
    """
    checksum_bits = len(words) // 3
    value = 0
    for w in words:
        value = value << 11 | WORD_INDEX[w]
    entropy = (value >> checksum_bits).to_bytes(len(words) * 11 // 33 * 4, "big")
    return value & ((1 << checksum_bits) - 1) == hashlib.sha256(entropy).digest()[0] >> (8 - checksum_bits)



class Analysis:
    """
        Result of the analysis of the readings of a seed, computed by the
        handwriting library (hw_analysis_run, harness.c: the C is the
        reference; Python implementation in the history of the package, before
        the port).

        mnemonic: most probable valid seed, or the best reading of each word if
            no plausible combination is valid
        status: "valid", "uncertain" (valid seed with uncertain words) or "invalid"
        confidence: probability of the chosen seed given the readings and the
            checksum (0 if invalid)
        uncertain: {position: [other possible words]}

        Readings of a word followed: probability at least MIN_ALTERNATIVE, at
        most MAX_READINGS, the most probable first; the beam keeps at most
        BEAM_WIDTH combinations, none less probable than the best one by a
        factor of MAX_LOG_RATIO, and the share of the combinations left out
        counts as passing the checksum by chance (probability 2^-(words / 3)).
        A word is uncertain when it is not the best reading of its position or
        when its probability given the checksum (word_probability) is below
        MIN_CONFIDENT_WORD; every word is uncertain when no combination is valid
        or when the seed is less probable than MIN_PLAUSIBLE_SEED.
    """
    def __init__(self, readings: list[list[tuple[str, float]]], min_seed_probability: float = MIN_SEED_PROBABILITY,
                 doubtful=()):
        """
            readings: for each position, (word, score) pairs, scores being
            calibrated log-likelihoods; a single pair for a word confirmed by
            the user. 12 to 24 positions, by 3.
            min_seed_probability: minimum probability of a seed declared valid
            without uncertain word.
            doubtful: positions whose crop may miss part of the word; they are
            uncertain unless confirmed.
        """
        lib = native.load()
        n = len(readings)
        stride = max(len(r) for r in readings) if readings else 0
        # word ids: index in the BIP39 list, from 2048 for other words (never part of a valid seed)
        self._names, self._ids = WORDS, WORD_INDEX
        counts = np.array([len(r) for r in readings], np.int32)
        ids = np.zeros((n, max(stride, 1)), np.int32)
        scores = np.zeros((n, max(stride, 1)), np.float64)
        for k, r in enumerate(readings):
            for j, (w, s) in enumerate(r):
                if w not in self._ids:
                    if self._ids is WORD_INDEX:
                        self._names, self._ids = list(WORDS), dict(WORD_INDEX)
                    self._ids[w] = len(self._names)
                    self._names.append(w)
                ids[k, j] = self._ids[w]
                scores[k, j] = s
        settings = native.AnalysisSettings(MAX_READINGS, BEAM_WIDTH, COMPENSATED_SUM, MIN_ALTERNATIVE, MAX_LOG_RATIO,
                                           MIN_CONFIDENT_WORD, min_seed_probability, MIN_PLAUSIBLE_SEED)
        size = lib.hw_analysis_size(n, stride, MAX_READINGS, BEAM_WIDTH)
        self._state = np.zeros(-(-size // 8) if size else 1, np.float64)
        doubtful = np.array(list(doubtful), np.int32)
        a = native.address
        done = lib.hw_analysis_run(a(self._state), self._state.nbytes, n, stride, a(counts), a(ids), a(scores),
                                   ctypes.byref(settings), a(doubtful), len(doubtful))
        if done == -2:
            raise KeyError("a word followed by the beam is not a BIP39 word")
        if done:
            raise ValueError(f"invalid readings for a seed analysis: {n} positions")
        self._lib, self._n, self._stride = lib, n, stride
        mnemonic = np.empty(n, np.int32)
        confidence, marked = ctypes.c_double(), ctypes.c_int32()
        status = lib.hw_analysis_result(a(self._state), a(mnemonic), ctypes.byref(confidence), ctypes.byref(marked))
        self.status = ("invalid", "uncertain", "valid")[status]
        self.confidence = confidence.value
        self.mnemonic = [self._names[i] for i in mnemonic.tolist()]
        self.uncertain = {}
        position, others = ctypes.c_int32(), np.empty(8, np.int32)
        for i in range(marked.value):
            m = lib.hw_analysis_uncertain(a(self._state), i, ctypes.byref(position), a(others))
            self.uncertain[position.value] = [self._names[w] for w in others[:m].tolist()]
        self._readings = None


    @property
    def readings(self) -> list[dict[str, float]]:
        """
            {word: reading probability} of each position (softmax of its
            calibrated scores).
        """
        if self._readings is None:
            out = []
            ids, probs = np.empty(self._stride, np.int32), np.empty(self._stride, np.float64)
            for k in range(self._n):
                m = self._lib.hw_analysis_readings(native.address(self._state), k, native.address(ids),
                                                   native.address(probs))
                out.append({self._names[i]: p for i, p in zip(ids[:m].tolist(), probs[:m].tolist())})
            self._readings = out
        return self._readings


    def valid_seeds(self, n: int) -> list[list[str]]:
        """
            The n most probable valid seeds of the readings (chosen seed first).
        """
        return [words for _, words in self._valid(n)]


    def valid_seed_log_probabilities(self, n: int) -> list[float]:
        """
            Log-probability of each of the n seeds of valid_seeds(n), the
            product of the probabilities of its words as read (checksum left
            out): comparable between readings of the same photo.
        """
        return [log_p for log_p, _ in self._valid(n)]


    def _valid(self, n: int) -> list[tuple[float, list[str]]]:
        n = max(0, min(n, BEAM_WIDTH))
        log_p, ids = np.empty(max(n, 1), np.float64), np.empty((max(n, 1), self._n), np.int32)
        m = self._lib.hw_analysis_valid(native.address(self._state), n, native.address(log_p), native.address(ids))
        return [(lp, [self._names[i] for i in row]) for lp, row in zip(log_p[:m].tolist(), ids[:m].tolist())]


    def word_probability(self, k: int, word: str) -> float:
        """
            Probability that `word` is at position k, given the readings and the
            checksum (its reading probability if no plausible seed is valid).
        """
        return self._lib.hw_analysis_word_probability(native.address(self._state), k, self._ids.get(word, -1))


    def options(self, k: int, n: int = 3) -> list[tuple[str, float]]:
        """
            Words proposed for position k with their probability (see
            word_probability), most probable first: the chosen word and the
            most probable of its other readings of reading probability at least
            MIN_ALTERNATIVE; at most n.
        """
        size = len(self.readings[k]) + 1
        ids, q = np.empty(size, np.int32), np.empty(size, np.float64)
        m = self._lib.hw_analysis_options(native.address(self._state), k, n, native.address(ids), native.address(q))
        return [(self._names[i], p) for i, p in zip(ids[:m].tolist(), q[:m].tolist())]
