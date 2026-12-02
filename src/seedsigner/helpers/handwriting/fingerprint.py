"""
    Master key fingerprint written with the seed: 8 hexadecimal digits, the
    first 4 bytes of the HASH160 of the BIP32 master public key of the
    words alone, as shown by wallets and SeedSigner. Many users write it under
    their words; it is not secret.

    Reading: the outputs of the word network on the line (see word_model.py)
    are decoded by CTC constrained to an optional prefix (PREFIXES) followed
    by exactly 8 hexadecimal digits. The sum over every string of 8 digits is
    the likelihood of the line being a fingerprint, compared with the
    likelihood of its best BIP39 word and with that of the free reading of
    the network (`margins`). A backward pass gives the probability of each
    digit at each position; the forward pass restricted to one string, the
    probability of that fingerprint.

    Check: the fingerprint of a candidate seed matches the line if its
    probability given the line, among all strings of 8 hexadecimal digits,
    is at least MIN_MATCH_PROBABILITY. These probabilities sum to 1, so at
    most 1 / MIN_MATCH_PROBABILITY strings reach it: the fingerprint of a
    wrong seed, uniform over 2^32 values, matches by chance with a
    probability of at most 1 / (MIN_MATCH_PROBABILITY * 2^32) whatever the
    calibration of the network. A digit missed or one too many in the
    reading (SHIFTS) is taken into account by a mixture of distributions over
    the same strings, which keeps that bound.
"""
import math

import numpy as np

from . import native
from .decoder import _float32, merge_space
from .native import ALPHABET

HEX = "0123456789abcdef"
LENGTH = 8
HEX_CLASSES = np.array([1 + ALPHABET.index(c) for c in HEX])
# Words written before the digits ("FP: 22a2b678"); the colon and spaces are
# not in the alphabet of the network and read as blanks
PREFIXES = ("", "fp", "xfp", "mfp", "fingerprint")
# Labels written on a line of their own near the words or the fingerprint
# ("Fingerprint", "XFP", "Seed words", "12 words"...), spaces and colons left
# out; none is a BIP39 word (see label_margins)
LABELS = ("fingerprint", "masterfingerprint", "masterfp", "fp", "xfp", "mfp", "seedwords", "words", "12words",
          "24words", "seedphrase", "mnemonic", "recoveryphrase")

# Probability of a fingerprint given the line, among all strings of 8
# hexadecimal digits, above which it matches. Chance match of a wrong seed:
# at most 1 / (MIN_MATCH_PROBABILITY * 2^32) = 3.3e-7 per seed checked, and
# at most FINGERPRINT_CANDIDATES (3, see __init__.py) times that, 1.0e-6,
# per photo: at most 3 (seed, line) pairs are compared over the whole reading
# of a photo, its two searches included (FingerprintBudget in __init__.py).
# A pair is counted once per line read, so that the bound holds whichever
# lines the searches read. Chosen on 21/11/2026 as the lowest threshold whose bound per
# photo is at most 1e-6, for the number of candidates that verified the most
# right seeds on the tuning pages (simulated lists with a fingerprint kept
# apart from the tests, and the development half of the real photos);
#
MIN_MATCH_PROBABILITY = 7e-4

# A digit missed or one too many in the reading of the line (a digit taken
# for a line number and left out of the crop, two strokes read as two
# digits): with SHIFTS, the probability of a fingerprint is a mixture of the
# line read as LENGTH digits and as LENGTH - 1 or LENGTH + 1 digits, each
# shift with prior SHIFT_PRIOR (see FingerprintReading.probabilities)
SHIFTS = True
SHIFT_PRIOR = 0.05

# The lattice runs in the handwriting library (native.hw_fp_lattice, hw_fp_forward, hw_digit_posteriors), the reference
# of the harness since 02/12/2026; its numpy steps were removed (git history). NATIVE_LATTICE is
# kept for the bench tools that set it; it has no effect.
NATIVE_LATTICE = True



class Lattice:
    """
        CTC states of a line read as one of `prefixes` (fixed letters)
        followed by `length` hexadecimal digits, for every prefix at once and a
        batch of digit masks; probabilities rescaled at every frame
        (`log_scale`). Its tables (labels, valid, differs, last,
        same_as_last, classes) are those of the lattice run by the handwriting
        library (lattice_tables); the frames themselves run there.
    """
    def __init__(self, prefixes: tuple[str, ...], batch: int, length: int = LENGTH, classes: np.ndarray = None):
        # classes: network class of each of the 16 symbols (HEX_CLASSES; checkcode.CODE_CLASSES for the check code)
        self.classes = HEX_CLASSES if classes is None else classes
        count, longest = len(prefixes), max(1, max(len(p) for p in prefixes))
        self.labels = np.zeros((count, longest), int)
        self.valid = np.zeros((count, longest))            # positions holding a letter of the prefix
        self.differs = np.zeros((count, longest))          # letter i differs from letter i - 1
        self.last = np.full(count, -1)                     # index of the last letter, -1 for no prefix
        for k, prefix in enumerate(prefixes):
            for i, c in enumerate(prefix):
                self.labels[k, i] = 1 + ALPHABET.index(c)
                self.valid[k, i] = 1.0
                self.differs[k, i] = float(i > 0 and c != prefix[i - 1])
            self.last[k] = len(prefix) - 1
        rows = np.arange(count)
        last = np.maximum(self.last, 0)
        self.no_prefix = (self.last < 0)[:, None]
        # a first digit equal to the last letter of the prefix needs a blank between them
        self.same_as_last = (self.classes[None, :] == self.labels[rows, last][:, None]) & ~self.no_prefix
        self._rows, self._last = rows, last
        self.start = np.ones(count)                        # blanks only so far
        self.q_on = np.zeros((count, longest))             # in prefix letter i
        self.q_off = np.zeros((count, longest))            # in a blank after prefix letter i
        self.h_on = np.zeros((count, batch, length, 16))   # in digit j, by digit value
        self.h_off = np.zeros((count, batch, length, 16))  # in a blank after digit j
        self.log_scale = 0.0



def forward(log_probs: np.ndarray, allowed: np.ndarray, prefixes=PREFIXES, classes: np.ndarray = None) -> np.ndarray:
    """
        Log-likelihood, for each mask of `allowed` (B, length, 16) booleans,
        that the line reads as one of `prefixes` followed by `length`
        hexadecimal digits, digit j being one allowed by mask[j].
        log_probs: (NUM_CLASSES, frames) network outputs (float32). Returns
        (B,). The lattice (Lattice) run over every frame, then its total, by
        the handwriting library (native/harness.c, hw_fp_forward).
    """
    if not allowed.shape[0]:
        return np.zeros(0)
    labels, valid, differs, last, same, hexes = lattice_tables(prefixes, allowed.shape[1],
                                                               HEX_CLASSES if classes is None else classes)
    lp = _float32(log_probs)
    mask = np.ascontiguousarray(allowed, np.float64)
    batch, length = mask.shape[0], mask.shape[1]
    count, longest = labels.shape
    lib = native.load()
    work = np.empty(lib.hw_fp_forward_work_size(lp.shape[1], batch, length, count, longest) // 8 + 1, np.float64)
    out = np.empty(batch, np.float64)
    address = native.address
    lib.hw_fp_forward(lp.ctypes.data, lp.shape[0], lp.shape[1], address(mask), batch, length, count, longest,
                      address(labels), address(valid), address(differs), address(last), address(same),
                      address(hexes), work.ctypes.data, out.ctypes.data)
    return out



_tables = {}


def lattice_tables(prefixes: tuple, length: int, classes: np.ndarray) -> tuple:
    """
        Tables of Lattice(prefixes, 1, length, classes) for the handwriting
        library (labels, valid, differs, last, same_as_last, classes), built
        once.
    """
    key = (tuple(prefixes), length, tuple(int(c) for c in classes))
    if key not in _tables:
        lattice = Lattice(tuple(prefixes), 1, length, classes)
        _tables[key] = (np.ascontiguousarray(lattice.labels, np.int32), np.ascontiguousarray(lattice.valid, np.float64),
                        np.ascontiguousarray(lattice.differs, np.float64), np.ascontiguousarray(lattice.last, np.int32),
                        np.ascontiguousarray(lattice.same_as_last, np.uint8),
                        np.ascontiguousarray(lattice.classes, np.int32))
    return _tables[key]



def digit_posteriors(log_probs: np.ndarray, prefixes=PREFIXES, length: int = LENGTH,
                     classes: np.ndarray = None) -> tuple[float, np.ndarray]:
    """
        Log-likelihood of the line being one of `prefixes` and `length`
        hexadecimal digits, and (length, 16) probability of each digit value at each
        position given that reading. Forward pass keeping the mass entering
        each digit state at each frame; backward pass giving the probability
        of completing the string from that state; their product summed over
        the frames is the probability of the digit (each string enters each
        of its digits once). The space of a multitask reader is read as a
        blank (decoder.merge_space): before, between and after the digits.
        Computed by the handwriting library (hw_digit_posteriors); the
        line without a fingerprint reading (log-likelihood -inf) gets uniform
        digits.
    """
    classes = HEX_CLASSES if classes is None else classes
    labels, valid, differs, last, same, hexes = lattice_tables(prefixes, length, classes)
    lp = _float32(log_probs)
    frames = lp.shape[1]
    count, longest = labels.shape
    lib = native.load()
    work = np.empty(lib.hw_digit_posteriors_work_size(frames, length, count, longest) // 8 + 1, np.float64)
    log_likelihood = np.empty(1, np.float64)
    posterior = np.empty((length, 16), np.float64)
    address = native.address
    lib.hw_digit_posteriors(lp.ctypes.data, lp.shape[0], frames, length, count, longest, address(labels),
                            address(valid), address(differs), address(last), address(same), address(hexes),
                            work.ctypes.data, log_likelihood.ctypes.data, posterior.ctypes.data)
    return float(log_likelihood[0]), posterior



def string_masks(strings: list[str]) -> np.ndarray:
    """
        (len(strings), LENGTH, 16) masks allowing exactly each string.
    """
    masks = np.zeros((len(strings), LENGTH, 16), bool)
    for b, s in enumerate(strings):
        for j, c in enumerate(s.lower()):
            masks[b, j, HEX.index(c)] = True
    return masks



class FingerprintReading:
    """
        Reading of a line as a fingerprint.

        log_likelihood: log-likelihood of the line being an optional prefix and
            8 hexadecimal digits (any of them)
        digits: (LENGTH, 16) probability of each digit value at each position
        text: most probable digit at each position
        lengths: {length: (log-likelihood, (length, 16) digit probabilities)}
            of the line read as LENGTH - 1 and LENGTH + 1 digits (a digit
            missed or one too many, see shifted_probabilities)
        probabilities(fps): probability of each fingerprint (8 hexadecimal
            digits) given the line, among all strings of 8 digits
    """
    def __init__(self, log_probs: np.ndarray, shifts: bool = None):
        self.log_probs = log_probs
        self.log_likelihood, self.digits = digit_posteriors(log_probs)
        self.text = "".join(HEX[i] for i in self.digits.argmax(1))
        self.shifts = SHIFTS if shifts is None else shifts
        self.lengths = {}
        if self.shifts:
            for n in (LENGTH - 1, LENGTH + 1):
                self.lengths[n] = digit_posteriors(log_probs, length=n)


    def exact_probabilities(self, fingerprints: list[str]) -> list[float]:
        """
            Probability of each fingerprint given the line read as exactly
            LENGTH digits.
        """
        if not fingerprints or not np.isfinite(self.log_likelihood):
            return [0.0] * len(fingerprints)
        scores = forward(self.log_probs, string_masks(fingerprints))
        return [float(np.exp(s - self.log_likelihood)) for s in scores]


    def shift_weights(self) -> dict[int, float]:
        """
            Weight of each number of digits read (LENGTH, LENGTH - 1, LENGTH +
            1): its prior (SHIFT_PRIOR for each shift) times the likelihood of
            the line read with that number of digits, normalized. They depend
            on the line only, never on the fingerprint checked.
        """
        logs = {LENGTH: math.log(1 - 2 * SHIFT_PRIOR) + self.log_likelihood}
        for n, (log_likelihood, _) in self.lengths.items():
            logs[n] = math.log(SHIFT_PRIOR) + log_likelihood
        finite = [v for v in logs.values() if np.isfinite(v)]
        if not finite:
            return {n: 0.0 for n in logs}
        top = max(finite)
        weights = {n: math.exp(v - top) if np.isfinite(v) else 0.0 for n, v in logs.items()}
        total = sum(weights.values())
        return {n: w / total for n, w in weights.items()}


    def shifted_probabilities(self, fingerprints: list[str]) -> dict[int, list[float]]:
        """
            {LENGTH - 1: P, LENGTH + 1: P}: probability of each fingerprint
            given the line read with one digit missed (any position, the
            missed digit any of 16), or with one digit too many (any position,
            any digit), from the product of the probabilities of the digits at
            each position of that reading. Each is a distribution over the
            strings of LENGTH digits (it sums to 1 over them).
        """
        out = {}
        for n, (log_likelihood, digits) in self.lengths.items():
            values = []
            for fp in fingerprints:
                d = [HEX.index(c) for c in fp.lower()]
                if not np.isfinite(log_likelihood):
                    values.append(0.0)
                elif n < LENGTH:
                    # digit i missed: the line holds fp without it
                    values.append(sum(np.prod([digits[j, x] for j, x in enumerate(d[:i] + d[i + 1:])])
                                      for i in range(LENGTH)) / (LENGTH * 16))
                else:
                    # a digit too many before position i (any value)
                    values.append(sum(np.prod([digits[j, x] for j, x in enumerate(d[:i])])
                                      * np.prod([digits[j + 1, x] for j, x in enumerate(d[i:], i)])
                                      for i in range(LENGTH + 1)) / (LENGTH + 1))
            out[n] = values
        return out


    def probabilities(self, fingerprints: list[str]) -> list[float]:
        """
            Probability of each fingerprint given the line: read as exactly
            LENGTH digits, or with SHIFTS as a mixture of that and of the line
            read with one digit missed or one too many (shift_weights,
            shifted_probabilities). Each part sums to 1 over the strings of
            LENGTH digits and the weights do not depend on the string, so the
            mixture does too: the bound of MIN_MATCH_PROBABILITY holds.
        """
        exact = self.exact_probabilities(fingerprints)
        if not self.shifts:
            return exact
        weights = self.shift_weights()
        shifted = self.shifted_probabilities(fingerprints)
        return [weights[LENGTH] * p + sum(weights[n] * shifted[n][i] for n in shifted)
                for i, p in enumerate(exact)]



def margins(log_probs: np.ndarray, word_scores: np.ndarray) -> tuple[float, float]:
    """
        (word margin, fit) of the line read as a fingerprint:
        * word margin: its log-likelihood minus that of its best BIP39 word
          (word_scores: Decoder.scores of the same outputs);
        * fit: its log-likelihood minus that of the best path of the network
          with no constraint (most probable class at every frame), a lower
          bound of the probability of the network's own reading. Near 0 or
          above when the line is read as 8 digits; far below for two words
          written on one line, which no single word explains either.
    """
    every = np.ones((1, LENGTH, 16), bool)
    hexadecimal = float(forward(log_probs, every)[0])
    free = float(merge_space(log_probs).max(0).sum())
    return hexadecimal - float(np.max(word_scores)), hexadecimal - free



def text_log_likelihood(log_probs: np.ndarray, text: str) -> float:
    """
        log P(text | frames) by the CTC forward algorithm (blank = class 0),
        `text` made of characters of ALPHABET; log_probs: (NUM_CLASSES,
        frames) network outputs (float32), the space merged into the blank.
        Computed in float64 by the handwriting library
        (hw_text_log_likelihood), with numpy's logaddexp.
    """
    lp = np.ascontiguousarray(merge_space(_float32(log_probs)))
    if not lp.shape[1] or not text:
        raise IndexError("text_log_likelihood of an empty text or of a line without frames")
    labels = np.array([1 + ALPHABET.index(c) for c in text], np.int32)
    work = np.empty(2 * (2 * len(labels) + 1), np.float64)
    return float(native.load().hw_text_log_likelihood(lp.ctypes.data, lp.shape[1], labels.ctypes.data, len(labels),
                                                      work.ctypes.data))



def label_margins(log_probs: np.ndarray, word_scores: np.ndarray) -> tuple[float, float, float]:
    """
        (label margin, label fit, word fit) of a line:
        * label margin: log-likelihood of its best label (LABELS) minus that of
          its best BIP39 word;
        * label fit: that of its best label minus that of the free reading
          of the network (as in margins);
        * word fit: that of its best BIP39 word minus that of the free reading.
    """
    label = max(text_log_likelihood(log_probs, text) for text in LABELS)
    free = float(merge_space(log_probs).max(0).sum())
    word = float(np.max(word_scores))
    return label - word, label - free, word - free



def seed_fingerprint(words: list[str]) -> str:
    """
        Fingerprint of the BIP32 master key of the seed `words` alone (BIP39),
        as 8 hexadecimal digits.
    """
    from embit import bip32, bip39
    root = bip32.HDKey.from_seed(bip39.mnemonic_to_seed(" ".join(words)))
    return root.my_fingerprint.hex()




class FingerprintCheck:
    """
        Fingerprint line read by both networks, and its check against the
        seeds of the reading.

        digits: (LENGTH, 16) mean probability of each digit value at each position
        text: most probable digit at each position
        status: "verified" (the fingerprint of a candidate seed matches),
            "mismatch" (none of the `checked` candidate seeds matches) or None
            before the check
        checked: number of candidate seeds whose fingerprint was computed
        match_probability: probability of the matching fingerprint, or of the
            best one checked
        matched: the fingerprint of the seed that matches, as computed (the
            one to show), or None
        rank: index of that seed among the candidates, or None
    """
    def __init__(self, readings: list[FingerprintReading]):
        self.readings = readings
        self.digits = np.mean([r.digits for r in readings], axis=0)
        self.text = "".join(HEX[i] for i in self.digits.argmax(1))
        self.status = None
        self.checked = 0
        self.match_probability = 0.0
        self.matched = None
        self.rank = None


    def probabilities(self, fingerprints: list[str]) -> list[float]:
        """
            Mean over the networks of the probability of each fingerprint given
            the line: these also sum to 1 over the strings of 8 digits, so that
            the bound of MIN_MATCH_PROBABILITY holds.
        """
        per_network = [r.probabilities(fingerprints) for r in self.readings]
        return [float(np.mean(p)) for p in zip(*per_network)]


    def digit_probabilities(self) -> list[float]:
        """
            Probability of the digit of `text` at each position.
        """
        return [float(self.digits[j].max()) for j in range(LENGTH)]
