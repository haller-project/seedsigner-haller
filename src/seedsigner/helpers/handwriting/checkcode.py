"""
    Mnemonic check code: six capital letters computed from the words of a
    BIP39 mnemonic and written below the last word ("RGN KXR"), as specified
    by the draft "Mnemonic Check Code" (version 0.3.0). Experimental: not part
    of BIP39.

    Code: systematic Reed-Solomon code over GF(4096) on the word indices,
    preceded by two known symbols (a version tag and the number of words);
    two parity symbols of 12 bits, each written as 3 letters of 4 bits from
    ALPHABET. Minimum distance 3: one or two wrong words, or two swapped
    words, always change the code; one wrong symbol can be located and
    corrected, two erased ones reconstructed.

    Reading: the outputs of the reader on the line of the code are decoded
    by CTC constrained to an optional label (CODE_PREFIXES) and exactly 6
    letters of ALPHABET (the reader reads without case: the same letters in
    lowercase; a space between the two groups reads as blanks), with the
    lattice of the fingerprint (16 symbols too, fingerprint.Lattice). The
    probabilities of the 2^24 codes given the line sum to 1, so that at most
    one code reaches CODE_MATCH_PROBABILITY (0.5).

    Verification (`CodeCheck.verifies`): the code of a seed matches the line
    if its probability given the line is at least CODE_MATCH_PROBABILITY.
    Correction (`decode`): a suggestion only, never a verification.
"""
import ctypes
import math

import numpy as np

from . import native
from .native import ALPHABET as NETWORK_ALPHABET

M = 12
POLY = 0x1053                  # x^12 + x^6 + x^4 + x + 1, primitive
Q = 1 << M
VERSION_TAG = 0x5C1
PARITY = 2                     # parity symbols: 6 letters
LENGTH = 3 * PARITY
ALPHABET = "GHJKMNPQRSTUWXYZ"  # 16 capitals, no hexadecimal digit, no I, L, O, V
CODE_CLASSES = np.array([1 + NETWORK_ALPHABET.index(c) for c in ALPHABET.lower()])

# Probability of the code of a seed given the line, among the 2^24 codes,
# above which it matches: above 0.5, at most one code can match.
CODE_MATCH_PROBABILITY = 0.5

# Labels written before the code ("Code: RGN KXR", "Check code"), spaces and
# colons read as blanks; "" for a code written alone
CODE_PREFIXES = ("", "code", "checkcode", "check", "cc", "mcc")

# A line is read as a code if code_llr reaches CODE_LLR: its likelihood as a
# label and 6 letters exceeds by CODE_LLR that of its best BIP39 word, that of
# a fingerprint, and that of the free reading less CODE_OTHER_TEXT_PENALTY
# (set on the tuning pages).
CODE_LLR = 10.0
CODE_OTHER_TEXT_PENALTY = 25.0

def _ints(values) -> np.ndarray:
    return np.ascontiguousarray(list(values), np.int32)


def parity(indices: list[int], r: int = PARITY) -> list[int]:
    """
        The r parity symbols of the word indices: remainder of m(x)·x^r by
        g(x) = (x - α)…(x - α^r), in GF(2^12) of POLY; m: VERSION_TAG, the
        number of words, the word indices. By the handwriting library
        (hw_cc_parity).
    """
    idx, out = _ints(indices), np.empty(max(r, 1), np.int32)
    if native.load().hw_cc_parity(idx.ctypes.data, len(idx), r, out.ctypes.data):
        raise ValueError(f"parity of {len(idx)} words and {r} symbols")
    return out[:r].tolist()



def to_letters(symbols: list[int]) -> str:
    return "".join(ALPHABET[(s >> shift) & 15] for s in symbols for shift in (8, 4, 0))


def from_letters(code: str) -> tuple[list[int], list[int]]:
    """
        (parity symbols, indices of the groups of 3 letters that hold a
        character outside ALPHABET, read as erasures). Case and spaces are
        ignored. Raises ValueError unless the code has 6 letters.
    """
    code = "".join(code.split()).upper()
    if len(code) != LENGTH:
        raise ValueError("a check code has 6 letters")
    symbols, erased = [], []
    for g in range(PARITY):
        part = code[3 * g:3 * g + 3]
        if all(c in ALPHABET for c in part):
            v = [ALPHABET.index(c) for c in part]
            symbols.append(v[0] << 8 | v[1] << 4 | v[2])
        else:
            symbols.append(0)
            erased.append(g)
    return symbols, erased


def _wordlist() -> list[str]:
    from embit.wordlists.bip39 import WORDLIST
    return WORDLIST


def indices_of(words: list[str]) -> list[int]:
    wordlist = _wordlist()
    return [wordlist.index(w) for w in words]


def encode(words: list[str]) -> str:
    """
        The check code of `words` (6 capitals, without space).
    """
    return to_letters(parity(indices_of(words)))


def display(code: str) -> str:
    """
        The code as written: two groups of three letters ("RGN KXR").
    """
    code = "".join(code.split()).upper()
    return code[:3] + " " + code[3:]


def syndromes(indices: list[int], symbols: list[int]) -> list[int]:
    idx, sym, out = _ints(indices), _ints(symbols), np.empty(max(len(symbols), 1), np.int32)
    if native.load().hw_cc_syndromes(idx.ctypes.data, len(idx), sym.ctypes.data, len(sym), out.ctypes.data):
        raise ValueError(f"syndromes of {len(idx)} words and {len(sym)} symbols")
    return out[:len(symbols)].tolist()



def agrees(words: list[str], code: str) -> bool:
    """
        True if `code` is exactly the check code of `words` (verification
        mode: nothing is corrected).
    """
    symbols, erased = from_letters(code)
    return not erased and not any(syndromes(indices_of(words), symbols))


def checksum_ok(indices: list[int]) -> bool:
    """ BIP39 checksum of word indices (12 to 24 words, by 3), by the handwriting library. """
    idx = _ints(indices)
    ok = native.load().hw_bip39_checksum_ok(idx.ctypes.data, len(idx))
    if ok < 0:
        raise ValueError(f"a BIP39 checksum of {len(idx)} words")
    return bool(ok)



def decode(indices: list[int], symbols: list[int], erasures=(), parity_erasures=()):
    """
        Correction mode (suggestion only): the unique codeword that differs
        from the reading on the erased word positions `erasures`, the erased
        letter groups `parity_erasures`, and at most (2 - f) // 2 other
        symbols (f erasures), whose words are below 2048 and pass the BIP39
        checksum. Returns (indices, parity symbols, word positions changed),
        or None if there is none or more than one. By the handwriting library
        (hw_cc_decode).
    """
    idx, sym, er, pe = _ints(indices), _ints(symbols), _ints(erasures), _ints(parity_erasures)
    n, r = len(idx), len(sym)
    out_idx, out_sym, out_pos = np.empty(max(n, 1), np.int32), np.empty(max(r, 1), np.int32), np.empty(8, np.int32)
    npos = ctypes.c_int()
    found = native.load().hw_cc_decode(idx.ctypes.data, n, sym.ctypes.data, r, er.ctypes.data, len(er),
                                       pe.ctypes.data, len(pe), out_idx.ctypes.data, out_sym.ctypes.data,
                                       out_pos.ctypes.data, ctypes.byref(npos))
    if found < 0:
        raise ValueError(f"decode of {n} words and {r} symbols")
    if not found:
        return None
    return out_idx[:n].tolist(), out_sym[:r].tolist(), out_pos[:npos.value].tolist()



def suggest(words: list[str], code: str) -> tuple[list[str], list[int]] | None:
    """
        Correction of `words` by `code` (one wrong word, or a wrong letter
        group): (corrected words, positions changed), or None. A correction
        that changes only the code returns the words unchanged with no
        position. A suggestion, never a verification.
    """
    symbols, erased = from_letters(code)
    try:
        indices = indices_of(words)
    except ValueError:
        return None
    result = decode(indices, symbols, parity_erasures=erased)
    if result is None:
        return None
    wordlist = _wordlist()
    return [wordlist[i] for i in result[0]], result[2]



# ---------------------------------------------------------------- reading of the line

def letter_posteriors(log_probs: np.ndarray) -> tuple[float, np.ndarray]:
    """
        Log-likelihood of the line being an optional label (CODE_PREFIXES)
        and 6 letters of ALPHABET, and (6, 16) probability of each letter at
        each position given that reading.
    """
    from .fingerprint import digit_posteriors
    return digit_posteriors(log_probs, prefixes=CODE_PREFIXES, length=LENGTH, classes=CODE_CLASSES)


def code_masks(codes: list[str]) -> np.ndarray:
    masks = np.zeros((len(codes), LENGTH, 16), bool)
    for b, code in enumerate(codes):
        for j, c in enumerate("".join(code.split()).upper()):
            masks[b, j, ALPHABET.index(c)] = True
    return masks


class CodeReading:
    """
        Reading of a line as a check code by the reader: CTC constrained to an
        optional label (CODE_PREFIXES) and exactly 6 letters of ALPHABET, the
        space of the reader read as a blank (decoder.merge_space: between the
        two groups, after the label). The probabilities of the 2^24 codes
        given the line sum to 1.

        log_likelihood: of the line being a label and 6 letters (any of them)
        letters: (6, 16) probability of each letter at each position
        text: most probable letter at each position
    """
    def __init__(self, log_probs: np.ndarray):
        self.log_probs = log_probs
        self.log_likelihood, self.letters = letter_posteriors(log_probs)
        self.text = "".join(ALPHABET[i] for i in self.letters.argmax(1))


    def probabilities(self, codes: list[str]) -> list[float]:
        """
            Probability of each code given the line, among the 2^24 codes
            (they sum to 1 over them): exp of its log-likelihood under the
            reading (fingerprint.forward) less that of the line, by the
            handwriting library (hw_fp_mixture without shifts).
        """
        from .fingerprint import forward
        if not codes:
            return []
        finite = bool(np.isfinite(self.log_likelihood))
        scores = np.ascontiguousarray(forward(self.log_probs, code_masks(codes), prefixes=CODE_PREFIXES,
                                              classes=CODE_CLASSES) if finite else np.zeros(len(codes)), np.float64)
        out, none = np.empty(len(codes), np.float64), np.zeros(1, np.float64)
        native.load().hw_fp_mixture(scores.ctypes.data, len(codes), LENGTH, float(self.log_likelihood), False,
                                    none.ctypes.data, none.ctypes.data, none.ctypes.data, none.ctypes.data, 0.0, 0,
                                    out.ctypes.data)
        return out.tolist()


    def top(self, k: int = 5) -> list[tuple[str, float]]:
        """
            The k most probable codes given the line and their probabilities
            (beam of 4k codes over the positions on the letter posteriors, by
            the handwriting library (hw_cc_top_beam), then exact probabilities
            by the lattice).
        """
        letters = np.ascontiguousarray(self.letters, np.float64)
        width = 4 * k
        codes = np.empty((width, LENGTH), np.int32)
        work = np.empty(LENGTH * width * 16 * 32 + 64, np.uint8)
        count = native.load().hw_cc_top_beam(letters.ctypes.data, LENGTH, width, codes.ctypes.data,
                                             work.ctypes.data, work.nbytes)
        if count < 0:
            raise RuntimeError("hw_cc_top_beam failed")
        texts = ["".join(ALPHABET[i] for i in row) for row in codes[:count].tolist()]
        probs = self.probabilities(texts)
        return sorted(zip(texts, probs), key=lambda x: -x[1])[:k]


    def margins(self, word_scores: np.ndarray) -> tuple[float, float]:
        """
            (word margin, fit) of the line read as a code: its log-likelihood
            minus that of its best BIP39 word, and minus that of the free
            reading of the reader (space merged into the blank).
        """
        from .decoder import free_reading, merge_space
        free = free_reading(merge_space(self.log_probs))
        return self.log_likelihood - float(np.max(word_scores)), self.log_likelihood - free



class CodeCheck:
    """
        The line of the check code read by the reader, and its comparison with
        seeds.

        letters: (6, 16) probability of each letter at each position
        text: most probable code, as written ("RGN KXR")
        status: "match" (the code of the seed checked reaches
            CODE_MATCH_PROBABILITY), "mismatch", or None before a check
        match_probability: probability of the code of the seed checked
        crop: image of the line
    """
    def __init__(self, reading: CodeReading, crop=None):
        self.reading = reading
        self.crop = crop
        self.letters = reading.letters
        self.text = display(reading.text)
        self.status = None
        self.match_probability = 0.0
        self.checked = None
        self.suggestion = None
        self.corrected = False          # True once the code has corrected or chosen the seed


    def probabilities(self, codes: list[str]) -> list[float]:
        """ Probability of each code given the line (they sum to 1 over the 2^24 codes). """
        return self.reading.probabilities(codes)


    def text_probability(self) -> float:
        return self.probabilities([self.text])[0]


    def check(self, words: list[str]) -> bool:
        """
            Verification mode: True if the code of `words` reaches
            CODE_MATCH_PROBABILITY given the line. Sets status,
            match_probability and checked (the words compared).
        """
        try:
            code = encode(words)
        except ValueError:
            code = None
        self.match_probability = self.probabilities([code])[0] if code else 0.0
        self.checked = list(words)
        self.status = "match" if self.match_probability >= CODE_MATCH_PROBABILITY else "mismatch"
        return self.status == "match"


    def suggest(self, words: list[str]):
        """
            Correction of `words` by the most probable code read (see
            `suggest`); kept in `suggestion` and returned.
        """
        self.suggestion = suggest(words, self.text)
        return self.suggestion


def code_llr(reading: CodeReading, word_scores: np.ndarray, hex_log_likelihood: float) -> float:
    """
        Log-ratio of the likelihoods of the line read as a check code and read
        as anything else the line may be: its best BIP39 word (word margin),
        the free reading less OTHER_TEXT_PENALTY (fit), a fingerprint
        (`hex_log_likelihood`, fingerprint.margins); as line_roles.line_llr does
        for the fingerprint. A line is a code if it reaches CODE_LLR.
    """
    margin, fit = reading.margins(word_scores)
    return min(margin, fit + CODE_OTHER_TEXT_PENALTY, reading.log_likelihood - hex_log_likelihood)
