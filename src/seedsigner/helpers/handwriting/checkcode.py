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
import math

import numpy as np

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

EXP = [0] * (2 * Q)
LOG = [0] * Q
_x = 1
for _i in range(Q - 1):
    EXP[_i] = _x
    LOG[_x] = _i
    _x <<= 1
    if _x & Q:
        _x ^= POLY
for _i in range(Q - 1, 2 * Q):
    EXP[_i] = EXP[_i - (Q - 1)]


def mul(a: int, b: int) -> int:
    return 0 if a == 0 or b == 0 else EXP[LOG[a] + LOG[b]]


def power(a: int, k: int) -> int:
    return 0 if a == 0 else EXP[(LOG[a] * k) % (Q - 1)]


def _div(a: int, b: int) -> int:
    return 0 if a == 0 else EXP[(LOG[a] - LOG[b]) % (Q - 1)]


def _generator(r: int) -> list[int]:
    g = [1]
    for j in range(1, r + 1):
        root = EXP[j]
        g = [a ^ mul(root, b) for a, b in zip(g + [0], [0] + g)]
    return g


def _message(indices: list[int]) -> list[int]:
    return [VERSION_TAG, len(indices)] + list(indices)


def parity(indices: list[int], r: int = PARITY) -> list[int]:
    """
        The r parity symbols of the word indices: remainder of m(x)·x^r by
        g(x) = (x - α)…(x - α^r).
    """
    g = _generator(r)
    rem = _message(indices) + [0] * r
    for i in range(len(rem) - r):
        c = rem[i]
        if c:
            for j in range(1, r + 1):
                rem[i + j] ^= mul(g[j], c)
    return rem[-r:]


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
    c = _message(indices) + list(symbols)
    out = []
    for j in range(1, len(symbols) + 1):
        a, s = EXP[j], 0
        for v in c:
            s = mul(s, a) ^ v
        out.append(s)
    return out


def agrees(words: list[str], code: str) -> bool:
    """
        True if `code` is exactly the check code of `words` (verification
        mode: nothing is corrected).
    """
    symbols, erased = from_letters(code)
    return not erased and not any(syndromes(indices_of(words), symbols))


def checksum_ok(indices: list[int]) -> bool:
    import hashlib
    n = len(indices)
    cs = n // 3
    v = 0
    for x in indices:
        v = v << 11 | x
    entropy = (v >> cs).to_bytes(n * 11 // 33 * 4, "big")
    return v & ((1 << cs) - 1) == hashlib.sha256(entropy).digest()[0] >> (8 - cs)


def _solve(rows, rhs):
    n = len(rhs)
    a = [list(row) + [v] for row, v in zip(rows, rhs)]
    for col in range(n):
        piv = next((i for i in range(col, n) if a[i][col]), None)
        if piv is None:
            return None
        a[col], a[piv] = a[piv], a[col]
        inv = _div(1, a[col][col])
        a[col] = [mul(x, inv) for x in a[col]]
        for i in range(n):
            if i != col and a[i][col]:
                f = a[i][col]
                a[i] = [x ^ mul(f, y) for x, y in zip(a[i], a[col])]
    return [a[i][n] for i in range(n)]


def decode(indices: list[int], symbols: list[int], erasures=(), parity_erasures=()):
    """
        Correction mode (suggestion only): the unique codeword that differs
        from the reading on the erased word positions `erasures`, the erased
        letter groups `parity_erasures`, and at most (2 - f) // 2 other
        symbols (f erasures), whose words are below 2048 and pass the BIP39
        checksum. Returns (indices, parity symbols, word positions changed),
        or None if there is none or more than one.
    """
    r = len(symbols)
    n = len(indices)
    N = 2 + n + r
    symbols = [0 if j in parity_erasures else v for j, v in enumerate(symbols)]
    s = syndromes(indices, symbols)
    erasures = sorted(set(erasures))
    f = len(erasures) + len(set(parity_erasures))
    if f > r:
        return None
    max_errors = (r - f) // 2
    erased_pos = [2 + k for k in erasures] + [2 + n + j for j in sorted(set(parity_erasures))]
    candidates = [()]
    if max_errors >= 1:
        free = [p for p in range(2, N) if p not in erased_pos]
        candidates += [(p,) for p in free]
    best = None
    for extra in candidates:
        pos = erased_pos + list(extra)
        if not pos:
            if not any(s) and checksum_ok(indices):
                return list(indices), list(symbols), []
            continue
        X = [EXP[N - 1 - p] for p in pos]
        k = len(pos)
        e = _solve([[power(x, j) for x in X] for j in range(1, k + 1)], s[:k])
        if e is None:
            continue
        if any(s[j - 1] != _sum_pow(X, e, j) for j in range(k + 1, r + 1)):
            continue
        if any(v == 0 for v, p in zip(e, pos) if p not in erased_pos):
            continue
        c = _message(indices) + list(symbols)
        for v, p in zip(e, pos):
            c[p] ^= v
        if any(x >= 2048 for x in c[2:2 + n]) or not checksum_ok(c[2:2 + n]):
            continue
        solution = (c[2:2 + n], c[2 + n:], sorted(p - 2 for p, v in zip(pos, e) if v and p < 2 + n))
        if best is not None:
            return None
        best = solution
        if extra == ():
            break
    return best


def _sum_pow(X, e, j):
    s = 0
    for x, v in zip(X, e):
        s ^= mul(v, power(x, j))
    return s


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
            (they sum to 1 over them).
        """
        from .fingerprint import forward
        if not codes or not np.isfinite(self.log_likelihood):
            return [0.0] * len(codes)
        scores = forward(self.log_probs, code_masks(codes), prefixes=CODE_PREFIXES, classes=CODE_CLASSES)
        return [float(np.exp(s - self.log_likelihood)) for s in scores]


    def top(self, k: int = 5) -> list[tuple[str, float]]:
        """
            The k most probable codes given the line and their probabilities
            (beam over the positions on the letter posteriors, then exact
            probabilities by the lattice).
        """
        beam = [("", 0.0)]
        for j in range(LENGTH):
            p = np.log(np.maximum(self.letters[j], 1e-30))
            beam = sorted(((t + ALPHABET[c], s + p[c]) for t, s in beam for c in range(16)), key=lambda x: -x[1])[:4 * k]
        codes = [t for t, _ in beam]
        probs = self.probabilities(codes)
        return sorted(zip(codes, probs), key=lambda x: -x[1])[:k]


    def margins(self, word_scores: np.ndarray) -> tuple[float, float]:
        """
            (word margin, fit) of the line read as a code: its log-likelihood
            minus that of its best BIP39 word, and minus that of the free
            reading of the reader (space merged into the blank).
        """
        from .decoder import merge_space
        free = float(merge_space(self.log_probs).max(0).sum())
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
