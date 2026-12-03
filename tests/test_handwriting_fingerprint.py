import itertools
import os
import random
import types

import pytest

np = pytest.importorskip("numpy")  # in the Raspi requirements only
if not isinstance(np, types.ModuleType):  # replaced by a mock in tests/base.py
    pytest.skip("numpy is not installed", allow_module_level=True)
from PIL import Image, ImageDraw, ImageFont

from seedsigner.helpers.handwriting import fingerprint, native
from seedsigner.helpers.handwriting.word_model import ALPHABET, NUM_CLASSES

try:
    native.load()
except native.LibraryNotBuilt:
    if os.environ.get("CI"):
        raise
    pytest.skip("C library not built (make -C src/seedsigner/helpers/handwriting/native)", allow_module_level=True)

FONT_PATH = os.path.join(os.path.dirname(__file__), "..", "src", "seedsigner", "resources", "fonts",
                         "OpenSans-Regular.ttf")



def ctc_probability(log_probs: np.ndarray, labels: list[int]) -> float:
    """ Reference CTC: probability of the label sequence `labels` (classes, no blank) over every alignment. """
    p = np.exp(log_probs.astype(np.float64))
    extended = [0]
    for label in labels:
        extended += [label, 0]
    alpha = np.zeros(len(extended))
    alpha[0] = p[0, 0]
    if len(extended) > 1:
        alpha[1] = p[extended[1], 0]
    for t in range(1, p.shape[1]):
        previous = alpha.copy()
        for s, label in enumerate(extended):
            total = previous[s] + (previous[s - 1] if s >= 1 else 0.0)
            if s >= 2 and label != 0 and label != extended[s - 2]:
                total += previous[s - 2]
            alpha[s] = total * p[label, t]
    return alpha[-1] + (alpha[-2] if len(extended) > 1 else 0.0)



def classes(text: str) -> list[int]:
    return [1 + ALPHABET.index(c) for c in text]



def random_log_probs(frames: int, active: str, seed: int) -> np.ndarray:
    """ Random frame outputs with most of the mass on the blank and the characters of `active`. """
    rng = np.random.default_rng(seed)
    z = np.full((NUM_CLASSES, frames), -60.0)
    rows = [0] + classes(active)
    z[rows] = rng.normal(0, 1.5, (len(rows), frames))
    z -= np.log(np.exp(z).sum(0, keepdims=True))
    return z.astype(np.float32)



def test_constrained_ctc_matches_the_reference():
    """ Without prefix, the probability of one string is the CTC probability of its digits; with prefixes, the sum
    of the CTC probabilities of each prefix followed by the digits (prefix "ga" before a first digit a: the two a
    need a blank between them). The probabilities of the digits match the forward pass restricted to each digit. """
    for seed, string in ((1, "1a2a3a4a"), (2, "aa1111aa"), (3, "a1a1a1a1")):
        lp = random_log_probs(14, "ag1234", seed)
        mask = fingerprint.string_masks([string])
        alone = float(np.exp(fingerprint.forward(lp, mask, prefixes=("",))[0]))
        assert alone == pytest.approx(ctc_probability(lp, classes(string)), rel=1e-6)
        both = float(np.exp(fingerprint.forward(lp, mask, prefixes=("", "ga", "g"))[0]))
        expected = sum(ctc_probability(lp, classes(p + string)) for p in ("", "ga", "g"))
        assert both == pytest.approx(expected, rel=1e-6)
        log_likelihood, digits = fingerprint.digit_posteriors(lp, prefixes=("", "ga"))
        total = fingerprint.forward(lp, np.ones((1, fingerprint.LENGTH, 16), bool), prefixes=("", "ga"))[0]
        assert log_likelihood == pytest.approx(total)
        j, c = 0, fingerprint.HEX.index("a")
        one = np.ones((1, fingerprint.LENGTH, 16), bool)
        one[0, j] = False
        one[0, j, c] = True
        restricted = fingerprint.forward(lp, one, prefixes=("", "ga"))[0]
        assert digits[j, c] == pytest.approx(np.exp(restricted - total), rel=1e-6)



def test_digit_probabilities_sum_to_one():
    """ The probabilities of each digit at each position, by the forward-backward pass, are those of the forward
    pass restricted to that digit, divided by the total over every string of 8 digits; they sum to 1. """
    lp = random_log_probs(30, "0123456789abcdefxp", 4)
    reading = fingerprint.FingerprintReading(lp)
    every = np.ones((1, fingerprint.LENGTH, 16), bool)
    single = np.repeat(every, fingerprint.LENGTH * 16, axis=0).reshape(fingerprint.LENGTH, 16, fingerprint.LENGTH, 16)
    for j in range(fingerprint.LENGTH):
        single[j, :, j, :] = np.eye(16, dtype=bool)
    scores = fingerprint.forward(lp, np.concatenate([every, single.reshape(-1, fingerprint.LENGTH, 16)]))
    assert reading.log_likelihood == pytest.approx(scores[0])
    assert np.allclose(reading.digits, np.exp(scores[1:].reshape(fingerprint.LENGTH, 16) - scores[0]), atol=1e-12)
    assert np.allclose(reading.digits.sum(1), 1.0)
    p = reading.probabilities([reading.text, "00000000"])
    assert 0 < p[1] < p[0] <= 1



def written_line(text: str) -> Image.Image:
    font = ImageFont.truetype(FONT_PATH, 46)
    image = Image.new("L", (60 + 30 * len(text), 90), 215)
    ImageDraw.Draw(image).text((30, 15), text, fill=35, font=font)
    return image



def test_fingerprint_line_told_from_words():
    """ A printed fingerprint, with or without prefix, reads as a fingerprint; words, numbered or not, do not,
    including a word made of hexadecimal letters after its number. """
    from seedsigner.helpers.handwriting import is_fingerprint, line_llr
    for text in ("22a2b678", "73C5DA0A", "fp 0f8e1d2c"):
        assert is_fingerprint(written_line(text)), (text, line_llr(written_line(text)))
    for text in ("abandon", "12. decade", "zoo", "3 face", "ACCESS"):
        assert not is_fingerprint(written_line(text)), (text, line_llr(written_line(text)))



def rendered_list(lines: list[str]) -> Image.Image:
    """ Photo of a list printed in capitals on a light sheet, one line per entry. """
    font = ImageFont.truetype(FONT_PATH, 46)
    image = Image.new("L", (1200, 1700), 90)
    draw = ImageDraw.Draw(image)
    draw.rectangle((150, 120, 1050, 1600), fill=225)
    for i, line in enumerate(lines):
        draw.text((260, 180 + i * 100), line.upper(), fill=35, font=font)
    return image



def test_fingerprint_line_left_out_of_a_list():
    """ 12 words and their fingerprint under them: the 13th line is left out of the words and kept as the
    fingerprint crop; the 12 words are read. Above the words, the same. (A fingerprint of digits only, as
    04643705, is read less surely by the second network and may be kept as a line.) """
    from embit import bip39
    from seedsigner.helpers.handwriting import detector, page, read_seed
    words = bip39.mnemonic_from_bytes(bytes(random.Random(5).getrandbits(8) for _ in range(16))).split()
    fp = fingerprint.seed_fingerprint(words)
    for lines in (words + [fp], [fp] + words):
        photo = rendered_list(lines)
        with pytest.raises(page.WordsNotFound):
            detector.find_words(photo)
        from seedsigner.helpers.handwriting import is_fingerprint
        layout = detector.find_words(photo, fingerprint=is_fingerprint)
        assert layout.count == 12 and layout.fingerprint is not None and layout.complete
        analysis = read_seed(photo).analyze()
        assert analysis.mnemonic == words and analysis.status == "valid"



def numbered_list(words: list[str], fp: str, where: str) -> Image.Image:
    """ Photo of a numbered list printed in capitals, its fingerprint unnumbered above, below or beside it. """
    font = ImageFont.truetype(FONT_PATH, 46)
    image = Image.new("L", (1500, 1800), 90)
    draw = ImageDraw.Draw(image)
    draw.rectangle((120, 100, 1400, 1700), fill=225)
    top = 300 if where == "above" else 180
    for i, w in enumerate(words):
        draw.text((260, top + i * 100), f"{i + 1}. {w.upper()}", fill=35, font=font)
    x, y = {"above": (260, 180), "below": (260, top + len(words) * 100 + 20), "beside": (900, top + 500)}[where]
    draw.text((x, y), fp.upper(), fill=35, font=font)
    return image



def test_fingerprint_of_a_numbered_list_is_checked():
    """ A list counted by its numbers: the unnumbered line of its fingerprint, above, below or beside the words,
    is tried as the fingerprint before being taken for a word left out, and verifies the seed. """
    from embit import bip39
    from seedsigner.helpers.handwriting import read_seed
    words = bip39.mnemonic_from_bytes(bytes(random.Random(5).getrandbits(8) for _ in range(16))).split()
    for where in ("above", "below", "beside"):
        reading = read_seed(numbered_list(words, fingerprint.seed_fingerprint(words), where))
        analysis = reading.analyze()
        assert reading.verified and reading.fingerprint.status == "verified", where
        assert analysis.mnemonic == words and not analysis.uncertain, where



def test_word_line_never_left_out():
    """ A 13th line that is a word stays a word: the list is not a seed. """
    from embit import bip39
    from seedsigner.helpers.handwriting import detector, is_fingerprint, page
    words = bip39.mnemonic_from_bytes(bytes(random.Random(8).getrandbits(8) for _ in range(16))).split()
    with pytest.raises(page.WordsNotFound):
        detector.find_words(rendered_list(words + ["decade"]), fingerprint=is_fingerprint)



def test_fingerprint_of_a_test_vector():
    """ BIP32 fingerprint of the BIP39 test mnemonic "abandon … about" alone. """
    assert fingerprint.seed_fingerprint(["abandon"] * 11 + ["about"]) == "73c5da0a"



def test_fingerprint_verifies_the_seed():
    """ The fingerprint written under the words is that of the seed read: the seed is verified, every word certain,
    and the check says so. """
    from embit import bip39
    from seedsigner.helpers.handwriting import read_seed
    words = bip39.mnemonic_from_bytes(bytes(random.Random(5).getrandbits(8) for _ in range(16))).split()
    reading = read_seed(rendered_list(words + [fingerprint.seed_fingerprint(words)]))
    analysis = reading.analyze()
    assert reading.verified and reading.fingerprint.status == "verified" and reading.fingerprint.checked == 1
    assert analysis.mnemonic == words and analysis.status == "valid" and not analysis.uncertain
    assert reading.fingerprint.matched == fingerprint.seed_fingerprint(words)



def test_fingerprint_of_another_seed_never_makes_it_wrong():
    """ A fingerprint that matches none of the seeds read (a misread word or digit) does not call the seed
    wrong: the words read are kept, every one of them to check. """
    from embit import bip39
    from seedsigner.helpers.handwriting import read_seed
    words = bip39.mnemonic_from_bytes(bytes(random.Random(5).getrandbits(8) for _ in range(16))).split()
    other = bip39.mnemonic_from_bytes(bytes(random.Random(6).getrandbits(8) for _ in range(16))).split()
    reading = read_seed(rendered_list(words + [fingerprint.seed_fingerprint(other)]))
    analysis = reading.analyze()
    assert not reading.verified and reading.fingerprint.status == "mismatch" and reading.fingerprint.checked >= 1
    assert analysis.mnemonic == words and analysis.status == "uncertain" and len(analysis.uncertain) == 12
    confirmed = reading.analyze({k: w for k, w in enumerate(words)})
    assert confirmed.status == "valid"



def test_chance_match_bound():
    """ The probabilities of all strings of 8 digits sum to 1: at most 1 / MIN_MATCH_PROBABILITY of them match; a
    wrong seed is verified by chance with a probability of at most 1e-6 per photo. """
    lp = random_log_probs(40, "0123456789abcdef", 9)
    reading = fingerprint.FingerprintReading(lp)
    assert np.allclose(reading.digits.sum(1), 1.0)
    assert 1 / (fingerprint.MIN_MATCH_PROBABILITY * 2 ** 32) < 3e-6
    # per photo: at most FINGERPRINT_CANDIDATES (seed, line) pairs are compared, over both searches
    # (test_two_searches_check_three_seeds_at_most)
    from seedsigner.helpers import handwriting
    assert handwriting.settings.FINGERPRINT_CANDIDATES / (fingerprint.MIN_MATCH_PROBABILITY * 2 ** 32) <= 1e-6



def test_shifted_probabilities_sum_to_one(monkeypatch):
    """ The probabilities of a fingerprint read with one digit missed, or one too many, sum to 1 over every string,
    and so does their mixture (the weights of the readings sum to 1); checked on strings of 3 digits, every one of
    them, the line read as exactly 3 digits being impossible (log-likelihood -inf). """
    monkeypatch.setattr(fingerprint, "LENGTH", 3)
    rng = np.random.default_rng(5)
    strings = ["".join(s) for s in itertools.product(fingerprint.HEX, repeat=3)]
    for finite in ((2,), (4,), (2, 4)):
        reading = fingerprint.FingerprintReading.__new__(fingerprint.FingerprintReading)
        reading.log_probs, reading.log_likelihood, reading.shifts = None, -np.inf, True
        reading.lengths = {n: (0.0 if n in finite else -np.inf, rng.dirichlet(np.ones(16) * 0.3, n)) for n in (2, 4)}
        assert sum(reading.probabilities(strings)) == pytest.approx(1.0)



def frames_of(text: str, repeat: int = 3) -> np.ndarray:
    """ Network outputs reading exactly `text`: each character over `repeat` frames, blanks between. """
    cols = []
    for c in text:
        cols += [1 + ALPHABET.index(c)] * repeat + [0]
    z = np.full((NUM_CLASSES, len(cols) + 2), -30.0)
    z[0, 0] = z[0, -1] = 0.0
    for t, k in enumerate(cols, 1):
        z[k, t] = 0.0
    z -= np.log(np.exp(z).sum(0, keepdims=True))
    return z.astype(np.float32)



def test_fingerprint_read_one_digit_short_or_long():
    """ A line read with its first digit missed, or with a digit too many, still gives its fingerprint a probability
    of at least 1e-3 (1 / 128 at most for a digit missed: 8 positions, 16 values), never a wrong one (the weights of the
    readings sum to 1: test_shifted_probabilities_sum_to_one). """
    for text in ("da096c9", "5da0966c9"):
        shifted = fingerprint.FingerprintReading(frames_of(text), shifts=True)
        right, wrong = shifted.probabilities(["5da096c9", "1b2c3d4e"])
        assert right >= 1e-3 and wrong < 1e-9
    # a line of 8 digits read right keeps nearly all its probability
    line = frames_of("5da096c9")
    assert fingerprint.FingerprintReading(line, shifts=True).probabilities(["5da096c9"])[0] > 0.9



def test_two_searches_check_three_seeds_at_most(monkeypatch):
    """ A fingerprint that matches no seed read leaves every word uncertain, so that the photo is searched a
    second time (words that may be crossed out left out): both searches together compare at most
    FINGERPRINT_CANDIDATES seeds with the fingerprint line, which bounds the chance match of a wrong seed per
    photo (FingerprintBudget). """
    from embit import bip39
    from seedsigner.helpers import handwriting
    words = bip39.mnemonic_from_bytes(bytes(random.Random(5).getrandbits(8) for _ in range(16))).split()
    other = bip39.mnemonic_from_bytes(bytes(random.Random(6).getrandbits(8) for _ in range(16))).split()
    compared, searches = [], []
    seed_fingerprint, find_words = fingerprint.seed_fingerprint, handwriting.detector.find_words
    monkeypatch.setattr(fingerprint, "seed_fingerprint", lambda seed: compared.append(seed) or seed_fingerprint(seed))
    monkeypatch.setattr(handwriting.detector, "find_words",
                        lambda *a, **k: searches.append(k.get("crossed")) or find_words(*a, **k))
    reading = handwriting.read_seed(rendered_list(words + [fingerprint.seed_fingerprint(other)]))
    assert not reading.verified and reading.fingerprint.status == "mismatch"
    if handwriting.detector.channels().reassigned:
        # the whole reading runs in C (native/hw_seed.c): neither detector.find_words nor seed_fingerprint is called;
        # the seeds compared are those the C reports
        assert 1 <= reading.fingerprint.checked <= handwriting.settings.FINGERPRINT_CANDIDATES
        return
    assert True in searches and False in searches
    assert 1 <= len(compared) <= handwriting.settings.FINGERPRINT_CANDIDATES



class _Check:
    """ Fingerprint check whose line matches the seeds of `matching` only. """
    def __init__(self, matching):
        self.matching, self.checked, self.match_probability, self.status = matching, 0, 0.0, None

    def probabilities(self, fingerprints):
        return [1.0 if fp in self.matching else 0.0 for fp in fingerprints]



def test_pending_candidates_most_probable_first(monkeypatch):
    """ The candidates left by two searches are compared the most probable first, within the budget left:
    a match beyond it is not taken. """
    from seedsigner.helpers import handwriting
    from seedsigner.helpers.handwriting import FingerprintBudget, PendingCheck, SeedReading, WordReading
    monkeypatch.setattr(fingerprint, "seed_fingerprint", lambda seed: seed[0])

    def pending(check, candidates):
        reading = SeedReading("list", [WordReading(None, [("abandon", 0.0)])])
        return PendingCheck(reading, check, [([w], [WordReading(None, [(w, 0.0)])], lp) for w, lp in candidates],
                            line=id(check))

    progress = handwriting.Progress(lambda f: None, 1.0)
    first, second = _Check({"c"}), _Check({"x"})
    budget = FingerprintBudget(2)
    budget.pending = [pending(first, [("b", -9.0), ("c", -8.0)]), pending(second, [("x", -1.0), ("y", -2.0)])]
    verified = handwriting.resolve_fingerprints(budget, progress)
    # x (-1) then y (-2) are the two most probable: c (-8) is not compared
    assert verified.verified and verified.words[0].candidates[0][0] == "x" and first.checked == 0
    assert budget.left == 0

    third = _Check({"c"})
    budget = FingerprintBudget(1)
    budget.pending = [pending(third, [("b", -9.0), ("c", -1.0)]), pending(_Check(set()), [("y", -2.0)])]
    verified = handwriting.resolve_fingerprints(budget, progress)
    assert verified.words[0].candidates[0][0] == "c" and third.checked == 1

    # a single search: its order is kept, whatever the probabilities
    budget = FingerprintBudget(1)
    budget.pending = [pending(_Check({"c"}), [("b", -9.0), ("c", -1.0)])]
    assert handwriting.resolve_fingerprints(budget, progress) is None
