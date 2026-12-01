"""Check code below the words (helpers/handwriting/checkcode.py): reference vectors of the draft, properties on
random mnemonics, and reading of a line by the constrained lattice."""
import json
import os
import random

import numpy as np
import pytest

from seedsigner.helpers.handwriting import checkcode as cc
from seedsigner.helpers.handwriting.native import ALPHABET as NETWORK_ALPHABET, NUM_CLASSES

VECTORS = json.load(open(os.path.join(os.path.dirname(__file__), "handwriting_checkcode_vectors.json")))
WORDLIST = cc._wordlist()


def random_mnemonic(rng, n):
    while True:
        idx = [rng.randrange(2048) for _ in range(n)]
        if cc.checksum_ok(idx):
            return [WORDLIST[i] for i in idx]


@pytest.mark.parametrize("vector", VECTORS["vectors"], ids=lambda v: v["code_r2"])
def test_reference_codes(vector):
    assert cc.encode(vector["mnemonic"].split()) == vector["code_r2"]
    assert cc.agrees(vector["mnemonic"].split(), cc.display(vector["code_r2"]))


@pytest.mark.parametrize("case", VECTORS["cases"], ids=lambda c: c["label"])
def test_reference_cases(case):
    words = case["mnemonic"].split()
    code = case["code"].replace("?", "!")
    if case["mode"] == "verify":
        assert cc.agrees(words, code) == (case["result"] == "agree")
        return
    symbols, erased = cc.from_letters(code)
    result = cc.decode(cc.indices_of(words), symbols, erasures=[k - 1 for k in case["erasures"]], parity_erasures=erased)  # 1-based
    assert result is not None
    assert " ".join(WORDLIST[i] for i in result[0]) == case["result"]


def test_one_or_two_wrong_words_never_agree():
    rng = random.Random(1)
    for n in (12, 15, 18, 21, 24):
        for _ in range(30):
            words = random_mnemonic(rng, n)
            code = cc.encode(words)
            for wrong in (1, 2):
                other = list(words)
                for k in rng.sample(range(n), wrong):
                    other[k] = rng.choice([w for w in WORDLIST[:50] if w != words[k]])
                assert not cc.agrees(other, code)


def test_one_wrong_word_is_suggested():
    rng = random.Random(2)
    found = 0
    for _ in range(40):
        words = random_mnemonic(rng, 12)
        code = cc.encode(words)
        k = rng.randrange(12)
        other = list(words)
        other[k] = WORDLIST[(WORDLIST.index(words[k]) + 1 + rng.randrange(2046)) % 2048]
        suggestion = cc.suggest(other, code)
        if suggestion is not None:
            assert suggestion == (words, [k])
            found += 1
    assert found >= 30


def one_hot_frames(text: str, frames_per_char: int = 3, sure: float = 0.98) -> np.ndarray:
    """Network outputs (NUM_CLASSES, frames) that read `text` (letters and spaces) with confidence `sure`."""
    columns = []
    for c in text.lower():
        k = 0 if c == " " else 1 + NETWORK_ALPHABET.index(c)
        for _ in range(frames_per_char):
            p = np.full(NUM_CLASSES, (1 - sure) / (NUM_CLASSES - 1))
            p[k] = sure
            columns.append(p)
        p = np.full(NUM_CLASSES, (1 - sure) / (NUM_CLASSES - 1))
        p[0] = sure
        columns.append(p)
    return np.log(np.array(columns).T)


def test_reading_of_a_line():
    reading = cc.CodeReading(one_hot_frames("rgn kxr"))
    assert reading.text == "RGNKXR"
    check = cc.CodeCheck(reading)
    assert check.text == "RGN KXR"
    words = VECTORS["vectors"][0]["mnemonic"].split()
    assert check.check(words) and check.match_probability > 0.9
    other = list(words)
    other[3] = "zoo"
    assert not check.check(other)
    # the probabilities of a few codes, among the 2^24, sum to at most 1
    assert sum(reading.probabilities(["RGNKXR", "RGNKXY", "RGMKXR", "PGNKXR"])) <= 1.0 + 1e-9


def test_reading_of_an_uncertain_letter():
    log_probs = one_hot_frames("rgn kxr")
    # the 6th letter read as r or y equally (frames of the "r")
    r, y = 1 + NETWORK_ALPHABET.index("r"), 1 + NETWORK_ALPHABET.index("y")
    p = np.exp(log_probs)
    frames = [t for t in range(p.shape[1]) if p[r, t] > 0.5][-3:]
    for t in frames:
        p[r, t] = p[y, t] = 0.49
    reading = cc.CodeReading(np.log(p))
    a, b = reading.probabilities(["RGNKXR", "RGNKXY"])
    assert a < cc.CODE_MATCH_PROBABILITY and b < cc.CODE_MATCH_PROBABILITY and a + b > 0.8


def test_reading_after_a_label():
    # "Code: RGN KXR": the label is read by the lattice (CODE_PREFIXES), the colon and the spaces as blanks
    reading = cc.CodeReading(one_hot_frames("code rgn kxr"))
    assert reading.text == "RGNKXR"
    assert reading.probabilities(["RGNKXR"])[0] > 0.9
    assert reading.top(3)[0][0] == "RGNKXR"
