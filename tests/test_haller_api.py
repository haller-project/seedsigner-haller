"""
    The public API of the engine, seedsigner.helpers.haller, as a view uses it: read a
    photo, follow its progress, review the words (choices, confirm), the fingerprint of the host. The pages are drawn
    here (capital letters, 12 numbered words), without then with the fingerprint line.
"""
import ast
import os

import pytest
from PIL import Image, ImageDraw, ImageFont

from seedsigner.helpers import haller

WORDS = ("busy", "impose", "fantasy", "replace", "pole", "series", "detect", "shield", "detail", "food", "olympic",
         "vault")   # a valid seed (checksum), fingerprint 4f5b5534
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "seedsigner")


def page(fingerprint: str = None, words: tuple = WORDS, numbers: int = 0) -> Image.Image:
    """ The numbered `words` (and `numbers` more numbers written alone), then the fingerprint line, if any. """
    im = Image.new("L", (480, 700), 235)
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=26)
    for i, w in enumerate(words + ("",) * numbers):
        d.text((40, 30 + 48 * i), f"{i + 1}. {w.upper()}", fill=30, font=font)
    if fingerprint:
        d.text((40, 30 + 48 * 12 + 10), f"FP: {fingerprint.upper()}", fill=30, font=font)
    return im


@pytest.fixture(scope="module")
def reading():
    return haller.read(page())


def test_read_a_page(reading):
    assert reading.status in (haller.Status.LOW, haller.Status.MEDIUM, haller.Status.HIGH)
    assert reading.words == WORDS
    assert reading.checksum_valid
    assert reading.fingerprint is haller.LineState.ABSENT and reading.fingerprint_text is None
    assert len(reading.images) == len(WORDS) and all(i.mode == "L" for i in reading.images)
    assert sorted(reading.review_order) == list(range(len(WORDS)))
    assert not reading.review_optional   # never without a fingerprint that matches


def test_no_word_is_shown_by_repr(reading):
    assert not any(w in repr(reading) for w in WORDS)


def test_confidence_is_the_status_without_verification(reading):
    assert reading.confidence in (haller.Status.LOW, haller.Status.MEDIUM, haller.Status.HIGH)
    if not reading.verified:
        assert reading.confidence is reading.status


def test_review_of_a_word(reading):
    choices = reading.choices(0)
    assert choices and choices[0][0] == WORDS[0]
    assert all(0.0 <= p <= 1.0 for _, p in choices)
    assert [p for _, p in choices] == sorted((p for _, p in choices), reverse=True)
    confirmed = reading.confirm(0, WORDS[0])
    assert confirmed.confirmed == frozenset({0}) and confirmed.words == reading.words
    assert 0 not in confirmed.doubtful
    assert reading.confirmed == frozenset()   # a Reading is immutable


def test_a_correction_changes_the_seed(reading):
    corrected = reading.confirm(1, "zoo")
    assert corrected.words[1] == "zoo"
    assert corrected.status is not haller.Status.VERIFIED
    with pytest.raises(haller.HallerError):
        reading.confirm(1, "notaword")


def test_progress_events():
    events = []
    reading = haller.read(page(), on_progress=events.append)
    fractions = [e.fraction for e in events]
    assert fractions and all(a <= b for a, b in zip(fractions, fractions[1:])) and fractions[-1] == 1.0
    assert events[0].attempt == 1 and events[0].attempt_kind == "first"
    documents = [e.document for e in events if e.document is not None]
    assert documents and documents[-1].count == len(reading.words)
    assert {e.word for e in events if e.word is not None} == set(range(len(reading.words)))


def test_a_photo_without_words_is_not_an_error():
    reading = haller.read(Image.new("L", (480, 640), 235))
    assert reading.status is haller.Status.NOT_FOUND
    assert reading.failure is haller.Failure.NO_WORDS
    assert reading.words == () and reading.confidence is None


def test_fingerprint_of_the_host():
    # BIP39 test vector "abandon ... about": master fingerprint 73c5da0a (BIP32 of the seed without passphrase)
    assert haller.fingerprint_of("abandon " * 11 + "about").hex() == "73c5da0a"
    assert haller.fingerprint_of(" ".join(WORDS)).hex() == "4f5b5534"


def test_a_page_verified_by_its_fingerprint():
    reading = haller.read(page("4f5b5534"))
    assert reading.words == WORDS
    assert reading.fingerprint is haller.LineState.MATCH and reading.fingerprint_text == "4f5b5534"
    assert reading.status is haller.Status.VERIFIED and reading.caveat is None
    # a word corrected to another one takes the verification away, never gives it
    assert reading.confirm(3, "zoo").status is not haller.Status.VERIFIED
    assert reading.confirm(3, WORDS[3]).status is haller.Status.VERIFIED


def test_a_failing_host_fails_the_reading_cleanly(monkeypatch):
    def broken(mnemonic):
        raise RuntimeError("no cryptography")
    monkeypatch.setattr(haller, "fingerprint_of", broken)
    with pytest.raises(haller.HallerError):
        haller.read(page("4f5b5534"))


def test_the_memory_of_a_reading_is_wiped_after_it():
    """ read wipes what it wrote in its block in the background; settle returns once done, and the block holds zeros
    only (every use before wiped its own writes as well). """
    reading = haller.read(page("4f5b5534"))
    assert reading.verified
    haller.settle()
    engine = haller._get()
    assert not engine.lock.locked()
    block = engine._reading[0]
    assert block[:].count(0) == len(block)
    assert haller.read(page()).words == WORDS   # the next reading waits for the wipe, then reads as before


@pytest.mark.parametrize("numbers, words", [(0, WORDS[:11]), (1, WORDS[:11]), (0, WORDS)],
                         ids=["11-words", "blank-12th-line", "12th-word-written"])
def test_the_first_words_of_a_seed(numbers, words):
    """ read(words=11): the first 11 words of a 12-word seed, as for the calculation of its last word. The page may
    hold the 12th line blank, or the 12th word, which is left out; its fingerprint line is not read. Never a seed:
    no checksum, no fingerprint, never verified, the review never optional. """
    reading = haller.read(page("4f5b5534" if len(words) == 12 else None, words, numbers), words=11)
    assert reading.words == WORDS[:11]
    assert reading.status in (haller.Status.LOW, haller.Status.MEDIUM, haller.Status.HIGH)
    assert not reading.checksum_valid and not reading.verified and not reading.review_optional
    assert reading.fingerprint is haller.LineState.ABSENT and reading.check_code is haller.LineState.ABSENT
    assert reading.fingerprint_text is None and reading.suggestions == {}
    assert sorted(reading.review_order) == list(range(11)) and len(reading.images) == 11
    choices = reading.choices(4)
    assert choices[0][0] == WORDS[4] and all(0.0 <= p <= 1.0 for _, p in choices)
    corrected = reading.confirm(4, "zoo")
    assert corrected.words[4] == "zoo" and corrected.confirmed == frozenset({4})
    assert not corrected.checksum_valid and corrected.status is not haller.Status.VERIFIED


def test_the_first_words_of_a_seed_need_their_number():
    assert haller.read(page(), words=11).words == WORDS[:11]   # the written 12th word left out
    reading = haller.read(page(words=WORDS[:8]), words=11)
    assert reading.status is haller.Status.NOT_FOUND and reading.failure is haller.Failure.WRONG_COUNT
    for count in (12, 10, 24, 0):
        with pytest.raises(haller.HallerError):
            haller.read(page(), words=count)


def test_the_views_use_the_public_api_only():
    """ Neither the views nor the screens import what is private to the engine. """
    for directory in ("views", "gui"):
        for root, _, files in os.walk(os.path.join(SRC, directory)):
            for name in files:
                if not name.endswith(".py"):
                    continue
                tree = ast.parse(open(os.path.join(root, name)).read())
                for node in ast.walk(tree):
                    modules = [node.module or ""] if isinstance(node, ast.ImportFrom) else \
                        [a.name for a in node.names] if isinstance(node, ast.Import) else []
                    names = [a.name for a in node.names] if isinstance(node, ast.ImportFrom) else []
                    for m in modules:
                        assert "handwriting" not in m.split(".") and not m.startswith("seedsigner.helpers.haller."), \
                            f"{name} imports {m}"
                        assert not (m == "seedsigner.helpers.haller" and {"bench", "_native"} & set(names)), name
