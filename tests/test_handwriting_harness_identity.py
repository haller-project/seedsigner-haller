"""
    Identity of the harness on a few frozen pages: every layout found by
    detector.find_words during the reading (count, orders, flags, digest of
    every crop of every variant and of the fingerprint crops) and the reading
    itself (status, seed, confidence, uncertain words, candidates and their
    scores, trust level, verification) must stay the same, bit for bit, as
    those of the engine they were written with (handwriting_harness_identity.json,
    harness 6982d61, refactored without changing any reading).

    A change of the harness that changes a reading on purpose writes the file
    again, with the engine of the change:

        PYTHONPATH=src python tests/test_handwriting_harness_identity.py --write
"""
import hashlib
import json
import os
import sys

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")

HERE = os.path.dirname(os.path.abspath(__file__))


def _shipped_detector_reassigned() -> bool:
    """ True if the detector shipped gives reassigned channels: the reading then runs in C and never calls
    detector.find_words, whose layouts this file records (they were written with the detector of Haller-1). The C
    reading is checked by test_handwriting_harness_ref.py, test_handwriting_read_c.py and the regression set. """
    try:
        from seedsigner.helpers.handwriting import detector
        return detector.channels().reassigned
    except Exception:
        return False


if _shipped_detector_reassigned():
    pytest.skip("layouts of detector.find_words written with the Haller-1 detector; the shipped detector reads in C",
                allow_module_level=True)
EXPECTED = os.path.join(HERE, "handwriting_harness_identity.json")
PAGES = ("s-ink-reach-one-column.jpg", "s-two-fingerprints.jpg", "s-numbered-bands.jpg", "s-tight-numbered-columns.jpg",
         "s-fingerprint-hypothesis-12.jpg", "s-24-words-code-and-fingerprint.jpg", "s-safety-half-card-high-trust.jpg",
         "s-fingerprint-on-last-row.jpg")


def digest(image):
    if image is None:
        return None
    return hashlib.sha256(b"%dx%d:" % image.size + image.tobytes()).hexdigest()[:16]


def signature(name):
    import seedsigner.helpers.handwriting as hw
    from seedsigner.helpers.handwriting.page import WordsNotFound
    layouts = []
    find = hw.detector.find_words

    def recorded(image, step=None, fingerprint=None, **kw):
        entry = dict(search=sorted(k for k, v in kw.items() if v))
        try:
            lay = find(image, step, fingerprint=fingerprint, **kw)
        except WordsNotFound as e:
            entry["not_found"] = str(e)
            layouts.append(entry)
            raise
        entry.update(kind=lay.kind, count=lay.count, orders=lay.orders, complete=lay.complete,
                     doubtful=sorted(lay.doubtful), fingerprint=digest(lay.fingerprint),
                     others=[digest(c) for c in lay.fingerprint_others],
                     flags=[lay.fingerprint_hypothesis, lay.fingerprint_optional, lay.fingerprint_single,
                            lay.extra_lines, lay.numbers_incoherent, lay.cut_after],
                     lengths=[repr(float(x)) for x in lay.lengths],
                     crops=[[digest(lay.crop(k, v)) for v in range(lay.variants)] for k in range(lay.count)])
        layouts.append(entry)
        return lay

    hw.detector.find_words = recorded
    try:
        photo = Image.open(os.path.join(HERE, "handwriting_regression", "images", name)).convert("L")
        try:
            reading = hw.read_seed(photo)
        except WordsNotFound as e:
            return dict(layouts=layouts, result=["not_found", str(e)])
    finally:
        hw.detector.find_words = find
    a = reading.analyze()
    return dict(layouts=layouts, result=dict(
        status=a.status, seed=list(a.mnemonic), confidence=repr(a.confidence),
        uncertain=[[k, repr(v)] for k, v in sorted(a.uncertain.items())], trust=reading.trust().level,
        verified=bool(reading.verified), candidates=[[[w, repr(s)] for w, s in x.candidates[:5]] for x in reading.words]))


@pytest.mark.parametrize("name", PAGES)
def test_harness_reads_as_before(name):
    expected = json.load(open(EXPECTED))
    assert signature(name) == expected[name]


if __name__ == "__main__" and "--write" in sys.argv:
    json.dump({name: signature(name) for name in PAGES}, open(EXPECTED, "w"), indent=1)
    print("written", EXPECTED)
