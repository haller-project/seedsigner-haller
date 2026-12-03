"""
    The cache of the outputs of the networks (the memo of hw_ctx) is a cache: when its memory is exhausted it is
    emptied and the crop read again, and a smaller memory never changes a reading, only its time
    . The page s-full-cache-card-24 (Haller card, 24 words in lowercase,
    1944 x 2592, verified) exhausted the 4 MB of haller.c: haller.read raised "memory block too small" in
    word_raw, which took its two arrays from the memo without emptying it. Here it is read through haller.read and
    read_seed with the memo of the library, then with a memo bounded to a few hundred kilobytes (emptied many times):
    the results must be the same, bit for bit.
"""
import ctypes
import hashlib
import os

import pytest

Image = pytest.importorskip("PIL.Image")

PAGE = os.path.join(os.path.dirname(__file__), "handwriting_regression", "images", "s-full-cache-card-24.jpg")
WORDS = ("shy", "elephant", "improve", "worth", "mercy", "double", "edge", "summer", "face", "crystal", "desert",
         "cream", "spy", "change", "stove", "polar", "author", "hold", "neither", "already", "diary", "goat", "address",
         "brown") # a synthetic seed (font, the private benches), fingerprint c5ae6d91
SMALL = 640 << 10   # the table of the entries (about 360 KB) and room for a few crops


def engine_or_skip():
    from seedsigner.helpers.handwriting import detector
    if not detector.channels().reassigned:
        pytest.skip("the detector of the package is the one of Haller-1, not read by the C")
    from seedsigner.helpers import haller
    from seedsigner.helpers.handwriting import native
    lib = native.load()
    lib.hw_test_memo_bound.restype, lib.hw_test_memo_bound.argtypes = None, [ctypes.c_size_t]
    lib.hw_test_memo_clears.restype = ctypes.c_long
    return haller, lib


def bounded(lib, size, read):
    """ read() with the memo bounded to `size` bytes (0: the memory of the caller), and the times it was emptied """
    from seedsigner.helpers.handwriting import context
    lib.hw_test_memo_bound(size)
    try:
        context.clear()
        before = lib.hw_test_memo_clears()
        result = read()
        return result, lib.hw_test_memo_clears() - before
    finally:
        lib.hw_test_memo_bound(0)
        context.clear()


def test_haller_read_cache_exhausted():
    haller, lib = engine_or_skip()
    photo = Image.open(PAGE)
    reading, _ = bounded(lib, 0, lambda: haller.read(photo))
    assert reading.status == haller.Status.VERIFIED
    assert tuple(reading.words) == WORDS
    small, clears = bounded(lib, SMALL, lambda: haller.read(photo))
    assert clears >= 2, "the memo was not exhausted: the test does not test it"
    assert hashlib.sha256(small._result).digest() == hashlib.sha256(reading._result).digest()


def test_read_seed_cache_exhausted():
    _, lib = engine_or_skip()
    import seedsigner.helpers.handwriting as hw
    photo = Image.open(PAGE).convert("L")

    def signature():
        r = hw.read_seed(photo)
        a = r.analyze()
        fp = r.fingerprint
        return (a.status, list(a.mnemonic), repr(a.confidence), sorted(a.uncertain.items()), r.trust().level,
                [[(w, repr(s)) for w, s in x.candidates] for x in r.words], bool(r.verified),
                None if fp is None else (fp.status, fp.text))

    full, _ = bounded(lib, 0, signature)
    small, clears = bounded(lib, SMALL, signature)
    assert clears >= 2, "the memo was not exhausted: the test does not test it"
    assert small == full
    assert full[1] and full[6]


# The objects of the reading of a photo (the arena `search` of hw_ctx) are never emptied during a photo: the analyses
# of the seed kept their whole state (0.4 MB for 24 words, the work of the beam included), the first detection stayed
# when a closer one replaced it, crops, ink strips and sigmoids read once stayed until the end of the photo. The page
# s-safety-half-card-2 (half a Haller card held in a hand, two detections) brought to the photo of the ESP32-P4
# (960 x 1280) took 12.8 MB of them and failed on the board. These objects are now given back
# or made compact once dead: it reads within 8 MB, bit for bit as without bound; well below, the reading
# fails cleanly, never with another result.
HALF_CARD = os.path.join(os.path.dirname(__file__), "handwriting_regression", "images", "s-safety-half-card-2.jpg")
OBJECTS = 8 << 20


def test_haller_read_objects_bounded():
    haller, lib = engine_or_skip()
    lib.hw_test_search_bound.restype, lib.hw_test_search_bound.argtypes = None, [ctypes.c_size_t]
    photo = Image.open(HALF_CARD)
    photo.thumbnail((960, 1280))

    def read(bound):
        lib.hw_test_search_bound(bound)
        try:
            return haller.read(photo)
        finally:
            lib.hw_test_search_bound(0)

    reading = read(0)
    assert reading.status is not haller.Status.NOT_FOUND and len(reading.words) in (12, 24)
    assert hashlib.sha256(read(OBJECTS)._result).digest() == hashlib.sha256(reading._result).digest()
    with pytest.raises(haller.HallerError):
        read(2 << 20)
