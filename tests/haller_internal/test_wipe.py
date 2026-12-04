"""
    haller_wipe clears what the reading wrote in its block, not the whole block: each part of the block (the cache of
    the outputs of the networks, the work of one call, the copy of the photo and its objects) records the highest end
    of what it handed out, and the wipe clears up to it. These tests check that nothing written escapes the marks:
    a block that holds a known pattern before the reading holds only that pattern and zeros after the wipe, and a
    block of zeros is all zeros again.
"""
import ctypes
import glob
import os

import pytest
from PIL import Image

from conftest import REGRESSION

PATTERN = 0xA5
# pages of the regression bench of several kinds: a card of 24 words that fills most of the cache, half a card held
# in a hand (two detections), a list, a photo without a seed
PAGES = ["s-full-cache-card-24.jpg", "s-safety-half-card-2.jpg"]


def pages():
    names = [os.path.join(REGRESSION, "images", n) for n in PAGES]
    others = sorted(glob.glob(os.path.join(REGRESSION, "images", "*.jpg")))
    return names + [p for p in others if p not in names][:4]


def block_of(bench) -> memoryview:
    return memoryview(bench._reading[0])


def read(bench, photo: Image.Image, stride_extra: int = 0):
    """ A reading in a context of the bench, left unwiped: (its context, its raw result). """
    from seedsigner.helpers.haller import _native
    gray = photo.convert("L")
    width, height = gray.size
    stride = width + stride_extra
    rows = gray.tobytes()
    if stride_extra:
        rows = b"".join(rows[y * width:(y + 1) * width] + b"\x7f" * stride_extra for y in range(height))
    ctx = bench.open(width, height)
    r = _native.Result()
    error = bench.lib.haller_read(ctx, rows, width, height, stride, _native.PROGRESS_FN(lambda p, u: None), None,
                                  ctypes.byref(r))
    assert error == 0
    return ctx, r


def fill(block: memoryview, value: int):
    ctypes.memset(ctypes.addressof(ctypes.c_char.from_buffer(block)), value, len(block))


@pytest.mark.parametrize("path", pages(), ids=os.path.basename)
def test_the_wipe_leaves_the_pattern_and_zeros_only(bench, path):
    photo = Image.open(path)
    bench.open(*photo.size)   # the block of this size
    block = block_of(bench)
    fill(block, PATTERN)
    for stride_extra in (0, 3):   # the copy of a photo whose rows are not contiguous
        ctx, _ = read(bench, photo, stride_extra)
        written = len(block) - bytes(block).count(PATTERN)
        assert written > 1 << 20   # the reading wrote in the block
        bench.lib.haller_wipe(ctx)
        data = bytes(block)
        assert data.count(PATTERN) + data.count(0) == len(data), "bytes written by the reading not cleared"
        assert data.count(0) >= written
        fill(block, PATTERN)


def test_a_block_of_zeros_is_all_zeros_after_the_wipe(bench):
    for path in pages():
        photo = Image.open(path).convert("L")
        bench.open(*photo.size)
        block = block_of(bench)
        fill(block, 0)
        ctx, r = read(bench, photo)
        bench.lib.haller_wipe(ctx)
        assert bytes(block).count(0) == len(block)
        # no row of the photo left anywhere
        row = photo.tobytes()[photo.size[0] * (photo.size[1] // 2):][:64]
        assert bytes(block).find(row) < 0


def test_the_wipe_after_a_review(bench):
    from seedsigner.helpers.haller import _native
    photo = Image.open(os.path.join(REGRESSION, "images", PAGES[0]))
    reading, r = bench.read(photo)
    review = memoryview(bench._review[0])
    fill(review, PATTERN)
    out = (_native.Choice * 3)()
    with bench.lock:
        ctx = bench.open()
        assert bench.lib.haller_choices(ctx, ctypes.byref(r), 0, out, 3) > 0
        assert bench.lib.haller_confirm(ctx, ctypes.byref(r), 1, r.words[1].word, ctypes.byref(r)) == 0
        assert bytes(review).count(PATTERN) < len(review)
        bench.lib.haller_wipe(ctx)
    data = bytes(review)
    assert data.count(PATTERN) + data.count(0) == len(data)
