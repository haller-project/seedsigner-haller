"""
    Resize of grayscale images (preprocess.resize, hw_resample_l): the engine
    gives the same pixels whatever the installed Pillow version. Pillow 13
    runs the vertical pass first when the height shrinks more than twice as
    much as the width, which changes pixels by one gray level and the reading
    of about 3 % of the simulated pages; the library keeps the order of Pillow
    up to 12.2. The digests below are those of Pillow 9.4 to 12.2; four of the
    cases differ under Pillow 13: this test fails if the engine resizes through
    Pillow again.
"""
import hashlib
import random

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
import PIL  # noqa: E402


def library_has(name):
    from seedsigner.helpers.handwriting import native
    try:
        return hasattr(native.load(), name)
    except native.LibraryNotBuilt:
        return False


def image(w, h, seed):
    y, x = np.mgrid[0:h, 0:w].astype(np.int64)
    v = (x * 7 + y * 3 + ((x * 2654435761 + y * 40503 + seed * 97) >> 9) % 61) % 256
    return Image.fromarray(v.astype(np.uint8))


# (source size, output size, filter, first 16 hex digits of the SHA-256 of the output)
CASES = [((833, 2333), (137, 384), "BOX", "c35c04073ec7f913"),
         ((1944, 2592), (288, 384), "BOX", "5fe41080d8216f31"),
         ((1200, 2900), (159, 384), "BOX", "1396f0831f649909"),
         ((700, 1900), (141, 384), "BOX", "d42ff6122114fd87"),
         ((310, 61), (163, 32), "BILINEAR", "6828b03d2f4d1d04"),
         ((96, 140), (22, 32), "BILINEAR", "1b696dd773d30212"),
         ((520, 95), (175, 32), "BILINEAR", "c748ec9843081f5d"),
         ((40, 900), (13, 300), "BILINEAR", "62fd77099ab62f4e")]


def test_resize_independent_of_pillow():
    if not library_has("hw_resample_l"):
        pytest.skip("library without hw_resample_l")
    from seedsigner.helpers.handwriting import preprocess
    for i, (src, dst, f, digest) in enumerate(CASES):
        out = np.asarray(preprocess.resize(image(*src, i), dst, getattr(Image, f)))
        assert out.shape == dst[::-1]
        assert hashlib.sha256(out.tobytes()).hexdigest()[:16] == digest, (src, dst, f)


def test_detector_input_independent_of_pillow():
    if not library_has("hw_resample_l"):
        pytest.skip("library without hw_resample_l")
    from seedsigner.helpers.handwriting import detector
    a, s, offset, size = detector.reduce_photo(image(833, 2333, 0))
    assert size == (137, 384) and a.shape == (384, 288)
    left = offset[0]
    small = np.ascontiguousarray(a[:, left:left + 137])
    assert hashlib.sha256(small.tobytes()).hexdigest()[:16] == "c35c04073ec7f913"


def test_resize_same_as_pillow_up_to_12():
    if not library_has("hw_resample_l"):
        pytest.skip("library without hw_resample_l")
    if int(PIL.__version__.split(".")[0]) >= 13:
        pytest.skip("Pillow 13 or later resizes in another order")
    from seedsigner.helpers.handwriting import preprocess
    rng = random.Random(5380)
    for i in range(300):
        im = image(rng.randrange(8, 1500), rng.randrange(8, 1500), i)
        s = rng.uniform(0.05, 2.5)
        size = (max(1, round(im.width * s)), max(1, round(im.height * s)))
        f = rng.choice([Image.BOX, Image.BILINEAR])
        assert np.array_equal(np.asarray(preprocess.resize(im, size, f)), np.asarray(im.resize(size, f))), (im.size, size)


def test_resize_falls_back_to_pillow():
    from seedsigner.helpers.handwriting import preprocess
    im = image(50, 40, 1).convert("RGB")
    assert np.array_equal(np.asarray(preprocess.resize(im, (20, 16), Image.BOX)),
                          np.asarray(im.resize((20, 16), Image.BOX)))
    g = image(50, 40, 1)
    assert np.array_equal(np.asarray(preprocess.resize(g, (20, 16), Image.BICUBIC)),
                          np.asarray(g.resize((20, 16), Image.BICUBIC)))


def test_resize_kept_without_native_preprocess():
    """Turning the C ports off (NATIVE_PREPROCESS, regression cases same_without_native) keeps the library resize."""
    if not library_has("hw_resample_l"):
        pytest.skip("library without hw_resample_l")
    from seedsigner.helpers.handwriting import preprocess
    src, dst, f, digest = CASES[0]
    preprocess.NATIVE_PREPROCESS = False
    try:
        out = np.asarray(preprocess.resize(image(*src, 0), dst, getattr(Image, f)))
    finally:
        preprocess.NATIVE_PREPROCESS = True
    assert hashlib.sha256(out.tobytes()).hexdigest()[:16] == digest
