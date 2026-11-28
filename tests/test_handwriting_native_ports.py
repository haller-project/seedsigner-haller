"""
    The C ports of the harness give the results of the Python or numpy code
    they replace, bit for bit: seed analysis (checksum.NATIVE_BEAM), word
    normalization and percentiles (preprocess.NATIVE_PREPROCESS), on random
    inputs that cover their branches (ties, confirmed words, 12 to 24 words,
    ruled lines, faint ink, constant arrays). Pages read whole with both
    settings: test_handwriting_regression.py (cases with same_without_native).
"""
import random

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
from PIL import ImageDraw, ImageFilter  # noqa: E402


def library_has(name):
    from seedsigner.helpers.handwriting import native
    try:
        return hasattr(native.load(), name)
    except native.LibraryNotBuilt:
        return False


def analysis_signature(a, readings):
    return (a.mnemonic, a.status, a.confidence, a.uncertain, a._valid, getattr(a, "_beam_p", None),
            getattr(a, "_total", None), [a.word_probability(k, w) for k, r in enumerate(readings) for w, _ in r],
            [a.options(k, 4) for k in range(len(readings))])


def test_seed_analysis_same_as_python():
    if not library_has("hw_seed_beam"):
        pytest.skip("library without hw_seed_beam")
    from embit.bip39 import WORDLIST
    from seedsigner.helpers.handwriting import checksum
    rng = random.Random(1)
    for _ in range(300):
        n = rng.choice([12, 12, 15, 18, 21, 24])
        readings = []
        for k in range(n):
            words = rng.sample(WORDLIST, 30)
            sharp = rng.choice([0.3, 1, 3, 10, 30])
            scores = sorted([rng.gauss(0, sharp) for _ in words], reverse=True)
            if rng.random() < 0.1:
                scores = [0.0] * 30
            if rng.random() < 0.05:
                words, scores = words[:1], [0.0]
            readings.append(list(zip(words, scores)))
        try:
            checksum.NATIVE_BEAM = False
            expected = analysis_signature(checksum.Analysis(readings), readings)
            checksum.NATIVE_BEAM = True
            assert analysis_signature(checksum.Analysis(readings), readings) == expected
        finally:
            checksum.NATIVE_BEAM = True


def lines(count, seed=1):
    rng = random.Random(seed)
    noise = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        w, h = rng.randint(8, 700), rng.randint(5, 200)
        paper = rng.randint(80, 255)
        im = Image.new("L", (w, h), paper)
        d = ImageDraw.Draw(im)
        for _ in range(rng.randint(0, 12)):
            x, y = rng.randint(0, w), rng.randint(0, h)
            d.line([x, y, x + rng.randint(-80, 200), y + rng.randint(-20, 20)], fill=rng.randint(0, paper),
                   width=rng.randint(1, 5))
        if rng.random() < 0.3:
            d.line([0, h // 2, w, h // 2 + rng.randint(-3, 3)], fill=rng.randint(0, 120), width=1)
        a = np.asarray(im, np.float32) + noise.normal(0, rng.choice([0, 2, 8]), (h, w)).astype(np.float32)
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        if rng.random() < 0.3:
            im = im.filter(ImageFilter.GaussianBlur(rng.random() * 2))
        out.append(im)
    return out


def normalization_signature(P, im, rng):
    found = P.locate_word(im)
    try:
        unread = P.unread_ink(im)
    except IndexError:   # (raised by the numpy code too for a line without faint ink)
        unread = "IndexError"
    a = np.asarray(im, np.float32)
    mean = P.box_mean(a, rng.randint(1, 12))
    runs = P.remove_long_runs(a < np.median(a), rng.randint(3, 40))
    return (None if found is None else (found[0].tobytes(), found[0].shape, found[1]), unread, mean.tobytes(),
            runs.tobytes(), runs.dtype)


def test_normalization_same_as_numpy():
    if not library_has("hw_box_mean"):
        pytest.skip("library without hw_box_mean")
    from seedsigner.helpers.handwriting import preprocess as P
    images = lines(150)
    try:
        P.NATIVE_PREPROCESS = False
        expected = [normalization_signature(P, im, random.Random(i)) for i, im in enumerate(images)]
        P.NATIVE_PREPROCESS = True
        assert [normalization_signature(P, im, random.Random(i)) for i, im in enumerate(images)] == expected
    finally:
        P.NATIVE_PREPROCESS = True


def test_percentile_same_as_numpy():
    if not library_has("hw_order_pair"):
        pytest.skip("library without hw_order_pair")
    from seedsigner.helpers.handwriting import preprocess as P
    rng = np.random.default_rng(2)
    for k in range(3000):
        n = int(rng.integers(1, 3000))
        dtype = np.float32 if k % 2 else np.float64
        x = (rng.random(n) * rng.choice([1, 255, 1e-3, 1e6])).astype(dtype)
        if k % 5 == 0:
            x = (np.round(x * 10) / 10).astype(dtype)
        if k % 11 == 0:
            x = np.full(n, 3.0, dtype)
        if k % 13 == 0 and n % 2 == 0:
            x = x.reshape(2, -1)
        q = [99.5, 90, 3, 5, 50, 0, 100, 1, 99, float(rng.random() * 100), int(rng.integers(0, 101))][k % 11]
        expected, got = np.percentile(x, q), P.percentile(x, q)
        assert type(got) is type(expected) and got == expected, (n, dtype, q)
    assert P._percentile_checked == [True]
