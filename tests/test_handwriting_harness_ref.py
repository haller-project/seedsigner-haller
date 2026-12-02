"""
    Reference outputs of the harness in C (native/harness.c): the C is the reference of the
    harness, and its Python implementation is removed module by module. Each test runs a
    ported function on deterministic inputs and compares the SHA-256 digest of its outputs with the frozen one of
    tests/handwriting_harness_ref.json. The inputs depend only on numpy's default_rng and exact operations (no
    Pillow drawing, no function of the C math library), so that the digests hold on every machine; the C uses its
    own mathematical functions (hw_math.h). Where the code follows numpy's promotion rules (preprocess), the digest
    is kept for numpy 1 and numpy 2.

    To freeze new digests after an intended change of a module: HW_REF_WRITE=1 pytest tests/test_handwriting_harness_ref.py
    (under numpy 1 and numpy 2), then review and commit the file.
"""
import hashlib
import json
import os
import struct

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "handwriting_harness_ref.json")


def library_has(name):
    from seedsigner.helpers.handwriting import native
    try:
        return hasattr(native.load(), name)
    except native.LibraryNotBuilt:
        return False


class Digest:
    """ SHA-256 of every output, in order: arrays by dtype, shape and bytes; numbers by their bits. """
    def __init__(self):
        self.h = hashlib.sha256()

    def add(self, x):
        if x is None:
            self.h.update(b"N")
        elif isinstance(x, (tuple, list)):
            self.h.update(b"L%d" % len(x))
            for v in x:
                self.add(v)
        elif isinstance(x, np.ndarray):
            x = np.ascontiguousarray(x)
            self.h.update(b"A" + x.dtype.str.encode() + repr(x.shape).encode() + x.tobytes())
        elif isinstance(x, Image.Image):
            self.h.update(b"I" + x.mode.encode() + repr(x.size).encode() + x.tobytes())
        elif isinstance(x, (bool, np.bool_)):
            self.h.update(b"B1" if x else b"B0")
        elif isinstance(x, (int, np.integer)):
            self.h.update(b"i" + str(int(x)).encode())
        else:
            self.h.update(b"f" + struct.pack("<d", float(x)))

    def hexdigest(self):
        return self.h.hexdigest()


def check(name, digest):
    """ Compares with the frozen digest (key `name`, by numpy major version when the module depends on it). """
    refs = json.load(open(REF)) if os.path.exists(REF) else {}
    if os.environ.get("HW_REF_WRITE") == "1":
        refs[name] = digest
        json.dump(refs, open(REF, "w"), indent=1, sort_keys=True)
        return
    assert name in refs, f"no reference for {name}: freeze it with HW_REF_WRITE=1"
    assert refs[name] == digest, f"{name}: outputs differ from the reference"


def numpy_key():
    return "numpy%d" % int(np.__version__.split(".")[0])


def gray_lines(rng, count):
    """ Grayscale lines (uint8): paper, strokes of random runs, ruled lines, noise; 4 to 420 rows. """
    out = []
    for _ in range(count):
        h = int(rng.integers(4, 65)) if rng.random() < 0.5 else int(rng.integers(65, 421))
        w = int(rng.integers(4, 1400))
        paper = int(rng.integers(60, 256))
        a = np.full((h, w), paper, np.int32)
        ink = int(rng.integers(0, paper + 1))
        for _ in range(int(rng.integers(0, 40))):
            y, x = int(rng.integers(0, h)), int(rng.integers(0, w))
            ly, lx = int(rng.integers(1, max(2, h // 3))), int(rng.integers(1, max(2, w // 8)))
            a[y:y + ly, x:x + lx] = ink + int(rng.integers(-30, 31))
        if rng.random() < 0.4:
            y = int(rng.integers(0, h))
            a[y, :] = int(rng.integers(0, paper + 1))
        if rng.random() < 0.3:
            a = a * np.linspace(rng.uniform(0.5, 1), rng.uniform(0.5, 1), w)[None, :]
        a = a + rng.integers(-int(rng.choice([0, 2, 8, 20])), int(rng.choice([0, 2, 8, 20])) + 1, (h, w))
        out.append(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)))
    return out


def outputs(rng, classes, frames):
    """ Reader outputs (float32 log-probabilities, not normalized: the functions do not need it), exact to build. """
    z = -rng.integers(0, 4000, (classes, frames)).astype(np.float32) / np.float32(256)
    z[rng.integers(0, classes, frames), np.arange(frames)] = -rng.integers(0, 64, frames).astype(np.float32) / 256
    return z


def test_preprocess_reference():
    if not library_has("hw_locate_word"):
        pytest.skip("library without the harness")
    from seedsigner.helpers.handwriting import preprocess
    rng = np.random.default_rng(101)
    d = Digest()
    for line in gray_lines(rng, 400):
        d.add(preprocess.locate_word(line))
        d.add(preprocess.unread_ink(line, float(rng.choice([0.14, 0.05, 0.2]))))
    check("preprocess/" + numpy_key(), d.hexdigest())


def test_decoder_and_fingerprint_reference():
    if not library_has("hw_fp_forward"):
        pytest.skip("library without the harness")
    from seedsigner.helpers.handwriting import checkcode, decoder, fingerprint, native, numbers
    from seedsigner.helpers.handwriting import settings as S
    rng = np.random.default_rng(102)
    d = Digest()
    labels, values = [], []
    for v in range(1, S.MAX_NUMBER + 1):
        for s in sorted({str(v), f"{v:02d}"}):
            labels.append([native.FIRST_DIGIT_CLASS + int(ch) for ch in s])
            values.append(v - 1)
    for i in range(300):
        lp = outputs(rng, 38 if i % 3 else 37, int(rng.integers(1, 90)))
        d.add(decoder.merge_space(lp))
        full = -rng.integers(0, 10000, 2048).astype(np.float32) / 64
        short = np.where(rng.random(2048) < 0.6, -rng.integers(0, 10000, 2048) / 64, -np.inf).astype(np.float32)
        d.add(decoder.combine_forms(full, short, [None, 3.0, 9.0][i % 3]))
        d.add(decoder.number_probabilities(lp, int(rng.integers(1, 25))))
        d.add(fingerprint.digit_posteriors(lp))
        d.add(fingerprint.digit_posteriors(lp, ("",), 6, checkcode.CODE_CLASSES))
        batch = int(rng.choice([1, 2, 7]))
        strings = ["".join(rng.choice(list(fingerprint.HEX), fingerprint.LENGTH)) for _ in range(batch)]
        d.add(fingerprint.forward(lp, fingerprint.string_masks(strings)))
        d.add(fingerprint.text_log_likelihood(lp, fingerprint.LABELS[i % len(fingerprint.LABELS)]))
        d.add(numbers.native_number_probabilities(native.load(), decoder.merge_space(lp), labels, values))
    check("decoder_fingerprint", d.hexdigest())


def test_crops_and_ink_reference():
    if not library_has("hw_ink_columns"):
        pytest.skip("library without the harness")
    from seedsigner.helpers.handwriting import boxes, ink
    rng = np.random.default_rng(103)
    photo = Image.fromarray(rng.integers(0, 256, (600, 800), dtype=np.uint8))
    d = Digest()
    for i in range(600):
        cx, cy = rng.uniform(-60, 860), rng.uniform(-60, 660)
        w, h = rng.uniform(1, 500), rng.uniform(1, 150)
        ux, uy = [(1.0, 0.0), (0.996, 0.087), (0.98, -0.2)][i % 3]
        quad = [(cx + a * ux - b * uy + rng.uniform(-2, 2), cy + a * uy + b * ux + rng.uniform(-2, 2))
                for a, b in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))]
        d.add(boxes.rectified_crop(photo, quad, int(rng.integers(0, 256))))
    reach = ink.InkReach(None, None, 0)
    for i, line in enumerate(gray_lines(rng, 300)):
        a = np.asarray(line, np.float32)[:40]
        reach.strip = lambda *args, a=a: a
        a1 = float(a.shape[1]) * [1.0, 0.7, 1.3][i % 3]
        found = reach.columns(None, 0.0, a1, None if i % 4 == 0 else (a1 * 0.3, a1 * 0.9))
        d.add(found)
        d.add(reach.middle if found is not None else None)
    check("crops_ink/" + numpy_key(), d.hexdigest())


def test_base_library_as_numpy():
    """ The base library (native/hw_base.h) computes median, mean, float32 sums and stable argsort as numpy. """
    if not library_has("hw_test_argsort"):
        pytest.skip("library without the harness")
    from seedsigner.helpers.handwriting import native
    lib = native.load()
    rng = np.random.default_rng(104)
    for i in range(400):
        n = int(rng.integers(1, 300))
        x = (rng.integers(-1000, 1000, n) / rng.choice([1, 7, 256])).astype(np.float64)
        if i % 5 == 0:
            x = np.round(x)   # ties
        out, work, workf, tmp = np.empty(1), np.empty(n), np.empty(n, np.float32), np.empty(n, np.int32)
        assert lib.hw_test_median(x.ctypes.data, n, work.ctypes.data, out.ctypes.data) == 0
        assert out[0] == np.median(x)
        f = x.astype(np.float32)
        outf = np.empty(1, np.float32)
        assert lib.hw_test_median_f(f.ctypes.data, n, workf.ctypes.data, outf.ctypes.data) == 0
        assert outf[0] == np.median(f) and np.median(f).dtype == np.float32
        assert lib.hw_test_mean(x.ctypes.data, n) == x.mean()
        assert np.float32(lib.hw_test_sum_f(f.ctypes.data, n)) == f.sum()
        order = np.empty(n, np.int32)
        lib.hw_test_argsort(x.ctypes.data, n, order.ctypes.data, tmp.ctypes.data)
        assert np.array_equal(order, np.argsort(x, kind="stable"))


def test_trace_of_the_intermediate_state():
    """ native.trace records the intermediate arrays of the C modules; the outputs are unchanged by it. """
    if not library_has("hw_trace_begin"):
        pytest.skip("library without the harness")
    from seedsigner.helpers.handwriting import fingerprint, native, preprocess
    rng = np.random.default_rng(105)
    lines = gray_lines(rng, 20)
    lp = outputs(rng, 38, 40)
    plain = [preprocess.locate_word(line) for line in lines], fingerprint.digit_posteriors(lp)
    with native.trace() as t:
        traced = [preprocess.locate_word(line) for line in lines], fingerprint.digit_posteriors(lp)
    d0, d1 = Digest(), Digest()
    d0.add(plain)
    d1.add(traced)
    assert d0.hexdigest() == d1.hexdigest() and t.dropped == 0
    arrays = t.arrays()
    assert len(arrays["locate_word.line"]) == 20 and arrays["locate_word.ink"][0].dtype == np.float32
    assert arrays["locate_word.line"][0].shape == arrays["locate_word.ink"][0].shape
    assert arrays["digit_posteriors.entering"][0].shape == (40, 8, 16)
    with native.trace(size=64) as small:
        preprocess.locate_word(lines[0])
    assert small.dropped > 0
    preprocess.locate_word(lines[0])   # no trace outside the context
