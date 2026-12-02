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
        elif isinstance(x, dict):
            self.add(sorted(x.items()))
        elif isinstance(x, str):
            self.h.update(b"s%d:" % len(x) + x.encode())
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


def test_fingerprint_probabilities_reference():
    if not library_has("hw_fp_mixture"):
        pytest.skip("library without the harness")
    from seedsigner.helpers.handwriting import fingerprint
    saved = fingerprint.COMPENSATED_SUM
    try:
        for compensated in (False, True):   # sum() of Python up to 3.11, from 3.12
            fingerprint.COMPENSATED_SUM = compensated
            rng = np.random.default_rng(109)
            d = Digest()
            for i in range(120):
                lp = outputs(rng, 38 if i % 3 else 37, int(rng.integers(4, 70)))
                reading = fingerprint.FingerprintReading(lp, bool(i % 5))
                fps = ["".join(rng.choice(list(fingerprint.HEX), fingerprint.LENGTH)) for _ in range(3)]
                d.add(reading.probabilities(fps + [reading.text]))
            check("fingerprint_probabilities/" + ("sum_compensated" if compensated else "sum_plain"), d.hexdigest())
    finally:
        fingerprint.COMPENSATED_SUM = saved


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


def analysis_readings(rng, words):
    """ Readings of a seed of 12 to 24 words: the right word often among the first, scores exact to build (ties,
    confirmed words, a duplicated word, a word outside the list), doubtful positions. """
    n = int(rng.choice([12, 15, 18, 21, 24]))
    seed = [words[i] for i in rng.integers(0, 2048, n)]
    right = float(rng.choice([0.3, 0.8, 1.0]))
    readings = []
    for k in range(n):
        if rng.random() < 0.08:
            readings.append([(seed[k], 0.0)])
            continue
        c = int(rng.choice([1, 2, 5, 8, 20, 30]))
        r = [words[i] for i in rng.choice(2048, c, replace=False)]
        if rng.random() < right:
            r[int(rng.integers(0, min(c, 3)))] = seed[k]
        scores = (-rng.integers(0, int(rng.choice([1, 64, 512, 4096])), c) / 128).tolist()
        r = list(zip(r, scores))
        if c > 2 and rng.random() < 0.03:
            r.append((r[1][0], -float(rng.integers(0, 512)) / 64))
        if rng.random() < 0.03:
            r.append(("zzzz", -40.0))
        readings.append(r)
    return readings, [int(k) for k in rng.choice(n, int(rng.choice([0, 0, 1, 3])), replace=False)], \
        float(rng.choice([0.5, 0.85]))


def test_checksum_analysis_reference():
    if not library_has("hw_analysis_run"):
        pytest.skip("library without the harness")
    from embit.bip39 import WORDLIST
    from seedsigner.helpers.handwriting import checksum
    saved = checksum.COMPENSATED_SUM
    try:
        for compensated in (False, True):   # sum() of Python up to 3.11, from 3.12
            checksum.COMPENSATED_SUM = compensated
            rng = np.random.default_rng(104)
            d = Digest()
            for _ in range(400):
                readings, doubtful, least = analysis_readings(rng, WORDLIST)
                a = checksum.Analysis(readings, least, doubtful)
                d.add([a.mnemonic, a.status, a.confidence])
                d.add([[k, v] for k, v in a.uncertain.items()])
                d.add(a.valid_seeds(5))
                d.add(a.valid_seed_log_probabilities(5))
                for k, r in enumerate(a.readings):
                    d.add([list(r), list(r.values())])
                    d.add([list(o) for o in a.options(k, 4)])
                    d.add([a.word_probability(k, w) for w in list(r) + ["abandon", "zzzz"]])
            check("checksum/" + ("sum_compensated" if compensated else "sum_plain"), d.hexdigest())
    finally:
        checksum.COMPENSATED_SUM = saved


def test_box_reference(monkeypatch):
    if not library_has("hw_box_init"):
        pytest.skip("library without the harness")
    import types
    from seedsigner.helpers.handwriting import boxes
    rng = np.random.default_rng(105)
    # directions of exact coordinates instead of math.cos and math.sin (the C math library differs between machines)
    directions = rng.integers(-1024, 1025, (64, 2)) / 1024
    monkeypatch.setattr(boxes, "math", types.SimpleNamespace(cos=lambda i: float(directions[int(i), 0]),
                                                             sin=lambda i: float(directions[int(i), 1])))
    d = Digest()
    for i in range(600):
        h, w = int(rng.integers(1, 120)), int(rng.integers(1, 200))
        dtype = np.float32 if i % 4 else np.float64
        prob = (rng.integers(0, 4096, (h, w)) / 4096).astype(dtype)
        height = (rng.integers(1, 2048, (h, w)) / 256).astype(dtype)
        n = int(rng.choice([1, 2, 7, 8, 9, 130, 1000]))
        pixels = np.stack([rng.integers(0, h, n), rng.integers(0, w, n)], 1)
        b = boxes.Box(pixels, prob, height, i % 64)
        d.add([b.h, b.a0, b.a1, b.c, b.score, b.pixels])
    check("box", d.hexdigest())


def test_detector_decoding_reference():
    if not library_has("hw_component_pixels"):
        pytest.skip("library without the harness")
    from seedsigner.helpers.handwriting import boxes, detector, native, preprocess
    rng = np.random.default_rng(106)
    d = Digest()
    for i in range(300):
        h, w = int(rng.integers(1, 150)), int(rng.integers(1, 200))
        mask = rng.random((h, w)) < [0.05, 0.3, 0.6, 0.9][i % 4]
        parts = detector.components(mask)
        d.add([len(parts)] + [p.astype(np.int64) for p in parts])
        for p in parts[:10]:
            moments = np.empty(3)
            work = np.empty(3 * len(p))
            native.load().hw_principal_moments(np.ascontiguousarray(p, np.intp).ctypes.data, len(p),
                                               preprocess.NUMPY_2, work.ctypes.data, moments.ctypes.data)
            d.add(moments)
        z = (rng.integers(-8000, 8000, (h, w)) / 64).astype(np.float32 if i % 3 else np.float64)
        d.add(boxes.sigmoid(z))
        nw, nn = int(rng.integers(0, 30)), int(rng.integers(1, 30))
        words, nums = rng.integers(0, 4096, (nw, 4)) / 16, rng.integers(0, 4096, (nn, 4)) / 16
        following = np.where(rng.random(nn) < 0.3, np.inf, rng.integers(0, 4096, nn) / 16)
        tolerance = np.array([0.6, 1.2])
        gap, on = np.empty((nw, nn)), np.empty((2, nw, nn), np.uint8)
        native.load().hw_line_matrix(np.ascontiguousarray(words).ctypes.data, nw, np.ascontiguousarray(nums).ctypes.data,
                                     nn, following.ctypes.data, float(rng.integers(-64, 64)) / 512,
                                     float(rng.integers(-64, 64)) / 16, tolerance.ctypes.data, 2, gap.ctypes.data,
                                     on.ctypes.data)
        d.add([gap, on])
        c = np.sort(rng.integers(0, 40000, int(rng.choice([1, 10, 9000]))) / 64)
        row = np.empty(len(c), np.int32)
        bh = rng.integers(64, 1024, len(c)) / 64
        d.add([native.load().hw_rows_across(c.ctypes.data, bh.ctypes.data, len(c), 6.0, 0.6, preprocess.NUMPY_2,
                                            row.ctypes.data), row])
    check("detector_decoding/" + numpy_key(), d.hexdigest())


def test_reduced_photo_reference():
    if not library_has("hw_rectified_crop_reduced"):
        pytest.skip("library without the harness")
    from seedsigner.helpers.handwriting import boxes, code_lines, ink
    rng = np.random.default_rng(107)
    d = Digest()
    for i in range(120):
        w, h = int(rng.integers(1, 500)), int(rng.integers(1, 400))
        photo = Image.fromarray(rng.integers(0, 256, (h, w)).astype(np.uint8))
        lazy = boxes.ReducedPhoto(photo, int(rng.integers(1, 9)))
        for _ in range(4):
            x0, y0 = rng.integers(-64, lazy.width * 16 + 64, 2) / 16
            dx, dy = rng.integers(16, 1600, 2) / 16
            quad = [(x0, y0), (x0 + dx, y0 + dy / 8), (x0 + dx - dy / 8, y0 + dy), (x0, y0 + dy - dx / 64)]
            d.add(lazy.crop(quad, int(rng.integers(0, 256))))
        d.add(code_lines.paper_gray(photo))
        n = int(rng.integers(1, 300))
        inked, dark = rng.random(n) < 0.5, rng.random(n) < 0.03
        first = int(rng.integers(0, n))
        d.add(ink.follow_strokes(inked, dark, first, int(rng.integers(first, n)), float(rng.integers(0, 64)) / 4))
    check("reduced_photo", d.hexdigest())


def test_math_functions():
    """ hw_atan2, hw_hypot, hw_sin, hw_cos (correctly rounded, CORE-MATH): frozen digests; hw_hypot also equal to
    math.hypot, which Python computes correctly rounded on every machine (3.10 and later). """
    if not library_has("hw_atan2"):
        pytest.skip("library without hw_atan2")
    import math
    from seedsigner.helpers.handwriting import native
    lib = native.load()
    rng = np.random.default_rng(108)
    raw = rng.integers(0, 2 ** 63, (20000, 2), dtype=np.int64).view(np.float64)
    scaled = rng.integers(-2 ** 40, 2 ** 40, (20000, 2)) / 2 ** 30
    d = Digest()
    for y, x in np.concatenate([raw, scaled]).tolist():
        d.add([lib.hw_atan2(y, x), lib.hw_hypot(x, y)])
    for x, y in scaled.tolist():
        assert lib.hw_hypot(x, y) == math.hypot(x, y)
    check("math_atan2_hypot", d.hexdigest())
    d = Digest()
    for x in np.concatenate([raw[:, 0], scaled[:, 0], scaled[:, 1] / 64]).tolist():
        d.add([lib.hw_sin(x), lib.hw_cos(x)])
    check("math_sin_cos", d.hexdigest())


def test_detection_reference():
    """ Shares of the word kernels, cards of points and link scores of detections on maps of exact values. """
    if not library_has("hw_card_of"):
        pytest.skip("library without the harness")
    from seedsigner.helpers.handwriting import channels, detector
    rng = np.random.default_rng(110)
    reassigned = channels.Channels(fingerprint=3, code=4, other_text=5, crossed_out=6, cut=10)
    d = Digest()
    for i in range(40):
        maps = (rng.integers(-512, 512, (11, 192, 144)) / 64).astype(np.float32)
        maps[7] = (rng.integers(16, 160, (192, 144)) / 64).astype(np.float32)
        det = detector.Detection(maps, lambda p: p, {}, reassigned if i % 2 else channels.HALLER_1)
        d.add([sorted(b.cover.items()) for b in det.words])
        d.add([det.card_of((float(x), float(y))) for x, y in rng.integers(-64, 13000, (200, 2)) / 64])
        d.add([det.link_score(rng.integers(-640, 14000, 2) / 64, rng.integers(-640, 14000, 2) / 64)
               for _ in range(30)])
    check("detection/" + numpy_key(), d.hexdigest())


def test_numbers_reference():
    """ numbers_before, link_numbers and split_at_numbers on layouts of exact values. """
    if not library_has("hw_link_numbers"):
        pytest.skip("library without the harness")
    import types
    from seedsigner.helpers.handwriting import numbers
    from seedsigner.helpers.handwriting.boxes import Box
    from seedsigner.helpers.handwriting.detector import Detection
    rng = np.random.default_rng(111)

    def box(a0, a1, c, h):
        b = Box.__new__(Box)
        b.ux, b.uy, b.score, b.a0, b.a1, b.c, b.h, b.pixels = 1.0, 0.0, 1.0, a0, a1, c, h, int(rng.integers(1, 300))
        return b

    d = Digest()
    for i in range(150):
        rows = int(rng.integers(3, 14))
        nums = [box(10.0, 16.0, 10.0 + 12 * r, 6.0) for r in range(rows)]
        words = [box(float(rng.integers(18, 40)), float(rng.integers(50, 90)), 10.0 + 12 * r + float(rng.integers(-8, 8)) / 4,
                     float(rng.integers(5, 10))) for r in range(rows) if rng.random() < 0.85]
        det = Detection.__new__(Detection)
        det.maps = (rng.integers(-256, 256, (11, 192, 144)) / 64).astype(np.float32)
        det.channels = types.SimpleNamespace(link=9)
        d.add([numbers.numbers_before(words, nums), sorted(numbers.link_numbers(det, words, nums))])
        d.add([[b.a0, b.a1, b.pixels] for b in numbers.split_at_numbers(words + [box(5.0, 40.0, 10.0, 7.0)], nums)])
    check("numbers", d.hexdigest())


def test_check_code_reference():
    """ The check code (parity, syndromes, decoding) and the reading of a code line (probabilities, top, margins). """
    if not library_has("hw_cc_decode"):
        pytest.skip("library without the harness")
    import random
    from embit import bip39
    from seedsigner.helpers.handwriting import checkcode
    rand = random.Random(112)
    d = Digest()
    for _ in range(300):
        n = rand.choice([12, 18, 24])
        words = bip39.mnemonic_from_bytes(bytes(rand.getrandbits(8) for _ in range(n * 4 // 3))).split()
        code = checkcode.encode(words)
        read = list(words)
        read[rand.randrange(n)] = rand.choice(bip39.WORDLIST)
        d.add([code, checkcode.agrees(words, code), repr(checkcode.suggest(read, code))])
    rng = np.random.default_rng(112)
    for i in range(60):
        lp = outputs(rng, 38 if i % 2 else 37, int(rng.integers(6, 70)))
        reading = checkcode.CodeReading(lp)
        d.add([repr(reading.top(5)), reading.probabilities([reading.text, "GHJKMN"]),
               list(reading.margins(-rng.integers(0, 4000, 2048).astype(np.float32) / 64))])
    check("check_code/" + numpy_key(), d.hexdigest())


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
