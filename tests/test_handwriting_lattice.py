"""
The frames of the CTC lattice of a fingerprint line run in the handwriting
library (native.hw_fp_lattice, fingerprint.NATIVE_LATTICE): the results are
those of the numpy steps (fingerprint.Lattice.step, kept as the reference) bit
for bit, for the forward pass and for the digit probabilities, including the
degenerate lattices (lines of blanks only, no frame, a single prefix), and the
numpy steps are used when the option is off or the library is older.
"""
import os
import types

import pytest

np = pytest.importorskip("numpy")  # in the Raspi requirements only
if not isinstance(np, types.ModuleType):  # replaced by a mock in tests/base.py
    pytest.skip("numpy is not installed", allow_module_level=True)

from seedsigner.helpers.handwriting import fingerprint, native
from seedsigner.helpers.handwriting.word_model import ALPHABET, NUM_CLASSES

try:
    native.load()
except native.LibraryNotBuilt:
    if os.environ.get("CI"):
        raise
    pytest.skip("C library not built (make -C src/seedsigner/helpers/handwriting/native)", allow_module_level=True)



def random_log_probs(rng, frames: int) -> np.ndarray:
    """ Random frame outputs over every class, the blank favoured by a random offset. """
    z = rng.normal(0, 3, (NUM_CLASSES, frames))
    z[0] += rng.normal(1, 2)
    return (z - np.log(np.exp(z).sum(0, keepdims=True))).astype(np.float32)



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



def outputs(lp: np.ndarray, masks: np.ndarray, native_lattice: bool, monkeypatch) -> list:
    """ Every quantity computed by the lattice for the line `lp`, with the C frames or the numpy steps. """
    monkeypatch.setattr(fingerprint, "NATIVE_LATTICE", native_lattice)
    every = np.ones((1, fingerprint.LENGTH, 16), bool)
    results = list(fingerprint.digit_posteriors(lp))
    results += list(fingerprint.digit_posteriors(lp, length=7))
    results += list(fingerprint.digit_posteriors(lp, prefixes=("",), length=9))
    results.append(fingerprint.forward(lp, masks))
    results.append(fingerprint.forward(lp, every))
    results.append(fingerprint.forward(lp, masks, prefixes=("", "ga", "g")))
    reading = fingerprint.FingerprintReading(lp, shifts=True)
    results += [reading.log_likelihood, reading.digits, reading.probabilities(["5da096c9", "00000000"])]
    return results



def assert_identical(a: list, b: list):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        x, y = np.asarray(x), np.asarray(y)
        assert x.dtype == y.dtype and x.shape == y.shape
        assert np.array_equal(x, y, equal_nan=True), float(np.nanmax(np.abs(x - y)))



def test_native_lattice_on_by_default():
    assert fingerprint.NATIVE_LATTICE is True
    assert hasattr(native.load(), "hw_fp_lattice")



def test_native_lattice_bit_identical_on_random_lines(monkeypatch):
    """ 80 random lines of 1 to 120 frames, 1 to 6 candidate fingerprints; every 7th line of blanks only, whose
    scale falls to zero (log-likelihood -inf). """
    rng = np.random.default_rng(4567)
    for trial in range(80):
        frames = int(rng.integers(1, 121))
        lp = random_log_probs(rng, frames)
        if trial % 7 == 0:
            lp[:] = -60.0
            lp[0] = 0.0
        masks = fingerprint.string_masks(["".join(rng.choice(list(fingerprint.HEX), 8))
                                          for _ in range(int(rng.integers(1, 7)))])
        assert_identical(outputs(lp, masks, False, monkeypatch), outputs(lp, masks, True, monkeypatch))



def test_native_lattice_bit_identical_on_written_lines(monkeypatch):
    """ Lines that read a fingerprint, with a prefix, a digit missed or a digit too many. """
    masks = fingerprint.string_masks(["5da096c9", "da096c9a", "1b2c3d4e"])
    for text in ("5da096c9", "fp5da096c9", "xfp:5da096c9", "da096c9", "5da0966c9", "aaaaaaaa"):
        lp = frames_of(text.replace(":", ""))
        assert_identical(outputs(lp, masks, False, monkeypatch), outputs(lp, masks, True, monkeypatch))



def test_native_lattice_without_frames(monkeypatch):
    """ A line without a frame: the numpy steps (nothing to run), the same results with the option on. """
    empty = np.zeros((NUM_CLASSES, 0), np.float32)
    masks = fingerprint.string_masks(["5da096c9", "1b2c3d4e"])
    results = {}
    for native_lattice in (False, True):
        monkeypatch.setattr(fingerprint, "NATIVE_LATTICE", native_lattice)
        results[native_lattice] = [fingerprint.forward(empty, masks), *fingerprint.digit_posteriors(empty)]
        assert np.all(np.isneginf(results[native_lattice][0]))
    assert_identical(results[False], results[True])



def test_native_lattice_reads_the_written_fingerprint():
    """ Reference values: a line reading 5da096c9 gives that fingerprint nearly all the probability, any other
    almost none, and the digit probabilities are those of the digits written. """
    reading = fingerprint.FingerprintReading(frames_of("5da096c9"), shifts=False)
    assert reading.text == "5da096c9"
    assert np.allclose(reading.digits.sum(1), 1.0)
    assert reading.digits[np.arange(8), [fingerprint.HEX.index(c) for c in "5da096c9"]].min() > 0.999
    right, wrong = reading.probabilities(["5da096c9", "5da096c8"])
    assert right > 0.999 and wrong < 1e-6



def test_numpy_steps_with_an_older_library(monkeypatch):
    """ A library without hw_fp_lattice (built before it) leaves the numpy steps in use, same results. """
    lp = frames_of("5da096c9")
    masks = fingerprint.string_masks(["5da096c9", "1b2c3d4e"])
    expected = outputs(lp, masks, False, monkeypatch)

    class Older:
        def __getattr__(self, name):
            raise AttributeError(name)

    monkeypatch.setattr(native, "load", lambda: Older())
    assert_identical(outputs(lp, masks, True, monkeypatch), expected)
