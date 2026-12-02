"""
The CTC lattice of a fingerprint line, run by the handwriting library
(native.hw_fp_lattice, hw_fp_forward, hw_digit_posteriors), the reference of
the harness since 02/12/2026 (its numpy steps, against
which it was checked bit for bit, were removed): reference values on lines that
read a fingerprint, and the degenerate lattices (lines of blanks only, no
frame). The bits of its outputs are frozen in test_handwriting_harness_ref.py.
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



def test_native_lattice_on_by_default():
    assert fingerprint.NATIVE_LATTICE is True
    assert hasattr(native.load(), "hw_fp_lattice")



def test_lattice_without_frames_or_with_blanks_only():
    """ No frame, or blanks only (every other class at e^-1000, zero in double: the scale falls to zero):
    log-likelihood -inf, uniform digits, no error. """
    masks = fingerprint.string_masks(["5da096c9", "1b2c3d4e"])
    blanks = np.full((NUM_CLASSES, 30), -1000.0, np.float32)
    blanks[0] = 0.0
    for lp in (np.zeros((NUM_CLASSES, 0), np.float32), blanks):
        assert np.all(np.isneginf(fingerprint.forward(lp, masks)))
        log_likelihood, digits = fingerprint.digit_posteriors(lp)
        assert np.isneginf(log_likelihood) and np.all(digits == 1 / 16)



def test_lattice_on_random_lines():
    """ 80 random lines of 9 to 120 frames (room for 8 digits): finite outputs, digit probabilities summing to 1 at
    each position. """
    rng = np.random.default_rng(4567)
    for trial in range(80):
        lp = random_log_probs(rng, int(rng.integers(9, 121)))
        log_likelihood, digits = fingerprint.digit_posteriors(lp)
        assert np.isfinite(log_likelihood) and np.allclose(digits.sum(1), 1.0)
        assert np.all(np.isfinite(fingerprint.forward(lp, np.ones((3, fingerprint.LENGTH, 16), bool))))



def test_native_lattice_reads_the_written_fingerprint():
    """ Reference values: a line reading 5da096c9 gives that fingerprint nearly all the probability, any other
    almost none, and the digit probabilities are those of the digits written. """
    reading = fingerprint.FingerprintReading(frames_of("5da096c9"), shifts=False)
    assert reading.text == "5da096c9"
    assert np.allclose(reading.digits.sum(1), 1.0)
    assert reading.digits[np.arange(8), [fingerprint.HEX.index(c) for c in "5da096c9"]].min() > 0.999
    right, wrong = reading.probabilities(["5da096c9", "5da096c8"])
    assert right > 0.999 and wrong < 1e-6
