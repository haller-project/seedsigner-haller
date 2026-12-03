"""
    A fingerprint line that contradicts every seed compared leaves every word
    uncertain, whatever path of the search found it (
    ): a line accepted on the strict thresholds (by
    the fingerprint channel or among the lines outside the words), a line
    checked as an optional fingerprint on the loose margin (one crop or
    trimmed crops), a fingerprint hypothesis. The safety of a reading does not
    depend on the detector that found the line.
"""
import os
import types

import pytest

np = pytest.importorskip("numpy")  # in the Raspi requirements only
if not isinstance(np, types.ModuleType):  # replaced by a mock in tests/base.py
    pytest.skip("numpy is not installed", allow_module_level=True)

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from seedsigner.helpers.handwriting import native  # noqa: E402
from seedsigner.helpers.handwriting.channels import HALLER_1  # noqa: E402

try:
    native.load()
except native.LibraryNotBuilt:
    if os.environ.get("CI"):
        raise
    pytest.skip("C library not built (make -C src/seedsigner/helpers/handwriting/native)", allow_module_level=True)

FONT_PATH = os.path.join(os.path.dirname(__file__), "..", "src", "seedsigner", "resources", "fonts",
                         "OpenSans-Regular.ttf")
WORDS = ["abandon"] * 11 + ["about"]   # fingerprint 73c5da0a
WRONG = "0f1e2d3c"



def crop(text: str) -> Image.Image:
    font = ImageFont.truetype(FONT_PATH, 40)
    image = Image.new("L", (40 + 26 * len(text), 70), 200)
    ImageDraw.Draw(image).text((20, 5), text, fill=40, font=font)
    return image



def layout_with_fingerprint(path: str):
    from seedsigner.helpers.handwriting.page import WordLayout
    crops = [crop(w) for w in WORDS]
    layout = WordLayout("list", len(WORDS), [list(range(len(WORDS)))], 1,
                        lambda k, variant=0: crops[k] if variant == 0 else None, lambda k: [(0, 0)] * 4)
    layout.lengths = [0.6 * len(w) for w in WORDS]
    layout.fingerprint = crop(WRONG)
    layout.fingerprint_optional = path in ("loose", "loose_single")
    layout.fingerprint_single = path == "loose_single"
    layout.fingerprint_hypothesis = path == "hypothesis"
    return layout



@pytest.mark.parametrize("path", ["strict", "loose", "loose_single", "hypothesis"])
def test_mismatching_fingerprint_leaves_every_word_uncertain(monkeypatch, path):
    import seedsigner.helpers.handwriting as hw
    from seedsigner.helpers.handwriting import settings as S
    from seedsigner.helpers.handwriting.page import WordsNotFound

    def find(image, step, crossed=False, **_):
        if crossed:
            raise WordsNotFound("no word crossed out")
        return layout_with_fingerprint(path)
    monkeypatch.setattr(hw.detector, "find_words", find)
    # the layout is given: reading in Python, as with a detector of the Haller-1 channels, whatever the detector shipped
    monkeypatch.setattr(hw.detector, "channels", lambda: HALLER_1)
    reading = hw.read_seed(Image.new("L", (10, 10)))
    assert reading.fingerprint is not None and reading.fingerprint.status == "mismatch"
    assert not reading.verified
    assert reading.trust().level <= S.TRUST_LOW
    assert len(reading.analyze().uncertain) == len(WORDS)

