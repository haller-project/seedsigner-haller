"""
    The progress of haller.read: one event at each change of stage, at the start of
    an attempt, when a document is found and after the first reading of each word; the bar alone at most every
    0.1 s; a fraction that never goes back and ends at 1. Needs a detector of reassigned channels (the C does not read
    the detector of Haller-1): skipped otherwise. The page is drawn here (capital letters, 12 numbered words).
"""
import pytest
from PIL import Image, ImageDraw, ImageFont


def engine_or_skip():
    from seedsigner.helpers.handwriting import detector
    if not detector.channels().reassigned:
        pytest.skip("the detector of the package is the one of Haller-1, not read by the C")
    from seedsigner.helpers import haller
    return haller


def page() -> Image.Image:
    words = ("ABANDON", "ABILITY", "ABLE", "ABOUT", "ABOVE", "ABSENT", "ABSORB", "ABSTRACT", "ABSURD", "ABUSE",
             "ACCESS", "ACCIDENT")
    im = Image.new("L", (480, 640), 235)
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=26)
    for i, w in enumerate(words):
        d.text((40, 30 + 48 * i), f"{i + 1}. {w}", fill=30, font=font)
    return im


def test_progress_events():
    haller = engine_or_skip()
    events = []
    reading = haller.read(page(), on_progress=events.append)
    assert events, "no event"
    fractions = [e.fraction for e in events]
    assert all(a <= b for a, b in zip(fractions, fractions[1:]))
    assert fractions[-1] == 1.0
    assert events[0].attempt == 1 and events[0].attempt_kind == "first"
    if reading.words:
        documents = [e.document for e in events if e.document is not None]
        assert documents and documents[-1].count == len(reading.words)
        read = {e.word for e in events if e.word is not None}
        assert read == set(range(len(reading.words)))
