"""
    Reading in C (native/hw_read.c): the settings given to the library are generated
    from native/hw_settings.py and read again at every call; the reading of a line as a fingerprint or a check code is
    that of the library (identical to the Python it replaced on the photos of the regression bench and the POC
    pages, the private benches).
"""
import numpy as np
from PIL import Image

from seedsigner.helpers.handwriting import code_lines, context, line_roles, reading, settings
from seedsigner.helpers.handwriting.native import hw_settings


def test_settings_header_up_to_date():
    with open(hw_settings.HEADER_PATH) as f:
        assert f.read() == hw_settings.header(), "run python -m seedsigner.helpers.handwriting.native.hw_settings"


def test_settings_read_at_every_call(monkeypatch):
    assert context.context().settings.same_line == settings.SAME_LINE
    monkeypatch.setattr(settings, "SAME_LINE", 0.61)
    assert context.context().settings.same_line == 0.61


def test_integer_setting_refuses_a_fraction(monkeypatch):
    monkeypatch.setattr(settings, "MIN_GROUP_WORDS", 3.5)
    try:
        hw_settings.fill()
    except ValueError:
        return
    raise AssertionError("MIN_GROUP_WORDS = 3.5 accepted")


def _line(text_width: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    a = np.full((40, 260), 235, np.uint8)
    for x in range(10, 10 + text_width, 7):
        y = int(rng.integers(12, 18))
        a[y:y + 14, x:x + 3] = 20
    return Image.fromarray(a)


def test_line_outputs_kept_once_per_crop():
    reading.clear_caches()
    crop = _line(200, 1)
    first = context.line_outputs(crop)
    again = context.line_outputs(Image.fromarray(np.asarray(crop).copy()))
    assert first[0].tobytes() == again[0].tobytes() and first[1].tobytes() == again[1].tobytes()
    assert context.line_outputs(Image.new("L", (60, 30), 235)) is None


def test_line_judges_run_on_blank_and_written_lines():
    reading.clear_caches()
    assert line_roles.line_llr(Image.new("L", (60, 30), 235)) is None
    calls = []
    llr = line_roles.line_llr(_line(200, 2), lambda: calls.append(1))
    assert isinstance(llr, float) and calls == [1]
    found, llr = code_lines.read_code_line(Image.new("L", (60, 30), 235))
    assert found is None and llr == -np.inf
    found, llr = code_lines.read_code_line(_line(30, 3))   # ink shorter than CODE_MIN_LENGTH heights: not read
    assert found is None
