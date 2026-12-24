"""
    The setting check_order: a reading that may be out of order says so (caveat of an ambiguous order, every word
    uncertain), with the same words, and nothing else changes. Off by default. The pages are drawn here.
"""
import ctypes
import dataclasses

from PIL import Image, ImageDraw, ImageFont

WORDS = "raise parade price never faculty science talk amused enroll life embark book".split()


def page(places) -> Image.Image:
    """ (text, x, y) written on a sheet. """
    sheet = Image.new("L", (900, 1200), 235)
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(44)
    for text, x, y in places:
        draw.text((x, y), text, fill=40, font=font)
    return sheet


def column(lines, x=250, step=80):
    return [(line, x, 80 + step * i) for i, line in enumerate(lines)]


def read(bench, photo, **settings):
    """ (the reading with the setting off, with it on), the words, verification and candidates the same """
    bench.set()
    off, _ = bench.read(photo)
    bench.set(check_order=1, **settings)
    try:
        on, _ = bench.read(photo)
    finally:
        bench.set()
    assert off.words and on.words == off.words and on.checksum_valid == off.checksum_valid
    assert on.verified == off.verified and on.fingerprint == off.fingerprint and on.check_code == off.check_code
    return off, on


def order_doubt(reading) -> bool:
    from seedsigner.helpers.haller import _native
    return bool(_native.load().haller_order_doubt(ctypes.byref(_native.Result.from_buffer_copy(reading._result))))


def in_doubt(reading) -> bool:
    from seedsigner.helpers.haller import Caveat
    assert order_doubt(reading) == (reading.caveat is Caveat.AMBIGUOUS_ORDER)   # (no page here has an earlier caveat)
    return order_doubt(reading) and len(reading.doubtful) == len(reading.words)


def test_off_by_default(bench):
    assert bench.settings()["check_order"] == 0 and bench.settings()["edge_gap"] == 0


def test_a_plain_list_is_not_in_doubt(bench):
    off, on = read(bench, page(column(WORDS)))
    assert list(off.words) == WORDS
    assert on.caveat is off.caveat and on.doubtful == off.doubtful and on.status is off.status


def test_a_line_that_is_no_word_taken_for_the_last_one(bench):
    """ Eleven words and a line of digits: twelve lines, the words after the missing one are one rank too early. """
    off, on = read(bench, page(column(WORDS[:5] + WORDS[6:] + ["1977-2031"])))
    assert len(on.words) == 12 and not in_doubt(off) and in_doubt(on)


def test_the_doubt_is_told_beside_an_earlier_caveat(bench):
    """ The card also cut at the edge of the photo: that caveat comes first, and the doubt on the order still shows. """
    from seedsigner.helpers.haller import Caveat, _native
    _, on = read(bench, page(column(WORDS[:5] + WORDS[6:] + ["1977-2031"])))
    result = _native.Result.from_buffer_copy(on._result)
    result.state[15] = 1   # cut_across, of the private state (haller.c)
    cut = dataclasses.replace(on, _result=bytes(result)).confirm(0, on.words[0])
    assert cut.caveat is Caveat.CARD_AT_EDGE and order_doubt(cut)
    for k in range(1, 12):
        cut = cut.confirm(k, cut.words[k])
    assert not order_doubt(cut)   # every word confirmed at its place


def test_two_columns_read_as_one_list(bench):
    """ Two close columns, the second one half a row lower: one line per row, the columns interleaved.
        Seen only with the setting edge_gap, off by default. """
    left = [(w, 250, 80 + 120 * i) for i, w in enumerate(WORDS[:6])]
    right = [(w, 390, 140 + 120 * i) for i, w in enumerate(WORDS[6:])]
    sheet = page(left + right)
    assert not in_doubt(read(bench, sheet)[1])
    off, on = read(bench, sheet, edge_gap=1.0)
    assert len(on.words) == 12 and list(on.words) != WORDS and in_doubt(on)
