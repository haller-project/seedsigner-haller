"""
    Unit tests of the pure functions of the harness, on boxes and images
    built by hand: geometry (boxes), grouping into lines, rows and grids
    (grouping), numbers and slots anchored on them (numbers), extension of a
    line by its ink (ink) and fit of a fingerprint line (fingerprint_lines).
    Distances are in output pixels; boxes run along x (text direction 0).
"""
import math
import types

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
ImageDraw = pytest.importorskip("PIL.ImageDraw")

from seedsigner.helpers.handwriting import boxes, fingerprint_lines, grouping, ink, numbers  # noqa: E402
from seedsigner.helpers.handwriting import settings as S  # noqa: E402
from seedsigner.helpers.handwriting.channels import HALLER_1  # noqa: E402


def box(a0, a1, c, h=10.0, pixels=100, angle=0.0):
    b = object.__new__(boxes.Box)
    b.ux, b.uy = math.cos(angle), math.sin(angle)
    b.a0, b.a1, b.c, b.h = float(a0), float(a1), float(c), float(h)
    b.score, b.pixels = 0.9, pixels
    return b


class Identity:
    """ Detection whose output pixels are the pixels of the photo. """
    def to_photo(self, points):
        return [(float(x), float(y)) for x, y in points]


# ---------- geometry

def test_quad_and_point_follow_the_text_direction():
    assert box(10, 30, 5, h=4).quad() == [(10, 3), (30, 3), (30, 7), (10, 7)]
    upright = box(10, 30, 5, h=4, angle=math.pi / 2)
    x, y = upright.point(10, 5)
    assert (x, y) == pytest.approx((-5, 10))


def test_merge_extends_the_first_box_only():
    a, b = box(0, 10, 0, pixels=100), box(20, 30, 10, h=12, pixels=300)
    a.merge(b)
    assert (a.a0, a.a1, a.c, a.h, a.pixels) == (0, 30, 7.5, 12, 400)
    assert (b.a0, b.a1, b.pixels) == (20, 30, 300)


def test_part_keeps_its_share_of_the_kernel():
    b = box(0, 100, 0, pixels=100)
    p = b.part(25, 75)
    assert (p.a0, p.a1, p.pixels) == (25, 75, 50) and (b.a0, b.pixels) == (0, 100)
    assert type(p) is boxes.Box and p.ink is None


def test_covers_stacked_and_row_bounds():
    line = box(0, 100, 0)
    assert boxes.covers(line, (101, 5)) and not boxes.covers(line, (105, 0)) and not boxes.covers(line, (50, 7))
    assert boxes.stacked(box(0, 10, 0), box(2, 12, 0)) and not boxes.stacked(box(0, 10, 0), box(9, 20, 0))
    b = box(100, 150, 50)
    others = [box(20, 80, 52), box(200, 260, 48), box(160, 170, 80)]
    assert boxes.row_bounds(b, others) == (80, 200)
    assert boxes.row_bounds(b, others, following=180) == (80, 175)


def test_column_at_edge():
    assert boxes.column_at_edge([box(0, 50, c) for c in (10, 30, 50)], (200, 60))
    assert not boxes.column_at_edge([box(0, 50, c) for c in (20, 30, 40)], (200, 60))


def test_slanted_box_follows_its_slope():
    fitted = boxes.SlantedBox.of(box(0, 100, 50), 0.0, 100.0, 50.0, 0.1)
    (x0, y0), (x1, y1) = fitted.quad((0.0, 0.0, 0.0))[:2]
    assert (x0, y0, x1, y1) == pytest.approx((0, 45, 100, 55))
    assert type(fitted.copy()) is boxes.Box


# ---------- grouping

def test_group_lines_splits_columns_at_a_corridor_and_merges_pieces():
    columns = grouping.group_lines([box(a, a + 50, c) for a in (0, 100) for c in (0, 20, 40)])
    assert [len(c) for c in columns] == [3, 3]
    (line,), = grouping.group_lines([box(0, 20, 0), box(25, 50, 1)])
    assert (line.a0, line.a1) == (0, 50)


def test_split_row_and_piece_count():
    row = [box(60, 80, 0), box(0, 20, 0), box(25, 40, 0)]
    pieces = grouping.split_row(row, S.GRID_WORD_GAP, 10.0)
    assert [(p.a0, p.a1) for p in pieces] == [(0, 40), (60, 80)]
    assert grouping.piece_count(sorted([box(60, 80, 0), box(0, 20, 0), box(25, 40, 0)], key=lambda b: b.a0), 10.0) == 2


def test_rows_across_follow_the_mean_line():
    rows = grouping.rows_across([box(0, 20, c) for c in (0, 3, 20, 22, 40)], 10.0)
    assert [len(r) for r in rows] == [2, 2, 1]


def test_grid_columns_of_words_written_in_rows():
    words = [box(a0, a1, c) for c in (0, 20, 40) for a0, a1 in ((0, 40), (55, 95))]
    grid = grouping.grid_columns(words)
    assert [len(c) for c in grid] == [3, 3] and [b.a0 for b in grid[1]] == [55, 55, 55]
    assert words[0].a1 == 40                     # the boxes given are not merged
    assert grouping.grid_columns([w for w in words if not (w.c == 20 and w.a0 == 55)]) is None


def test_closes_a_corridor():
    assert grouping.closes([(0, 100)], 40, 60, 10.0)
    assert not grouping.closes([], 40, 60, 10.0)
    assert not grouping.closes([(0, 45)], 40, 60, 10.0)


def test_double_lines():
    lines = [box(0, 100, c) for c in (0, 20, 40)]
    apart = [box(a0, a1, c) for c in (0, 20, 40) for a0, a1 in ((0, 30), (60, 100))]
    close = [box(a0, a1, c) for c in (0, 20, 40) for a0, a1 in ((0, 50), (52, 100))]
    assert grouping.double_lines([lines], apart)
    assert not grouping.double_lines([lines], close)


# ---------- numbers and anchored slots

def test_split_at_numbers():
    pieces = numbers.split_at_numbers([box(0, 100, 0)], [box(48, 52, 0)])
    assert [(p.a0, p.a1, p.pixels) for p in pieces] == [(0, 48, 48), (52, 100, 48)]


def test_numbers_before_their_words():
    words = [box(12, 60, c) for c in (0, 20, 40)]
    assert numbers.numbers_before(words, [box(0, 8, c, h=8) for c in (0, 20, 40)])
    assert not numbers.numbers_before(words, [box(0, 8, c, h=8) for c in (0, 20)])


def test_candidate_orders_and_order_by_numbers():
    assert numbers.candidate_orders([[box(0, 50, 0), box(0, 50, 20)], [box(100, 150, 0), box(100, 150, 20)]]) == \
        [[0, 1, 2, 3], [0, 2, 1, 3]]
    assert numbers.candidate_orders([[box(0, 50, c) for c in (0, 20, 40)]]) == [[0, 1, 2]]
    orders = [[0, 1, 2, 3], [3, 2, 1, 0]]
    sure = {k: np.eye(S.MAX_NUMBER)[k] for k in range(4)}
    assert numbers.order_by_numbers(orders, sure) == [orders[0]]
    assert numbers.order_by_numbers(orders, {k: sure[k] for k in range(2)}) is None


def numbered(missing=(), written=-10.0):
    """ A column of 12 numbers, each with its word on its line but those of `missing`; word map at `written`. """
    det = types.SimpleNamespace(maps=np.full((11, 300, 300), written, np.float32), channels=HALLER_1)
    nums = [box(0, 8, 20 * i + 10, h=8) for i in range(12)]
    words = [box(12, 60, 20 * i + 10) for i in range(12) if i not in missing]
    return det, words, nums


def test_anchored_slots_one_word_per_number():
    det, words, nums = numbered()
    found = numbers.anchored_slots(det, words, nums)
    assert found.count == 12 and found.orders == [list(range(12))] and not found.synthetic
    assert [len(c) for c in found.columns] == [12] and found.numbers[3].c == nums[3].c   # (a copy of the number)
    slot = found.columns[0][0]
    assert slot.a0 == pytest.approx(8 + S.NUMBER_WORD_GAP * 8) and slot.ink == 48
    assert words[0].a0 == 12                      # the words given are not changed


def test_anchored_slots_empty_slot():
    det, words, nums = numbered(missing=(5,))
    assert numbers.anchored_slots(det, words, nums) is None    # 11 written, slot 5 empty: no order reads them first
    det, words, nums = numbered(missing=(5,), written=10.0)
    found = numbers.anchored_slots(det, words, nums)
    assert found.count == 12 and found.synthetic == {5}


# ---------- ink

def test_follow_strokes():
    inked = np.array([0, 1, 1, 0, 0, 1, 0, 0, 0, 1], bool)
    assert ink.follow_strokes(inked, np.zeros(10, bool), 1, 2, 3) == (1, 5)
    dark = np.zeros(10, bool)
    dark[4] = True
    assert ink.follow_strokes(inked, dark, 1, 2, 3) == (1, 2)


def strokes(points, size=(400, 100)):
    """ White page with vertical strokes 8 px high centered on the points (x, y). """
    im = Image.new("L", size, 235)
    d = ImageDraw.Draw(im)
    for x, y in points:
        d.rectangle((x, round(y) - 4, x + 1, round(y) + 4), fill=30)
    return im


def test_ink_extend_default_gap_is_ink_gap():
    im = strokes([(x, 50) for x in range(100, 200, 4)])
    line = box(140, 170, 50)
    ink.ink_extend(ink.InkReach(im, Identity(), 235), [[line]], [line])
    assert line.a0 < 105 and line.a1 > 195


# ---------- fingerprint lines

def test_fit_follows_a_slanted_line():
    im = strokes([(x, 50 + 0.1 * (x - 200)) for x in range(104, 297, 4)])
    fitted = fingerprint_lines.fit(ink.InkReach(im, Identity(), 235), box(100, 300, 50))
    assert isinstance(fitted, boxes.SlantedBox) and fitted.k == pytest.approx(0.1, abs=0.02)


def test_fit_keeps_a_level_line_as_it_is():
    line = box(100, 300, 50)
    im = strokes([(x, 50) for x in range(104, 297, 4)])
    assert fingerprint_lines.fit(ink.InkReach(im, Identity(), 235), line) is line


def test_spare_lines_of_two_columns():
    assert fingerprint_lines.spare_lines([[1] * 7, [1] * 6]) == [(0, 0), (0, 6)]
    assert fingerprint_lines.spare_lines([[1] * 6, [1] * 7]) == [(1, 6), (1, 0)]
