"""
    Grouping of the word boxes of a document into lines and columns: columns
    separated by an empty corridor (group_lines), grids of words written in
    rows (grid_columns, aligned_columns), words written one after the other
    along rows (row_words), lists whose corridor is closed by a title or a
    fingerprint across the columns (bridged_columns), and the test of lines
    holding two words apart (double_lines). Columns are lists of lines, top to
    bottom; a line is a Box. The functions that merge boxes work on copies,
    except group_lines, which merges the boxes it is given.
"""
from __future__ import annotations

import ctypes
import math

import numpy as np

from . import native, page
from . import settings as S
from .boxes import Box, copies, covers, median_height, stacked
from .preprocess import NUMPY_2

Columns = list  # list[list[Box]]: columns of lines, top to bottom



def word_count(columns: Columns) -> int:
    return sum(len(c) for c in columns)


def valid_count(n: int) -> bool:
    return n in page.SEED_LENGTHS



def group_lines(boxes: list[Box]) -> Columns:
    """
        Columns of lines, lines top to bottom: boxes merged (in place) when on
        the same line and not stacked; columns separated by an empty corridor
        of COLUMN_GAP heights. By the handwriting library (hw_group_lines),
        which replays the merges on the fields of the boxes; the merged boxes
        get their new fields here, as Box.merge would have set them.
    """
    if not boxes:
        return []
    n = len(boxes)
    f = np.array([(b.a0, b.a1, b.c, b.h) for b in boxes], np.float64).T.copy()
    px = np.array([b.pixels for b in boxes], np.int64)
    before = px.copy()
    heads, lengths = np.empty(n * n + 1, np.int32), np.empty(n, np.int32)
    work = np.empty(32 * n + 64, np.uint8)
    lib = native.load()
    count = lib.hw_group_lines(n, f[0].ctypes.data, f[1].ctypes.data, f[2].ctypes.data, f[3].ctypes.data,
                               px.ctypes.data, S.COLUMN_GAP, S.SAME_WORD, S.SAME_LINE, heads.ctypes.data,
                               lengths.ctypes.data, work.ctypes.data, work.nbytes)
    if count < 0:
        raise RuntimeError("hw_group_lines failed")
    a0, a1, c, h, pixels = f[0].tolist(), f[1].tolist(), f[2].tolist(), f[3].tolist(), px.tolist()
    for i in np.nonzero(px != before)[0].tolist():   # boxes that took others in (Box.merge)
        b = boxes[i]
        b.a0, b.a1, b.c, b.h, b.pixels = a0[i], a1[i], c[i], h[i], pixels[i]
    out, at = [], 0
    for length in lengths[:count].tolist():
        out.append([boxes[k] for k in heads[at:at + length].tolist()])
        at += length
    return out



def rows_across(boxes: list[Box], h: float) -> list[list[Box]]:
    """
        Rows of boxes across the whole document, top to bottom: a box joins
        the row above it if it is within SAME_LINE heights of its mean center
        line.
    """
    ordered = sorted(boxes, key=lambda b: b.c)
    if not ordered:
        return []
    # by the handwriting library (hw_rows_across): the mean of a row as numpy computes it
    c = np.ascontiguousarray([b.c for b in ordered], np.float64)
    bh = np.ascontiguousarray([b.h for b in ordered], np.float64)
    row = np.empty(len(ordered), np.int32)
    count = native.load().hw_rows_across(c.ctypes.data, bh.ctypes.data, len(ordered), float(h), S.SAME_LINE,
                                         NUMPY_2, row.ctypes.data)
    rows = [[] for _ in range(count)]
    for b, r in zip(ordered, row.tolist()):
        rows[r].append(b)
    return rows



def split_row(row: list[Box], gap: float, h: float) -> list[Box]:
    """
        Boxes of a row along the text, merged (in place) into pieces unless
        separated by more than `gap` heights `h` or stacked. By the
        handwriting library (hw_split_row), the merged boxes getting their new
        fields here.
    """
    return _merged(row, lambda lib, n, f, px, heads, work: lib.hw_split_row(
        n, f[0].ctypes.data, f[1].ctypes.data, f[2].ctypes.data, f[3].ctypes.data, px.ctypes.data, float(gap),
        float(h), heads.ctypes.data, work.ctypes.data))



def _merged(boxes: list[Box], run) -> list[Box]:
    """ The boxes heading the groups of `boxes` made by `run` (a function of the library merging their fields in
    place), the merged ones updated as Box.merge does. """
    n = len(boxes)
    f = np.array([(b.a0, b.a1, b.c, b.h) for b in boxes], np.float64).reshape(n, 4).T.copy()
    px = np.array([b.pixels for b in boxes], np.int64)
    before = px.copy()
    heads, work = np.empty(n + 1, np.int32), np.empty(2 * n + 1, np.int32)
    count = run(native.load(), n, f, px, heads, work)
    for i in np.nonzero(px != before)[0].tolist():
        boxes[i].a0, boxes[i].a1, boxes[i].c, boxes[i].h, boxes[i].pixels = \
            float(f[0, i]), float(f[1, i]), float(f[2, i]), float(f[3, i]), int(px[i])
    return [boxes[k] for k in heads[:count].tolist()]



def piece_count(row: list[Box], h: float) -> int:
    """ Pieces of a row (boxes sorted along the text) split where the gap exceeds GRID_WORD_GAP heights. """
    return 1 + sum(b.a0 - a.a1 > S.GRID_WORD_GAP * h for a, b in zip(row, row[1:]))



def grid_columns(boxes: list[Box]) -> Columns | None:
    """
        Columns of a grid of words written in rows, however close the columns:
        rows of boxes on the same line, split into words where the gap exceeds
        GRID_WORD_GAP heights. Every row holds the same number m >= 2 of words
        except a shorter last row, at least MIN_GRID_ROWS_SHARE of them in
        full, and the columns do not overlap along the rows. None otherwise.
        By the handwriting library (hw_grid_columns), on copies of the boxes.
    """
    if len(boxes) < 4:
        return None
    boxes = copies(boxes)
    n = len(boxes)
    f = np.array([(b.a0, b.a1, b.c, b.h) for b in boxes], np.float64).T.copy()
    px = np.array([b.pixels for b in boxes], np.int64)
    before = px.copy()
    cells, rows = np.empty(n * n + 1, np.int32), ctypes.c_int32()
    work = np.empty(56 * n + 128, np.uint8)
    m = native.load().hw_grid_columns(n, f[0].ctypes.data, f[1].ctypes.data, f[2].ctypes.data, f[3].ctypes.data,
                                      px.ctypes.data, S.GRID_WORD_GAP, S.MIN_GRID_ROWS_SHARE, S.SAME_LINE, NUMPY_2,
                                      cells.ctypes.data, ctypes.byref(rows), work.ctypes.data, work.nbytes)
    if m < 0:
        raise RuntimeError("hw_grid_columns failed")
    if m == 0:
        return None
    for k in np.nonzero(px != before)[0].tolist():
        boxes[k].a0, boxes[k].a1, boxes[k].c, boxes[k].h, boxes[k].pixels = \
            float(f[0, k]), float(f[1, k]), float(f[2, k]), float(f[3, k]), int(px[k])
    grid = cells[:rows.value * m].reshape(rows.value, m).tolist()
    return [[boxes[r[j]] for r in grid if r[j] >= 0] for j in range(m)]



def aligned_columns(boxes: list[Box]) -> Columns | None:
    """
        Columns of words written in rows with almost no space between the
        columns (a number written against the end of the word before it):
        the pieces of each row, split where the gap exceeds PIECE_GAP heights,
        start at the same places along the rows. A column starts where pieces
        of at least MIN_GRID_ROWS_SHARE of the rows start, sorted starts less
        than ALIGNMENT heights apart forming one place; every row fills the
        same number m >= 2 of columns except a shorter last row, and the words
        of each column are at least MIN_WORD_LENGTH heights long (a column of
        numbers apart from their words is not a column of words). A piece
        running over the start of the next column is cut there (Box.part).
        None otherwise. By the handwriting library (hw_aligned_columns), on
        copies of the boxes.
    """
    if len(boxes) < 4:
        return None
    boxes = copies(boxes)
    n = len(boxes)
    cap = n * (n + 2) + 8
    f = np.zeros((4, cap), np.float64)
    f[:, :n] = np.array([(b.a0, b.a1, b.c, b.h) for b in boxes], np.float64).T
    px = np.zeros(cap, np.int64)
    px[:n] = [b.pixels for b in boxes]
    before = px[:n].copy()
    origin = np.empty(cap, np.int32)
    cells, rows, records = np.empty(n * cap + 1, np.int32), ctypes.c_int32(), ctypes.c_int32()
    work = np.empty(96 * cap + 16 * n + 256, np.uint8)
    f0, f1, f2, f3 = (np.ascontiguousarray(f[k]) for k in range(4))
    m = native.load().hw_aligned_columns(n, cap, f0.ctypes.data, f1.ctypes.data, f2.ctypes.data, f3.ctypes.data,
                                         px.ctypes.data, origin.ctypes.data, S.PIECE_GAP, S.ALIGNMENT,
                                         S.MIN_GRID_ROWS_SHARE, S.MIN_CUT_LENGTH, S.MIN_WORD_LENGTH, S.SAME_LINE,
                                         NUMPY_2, cells.ctypes.data, ctypes.byref(rows), ctypes.byref(records),
                                         work.ctypes.data, work.nbytes)
    if m < 0:
        raise RuntimeError("hw_aligned_columns failed")
    if m == 0:
        return None
    objects = list(boxes)
    for r in range(n, records.value):   # pieces cut (Box.part: copies of the box they come from)
        objects.append(boxes[int(origin[r])].copy())
    changed = set(np.nonzero(px[:n] != before)[0].tolist()) | set(range(n, records.value))
    for r in changed:
        o = objects[r]
        o.a0, o.a1, o.c, o.h, o.pixels = float(f0[r]), float(f1[r]), float(f2[r]), float(f3[r]), int(px[r])
    grid = cells[:rows.value * m].reshape(rows.value, m).tolist()
    return [[objects[row[j]] for row in grid if row[j] >= 0] for j in range(m)]



def row_words(boxes: list[Box], chained: bool = False) -> list[list[Box]] | None:
    """
        Words written one after the other along a few rows, without columns
        ("wide toss supply version motor / pupil toy …"): rows of boxes on
        the same line, split into words where the gap exceeds GRID_WORD_GAP
        heights, read left to right, row after row. Every row but the last
        holds at least MIN_ROW_WORDS words and every word is at least
        MIN_ROW_WORD_LENGTH heights long. The rows, as lists of words, or None.
        With `chained`, the rows are followed from box to box (each box, from
        the start of the rows, joins the row whose last box is nearest across
        the text, within SAME_LINE heights and not stacked: slanted rows close
        to each other; rows top to bottom) and every box is a word. By the
        handwriting library (hw_row_words), on copies of the boxes.
    """
    if len(boxes) < S.MIN_ROW_WORDS:
        return None
    boxes = copies(boxes)
    n = len(boxes)
    f = np.array([(b.a0, b.a1, b.c, b.h) for b in boxes], np.float64).T.copy()
    px = np.array([b.pixels for b in boxes], np.int64)
    before = px.copy()
    words, lengths = np.empty(n + 1, np.int32), np.empty(n + 1, np.int32)
    work = np.empty(4 * n * n + 64 * n + 256, np.uint8)
    rows = native.load().hw_row_words(n, f[0].ctypes.data, f[1].ctypes.data, f[2].ctypes.data, f[3].ctypes.data,
                                      px.ctypes.data, bool(chained), S.MIN_ROW_WORDS, S.MIN_ROW_WORD_LENGTH,
                                      S.GRID_WORD_GAP, S.SAME_LINE, NUMPY_2, words.ctypes.data, lengths.ctypes.data,
                                      work.ctypes.data, work.nbytes)
    if rows < 0:
        raise RuntimeError("hw_row_words failed")
    if rows == 0:
        return None
    for k in np.nonzero(px != before)[0].tolist():
        boxes[k].a0, boxes[k].a1, boxes[k].c, boxes[k].h, boxes[k].pixels = \
            float(f[0, k]), float(f[1, k]), float(f[2, k]), float(f[3, k]), int(px[k])
    out, at = [], 0
    for length in lengths[:rows].tolist():
        out.append([boxes[k] for k in words[at:at + length].tolist()])
        at += length
    return out



def word_columns(boxes: list[Box]) -> Columns | None:
    """
        Columns of the words of `boxes` as the search makes them without
        numbers: lines in columns (group_lines), or else a grid of words
        written in rows (grid_columns, aligned_columns), if one of them has a
        valid number of words; None otherwise.
    """
    columns = group_lines(copies(boxes))
    if valid_count(word_count(columns)):
        return columns
    for other in (grid_columns(boxes), aligned_columns(boxes)):
        if other is not None and valid_count(word_count(other)):
            return other
    return None



def bridged_columns(boxes: list[Box]) -> tuple[Columns, list[list[Box]]] | None:
    """
        [2b] Columns of a list whose corridor between two columns is covered
        only by one or two rows at its start or end (a title or a fingerprint
        written across the columns: group_lines then finds a single column):
        the columns of the other boxes (group_lines, or grid_columns) if there
        are at least two of them, of a valid number of words, one of the rows
        left out overlaps a corridor between them, and the rows left out
        together close one of them (no gap of COLUMN_GAP heights left in it:
        the columns on either side are merged). The fewest rows left out first
        (the first, the last, then two): (those columns, the rows left out);
        None if no such set of rows is found. (r-title-over-columns-two-rows,
        s-24-words-code-and-fingerprint)
    """
    if len(boxes) < S.MIN_GROUP_WORDS + 1:
        return None
    h = median_height(boxes)
    rows = rows_across(boxes, h)
    n = len(rows)
    for removed in ([0], [n - 1], [0, 1], [n - 2, n - 1], [0, n - 1]):
        if n - len(set(removed)) < 2 or len(set(removed)) < len(removed):
            continue
        body = [b for i, row in enumerate(rows) if i not in removed for b in row]
        columns = group_lines(copies(body))
        if len(columns) < 2 or not valid_count(word_count(columns)):
            # columns too close for a corridor: a grid of words written in rows
            columns = grid_columns(body)
            if columns is None or not valid_count(word_count(columns)):
                continue
        corridors = [(max(b.a1 for b in columns[i]), min(b.a0 for b in columns[i + 1])) for i in range(len(columns) - 1)]
        if any(c1 <= c0 for c0, c1 in corridors):
            continue
        out = [b for i in removed for b in rows[i]]
        # a row of the end left out with one that overlaps a corridor need not overlap one itself (a short line under
        # the list, beside a fingerprint written across the columns)
        if any(b.a0 < c1 and b.a1 > c0 for i in removed for b in rows[i] for c0, c1 in corridors) \
                and any(closes([(b.a0, b.a1) for b in out], c0, c1, h) for c0, c1 in corridors):
            return columns, [rows[i] for i in removed]
    return None



def closes(spans: list[tuple[float, float]], c0: float, c1: float, h: float) -> bool:
    """
        True if the spans (along the text) leave no gap of COLUMN_GAP heights
        `h` or more inside the corridor (c0, c1): group_lines then merges the
        columns on either side.
    """
    edge, widest = c0, 0.0
    for a0, a1 in sorted(spans):
        if a1 <= c0 or a0 >= c1:
            continue
        widest, edge = max(widest, a0 - edge), max(edge, a1)
    return max(widest, c1 - edge) < S.COLUMN_GAP * h



def double_lines(columns: Columns, boxes: list[Box]) -> bool:
    """
        True if, in a column of at least MIN_COLUMN_LINES lines, at least
        DOUBLE_LINES_SHARE of the lines each hold two pieces (boxes of `boxes`
        on the line) separated by a gap of more than DOUBLE_LINES_GAP heights
        of the median box: words of two columns on one line.
        (r-double-lines)
    """
    if not boxes:
        return False
    h = median_height(boxes)
    for column in columns:
        if len(column) < S.MIN_COLUMN_LINES:
            continue
        double = 0
        for line in column:
            pieces = sorted((b for b in boxes if covers(line, b.center)), key=lambda b: b.a0)
            reach = -math.inf
            for b in pieces:
                if reach > -math.inf and b.a0 - reach > S.DOUBLE_LINES_GAP * h:
                    double += 1
                    break
                reach = max(reach, b.a1)
        if double >= S.DOUBLE_LINES_SHARE * len(column):
            return True
    return False
