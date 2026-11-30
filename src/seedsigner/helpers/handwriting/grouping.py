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

import math

import numpy as np

from . import page
from . import settings as S
from .boxes import Box, copies, covers, median_height, stacked

Columns = list  # list[list[Box]]: columns of lines, top to bottom



def word_count(columns: Columns) -> int:
    return sum(len(c) for c in columns)


def valid_count(n: int) -> bool:
    return n in page.SEED_LENGTHS



def group_lines(boxes: list[Box]) -> Columns:
    """
        Columns of lines, lines top to bottom: boxes merged (in place) when on
        the same line and not stacked; columns separated by an empty corridor
        of COLUMN_GAP heights.
    """
    if not boxes:
        return []
    h = median_height(boxes)
    spans = sorted((b.a0, b.a1) for b in boxes)
    columns, (s0, s1) = [], spans[0]
    for a0, a1 in spans[1:]:
        if a0 - s1 > S.COLUMN_GAP * h:
            columns.append((s0, s1))
            s0, s1 = a0, a1
        else:
            s1 = max(s1, a1)
    columns.append((s0, s1))
    out = []
    for c0, c1 in columns:
        lines = []
        for b in sorted((b for b in boxes if c0 <= b.middle <= c1), key=lambda b: b.c):
            gap = abs(b.c - lines[-1].c) if lines else math.inf
            if gap < S.SAME_WORD * max(h, b.h) or (gap < S.SAME_LINE * max(h, b.h) and not stacked(lines[-1], b)):
                lines[-1].merge(b)
            else:
                lines.append(b)
        out.append(lines)
    return out



def rows_across(boxes: list[Box], h: float) -> list[list[Box]]:
    """
        Rows of boxes across the whole document, top to bottom: a box joins
        the row above it if it is within SAME_LINE heights of its mean center
        line.
    """
    rows = []
    for b in sorted(boxes, key=lambda b: b.c):
        if rows and abs(b.c - np.mean([x.c for x in rows[-1]])) < S.SAME_LINE * max(h, b.h):
            rows[-1].append(b)
        else:
            rows.append([b])
    return rows



def split_row(row: list[Box], gap: float, h: float) -> list[Box]:
    """
        Boxes of a row along the text, merged (in place) into pieces unless
        separated by more than `gap` heights `h` or stacked.
    """
    row = sorted(row, key=lambda b: b.a0)
    merged = [row[0]]
    for b in row[1:]:
        if b.a0 - merged[-1].a1 > gap * h or stacked(merged[-1], b):
            merged.append(b)
        else:
            merged[-1].merge(b)
    return merged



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
    """
    if len(boxes) < 4:
        return None
    boxes = copies(boxes)
    h = median_height(boxes)
    words = [split_row(row, S.GRID_WORD_GAP, h) for row in rows_across(boxes, h)]
    m = max(len(r) for r in words)
    if m < 2 or len(words) < 2:
        return None
    if any(len(r) != m for r in words[:-1]) or sum(len(r) == m for r in words) < S.MIN_GRID_ROWS_SHARE * len(words):
        return None
    starts = [np.median([r[j].a0 for r in words if j < len(r)]) for j in range(m)]
    ends = [np.median([r[j].a1 for r in words if j < len(r)]) for j in range(m)]
    if any(starts[j + 1] <= ends[j] - 0.5 * h for j in range(m - 1)):
        return None
    return [[r[j] for r in words if j < len(r)] for j in range(m)]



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
        numbers apart from their words is not a column of words). None
        otherwise.
    """
    if len(boxes) < 4:
        return None
    boxes = copies(boxes)
    h = median_height(boxes)
    rows = rows_across(boxes, h)
    if len(rows) < 2:
        return None
    pieces = [split_row(row, S.PIECE_GAP, h) for row in rows]
    starts = sorted((p.a0, i) for i, row in enumerate(pieces) for p in row)
    clusters, current = [], [starts[0]]
    for a, i in starts[1:]:
        if a - current[-1][0] <= S.ALIGNMENT * h:
            current.append((a, i))
        else:
            clusters.append(current)
            current = [(a, i)]
    clusters.append(current)
    columns = [min(a for a, _ in c) for c in clusters if len({i for _, i in c}) >= S.MIN_GRID_ROWS_SHARE * len(rows)]
    if len(columns) < 2:
        return None
    # a piece running over the start of the next column (a word of the left column merged with the number and the
    # word written against it) is cut there: the left part ends halfway between the usual end of the words of its
    # column and the start of the next one, the right part starts with the words of the next column
    for j in range(1, len(columns)):
        ends = [p.a1 for row in pieces for p in row
                if columns[j - 1] - S.ALIGNMENT * h <= p.a0 <= columns[j - 1] + S.ALIGNMENT * h and p.a1 < columns[j]]
        if not ends:
            continue
        cut = (float(np.median(ends)) + columns[j]) / 2
        for r, row in enumerate(pieces):
            out = []
            for p in row:
                if p.a0 < cut - S.MIN_CUT_LENGTH * h and p.a1 > columns[j] + S.MIN_CUT_LENGTH * h:
                    out += [p.part(p.a0, cut), p.part(columns[j], p.a1)]
                else:
                    out.append(p)
            pieces[r] = out
    grid = []
    for row in pieces:
        cells = {}
        for p in row:
            j = max([j for j, a in enumerate(columns) if a <= p.a0 + S.ALIGNMENT * h], default=0)
            if j in cells:
                cells[j].merge(p)
            else:
                cells[j] = p
        grid.append(cells)
    m = len(columns)
    full = [sorted(cells) == list(range(m)) for cells in grid]
    last = grid[-1]
    if not all(full[:-1]) or not (full[-1] or sorted(last) == list(range(len(last)))):
        return None
    out = [[cells[j] for cells in grid if j in cells] for j in range(m)]
    if any(np.median([b.a1 - b.a0 for b in column]) < S.MIN_WORD_LENGTH * h for column in out):
        return None
    return out



def chained_rows(boxes: list[Box], h: float) -> list[list[Box]]:
    """
        Rows of boxes followed from one box to the next along the text: each
        box, from the start of the rows, joins the row whose last box is
        nearest across the text, within SAME_LINE heights (a slanted row
        drifts across the text more than SAME_LINE heights from start to end,
        never between two neighbouring words). Rows top to bottom.
    """
    rows = []
    for b in sorted(boxes, key=lambda b: b.a0):
        near = [(abs(b.c - row[-1].c), k) for k, row in enumerate(rows)
                if abs(b.c - row[-1].c) < S.SAME_LINE * max(h, b.h) and not stacked(row[-1], b)]
        if near:
            rows[min(near)[1]].append(b)
        else:
            rows.append([b])
    return sorted(rows, key=lambda row: float(np.mean([b.c for b in row])))



def row_words(boxes: list[Box], chained: bool = False) -> list[list[Box]] | None:
    """
        Words written one after the other along a few rows, without columns
        ("wide toss supply version motor / pupil toy …"): rows of boxes on
        the same line, split into words where the gap exceeds GRID_WORD_GAP
        heights, read left to right, row after row. Every row but the last
        holds at least MIN_ROW_WORDS words and every word is at least
        MIN_ROW_WORD_LENGTH heights long. The rows, as lists of words, or None.
        With `chained`, the rows are followed from box to box (chained_rows,
        slanted rows close to each other) and every box is a word.
    """
    if len(boxes) < S.MIN_ROW_WORDS:
        return None
    boxes = copies(boxes)
    h = median_height(boxes)
    if chained:
        words = [sorted(row, key=lambda b: b.a0) for row in chained_rows(boxes, h)]
    else:
        words = [split_row(row, S.GRID_WORD_GAP, h) for row in rows_across(boxes, h)]
    if any(len(r) < S.MIN_ROW_WORDS for r in words[:-1]):
        return None
    if any(b.a1 - b.a0 < S.MIN_ROW_WORD_LENGTH * h for r in words for b in r):
        return None
    return words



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
