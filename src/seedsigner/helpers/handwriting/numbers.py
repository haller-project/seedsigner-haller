"""
    Line numbers: numbers linked to their word line, slots of a numbered
    document anchored on its numbers (anchored_slots), reading of a number by
    the word reader (number_probabilities), and the reading orders of a
    layout with the choice among them by the numbers read.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from . import native
from . import settings as S
from .boxes import Box, band_max, copies, rectified_crop
from .grouping import group_lines, valid_count
from .preprocess import NUMPY_2, normalize_word

Order = list  # list[int]: word indices (columns read one after the other) in reading order



def _rows(boxes: list[Box]) -> np.ndarray:
    """ Boxes as rows of (a0, a1, c, h, ux, uy) for the library. """
    return np.ascontiguousarray([(b.a0, b.a1, b.c, b.h, b.ux, b.uy) for b in boxes], np.float64).reshape(len(boxes), 6)



def numbers_before(lines: list[Box], numbers: list[Box]) -> bool:
    """
        True if at least three numbers lie just before a word along the text
        (upright page). By the handwriting library (hw_numbers_before).
    """
    a, b = _rows(lines), _rows(numbers)
    return bool(native.load().hw_numbers_before(a.ctypes.data, len(lines), b.ctypes.data, len(numbers), S.SAME_LINE))



def link_numbers(det, lines: list[Box], numbers: list[Box]) -> dict[int, Box]:
    """
        {line index: number}: each number linked to the word line that follows
        it on its line (or precedes it), by the link map (mean link
        probability of at least LINK_THRESHOLD along the segment from the
        number to the start of the word, Detection.link_score), or else to the
        nearest line within NUMBER_GAP heights; the strongest links first. By
        the handwriting library (hw_link_numbers).
    """
    a, b = _rows(lines), _rows(numbers)
    link = np.ascontiguousarray(det.maps[det.channels.link], np.float32)
    out = np.empty(2 * (len(lines) * len(numbers) + 1), np.int32)
    work = np.empty(48 * len(lines) * len(numbers) + len(lines) + len(numbers) + 16448 + 64, np.uint8)
    count = native.load().hw_link_numbers(a.ctypes.data, len(lines), b.ctypes.data, len(numbers), link.ctypes.data,
                                          link.shape[0], link.shape[1], bool(S.LINK_CHANNEL), S.LINK_THRESHOLD,
                                          S.NUMBER_GAP, S.SAME_LINE, NUMPY_2, out.ctypes.data, work.ctypes.data,
                                          work.nbytes)
    if count < 0:
        raise RuntimeError("hw_link_numbers failed")
    pairs = out[:2 * count].tolist()
    return {pairs[2 * k]: numbers[pairs[2 * k + 1]] for k in range(count)}



def split_at_numbers(words: list[Box], numbers: list[Box]) -> list[Box]:
    """
        Word boxes cut where a number lies inside them on their line (tight
        columns: the number of the next column written against the word of the
        previous one); pieces shorter than half a height are dropped. The
        pieces by the handwriting library (hw_split_at_numbers), made by
        Box.part (copies, kernel pixels in proportion); an uncut word is kept
        itself.
    """
    a, b = _rows(words), _rows(numbers)
    pixels = np.array([w.pixels for w in words], np.int64)
    most = len(words) * (len(numbers) + 1) + 1
    src, spans, px = np.empty(most, np.int32), np.empty(2 * most, np.float64), np.empty(most, np.int64)
    tmp = np.empty(len(numbers) + 1, np.int32)
    count = native.load().hw_split_at_numbers(a.ctypes.data, pixels.ctypes.data, len(words), b.ctypes.data,
                                              len(numbers), S.SAME_LINE, src.ctypes.data, spans.ctypes.data,
                                              px.ctypes.data, tmp.ctypes.data)
    out = []
    for k, (a0, a1), p in zip(src[:count].tolist(), spans[:2 * count].reshape(-1, 2).tolist(), px[:count].tolist()):
        if p < 0:
            out.append(words[k])
        else:
            piece = words[k].copy()
            piece.a0, piece.a1, piece.pixels = a0, a1, p
            out.append(piece)
    return out



def numbered_columns(words: list[Box], numbers: list[Box]) -> list[list[Box]] | None:
    """
        Lines of a numbered list whose columns are too close for a corridor
        (a number written against the word before it, numbers missed): the
        words cut at the numbers inside them (split_at_numbers), each one in
        the column of numbers (two numbers or more, group_lines) whose start
        lies before its middle, then grouped into lines there (group_lines).
        None if the numbers do not stand before the words or make fewer than
        two columns. (r-close-numbered-columns)
    """
    words = split_at_numbers(copies(words), numbers)
    if not numbers_before(words, numbers):
        return None
    starts = sorted(min(n.a0 for n in c) for c in group_lines(copies(numbers)) if len(c) >= 2)
    if len(starts) < 2:
        return None
    bands = [[] for _ in starts]
    for b in words:
        bands[max([k for k, a in enumerate(starts) if a <= b.middle], default=0)].append(b)
    return [c for band in bands for c in group_lines(band)]



@dataclass
class Slot:
    """ Slot of a number: its box, whether a word is written in it, its number, found only by the ink or word map. """
    box: Box
    filled: bool
    number: Box
    synthetic: bool



@dataclass
class AnchoredSlots:
    """
        Layout of a numbered document (anchored_slots): columns of the filled
        slots, their count, the reading orders in which the filled slots come
        first, {word index: its number}, word indices found by no word box
        (never certain).
    """
    columns: list[list[Box]]
    count: int
    orders: list[Order]
    numbers: dict[int, Box] = field(default_factory=dict)
    synthetic: set[int] = field(default_factory=set)



def anchored_slots(det, words: list[Box], numbers: list[Box], reach=None, fill_slots: bool = False) \
        -> AnchoredSlots | None:
    """
        Slots of a numbered document: the numbers in columns (group_lines), each
        one followed by the words found on its line up to the next column
        (merged), or, if none, by a slot of SLOT_LENGTH number heights taken as
        written if the word map shows ink in it. With `fill_slots` and an
        ink.InkReach `reach`, empty slots holding strokes are taken as written
        when the count then becomes valid. The filled slots must come first in
        a reading order of the grid (column by column or row by row). None if
        there is no such layout.
    """
    words = split_at_numbers(copies(words), numbers)
    if not numbers_before(words, numbers):
        return None
    number_columns = [c for c in group_lines(copies(numbers)) if len(c) >= 2]
    if not number_columns:
        return None
    number_columns.sort(key=lambda c: min(n.a0 for n in c))
    starts = [min(n.a0 for n in c) for c in number_columns]
    drift = [0.0, 0.0]
    followings = [starts[ci + 1] if ci + 1 < len(number_columns) else math.inf for ci in range(len(number_columns))]
    flat_numbers = [n for column in number_columns for n in column]
    number_following = [followings[ci] for ci, column in enumerate(number_columns) for _ in column]
    nw, nn = len(words), len(flat_numbers)
    # gap(b, n): distance across the text from a word to the line of a number, once the drift is taken out;
    # on_line(b, n, tolerance): gap below tolerance heights, b ending after n, b before the next column. Computed for
    # every pair by the handwriting library (hw_line_matrix), word k by row, number j (column after column) by column
    lib = native.load()
    w4 = np.ascontiguousarray([(b.a0, b.a1, b.c, b.h) for b in words], np.float64).reshape(nw, 4)
    n4 = np.ascontiguousarray([(n.a0, n.a1, n.c, n.h) for n in flat_numbers], np.float64).reshape(nn, 4)
    fol = np.ascontiguousarray(number_following, np.float64)

    def lines(tolerances):
        t = np.ascontiguousarray(tolerances, np.float64)
        gap, on = np.empty((nw, nn), np.float64), np.empty((len(t), nw, nn), np.uint8)
        lib.hw_line_matrix(w4.ctypes.data, nw, n4.ctypes.data, nn, fol.ctypes.data, drift[0], drift[1], t.ctypes.data,
                           len(t), gap.ctypes.data, on.ctypes.data)
        return gap, on.astype(bool)

    # drift of the words from the lines of their numbers: slope of the lines on the photo (perspective) and
    # height of the writing above them, fitted on the words nearest to a number on its line (for each word, the
    # first number of least gap; entries in the order a word is first found on the line of a number)
    gap, on = lines([S.SAME_LINE])
    on = on[0]
    nearest = {}
    if nw and nn:
        masked = np.where(on, gap, np.inf)
        best = np.argmin(masked, axis=1)
        first = np.argmax(on, axis=1)
        for k in sorted((k for k in range(nw) if on[k].any()), key=lambda k: (first[k], k)):
            b, n = words[k], flat_numbers[best[k]]
            nearest[k] = (float(gap[k, best[k]]), b.middle - n.middle, b.c - n.c, max(b.h, n.h))
    if len(nearest) >= S.MIN_DRIFT_WORDS:
        x, y, h = (np.array(v) for v in zip(*[(a, c, hh) for _, a, c, hh in nearest.values()]))
        keep = np.ones(len(x), bool)
        for _ in range(2):
            slope, offset = np.polyfit(x[keep], y[keep], 1) if np.ptp(x[keep]) > 0 else (0.0, float(np.median(y)))
            keep = np.abs(y - slope * x - offset) < 0.5 * S.SAME_LINE * h
            if keep.sum() < S.MIN_DRIFT_WORDS:
                break
        limit = S.SAME_LINE * float(np.median(h))
        drift[:] = float(np.clip(slope, -S.MAX_DRIFT, S.MAX_DRIFT)), float(np.clip(offset, -limit, limit))
    gap, (on, slack) = lines([S.SAME_LINE, S.SLOT_SLACK * S.SAME_LINE])
    # words on the line of their number; a word left over goes to the nearest number with no word on its line
    # within SLOT_SLACK times that distance (words written above or below the printed line)
    taken = {id(words[k]) for k in range(nw) if on[k].any()}
    # words left over are placed nearest first; a number takes several of them only if they are on one line
    free = ~on.any(axis=0) if nw else np.ones(nn, bool)
    pairs = sorted((float(gap[k, j]), k, id(flat_numbers[j]), words[k]) for k in range(nw)
                   if id(words[k]) not in taken for j in range(nn) if slack[k, j] and free[j])
    extra, placed = {}, set()
    for _, k, n_id, b in pairs:
        if k not in placed and all(abs(w.c - b.c) < S.SAME_LINE * max(w.h, b.h) for w in extra.get(n_id, [])):
            extra.setdefault(n_id, []).append(b)
            placed.add(k)
    # a word box on the lines of several numbers holds the words of all of them (words touching across lines): each
    # number takes the part of it on its own line, of the height of the words on one line
    found_of = {id(n): [words[k] for k in range(nw) if on[k, j]] or extra.get(id(n), [])
                for j, n in enumerate(flat_numbers)}
    users = {}
    for n_id, found in found_of.items():
        for b in found:
            users.setdefault(id(b), []).append(n_id)
    shared = {i for i, u in users.items() if len(u) > 1}
    if shared:
        single = [b.h for b in words if id(b) in users and id(b) not in shared]
        by_id = {id(n): n for column in number_columns for n in column}
        for n_id, found in found_of.items():
            n = by_id[n_id]
            parts = []
            for b in found:
                if id(b) in shared:
                    b = b.copy()
                    b.h = float(np.median(single)) if single else 1.5 * n.h
                    b.c = n.c + drift[0] * (b.middle - n.middle) + drift[1]
                parts.append(b)
            found_of[n_id] = parts
    grid = []
    for ci, column in enumerate(number_columns):
        following = followings[ci]
        slots = []
        for n in column:
            found = found_of[id(n)]
            if found:
                box = found[0].copy()
                for b in found[1:]:
                    box.merge(b)
                box.ink = box.a1 - box.a0  # length of the writing found, before the slot is widened
                box.a0 = min(box.a0, n.a1 + S.NUMBER_WORD_GAP * n.h)  # a missed first piece is taken in
                filled = True
            else:
                box = n.copy()
                box.a0 = n.a1 + 0.3 * n.h
                box.a1 = min(following - 0.5 * n.h, box.a0 + S.SLOT_LENGTH * n.h)
                box.h = 1.2 * n.h
                filled = band_max(det.maps[det.channels.word], box) >= S.WRITTEN
            slots.append(Slot(box, filled, n, not found))
        grid.append(slots)
    flat = [s for column in grid for s in column]
    count = sum(s.filled for s in flat)
    if not valid_count(count) and reach is not None and fill_slots:
        # words too faint for the word map: an empty slot holding strokes (InkReach.slot) on the line of the words is
        # taken as written, its extent that of the strokes, if the count then becomes valid
        heights = [s.box.h for s in flat if not s.synthetic]
        h = float(np.median(heights)) if heights else 1.2 * float(np.median([s.number.h for s in flat]))
        inked = []
        for s in flat:
            if s.filled:
                continue
            box, n = s.box.copy(), s.number
            box.h = h
            box.c = n.c + drift[0] * (box.middle - n.middle) + drift[1]
            found = reach.slot(box)
            if found is not None:
                box.a0, box.a1 = found
                inked.append((s, box))
        if inked and valid_count(count + len(inked)):
            for s, box in inked:
                s.box, s.filled = box, True
            count += len(inked)
    if count == 0:
        return None
    starts = np.cumsum([0] + [len(c) for c in grid])
    rows = max(len(c) for c in grid)
    grid_orders = [list(range(len(flat)))]
    if len(grid) > 1:
        grid_orders.append([int(starts[k] + r) for r in range(rows) for k in range(len(grid)) if r < len(grid[k])])
        banded = band_order([[s.number for s in column] for column in grid])
        if banded is not None and banded not in grid_orders:
            grid_orders.append(banded)
    index = {i: j for j, i in enumerate(i for i, s in enumerate(flat) if s.filled)}
    orders = []
    for order in grid_orders:
        if all(flat[i].filled for i in order[:count]):
            mapped = [index[i] for i in order[:count]]
            if mapped not in orders:
                orders.append(mapped)
    if not orders:
        return None
    columns = [c for c in ([s.box for s in column if s.filled] for column in grid) if c]
    return AnchoredSlots(columns, count, orders, {index[i]: flat[i].number for i in index},
                         {index[i] for i in index if flat[i].synthetic})



# ---------- reading of a number

_number_labels = []


def native_number_probabilities(lib, log_probs: np.ndarray, labels: list, values: list) -> np.ndarray:
    """
        The end of number_probabilities by the handwriting library
        (native/harness.c, hw_number_ctc): CTC probability of each digit
        string (log P(label | frames), blank = class 0, float64, numpy's
        logaddexp), summed per value in the order of the labels, normalized
        over the values.
    """
    lp = np.ascontiguousarray(log_probs)
    packed = np.array([label + label[-1:] * (2 - len(label)) for label in labels], np.int32)
    lengths = np.array([len(label) for label in labels], np.int32)
    vals = np.array(values, np.int32)
    work = np.empty(S.MAX_NUMBER + 10, np.float64)
    out = np.empty(S.MAX_NUMBER, np.float64)
    lib.hw_number_ctc(lp.ctypes.data, lp.shape[1], len(labels), packed.ctypes.data, lengths.ctypes.data,
                      vals.ctypes.data, S.MAX_NUMBER, work.ctypes.data, out.ctypes.data)
    return out



def number_probabilities(photo: Image.Image, quad: list, fill: int) -> np.ndarray | None:
    """
        Probabilities of the values 1 to MAX_NUMBER of the number in `quad`
        (photo pixels), read by the word reader: CTC probability of its digit
        strings ("7" and "07"), normalized over the values. None if no ink is
        found.
    """
    from .decoder import merge_space
    from .engine import load_engine
    ink = normalize_word(rectified_crop(photo, quad, fill))
    if ink is None:
        return None
    if not _number_labels:
        labels, values = [], []
        for v in range(1, S.MAX_NUMBER + 1):
            for s in sorted({str(v), f"{v:02d}"}):
                labels.append([native.FIRST_DIGIT_CLASS + int(ch) for ch in s])
                values.append(v - 1)
        _number_labels.extend((labels, values))
    labels, values = _number_labels
    log_probs = merge_space(load_engine()[0].log_probs(ink))
    return native_number_probabilities(native.load(), log_probs, labels, values)



# ---------- reading orders

def band_order(columns: list[list[Box]]) -> Order | None:
    """
        Column by column within two bands of lines read one after the other
        (two columns of 3 words above two columns of 3 words: 1-3 | 4-6, then
        7-9 | 10-12), word indices numbered column by column. The columns have
        the same number of lines, and each one has its largest gap between
        two lines at the same row, more than BAND_GAP times its median line
        spacing: the bands are split there. None otherwise.
    """
    if len(columns) < 2 or len({len(c) for c in columns}) > 1 or len(columns[0]) < 4:
        return None
    cut = None
    for c in columns:
        gaps = [b.c - a.c for a, b in zip(c, c[1:])]
        k = int(np.argmax(gaps))
        if gaps[k] <= S.BAND_GAP * float(np.median(gaps)) or cut not in (None, k):
            return None
        cut = k
    rows = len(columns[0])
    return [k * rows + r for band in (range(cut + 1), range(cut + 1, rows)) for k in range(len(columns)) for r in band]



def candidate_orders(columns: list[list[Box]]) -> list[Order]:
    """
        Every order the layout makes plausible: column by column, then row by
        row when there are several columns (word indices numbered column by
        column), then column by column within bands (band_order) when the page
        is split into bands. The line numbers, when read, choose among them;
        otherwise two orders giving a plausible seed leave the order ambiguous
        (reading.read_layout).
    """
    count = sum(len(c) for c in columns)
    orders = [list(range(count))]
    if len(columns) > 1:
        starts = np.cumsum([0] + [len(c) for c in columns])
        rows = max(len(c) for c in columns)
        by_rows = [int(starts[k] + r) for r in range(rows) for k in range(len(columns)) if r < len(columns[k])]
        if by_rows != orders[0]:
            orders.append(by_rows)
        banded = band_order(columns)
        if banded is not None and banded not in orders:
            orders.append(banded)
    return orders



def numbers_contradict(orders: list[Order], values: dict[int, int]) -> bool:
    """
        True if the numbers read {line: value} contradict every order of the
        lines: in the order that fits them best, at least two of them, and at
        least half, differ from the position of their line (1 for the first).
    """
    if not values:
        return False
    wrong = min(sum(order.index(k) + 1 != v for k, v in values.items()) for order in orders)
    return wrong >= max(2, len(values) / 2)



def order_by_numbers(orders: list[Order], probabilities: dict) -> list[Order] | None:
    """
        The order supported by the numbers read (at least MIN_NUMBERS_READ) by
        ORDER_MARGIN over every other one, alone; None if there is none.
    """
    if len(probabilities) < S.MIN_NUMBERS_READ:
        return None
    scores = []
    for order in orders:
        s = 0.0
        for position, k in enumerate(order):
            p = probabilities.get(k)
            if p is not None:
                q = p[position] if position < len(p) else 0.0
                s += math.log(S.NUMBER_TRUST * q + (1 - S.NUMBER_TRUST) / S.MAX_NUMBER)
        scores.append(s)
    best = int(np.argmax(scores))
    if all(scores[best] - s >= S.ORDER_MARGIN for i, s in enumerate(scores) if i != best):
        return [orders[best]]
    return None
