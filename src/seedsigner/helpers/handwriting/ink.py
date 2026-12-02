"""
    Ink of the photo under the boxes of the detector: gray levels under the
    word boxes (InkStats: boxes off the sheet, words scribbled over) and
    strokes along the lines (InkReach: extent of a line by the ink of its row,
    ink of an empty numbered slot). The word map may cover only part of a
    word, its first or last letters lost (real photos of the site,
    22/11/2026): each line is extended on either side while strokes follow
    one another (ink_extend).
"""
from __future__ import annotations

import ctypes
import math

import numpy as np
from PIL import Image

from . import native
from . import settings as S
from .boxes import Box, ReducedPhoto, row_bounds
from .preprocess import NUMPY_2, percentile



class InkStats:
    """
        Gray levels under the word boxes, on the photo reduced STATS_REDUCE
        times (cheap on a Pi Zero), computed once per box: background
        (OFF_SHEET_PERCENTILE of its crop), ink (5th percentile) and crop
        pixels (box with a margin of STATS_MARGIN heights above and below).
    """
    def __init__(self, image: Image.Image, det):
        self.small = ReducedPhoto(image, S.STATS_REDUCE)   # (reduced only where crops read it)
        self.det = det
        self.cache = {}


    def crop(self, box: Box) -> np.ndarray:
        if id(box) not in self.cache:
            quad = [(x / S.STATS_REDUCE, y / S.STATS_REDUCE)
                    for x, y in self.det.to_photo(box.quad((0.0, S.STATS_MARGIN, S.STATS_MARGIN)))]
            self.cache[id(box)] = self.small.crop(quad, 0).astype(float)
        return self.cache[id(box)]


    def background(self, box: Box) -> float:
        c = self.crop(box)
        return float(percentile(c, S.OFF_SHEET_PERCENTILE)) if c.size else 0.0


    def ink(self, box: Box) -> float:
        c = self.crop(box)
        return float(percentile(c, 5)) if c.size else 0.0


    def off_sheet(self, boxes: list[Box]) -> set[int]:
        """
            Indices of the boxes whose background is darker than OFF_SHEET
            times the median background of `boxes`: off the sheet.
        """
        levels = [self.background(b) for b in boxes]
        median = float(np.median(levels))
        return {i for i, v in enumerate(levels) if v < S.OFF_SHEET * median}


    def crossed_out(self, boxes: list[Box]) -> set[int]:
        """
            [2b] Indices of the boxes whose share of dark pixels (darker than
            halfway between their background and the median ink of `boxes`)
            is at least CROSSED_OUT times the median share: a word scribbled
            over.
        """
        if len(boxes) < S.MIN_GROUP_WORDS:
            return set()
        ink = float(np.median([self.ink(b) for b in boxes]))
        shares = []
        for b in boxes:
            c, bg = self.crop(b), self.background(b)
            shares.append(float((c < bg - 0.5 * (bg - ink)).mean()) if c.size else 0.0)
        median = float(np.median(shares))
        return {i for i, v in enumerate(shares) if median > 0 and v >= S.CROSSED_OUT * median}



class InkReach:
    """
        Strokes along the lines of the photo. The strip of a line is cut from
        the photo reduced so that a line is about INK_STRIP pixels high (cheap
        on a Pi Zero); ruled and printed lines are removed. `middle`: height of
        the strokes of each column of the last strip analysed (columns).
    """
    def __init__(self, image: Image.Image, det, fill: int):
        self.image, self.det, self.fill = image, det, fill
        self.reduced = {}
        self.middle = None


    def strip(self, box: Box, a0: float, a1: float, span: float) -> np.ndarray:
        """
            Gray levels of the strip of `box` between a0 and a1 along the text,
            `span` heights above and below its center line, cut from the photo
            reduced so that the strip is about 2 * span * INK_STRIP pixels high.
        """
        strip = box.copy()
        strip.a0, strip.a1 = a0, a1
        quad = self.det.to_photo(strip.quad((0.0, span, span)))
        q = np.array(quad)
        height = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
        r = max(1, int(height / (2 * span * S.INK_STRIP)))
        if r not in self.reduced:
            self.reduced[r] = ReducedPhoto(self.image, r)   # (reduced only where the strips read it)
        return self.reduced[r].crop([(x / r, y / r) for x, y in quad], self.fill).astype(np.float32)


    def columns(self, box: Box, a0: float, a1: float, reference: tuple[float, float] | None) \
            -> tuple[np.ndarray, np.ndarray, float] | None:
        """
            (inked columns of the central band of `box` between a0 and a1 along
            the text, columns dark on most of the strip (INK_DARK), strip pixels
            per output pixel), or None if the strip has too little contrast.
            The strip is two heights high; the ink level is that of the part
            `reference` (a0, a1) of the strip, or of the whole strip. Computed by
            the handwriting library (native/harness.c, hw_ink_columns):
            background = 90th percentile of the strip, ink = 3rd percentile of
            the reference on the central band (INK_BAND); nothing below
            INK_CONTRAST gray levels between them; strokes darker than INK_LEVEL
            of the way to the ink, horizontal runs longer than INK_RULE heights
            removed (ruled or printed lines), isolated pixels removed (grain of the
            paper); a column is inked when its strokes cover INK_THICK of the
            band, and is no stroke within INK_EDGE heights of a column dark on
            INK_DARK of the strip (edge of the sheet). `middle`: mean height of
            the ink of each column, in heights from the center line (NaN without
            ink).
        """
        a = self.strip(box, a0, a1, 1.0)
        rows, width = a.shape
        per = width / max(a1 - a0, 1e-6)
        top, bottom = int(rows * (0.5 - S.INK_BAND / 2)), int(math.ceil(rows * (0.5 + S.INK_BAND / 2)))
        if reference is not None:
            c0, c1 = max(0, int((reference[0] - a0) * per)), max(1, int(math.ceil((reference[1] - a0) * per)))
        else:
            c0, c1 = 0, width
        settings = native.InkSettings(int(NUMPY_2), S.INK_LEVEL, S.INK_CONTRAST, S.INK_RULE, S.INK_DARK, S.INK_THICK,
                                      S.INK_EDGE)
        strip = np.ascontiguousarray(a, np.uint8)
        lib = native.load()
        size = lib.hw_ink_work_size(rows, width)
        work = np.empty(size, np.uint8)
        inked, dark, middle = np.empty(width, np.uint8), np.empty(width, np.uint8), np.empty(width, np.float64)
        found = lib.hw_ink_columns(strip.ctypes.data, rows, width, top, bottom, c0, c1, settings, work.ctypes.data, size,
                                   inked.ctypes.data, dark.ctypes.data, middle.ctypes.data)
        if found < 0:
            raise RuntimeError("hw_ink_columns failed")
        if found == 0:
            return None
        self.middle = middle
        return inked.view(np.bool_), dark.view(np.bool_), per


    def reach(self, box: Box, before: float, after: float, gap: float | None = None) -> tuple[float, float]:
        """
            (a0, a1) of `box` extended while strokes follow one another (gaps of
            at most `gap` heights) on either side, not beyond `before` and
            `after` (along the text, output pixels), INK_REACH heights nor a
            dark column (INK_DARK). `gap`: INK_GAP by default.
        """
        gap = S.INK_GAP if gap is None else gap
        h = box.h
        lo, hi = max(before, box.a0 - S.INK_REACH * h), min(after, box.a1 + S.INK_REACH * h)
        if lo >= box.a0 and hi <= box.a1:
            return box.a0, box.a1
        lo, hi = min(lo, box.a0), max(hi, box.a1)
        found = self.columns(box, lo, hi, (box.a0, box.a1))
        if found is None:
            return box.a0, box.a1
        inked, dark, per = found
        i0, i1 = int((box.a0 - lo) * per), min(len(inked) - 1, int((box.a1 - lo) * per))
        own = np.nonzero(inked[i0:i1 + 1])[0]
        if not len(own):
            return box.a0, box.a1
        # strokes of another line (slanted rows, close lines) lie higher or lower than those of the line
        level = float(np.nanmedian(self.middle[i0:i1 + 1][own]))
        inked = inked & (np.abs(np.nan_to_num(self.middle, nan=9.0) - level) <= S.INK_SHIFT)
        first, last = follow_strokes(inked, dark, i0 + own[0], i0 + own[-1], gap * h * per)
        a0, a1 = max(lo, lo + first / per - 0.25 * h), min(hi, lo + (last + 1) / per + 0.25 * h)
        # a side grows only by a letter or more (the box already holds the margins of the word map)
        # before the line, at least INK_MIN_LEAD (a number missed by the detector is shorter than lost letters)
        return (a0 if a0 <= box.a0 - S.INK_MIN_LEAD * h else box.a0), (a1 if a1 >= box.a1 + S.INK_MIN_GROWTH * h else box.a1)


    def slot(self, box: Box) -> tuple[float, float] | None:
        """
            (a0, a1) of the longest group of strokes (gaps of at most INK_GAP
            heights) on the central band of an empty slot, if it is at least
            INK_MIN_WORD heights long, else None.
        """
        found = self.columns(box, box.a0, box.a1, None)
        if found is None:
            return None
        inked, _, per = found
        columns = np.nonzero(inked)[0]
        if not len(columns):
            return None
        groups = np.split(columns, np.nonzero(np.diff(columns) > S.INK_GAP * box.h * per)[0] + 1)
        best = max(groups, key=lambda g: g[-1] - g[0])
        if (best[-1] + 1 - best[0]) / per < S.INK_MIN_WORD * box.h:
            return None
        return box.a0 + best[0] / per - 0.25 * box.h, box.a0 + (best[-1] + 1) / per + 0.25 * box.h



def follow_strokes(inked: np.ndarray, dark: np.ndarray, first: int, last: int, gap: float) -> tuple[int, int]:
    """
        (first, last) inked columns reached from [first, last] going outward
        while inked columns follow one another at most `gap` columns apart,
        never across a dark column. By the handwriting library
        (hw_follow_strokes).
    """
    a, d = np.ascontiguousarray(inked, np.uint8), np.ascontiguousarray(dark, np.uint8)
    if a.shape != d.shape or a.ndim != 1:
        raise ValueError(f"follow_strokes of columns {a.shape} and {d.shape}")
    out = (ctypes.c_int * 2)()
    native.load().hw_follow_strokes(a.ctypes.data, d.ctypes.data, len(a), int(first), int(last), float(gap), out)
    return out[0], out[1]



def ink_extend(reach: InkReach, columns: list[list[Box]], others: list[Box], skip=frozenset(),
               gap: float | None = None, on_line=None):
    """
        Extends every line of `columns` (in place) by the ink of its row
        (InkReach.reach), up to the nearest box of `others` on its row (word,
        number or line) and to the start of the next column. `skip`: indices
        of lines (in reading of the columns one after the other) not extended;
        `gap`: see InkReach.reach (INK_GAP by default); `on_line(done, total)`
        is called before each line (display only).
    """
    gap = S.INK_GAP if gap is None else gap
    starts = [min(b.a0 for b in c) for c in columns]
    total = sum(len(c) for c in columns)
    k = 0
    for ci, column in enumerate(columns):
        following = min((s for s in starts if s > starts[ci]), default=math.inf)
        found = []
        for b in column:
            if on_line is not None:
                on_line(k + 1, total)
            found.append(ink_line(reach, b, others, following, gap) if k not in skip else (b.a0, b.a1))
            k += 1
        if len(column) >= S.MIN_COLUMN_LINES:
            # the words of a column start together: ink further before the start of most of them is a number missed
            # by the detector or a margin, not letters
            start = float(np.median([a0 for a0, _ in found])) - S.INK_ALIGN * float(np.median([b.h for b in column]))
            found = [(max(a0, min(b.a0, start)), a1) for b, (a0, a1) in zip(column, found)]
        for b, (a0, a1) in zip(column, found):
            if b.ink is not None:
                b.ink += (b.a0 - a0) + (a1 - b.a1)
            b.a0, b.a1 = a0, a1



def ink_line(reach: InkReach, b: Box, others: list[Box], following: float = math.inf, gap: float | None = None) \
        -> tuple[float, float]:
    """
        (a0, a1) of line `b` extended by the ink of its row (InkReach.reach) up
        to the nearest box of `others` on its row and to `following` (start of
        the next column, along the text).
    """
    before, after = row_bounds(b, others, following)
    return reach.reach(b, before, after, gap)
