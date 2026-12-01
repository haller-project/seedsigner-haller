"""
    [2b] Search of the master key fingerprint line among the boxes of the
    word map. The detector of Haller-1 gives the fingerprint, labels and other
    text as word boxes: the search tries lines outside the words, rows at the
    start or end of the list and the end of a row as the fingerprint, with the
    fingerprint judge of the reading (FingerprintJudge, handwriting.read_seed).

    This whole module is expected to become useless with a detector that
    gives the fingerprint and the text outside the list in channels of their
    own: the search would then take the line of
    the fingerprint channel. Its regression cases stay as expectations
    (r-fingerprint-after-last-word, s-f12-*, s-two-fingerprints, r-fingerprint-hypothesis,
    s-fingerprint-hypothesis-12/-24, r-title-over-columns-fingerprint, r-fingerprint-label,
    r-fingerprint-label-2048, b-etiquette-*, s-24-words-code-and-fingerprint).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

import numpy as np
from PIL import Image

from . import page
from . import settings as S
from .boxes import Box, SlantedBox, covered, covers, median_height, merged_line, rectified_crop, row_bounds
from .grouping import Columns, group_lines, piece_count, rows_across, word_columns
from .ink import InkReach, follow_strokes, ink_extend, ink_line
from .page import WordsNotFound
from .preprocess import box_mean, percentile, remove_long_runs



class FingerprintJudge(Protocol):
    """
        Judge of a crop given by the reading (handwriting.read_seed):
        judge(crop) is True if the line reads as a fingerprint (strict
        thresholds); judge.margin(crop) is its loose margin, or None below
        it; judge.role(crops) what a row reads as (line_roles.line_role).
    """
    def __call__(self, crop: Image.Image) -> bool: ...
    margin: Callable
    role: Callable



def spare_lines(columns: list[list]) -> list[tuple[int, int]]:
    """
        (column, line) of the lines of a list that may be a fingerprint
        written with the words, when the list has one line more than a valid
        number of words: the first line of the list, the last line of each
        column, then the first line of the other columns (a fingerprint at
        the head of the second column). With two columns or more, only lines
        whose removal leaves columns of the same length.
    """
    found = []
    for c, i in [(0, 0)] + [(c, len(column) - 1) for c, column in enumerate(columns)] \
            + [(c, 0) for c in range(1, len(columns))]:
        lengths = [len(column) - (j == c) for j, column in enumerate(columns)]
        if (c, i) not in found and (len(columns) == 1 or len(set(x for x in lengths if x)) == 1):
            found.append((c, i))
    return found



def with_number(line: Box, numbers: list[Box], after: bool = False) -> Box | None:
    """
        The line widened to the number boxes centered before its start on its
        line and ending at most FINGERPRINT_NUMBER_GAP heights before it, or
        overlapping it (a first digit of a fingerprint taken for a line
        number), or None if there is none. With `after`, also widened to the
        number boxes running past its end and starting at most
        FINGERPRINT_NUMBER_GAP heights after it (last digits of a fingerprint
        taken for a number).
    """
    on_line = [n for n in numbers if abs(n.c - line.c) < S.SAME_LINE * max(line.h, n.h)]
    before = [n for n in on_line if n.middle < line.a0 and n.a1 >= line.a0 - S.FINGERPRINT_NUMBER_GAP * line.h]
    beyond = [n for n in on_line if after and n.middle > line.middle and n.a1 > line.a1
              and n.a0 <= line.a1 + S.FINGERPRINT_NUMBER_GAP * line.h]
    if not before and not beyond:
        return None
    wide = line.copy()
    wide.a0 = min([n.a0 for n in before] + [line.a0])
    wide.a1 = max([n.a1 for n in beyond] + [line.a1])
    return wide



def extra_rows(boxes: list[Box]) -> list[tuple[Box, list[Box], Columns]]:
    """
        The first and the last row of `boxes` (boxes on the same line across
        the whole document) holding at most MAX_EXTRA_ROW_PIECES pieces split
        where the gap exceeds GRID_WORD_GAP heights, when the other boxes make
        columns of a valid number of words (word_columns): (the row as one
        line, its boxes along the text, those columns) for each.
    """
    if len(boxes) < S.MIN_GROUP_WORDS + 1:
        return []
    h = median_height(boxes)
    rows = rows_across(boxes, h)
    found = []
    for row in ([rows[0], rows[-1]] if len(rows) > 1 else []):
        row = sorted(row, key=lambda b: b.a0)
        if piece_count(row, h) > S.MAX_EXTRA_ROW_PIECES:
            continue
        columns = word_columns([b for b in boxes if not any(b is x for x in row)])
        if columns is None:
            continue
        found.append((merged_line(row), row, columns))
    return found



def extra_line_sets(boxes: list[Box]) -> list[tuple[list[tuple[Box, list[Box]]], Columns]]:
    """
        Sets of one or two rows at the start or the end of `boxes` (the first,
        the last, the first two, the last two, the first and the last; rows as
        in extra_rows, of at most MAX_EXTRA_ROW_PIECES pieces) whose removal
        leaves columns of a valid number of words (word_columns): lines
        written with the words that may not be words (a fingerprint, a label
        such as "Fingerprint" or "Seed words", a second fingerprint). For
        each: ([(the row as one line, its boxes along the text)], those
        columns).
    """
    if len(boxes) < S.MIN_GROUP_WORDS + 2:
        return []
    h = median_height(boxes)
    rows = rows_across(boxes, h)
    n = len(rows)
    found = []
    for removed in ([0], [n - 1], [0, 1], [n - 2, n - 1], [0, n - 1]):
        if n - len(set(removed)) < 2 or len(set(removed)) < len(removed):
            continue
        out = []
        for i in removed:
            row = sorted(rows[i], key=lambda b: b.a0)
            if piece_count(row, h) > S.MAX_EXTRA_ROW_PIECES:
                break
            out.append((merged_line(row), row))
        else:
            gone = [b for i in removed for b in rows[i]]
            columns = word_columns([b for b in boxes if not any(b is x for x in gone)])
            if columns is not None:
                found.append((out, columns))
    return found



def fit(reach: InkReach, box: Box, before: float = -math.inf, after: float = math.inf) -> Box:
    """
        Line `box` tried as the fingerprint, fitted to its ink: a SlantedBox
        whose center line follows the strokes of the line (least squares on
        the ink within FP_FIT_BAND heights of the center line, then of the
        fitted line; slopes under FP_FIT_MIN_SLOPE or over FP_FIT_MAX_SLOPE
        not followed), extended along it while strokes follow one another
        (gaps of at most FP_FIT_GAP heights, FP_FIT_REACH heights at most,
        not beyond `before` and `after`). `box` itself if nothing changes or
        the strip has too little contrast.
    """
    h = box.h
    lo, hi = max(before, box.a0 - S.FP_FIT_REACH * h), min(after, box.a1 + S.FP_FIT_REACH * h)
    lo, hi = min(lo, box.a0), max(hi, box.a1)
    span = S.FP_FIT_MAX_EXTENT + 0.5
    a = reach.strip(box, lo, hi, span)
    rows, width = a.shape
    if rows < 8 or width < 8:
        return box
    per_a, per_c = width / max(hi - lo, 1e-6), rows / (2 * span * h)
    i0, i1 = int((box.a0 - lo) * per_a), min(width, int(math.ceil((box.a1 - lo) * per_a)))
    mid = rows / 2
    band = int(math.ceil(S.FP_FIT_BAND * h * per_c))
    inside = a[max(0, int(mid - S.INK_BAND * h * per_c)):int(math.ceil(mid + S.INK_BAND * h * per_c)), i0:i1]
    background = float(percentile(a, 90))
    ink = float(percentile(inside, 3)) if inside.size else background
    if background - ink < S.INK_CONTRAST:
        return box
    mask = a < background - S.INK_LEVEL * (background - ink)
    # columns dark on most of the strip, and those next to them, are the edge of the sheet: no strokes
    near = max(1, int(S.INK_EDGE * h * per_a))
    dark = np.convolve(mask.mean(0) >= S.INK_DARK, np.ones(2 * near + 1))[near:near + width] > 0
    mask = remove_long_runs(mask, max(3, int(S.INK_RULE * h * per_a)))
    mask &= box_mean(mask.astype(np.float32), 1) >= 2.5 / 9
    mask[:, dark] = False
    ys, xs = np.nonzero(mask[:, i0:i1])
    xs = xs + i0
    # slope: least squares on the strokes near the center line, then near the fitted line
    k, c = 0.0, mid
    for _ in range(2):
        near = np.abs(ys - (c + k * (xs - (i0 + i1) / 2))) <= band
        if near.sum() < 8:
            return box
        x, y = xs[near].astype(np.float64), ys[near].astype(np.float64)
        xm = x.mean()
        vx = ((x - xm) ** 2).mean()
        if vx <= 0:
            return box
        k = float(((x - xm) * (y - y.mean())).mean() / vx)
        c = float(y.mean() + k * ((i0 + i1) / 2 - xm))
    slope = k * per_a / per_c        # across per along, output pixels
    if abs(slope) < S.FP_FIT_MIN_SLOPE or abs(slope) > S.FP_FIT_MAX_SLOPE:
        slope, k = 0.0, 0.0
        c = mid
    # strokes on the fitted line: a column is inked if the band of the line holds INK_THICK heights of ink
    centre = c + k * (np.arange(width) - (i0 + i1) / 2)
    rr = np.arange(rows)[:, None]
    on_band = np.abs(rr - centre[None, :]) <= S.INK_BAND * h * per_c
    inked = (mask & on_band).sum(0) >= max(2, S.INK_THICK * h * per_c)
    own = np.nonzero(inked[i0:i1])[0]
    a0, a1 = box.a0, box.a1
    if len(own):
        first, last = follow_strokes(inked, dark, i0 + own[0], i0 + own[-1], S.FP_FIT_GAP * h * per_a)
        n0, n1 = lo + first / per_a - 0.25 * h, lo + (last + 1) / per_a + 0.25 * h
        if n0 <= box.a0 - S.FP_FIT_MIN_GROWTH * h:
            a0 = max(lo, n0)
        if n1 >= box.a1 + S.FP_FIT_MIN_GROWTH * h:
            a1 = min(hi, n1)
    if slope == 0.0 and a0 == box.a0 and a1 == box.a1:
        return box
    # center line at the middle of the fitted box
    centre_line = box.c + (c + k * ((a0 + a1) / 2 - lo) * per_a - k * ((i0 + i1) / 2) - mid) / per_c
    return SlantedBox.of(box, a0, a1, centre_line, slope)



@dataclass
class FingerprintLine:
    """
        Line kept out of the words as the fingerprint: its box (`line`, None
        when none), the crop given to the judge (`crop`), crops of a second
        fingerprint line (`others`) and their boxes; `hypothesis`: kept on
        the loose margin only (verified or the list is read as if it were
        not); `optional`: checked, the list kept as read if it matches no
        seed; `single`: that optional line is a single crop (no trimmed
        crops); `loose`: the line of an optional check outside the rows
        across the columns (a word left out until it matches).
    """
    line: Optional[Box] = None
    crop: Optional[Image.Image] = None
    others: list = field(default_factory=list)
    other_lines: list = field(default_factory=list)
    hypothesis: bool = False
    optional: bool = False
    loose: Optional[Box] = None



@dataclass
class ExtraRows:
    """ Result of the search without rows at the start or end of a list (FingerprintSearch.without_extra_rows). """
    columns: Columns
    removed: list[Box]
    found: FingerprintLine
    strong: bool



class FingerprintSearch:
    """
        Lines tried as the fingerprint during one search of the words
        (search.find_words), with the judge of the reading: the crops seen by
        the judge are cut from the plain frames of the lines (`crop`); the
        crop of the line kept is cut again from its frame fitted to its ink
        (`read_crop`, fit) for the reading of its digits.
    """
    def __init__(self, image: Image.Image, det, fill: int, reach: InkReach, judge: FingerprintJudge | None):
        self.image, self.det, self.fill, self.reach, self.judge = image, det, fill, reach, judge
        self.fitted = {}   # id(box): (box, fitted box)
        self.origin = {}   # id(crop): (crop, box, margins)


    def crop(self, box: Box, margins) -> Image.Image:
        """ Crop of a line tried as the fingerprint, as the judge sees it; its frame is kept for read_crop. """
        crop = rectified_crop(self.image, self.det.to_photo(box.quad(margins)), self.fill)
        self.origin[id(crop)] = (crop, box, margins)
        return crop


    def fitted_box(self, box: Box) -> Box:
        """ Line tried as the fingerprint, fitted to its ink (fit, once per box). """
        if id(box) not in self.fitted:
            before, after = row_bounds(box, [b for b in self.det.words if b.score > 0] + list(self.det.numbers))
            self.fitted[id(box)] = (box, fit(self.reach, box, before, after))
        return self.fitted[id(box)][1]


    def read_crop(self, crop: Image.Image | None) -> Image.Image | None:
        """
            Crop of the line kept as the fingerprint given to the reading of
            its digits: cut again from its frame fitted to its ink; the judge
            and the layout keep the crops of the plain frames.
        """
        origin = self.origin.get(id(crop)) if crop is not None else None
        if origin is None:
            return crop
        fitted = self.fitted_box(origin[1])
        return crop if fitted is origin[1] else rectified_crop(self.image, self.det.to_photo(fitted.quad(origin[2])),
                                                                 self.fill)


    def first_accepted(self, boxes: list[Box]):
        """ The first crop of `boxes` on FINGERPRINT_CROPS accepted by the judge, or None. """
        for box, margins in itertools.product(boxes, S.FINGERPRINT_CROPS):
            crop = self.crop(box, margins)
            if self.judge(crop):
                return crop
        return None


    def without_extra_rows(self, boxes: list[Box], numbers: list[Box]) -> ExtraRows:
        """
            Rows at the start or the end of a list that may not be words
            (extra_line_sets): each is a fingerprint (strict thresholds, or
            the loose margin), a label, or (with a fingerprint only) a line
            read as no word; exactly one set of rows must pass, the one with
            the most fingerprints read on strict thresholds, then the fewest
            rows read as no word. A set with a loose fingerprint or a line
            read as no word is a hypothesis, kept by read_seed only if a
            fingerprint matches a seed read. Raises WordsNotFound otherwise.
        """
        roles_of = getattr(self.judge, "role", None)
        cache, passed = {}, []
        for rows, rest in extra_line_sets(boxes):
            roles = []
            for line, pieces in rows:
                key = tuple(id(b) for b in pieces)
                if key not in cache:
                    # the row (widened to the numbers at its ends) on both fingerprint crops, then its last piece
                    # (a fingerprint after a label on the same row): three crops at most, read on a Pi Zero
                    wide = with_number(line, numbers, after=True) or line
                    tried = [(wide, m) for m in S.FINGERPRINT_CROPS] + [(pieces[-1], S.FINGERPRINT_CROPS[0])] * (len(pieces) > 1)
                    cache[key] = roles_of([self.crop(box, margins) for box, margins in tried])
                roles.append(cache[key])
            kinds = [r[0] for r in roles]
            fingerprints = [r[1] for r in roles if r[0] in ("fingerprint", "loose")]
            if None in kinds or not (fingerprints or all(k == "label" for k in kinds)):
                continue
            passed.append(((sum(k == "fingerprint" for k in kinds), -sum(k == "other" for k in kinds)), rows, rest,
                           fingerprints, any(k in ("loose", "other") for k in kinds),
                           all(k in ("fingerprint", "label") for k in kinds)))
        passed.sort(key=lambda p: p[0], reverse=True)
        if not passed or (len(passed) > 1 and passed[0][0] == passed[1][0]):
            raise WordsNotFound("no extra lines")
        _, rows, columns, fingerprints, hypothesis, strong = passed[0]
        removed = [line for line, _ in rows]
        found = FingerprintLine(hypothesis=hypothesis)
        if fingerprints:
            found.crop, found.others, found.line = fingerprints[0], fingerprints[1:], removed[0]
        return ExtraRows(columns, removed, found, strong)


    def among_lines(self, columns: Columns, count: int, boxes: list[Box], numbers: list[Box]) \
            -> tuple[Columns, FingerprintLine] | None:
        """
            A list whose count is wrong: one of its lines that may be the
            fingerprint (spare_lines, when the count less one is valid; the
            first or last row, extra_rows), extended by the ink of its row, is
            accepted by the judge, or else the one line passing the loose
            margin is left out as a hypothesis. (the columns without it, the
            line) or None.
        """
        tried = []
        if count - 1 in page.SEED_LENGTHS:
            for c, i in spare_lines(columns):
                line = columns[c][i]
                rest = [[b for j, b in enumerate(column) if (k, j) != (c, i)] for k, column in enumerate(columns)]
                tried.append((line, sorted((b for b in boxes if covers(line, b.center)), key=lambda b: b.a0),
                              [column for column in rest if column]))
        for line, pieces, rest in extra_rows(boxes):
            # first or last row of the document (a grid whose columns are too close to be told apart, a fingerprint
            # in a cell of the grid): tried if the words without it make a valid count
            if not any(covers(t[0], line.center) for t in tried):
                tried.append((line, pieces, rest))
        det = self.det
        accepted, crops = [], {}
        around = [b for b in det.words if b.score > 0] + list(det.numbers) + [b for c in columns for b in c]
        for t, (line, pieces, rest) in enumerate(tried):
            # digits partly missed by the word map: the line extended by the ink of its row, digits written apart
            line = line.copy()
            line.a0, line.a1 = ink_line(self.reach, line, around, gap=S.INK_DIGIT_GAP)
            # the whole line, then its last word alone (a fingerprint written after a label: "fp: 1a2b3c4d")
            wide = with_number(line, numbers, after=True)
            for box, margins in itertools.product([wide] * (wide is not None) + [line] + pieces[-1:] * (len(pieces) > 1),
                                                  S.FINGERPRINT_CROPS):
                crop = self.crop(box, margins)
                crops.setdefault(t, []).append(crop)
                if self.judge(crop):
                    accepted.append((t, crop))
                    break
        found = FingerprintLine()
        margin_of = getattr(self.judge, "margin", None)
        if not accepted and margin_of is not None:
            # no line passes the thresholds: the line read best as 8 hexadecimal digits by the fingerprint network is
            # left out as a hypothesis, kept by read_seed only if its fingerprint matches a seed read; exactly one
            # line must pass the loose margin, its first crop passing it taken (the widest first, as above)
            passing = []
            for t, found_crops in crops.items():
                crop = next((crop for crop in found_crops if margin_of(crop) is not None), None)
                if crop is not None:
                    passing.append((t, crop))
            if len(passing) == 1:
                accepted, found.hypothesis = passing, True
        if len(accepted) != 1:
            return None
        t, found.crop = accepted[0]
        found.line, _, columns = tried[t]
        return columns, found


    def outside_words(self, g: int, columns: Columns, lines: list[Box], boxes: list[Box],
                      bridged_rows: list[list[Box]], on_line=None, also: list[Box] = ()) -> FingerprintLine:
        """
            A line of the document outside the words (above, below or beside
            them, numbered or not) tried as the fingerprint before it is taken
            for a word left out: the longest lines first (FINGERPRINT_MAX_LINES
            at most), then the end of the first or last row of a column far
            from its word ("12. GUARD 2cd9b02c", cut off the line when
            taken). One line or two (with and without a passphrase) accepted
            by the judge; with none, one line passing the loose margin is
            checked as an optional fingerprint (a row left out across the
            columns, bridged_rows, or else the tail or the longest line). The
            lines of `columns` may be shortened (tails). `also`: other boxes
            tried with the words left out (boxes of the other channels of a
            reassigned detector, search.find_words).
        """
        det, judge = self.det, self.judge
        left = [b.copy() for b in list(det.words) + list(also) if b.score > 0 and det.card_of(b.center) in (g, -1)
                and not covered(lines, b)]
        # boxes of the detection on the whole photo that the detection on the document region missed (a line of
        # digits seen only at the lower resolution), for the fingerprint only
        left += [b for b in det.first_pass_words() if det.card_of(b.center) in (g, -1)
                 and not covered(lines, b)
                 and not any(covers(w, b.center) or covers(b, w.center) for w in det.words)]
        h = median_height(lines)
        outside = group_lines(left)
        # a line of digits partly missed by the word map (its first or last digits): extended by the ink of its row
        ink_extend(self.reach, outside, [b for b in det.words if b.score > 0] + list(det.numbers) + lines,
                   gap=S.INK_DIGIT_GAP, on_line=on_line)
        tried = sorted((line for column in outside for line in column
                        if (line.a1 - line.a0) >= S.FINGERPRINT_MIN_LENGTH * h),
                       key=lambda line: -(line.a1 - line.a0))[:S.FINGERPRINT_MAX_LINES]
        accepted = []
        for line in tried:
            pieces = sorted((b for b in left if covers(line, b.center)), key=lambda b: b.a0)
            wide = with_number(line, det.numbers, after=True)
            crop = self.first_accepted([wide] * (wide is not None) + [line] + pieces[-1:] * (len(pieces) > 1))
            if crop is not None:
                accepted.append((line, crop))
        # a fingerprint written on the row of the first or last word of a column, after it: the last piece of that
        # line, more than TAIL_GAP heights after the piece before it, is tried as the fingerprint; taken, it is cut
        # off the line (tails: (line, piece, end of the word))
        tails = []
        if not accepted:
            ends = {id(b): b for column in columns for b in (column[0], column[-1])}
            for line in ends.values():
                pieces = sorted((b for b in boxes if covers(line, b.center)), key=lambda b: b.a0)
                if len(pieces) < 2:
                    continue
                last, before = pieces[-1], pieces[-2]
                if last.a0 - before.a1 < S.TAIL_GAP * h or last.a1 - last.a0 < S.FINGERPRINT_MIN_LENGTH * h:
                    continue
                tail = last.copy()
                tail.a1 = max(tail.a1, line.a1)
                tails.append((line, tail, before.a1))
            for line, tail, _ in tails:
                crop = self.first_accepted([tail])
                if crop is not None:
                    accepted.append((tail, crop))
        found = FingerprintLine()
        margin_of = getattr(judge, "margin", None)
        if not accepted and margin_of is not None:
            # a row left out across the columns (bridged_columns), or else any line outside the words or tail, read
            # best as 8 hexadecimal digits by the fingerprint network: checked as the fingerprint, the list kept as
            # read if it matches no seed; exactly one must pass the loose margin (one check per search)
            passing = []
            if bridged_rows:
                for line in tried:
                    if any(covers(line, b.center) for row in bridged_rows for b in row):
                        wide = with_number(line, det.numbers, after=True)
                        for box, margins in itertools.product([wide] * (wide is not None) + [line], S.FINGERPRINT_CROPS):
                            crop = self.crop(box, margins)
                            if margin_of(crop) is not None:
                                passing.append((line, crop))
                                break
            else:
                # one crop of one line, at the cost of one pass of the fingerprint network: the tail if there is one,
                # else the longest line outside the words
                line = tails[0][1] if tails else (tried[0] if tried else None)
                if line is not None:
                    crop = self.crop(line, S.FINGERPRINT_CROPS[0])
                    if margin_of(crop) is not None:
                        passing.append((line, crop))
                        found.loose = line
            if len(passing) == 1:
                accepted, found.optional = passing, True
        if len(accepted) in (1, 2):
            # one line read as a fingerprint, or two (with and without a passphrase): the first one tried (the
            # longest) is the fingerprint, the other one is checked with it (FingerprintCheck: the mean of their
            # probabilities still sums to 1, the bound is unchanged)
            found.line, found.crop = accepted[0]
            found.others = [crop for _, crop in accepted[1:]]
            found.other_lines = [line for line, _ in accepted[1:]]
            for line, tail, end in tails:
                if tail is found.line:
                    # the word alone on its line, a quarter of a height after its last piece
                    line.a1 = min(line.a1, end + 0.25 * line.h)
                    if line.ink is not None:
                        line.ink = min(line.ink, line.a1 - line.a0)
        return found

