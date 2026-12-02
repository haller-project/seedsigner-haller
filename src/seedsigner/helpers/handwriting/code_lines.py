"""
    The check code written below the words (checkcode.py), read by the
    multitask reader.

    The line of the code is found, in this order:
      1. among the lines of the list (code_among_lines, during the search):
         when the count is wrong, one of the last two lines of a column that
         reads as a code is left out of the words, if the count left is valid
         or one too many (a fingerprint line may remain) and the columns keep
         equal lengths;
      2. on the code channel of a reassigned detector (layout.codes: every
         line of the channel is a candidate, the one read with the highest
         llr is kept);
      3. among the lines kept out as other fingerprint lines
         (set_aside_code_lines, before the fingerprint check);
      4. for a verified seed, on the lines of the fingerprint and other-text
         channels of a reassigned detector left out of the reading
         (layout.codes_more), when no line above reads as a code;
      5. below the last word read (below_last_word), at CODE_LINE_STEPS line
         pitches.
    It is read by the reader with the grammar "label and 6 letters"
    (checkcode.CodeReading) and compared with the seed read in verification
    mode (attach_check_code): the code never changes the words read; a code
    that does not match only suggests a correction.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image

from . import checkcode, fingerprint, native
from .boxes import pixels, rectified_crop
from .grouping import Columns, valid_count
from .preprocess import normalize_word
from .reading import SeedReading, line_outputs

# Read the check code written below the words: False leaves every reading as it was
CHECK_CODE = True
# Lines tried below the last word, at these multiples of the line pitch
CODE_LINE_STEPS = (1.0, 1.4)
# Width of the line tried below the last word, in heights of that word (6 letters and a space)
CODE_LINE_WIDTH = 5.0
# Shortest line read as the code, in heights of its ink (normalized crop): shorter lines are left without reading them
# (codes found on the tuning pages of the check code: 1.97 heights at least, a code of 6 lowercase letters written without a space;
# 2.0 lost that page)
CODE_MIN_LENGTH = 1.6



def read_code_line(crop: Image.Image) -> tuple[checkcode.CodeReading | None, float]:
    """
        (reading, llr) of the line on `crop` as a check code
        (checkcode.code_llr): the reading if llr reaches checkcode.CODE_LLR,
        else None; (None, -inf) if no ink is found or the ink is shorter
        than CODE_MIN_LENGTH heights (not read). Below CODE_LLR without
        the fingerprint term, that bound is returned as llr.
    """
    ink = normalize_word(crop)
    if ink is None or ink.shape[1] < CODE_MIN_LENGTH * ink.shape[0]:
        return None, -math.inf
    log_probs, word_scores = line_outputs(crop, ink)
    reading = checkcode.CodeReading(log_probs)
    margin, fit = reading.margins(word_scores)
    bound = min(margin, fit + checkcode.CODE_OTHER_TEXT_PENALTY)
    if bound < checkcode.CODE_LLR:
        # not a code whatever its fingerprint reading: the fingerprint lattice is not run (bound of the llr returned)
        return None, bound
    every = np.ones((1, fingerprint.LENGTH, 16), bool)
    hexadecimal = float(fingerprint.forward(log_probs, every)[0])
    llr = checkcode.code_llr(reading, word_scores, hexadecimal)
    return (reading if llr >= checkcode.CODE_LLR else None), llr



def is_code(crop: Image.Image) -> bool:
    return read_code_line(crop)[0] is not None



def code_among_lines(columns: Columns, count: int, crop_of, is_code_line) -> tuple[Columns, tuple | None]:
    """
        (columns, (box, crop) or None): `columns` without one of the last two
        lines of a column that reads as a code (`is_code_line(crop)`, crops
        by `crop_of(box)`), the last column first, when `count` is not valid
        but count - 1 or count - 2 is, and the columns left keep equal
        lengths; `columns` unchanged otherwise.
    """
    if valid_count(count) or not (valid_count(count - 1) or valid_count(count - 2)):
        return columns, None
    for c in reversed(range(len(columns))):
        for i in (len(columns[c]) - 1, len(columns[c]) - 2):
            if i < 1:
                continue
            lengths = [len(column) - (j == c) for j, column in enumerate(columns)]
            if len(columns) > 1 and len(set(lengths)) > 1:
                continue
            crop = crop_of(columns[c][i])
            if is_code_line(crop):
                kept = [[b for j, b in enumerate(column) if (k, j) != (c, i)] for k, column in enumerate(columns)]
                return kept, (columns[c][i], crop)
    return columns, None



def set_aside_code_lines(reading: SeedReading):
    """
        Lines kept out as other fingerprint lines that read as a check code
        are taken out of `reading.fingerprint_others` before the fingerprint
        check and kept as code lines (`reading.code_crops`), after the line
        of the code found by the search (layout.codes).
    """
    crops, others = [], []
    for crop in reading.fingerprint_others or []:
        (crops if is_code(crop) else others).append(crop)
    reading.fingerprint_others = others
    reading.code_crops = list(getattr(reading.layout, "codes", None) or []) + crops



def paper_gray(gray: Image.Image, factor: int = 16) -> int:
    """
        int(np.median(np.asarray(gray.reduce(factor)))): the gray level of the
        paper, by the handwriting library (hw_reduced_median).
    """
    if gray.mode != "L":
        return int(np.median(np.asarray(gray.reduce(factor))))
    a = pixels(gray)
    work = np.empty(((gray.width - 1) // factor + 1) * ((gray.height - 1) // factor + 1), np.uint8)
    return int(native.load().hw_reduced_median(a.ctypes.data, gray.width, gray.height, factor, work.ctypes.data))



def below_last_word(reading: SeedReading, gray: Image.Image) -> list[Image.Image]:
    """
        Crops of the line below the last word of `reading` (in the order
        read), at CODE_LINE_STEPS times the pitch between the last two words
        of its column, CODE_LINE_WIDTH heights wide, straightened. A line is
        cut out only where a word box left out of the reading has its center
        (layout.left_out_centers): a page without a code costs no reading.
    """
    layout, order = reading.layout, reading.order
    if layout is None or not order or len(order) < 2:
        return []
    last, before = np.array(layout.outline(order[-1]), float), np.array(layout.outline(order[-2]), float)
    pitch = last.mean(0) - before.mean(0)
    height = (np.linalg.norm(last[3] - last[0]) + np.linalg.norm(last[2] - last[1])) / 2
    if height < 1:
        # an outline without height (a layout built without a photo) has no line below it
        return []
    if not (0.8 * height < pitch[1] < 4 * height and abs(pitch[0]) < 2 * height):
        # the last two words are not one above the other
        pitch = np.array([0.0, 1.8 * height])
    along = (last[1] - last[0]) / max(1e-6, np.linalg.norm(last[1] - last[0]))
    width = max(np.linalg.norm(last[1] - last[0]), CODE_LINE_WIDTH * height)
    top_left = last[0] - 0.3 * height * along
    quad = np.array([top_left, top_left + (width + 0.6 * height) * along,
                     top_left + (width + 0.6 * height) * along + (last[3] - last[0]), last[3]])
    fill = paper_gray(gray)
    crops = []
    for step in CODE_LINE_STEPS:
        q = quad + step * pitch
        # a little taller than the word: the code is often written smaller or off the line
        grow = 0.25 * (q[3] - q[0])
        q = np.array([q[0] - grow, q[1] - grow, q[2] + grow, q[3] + grow])
        if q[:, 0].min() < 0 or q[:, 1].min() < 0 or q[:, 0].max() > gray.width or q[:, 1].max() > gray.height:
            continue
        if not any(inside(q, p) for p in getattr(layout, "left_out_centers", [])):
            continue
        crops.append(rectified_crop(gray, [tuple(p) for p in q], fill))
    return crops



def inside(quad: np.ndarray, point) -> bool:
    """ True if `point` lies in the convex `quad` (corners clockwise on the photo, y down). """
    p = np.asarray(point, float)
    for a, b in zip(quad, np.roll(quad, -1, axis=0)):
        if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) < 0:
            return False
    return True



def attach_check_code(reading: SeedReading, gray: Image.Image) -> checkcode.CodeCheck | None:
    """
        Finds the line of the check code of `reading` (code_crops, else below
        its last word), reads it (checkcode.CodeCheck in
        `reading.check_code`) and compares it with the seed read, in
        verification mode; when they do not agree, the correction of the seed
        by the code read is kept as a suggestion (`check_code.suggestion`).
        Nothing else of the reading changes.
    """
    best = None
    for crop in getattr(reading, "code_crops", []) or []:
        found, llr = read_code_line(crop)
        if found is not None and (best is None or llr > best[1]):
            best = (found, llr, crop)
    if best is None and reading.verified and reading.layout is not None:
        # lines of the other channels (layout.codes_more), for a verified seed only: the code of a seed that is not
        # verified cannot make the check of its words optional (check_optional), and those lines cost a reading each
        for crop in getattr(reading.layout, "codes_more", []) or []:
            found, llr = read_code_line(crop)
            if found is not None and (best is None or llr > best[1]):
                best = (found, llr, crop)
    if best is None:
        for crop in below_last_word(reading, gray):
            found, llr = read_code_line(crop)
            if found is not None:
                best = (found, llr, crop)
                break
    if best is None:
        return None
    check = checkcode.CodeCheck(best[0], crop=best[2])
    check.llr = best[1]
    analysis = reading.analyze()
    if not check.check(list(analysis.mnemonic)):
        check.suggest(list(analysis.mnemonic))
    reading.check_code = check
    return check



def check_optional(reading: SeedReading, confirmed: dict[int, str] = None) -> bool:
    """
        True if checking the words may be skipped: the
        seed of analyze(confirmed) passes the checksum, is verified by its
        fingerprint, and its check code, read on a line of its own, reaches
        checkcode.CODE_MATCH_PROBABILITY, the code having neither corrected
        nor chosen the seed; words confirmed by the user that differ from the
        verified seed take it away.
    """
    code = getattr(reading, "check_code", None)
    if not CHECK_CODE or code is None or code.status != "match" or code.corrected:
        return False
    analysis = reading.analyze(confirmed)
    return analysis.status != "invalid" and reading.trust(confirmed).verified \
        and code.checked == list(analysis.mnemonic)
