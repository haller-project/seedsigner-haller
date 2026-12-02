"""
    Search of the words of a photo on the maps of the detector (find_words,
    exported as detector.find_words):

      0. a document covering a small part of the photo is detected again on
         its region (detector.detections), at a higher resolution;
      1. documents (documents, count_document): each card kernel is a card; a
         word belongs to the card holding its center, other words are free
         (lists); the document read is the one with a valid count, whole, with
         the most words; another whole one of MIN_OTHER_WORDS words or more
         makes every word uncertain;
      2. layout (choose_layout): lines and columns (grouping.group_lines), or
         the slots of its numbers (numbers.anchored_slots), a grid of rows, a
         list whose corridor is closed by a row across the columns, words
         written in rows; each line is then extended by the ink of its row
         (ink.ink_extend);
      3. fingerprint: with a reassigned detector, the line of its fingerprint
         channel, or on a card of its other-text channel (fingerprint_channel);
         with the detector of Haller-1, [2b] a
         line left out of the words (fingerprint_lines);
      4. orientation: the page is read upright, as given (the photo is turned
         by its EXIF only; small slants and perspective are followed by the
         boxes);
      5. order (read_order): column by column or row by row; when both are
         possible, the numbers are read until one order leads by ORDER_MARGIN,
         otherwise both are given to the reading, which makes every word
         uncertain if both give a plausible seed;
      6. completeness: no word is certain if a word touches the frame, a
         column may go on beyond it, or a card is cut after its text (or cut
         before it without the first number read being 1) (cut_card).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from . import detector, page
from . import settings as S
from .code_lines import code_among_lines
from .boxes import Box, column_at_edge, copies, covered, covers, median_height, rectified_crop, touches_frame
from .fingerprint_channel import channel_fingerprint
from .fingerprint_lines import FingerprintJudge, FingerprintLine, FingerprintSearch, extra_line_sets, with_number
from .grouping import (Columns, aligned_columns, bridged_columns, double_lines, grid_columns, group_lines,
                       row_words, valid_count, word_count)
from .ink import InkReach, InkStats, ink_extend
from .numbers import (AnchoredSlots, anchored_slots, candidate_orders, link_numbers, number_probabilities,
                      numbered_columns, numbers_contradict, order_by_numbers)
from .page import LeftOutWord, WordLayout, WordsNotFound



@dataclass
class Documents:
    """ Word boxes and number boxes of each document: card index, -1 for the free words, ALL for every word. """
    words: dict[int, list[Box]]
    numbers: dict[int, list[Box]]



@dataclass
class Candidate:
    """ A document as counted by count_document: valid count, not cut by the frame, count, index, columns. """
    valid: bool
    whole: bool
    count: int
    document: int
    columns: Columns

    def key(self):
        return self.valid, self.whole, self.count



@dataclass
class Layout:
    """ Layout chosen for the words of a document (choose_layout). """
    columns: Columns
    count: int
    anchored: AnchoredSlots | None = None
    bridged_rows: list[list[Box]] = field(default_factory=list)
    in_rows: bool = False
    leaves_out: bool = False   # slots of the numbers kept while they leave word boxes out (choose_layout)



def without_crossed_out(det: detector.Detection, stats: InkStats) -> detector.Detection:
    """
        [2b] The detection without the words scribbled over (InkStats.crossed_out)
        and the numbers written against them (a line crossed out and written
        again), for the second search of handwriting.read_seed. Raises
        WordsNotFound if no word is crossed out: nothing new to read.
    """
    found = det.found_words()
    out = stats.crossed_out(found)
    scribbled = [b for i, b in enumerate(found) if i in out]
    if not scribbled:
        raise WordsNotFound("no word crossed out")
    det = copy.copy(det)
    det.words = [b for b in det.words if not any(b is c for c in scribbled)]
    det.numbers = [n for n in det.numbers if not any(with_number(c, [n]) for c in scribbled)]
    return det



LINE_ROLES = ("fingerprint", "code", "other_text")   # channels of lines that are no words of the seed



def channel_words(det: detector.Detection) -> tuple[detector.Detection, list[Box]]:
    """
        Word boxes of a reassigned detector on its fingerprint, check code or
        other-text channels (box.cover above COVER_SHARE). Returned apart:
        find_words leaves them out of the layout only if it keeps a valid
        count (a word of the seed partly covered by another channel is never
        lost), and adds them to `set_aside`. (the detection, those boxes)
    """
    if not det.channels.reassigned:
        return det, []
    return det, [b for b in det.words if any(b.cover.get(r, 0.0) > S.COVER_SHARE for r in LINE_ROLES)]



def line_boxes(det: detector.Detection) -> list[Box]:
    """ Boxes of the fingerprint, code and other-text channels of a reassigned detector, as plain word boxes. """
    out = []
    for role in LINE_ROLES:
        for b in det.lines.get(role, []):
            c = b.copy()
            c.cover = {}
            out.append(c)
    return out



def without_words(det: detector.Detection, boxes: list[Box]) -> detector.Detection:
    """ Copy of the detection without the word boxes `boxes`, added to its `set_aside`. """
    out = copy.copy(det)
    out.words = [b for b in det.words if not any(b is x for x in boxes)]
    out.set_aside = list(det.set_aside) + list(boxes)
    return out



def obstacles(det: detector.Detection) -> list[Box]:
    """
        Boxes that stop the extension of a line by its ink besides the words
        and numbers: with a reassigned detector, the word boxes set aside and
        the lines of the fingerprint, code and other-text channels.
    """
    if not det.channels.reassigned:
        return []
    words = det.found_words()

    def over_word(o: Box) -> bool:
        # a line of another channel lying on a word (a false positive on its letters) does not stop it
        return any(abs(w.c - o.c) < 0.5 * (w.h + o.h) and min(w.a1, o.a1) > max(w.a0, o.a0) for w in words)

    lines = [b for role in LINE_ROLES for b in det.lines.get(role, [])]
    return list(det.set_aside) + [o for o in lines if not over_word(o)]



def documents(det: detector.Detection, merged: bool) -> Documents:
    """
        Words and numbers of each card (by the card kernel holding their
        center) and of the free list (-1). A card kernel holding fewer than
        MIN_GROUP_WORDS words is no document, nor any with `merged`: its words
        and numbers are free.
    """
    groups, number_groups = {}, {}
    for b in det.words:
        if b.score > 0:
            groups.setdefault(det.card_of(b.center), []).append(b)
    stray = [g for g, boxes in groups.items() if g >= 0 and (len(boxes) < S.MIN_GROUP_WORDS or merged)]
    for g in stray:
        groups.setdefault(-1, []).extend(groups.pop(g))
    for n in det.numbers:
        g = det.card_of(n.center)
        number_groups.setdefault(-1 if g in stray else g, []).append(n)
    return Documents(groups, number_groups)



def count_document(det: detector.Detection, stats: InkStats, reach: InkReach, docs: Documents, g: int,
                   fill_slots: bool) -> Candidate:
    """
        Count of the lines of document `g` (group_lines). While the count is
        wrong, the boxes off the sheet or much taller than the others, then
        the specks, then the boxes much lower than the others are left out of
        it (docs.words[g] then holds the boxes kept), and a document with
        MIN_ANCHOR_NUMBERS numbers is counted by its slots.
    """
    boxes = docs.words[g]
    columns = group_lines(copies(boxes))
    n = word_count(columns)
    if not valid_count(n):
        # boxes on a background much darker than that of the others are off the sheet (the table or the shadow
        # around it), boxes much taller than the others are objects around the sheet: never words
        h = median_height(boxes)
        dark = stats.off_sheet(boxes) | {i for i, b in enumerate(boxes) if b.h >= S.MAX_HEIGHT_SHARE * h}
        if dark and len(boxes) - len(dark) >= S.MIN_GROUP_WORDS:
            boxes = [b for i, b in enumerate(boxes) if i not in dark]
            docs.words[g] = boxes
            columns = group_lines(copies(boxes))
            n = word_count(columns)
    if not valid_count(n):
        # word kernels much smaller than the others are specks or text seen through the sheet: never words
        median = float(np.median([b.pixels for b in boxes]))
        specks = [b for b in boxes if b.pixels < S.SPECK * median]
        if specks and len(boxes) - len(specks) >= S.MIN_GROUP_WORDS:
            boxes = [b for b in boxes if b.pixels >= S.SPECK * median]
            docs.words[g] = boxes
            columns = group_lines(copies(boxes))
            n = word_count(columns)
    if not valid_count(n):
        # boxes much lower than the others are specks or text seen through the sheet (the slots below still count
        # all the boxes left)
        h = median_height(boxes)
        kept = [b for b in boxes if b.h >= S.MIN_HEIGHT_SHARE * h]
        if S.MIN_GROUP_WORDS <= len(kept) < len(boxes):
            other = group_lines(copies(kept))
            if valid_count(word_count(other)):
                docs.words[g], columns, n = kept, other, word_count(other)
    if not valid_count(n) and len(docs.numbers.get(g, [])) >= S.MIN_ANCHOR_NUMBERS:
        # the numbers give the count of a document whose words are split or merged
        anchored = anchored_slots(det, boxes, docs.numbers[g], reach, fill_slots)
        if anchored and valid_count(anchored.count):
            n = anchored.count
    cut = g >= 0 and bool(det.cut_sides(g))
    return Candidate(valid_count(n), not cut, n, g, columns)



def choose_document(det: detector.Detection, stats: InkStats, reach: InkReach, docs: Documents,
                    fill_slots: bool) -> tuple[Candidate, bool]:
    """
        The document read (see the module) and whether another whole one of
        MIN_OTHER_WORDS words or more makes the reading ambiguous. With no
        document of a valid count, the card areas may be parts of one sheet:
        every word together (ALL) is tried. Raises WordsNotFound if no
        document holds MIN_GROUP_WORDS words.
    """
    candidates = [count_document(det, stats, reach, docs, g, fill_slots)
                  for g, boxes in list(docs.words.items()) if len(boxes) >= S.MIN_GROUP_WORDS]
    if len(docs.words) > 1 and not any(c.valid for c in candidates):
        docs.words[S.ALL] = [b for boxes in docs.words.values() for b in boxes]
        docs.numbers[S.ALL] = list(det.numbers)
        candidates.append(count_document(det, stats, reach, docs, S.ALL, fill_slots))
        if candidates[-1].valid:
            candidates = [candidates[-1]]
    if not candidates:
        small = det.too_small()
        raise WordsNotFound("words too small" if small else "no words found", small=small)
    # a card cut by the frame is read only if no whole document has a valid number of words, and does not make
    # the reading of another one uncertain
    candidates.sort(key=Candidate.key, reverse=True)
    ambiguous = any(c.count >= S.MIN_OTHER_WORDS and c.whole for c in candidates[1:])
    return candidates[0], ambiguous



def choose_layout(det: detector.Detection, reach: InkReach, boxes: list[Box], numbers: list[Box], columns: Columns,
                  g: int, crossed: bool, size: tuple[int, int], found: list[Box] | None = None) -> Layout:
    """
        Layout of the words `boxes` of document `g` (its `numbers`), from its
        lines and columns `columns`, by the first mechanism that applies:
        slots of its numbers (a valid count, or the count of the lines);
        unless they leave word boxes out while a layout of the lines has a
        larger valid count; a grid of rows when it splits the list into more
        columns; aligned columns; when the lines each hold two words apart, a
        layout with more words in more columns; [2b] a title or fingerprint
        across the columns left out; on a free list, words written in rows;
        short columns mostly on the frame left out; and at last the lines of
        each column of its numbers, from every box found in the document
        before any was left out (`found`, numbered_columns).
    """
    count = word_count(columns)
    layout = Layout(columns, count)
    fill_slots = not crossed
    if len(numbers) >= S.MIN_ANCHOR_NUMBERS:
        # empty slots filled by their ink only when the lines alone do not make a valid count
        fill_slots = not crossed and not valid_count(count)
        anchored = anchored_slots(det, boxes, numbers, reach, fill_slots)
        if anchored and valid_count(anchored.count) and (not valid_count(count) or anchored.count == count
                                                         or det.channels.reassigned and anchored.count > count < len(numbers)):
            # with a reassigned detector, more numbers than lines: lines were merged (two stacked words in one word
            # box) or lost
            layout = Layout(anchored.columns, anchored.count, anchored)
    if layout.anchored is not None and not crossed:
        # slots of the numbers that leave word boxes out (numbers missed or taken in a word box): a layout of the
        # lines with a larger valid count is read instead (a title or a fingerprint across the columns left out,
        # a grid, columns aligned along the rows) (r-slanted-fingerprint, r-fingerprint-hypothesis)
        slots = [b for c in layout.anchored.columns for b in c]
        h = median_height(boxes)
        left = [b for b in boxes if not covered(slots, b) and b.a1 - b.a0 >= S.ANCHOR_LEFT_OUT_LENGTH * h]
        if left:
            bridged = bridged_columns(boxes)
            for other in ([bridged[0]] if bridged else []) + [grid_columns(boxes), aligned_columns(boxes)]:
                n_other = word_count(other) if other else 0
                if valid_count(n_other) and n_other > layout.count:
                    layout = Layout(other, n_other)
                    break
            else:
                layout.leaves_out = True
    if layout.anchored is None:
        grid = grid_columns(boxes)
        if grid is not None and valid_count(word_count(grid)) \
                and (not valid_count(layout.count) or len(grid) > len(layout.columns)):
            layout = Layout(grid, word_count(grid))
    if layout.anchored is None and not valid_count(layout.count):
        aligned = aligned_columns(boxes)
        if aligned is not None and valid_count(word_count(aligned)):
            layout = Layout(aligned, word_count(aligned))
    if layout.anchored is None and not crossed and valid_count(layout.count) and double_lines(layout.columns, boxes):
        # a valid count made of lines that each hold two words apart (two columns merged into one by boxes reaching
        # across the corridor): the layout with more words in more columns is read instead, the numbers first
        # (r-double-lines)
        for other in double_line_layouts(det, reach, boxes, numbers, fill_slots):
            n_other = word_count(other.columns)
            if valid_count(n_other) and n_other > layout.count and len(other.columns) > len(layout.columns):
                layout = Layout(other.columns, n_other, other.anchored)
                break
    if layout.anchored is None and not crossed:
        # [2b] a title or a fingerprint written across the columns: the list read without it (its boxes are then
        # outside the words, tried as the fingerprint), if the count is wrong or if it splits the list into more
        # columns (a count made valid by a column merged into one); not in the second search, whose words scribbled
        # over are already left out
        bridged = bridged_columns(boxes)
        if bridged is not None and (not valid_count(layout.count) or len(bridged[0]) > len(layout.columns)):
            layout = Layout(bridged[0], word_count(bridged[0]), bridged_rows=bridged[1])
    if g < 0 and layout.anchored is None and not valid_count(layout.count):
        for chained in (False, True):
            rows = row_words(boxes, chained)
            if rows is not None and valid_count(word_count(rows)):
                # words written in rows: each row is taken as a column, read in that order only; rows followed from
                # box to box (slanted rows close to each other) only if the rows as lines do not give a valid count
                layout = Layout(rows, word_count(rows), bridged_rows=layout.bridged_rows, in_rows=True)
                break
    if g < 0 and not valid_count(layout.count) and len(layout.columns) > 1:
        # short columns mostly on the frame are text of another sheet
        kept = [c for c in layout.columns if len(c) >= S.MIN_COLUMN_LINES
                and 2 * sum(touches_frame(det.to_photo(b.quad()), size, 8) for b in c) < len(c)]
        if kept and valid_count(word_count(kept)):
            layout.columns, layout.count = kept, word_count(kept)
    if not valid_count(layout.count) and numbers:
        # columns too close for a corridor whose numbers were partly missed (r-close-numbered-columns)
        banded = numbered_columns(found or boxes, numbers)
        if banded is not None and valid_count(word_count(banded)):
            layout = Layout(banded, word_count(banded))
    return layout



def double_line_layouts(det: detector.Detection, reach: InkReach, boxes: list[Box], numbers: list[Box],
                        fill_slots: bool):
    """
        Layouts tried in place of lines holding two words each (double_lines),
        in this order: the slots of the numbers (anchored_slots, with at least
        MIN_ANCHOR_NUMBERS numbers), a grid of words written in rows
        (grid_columns), columns aligned along the rows (aligned_columns).
    """
    if len(numbers) >= S.MIN_ANCHOR_NUMBERS:
        anchored = anchored_slots(det, boxes, numbers, reach, fill_slots)
        if anchored:
            yield Layout(anchored.columns, anchored.count, anchored)
    for find in (grid_columns, aligned_columns):
        columns = find(boxes)
        if columns is not None:
            yield Layout(columns, word_count(columns))



@dataclass
class Cut:
    """ A card reaching the frame (cut_card): sides cut after its text, their gaps, numbers to read, at the edge. """
    after: list[str] = field(default_factory=list)
    gaps: list[float] = field(default_factory=list)
    at_edge: bool = False
    first_number_needed: bool = False
    last_number_needed: bool = False



def cut_card(det: detector.Detection, g: int, lines: list[Box], count: int) -> Cut:
    """
        Card `g` reaching the frame: after its text or below it, cut if writing
        of the card is seen beyond its text on that side (at the edge),
        otherwise whole only if the number of its last word is its count
        (last_number_needed); before or above it, the first number must be 1
        (first_number_needed). A side after the text closer to the frame than
        CUT_AFTER_GAP heights is listed in `after` ("across" the columns or
        "below" the rows): a further column or row may lie out of the photo
        (handwriting.SeedReading.cut_after_text).
    """
    cut = Cut()
    if g < 0 or not det.cut_sides(g):
        return cut
    ux, uy = lines[0].ux, lines[0].uy
    h = median_height(lines)
    for nx, ny in det.cut_sides(g):
        if nx * ux + ny * uy > 0.5 or -nx * uy + ny * ux > 0.5:
            end = max(x * nx + y * ny for b in lines for x, y in b.quad())
            gap = (det.frame[(nx, ny)] - end) / h
            cut.gaps.append(round(float(gap), 2))
            if gap < S.CUT_AFTER_GAP and count < max(page.SEED_LENGTHS):
                # (a reading of the longest seed length cannot be the start of a longer seed)
                cut.after.append("across" if nx * ux + ny * uy > 0.5 else "below")
            beyond = [b for b in det.words + det.numbers if (b in det.numbers or b.score > 0)
                      and b.center[0] * nx + b.center[1] * ny > end + S.BEYOND_TEXT * h
                      and det.on_card(b.center, g)]
            if beyond:
                cut.at_edge = True
            else:
                cut.last_number_needed = True
        else:
            cut.first_number_needed = True
    return cut



class NumberReader:
    """ Numbers linked to the lines (`linked`), each read once on the photo (number_probabilities). """
    def __init__(self, image: Image.Image, det: detector.Detection, linked: dict[int, Box], fill: int, step):
        self.image, self.det, self.linked, self.fill, self.step = image, det, linked, fill, step
        self.read = {}


    def __call__(self, k: int) -> np.ndarray | None:
        if k not in self.read:
            q = self.det.to_photo(self.linked[k].quad(S.NUMBER_CROP_MARGINS))
            self.step(S.NUMBER_COST)
            page.stage(self.step, "numbers", len(self.read) + 1, len(self.linked))
            self.read[k] = number_probabilities(self.image, q, self.fill)
        return self.read[k]



def read_order(orders: list, number: NumberReader) -> list:
    """
        The orders left once the numbers are read, first where the orders
        disagree, until one of them leads by ORDER_MARGIN (order_by_numbers).
    """
    linked = number.linked
    if len(orders) > 1 and linked:
        positions = [{k: i for i, k in enumerate(o)} for o in orders]
        probabilities = {}
        for k in sorted(linked, key=lambda k: (len({p[k] for p in positions}) == 1, k)):
            p = number(k)
            if p is not None:
                probabilities[k] = p
            decided = order_by_numbers(orders, probabilities)
            if decided:
                return decided
    return orders



def sure_numbers(det: detector.Detection, lines: list[Box], number: NumberReader) -> dict[int, int]:
    """
        {line: value} of the numbers read, sure of their value (NUMBER_SURE)
        and linked to their line by the link map: the numbers checked against
        the order of the lines (numbers_contradict).
    """
    sure = {}
    for k, p in number.read.items():
        if p is None:
            continue
        v = int(np.argmax(p))
        b, n = lines[k], number.linked[k]
        if not S.LINK_CHANNEL:
            linked = max(b.a0 - n.middle, n.middle - b.a1) <= S.NUMBER_GAP * max(b.h, n.h)
        else:
            linked = det.link_score(n.center, b.start if n.middle < b.a0 else b.center) >= S.LINK_THRESHOLD
        if p[v] >= S.NUMBER_SURE and linked:
            sure[k] = v + 1
    return sure



def arrange(det: detector.Detection, stats: InkStats, reach: InkReach, merged: bool, crossed: bool,
            size: tuple[int, int]) -> tuple[Documents, Candidate, bool, Layout]:
    """ Documents, the one read, its ambiguity and its layout (choose_document, choose_layout). """
    docs = documents(det, merged)
    found = dict(docs.words)
    chosen, ambiguous = choose_document(det, stats, reach, docs, fill_slots=not crossed)
    g = chosen.document
    layout = choose_layout(det, reach, docs.words[g], docs.numbers.get(g, []), chosen.columns, g, crossed, size,
                           found.get(g, docs.words[g]))
    return docs, chosen, ambiguous, layout



def with_optional_words(det: detector.Detection, optional: list[Box], arranged):
    """
        The detection read and its arrangement (`arranged(det)`, see arrange)
        when the word boxes `optional` are seen by the fingerprint, check code
        or other-text channels (channel_words): without them if that gives a
        valid count, unless that layout is made of the slots of the numbers
        that leave word boxes out (Layout.leaves_out) while the layout with
        them has a larger valid count (numbers of the list partly missed, a
        word of the list under a check code line: b-check-code-under-2-columns).
    """
    kept = without_words(det, optional)
    try:
        without = arranged(kept)
    except WordsNotFound:
        return det, arranged(det)
    if not valid_count(without[3].count):
        return det, arranged(det)
    if without[3].leaves_out:
        try:
            other = arranged(det)
        except WordsNotFound:
            return kept, without
        if valid_count(other[3].count) and other[3].count > without[3].count:
            return det, other
    return kept, without



def find_words(image: Image.Image, step=page.no_step, fingerprint: FingerprintJudge | None = None,
               crossed: bool = False, extra: bool = False, merged: bool = False) -> WordLayout:
    """
        Words of the card or list on `image` (upright grayscale photo, full
        resolution) found by the detector (see the steps above).
        `fingerprint`: judge of a line read as a master key fingerprint
        (fingerprint_lines.FingerprintJudge); a line it accepts is left out of
        the words (`layout.fingerprint`). Raises WordsNotFound if no document
        with a valid number of words is found.
        [2b] With `crossed`, the words scribbled over are left out
        (without_crossed_out). With `extra`, the list is read without one or
        two rows at its start or end that read as a fingerprint, a label or no
        word (FingerprintSearch.without_extra_rows); WordsNotFound if no such
        set of rows is found. `layout.extra_lines` (without `extra`): a list
        numbered on most of its lines, with a valid count, every word box on
        one of its lines, some of whose lines have no number while such a set
        of rows exists: worth reading with `extra` (handwriting.read_seed).
        With `merged`, the card kernels are ignored: every word is on one list
        (a list whose numbers contradict its order, read again with the words
        of another document).
    """
    if not extra and detector.channels().reassigned:
        # with a detector of reassigned channels, the search runs in the handwriting library (native/hw_words.c,
        # ); the code below serves the detector of Haller-1
        from .context import find_words as find_words_c
        return find_words_c(image, step, fingerprint, crossed, merged)
    det = detector.detections(image, step)
    page.stage(step, "lines")
    size = det.maps.shape[2], det.maps.shape[1]
    stats = InkStats(image, det)
    if crossed:
        det = without_crossed_out(det, stats)
    det, optional = channel_words(det)
    fill = int(np.median(np.asarray(image.reduce(16))))
    reach = InkReach(image, det, fill)
    if optional:
        det, (docs, chosen, ambiguous, layout) = with_optional_words(
            det, optional, lambda d: arrange(d, stats, reach, merged, crossed, image.size))
    else:
        docs, chosen, ambiguous, layout = arrange(det, stats, reach, merged, crossed, image.size)
    if det.channels.reassigned and not valid_count(layout.count):
        # lines of the fingerprint, code and other-text channels on no word box, tried as words, kept only if they give
        # a valid count: a word of the list seen only by those channels (the last word of a list in the place of a
        # check code, close columns)
        lines = [b for b in line_boxes(det) if not covered(det.found_words(), b)]
        if lines:
            more = copy.copy(det)
            more.words = list(det.words) + lines
            try:
                other = arrange(more, stats, reach, merged, crossed, image.size)
                if valid_count(other[3].count):
                    det, (docs, chosen, ambiguous, layout) = more, other
            except WordsNotFound:
                pass
    fp = FingerprintSearch(image, det, fill, reach, fingerprint)
    g = chosen.document
    boxes, numbers = docs.words[g], docs.numbers.get(g, [])
    columns, count, anchored = layout.columns, layout.count, layout.anchored
    by_channel = det.channels.reassigned
    # every line extended by the ink of its row, up to the boxes around it (words found only by the ink of an empty
    # numbered slot are left as found)
    on_line = lambda done, total: page.stage(step, "lines", done, total)  # noqa: E731
    ink_extend(reach, columns, det.found_words() + list(det.numbers) + [b for c in columns for b in c] + obstacles(det),
               anchored.synthetic if anchored else frozenset(), on_line=on_line)
    found = FingerprintLine()
    removed_lines, strong = [], False
    code_found = None
    if not extra and g < 0 and anchored is None and not valid_count(count) \
            and getattr(fingerprint, "code", None) is not None:
        # a check code written below the last word (code_lines.py): one of the last two lines of a column that reads
        # as the code is left out of the words, before a fingerprint is looked for among them
        columns, code_found = code_among_lines(columns, count, lambda b: fp.crop(b, S.CROP_VARIANTS[0]), fingerprint.code)
        count = word_count(columns)
    if extra:
        # [2b] rows at the start or the end of a list that may not be words
        if g >= 0 or anchored is not None or getattr(fingerprint, "role", None) is None:
            raise WordsNotFound("no extra lines")
        rows = fp.without_extra_rows(boxes, numbers)
        columns, count = rows.columns, word_count(rows.columns)
        removed_lines, strong, found = rows.removed, rows.strong, rows.found
    elif g < 0 and anchored is None and not valid_count(count) and fingerprint is not None:
        # [2b] a line that may be a fingerprint written with the words
        among = fp.among_lines(columns, count, boxes, numbers)
        if among is not None:
            columns, found = among
            count = word_count(columns)
    at_edge = any(column_at_edge(c, size) for c in columns) \
        or any(touches_frame(det.to_photo(b.quad()), image.size) for c in columns for b in c)
    if not valid_count(count):
        raise WordsNotFound(f"{count} lines found", at_edge=at_edge, line_count=count, card=g >= 0 and at_edge)
    lines = [b for c in columns for b in c]
    if found.crop is None and fingerprint is not None and not extra and by_channel:
        # the fingerprint line from its channel, on the strict thresholds, then on the loose margin (optional check);
        # no search among the lines outside the words (phase 2c: it ran on 63 % of the
        # photos for 205 verified seeds out of 14 111, 2 of 2 943 on the tuning benches without it)
        found = channel_fingerprint(fp, det, g, columns, on_line, loose=False)
        if found.crop is None:
            # the word boxes left out of the layout joined to the lines of the channel, on the strict thresholds, one
            # crop each: a fingerprint whose digits were taken by the word channel, or seen by it only
            found = channel_fingerprint(fp, det, g, columns, on_line, loose=False, left_out=True,
                                        crops=S.FINGERPRINT_CROPS[:1])
        if found.crop is None and det.cards:
            # on a card, the fingerprint written under the check code may be seen by the other-text channel only: its
            # lines on the strict thresholds, one crop each
            found = channel_fingerprint(fp, det, g, columns, on_line, loose=False, role="other_text",
                                        crops=S.FINGERPRINT_CROPS[:1])
        if found.crop is None:
            found = channel_fingerprint(fp, det, g, columns, on_line)
    elif found.crop is None and fingerprint is not None and not extra:
        # [2b] a line of the document outside the words is tried as the fingerprint before it is taken for a word
        # left out
        found = fp.outside_words(g, columns, lines, boxes, layout.bridged_rows, on_line)
    # a line checked as an optional fingerprint outside the rows across the columns stays a word left out until its
    # fingerprint matches (the guard against a word left out of the list then applies)
    kept_out = [found.line] if found.line is not None and found.line is not found.loose else []
    kept_out += found.other_lines
    kept_out += [code_found[0]] if code_found is not None else []
    left = [b for b in det.words if not covered(lines + kept_out + removed_lines, b)]
    words_left = [LeftOutWord(b.score, (b.a1 - b.a0) / b.h, det.card_of(b.center) != g) for b in left]
    linked = anchored.numbers if anchored else link_numbers(det, lines, numbers)
    quads = [[det.to_photo(b.quad(m)) for b in lines] for m in S.CROP_VARIANTS]
    cut = cut_card(det, g, lines, count)
    at_edge = at_edge or cut.at_edge
    orders = anchored.orders if anchored else [list(range(count))] if layout.in_rows else candidate_orders(columns)
    number = NumberReader(image, det, linked, fill, step)
    if cut.first_number_needed and not at_edge:
        p = number(orders[0][0]) if orders[0][0] in linked else None
        at_edge = p is None or p[0] < 0.5
    orders_found = len(orders)
    orders = read_order(orders, number)
    incoherent, checked = False, 0
    if number.read:
        # numbers read, sure of their value and linked to their line by the link map, that contradict every order left
        # (a list missing its first words, a fingerprint whose digits were taken for numbers): the list is incoherent
        sure = sure_numbers(det, lines, number)
        checked = len(sure)
        incoherent = numbers_contradict(orders, sure)
    if cut.last_number_needed and not at_edge:
        last = orders[0][-1] if len(orders) == 1 else None
        p = number(last) if last in linked else None
        at_edge = p is None or len(p) < count or p[count - 1] < 0.5

    def crop(k, variant):
        return rectified_crop(image, quads[variant][k], fill)

    kind = "list" if g < 0 else ("card24" if count > 12 else "card12")
    out = WordLayout(kind, count, orders, len(S.CROP_VARIANTS), crop, lambda k: quads[0][k],
                     complete=not (at_edge or ambiguous))
    out.doubtful = anchored.synthetic if anchored else set()
    out.fingerprint = fp.read_crop(found.crop)
    out.fingerprint_others = [fp.read_crop(c) for c in found.others]
    out.fingerprint_hypothesis = found.hypothesis
    out.fingerprint_optional = found.optional
    out.fingerprint_single = found.optional and found.loose is not None
    # The second reading without label or fingerprint rows (read_seed, `extra`) is offered only when every word box is
    # on a line of the list: a word left out (a title, words of another document) closes it. Offering it also when
    # words are left out (C6) gained no seed on the frozen benches and cost up to 88 s more on a Pi Zero.
    # (not with a reassigned detector: the second reading changed no reading of the tuning benches, phase 2c)
    out.extra_lines = not by_channel and not words_left and g < 0 and anchored is None and found.crop is None and fingerprint is not None \
        and len(linked) >= S.MIN_ANCHOR_NUMBERS and len(linked) < count and bool(extra_line_sets(boxes))
    out.extra_lines_removed = len(removed_lines)
    out.extra_lines_strong = strong
    found_lines = count + max(1, len(removed_lines))
    out.not_found = WordsNotFound(f"{found_lines} lines found", at_edge=at_edge, line_count=found_lines) \
        if found.hypothesis else None
    out.lengths = [(b.ink if b.ink is not None else b.a1 - b.a0) / b.h for b in lines]
    out.extra_words = words_left
    out.left_out_centers = [tuple(det.to_photo([b.center])[0]) for b in left]
    out.orders_found = orders_found
    out.numbers_linked = len(linked)
    out.numbers_read = len(number.read)
    out.anchored = anchored is not None
    out.numbers_incoherent = incoherent
    out.cut_after, out.cut_gaps = cut.after, cut.gaps
    out.numbers_checked = checked
    out.merged = merged
    # lines of the check code (channel 4 of a reassigned detector), longest first, not read here: each is a candidate
    # for its reader (code_lines.attach_check_code); the channel also fires on other short lines (the label of a
    # fingerprint line, a piece of the code), which the reader rejects
    code = [b for b in det.lines.get("code", []) if det.in_document(b.center, g)]
    code.sort(key=lambda b: -(b.a1 - b.a0))
    out.code_outlines = [det.to_photo(b.quad()) for b in code]
    out.codes = [rectified_crop(image, det.to_photo(b.quad(S.CROP_VARIANTS[0])), fill) for b in code]
    if code_found is not None:
        # the line of the list read as the code (code_among_lines), cut again from its frame fitted to its ink
        out.codes = [fp.read_crop(code_found[1])]
    # lines of the fingerprint and other-text channels left out of the reading (on no line of the words, not the
    # fingerprint line, holding no word), longest first: tried for the code when no line of the code channel reads as
    # one (a code seen by those channels only), for a verified seed (code_lines.attach_check_code)
    taken = lines + kept_out + removed_lines
    more = [b for role in ("fingerprint", "other_text") for b in det.lines.get(role, [])
            if det.in_document(b.center, g) and not covered(taken, b) and not any(covers(b, w.center) for w in lines)]
    more.sort(key=lambda b: -(b.a1 - b.a0))
    out.codes_more = [rectified_crop(image, det.to_photo(b.quad(S.CROP_VARIANTS[0])), fill) for b in more]
    # words held by a card kernel (in this document or another one): reading them as one list may change something
    out.cards_held = any(k >= 0 for k in docs.words)
    return out
