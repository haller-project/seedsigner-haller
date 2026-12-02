"""
    Fingerprint line of a reassigned detector, taken from its fingerprint
    channel: the boxes of channel 3 on the
    document are grouped into lines (grouping.group_lines), each line is
    extended by the ink of its row (digits partly missed by the channel) and
    given to the fingerprint judge of the reading, the longest lines first.
    No search among the word boxes: the word channel holds no fingerprint.
"""
from __future__ import annotations

from . import settings as S
from .boxes import Box, copies, covered, covers
from .fingerprint_lines import FingerprintLine, FingerprintSearch, with_number
from .grouping import Columns, group_lines
from .ink import ink_extend



def channel_lines(det, g: int, role: str = "fingerprint") -> list[Box]:
    """
        Lines of the channel `role` (fingerprint by default) on document `g`
        (its card, or the free words when the line is off every card),
        longest first.
    """
    boxes = [b for b in det.lines.get(role, []) if det.in_document(b.center, g)]
    return [line for column in group_lines(copies(boxes)) for line in column]



def channel_fingerprint(fp: FingerprintSearch, det, g: int, columns: Columns, on_line=None,
                        loose: bool = True, role: str = "fingerprint", crops=None) -> FingerprintLine:
    """
        The fingerprint line of document `g` from the fingerprint channel:
        each line of channel_lines, extended by the ink of its row up to the
        words, numbers and other lines around it (gap INK_DIGIT_GAP), is
        tried on FINGERPRINT_CROPS (also widened to the numbers at its ends:
        digits taken for a number), the longest FINGERPRINT_MAX_LINES lines
        first. One line or two (with and without a passphrase) accepted by
        the judge; with none and `loose`, the one line passing the loose
        margin (on any of its crops) is checked as an optional fingerprint
        (kept only if it matches a seed). An empty FingerprintLine if no line is found.
        `role`, `crops`: the lines of another channel (other_text: on a card,
        the fingerprint written under the check code may be seen by that
        channel only), tried on `crops` alone, without the widening to the
        numbers.
    """
    found = FingerprintLine()
    words = [b for c in columns for b in c]
    # a line of the channel kept among the words of the layout (a word partly covered by the channel) is a word
    lines = [b for b in channel_lines(det, g, role) if not covered(words, b)
             and not any(covers(b, w.center) for w in words)]
    if not lines:
        return found
    around = det.found_words() + list(det.numbers) + words + list(det.lines.get("code", [])) \
        + list(det.lines.get("other_text", []))
    ink_extend(fp.reach, [lines], around, gap=S.INK_DIGIT_GAP, on_line=on_line)
    tried = sorted(lines, key=lambda b: -(b.a1 - b.a0))[:S.FINGERPRINT_MAX_LINES]
    accepted, first_crops = [], []
    for line in tried:
        wide = with_number(line, det.numbers, after=True) if crops is None else None
        boxes = [wide] * (wide is not None) + [line]
        # the loose margin is tried on each crop until one passes
        first_crops.append((line, [fp.crop(line, m) for m in S.FINGERPRINT_CROPS] if loose else []))
        crop = fp.first_accepted(boxes, crops)
        if crop is not None:
            accepted.append((line, crop))
    margin_of = getattr(fp.judge, "margin", None)
    if not accepted and loose and margin_of is not None:
        passing = [(line, next(c for c in crops if margin_of(c) is not None)) for line, crops in first_crops
                   if any(margin_of(c) is not None for c in crops)]
        if len(passing) == 1:
            accepted, found.optional = passing, True
            found.loose = passing[0][0]
    if len(accepted) in (1, 2):
        found.line, found.crop = accepted[0]
        found.others = [crop for _, crop in accepted[1:]]
        found.other_lines = [line for line, _ in accepted[1:]]
    return found
