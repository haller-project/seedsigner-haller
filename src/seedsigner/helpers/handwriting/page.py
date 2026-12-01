"""
    Words found on a photo (WordLayout) and the failure to find them
    (WordsNotFound), shared by the word detector (detector.py) and the reading
    (__init__.py).
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from PIL import Image

SEED_LENGTHS = (12, 15, 18, 21, 24)



class WordsNotFound(Exception):
    """
        No card was found on the photo, and no list with a valid number of lines.
        `at_edge`: the ink of the list reaches the edge of the photo, so lines are
        probably cut off by the frame.
        `line_count`: number of lines found in the list, if any.
        `card`: the words are those of a card, part of which is out of the photo.
        `small`: no word was found but faint writing too small to be read was
        seen: the camera should come closer.
    """
    def __init__(self, message: str, at_edge: bool = False, line_count: int = 0, card: bool = False,
                 small: bool = False):
        super().__init__(message)
        self.at_edge = at_edge
        self.line_count = line_count
        self.card = card
        self.small = small



class LeftOutWord(NamedTuple):
    """ Word box left out of the reading: its score, its length in heights, on another document. """
    score: float
    length: float
    other_document: bool



class WordLayout:
    """
        Words found on a photo.

        kind: "card12", "card24" or "list"
        count: number of words
        orders: possible reading orders (lists of word indices); the first one
            reads column by column, a second one row by row is given for two
            columns of equal length
        variants: number of crop variants per word (crop(k, variant))
        alternative: None, or a function returning the layout to read if this
            one gives no valid seed; it raises WordsNotFound if there is none
        complete: False if text is left out of the crops, so that the number
            of words is uncertain, or if the card is too small in the photo:
            no word is then certain unless confirmed
        number_crop: None, or a function returning the grayscale crop of the
            number written before word k, or None if none was found
        fingerprint: None, or the grayscale crop of a line left out of the
            words because it reads as a master key fingerprint
            (fingerprint_lines)

        Set by the search (search.find_words), read by the reading:
        doubtful: word indices never certain (slots found by the ink only)
        fingerprint_others: crops of a second fingerprint line
        fingerprint_hypothesis: the fingerprint line is a hypothesis (loose
            margin): kept as read only if it matches no seed, `not_found`
            otherwise describing the list with it
        fingerprint_optional, fingerprint_single: the line is checked, the
            list kept as read if it matches no seed; on a single crop
        extra_lines: worth reading again without one or two rows at its start
            or end (search with `extra`); extra_lines_removed, extra_lines_strong:
            rows left out by that search, all read on strict thresholds or
            as labels
        lengths: length of each word, in heights
        extra_words: word boxes left out of the reading (LeftOutWord)
        left_out_centers: centers of those boxes on the photo
        orders_found, numbers_linked, numbers_read, numbers_checked: orders
            before the numbers chose, numbers linked, read, sure and checked
        anchored: slots anchored on the numbers
        numbers_incoherent: numbers read that contradict every order
        cut_after, cut_gaps: sides of a card cut by the frame after its text
            ("across", "below") and the gaps to the frame, in heights
        merged: read with every card kernel ignored
        cards_held: a card kernel holds words
    """
    def __init__(self, kind: str, count: int, orders: list[list[int]], variants: int, crop, outline,
                 alternative=None, complete: bool = True, number_crop=None):
        self.kind = kind
        self.count = count
        self.orders = orders
        self.variants = variants
        self._crop = crop
        self._outline = outline
        self.alternative = alternative
        self.complete = complete
        self.number_crop = number_crop
        self.fingerprint = None
        self.doubtful = set()
        self.fingerprint_others = []
        self.fingerprint_hypothesis = False
        self.fingerprint_optional = False
        self.fingerprint_single = False
        self.extra_lines = False
        self.extra_lines_removed = 0
        self.extra_lines_strong = False
        self.not_found = None
        self.lengths = []
        self.extra_words = []
        self.left_out_centers = []
        self.orders_found = len(orders)
        self.numbers_linked = 0
        self.numbers_read = 0
        self.anchored = False
        self.numbers_incoherent = False
        self.cut_after, self.cut_gaps = [], []
        self.numbers_checked = 0
        self.merged = False
        self.cards_held = False


    def crop(self, k: int, variant: int = 0) -> Image.Image | None:
        """
            Grayscale crop of word k. Variant 0 is the first reading, the
            others are wider or taller bands around the word (None when
            there is no such crop).
        """
        return self._crop(k, variant)


    def outline(self, k: int) -> list[tuple[float, float]]:
        """
            Corners of crop k (variant 0) on the photo, clockwise from the top
            left.
        """
        return self._outline(k)



def no_step(cost: float):
    """
        Default `step` function: the progress is not reported.
    """



def stage(step, *args):
    """
        Reports a stage of the reading to `step` if it takes them
        (handwriting.Progress.stage), for display only.
    """
    report = getattr(step, "stage", None)
    if report is not None:
        report(*args)



def homography(src: list, dst: list) -> np.ndarray:
    """
        Pillow PERSPECTIVE coefficients mapping the points dst (output) to the
        points src (input); least squares fit beyond 4 points.
    """
    a, b = [], []
    for (u, v), (x, y) in zip(dst, src):
        a.append([u, v, 1, 0, 0, 0, -x * u, -x * v])
        b.append(x)
        a.append([0, 0, 0, u, v, 1, -y * u, -y * v])
        b.append(y)
    if len(src) > 4:
        return np.linalg.lstsq(np.array(a, float), np.array(b, float), rcond=None)[0]
    return np.linalg.solve(np.array(a, float), np.array(b, float))
