"""
    Reading of a seed handwritten on paper, from a photo: the official
    SeedSigner 12- or 24-word card, another printed card, or a free list of 12
    to 24 words (any paper, one or more columns, with or without numbers).

        reading = read_seed(image, progress, on_word)
        analysis = reading.analyze(confirmed)
        trust = reading.trust(confirmed)

    Each word is found and cut out of the photo by the word detector of
    Haller-1 and the search of the layout (detector.py, search.py),
    normalized (preprocess.py), read by a small neural network (word_model.py)
    and scored against the 2 048 BIP39 words (decoder.py, reading.py); the
    checksum then chooses the seed among the plausible readings and flags
    uncertain words (checksum.py). A single multitask reader reads the words,
    the line numbers (on their own crops) and the master key fingerprint; a
    line outside the words is told apart as a word or a fingerprint by the
    ratio of the likelihoods of both grammars (line_roles.py). The reading
    order comes from the numbers when they tell it, otherwise from the
    geometry of the lines and columns. The result must always be reviewed by
    the user against the paper.

    A seed is only verified when the master key fingerprint written with the
    words is read and matches them (verification.py). Otherwise, however sure
    each word is, the reading is never called valid, sure or verified: its
    trust level (see Trust) only says how often such readings are fully right.

    Modules of the harness: settings (every
    threshold), boxes (geometry), grouping (lines, columns, grids), numbers
    (numbers, anchored slots, orders), ink (extension of the lines by their
    ink), fingerprint_lines (search of the fingerprint line among the word
    boxes), search (find_words), reading, line_roles, verification, progress.
"""
from __future__ import annotations

from PIL import Image

from . import code_lines, detector
from . import settings as S
from .engine import load_engine
from .line_roles import (fingerprint_hypothesis_margin, guard, guard_roles, is_fingerprint, line_llr, line_role,
                         word_roles)
from .page import WordsNotFound
from .preprocess import normalize_word
from .progress import ATTEMPTS, Progress
from .reading import (LayoutReader, SeedReading, Trust, WordReading, clear_caches, combine, read_layout, read_page,
                      read_words, reading_cost, top_probability)
from .settings import TRUST_HIGH, TRUST_LOW, TRUST_MEDIUM, TRUST_VERIFIED
from .verification import (FingerprintBudget, PendingCheck, check_fingerprint, fingerprint_candidates,
                           match_fingerprints, resolve_fingerprints)
from .word_model import MODEL_PATH

# public names, kept for the views, the tests and the bench tools
__all__ = ["read_seed", "WordsNotFound", "SeedReading", "WordReading", "Trust", "Progress", "load_engine",
           "TRUST_LOW", "TRUST_MEDIUM", "TRUST_HIGH", "TRUST_VERIFIED", "ATTEMPTS", "MODEL_PATH", "normalize_word",
           "LayoutReader", "combine", "read_layout", "read_page", "read_words", "top_probability", "line_llr",
           "is_fingerprint", "word_roles", "guard", "guard_roles", "FingerprintBudget", "PendingCheck",
           "check_fingerprint", "fingerprint_candidates", "match_fingerprints", "resolve_fingerprints",
           "search_and_read", "Judge"]



class Judge:
    """
        Fingerprint judge given to the search (fingerprint_lines.FingerprintJudge),
        reporting each network reading to `progress`: a line accepted on the
        strict thresholds (is_fingerprint), its loose margin
        (fingerprint_hypothesis_margin), what a row reads as (line_role).
    """
    def __init__(self, progress: Progress):
        self.progress = progress
        self.tried = [0, 0]  # readings of lines tried as a fingerprint, rows tried as a label or a fingerprint (shown)


    def _line_read(self):
        # each network reading a line tried as a fingerprint moves the counter (2-4 s per line on a Pi Zero)
        self.tried[0] += 1
        self.progress.stage("spare", self.tried[0])


    def _row_read(self):
        # each network reading a row tried as a label or a fingerprint moves the counter
        self.tried[1] += 1
        self.progress.stage("rows", self.tried[1])


    def __call__(self, crop: Image.Image) -> bool:
        self.progress.step(S.WORD_COST)
        return is_fingerprint(crop, self._line_read)


    def margin(self, crop: Image.Image) -> float | None:
        self.progress.step(S.WORD_COST)
        self._line_read()
        return fingerprint_hypothesis_margin(crop)


    def code(self, crop: Image.Image) -> bool:
        """ A line of the list that reads as the check code (code_lines.code_among_lines). """
        self.progress.step(S.WORD_COST)
        return code_lines.CHECK_CODE and code_lines.is_code(crop)


    def role(self, crops: list[Image.Image]):
        self.progress.step(2 * S.WORD_COST)
        self.progress.stage("rows", self.tried[1] or None)
        return line_role(crops, self._row_read)



def search_and_read(find, gray: Image.Image, progress: Progress, on_word, pool: list, judge) \
        -> tuple[SeedReading | None, list, Exception | None]:
    """
        (reading, its plausible seeds, None) of the words found by `find`
        (`judge`: see detector.find_words), or (None, [], WordsNotFound) if
        it finds none. The most probable valid seeds are appended to `pool`
        (see reading.read_layout).
    """
    plausible = []
    try:
        layout = find(gray, progress, fingerprint=judge)
    except WordsNotFound as e:
        return None, plausible, e
    progress.expect(progress.remaining + reading_cost(layout))
    reading = read_words(layout, progress, on_word, plausible, pool)
    doubtful = getattr(layout, "doubtful", set())
    if doubtful:
        # words found only on the word map are never certain
        order = layout.orders[0]
        reading.doubtful |= set(range(layout.count)) if len(layout.orders) > 1 else {order.index(k) for k in doubtful}
        reading.changed()
    return reading, plausible, None



def rank(reading: SeedReading | None) -> tuple:
    """ Order of two readings of a photo: verified, then status, then probability of the seed. """
    if reading is None:
        return (False, -1, 0.0)
    analysis = reading.analyze()
    return (reading.verified, S.STATUS_RANK[analysis.status], analysis.confidence)



def read_seed(image: Image.Image, progress=None, on_word=None, on_stage=None) -> SeedReading:
    """
        Reads the seed written on `image` (upright photo, full resolution).
        `progress(fraction)` is called as the reading goes, at least every
        second or so on a Pi Zero; `on_word(layout, k, word_reading)` after the
        first reading of each word; `on_stage` receives what the reading does
        (see progress.py), for display only. Raises WordsNotFound if no
        document with a valid number of words is found.

        The words are found by the detector (detector.find_words) and read;
        a valid seed then goes through the guards (line_roles.guard), and a
        fingerprint line written with the words is checked
        (verification.check_fingerprint). A reading neither verified nor valid
        is tried again without the words that may be scribbled over (see
        settings.CROSSED_OUT); the second one is kept if it is verified, or
        else has a better status, or else a more probable seed.
    """
    progress = Progress(progress or (lambda fraction: None), S.DETECTOR_COST + 12 * S.WORD_COST, on_stage)
    from .engine import _engine
    if not _engine:
        progress.stage("load")
        progress.expect(progress.remaining + S.LOAD_COST)
        load_engine()
        progress.step(S.LOAD_COST)
    gray = image.convert("L")
    detector._detections.clear()
    clear_caches()
    if detector.channels().reassigned:
        # with a detector of reassigned channels, the whole reading runs in the handwriting library (native/hw_seed.c,
        # ); the code below serves the detector of Haller-1
        from .context import read_seed as read_seed_c
        try:
            reading = read_seed_c(gray, progress)
        finally:
            clear_caches()
        if on_word:
            for k in range(len(reading.words)):
                on_word(reading.layout, reading.order[k], reading.words[k])
        progress.report(1.0)
        return reading
    judge = Judge(progress)
    budget = FingerprintBudget()
    # the first search compares its FIRST_SEARCH_CHECKS most probable seeds at once (a match spares the second
    # search), the second one none: their other candidates are compared together at the end (see FingerprintBudget)
    now = {False: S.FIRST_SEARCH_CHECKS, True: 0}

    def attempt(crossed: bool):
        pool = []
        progress.start_attempt("crossed" if crossed else "first")

        def find(image, step, fingerprint):
            return detector.find_words(image, step, fingerprint=fingerprint, crossed=crossed)

        reading, _, not_found = search_and_read(find, gray, progress, on_word, pool, judge)
        if not crossed and reading is not None and reading.layout.numbers_incoherent and not reading.layout.cards_held:
            # no card kernel holds words: the list read without them is the same one
            reading.numbers_incoherent = True
            reading.mark_disputed()
        elif not crossed and reading is not None and reading.layout.numbers_incoherent:
            # numbers read that contradict the order of the words: read again as one list with the words of every
            # document (a part of the sheet taken for a card); kept if its numbers are read and agree with its order,
            # otherwise the first reading is kept with every word uncertain
            merged_pool = []

            def find_merged(image, step, fingerprint):
                return detector.find_words(image, step, fingerprint=fingerprint, merged=True)

            other, _, _ = search_and_read(find_merged, gray, progress, on_word, merged_pool, judge)
            if other is not None and not other.layout.numbers_incoherent \
                    and other.layout.numbers_checked >= S.MIN_NUMBERS_READ:
                reading = other
                pool[:] = merged_pool
            else:
                reading.numbers_incoherent = True
                reading.mark_disputed()
        if not crossed and reading is not None and reading.layout.extra_lines and reading.fingerprint_crop is None \
                and not reading.verified:
            # [2b] a list numbered on most of its lines, with lines without a number: read again without one or two
            # rows at its start or end that read as a fingerprint or a label (fingerprint_lines.extra_line_sets); one
            # fingerprint check at most per attempt, as on the other paths (none was made here)
            extra_pool = []
            progress.start_attempt("extra")

            def find_extra(image, step, fingerprint):
                return detector.find_words(image, step, fingerprint=fingerprint, extra=True)

            other, _, _ = search_and_read(find_extra, gray, progress, on_word, extra_pool, judge)
            if other is not None:
                if other.analyze().status == "valid":
                    progress.stage("guard")
                    guard(other)
                if other.fingerprint_crop is not None:
                    other = check_fingerprint(other, extra_pool, progress, budget=budget, now=now[crossed])
                if other.verified or reading is None and not other.layout.fingerprint_hypothesis:
                    return other, None
                if reading is not None and other.layout.extra_lines_strong:
                    # rows read as a fingerprint (strict thresholds) or a label, not verified without them
                    reading.extra_lines = True
            progress.start_attempt("first")
        if reading is None:
            return None, not_found
        if code_lines.CHECK_CODE:
            # lines kept out as fingerprints that read as the check code are not compared as fingerprints
            code_lines.set_aside_code_lines(reading)
        if reading.analyze().status == "valid":
            progress.stage("guard")
            guard(reading)
        if reading.fingerprint_crop is not None:
            # a line read as a fingerprint, on the strict thresholds or (optional check) on the loose margin: a match
            # verifies the seed; a line that contradicts every seed compared leaves every word uncertain, whatever path
            # of the search found it (phase 2c: the safety of a reading does not depend on the detector). A single
            # optional line outside the rows across the columns is read on its crop only, whose outputs were computed
            # for the loose margin
            reading = check_fingerprint(reading, pool, progress, trim=not reading.layout.fingerprint_single,
                                        budget=budget, now=now[crossed])
        return reading, None

    try:
        reading, not_found = attempt(False)
        if not (reading is not None and (reading.verified or reading.analyze().status == "valid")):
            # [2b] neither verified nor valid: a second search without the words that may be scribbled over (see
            # settings.CROSSED_OUT), kept if it reads better (it also saves lists of printed cards whose first layout
            # fails: kept with a crossed-out channel)
            other, _ = attempt(True)
            if rank(other) > rank(reading):
                reading = other
        verified = resolve_fingerprints(budget, progress)
        if verified is not None:
            reading = verified
        if reading is not None and not reading.verified and reading.analyze().status == "valid":
            # last: words that read as no single word make a valid seed uncertain (the searches are unchanged)
            guard_roles(reading)
        if reading is not None and code_lines.CHECK_CODE:
            # the check code below the words, compared with the seed read (verification mode; it changes no word)
            progress.stage("code")
            code_lines.attach_check_code(reading, gray)
    finally:
        detector._detections.clear()
        clear_caches()
    if reading is None:
        raise not_found
    progress.report(1.0)
    return reading
