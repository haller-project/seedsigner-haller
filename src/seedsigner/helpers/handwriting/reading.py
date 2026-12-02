"""
    Reading of the words of a layout (detector.find_words): each crop is
    normalized (preprocess.py), read by the reader (word_model.py) and scored
    against the 2 048 BIP39 words (decoder.py); the least probable words are
    read again on their other crops; the checksum then chooses the seed among
    the plausible readings and orders (checksum.py). A SeedReading holds the
    words read and the trust in them.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image

from . import engine, native
from . import settings as S
from .boxes import gray
from .checksum import Analysis, MIN_PLAUSIBLE_SEED, MIN_SEED_PROBABILITY
from .decoder import free_reading, number_probabilities
from .page import WordLayout, WordsNotFound
from .preprocess import normalize_word
from .progress import Progress



class WordReading:
    """
        image: grayscale crop of the handwritten word
        candidates: (word, log-likelihood) pairs, most likely first
        abbreviated: candidates read in their abbreviated form (see
            decoder.ABBREVIATION_LETTERS)
        fit: log-likelihood of the best word less that of the free reading
            of the reader (0 or less; see settings.WORD_FIT_LOW)
    """
    def __init__(self, image: Image.Image, candidates: list[tuple[str, float]], abbreviated: frozenset = frozenset(),
                 fit: float = 0.0):
        self.image = image
        self.candidates = candidates
        self.abbreviated = abbreviated
        self.fit = fit


    def letters(self, word: str) -> int:
        """
            Number of letters of `word` as written: ABBREVIATION_LETTERS if it
            was read abbreviated.
        """
        from .decoder import ABBREVIATION_LETTERS
        return ABBREVIATION_LETTERS if word in self.abbreviated else len(word)



class Trust:
    """
        Trust in a reading.

        verified: the fingerprint written with the words matches the seed
        level: TRUST_LOW, TRUST_MEDIUM, TRUST_HIGH or TRUST_VERIFIED
        rate: lowest share of fully right seeds announced for the level (see
            settings.TRUST_RATES)
    """
    def __init__(self, level: int):
        self.level = level
        self.verified = level == S.TRUST_VERIFIED
        self.rate = S.TRUST_RATES[level]


    def __repr__(self):
        return f"Trust({self.level})"



class SeedReading:
    """
        kind: "card12", "card24" or "list"
        words: one WordReading per position
        min_seed_probability: see checksum.Analysis
        complete: False if text was left out of the crops, so that the number
            of words is uncertain: no word is then certain unless confirmed
        doubtful: positions never certain unless confirmed
        layout, order, reader: the layout read, its order, its LayoutReader
            (None for a reading verified by its fingerprint)
        fingerprint_crop, fingerprint_others: crops of the fingerprint lines
        fingerprint: the check of the fingerprint (fingerprint.FingerprintCheck)
        verified: the fingerprint matches the seed
        ambiguous_order, numbered, disputed, extra_lines, numbers_incoherent:
            see trust()
    """
    def __init__(self, kind: str, words: list[WordReading], min_seed_probability: float = MIN_SEED_PROBABILITY,
                 complete: bool = True):
        self.kind = kind
        self.words = words
        self.min_seed_probability = min_seed_probability
        self.complete = complete
        self.doubtful = set() if complete else set(range(len(words)))
        self.ambiguous_order = False
        self.numbered = False
        self.disputed = False
        self.fingerprint_crop = None
        self.fingerprint_others = []
        self.fingerprint = None
        self.verified = False
        self.extra_lines = False
        self.numbers_incoherent = False
        self.check_code = None      # checkcode.CodeCheck of the line of the check code (code_lines.attach_check_code)
        self.code_crops = []        # lines that read as the check code (code_lines.set_aside_code_lines)
        self.layout = None
        self.order = None
        self.reader = None
        self._last = None


    def changed(self):
        """ The doubtful words or the least seed probability changed: the analysis is made again. """
        self._last = None


    def mark_ambiguous_order(self):
        """
            The words may be in another order: none is certain unless confirmed.
        """
        self.ambiguous_order = True
        self.doubtful = set(range(len(self.words)))
        self._last = None


    def mark_disputed(self):
        """
            Another reading of the photo disagrees: no word is certain unless
            confirmed.
        """
        self.disputed = True
        self.doubtful = set(range(len(self.words)))
        self._last = None


    def mark_fingerprint_mismatch(self):
        """
            The fingerprint written with the words matches none of the seeds
            read: no word is certain unless confirmed.
        """
        self.doubtful = set(range(len(self.words)))
        self._last = None


    def is_plausible(self) -> bool:
        """
            True if the seed of this reading passes the checksum with a
            probability of at least MIN_PLAUSIBLE_SEED.
        """
        analysis = self.analyze()
        return analysis.status != "invalid" and analysis.confidence >= MIN_PLAUSIBLE_SEED


    def analyze(self, confirmed: dict[int, str] = None) -> Analysis:
        """
            Seed chosen from the readings, the words confirmed by the user
            ({position: word}) being fixed. The last analysis is kept: it takes
            up to 2 seconds on a Pi Zero when the seed is uncertain.
        """
        confirmed = dict(confirmed or {})
        readings = [[(confirmed[k], 0.0)] if k in confirmed else w.candidates for k, w in enumerate(self.words)]
        if self._last is None or self._last[0] != confirmed or len(self._last[1]) != len(readings) \
                or any(a is not b for a, b in zip(self._last[1], readings)):
            self._last = (confirmed, readings, Analysis(readings, self.min_seed_probability, self.doubtful))
        return self._last[2]


    def cut_after_text(self) -> bool:
        """
            True if the card read reaches the frame across its columns, after
            its text: words of the card may be out of the photo (a card of 24
            cut after its first column read as a valid seed of 12).
        """
        cut_after = getattr(self.layout, "cut_after", None) or []
        return "across" in cut_after


    def check_optional(self, confirmed: dict[int, str] = None) -> bool:
        """ True if checking the words may be skipped (code_lines.check_optional). """
        from .code_lines import check_optional
        return check_optional(self, confirmed)


    def trust(self, confirmed: dict[int, str] = None) -> Trust:
        """
            Trust in the seed of analyze(confirmed): TRUST_VERIFIED only if its
            fingerprint was read and matched (words confirmed by the user that
            differ from the verified seed take that away), else the level of
            its checksum analysis (see settings.TRUST_RATES).
        """
        analysis = self.analyze(confirmed)
        if self.verified and all(self.words[k].candidates[0][0] == w for k, w in (confirmed or {}).items()):
            return Trust(S.TRUST_VERIFIED)
        if self.fingerprint is not None and self.fingerprint.status == "mismatch":
            return Trust(S.TRUST_LOW)
        if self.extra_lines:
            # rows of the list read as a fingerprint or a label rather than as words, not verified without them
            return Trust(S.TRUST_LOW)
        if self.numbers_incoherent:
            # numbers read that contradict the order of the words
            return Trust(S.TRUST_LOW)
        if self.cut_after_text():
            # card cut by the frame after its text: words of the card may be out of the photo
            return Trust(S.TRUST_LOW)
        if self.ambiguous_order and len(confirmed or {}) < len(self.words):
            # several orders of the lines give a plausible seed and neither the numbers nor the fingerprint chose one:
            # the probability of the seed measures its words only, not its order
            return Trust(S.TRUST_LOW)
        if any(getattr(w, "fit", 0.0) < S.WORD_FIT_LOW for w in self.words):
            # a word read where the reader sees no BIP39 word (settings.WORD_FIT_LOW)
            return Trust(S.TRUST_LOW)
        if analysis.status == "valid":
            return Trust(S.TRUST_HIGH)
        if analysis.status == "uncertain" and analysis.confidence >= S.MIN_MEDIUM_SEED_PROBABILITY:
            return Trust(S.TRUST_MEDIUM)
        return Trust(S.TRUST_LOW)



def top_probability(candidates: list[tuple[str, float]]) -> float:
    """
        Probability of the most likely word among the candidates.
    """
    return 1 / sum(math.exp(s - candidates[0][1]) for _, s in candidates)



# Word crops read during one reading of a photo (handwriting.read_seed), by content: a crop read again by another search
# of the same photo (crossed out, extra lines, merged) reuses its ink map and the outputs of the networks, which depend
# on the crop alone. Emptied at the start and the end of read_seed (clear_caches).
_crop_cache = {}   # key of a crop: ink map or None
_score_cache = {}  # key: (outputs of the network, of the decoder (decoder.Decoder.raw), combined scores)
_ink_cache = {}    # digest of an ink map: outputs of the network (two crops of a word may give the same ink map)



def clear_caches():
    from .context import clear, forget_photo
    _crop_cache.clear()
    _ink_cache.clear()
    _score_cache.clear()
    clear()          # outputs of the networks on the lines outside the words (hw_read.c)
    forget_photo()   # the detection of the photo, made again by the next search (hw_words.c)



# Keys of the caches of a reading (crops, ink maps): the size and the bytes themselves, hashed by Python and compared
# byte for byte on a hit (blake2b of the bytes before 02/12/2026: about 5 times dearer, 8 s of the 17 photos of the
# published series on a Pi Zero, for the same entries)

def ink_digest(ink: np.ndarray):
    ink = np.ascontiguousarray(ink)
    return ink.shape, ink.dtype.str, ink.tobytes()



def crop_key(crop: Image.Image):
    """ Key of the caches of a crop: its mode, size and pixels (the array kept by boxes.rectified_crop if any). """
    if crop.mode == "L":
        return crop.mode, crop.size, gray(crop).tobytes()
    return crop.mode, crop.size, crop.tobytes()



def line_outputs(crop: Image.Image, ink: np.ndarray, scores: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
    """
        Outputs of the reader on the ink map of `crop` (`ink`, found by the
        caller), and with `scores` the scores of the BIP39 words on them
        (decoder.Decoder.scores, else None), computed once per crop during a
        reading by the handwriting library (context.line_outputs, hw_read.c).
    """
    from .context import line_outputs as outputs
    found = outputs(crop, scores)
    if found is None:
        raise ValueError("line_outputs of a crop without ink")
    return found



class LayoutReader:
    """
        Reads the words of `layout`; the scores of each crop are computed
        once.
    """
    def __init__(self, layout: WordLayout):
        self.layout = layout
        self.inks = {}     # (k, variant): (crop, ink map or None)
        self.scores = {}   # (k, variant): word scores
        self.leads = {}    # (k, variant): lead of the abbreviated forms (decoder.Decoder.forms)
        self.raw = {}      # (k, variant): outputs of the decoder (decoder.Decoder.raw)
        self.combined = {}  # (k, variant): {penalty: (scores, leads)}, shared through _score_cache
        self.penalty = None  # penalty of the abbreviated forms: decoder.ABBREVIATION_PENALTY, or that of a list
        #                      read as abbreviated (ABBREVIATED_PAGE_PENALTY, see abbreviated_list)
        self.log_probs = {}  # (k, variant): outputs of the network
        self.numbers = {}  # k: (number, probability) or None
        self.keys = {}     # (k, variant): key of the crop
        self._alternative = []


    def alternative(self) -> LayoutReader | None:
        """
            LayoutReader of the alternative layout, or None (computed once).
        """
        if not self._alternative:
            try:
                layout = self.layout.alternative() if self.layout.alternative else None
            except WordsNotFound:
                layout = None
            self._alternative.append(LayoutReader(layout) if layout else None)
        return self._alternative[0]


    def model_scores(self, k: int, variant: int) -> np.ndarray | None:
        """
            Scores of every word for crop (k, variant), or None if no ink is
            found on it.
        """
        _, ink = self.inks[(k, variant)]
        if ink is None:
            return None
        key = (k, variant)
        if key not in self.scores:
            from .decoder import combine_forms
            cached = self.keys.get(key)
            if key in self.raw:
                pass
            elif cached is not None and cached in _score_cache:
                self.log_probs[key], self.raw[key], self.combined[key] = _score_cache[cached]
            else:
                network, decoder = engine.load_engine()
                ink_key = ink_digest(ink)
                if ink_key not in _ink_cache:
                    _ink_cache[ink_key] = network.log_probs(ink)
                self.log_probs[key] = _ink_cache[ink_key]
                self.raw[key] = decoder.raw(self.log_probs[key], S.PREFIX_COST)
                self.combined[key] = {}
                if cached is not None:
                    _score_cache[cached] = self.log_probs[key], self.raw[key], self.combined[key]
            if self.penalty not in self.combined[key]:
                self.combined[key][self.penalty] = combine_forms(*self.raw[key], self.penalty)
            self.scores[key], self.leads[key] = self.combined[key][self.penalty]
        return self.scores[key]


    def abbreviated_list(self) -> bool:
        """
            True if the words of the layout, first crops, make an abbreviated
            list (see ABBREVIATED_PAGE_PENALTY): the penalty of the abbreviated
            forms is then lowered for every later reading (the scores computed
            are dropped). Decided once per layout.
        """
        from .decoder import ABBREVIATIONS, abbreviation_evidence
        if self.penalty is not None or not ABBREVIATIONS:
            return False
        found = 0
        for k in range(self.layout.count):
            if self.model_scores(k, 0) is None:
                continue
            found += abbreviation_evidence(*self.raw[(k, 0)]) >= S.ABBREVIATION_EVIDENCE
        if found < max(S.ABBREVIATED_MIN_WORDS, S.ABBREVIATED_SHARE * self.layout.count):
            return False
        self.penalty = S.ABBREVIATED_PAGE_PENALTY
        self.scores.clear()
        self.leads.clear()
        return True


    def read(self, k: int, variant: int) -> WordReading | None:
        """
            The CANDIDATES most likely words of crop (k, variant); if no ink is
            found, CANDIDATES words with equal scores. None if there is no such
            crop.
        """
        words = engine.load_engine()[1].words
        if (k, variant) not in self.inks:
            crop = self.layout.crop(k, variant)
            if crop is not None:
                key = self.keys[(k, variant)] = crop_key(crop)
                if key not in _crop_cache:
                    _crop_cache[key] = normalize_word(crop)
                self.inks[(k, variant)] = (crop, _crop_cache[key])
            else:
                self.inks[(k, variant)] = (None, None)
        crop, ink = self.inks[(k, variant)]
        if crop is None:
            return None
        if ink is None:
            return WordReading(crop, [(w, 0.0) for w in words[:S.CANDIDATES]])
        model = self.model_scores(k, variant)
        scores = model / S.TEMPERATURE
        lead = self.leads[(k, variant)]
        best = np.argsort(-scores, kind="stable")[:S.CANDIDATES]
        log_probs = self.log_probs[(k, variant)]
        if log_probs.shape[0] > native.SPACE_CLASS:
            from .decoder import merge_space
            log_probs = merge_space(log_probs)
        fit = float(model[best[0]]) - free_reading(log_probs)
        return WordReading(crop, [(words[i], float(scores[i])) for i in best],
                           frozenset(words[i] for i in best if lead[i] > 0), fit)


    def number(self, k: int) -> tuple[int, float] | None:
        """
            Most probable number 1 to layout.count written before word k, read
            by the reader, and its probability: on the number cut off the line
            if any, else on the crop of the word (a number written against the
            word is part of it). None if no ink is found.
        """
        if k not in self.numbers:
            self.numbers[k] = None
            crop = self.layout.number_crop(k) if self.layout.number_crop else None
            if crop is not None:
                ink = normalize_word(crop)
                log_probs = None if ink is None else engine.load_engine()[0].log_probs(ink)
            else:
                self.read(k, 0)
                log_probs = None if self.model_scores(k, 0) is None else self.log_probs[(k, 0)]
            if log_probs is not None:
                probabilities = number_probabilities(log_probs, self.layout.count)
                best = int(np.argmax(probabilities))
                self.numbers[k] = (best + 1, float(probabilities[best]))
        return self.numbers[k]


    def numbered_order(self) -> int | None:
        """
            Index in layout.orders of the order fixed by the line numbers, or
            None: a number read with a probability of at least
            NUMBER_PROBABILITY is a vote for the orders in which its word has
            that position (words at the same position in every order do not
            vote); an order with at least MIN_NUMBER_VOTES votes, the others
            having none, is the order written.
        """
        orders = self.layout.orders
        votes = [0] * len(orders)
        for k in range(self.layout.count):
            number = self.number(k)
            positions = [order.index(k) + 1 for order in orders]
            if number is None or number[1] < S.NUMBER_PROBABILITY or len(set(positions)) == 1:
                continue
            for i, position in enumerate(positions):
                votes[i] += position == number[0]
        best = max(range(len(orders)), key=lambda i: votes[i])
        if votes[best] >= S.MIN_NUMBER_VOTES and all(v == 0 for i, v in enumerate(votes) if i != best):
            return best
        return None



def combine(a: list[tuple[str, float]], b: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """
        Sum of the log-probabilities of two readings of the same word. Equal
        sums keep the order of `a`, then `b`, so that the result does not
        depend on the hash seed of Python.
    """
    def log_probabilities(candidates):
        top = candidates[0][1]
        total = top + math.log(sum(math.exp(s - top) for _, s in candidates))
        return {w: s - total for w, s in candidates}
    la, lb = log_probabilities(a), log_probabilities(b)
    combined = {w: la.get(w, S.FUSION_FLOOR) + lb.get(w, S.FUSION_FLOOR) for w in [*la, *(w for w in lb if w not in la)]}
    return sorted(combined.items(), key=lambda item: -item[1])[:S.CANDIDATES]



def read_layout(reader: LayoutReader, progress: Progress, min_seed_probability: float, on_word=None,
                plausible: list = None, pool: list = None) -> SeedReading:
    """
        Reads the words of `reader.layout`, reporting each one to `progress`
        and to `on_word` (see handwriting.read_seed). The plausible seeds of
        the reading orders are appended to `plausible`; their most probable
        valid seeds to `pool`, as (rank, words, word readings, log-probability
        of the words).
    """
    layout = reader.layout
    words = []

    def seed_reading(order):
        reading = SeedReading(layout.kind, [words[k] for k in order], min_seed_probability, layout.complete)
        reading.fingerprint_crop = getattr(layout, "fingerprint", None)
        reading.fingerprint_others = list(getattr(layout, "fingerprint_others", None) or [])
        reading.layout, reading.order = layout, list(order)
        return reading

    for k in range(layout.count):
        progress.stage("words", k + 1, layout.count, layout, k)
        words.append(reader.read(k, 0))
        progress.step(S.WORD_COST)
        if on_word:
            on_word(layout, k, words[-1])
    if getattr(reader, "abbreviated_list", None) and reader.abbreviated_list():   # (readers of the tests have none)
        for k in range(layout.count):
            words[k] = reader.read(k, 0)
            if on_word:
                on_word(layout, k, words[k])
    reading = seed_reading(layout.orders[0])

    # Re-reads of the least probable words, on their other crops
    if layout.variants > 1:
        least_probable = sorted(range(layout.count), key=lambda k: top_probability(words[k].candidates))
        rereads = least_probable[:S.MAX_REREADS]
        for i, k in enumerate(rereads):
            if reading.analyze().status == "valid":
                break
            progress.stage("reread", i + 1, len(rereads), layout, k)
            others = [r for r in (reader.read(k, v) for v in range(1, layout.variants)) if r is not None]
            progress.step(S.REREAD_COST)
            if others:
                best = max(others, key=lambda r: top_probability(r.candidates))
                words[k] = WordReading(words[k].image, combine(words[k].candidates, best.candidates),
                                       words[k].abbreviated | (best.abbreviated - {w for w, _ in words[k].candidates}),
                                       max(words[k].fit, best.fit))
                reading = seed_reading(layout.orders[0])

    # Two columns of equal length: column by column, or row by row if only
    # that order gives a valid seed. A permutation of a seed passes the
    # checksum once in 16 for 12 words: when both orders give a plausible
    # seed, the order written is unknown, unless the line numbers tell it.
    readings = [reading] + [seed_reading(order) for order in layout.orders[1:]]
    if pool is not None and getattr(layout, "fingerprint", None) is not None:
        for r in readings:
            analysis = r.analyze()
            for rank, (seed, log_p) in enumerate(zip(analysis.valid_seeds(S.FINGERPRINT_CANDIDATES),
                                                     analysis.valid_seed_log_probabilities(S.FINGERPRINT_CANDIDATES))):
                pool.append((rank, seed, r.words, log_p))
    if any(r.analyze().status != "invalid" for r in readings[1:]):
        progress.stage("order")
        order = reader.numbered_order()
        if order is not None:
            reading = readings[order]
            reading.numbered = True
            if plausible is not None and reading.is_plausible():
                plausible.append(reading.analyze().mnemonic)
            return reading
    seeds = [r.analyze().mnemonic for r in readings if r.is_plausible()]
    if plausible is not None:
        plausible.extend(seeds)
    for alternative in readings[1:]:
        if reading.analyze().status == "invalid" and alternative.analyze().status != "invalid":
            reading = alternative
    if len(seeds) > 1:
        reading.mark_ambiguous_order()
    return reading



def read_page(reader: LayoutReader, progress: Progress, min_seed_probability: float, on_word=None,
              plausible: list = None, pool: list = None) -> SeedReading:
    """
        Reads `reader.layout`, and its list reading if it is a card found on
        part of its lines that gives no valid seed (the better one is kept).
    """
    reading = read_layout(reader, progress, min_seed_probability, on_word, plausible, pool)
    if reading.analyze().status != "valid" and reader.alternative():
        previous = progress.attempt
        progress.start_attempt("list")
        other = read_layout(reader.alternative(), progress, min_seed_probability, on_word, plausible, pool)
        progress.start_attempt(previous)
        if S.STATUS_RANK[other.analyze().status] > S.STATUS_RANK[reading.analyze().status]:
            reading = other
    return reading



def reading_cost(layout: WordLayout) -> float:
    """
        Expected cost of the reading of the words of `layout` (see Progress).
    """
    return layout.count * S.WORD_COST



def read_words(layout: WordLayout, progress: Progress, on_word=None, plausible: list = None,
               pool: list = None) -> SeedReading:
    """
        Reads the words of `layout` (read_page). The plausible seeds of the
        reading are appended to `plausible`, its most probable valid seeds to
        `pool` (see read_layout).
    """
    reader = LayoutReader(layout)
    reading = read_page(reader, progress, MIN_SEED_PROBABILITY, on_word, plausible, pool)
    reading.reader = reader
    return reading
