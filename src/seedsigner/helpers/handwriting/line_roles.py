"""
    What a line reads as besides a BIP39 word, by the ratio of the
    likelihoods of the grammars of the reader: a fingerprint (an optional
    prefix and 8 hexadecimal digits, fingerprint.py), a label, or no word; and
    the guards of a valid seed that depend on it (a word left out of the
    reading, a word whose crop reads as something else than one word).
"""
from __future__ import annotations

from PIL import Image

from . import engine, fingerprint
from . import settings as S
from .preprocess import normalize_word
from .reading import SeedReading, _score_cache, crop_key, line_outputs



def line_llr(crop: Image.Image, on_network=None) -> float | None:
    """
        Log-ratio of the likelihoods of the line on `crop` read as a
        fingerprint and read as a word or other text (see FINGERPRINT_LLR):
        log P(fingerprint) - max(log P(best BIP39 word), log P(free reading) -
        OTHER_TEXT_PENALTY), or None if no ink is found. `on_network()` is
        called before the network (display only).
    """
    ink = normalize_word(crop)
    if ink is None:
        return None
    if on_network is not None:
        on_network()
    log_probs, word_scores = line_outputs(crop, ink)
    margin, fit = fingerprint.margins(log_probs, word_scores)
    # margins: fingerprint less best word, fingerprint less free reading
    return min(margin, fit + S.OTHER_TEXT_PENALTY)



def is_fingerprint(crop: Image.Image, on_network=None) -> bool:
    """
        True if the line on `crop` reads as a fingerprint rather than a word
        or other text (see FINGERPRINT_LLR). `on_network()` is called before
        the network (display only).
    """
    llr = line_llr(crop, on_network)
    return llr is not None and llr >= S.FINGERPRINT_LLR



def fingerprint_hypothesis_margin(crop: Image.Image, on_network=None) -> float | None:
    """
        [2b] line_llr of the line on `crop` if it is at least
        LOOSE_FINGERPRINT_LLR, else None. Used only when no line passes
        is_fingerprint: the line is then left out as a hypothesis, kept only
        if its fingerprint matches a seed read. `on_network()` is called
        before the network (display only).
    """
    llr = line_llr(crop, on_network)
    return llr if llr is not None and llr >= S.LOOSE_FINGERPRINT_LLR else None



def line_role(crops: list[Image.Image], on_network=None) -> tuple[str | None, Image.Image | None]:
    """
        [2b] What a row of a list left out of the words reads as, on its
        crops (widest first): ("fingerprint", crop) if a crop passes
        is_fingerprint, ("label", None) if one of the first two reads as a
        label (see LABEL_MARGIN), ("loose", crop) if a crop passes
        fingerprint_hypothesis_margin, ("other", None) if the first reads as
        no BIP39 word (NO_WORD_FIT), else (None, None). `on_network()` is
        called before each network reading (display only).
    """
    for crop in crops:
        if is_fingerprint(crop, on_network):
            return "fingerprint", crop
    other = False
    for i, crop in enumerate(crops[:2]):
        ink = normalize_word(crop)
        if ink is None:
            continue
        if on_network is not None:
            on_network()
        margin, fit, word_fit = fingerprint.label_margins(*line_outputs(crop, ink))
        if margin >= S.LABEL_MARGIN and fit >= S.LABEL_FIT:
            return "label", None
        other = other or (i == 0 and word_fit <= S.NO_WORD_FIT)
    for crop in crops:
        if fingerprint_hypothesis_margin(crop, on_network) is not None:
            return "loose", crop
    return ("other", None) if other else (None, None)



def guard(reading: SeedReading):
    """
        Guards of a valid seed: every word becomes uncertain if a handwritten
        word was left out of the reading (a word box of a score of at least
        LEFT_OUT_SCORE and at least LEFT_OUT_LENGTH heights long: another
        document, a word crossed out and rewritten); otherwise the seed must
        have a probability of at least MIN_DETECTOR_SEED_PROBABILITY.
    """
    if any(score >= S.LEFT_OUT_SCORE and length >= S.LEFT_OUT_LENGTH for score, length, _ in reading.layout.extra_words):
        reading.mark_disputed()
        return
    reading.min_seed_probability = max(reading.min_seed_probability, S.MIN_DETECTOR_SEED_PROBABILITY)
    reading.changed()



def word_roles(reading: SeedReading) -> set:
    """
        Positions of `reading` whose crop holds DIGIT_WORDS digits or more after
        its first letter in the free reading of the network, or holds one and
        reads as a fingerprint (loose margin): a line that is no word, or a
        word sharing its crop with another line (a fingerprint at the end of
        its row). The outputs of the network are those of the word reading
        (reading._score_cache).
    """
    from .native import ALPHABET
    found = set()
    first_digit = 1 + ALPHABET.index("0")
    for k, word in enumerate(reading.words):
        crop = word.image
        if crop is None:
            continue
        cached = _score_cache.get(crop_key(crop))
        if cached is not None:
            log_probs = cached[0]
        else:
            ink = normalize_word(crop)
            if ink is None:
                continue
            log_probs = engine.load_engine()[0].log_probs(ink)
        best = fingerprint.merge_space(log_probs).argmax(0)
        text, previous = [], -1
        for c in best:
            if c != previous and 0 < c <= len(ALPHABET):
                text.append(c)
            previous = c
        letters = [i for i, c in enumerate(text) if c < first_digit]
        digits = sum(c >= first_digit for c in text[letters[0]:]) if letters else 0
        if digits >= S.DIGIT_WORDS:
            found.add(k)
        elif digits >= 1:
            # one digit read after a letter: the crop is read as a fingerprint against its best BIP39 word (line_llr,
            # loose margin); a word read with no digit costs nothing more
            margin, fit = fingerprint.margins(log_probs, engine.load_engine()[1].scores(log_probs))
            if min(margin, fit + S.OTHER_TEXT_PENALTY) >= S.LOOSE_FINGERPRINT_LLR:
                found.add(k)
    return found



def guard_roles(reading: SeedReading):
    """
        Words of a valid seed that read as no single word (word_roles) become
        uncertain: the seed is then no longer valid by its checksum alone.
        (s-fingerprint-on-last-row)
    """
    if reading.verified:
        return
    found = word_roles(reading)
    if found - reading.doubtful:
        reading.doubtful |= found
        reading.changed()
