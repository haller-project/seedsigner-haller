"""
A reading of the engine Haller without the engine: `stub_reading` builds the result that `haller.read` returns,
with `choices` and `confirm` computed in Python, for the tests of the views and the
screenshots. Its rules are those of the engine for what the views see: a seed stays verified while every word
confirmed is the word read, the review becomes required again as soon as one differs, the checksum is computed on the
words.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from embit import bip39
from PIL import Image, ImageDraw, ImageFont

from seedsigner.helpers.haller import Caveat, LineState, Status


def word_image(text: str = "word") -> Image.Image:
    image = Image.new("L", (150, 40), 255)
    ImageDraw.Draw(image).text((8, 4), text, fill=0, font=ImageFont.load_default(size=28))
    return image


@dataclass(frozen=True, repr=False)
class StubReading:
    status: Status
    failure: object
    found_count: int
    caveat: Caveat | None
    checksum_valid: bool
    words: tuple
    doubtful: frozenset
    confirmed: frozenset
    images: tuple
    fingerprint: LineState
    fingerprint_text: str | None
    check_code: LineState
    check_code_text: str | None
    suggestions: dict
    review_optional: bool
    review_order: tuple
    read_words: tuple = ()                              # the words as read, before any confirmation
    alternatives: dict = field(default_factory=dict)    # position: other readings, most likely first
    level: Status = Status.HIGH                         # status of the reading once not verified
    confidence: Status = Status.HIGH                    # confidence of the reader, before any verification

    @property
    def verified(self) -> bool:
        return self.status is Status.VERIFIED

    def choices(self, position: int, count: int = 3) -> tuple:
        readings = [(self.read_words[position], 0.6)] + [(w, 0.2) for w in self.alternatives.get(position, [])]
        return tuple(readings[:count])

    def confirm(self, position: int, word: str) -> StubReading:
        words = self.words[:position] + (word,) + self.words[position + 1:]
        confirmed = self.confirmed | {position}
        verified = self.verified and all(words[k] == self.read_words[k] for k in confirmed)
        checksum_valid = bip39.mnemonic_is_valid(" ".join(words))
        return replace(self, words=words, confirmed=confirmed, doubtful=self.doubtful - {position},
                       checksum_valid=checksum_valid,
                       status=Status.VERIFIED if verified else self.level if checksum_valid else Status.LOW,
                       caveat=None if verified else self.caveat or Caveat.NO_FINGERPRINT,
                       review_optional=self.review_optional and verified and checksum_valid)


def stub_reading(words: list[str], doubtful: dict[int, list[str]] = None, verified: bool = False,
                 fingerprint: LineState = None, fingerprint_text: str = None, code: LineState = LineState.ABSENT,
                 code_text: str = "RGN KXR", suggestions: dict[int, str] = None, caveat: Caveat = None,
                 level: Status = None, image: Image.Image = None) -> StubReading:
    """
        The reading of `words`: `doubtful` maps the positions marked "Unsure" to their other readings, `verified` a
        seed whose fingerprint matched, `code` the state of the line of the Word Check Code and `suggestions` the words
        that the code would correct.
    """
    doubtful = doubtful or {}
    suggestions = suggestions or {}
    checksum_valid = bip39.mnemonic_is_valid(" ".join(words))
    if level is None:
        level = Status.MEDIUM if doubtful else Status.HIGH
    if fingerprint is None:
        fingerprint = LineState.MATCH if verified else LineState.ABSENT
    n = len(words)
    order = tuple(k for k in range(n) if k in suggestions) + tuple(k for k in range(n) if k in doubtful and k not in suggestions) \
        + tuple(k for k in range(n) if k not in doubtful and k not in suggestions)
    status = Status.VERIFIED if verified else level if checksum_valid else Status.LOW
    return StubReading(
        status=status, failure=None, found_count=0,
        caveat=None if verified else caveat or (Caveat.FINGERPRINT_MISMATCH if fingerprint is LineState.MISMATCH
                                                 else Caveat.NO_FINGERPRINT),
        checksum_valid=checksum_valid, words=tuple(words), doubtful=frozenset(doubtful), confirmed=frozenset(),
        images=tuple(image or word_image(w) for w in words), fingerprint=fingerprint, fingerprint_text=fingerprint_text,
        check_code=code, check_code_text=None if code is LineState.ABSENT else code_text, suggestions=dict(suggestions),
        review_optional=verified and checksum_valid and code is LineState.MATCH, review_order=order,
        read_words=tuple(words), alternatives=dict(doubtful), level=level, confidence=level)


def not_found(failure_name: str, found_count: int = 0):
    """ The reading of a photo where no seed was found """
    from seedsigner.helpers.haller import Failure
    reading = stub_reading(["abandon"] * 11 + ["about"])
    return replace(reading, status=Status.NOT_FOUND, confidence=None, failure=Failure[failure_name],
                   found_count=found_count, words=(),
                   images=(), review_order=(), read_words=())
