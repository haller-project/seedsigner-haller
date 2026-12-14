"""
    Reading of a handwritten BIP39 seed from a photo taken by the camera of the board (the API of
    seedsigner.helpers.haller), on the ESP32-P4: the engine Haller in C (module _haller of the firmware).

        haller.take_photo()                 once the photo is captured: the photo kept, the camera stopped
        reading = haller.read()             the reading, drawn on the reading screen while it runs
        reading.status, reading.words, reading.doubtful, reading.confirm(k, word), reading.choices(k)

    Same names as seedsigner.helpers.haller of the Raspberry Pi, without numpy, PIL nor ctypes. Differences: the
    photo is held by the firmware, not passed (read() takes none); the progress is drawn by the firmware on the
    reading screen (no on_progress); the crop of a word is (gray bytes, width, height). The BIP32 fingerprint of the
    seeds read is computed by embit.

    The words of a seed are secrets: the repr() of a Reading shows none.
"""
import _haller

try:
    frozenset
except NameError:   # a MicroPython build without frozenset
    frozenset = tuple

__all__ = ["read", "preload", "take_photo", "drop_photo", "check_code", "Reading", "Status", "Failure", "Caveat",
           "LineState", "HallerError"]


class _Names:
    """ Constants of an enumeration of haller.h, with their names (MicroPython has no enum) """
    @classmethod
    def name(cls, value):
        for key in dir(cls):
            if key.isupper() and getattr(cls, key) == value:
                return key
        return str(value)


class Status(_Names):
    NOT_FOUND, LOW, MEDIUM, HIGH, VERIFIED = 0, 1, 2, 3, 4


class Failure(_Names):
    NONE, NO_WORDS, WORDS_CUT_OFF, CARD_CUT_OFF, TOO_SMALL, WRONG_COUNT = 0, 1, 2, 3, 4, 5


class Caveat(_Names):
    NONE, FINGERPRINT_MISMATCH, CARD_AT_EDGE, AMBIGUOUS_ORDER, NUMBERS_DISAGREE, UNKNOWN_WORD, NO_FINGERPRINT = range(7)


class LineState(_Names):
    ABSENT, UNREADABLE, MATCH, MISMATCH = 0, 1, 2, 3


class HallerError(RuntimeError):
    """ A technical error of the engine (memory, model): never a photo without a seed. """


def _fingerprint(mnemonic: str) -> bytes:
    """ The BIP32 fingerprint of the words alone (no passphrase), by embit on the C modules of the firmware """
    from embit import bip32, bip39
    # wordlist=None: the engine gives BIP39 words; a seed whose checksum fails has a fingerprint all the same
    return bip32.HDKey.from_seed(bip39.mnemonic_to_seed(mnemonic, wordlist=None)).my_fingerprint


class Reading:
    """
        The result of a reading (immutable). `confirm(k, word)` gives a new one, computed by the engine from the
        candidates kept, without the photo.
    """
    def __init__(self, state: bytes, summary: dict, images: tuple):
        self._state = state
        self.status = summary["status"]
        # LOW, MEDIUM or HIGH: the status without the verification by the fingerprint; None when no seed is found
        self.confidence = summary["confidence"] or None
        self.failure = summary["failure"]
        self.found_count = summary["found_count"]
        self.caveat = summary["caveat"]
        self.checksum_valid = summary["checksum_valid"]
        self.words = tuple(_haller.word(i) for i in summary["words"])
        self.doubtful = frozenset(summary["doubtful"])
        self.confirmed = frozenset(summary["confirmed"])
        self.images = images
        self.fingerprint = summary["fingerprint"]
        self.fingerprint_text = summary["fingerprint_text"] or None
        self.check_code = summary["check_code"]
        self.check_code_text = summary["check_code_text"] or None
        self.suggestions = {k: _haller.word(i) for k, i in summary["suggestions"].items()}
        self.review_optional = summary["review_optional"]
        self.review_order = summary["review_order"]

    def __repr__(self):
        return "Reading(status=%s, %d words)" % (Status.name(self.status), len(self.words))

    @property
    def verified(self) -> bool:
        return self.status == Status.VERIFIED

    def choices(self, position: int, count: int = 3) -> tuple:
        """ ((word, probability), ...) for `position`, compatible with the other confirmed words, most likely first """
        return _call(_haller.choices, self._state, position, count)

    def confirm(self, position: int, word: str) -> "Reading":
        """ The word at `position` confirmed (the word read) or corrected (another one) by the user """
        index = _haller.index(word)
        if index < 0:
            raise ValueError("not a BIP39 word")
        state, summary = _call(_haller.confirm, self._state, position, index)
        return Reading(state, summary, self.images)


def _call(function, *args):
    try:
        return function(*args)
    except MemoryError as e:
        raise HallerError(str(e))
    except OSError as e:
        raise HallerError(str(e))


def check_code(words) -> str:
    """
        EXPERIMENTAL, not part of BIP39: the Word Check Code of a mnemonic (draft "Word Check Code" (WCC) 0.3.0, formerly "Mnemonic Check Code"), six capitals
        in two groups ("RGN KXR"), to write under the last word. `words`: 12 to 24 English BIP39 words, by 3. The code
        is as secret as the words. HallerError for another number of words or a word outside the list.
    """
    indices = [_haller.index(word) for word in words]
    if -1 in indices:
        raise HallerError("not a BIP39 word at position %d" % indices.index(-1))
    return _call(_haller.check_code, indices)


def preload():
    """ Nothing to load: the weights are read in place from the flash. """


def request_still():
    """ The next camera_entropy session takes the photo of the whole field (960 x 1280), for itself only """
    _haller.request_still()


def photo_ready() -> bool:
    """ The photo is captured (latched by the camera) """
    return _haller.photo_ready()


def take_photo() -> bool:
    """ The camera stopped, its photo kept in gray for read(): False if there was none """
    return _haller.take_photo()


def drop_photo():
    _haller.drop_photo()


def settle():
    """ Returns once the memory of the last reading is wiped (read wipes it in the background, while its result is
    shown): to call when the reading flow is left. Every later reading waits for it anyway. """
    _haller.settle()


def read() -> Reading:
    """
        The seed written on the photo taken (take_photo), which is then cleared. Never raises for a photo without a
        seed (status NOT_FOUND and its failure); HallerError for a technical error.
    """
    state, summary, images = _call(_haller.read, _fingerprint)
    return Reading(state, summary, images)
