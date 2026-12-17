"""
    Reading of a handwritten BIP39 seed from a photo, by the engine Haller (native/haller.h): one call, an immutable
    result, the corrections of the user computed on the readings kept.

        reading = haller.read(photo, on_progress)
        reading = haller.read(photo, on_progress, words=11)   # the first 11 or 23 words of a seed, no seed check
        reading.status, reading.words, reading.doubtful, reading.choices(k), reading.confirm(k, word)
        haller.check_code(words)      # experimental: the code to write under the last word of a backup

    The engine holds no cryptography: the BIP32 fingerprint of a seed is computed here, with embit. The words of a
    seed are secrets: the repr() of a Reading shows none.
"""
from __future__ import annotations

import contextlib
import ctypes
import enum
import hashlib
import json
import math
import os
import threading
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

from PIL import Image

from . import _native

__all__ = ["read", "preload", "settle", "check_code", "Reading", "Progress", "Document", "Status", "Failure", "Caveat",
           "LineState", "Stage", "HallerError"]

RESOURCES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "resources",
                         "haller")
WEIGHTS = "haller-2.bin"


class Status(enum.IntEnum):
    NOT_FOUND = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    VERIFIED = 4


class Failure(enum.IntEnum):
    NO_WORDS = 1
    WORDS_CUT_OFF = 2
    CARD_CUT_OFF = 3
    TOO_SMALL = 4
    WRONG_COUNT = 5


class Caveat(enum.IntEnum):
    FINGERPRINT_MISMATCH = 1
    CARD_AT_EDGE = 2
    AMBIGUOUS_ORDER = 3
    NUMBERS_DISAGREE = 4
    UNKNOWN_WORD = 5
    NO_FINGERPRINT = 6


class LineState(enum.IntEnum):
    ABSENT = 0
    UNREADABLE = 1
    MATCH = 2
    MISMATCH = 3


class Stage(enum.IntEnum):
    LOAD = 0
    FIND = 1
    CLOSER = 2
    LINES = 3
    NUMBERS = 4
    ORDER = 5
    WORDS = 6
    REREAD = 7
    FINGERPRINT = 8
    CODE = 9


class HallerError(RuntimeError):
    """ A technical error of the engine (argument, memory, weights): never a photo without a seed. """


def fingerprint_of(mnemonic: str) -> bytes:
    """ The BIP32 fingerprint of the master key of `mnemonic` (BIP39 words, no passphrase): 4 bytes. The checksum is
    not checked (the engine checks it before). """
    from embit import bip32, bip39
    return bip32.HDKey.from_seed(bip39.mnemonic_to_seed(mnemonic, wordlist=None)).my_fingerprint


@_native.FINGERPRINT_FN
def _host_fingerprint(mnemonic, length, out, _user):
    try:
        fingerprint = fingerprint_of(ctypes.string_at(mnemonic, length).decode())
    except Exception:   # noqa: BLE001: any failure makes the reading fail cleanly (HallerError), never a match
        return -1
    ctypes.memmove(out, fingerprint, 4)
    return 0


def _check(lib, error: int):
    if error < 0:
        raise HallerError(lib.haller_error_text(error).decode())


class Engine:
    """ The model opened on the weights `path` (checked against their SHA-256 in the manifest of their directory), and
    the memory of its contexts: a block for the readings (tens of megabytes, grown to the largest photo read and kept:
    making it again for each photo costs its pages again, 0.4 s on a Pi Zero) and a small block for the corrections.
    Every use takes a context on its block and wipes what it wrote when done, so that no word stays in it
    (haller_wipe). One use at a time (`lock`): a reading hands the lock to the thread that wipes its context after it
    (wipe_later), so that the next use waits for that wipe. """

    def __init__(self, path: str = os.path.join(RESOURCES, WEIGHTS), library: str = "libhaller.so"):
        self.lib = lib = _native.load(library)
        self._blob, blob, size = _native.mapped(path)
        _check_weights(path, self._blob)
        need = lib.haller_model_memory_size(blob, size)
        if not need:
            raise HallerError(f"{path}: not a weights blob of this engine")
        self._model_memory, address = _native.block(need)
        self.model = ctypes.c_void_p()
        _check(lib, lib.haller_model_open(ctypes.byref(self.model), blob, size, address, need))
        self._reading = (None, 0, 0)   # (mapping, address, size)
        self._review = _native.block(lib.haller_review_memory_size()) + (lib.haller_review_memory_size(),)
        self.words = tuple(lib.haller_bip39_word(i).decode() for i in range(2048))
        self.index = {w: i for i, w in enumerate(self.words)}
        self.lock = threading.Lock()

    @contextlib.contextmanager
    def context(self, width: int = 0, height: int = 0):
        """ A context to read a photo of width x height (0 x 0: for corrections only), wiped when left. """
        ctx = self.open(width, height)
        try:
            yield ctx
        finally:
            self.lib.haller_wipe(ctx)

    def open(self, width: int = 0, height: int = 0) -> ctypes.c_void_p:
        """ A context to read a photo of width x height (0 x 0: for corrections only), on the block of its kind; the
        caller holds `lock` and wipes it (haller_wipe). """
        if width:
            need = self.lib.haller_memory_size(width, height)
            if not need:
                raise HallerError(f"a photo of {width} x {height} pixels is too large")
            if self._reading[2] < need:
                self._reading = _native.block(need) + (need,)
            _, address, size = self._reading
        else:
            _, address, size = self._review
        ctx = ctypes.c_void_p()
        _check(self.lib, self.lib.haller_init(ctypes.byref(ctx), self.model, address, size))
        self.prepare(ctx)
        return ctx

    def wipe_later(self, ctx: ctypes.c_void_p):
        """ Wipes `ctx` in a thread of the lowest priority, then releases `lock`, held by the caller: the wipe runs
        while the result is shown, off the time of the reading, and every later use of the engine waits for it.
        Not a daemon thread: the interpreter waits for it before it exits. """
        def wipe():
            try:
                with contextlib.suppress(AttributeError, OSError):   # Linux: the priority of this thread alone
                    os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 19)
                self.lib.haller_wipe(ctx)   # ctypes releases the GIL: the reading screen keeps running
            finally:
                self.lock.release()
        try:
            threading.Thread(target=wipe, name="haller-wipe").start()
        except BaseException:   # no thread: the wipe now, in the time of the reading
            wipe()
            raise

    def prepare(self, ctx: ctypes.c_void_p):
        """ A new context made ready: the fingerprint function of the host. """
        self.lib.haller_set_fingerprint(ctx, _host_fingerprint, None)


def _check_weights(path: str, blob) -> None:
    """ The weights mapped from `path` checked against their SHA-256 in the manifest of their directory. """
    directory, name = os.path.split(path)
    with open(os.path.join(directory, "haller-weights.json")) as f:
        expected = json.load(f)["weights"].get(name)
    digest = hashlib.sha256(blob)
    if digest.hexdigest() != expected:
        raise HallerError(f"{path}: SHA-256 {digest.hexdigest()}, {expected} expected; file corrupted or replaced")


_engine: list[Engine] = []
_loading = threading.Lock()   # preload() runs in its own thread: a reading started meanwhile waits for it


def _get() -> Engine:
    with _loading:
        if not _engine:
            _engine.append(Engine())
    return _engine[0]


def preload():
    """ Loads the weights and the cryptography of the fingerprint (embit) in advance, while the user frames the photo;
    no effect once done. """
    _get()
    from embit import bip32, bip39  # noqa: F401


def settle():
    """ Returns once the memory of the last reading is wiped (read wipes it in the background, while its result is
    shown): to call when the reading flow is left. Every later reading waits for it anyway. """
    if _engine:
        with _engine[0].lock:
            pass


# ---------------------------------------------------------------- results

@dataclass(frozen=True)
class Document:
    id: int
    kind: str                      # "card12", "card24" or "list"
    count: int
    outline: tuple                 # four corners on the photo
    settled: bool                  # its words are being read


@dataclass(frozen=True, repr=False)
class Progress:
    fraction: float                # 0 to 1, never decreases
    stage: Stage
    done: int | None
    total: int | None
    attempt: int                   # 1 for the first search, then 2, 3...
    attempt_kind: str              # "first", "list", "crossed"
    document: Document | None
    word: int | None               # the word just read: its index in the document found (its place on the page)
    word_text: str | None          # its first reading (a secret: not in the repr)
    word_outline: tuple | None

    def __repr__(self):
        return f"Progress(fraction={self.fraction:.2f}, stage={self.stage.name}, word={self.word})"


@dataclass(frozen=True, repr=False)
class Reading:
    status: Status                 # VERIFIED only if the fingerprint written on the page matches
    confidence: Status | None      # LOW, MEDIUM or HIGH: the status without the verification by the fingerprint
    failure: Failure | None        # why, when NOT_FOUND
    found_count: int               # words found when their number is not the length of a seed (WRONG_COUNT)
    caveat: Caveat | None          # what bounds the confidence of a reading found
    checksum_valid: bool           # the seed proposed passes the BIP39 checksum (not: the seed is right); always False
                                   # for read(words=n)
    words: tuple
    doubtful: frozenset
    confirmed: frozenset
    images: tuple                  # the crop of each word, in memory only
    fingerprint: LineState
    fingerprint_text: str | None   # the fingerprint line as read (8 digits), not the fingerprint of the seed: on a
                                   # MATCH it may differ by a digit (the match is the probability of the fingerprint
                                   # of the seed given the line, shifts included); fingerprint_of(words) gives it
    check_code: LineState
    check_code_text: str | None
    suggestions: Mapping[int, str] # words the code read would correct (suggestion only)
    review_optional: bool
    review_order: tuple
    _result: bytes = field(default=b"", compare=False)

    def __repr__(self):
        return f"Reading(status={self.status.name}, words={len(self.words)}, doubtful={len(self.doubtful)})"

    @property
    def verified(self) -> bool:
        return self.status is Status.VERIFIED

    def choices(self, position: int, count: int = 3) -> tuple:
        """ Readings of `position` compatible with the other confirmed words, most probable first. """
        e = _get()
        r = _native.Result.from_buffer_copy(self._result)
        out = (_native.Choice * max(count, 1))()
        with e.lock, e.context() as ctx:
            m = e.lib.haller_choices(ctx, ctypes.byref(r), position, out, count)
        ctypes.memset(ctypes.byref(r), 0, ctypes.sizeof(r))
        _check(e.lib, m)
        return tuple((e.words[out[i].word], float(out[i].probability)) for i in range(m))

    def confirm(self, position: int, word: str) -> Reading:
        """ The word at `position` confirmed (the same word) or corrected (another one): a new Reading. """
        e = _get()
        if word not in e.index:
            raise HallerError(f"not a BIP39 word at position {position}")
        r = _native.Result.from_buffer_copy(self._result)
        with e.lock, e.context() as ctx:
            _check(e.lib, e.lib.haller_confirm(ctx, ctypes.byref(r), position, e.index[word], ctypes.byref(r)))
        reading = _reading(e, r, self.images)
        ctypes.memset(ctypes.byref(r), 0, ctypes.sizeof(r))
        return reading


def _reading(e: Engine, r: _native.Result, images: tuple) -> Reading:
    n = r.count
    found = r.status != Status.NOT_FOUND
    return Reading(
        status=Status(r.status), confidence=Status(r.confidence) if found else None,
        failure=None if found else Failure(r.failure), found_count=r.found_count,
        caveat=Caveat(r.caveat) if found and r.caveat else None, checksum_valid=bool(r.checksum_valid),
        words=tuple(e.words[r.words[k].word] for k in range(n)),
        doubtful=frozenset(k for k in range(n) if r.words[k].doubtful),
        confirmed=frozenset(k for k in range(n) if r.words[k].confirmed), images=images,
        fingerprint=LineState(r.fingerprint), fingerprint_text=r.fingerprint_text.decode() or None,
        check_code=LineState(r.check_code), check_code_text=r.check_code_text.decode() or None,
        suggestions={k: e.words[r.suggestion[k]] for k in range(n) if r.suggestion[k] != _native.NO_WORD},
        review_optional=bool(r.review_optional), review_order=tuple(r.review_order[k] for k in range(n)),
        _result=bytes(r))


def check_code(words: Sequence[str]) -> str:
    """
        EXPERIMENTAL, not part of BIP39: the Word Check Code (WCC) of a mnemonic (draft "Word Check Code" 0.3.0, formerly "Mnemonic Check Code"), six capitals
        in two groups ("RGN KXR"), for the user to write under the last word when backing up the seed. `words`: 12 to
        24 English BIP39 words, by 3; the checksum is not checked. The weights are not loaded. The code is as secret as
        the words. HallerError for another number of words or a word outside the list.
    """
    lib = _native.load()
    indices = [lib.haller_bip39_index(word.encode()) for word in words]
    if -1 in indices:
        raise HallerError(f"not a BIP39 word at position {indices.index(-1)}")
    out = ctypes.create_string_buffer(8)
    error = lib.haller_check_code((ctypes.c_uint16 * len(indices))(*indices), len(indices), out)
    if error:
        raise HallerError(f"{lib.haller_error_text(error).decode()}: a Word Check Code needs 12 to 24 words, by 3")
    return out.value.decode()


_KINDS = ("first", "list", "crossed")
_DOCUMENTS = ("card12", "card24", "list")


def _points(quad) -> tuple:
    return tuple((q.x, q.y) for q in quad)


def _progress_event(e: Engine, p: _native.Progress) -> Progress:
    document = None
    if p.document >= 0:
        document = Document(p.document, _DOCUMENTS[p.document_kind], p.document_count, _points(p.document_outline),
                            bool(p.document_settled))
    word = p.word >= 0
    text = e.words[p.word_read] if word and p.word_read != _native.NO_WORD else None
    return Progress(float(p.fraction), Stage(p.stage), None if p.done < 0 else p.done,
                    None if p.total < 0 else p.total, p.attempt, _KINDS[p.attempt_kind], document,
                    p.word if word else None, text, _points(p.word_outline) if word else None)


def _word_image(e: Engine, gray: bytes, width: int, height: int, word: _native.Word) -> Image.Image:
    """ The crop of a word at its size on the photo (the size of the crop the reader read). """
    q = word.outline
    crop_width = max(4, int(round((math.hypot(q[1].x - q[0].x, q[1].y - q[0].y)
                                   + math.hypot(q[2].x - q[3].x, q[2].y - q[3].y)) / 2)))
    crop_height = max(4, int(round((math.hypot(q[3].x - q[0].x, q[3].y - q[0].y)
                                    + math.hypot(q[2].x - q[1].x, q[2].y - q[1].y)) / 2)))
    out = ctypes.create_string_buffer(crop_width * crop_height)
    if e.lib.haller_word_image(gray, width, height, width, ctypes.byref(word), out, crop_width, crop_height):
        return Image.new("L", (crop_width, crop_height), word.paper)   # an outline with no perspective: no crop
    return Image.frombytes("L", (crop_width, crop_height), out.raw)


WORDS_ONLY_COUNTS = (11, 14, 17, 20, 23)


def read(photo: Image.Image, on_progress: Callable[[Progress], None] | None = None, words: int | None = None) -> Reading:
    """
        The seed written on `photo` (any mode, upright: EXIF orientation applied by the caller). Never raises for a
        photo without a seed (status NOT_FOUND and its failure); HallerError for a technical error.

        `words`: one of WORDS_ONLY_COUNTS, to read only the first `words` words of a seed of `words` + 1 words, as
        for the calculation of its last word (haller_read_words): no BIP39 checksum, no fingerprint, no Word Check
        Code, never VERIFIED; a last word written on the page is left out. Every word is to be checked by the user.
    """
    if words is not None and words not in WORDS_ONLY_COUNTS:
        raise HallerError(f"read(words={words}): one of {WORDS_ONLY_COUNTS} words")
    e = _get()
    gray = photo.convert("L")
    width, height = gray.size
    pixels = gray.tobytes()

    def progress(p, _user):
        if on_progress is not None:
            on_progress(_progress_event(e, p.contents))

    callback = _native.PROGRESS_FN(progress)
    r = _native.Result()
    e.lock.acquire()
    try:
        ctx = e.open(width, height)
    except BaseException:
        e.lock.release()
        raise
    reading = None
    try:
        if words is None:
            error = e.lib.haller_read(ctx, pixels, width, height, width, callback, None, ctypes.byref(r))
        else:
            error = e.lib.haller_read_words(ctx, pixels, width, height, width, words, callback, None, ctypes.byref(r))
        if error >= 0:
            images = tuple(_word_image(e, pixels, width, height, r.words[k]) for k in range(r.count))
            reading = _reading(e, r, images)
    finally:
        ctypes.memset(ctypes.byref(r), 0, ctypes.sizeof(r))
        e.wipe_later(ctx)   # once the result is made: the wipe runs while it is shown; the lock goes with it
    _check(e.lib, error)
    return reading
