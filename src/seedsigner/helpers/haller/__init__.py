"""
    Reading of a handwritten BIP39 seed from a photo (the contract validated on
    02/12/2026): the engine Haller in the handwriting library (native/haller.h), behind one call.

        reading = haller.read(photo, on_progress)
        reading.status, reading.words, reading.doubtful, reading.confirm(k, word), reading.choices(k)
        haller.check_code(words)      # experimental: the code to write under the last word of a backup

    The words of a seed are secrets: the repr() of a Reading shows none.
"""
from __future__ import annotations

import ctypes
import enum
import threading
from dataclasses import dataclass, field, replace
from typing import Callable, Mapping, Sequence

import numpy as np
from PIL import Image

__all__ = ["read", "preload", "check_code", "Reading", "Progress", "Status", "Failure", "Caveat", "LineState", "Stage",
           "HallerError"]

MAX_WORDS, MAX_CANDIDATES, NO_WORD = 24, 30, 0xFFFF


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
    """ A technical error of the engine (argument, memory, model): never a photo without a seed. """


# ---------------------------------------------------------------- structures of haller.h

class _Point(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float)]


class _Word(ctypes.Structure):
    _fields_ = [("word", ctypes.c_uint16), ("doubtful", ctypes.c_uint8), ("confirmed", ctypes.c_uint8),
                ("candidates", ctypes.c_uint8), ("candidate", ctypes.c_uint16 * MAX_CANDIDATES),
                ("log_likelihood", ctypes.c_double * MAX_CANDIDATES), ("outline", _Point * 4),
                ("paper", ctypes.c_uint8)]


class _Result(ctypes.Structure):
    _fields_ = [("status", ctypes.c_int), ("confidence", ctypes.c_int), ("failure", ctypes.c_int),
                ("found_count", ctypes.c_int), ("caveat", ctypes.c_int), ("checksum_valid", ctypes.c_int), ("count", ctypes.c_int),
                ("words", _Word * MAX_WORDS), ("fingerprint", ctypes.c_int), ("fingerprint_text", ctypes.c_char * 9),
                ("check_code", ctypes.c_int), ("check_code_text", ctypes.c_char * 8),
                ("suggestion", ctypes.c_uint16 * MAX_WORDS), ("review_optional", ctypes.c_int),
                ("review_order", ctypes.c_uint8 * MAX_WORDS), ("state", ctypes.c_uint8 * 256)]


class _Progress(ctypes.Structure):
    _fields_ = [("fraction", ctypes.c_float), ("stage", ctypes.c_int), ("done", ctypes.c_int), ("total", ctypes.c_int),
                ("attempt", ctypes.c_int), ("attempt_kind", ctypes.c_int), ("document", ctypes.c_int),
                ("document_kind", ctypes.c_int), ("document_count", ctypes.c_int), ("document_settled", ctypes.c_int),
                ("document_outline", _Point * 4), ("word", ctypes.c_int), ("word_read", ctypes.c_uint16),
                ("word_outline", _Point * 4)]


class _Choice(ctypes.Structure):
    _fields_ = [("word", ctypes.c_uint16), ("probability", ctypes.c_float)]


_PROGRESS_FN = ctypes.CFUNCTYPE(None, ctypes.POINTER(_Progress), ctypes.c_void_p)


# ---------------------------------------------------------------- the engine, loaded once

class _Engine:
    def __init__(self):
        from ..handwriting import context, native
        lib = native.load()
        for name, restype, argtypes in (
                ("haller_memory_size", ctypes.c_size_t, [ctypes.c_int, ctypes.c_int]),
                ("haller_bench_model", ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]),
                ("haller_init", ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]),
                ("haller_read", ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                               ctypes.c_int, _PROGRESS_FN, ctypes.c_void_p, ctypes.c_void_p]),
                ("haller_confirm", ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint16,
                                                  ctypes.c_void_p]),
                ("haller_choices", ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                                  ctypes.c_int]),
                ("haller_word_image", ctypes.c_int, [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                                     ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]),
                ("haller_bip39_word", ctypes.c_char_p, [ctypes.c_uint16]),
                ("haller_bip39_index", ctypes.c_int, [ctypes.c_char_p]),
                ("haller_error_text", ctypes.c_char_p, [ctypes.c_int])):
            f = getattr(lib, name)
            f.restype, f.argtypes = restype, argtypes
        self.lib = lib
        self.context = context.context()    # the networks and the decoder, as the package loads them
        self.model_memory = ctypes.create_string_buffer(4096)
        self.model = ctypes.c_void_p()
        self._check(lib.haller_bench_model(ctypes.byref(self.model), ctypes.byref(self.context.engine),
                                           self.model_memory, 4096))
        self.memory, self.size, self.ctx = None, 0, ctypes.c_void_p()
        self.words = [lib.haller_bip39_word(i).decode() for i in range(2048)]
        self.index = {w: i for i, w in enumerate(self.words)}
        self.lock = threading.Lock()

    def _check(self, error: int):
        if error:
            raise HallerError(self.lib.haller_error_text(error).decode())

    def context_for(self, width: int, height: int):
        need = self.lib.haller_memory_size(width, height)
        if self.size < need:
            self.memory, self.size = np.empty(need, np.uint8), need
            self._check(self.lib.haller_init(ctypes.byref(self.ctx), self.model, self.memory.ctypes.data, need))
        return self.ctx


def _library():
    """ The handwriting library alone, without the networks (for the pure functions). """
    from ..handwriting import native
    lib = native.load()
    lib.haller_check_code.restype = ctypes.c_int
    lib.haller_check_code.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p]
    lib.haller_bip39_index.restype, lib.haller_bip39_index.argtypes = ctypes.c_int, [ctypes.c_char_p]
    lib.haller_error_text.restype, lib.haller_error_text.argtypes = ctypes.c_char_p, [ctypes.c_int]
    return lib


_engine: list[_Engine] = []
_loading = threading.Lock()   # preload() runs in its own thread: a reading started meanwhile waits for it


def _get() -> _Engine:
    with _loading:
        if not _engine:
            _engine.append(_Engine())
    return _engine[0]


def preload():
    """ Loads the networks in advance (while the user frames the photo); no effect once done. """
    _get()


# ---------------------------------------------------------------- results

@dataclass(frozen=True)
class Document:
    id: int
    kind: str
    count: int
    outline: tuple
    settled: bool


@dataclass(frozen=True)
class Progress:
    fraction: float
    stage: Stage
    done: int | None
    total: int | None
    attempt: int
    attempt_kind: str
    document: Document | None
    word: int | None
    word_text: str | None
    word_outline: tuple | None


@dataclass(frozen=True, repr=False)
class Reading:
    status: Status
    confidence: Status | None      # LOW, MEDIUM or HIGH: the status without the verification by the fingerprint
    failure: Failure | None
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
    suggestions: Mapping[int, str]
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
        r = _Result.from_buffer_copy(self._result)
        out = (_Choice * max(count, 1))()
        with e.lock:
            m = e.lib.haller_choices(e.context_for(64, 64), ctypes.byref(r), position, out, count)
        e._check(min(m, 0))
        return tuple((e.words[out[i].word], float(out[i].probability)) for i in range(m))

    def confirm(self, position: int, word: str) -> Reading:
        """ The word at `position` confirmed (the same word) or corrected (another one): a new Reading. """
        e = _get()
        if word not in e.index:
            raise HallerError(f"not a BIP39 word at position {position}")
        r = _Result.from_buffer_copy(self._result)
        with e.lock:
            e._check(e.lib.haller_confirm(e.context_for(64, 64), ctypes.byref(r), position, e.index[word],
                                          ctypes.byref(r)))
        return _reading(r, self.images)


def _reading(r: _Result, images: tuple) -> Reading:
    e = _get()
    n = r.count
    words = tuple(e.words[r.words[k].word] for k in range(n))
    found = r.status != Status.NOT_FOUND
    return Reading(
        status=Status(r.status), confidence=Status(r.confidence) if found else None,
        failure=None if found else Failure(r.failure), found_count=r.found_count,
        caveat=Caveat(r.caveat) if found and r.caveat else None, checksum_valid=bool(r.checksum_valid), words=words,
        doubtful=frozenset(k for k in range(n) if r.words[k].doubtful),
        confirmed=frozenset(k for k in range(n) if r.words[k].confirmed), images=images,
        fingerprint=LineState(r.fingerprint), fingerprint_text=r.fingerprint_text.decode() or None,
        check_code=LineState(r.check_code), check_code_text=r.check_code_text.decode() or None,
        suggestions={k: e.words[r.suggestion[k]] for k in range(n) if r.suggestion[k] != NO_WORD},
        review_optional=bool(r.review_optional), review_order=tuple(r.review_order[k] for k in range(n)),
        _result=bytes(r))


def check_code(words: Sequence[str]) -> str:
    """
        EXPERIMENTAL, not part of BIP39: the check code of a mnemonic (draft "Mnemonic Check Code" 0.3.0), six capitals
        in two groups ("RGN KXR"), for the user to write under the last word when backing up the seed. `words`: 12 to
        24 English BIP39 words, by 3; the checksum is not checked. The networks are not loaded. The code is as secret as
        the words. HallerError for another number of words or a word outside the list.
    """
    lib = _library()
    indices = [lib.haller_bip39_index(word.encode()) for word in words]
    if -1 in indices:
        raise HallerError(f"not a BIP39 word at position {indices.index(-1)}")
    out = ctypes.create_string_buffer(8)
    error = lib.haller_check_code((ctypes.c_uint16 * len(indices))(*indices), len(indices), out)
    if error:
        raise HallerError(f"{lib.haller_error_text(error).decode()}: a check code needs 12 to 24 words, by 3")
    return out.value.decode()


_KINDS = ("first", "list", "crossed")


def read(photo: Image.Image, on_progress: Callable[[Progress], None] | None = None) -> Reading:
    """
        The seed written on `photo` (any mode, upright: EXIF orientation applied by the caller). Never raises for a
        photo without a seed (status NOT_FOUND and its failure); HallerError for a technical error.
    """
    e = _get()
    gray = np.ascontiguousarray(np.asarray(photo.convert("L"), np.uint8))
    h, w = gray.shape

    def progress(p, _):
        if on_progress is None:
            return
        p = p.contents
        doc = None
        if p.document >= 0:
            doc = Document(p.document, ("card12", "card24", "list")[p.document_kind], p.document_count,
                           tuple((q.x, q.y) for q in p.document_outline), bool(p.document_settled))
        on_progress(Progress(float(p.fraction), Stage(p.stage), None if p.done < 0 else p.done,
                             None if p.total < 0 else p.total, p.attempt, _KINDS[p.attempt_kind], doc,
                             None if p.word < 0 else p.word, e.words[p.word_read] if p.word >= 0 else None,
                             tuple((q.x, q.y) for q in p.word_outline) if p.word >= 0 else None))

    callback = _PROGRESS_FN(progress)
    r = _Result()
    with e.lock:
        ctx = e.context_for(w, h)
        e._check(e.lib.haller_read(ctx, gray.ctypes.data, w, h, w, callback, None, ctypes.byref(r)))
        images = []
        for k in range(r.count):
            # the crop of each word at its size on the photo (the size of the crop the reader read)
            q = r.words[k].outline
            width = max(4, int(round((np.hypot(q[1].x - q[0].x, q[1].y - q[0].y)
                                      + np.hypot(q[2].x - q[3].x, q[2].y - q[3].y)) / 2)))
            height = max(4, int(round((np.hypot(q[3].x - q[0].x, q[3].y - q[0].y)
                                       + np.hypot(q[2].x - q[1].x, q[2].y - q[1].y)) / 2)))
            out = np.empty((height, width), np.uint8)
            e._check(e.lib.haller_word_image(gray.ctypes.data, w, h, w, ctypes.byref(r.words[k]), out.ctypes.data,
                                             width, height))
            images.append(Image.fromarray(out))
    return _reading(r, tuple(images))


del replace
