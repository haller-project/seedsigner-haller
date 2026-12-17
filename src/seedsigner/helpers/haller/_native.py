"""
    The library of the engine (native/haller.h) through ctypes: its loading, the structures of haller.h and the
    signatures of its functions. Private to the package.
"""
from __future__ import annotations

import ctypes
import mmap
import os

NATIVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native")

MAX_WORDS, MAX_CANDIDATES, NO_WORD = 24, 30, 0xFFFF


class Point(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float)]


class Word(ctypes.Structure):
    _fields_ = [("word", ctypes.c_uint16), ("doubtful", ctypes.c_uint8), ("confirmed", ctypes.c_uint8),
                ("candidates", ctypes.c_uint8), ("candidate", ctypes.c_uint16 * MAX_CANDIDATES),
                ("log_likelihood", ctypes.c_double * MAX_CANDIDATES), ("outline", Point * 4),
                ("paper", ctypes.c_uint8)]


class Result(ctypes.Structure):
    _fields_ = [("status", ctypes.c_int), ("confidence", ctypes.c_int), ("failure", ctypes.c_int),
                ("found_count", ctypes.c_int), ("caveat", ctypes.c_int), ("checksum_valid", ctypes.c_int),
                ("count", ctypes.c_int), ("words", Word * MAX_WORDS), ("fingerprint", ctypes.c_int),
                ("fingerprint_text", ctypes.c_char * 9), ("check_code", ctypes.c_int),
                ("check_code_text", ctypes.c_char * 8), ("suggestion", ctypes.c_uint16 * MAX_WORDS),
                ("review_optional", ctypes.c_int), ("review_order", ctypes.c_uint8 * MAX_WORDS),
                ("state", ctypes.c_uint8 * 256)]


class Progress(ctypes.Structure):
    _fields_ = [("fraction", ctypes.c_float), ("stage", ctypes.c_int), ("done", ctypes.c_int), ("total", ctypes.c_int),
                ("attempt", ctypes.c_int), ("attempt_kind", ctypes.c_int), ("document", ctypes.c_int),
                ("document_kind", ctypes.c_int), ("document_count", ctypes.c_int), ("document_settled", ctypes.c_int),
                ("document_outline", Point * 4), ("word", ctypes.c_int), ("word_read", ctypes.c_uint16),
                ("word_outline", Point * 4)]


class Choice(ctypes.Structure):
    _fields_ = [("word", ctypes.c_uint16), ("probability", ctypes.c_float)]


PROGRESS_FN = ctypes.CFUNCTYPE(None, ctypes.POINTER(Progress), ctypes.c_void_p)
FINGERPRINT_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint8),
                                  ctypes.c_void_p)

_P = ctypes.c_void_p
SIGNATURES = (
    ("haller_model_memory_size", ctypes.c_size_t, [_P, ctypes.c_size_t]),
    ("haller_model_open", ctypes.c_int, [_P, _P, ctypes.c_size_t, _P, ctypes.c_size_t]),
    ("haller_memory_size", ctypes.c_size_t, [ctypes.c_int, ctypes.c_int]),
    ("haller_review_memory_size", ctypes.c_size_t, []),
    ("haller_init", ctypes.c_int, [_P, _P, _P, ctypes.c_size_t]),
    ("haller_set_fingerprint", None, [_P, FINGERPRINT_FN, _P]),
    ("haller_wipe", None, [_P]),
    ("haller_read", ctypes.c_int, [_P, _P, ctypes.c_int, ctypes.c_int, ctypes.c_int, PROGRESS_FN, _P, _P]),
    ("haller_read_words", ctypes.c_int, [_P, _P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, PROGRESS_FN,
                                         _P, _P]),
    ("haller_confirm", ctypes.c_int, [_P, _P, ctypes.c_int, ctypes.c_uint16, _P]),
    ("haller_choices", ctypes.c_int, [_P, _P, ctypes.c_int, _P, ctypes.c_int]),
    ("haller_word_image", ctypes.c_int, [_P, ctypes.c_int, ctypes.c_int, ctypes.c_int, _P, _P, ctypes.c_int,
                                         ctypes.c_int]),
    ("haller_check_code", ctypes.c_int, [_P, ctypes.c_int, ctypes.c_char_p]),
    ("haller_bip39_word", ctypes.c_char_p, [ctypes.c_uint16]),
    ("haller_bip39_index", ctypes.c_int, [ctypes.c_char_p]),
    ("haller_error_text", ctypes.c_char_p, [ctypes.c_int]),
)

_libraries: dict[str, ctypes.CDLL] = {}


def load(name: str = "libhaller.so") -> ctypes.CDLL:
    """ The library `name` of native/, loaded once, its functions typed. OSError if it has not been built. """
    if name not in _libraries:
        lib = ctypes.CDLL(os.path.join(NATIVE, name))
        for function, restype, argtypes in SIGNATURES:
            f = getattr(lib, function)
            f.restype, f.argtypes = restype, argtypes
        _libraries[name] = lib
    return _libraries[name]


def block(size: int) -> tuple[mmap.mmap, int]:
    """ `size` bytes of anonymous memory and their address, aligned on a page (the C reads its arrays in place, on
    multiples of 16 bytes): pages are given by the system as they are first written, none is filled in advance. The
    mapping must be kept alive as long as the address is used. """
    memory = mmap.mmap(-1, max(size, 1))
    return memory, ctypes.addressof(ctypes.c_char.from_buffer(memory))


def mapped(path: str) -> tuple[mmap.mmap, int, int]:
    """ The file `path` mapped (private copy, never written back), its address and its size. """
    with open(path, "rb") as f:
        memory = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
    return memory, ctypes.addressof(ctypes.c_char.from_buffer(memory)), len(memory)
