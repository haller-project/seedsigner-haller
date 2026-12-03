"""
    The networks of the shipped weights reproduce, bit for bit, the reference vectors written by the training
    (tests/haller_vectors: the logits of the reader on ink strips, written by haller.vectors; the maps of the
    detector on two inputs, written by haller.detector_export), from the .npz files the blob was packed from (their
    SHA-256 in the manifest of the blob).
"""
import base64
import ctypes
import hashlib
import json
import os
import zlib

import pytest

VECTORS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "haller_vectors")
INPUT_HEIGHT = 32
DETECTOR_WIDTH, DETECTOR_HEIGHT, DETECTOR_OUTPUTS = 288, 384, 11


@pytest.fixture(scope="module")
def tools(bench):
    lib = bench.lib
    lib.haller_tools_reader_logits.restype = ctypes.c_int
    lib.haller_tools_reader_logits.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p]
    lib.haller_tools_detector_maps.restype = ctypes.c_int
    lib.haller_tools_detector_maps.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    return bench


def sources() -> dict:
    from seedsigner.helpers.haller import RESOURCES
    m = json.load(open(os.path.join(RESOURCES, "haller-weights.json")))["sources"]
    return {name: sha for part in m.values() for name, sha in part.items() if name.endswith(".npz")}


def test_reader_vectors(tools):
    vectors = json.load(open(os.path.join(VECTORS, "haller-2-reader-vectors.json")))
    assert sources()[vectors["weights"]] == vectors["weights_sha256"]
    for strip in vectors["strips"]:
        width = strip["width"]
        ink = zlib.decompress(base64.b64decode(strip["ink"]))
        assert len(ink) == INPUT_HEIGHT * width
        logits = (ctypes.c_float * (64 * max(1, width // 4)))()
        classes = tools.lib.haller_tools_reader_logits(tools.model, ink, width, logits)
        assert classes > 0
        produced = bytes(logits)[:4 * classes * max(1, width // 4)]
        assert hashlib.sha256(produced).hexdigest() == strip["logits_sha256"], strip["label"]


def test_detector_vectors(tools):
    vectors = json.load(open(os.path.join(VECTORS, "haller-2-detector-vectors.json")))
    assert sources()[vectors["weights"]] == vectors["weights_sha256"]
    maps = (ctypes.c_float * (DETECTOR_OUTPUTS * (DETECTOR_HEIGHT // 2) * (DETECTOR_WIDTH // 2)))()
    for image in vectors["images"]:
        pixels = zlib.decompress(base64.b64decode(image["image"]))
        assert len(pixels) == DETECTOR_WIDTH * DETECTOR_HEIGHT
        assert tools.lib.haller_tools_detector_maps(tools.model, pixels, maps) == 0
        assert hashlib.sha256(bytes(maps)).hexdigest() == image["maps_sha256"], image["label"]
