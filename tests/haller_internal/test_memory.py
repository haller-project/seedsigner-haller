"""
    The memory of a reading, with the tools library built with other sizes of its
    parts (Makefile: make variant).

    The cache of the outputs of the networks is a cache: when full it is emptied and the crop read again; a smaller
    one never changes a reading, only its time. The page s-full-cache-card-24 (Haller card, 24 words in lowercase,
    1944 x 2592, verified) needs 11.7 MB of it: read with 640 KB, it is emptied many times.

    The objects of the reading of a photo are never emptied during a photo: they are given back or made compact once
    dead. The page s-safety-half-card-2 (half a card held in a hand, two detections) brought to the
    photo of the ESP32-P4 (960 x 1280) took 12.8 MB of them before: it reads in the configuration of the board
    (SEARCH_BYTES 3 MiB plus 4 bytes per pixel, haller_esp/haller_config.cmake), bit for bit as with the default, and
    fails cleanly, never with another result, when they are much smaller.
"""
import os

from PIL import Image

from conftest import REGRESSION, variant

CARD24 = os.path.join(REGRESSION, "images", "s-full-cache-card-24.jpg")
HALF_CARD = os.path.join(REGRESSION, "images", "s-safety-half-card-2.jpg")


def test_a_small_cache_changes_no_reading(bench):
    from seedsigner.helpers.haller.bench import Bench
    photo = Image.open(CARD24)
    reading, result = bench.read(photo)
    assert reading.verified and len(reading.words) == 24
    small = Bench(library=variant("small_memo", "-DMEMO_BYTES=655360"))
    assert bytes(small.read(photo)[1]) == bytes(result)


def test_the_objects_of_a_photo_fit_the_board(bench):
    from seedsigner.helpers.haller import HallerError
    from seedsigner.helpers.haller.bench import Bench
    photo = Image.open(HALF_CARD)
    photo.thumbnail((960, 1280))
    reading, result = bench.read(photo)
    assert len(reading.words) in (12, 24)
    board = Bench(library=variant("board", f"-DSEARCH_BYTES={3 << 20}"))
    assert bytes(board.read(photo)[1]) == bytes(result)
    tiny = Bench(library=variant("tiny_objects", "-DSEARCH_BYTES=0"))
    try:
        tiny.read(photo)
        raise AssertionError("read without the memory it needs")
    except HallerError:
        pass
