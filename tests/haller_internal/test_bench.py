"""
    The internal module of the benches (seedsigner.helpers.haller.bench): its reading is the one of haller.read, its
    settings are those of the library and can be changed, its record has the fields the benches read.
"""
import os

import pytest
from PIL import Image

from conftest import REGRESSION

PAGE = os.path.join(REGRESSION, "images", "s-full-cache-card-24.jpg")


def test_the_bench_reads_as_haller(bench):
    from seedsigner.helpers import haller
    photo = Image.open(PAGE)
    assert bytes(bench.read(photo)[1]) == haller.read(photo)._result


def test_record(bench):
    record = bench.read_record(Image.open(PAGE))
    assert record["status"] == "valid" and record["verified"] and record["level"] == 4 and record["count"] == 24
    assert record["words"] == list(bench.read(Image.open(PAGE))[0].words) and record["review_optional"] in (True, False)
    assert 0.0 < record["probability"] <= 1.0 and 0.0 < record["min_word_probability"] <= 1.0
    assert 1 <= record["seeds_compared"] <= 3


def test_settings(bench):
    defaults = bench.settings()
    assert defaults["zoom_share"] == 0.5 and defaults["seed_lengths_count"] == 5
    bench.set(ZOOM_SHARE=0.4)
    assert bench.settings()["zoom_share"] == 0.4
    bench.set()
    assert bench.settings() == defaults
    with pytest.raises(KeyError):
        bench.set(NO_SUCH_SETTING=1)



def test_pack_writes_the_shipped_blob():
    """ The shipped blob is its weights, as stored, and the tables that pack writes from the shipped manifest
        (prefix tree, abbreviations, words, channels and height factor of the detector), in the same order. """
    import json
    from seedsigner.helpers import haller
    from seedsigner.helpers.haller import bench as b
    with open(os.path.join(haller.RESOURCES, haller.WEIGHTS), "rb") as f:
        blob = f.read()
    with open(os.path.join(haller.RESOURCES, "haller-weights.json")) as f:
        manifest = json.load(f)
    items = b.unpack(blob)
    weights = [(name, value) for name, value in items if name[:2] in ("D.", "R.")]
    assert items[:len(weights)] == weights
    assert b.pack(weights + b.table_entries(manifest)) == blob


def test_detector_manifest():
    from seedsigner.helpers.haller.bench import detector_manifest
    channels = {"word": 0}
    assert detector_manifest({"detector_channels": channels}) == {"detector_channels": channels,
                                                                  "detector_height_factor": 1.0}
    nested = {"sources": {"detector": {"x.npz": "00", "detector_channels": channels, "detector_height_factor": 0.5}}}
    assert detector_manifest(nested) == {"detector_channels": channels, "detector_height_factor": 0.5}
    with pytest.raises(KeyError):
        detector_manifest({"sources": {}})
