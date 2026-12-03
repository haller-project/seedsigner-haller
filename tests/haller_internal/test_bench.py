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
    assert 0.0 < record["conf"] <= 1.0 and 0.0 < record["pmin"] <= 1.0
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

