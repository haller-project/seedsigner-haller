"""
    Tests of the engine beside its public API: frozen references of the readings, the
    regression bench, the memory, the reference vectors of the weights, the fuzzing. They read the engine through the
    tools library (libhaller_tools.so), built here when missing.
"""
import os
import subprocess

import pytest

NATIVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "seedsigner", "helpers",
                      "haller", "native")
REGRESSION = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "handwriting_regression")


def make(*arguments: str):
    done = subprocess.run(["make", "-s", "-C", NATIVE, *arguments], capture_output=True, text=True)
    assert done.returncode == 0, f"make {' '.join(arguments)} failed: {done.stderr[-2000:]}"


def variant(name: str, sizes: str) -> str:
    """ The tools library built with other sizes of the memory of a reading (`sizes`: -D options), its file name. """
    make("variant", f"NAME={name}", f"SIZES={sizes}")
    return f"libhaller_tools_{name}.so"


@pytest.fixture(scope="session")
def bench():
    make("tools")
    from seedsigner.helpers.haller.bench import Bench
    return Bench()
