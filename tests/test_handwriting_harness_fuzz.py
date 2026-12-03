"""
    The functions of the harness in C (native/harness.c) under AddressSanitizer and UBSan (
    tools): the fuzzing targets of native/fuzz/fuzz.c, built with gcc and run on pseudo-random inputs
    (HW_FUZZ_RUNS each, 30 by default), then with libFuzzer for HW_FUZZ_SECONDS each (10 by default) when clang
    with libFuzzer is installed. A memory error or an undefined behaviour fails the test, and so does a target that
    does not build.

    The targets haller (haller.h end to end) and model (haller_model_open) read the weights blob named by
    HW_FUZZ_BLOB (seedsigner.helpers.haller.blob, packed from an engine whose detector gives the reassigned channels:
    the C does not read the detector of Haller-1); without it, the blob is packed from the shipped weights when their
    detector gives the reassigned channels, else they are skipped. They run HW_FUZZ_RUNS_HALLER inputs
    (4 by default: a few seconds each under the sanitizers).
"""
import os
import shutil
import subprocess
import tempfile

import pytest

NATIVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "seedsigner", "helpers",
                      "handwriting", "native")
TARGETS = ("word", "reader", "crop", "ink", "analysis", "box", "detector", "line", "search", "haller", "model")
WITH_BLOB = ("haller", "model")


def build(target: str, clang: str = None):
    command = ["make", "-s", "-C", NATIVE, target] + ([f"CLANG={clang}"] if clang else [])
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, f"make {target} failed: {done.stderr[-2000:]}"


_shipped_blob = []


def shipped_blob() -> str | None:
    """ Weights blob packed once from the shipped weights, in a temporary directory; None if their detector gives
    the Haller-1 channels (the C does not read it) or numpy is missing. """
    if not _shipped_blob:
        path = None
        try:
            from seedsigner.helpers.haller import blob
            from seedsigner.helpers.handwriting import detector
            if detector.channels().reassigned:
                path = os.path.join(tempfile.mkdtemp(prefix="hw-fuzz-"), "haller.bin")
                with open(path, "wb") as f:
                    f.write(blob.pack())
        except ImportError:
            path = None
        _shipped_blob.append(path)
    return _shipped_blob[0]


def environment(target: str) -> dict:
    if target not in WITH_BLOB:
        return dict(os.environ)
    blob = os.environ.get("HW_FUZZ_BLOB")
    if blob and os.path.isfile(blob):
        return dict(os.environ)
    blob = shipped_blob()
    if blob is None:
        pytest.skip("HW_FUZZ_BLOB: no weights blob of a detector with reassigned channels")
    return dict(os.environ, HW_FUZZ_BLOB=blob)


@pytest.mark.skipif(shutil.which("gcc") is None or shutil.which("make") is None, reason="gcc and make needed")
@pytest.mark.parametrize("target", TARGETS)
def test_fuzz_targets_under_sanitizers(target):
    build("fuzz-gcc")
    env = environment(target)
    runs = os.environ.get("HW_FUZZ_RUNS_HALLER", "4") if target == "haller" else os.environ.get("HW_FUZZ_RUNS", "30")
    done = subprocess.run([os.path.join(NATIVE, "fuzz", f"fuzz_{target}_run"), runs], capture_output=True, text=True,
                          env=dict(env, ASAN_OPTIONS="detect_leaks=1"))
    assert done.returncode == 0, done.stderr[-2000:]


def clang_with_libfuzzer():
    for name in ("clang", "clang-19", "clang-18"):
        path = shutil.which(name)
        if path and subprocess.run([path, "-fsanitize=fuzzer", "-x", "c", "-", "-o", os.devnull],
                                   input="int LLVMFuzzerTestOneInput(const char *d, long n) { return 0; }",
                                   capture_output=True, text=True).returncode == 0:
            return path
    return None


@pytest.mark.parametrize("target", TARGETS)
def test_libfuzzer(target, tmp_path):
    clang = clang_with_libfuzzer()
    if clang is None:
        pytest.skip("clang with libFuzzer not installed")
    env = environment(target)
    build("fuzz", clang)
    seconds = os.environ.get("HW_FUZZ_SECONDS", "10")
    done = subprocess.run([os.path.join(NATIVE, "fuzz", f"fuzz_{target}"), f"-max_total_time={seconds}",
                           "-rss_limit_mb=4096", "-timeout=120", f"-artifact_prefix={tmp_path}/"], capture_output=True,
                          text=True, env=env)
    assert done.returncode == 0, done.stderr[-2000:]
