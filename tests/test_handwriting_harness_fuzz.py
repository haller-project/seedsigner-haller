"""
    The functions of the harness in C (native/harness.c) under AddressSanitizer and UBSan (
    tools): the fuzzing targets of native/fuzz/fuzz.c, built with gcc and run on pseudo-random inputs
    (HW_FUZZ_RUNS each, 30 by default), then with libFuzzer for HW_FUZZ_SECONDS each (10 by default) when clang
    with libFuzzer is installed. A memory error or an undefined behaviour fails the test.
"""
import os
import shutil
import subprocess

import pytest

NATIVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "seedsigner", "helpers",
                      "handwriting", "native")
TARGETS = ("word", "reader", "crop", "ink", "analysis", "box", "detector")


def build(target: str, clang: str = None):
    command = ["make", "-s", "-C", NATIVE, target] + ([f"CLANG={clang}"] if clang else [])
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        pytest.skip(f"make {target} failed: {done.stderr[-400:]}")


@pytest.mark.skipif(shutil.which("gcc") is None or shutil.which("make") is None, reason="gcc and make needed")
@pytest.mark.parametrize("target", TARGETS)
def test_fuzz_targets_under_sanitizers(target):
    build("fuzz-gcc")
    runs = os.environ.get("HW_FUZZ_RUNS", "30")
    done = subprocess.run([os.path.join(NATIVE, "fuzz", f"fuzz_{target}_run"), runs], capture_output=True, text=True,
                          env=dict(os.environ, ASAN_OPTIONS="detect_leaks=1"))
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
    build("fuzz", clang)
    seconds = os.environ.get("HW_FUZZ_SECONDS", "10")
    done = subprocess.run([os.path.join(NATIVE, "fuzz", f"fuzz_{target}"), f"-max_total_time={seconds}",
                           "-rss_limit_mb=4096", f"-artifact_prefix={tmp_path}/"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
