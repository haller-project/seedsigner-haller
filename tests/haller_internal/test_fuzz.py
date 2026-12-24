"""
    The engine in C under AddressSanitizer and UBSan: the fuzzing targets of native/fuzz/fuzz.c, built with gcc and
    run on pseudo-random inputs (HW_FUZZ_RUNS each, 30 by default; HW_FUZZ_RUNS_HALLER for haller, 4 by default: a few
    seconds each under the sanitizers), then with libFuzzer for HW_FUZZ_SECONDS each (10 by default) when clang with
    libFuzzer is installed. A memory error or an undefined behaviour fails the test, and so does a target that does
    not build. The targets haller (haller.h end to end) and model (haller_model_open on mutated blobs) read the
    weights of the package, or the blob named by HW_FUZZ_BLOB.
"""
import os
import shutil
import subprocess

import pytest

from conftest import NATIVE, make

# the targets are built in parallel: each one compiles the whole engine under the sanitizers
JOBS = f"-j{os.cpu_count() or 1}"
TARGETS = ("word", "reader", "crop", "ink", "analysis", "box", "detector", "line", "order", "search", "haller", "model")


def environment() -> dict:
    from seedsigner.helpers.haller import RESOURCES, WEIGHTS
    return dict(os.environ, HW_FUZZ_BLOB=os.environ.get("HW_FUZZ_BLOB") or os.path.join(RESOURCES, WEIGHTS))


@pytest.mark.skipif(shutil.which("gcc") is None or shutil.which("make") is None, reason="gcc and make needed")
@pytest.mark.parametrize("target", TARGETS)
def test_fuzz_targets_under_sanitizers(target):
    make("fuzz-gcc", JOBS)
    runs = os.environ.get("HW_FUZZ_RUNS_HALLER", "4") if target == "haller" else os.environ.get("HW_FUZZ_RUNS", "30")
    done = subprocess.run([os.path.join(NATIVE, "fuzz", f"fuzz_{target}_run"), runs], capture_output=True, text=True,
                          env=dict(environment(), ASAN_OPTIONS="detect_leaks=1"))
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
    make("fuzz", f"CLANG={clang}", JOBS)
    seconds = os.environ.get("HW_FUZZ_SECONDS", "10")
    done = subprocess.run([os.path.join(NATIVE, "fuzz", f"fuzz_{target}"), f"-max_total_time={seconds}",
                           "-rss_limit_mb=4096", "-timeout=120", f"-artifact_prefix={tmp_path}/"], capture_output=True,
                          text=True, env=environment())
    assert done.returncode == 0, done.stderr[-2000:]
