"""
    What the files of the handwritten seed reader must not hold: internal task numbers ("task-" and digits) and links
    to documents that are not in this repository. When HALLER_OPSEC_NAMES names a file of patterns (one regular
    expression per line, case-insensitive), none may match either, but in the citations of published works listed
    below. The files checked are those of the engine, its views and screens, its tests and its documentation.
"""
import os
import re
import subprocess

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PATHS = ("src/seedsigner/helpers/haller", "src/seedsigner/resources/haller",
         "src/seedsigner/views/handwritten_views.py", "src/seedsigner/gui/screens/handwritten_screens.py",
         "tests/haller_internal", "tests/haller_vectors", "tests/handwriting_regression", "tests/handwriting_stub.py",
         "tests/test_haller_api.py", "tests/test_haller_opsec.py", "tests/test_flows_handwriting.py",
         "tests/test_flows_handwriting_v2.py", "tests/test_flows_handwriting_check_code.py",
         "docs/handwritten_seeds.md")
TEXT = (".py", ".c", ".h", ".md", ".json", ".txt", "Makefile", ".gitignore")
# authors of published works cited in the sources (papers on correctly rounded functions, a dataset of handwriting)
CITATIONS = ("Claude-Pierre", "Lee, Chung and", "GNHK: A Dataset for English Handwriting")


def files() -> list[str]:
    """ The files of PATHS known to git (tracked or not ignored); every file under them out of a git work tree. """
    done = subprocess.run(["git", "-C", ROOT, "ls-files", "--cached", "--others", "--exclude-standard", *PATHS],
                          capture_output=True, text=True)
    if done.returncode == 0:
        listed = done.stdout.split()
    else:
        listed = []
        for path in PATHS:
            if os.path.isfile(os.path.join(ROOT, path)):
                listed.append(path)
            for directory, _, names in os.walk(os.path.join(ROOT, path)):
                listed += [os.path.relpath(os.path.join(directory, n), ROOT) for n in names]
    return [f for f in listed if f.endswith(TEXT) and os.path.isfile(os.path.join(ROOT, f))]


def lines():
    for f in files():
        with open(os.path.join(ROOT, f), encoding="utf-8") as text:
            for k, line in enumerate(text, 1):
                yield f, k, line


def test_no_task_number():
    found = [f"{f}:{k}" for f, k, line in lines() if re.search(r"\btask-\d{3,}", line)]
    assert not found, found


def test_no_link_to_a_document_outside_the_repository():
    found = [f"{f}:{k} {m}" for f, k, line in lines() for m in re.findall(r"\bdocs/[\w.-]+\.md", line)
             if not os.path.exists(os.path.join(ROOT, m))]
    assert not found, found


@pytest.mark.skipif(not os.environ.get("HALLER_OPSEC_NAMES"), reason="HALLER_OPSEC_NAMES: no file of patterns")
def test_no_pattern_of_the_private_list():
    with open(os.environ["HALLER_OPSEC_NAMES"]) as f:
        patterns = [p for p in f.read().splitlines() if p.strip()]
    rx = re.compile("|".join(f"(?:{p})" for p in patterns), re.I)
    found = [f"{f}:{k}" for f, k, line in lines() if rx.search(line) and not any(c in line for c in CITATIONS)]
    assert not found, found   # the places only: the line itself would print what must not be printed
