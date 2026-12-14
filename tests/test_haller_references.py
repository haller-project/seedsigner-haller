"""
    What the files of the handwritten seed reader must not hold: internal task numbers ("task-" and digits) and links
    to documents that are not in this repository. The files checked are those of the engine, its views and screens,
    its tests and its documentation.
"""
import os
import re
import subprocess

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PATHS = ("src/seedsigner/helpers/haller", "src/seedsigner/resources/haller",
         "src/seedsigner/views/handwritten_views.py", "src/seedsigner/gui/screens/handwritten_screens.py",
         "tests/haller_internal", "tests/haller_vectors", "tests/handwriting_regression", "tests/handwriting_stub.py",
         "tests/test_haller_api.py", "tests/test_haller_references.py", "tests/test_flows_handwriting.py",
         "tests/test_flows_handwriting_review.py", "tests/test_flows_handwriting_check_code.py",
         "docs/handwritten_seeds.md", "docs/haller_build_recipes.md", "docs/emulator.md", "tools/pi-zero", "tools/esp32p4",
         "tools/emulator", "tools/read_photo.py", "tests/test_emulator.py")
TEXT = (".py", ".c", ".h", ".cpp", ".S", ".sh", ".cmake", ".md", ".json", ".txt", "Makefile", ".gitignore")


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
    found = [f"{f}:{k} {m}" for f, k, line in lines()
             for m in re.findall(r"\b(?:docs|train|location)/[\w./-]*\w", line)
             if not os.path.exists(os.path.join(ROOT, m))]
    assert not found, found

