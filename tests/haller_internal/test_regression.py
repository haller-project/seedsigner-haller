"""
    The regression bench of the engine: one synthetic page per fix of the harness (the twin of the photo that led to
    it) and per safety trap, each with the reading expected (tests/handwriting_regression, README.md there), and the
    frozen reference of every reading (haller_reference.json: the SHA-256 of the raw haller_result of haller.read, of
    the crops of the words, of the choices of every position and of the results of a confirmation and of a
    correction). The C is the reference of the harness: a change of a reading must be intended, explained and the
    reference written again (HALLER_REFERENCE_WRITE=1), never relaxed.

    A pending case (a known failure, or a fix not merged yet) is an expected failure until its fix lands; a retired
    case (a mechanism that left the engine) is not read. A case with `words_only` (n) is read as the first n words of
    a seed, haller.read(words=n): it is never a whole seed, so it is never sure nor verified.
"""
import hashlib
import json
import os

import pytest
from PIL import Image

from conftest import REGRESSION

CASES = json.load(open(os.path.join(REGRESSION, "cases.json")))["cases"]
REFERENCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "haller_reference.json")
READ = [c for c in CASES if c["state"] != "retired"]


def photo(case) -> Image.Image:
    p = Image.open(os.path.join(REGRESSION, case["image"])).convert("L")
    return p.rotate(case["rotation"], expand=True) if case.get("rotation") else p


def read(case):
    from seedsigner.helpers import haller
    return haller.read(photo(case), words=case.get("words_only"))


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def signature(reading) -> dict:
    from seedsigner.helpers import haller
    out = dict(status=reading.status.name, words=" ".join(reading.words), result=digest(reading._result),
               images=digest(b"".join(i.tobytes() + str(i.size).encode() for i in reading.images)))
    if reading.words:
        out["choices"] = digest(repr([reading.choices(k) for k in range(len(reading.words))]).encode())
        out["confirm"] = digest(reading.confirm(0, reading.words[0])._result)
        other = [w for w, _ in reading.choices(0) if w != reading.words[0]]
        if other:
            out["correct"] = digest(reading.confirm(0, other[0])._result)
    assert haller.Status(reading.status) is reading.status
    return out


def failures(case, reading, compared: int) -> list[str]:
    """ Why the reading does not meet what the case expects (empty: it does). """
    expected = case["expected"]
    truth = expected.get("words") or case.get("truth")
    words, verified = list(reading.words), reading.verified
    sure = reading.checksum_valid and not reading.doubtful   # the checksum analysis gives the seed as valid
    exact = truth is not None and words == truth
    trust = int(reading.status) or None
    out = []
    if truth is not None and verified and not exact:
        out.append("SAFETY: verified but wrong")
    if expected.get("never_false_sure") and sure and not exact:
        out.append("SAFETY: given as sure (valid) but wrong")
    if expected.get("rejected") and (verified or sure):
        out.append("to be rejected, read as sure or verified")
    if expected.get("words") and not expected.get("rejected") and not exact:
        right = sum(a == b for a, b in zip(words, truth)) if len(words) == len(truth) else 0
        out.append(f"seed not exact ({right}/{len(truth)} words right, {len(words)} read)")
    if "status" in expected:
        status = "not_found" if not words else "valid" if sure else "uncertain" if reading.checksum_valid else "invalid"
        if status != expected["status"]:
            out.append(f"status {status} instead of {expected['status']}")
    if "verified" in expected and verified != expected["verified"]:
        out.append("not verified" if expected["verified"] else "verified, must not be")
    if "check_optional" in expected and reading.review_optional != expected["check_optional"]:
        out.append("review not optional" if expected["check_optional"] else "review optional, must not be")
    if "word_count" in expected and len(words) != expected["word_count"]:
        out.append(f"{len(words)} words read instead of {expected['word_count']}")
    if "max_seeds_compared" in expected and compared > expected["max_seeds_compared"]:
        out.append(f"SAFETY: {compared} seeds compared with the fingerprint, at most {expected['max_seeds_compared']}")
    if "max_trust" in expected and not verified and trust is not None and trust > expected["max_trust"]:
        out.append(f"SAFETY: trust level {trust}, at most {expected['max_trust']}")
    if "min_trust" in expected and not verified and (trust is None or trust < expected["min_trust"]):
        out.append(f"trust level {trust}, at least {expected['min_trust']} expected")
    if case.get("words_only") and (verified or reading.checksum_valid or reading.review_optional):
        out.append("SAFETY: the first words of a seed given as verified, valid or not to be reviewed")
    if "min_words_right" in expected:
        right = sum(a == b for a, b in zip(words, truth)) if len(words) == len(truth) else 0
        if right < expected["min_words_right"]:
            out.append(f"{right} words right, at least {expected['min_words_right']} expected")
    return out


def test_cases_are_well_formed():
    from embit import bip39
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids))
    for c in CASES:
        assert os.path.exists(os.path.join(REGRESSION, c["image"])), c["image"]
        assert c["level"] in ("regression", "security") and c["state"] in ("active", "pending", "retired")
        assert c["expected"], c["id"]
        truth = c["expected"].get("words") or c.get("truth")
        if truth and c.get("words_only"):
            assert len(truth) == c["words_only"] and set(truth) <= set(bip39.WORDLIST), c["id"]
        elif truth:
            assert bip39.mnemonic_is_valid(" ".join(truth)), c["id"]


@pytest.mark.parametrize("case", [
    pytest.param(c, id=c["id"], marks=[pytest.mark.xfail(reason=f"pending: {c.get('accepted_loss') or c.get('branch') or 'known failure'}",
                                                     strict=False)]
                 if c["state"] == "pending" else [])
    for c in READ])
def test_regression_case(case, monkeypatch):
    from seedsigner.helpers import haller
    compared = []
    fingerprint_of = haller.fingerprint_of
    monkeypatch.setattr(haller, "fingerprint_of", lambda mnemonic: compared.append(1) or fingerprint_of(mnemonic))
    reading = read(case)
    assert not failures(case, reading, len(compared))


def test_frozen_reference():
    """ Every page read bit for bit as the reference (the C is the reference of the harness). """
    images = sorted({c["image"]: c for c in READ}.values(), key=lambda c: c["image"])
    found = {os.path.basename(c["image"]): signature(read(c)) for c in images}
    if os.environ.get("HALLER_REFERENCE_WRITE"):
        json.dump(found, open(REFERENCE, "w"), indent=1, sort_keys=True)
    expected = json.load(open(REFERENCE))
    assert found.keys() == expected.keys()
    assert [k for k in found if found[k] != expected[k]] == []
