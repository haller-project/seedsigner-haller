"""
    Reading.confidence: the level of the reader on the words of the photo, LOW, MEDIUM or
    HIGH, computed as the status without the verification by the fingerprint: equal to the status of a seed not
    verified, unchanged by the verification. Same page and same skip as tests/test_haller_progress.py.
"""
from test_haller_progress import engine_or_skip, page


def test_confidence_is_the_status_without_verification():
    haller = engine_or_skip()
    reading = haller.read(page())
    assert reading.status is not haller.Status.NOT_FOUND
    assert reading.confidence in (haller.Status.LOW, haller.Status.MEDIUM, haller.Status.HIGH)
    if not reading.verified:
        assert reading.confidence is reading.status
    # a confirmation keeps a level of confidence
    assert reading.confirm(0, reading.words[0]).confidence in (haller.Status.LOW, haller.Status.MEDIUM,
                                                                haller.Status.HIGH)
