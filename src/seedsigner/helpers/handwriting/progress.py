"""
    Progress of a reading, for display only: nothing of the reading depends
    on it.

    Stages reported to Progress.on_stage while reading: "load" (word models),
    "find" (detection on the whole photo), "closer" (detection on the region
    of the document), "lines" (lines and columns), "numbers" (line numbers
    read, done/total), "order" (order told by the line numbers), "guard"
    (guards of a valid seed), "spare" (lines outside the words tried as a
    fingerprint, done), "rows" (rows at the start or end of a list tried as a
    label or a fingerprint, done), "words" (words read: done/total, layout,
    k), "reread" (re-reading of the least probable words: done/total, layout,
    k), "fp_read" (fingerprint line read, done/total), "fp_check"
    (fingerprints of the candidate seeds computed, done/total). The start of
    an attempt is reported as "attempt:" + one of ATTEMPTS: "first" (first
    search), "list" (a card read as a list), "extra" (a list read without rows
    at its start or end), "crossed" (search without the words scribbled
    over).
"""
from __future__ import annotations

ATTEMPTS = ("first", "list", "extra", "crossed")



class Progress:
    """
        Progress of a reading, reported as a fraction to `report(fraction)`.
        Each step done moves the fraction by its share of the cost (seconds on
        a Pi Zero) expected to remain: the progress is steady when the expected
        costs are right, and never goes back nor stops long when they are not.
    """
    def __init__(self, report, remaining: float, on_stage=None):
        self.report = report
        self.remaining = remaining
        self.fraction = 0.0
        self.on_stage = on_stage
        self.attempt = None
        report(0.0)


    def __call__(self, cost: float):
        """
            Same as step: a Progress is the `step` given to detector.find_words.
        """
        self.step(cost)


    def stage(self, name: str, done: int = None, total: int = None, layout=None, k: int = None):
        """
            What the reading does now, reported to `on_stage(name, done, total,
            layout, k)` for display only: `done` of `total` (either may be
            None), `layout` and `k` the word concerned.
        """
        if self.on_stage:
            self.on_stage(name, done, total, layout, k)


    def start_attempt(self, name: str):
        """
            A new hypothesis on the page is tried (see ATTEMPTS).
        """
        self.attempt = name
        self.stage("attempt:" + name)


    def step(self, cost: float):
        """
            A step of expected cost `cost` is done.
        """
        share = 0.5 if self.remaining <= 2 * cost else cost / self.remaining
        self.remaining = max(self.remaining - cost, 0.0)
        self.fraction += (1 - self.fraction) * share
        self.report(self.fraction)


    def expect(self, remaining: float):
        """
            New estimate of the cost of the steps left.
        """
        self.remaining = remaining
