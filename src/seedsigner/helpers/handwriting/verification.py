"""
    Verification of a seed by the master key fingerprint written with the
    words: the fingerprint line is read (fingerprint.FingerprintReading) and
    compared with the fingerprints of the most probable valid seeds of the
    readings, within a bound of FINGERPRINT_CANDIDATES seeds per photo
    (FingerprintBudget): a wrong seed is verified by chance with a probability
    of at most 1e-6 per photo.
"""
from __future__ import annotations

from . import fingerprint
from . import settings as S
from .preprocess import normalize_word
from .progress import Progress
from .reading import SeedReading, WordReading, line_outputs



class FingerprintBudget:
    """
        Seeds checked against a fingerprint line during one reading of a photo
        (handwriting.read_seed): at most FINGERPRINT_CANDIDATES (seed, line)
        pairs in all, over every search and every path. Each pair verifies a
        wrong seed by chance with a probability of at most
        1 / (MIN_MATCH_PROBABILITY * 2^32) (fingerprint.py), so that a photo
        does with at most FINGERPRINT_CANDIDATES times that.

        A check made while a second search may follow (`now`) compares its
        `now` most probable seeds only (FIRST_SEARCH_CHECKS); its other
        candidates are `pending`. If that check had matched, the second search
        would not have been made: a candidate compared then could stop it, and
        the pairs that may verify a photo would be those of both searches. The
        pending candidates of both searches are compared at the end (resolve),
        the most probable ones first, within what is left of the budget.
    """
    def __init__(self, total: int = None):
        self.left = S.FINGERPRINT_CANDIDATES if total is None else total
        self.pending = []
        # (seed, line) pairs already compared: a pending one is not compared again
        self.compared = set()



class PendingCheck:
    """
        Candidates of a fingerprint check left for resolve_fingerprints, with
        what the reading verified by one of them is made of (taken when the
        check was made: the reading may change afterwards).
    """
    def __init__(self, reading: SeedReading, check, candidates: list, line):
        self.check = check
        self.line = line
        self.candidates = candidates
        self.kind = reading.kind
        self.min_seed_probability = reading.min_seed_probability
        self.numbered = reading.numbered
        self.fingerprint_crop = reading.fingerprint_crop
        self.fingerprint_others = list(getattr(reading, "fingerprint_others", []))
        # layout, order and lines of the check code: the code of a verified seed is looked for below its words
        self.layout, self.order = reading.layout, reading.order
        self.code_crops = list(getattr(reading, "code_crops", []))


    def verified_reading(self, seed: list[str], words: list) -> SeedReading:
        verified = SeedReading(self.kind, [WordReading(w.image, [(word, 0.0)], w.abbreviated & {word})
                                           for word, w in zip(seed, words)],
                               self.min_seed_probability)
        verified.fingerprint_crop = self.fingerprint_crop
        verified.fingerprint_others = list(self.fingerprint_others)
        verified.fingerprint = self.check
        verified.verified = True
        verified.numbered = self.numbered
        verified.layout, verified.order = self.layout, self.order
        verified.code_crops = list(self.code_crops)
        return verified



def fingerprint_candidates(pool: list) -> list:
    """
        Distinct seeds of `pool` (see reading.read_layout), by rank (the most
        probable seed of every reading first), as (seed, word readings,
        log-probability).
    """
    candidates, seen = [], set()
    for _, seed, words, log_p in sorted(pool, key=lambda item: item[0]):
        if tuple(seed) not in seen:
            seen.add(tuple(seed))
            candidates.append((seed, words, log_p))
    return candidates



def match_fingerprints(check, group: list, progress: Progress, offset: int = 0, total: int = None):
    """
        Fingerprints of the seeds of `group` (seed, word readings, ...)
        compared with the line of `check`, in one pass of the networks'
        outputs: the index of the first one that matches, or None. Each seed
        is reported as stage "fp_check", numbered from `offset` + 1 out of
        `total` (default: the size of `group`), for display only.
    """
    fingerprints = []
    for candidate in group:
        progress.stage("fp_check", offset + len(fingerprints) + 1, total or len(group))
        fingerprints.append(fingerprint.seed_fingerprint(candidate[0]))
        progress.step(S.FINGERPRINT_COST)
    check.checked += len(group)
    for i, (fp, probability) in enumerate(zip(fingerprints, check.probabilities(fingerprints))):
        check.match_probability = max(check.match_probability, probability)
        if probability >= fingerprint.MIN_MATCH_PROBABILITY:
            check.matched, check.rank = fp, check.checked - len(group) + i
            return i
    return None



def check_fingerprint(reading: SeedReading, pool: list, progress: Progress, trim: bool = True,
                      budget: FingerprintBudget = None, now: int = None) -> SeedReading:
    """
        Checks the fingerprint line of `reading`, read by the reader, against
        the candidate seeds of `pool` (see reading.read_layout), most probable
        first. Returns the reading of the matching seed, every word certain
        (`verified`), or `reading` with every word uncertain; the check is in
        `fingerprint` of the reading returned. Without `trim`, the line is
        read on its crop only (not also with FINGERPRINT_TRIM off its top and
        bottom).

        With `budget`, the seeds compared come out of it; with `now` as well,
        at most `now` of them are compared here and the others are left in
        `budget.pending` (see FingerprintBudget), the reading being returned
        as if none of them matched.
    """
    progress.stage("fp_read")
    crops = []
    for crop in [reading.fingerprint_crop] + list(getattr(reading, "fingerprint_others", [])):
        # two fingerprint lines (with and without a passphrase): the mean of their probabilities also sums to 1
        w, h = crop.size
        cut = round(S.FINGERPRINT_TRIM * h) if trim else 0
        crops += [crop] + ([crop.crop((0, cut, w, h)), crop.crop((0, 0, w, h - cut))] if cut else [])
    inks = []
    for i, c in enumerate(crops):
        progress.stage("fp_read", i + 1, len(crops))
        ink = normalize_word(c)
        if ink is not None:
            inks.append((c, ink))
    if not inks:
        return reading
    readings = []
    for i, (c, ink) in enumerate(inks):
        progress.stage("fp_read", i + 1, len(inks))
        readings.append(fingerprint.FingerprintReading(line_outputs(c, ink, scores=False)[0]))
    check = fingerprint.FingerprintCheck(readings)
    budget = budget or FingerprintBudget()
    line = tuple((c.size, hash(c.tobytes())) for c in crops)
    candidates = [c for c in fingerprint_candidates(pool) if (tuple(c[0]), line) not in budget.compared]
    count = min(len(candidates), budget.left if now is None else min(now, budget.left))
    later = candidates[count:]
    candidates = candidates[:count]
    budget.left -= count
    budget.compared.update((tuple(c[0]), line) for c in candidates)
    pending = PendingCheck(reading, check, later, line)
    progress.expect(len(candidates) * S.FINGERPRINT_COST)
    matched = None
    # the chosen seed first, then the others together (one pass of the networks' outputs for all of them)
    for offset, group in ((0, candidates[:1]), (1, candidates[1:])):
        if matched or not group:
            continue
        i = match_fingerprints(check, group, progress, offset, len(candidates))
        if i is not None:
            matched = group[i]
    if matched is not None:
        check.status = "verified"
        return pending.verified_reading(matched[0], matched[1])
    if now is not None and later and budget.left:
        budget.pending.append(pending)
    check.status = "mismatch"
    reading.mark_fingerprint_mismatch()
    reading.fingerprint = check
    return reading



def resolve_fingerprints(budget: FingerprintBudget, progress: Progress):
    """
        Compares the pending candidates of `budget` (see FingerprintBudget)
        within what is left of it: those of a single check in its order (as
        if compared when it was made), those of several checks the most
        probable first (log-probability of their words). Returns the reading
        verified by the first one that matches, or None.
    """
    entries = [(-log_p, n, j, pending, (seed, words))
               for n, pending in enumerate(budget.pending)
               for j, (seed, words, log_p) in enumerate(pending.candidates)]
    if len(budget.pending) > 1:
        entries.sort(key=lambda e: e[:3])
    chosen = []
    for e in entries:
        key = (tuple(e[4][0]), e[3].line)
        if key not in budget.compared and len(chosen) < budget.left:
            budget.compared.add(key)
            chosen.append(e)
    budget.left -= len(chosen)
    budget.pending = []
    if not chosen:
        return None
    progress.expect(len(chosen) * S.FINGERPRINT_COST)
    first = None
    for pending in dict.fromkeys(e[3] for e in chosen):
        group = [e for e in chosen if e[3] is pending]
        i = match_fingerprints(pending.check, [e[4] for e in group], progress)
        if i is not None and (first is None or chosen.index(group[i]) < chosen.index(first)):
            first = group[i]
    if first is None:
        return None
    pending = first[3]
    pending.check.status = "verified"
    return pending.verified_reading(*first[4])
