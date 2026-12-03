"""
    Context of the reading in C (native/hw_read.h): the reader, the decoder
    and the settings given to the handwriting library, and the memory of the
    reading of a photo (outputs of the networks kept once per crop, emptied
    by reading.clear_caches). One reading at a time, as the engine.
"""
from __future__ import annotations

import ctypes
import os

import numpy as np
from PIL import Image

from . import native
from .boxes import gray
from .native import hw_settings

MEMORY = 16 << 20     # memo of the crops of one photo (emptied if exhausted: a cache), as MEMO_BYTES of haller.c
SEARCH = 24 << 20     # objects of the reading of one photo (boxes, detections, layouts), plus SEARCH_PER_PIXEL bytes
SEARCH_PER_PIXEL = 4  # per pixel of the photo (copy of its region, reductions read by the ink)
SCRATCH = 12 << 20 # work of one call (networks, decoder, lattices); the Haller-2 detector takes 9.6 MB, a narrower detector 6.5 MB

_context = []
_on_network = [None]



@ctypes.CFUNCTYPE(None, ctypes.c_void_p)
def _network_called(_):
    if _on_network[0] is not None:
        _on_network[0]()



class Context:
    def __init__(self):
        from .decoder import Decoder
        from .engine import load_engine
        from .preprocess import INPUT_HEIGHT, MAX_INPUT_WIDTH, NUMPY_2, RULE_CROP_HEIGHTS, RULE_TEXT_HEIGHTS, \
            WORKING_HEIGHT
        lib = native.load()
        for name, struct in (("hw_engine_sizeof", native.Engine), ("hw_settings_sizeof", hw_settings.Settings),
                             ("hw_line_memo_sizeof", native.LineMemo)):
            if getattr(lib, name)() != ctypes.sizeof(struct):
                raise RuntimeError(f"{struct.__name__} does not match the library ({name})")
        from .detector import height_factor, load_detector
        network, decoder = load_engine()
        assert isinstance(decoder, Decoder)
        _, self.detector, _, ch = load_detector()
        channels = [getattr(ch, name) for name in ("word", "number", "card", "height", "card_kernel", "link",
                                                   "fingerprint", "code", "other_text")]
        self.lib = lib
        self.abbreviable = np.ascontiguousarray(decoder.abbreviable, np.int32)
        self.engine = native.Engine(
            ctypes.addressof(network.network), network.classes, ctypes.addressof(decoder.trie), len(decoder.words),
            self.abbreviable.ctypes.data, len(self.abbreviable), decoder.beam,
            native.WordSettings(int(NUMPY_2), INPUT_HEIGHT, MAX_INPUT_WIDTH, WORKING_HEIGHT, RULE_TEXT_HEIGHTS,
                                RULE_CROP_HEIGHTS),
            ctypes.addressof(self.detector), (ctypes.c_int * 9)(*[-1 if c is None else c for c in channels]),
            height_factor())
        self.settings = hw_settings.fill()
        self.ctx = ctypes.create_string_buffer(lib.hw_ctx_sizeof())
        self.memory = np.empty(MEMORY, np.uint8)
        self.search = np.empty(SEARCH, np.uint8)
        self.scratch = np.empty(SCRATCH, np.uint8)
        if lib.hw_ctx_init(self.ctx, ctypes.byref(self.settings), ctypes.byref(self.engine), self.memory.ctypes.data,
                           MEMORY, self.search.ctypes.data, SEARCH, self.scratch.ctypes.data, SCRATCH):
            raise RuntimeError("hw_ctx_init failed")
        self.callbacks(None, None)


    def callbacks(self, step, stage):
        """ Callbacks of the context (hw_ctx_callbacks): step and stage (or None), on_network always. """
        self.lib.hw_ctx_callbacks(self.ctx, step, stage, ctypes.cast(_network_called, ctypes.c_void_p).value, None)


    def refresh(self):
        """ The settings read again from their modules (a bench may set them between two readings). """
        hw_settings.fill(self.settings)



def context() -> Context:
    """ The context of the reading in C, made once; its settings read again at every call. """
    if not _context:
        _context.append(Context())
    c = _context[0]
    c.refresh()
    return c



def clear():
    """ Empties the memory of the reading (reading.clear_caches). """
    if _context:
        _context[0].lib.hw_ctx_clear(_context[0].ctx)



def _pixels(crop: Image.Image) -> np.ndarray:
    return gray(crop)



def line_outputs(crop: Image.Image, scores: bool = True) -> tuple[np.ndarray, np.ndarray | None] | None:
    """
        (outputs of the reader, scores of the words or None) on `crop`, kept
        once per crop by the library; None if no ink is found on it.
    """
    c = context()
    a = _pixels(crop)
    memo = ctypes.POINTER(native.LineMemo)()
    found = c.lib.hw_line_outputs(c.ctx, a.ctypes.data, a.shape[1], a.shape[0], int(bool(scores)), ctypes.byref(memo))
    if found < 0:
        raise RuntimeError("hw_line_outputs failed")
    if not found:
        return None
    m = memo.contents
    lp = np.ctypeslib.as_array(ctypes.cast(m.log_probs, ctypes.POINTER(ctypes.c_float)),
                               (c.engine.classes, m.frames)).copy()
    sc = np.ctypeslib.as_array(ctypes.cast(m.scores, ctypes.POINTER(ctypes.c_float)), (c.engine.words,)).copy() \
        if scores else None
    return lp, sc



def line_llr(crop: Image.Image, on_network=None) -> float | None:
    """ line_roles.line_llr by the library (hw_line_llr). """
    c = context()
    a = _pixels(crop)
    llr = ctypes.c_double()
    _on_network[0] = on_network
    try:
        found = c.lib.hw_line_llr(c.ctx, a.ctypes.data, a.shape[1], a.shape[0], ctypes.byref(llr))
    finally:
        _on_network[0] = None
    if found < 0:
        raise RuntimeError("hw_line_llr failed")
    return llr.value if found else None



def read_code_line(crop: Image.Image):
    """ code_lines.read_code_line by the library (hw_read_code_line): (CodeReading or None, llr). """
    from . import checkcode
    c = context()
    a = _pixels(crop)
    llr, ll = ctypes.c_double(), ctypes.c_double()
    letters = np.empty((checkcode.LENGTH, 16), np.float64)
    found = c.lib.hw_read_code_line(c.ctx, a.ctypes.data, a.shape[1], a.shape[0], ctypes.byref(llr), ctypes.byref(ll),
                                    letters.ctypes.data)
    if found < 0:
        raise RuntimeError("hw_read_code_line failed")
    if not found:
        return None, llr.value
    reading = checkcode.CodeReading.__new__(checkcode.CodeReading)
    reading.log_probs = line_outputs(crop, scores=False)[0]
    reading.log_likelihood, reading.letters = ll.value, letters
    reading.text = "".join(checkcode.ALPHABET[i] for i in letters.argmax(1))
    return reading, llr.value



def set_photo(gray: Image.Image):
    """ Starts the reading of a photo in C (hw_ctx_photo): its pixels are kept with the context. """
    c = context()
    a = np.ascontiguousarray(np.asarray(gray, np.uint8))
    need = SEARCH + SEARCH_PER_PIXEL * a.size
    if c.search.nbytes < need:
        c.search = np.empty(need, np.uint8)
        c.lib.hw_ctx_search_memory(c.ctx, c.search.ctypes.data, need)
    c.photo = a
    random32 = os.urandom(32)   # randomization of the context of libsecp256k1 (hw_bip32_fingerprint)
    c.lib.hw_ctx_random(c.ctx, random32)
    if c.lib.hw_ctx_photo(c.ctx, a.ctypes.data, a.shape[1], a.shape[0]):
        raise RuntimeError("hw_ctx_photo failed")



def test_detection(gray: Image.Image) -> np.ndarray:
    """ Tests: the detection of the photo by the library (hw_test_detection), as doubles. """
    c = context()
    set_photo(gray)
    out = np.empty(1 << 20, np.float64)
    n = c.lib.hw_test_detection(c.ctx, out.ctypes.data, len(out))
    if n < 0:
        raise RuntimeError("hw_test_detection failed")
    return out[:n].copy()



# ---------------------------------------------------------------- search of the words in C (hw_words.c)

_photo = [None]   # the gray photo whose detection the context holds (read_seed clears it with the caches)


@ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_double)
def _step_called(_, cost):
    if _progress[0] is not None:
        _progress[0](cost)


@ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int)
def _stage_called(_, name, done, total):
    from . import page
    if _progress[0] is not None:
        page.stage(_progress[0], name.decode(), None if done < 0 else done, None if total < 0 else total)


_progress = [None]


def forget_photo():
    """ The photo of the context is dropped (reading.clear_caches): the next search detects again. """
    _photo[0] = None


def _image(a: np.ndarray) -> Image.Image:
    """ A crop of the library as an image keeping its array for boxes.gray (as boxes.rectified_crop does). """
    a = a.copy()
    a.flags.writeable = False
    image = Image.fromarray(a)
    image.hw_gray = a
    return image


def find_words(image: Image.Image, step, fingerprint, crossed: bool, merged: bool):
    """
        search.find_words by the library (hw_find_export) for a detector of
        reassigned channels: the WordLayout, or WordsNotFound raised. The
        judge of the reading is the library's own; `fingerprint` only says
        what it may do (None: no fingerprint search; a plain function: strict
        thresholds; handwriting.Judge: also the loose margin and the code).
    """
    from . import page
    c = context()
    if _photo[0] is not image:
        set_photo(image)
        _photo[0] = image
    judge = 0
    if fingerprint is not None:
        judge = 1 | (2 if getattr(fingerprint, "margin", None) is not None else 0) \
            | (4 if getattr(fingerprint, "code", None) is not None else 0)
    _progress[0] = step
    out = np.empty(1 << 18, np.float64)
    pix = np.empty(1 << 23, np.uint8)
    callbacks = (ctypes.cast(_step_called, ctypes.c_void_p).value, ctypes.cast(_stage_called, ctypes.c_void_p).value)
    c.callbacks(*callbacks)
    try:
        n = c.lib.hw_find_export(c.ctx, int(crossed), int(merged), judge, out.ctypes.data, len(out), pix.ctypes.data,
                                 pix.nbytes)
    finally:
        c.callbacks(None, None)
        _progress[0] = None
    if n < 0 or out[0] < 0:
        if n > 0 and out[0] == -2:
            raise np.linalg.LinAlgError("Singular matrix")
        line = ctypes.c_int()
        where = c.lib.hw_test_failure(ctypes.byref(line), 1).decode()
        raise RuntimeError(f"hw_find_export failed ({where}:{line.value})")
    v = out[:n].tolist()
    at = [1]

    def take(k=1):
        r = v[at[0]:at[0] + k]
        at[0] += k
        return r

    def one():
        return take()[0]

    def crop():
        w, h, o = (int(x) for x in take(3))
        return None if w < 0 else _image(pix[o:o + w * h].reshape(h, w))

    if v[0] == 0:
        at_edge, line_count, card, small = (int(x) for x in take(4))
        message = "".join(chr(int(x)) for x in v[at[0]:])
        raise page.WordsNotFound(message, at_edge=bool(at_edge), line_count=line_count, card=bool(card),
                                 small=bool(small))
    kind, count, variants, orders_found, norders = (int(x) for x in take(5))
    orders = [[int(x) for x in take(count)] for _ in range(norders)]
    flat = take(8 * variants * count)
    quads = [[[(flat[((vv * count + k) * 8) + 2 * j], flat[((vv * count + k) * 8) + 2 * j + 1]) for j in range(4)]
              for k in range(count)] for vv in range(variants)]
    fill = int(one())
    complete = bool(one())
    doubtful = {k for k, x in enumerate(take(count)) if x}
    fp, fp_other = crop(), crop()
    hypothesis, optional, single, has_not_found, nf_edge, nf_count = (int(x) for x in take(6))
    lengths = take(count)
    left = int(one())
    left_out = [take(5) for _ in range(left)]
    numbers_linked, numbers_read, anchored, incoherent, checked = (int(x) for x in take(5))
    cut_after = ["across" if x == 0 else "below" for x in take(int(one()))]
    cut_gaps = [round(g, 2) for g in take(int(one()))]
    merged_out, cards_held = (int(x) for x in take(2))
    codes, code_outlines = [], []
    for _ in range(int(one())):
        q = take(8)
        code_outlines.append([(q[2 * j], q[2 * j + 1]) for j in range(4)])
        codes.append(crop())
    codes_more = [crop() for _ in range(int(one()))]
    from .boxes import rectified_crop

    def crop_of(k, variant):
        return rectified_crop(image, quads[variant][k], fill)

    out_layout = page.WordLayout(("list", "card12", "card24")[kind], count, orders, variants, crop_of,
                                 lambda k: quads[0][k], complete=complete)
    out_layout.doubtful = doubtful
    out_layout.fingerprint = fp
    out_layout.fingerprint_others = [fp_other] if fp_other is not None else []
    out_layout.fingerprint_hypothesis = bool(hypothesis)
    out_layout.fingerprint_optional = bool(optional)
    out_layout.fingerprint_single = bool(single)
    out_layout.extra_lines = False
    out_layout.extra_lines_removed = 0
    out_layout.extra_lines_strong = False
    out_layout.not_found = page.WordsNotFound(f"{nf_count} lines found", at_edge=bool(nf_edge), line_count=nf_count) \
        if has_not_found else None
    out_layout.lengths = lengths
    out_layout.extra_words = [page.LeftOutWord(s, length, bool(other)) for s, length, other, _, _ in left_out]
    out_layout.left_out_centers = [(x, y) for _, _, _, x, y in left_out]
    out_layout.orders_found = orders_found
    out_layout.numbers_linked = numbers_linked
    out_layout.numbers_read = numbers_read
    out_layout.anchored = bool(anchored)
    out_layout.numbers_incoherent = bool(incoherent)
    out_layout.cut_after, out_layout.cut_gaps = cut_after, cut_gaps
    out_layout.numbers_checked = checked
    out_layout.merged = bool(merged_out)
    out_layout.code_outlines = code_outlines
    out_layout.codes = codes
    out_layout.codes_more = codes_more
    out_layout.cards_held = bool(cards_held)
    return out_layout



# ---------------------------------------------------------------- read_seed in C (hw_seed.c)

def read_seed(gray: Image.Image, progress) -> "SeedReading":
    """
        handwriting.read_seed by the library (hw_seed_export) for a detector of reassigned channels: the SeedReading
        of the package built from the reading in C, or WordsNotFound raised. `progress`: the Progress of the reading
        (display only).
    """
    from . import checkcode, fingerprint, page
    from .checksum import WORDS
    from .reading import SeedReading, WordReading
    c = context()
    set_photo(gray)
    _photo[0] = gray

    @ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_double)
    def expect(_, remaining):
        progress.expect(remaining)

    _progress[0] = progress
    c.callbacks(ctypes.cast(_step_called, ctypes.c_void_p).value, ctypes.cast(_stage_called, ctypes.c_void_p).value)
    c.lib.hw_ctx_expect(c.ctx, ctypes.cast(expect, ctypes.c_void_p).value)
    out = np.empty(1 << 18, np.float64)
    pix = np.empty(1 << 24, np.uint8)
    try:
        n = c.lib.hw_seed_export(c.ctx, out.ctypes.data, len(out), pix.ctypes.data, pix.nbytes)
    finally:
        c.callbacks(None, None)
        c.lib.hw_ctx_expect(c.ctx, None)
        _progress[0] = None
    if n < 0 or out[0] < 0:
        line = ctypes.c_int()
        where = c.lib.hw_test_failure(ctypes.byref(line), 1).decode()
        raise RuntimeError(f"hw_seed_export failed ({where}:{line.value})")
    v = out[:n].tolist()
    at = [1]

    def take(k=1):
        r = v[at[0]:at[0] + k]
        at[0] += k
        return r

    def one():
        return take()[0]

    def crop():
        w, h, o = (int(x) for x in take(3))
        return None if w < 0 else _image(pix[o:o + w * h].reshape(h, w))

    if v[0] == 0:
        at_edge, line_count, card, small = (int(x) for x in take(4))
        raise page.WordsNotFound("".join(chr(int(x)) for x in v[at[0]:]), at_edge=bool(at_edge),
                                 line_count=line_count, card=bool(card), small=bool(small))
    kind, count = ("list", "card12", "card24")[int(one())], int(one())
    min_seed_probability, complete = one(), bool(one())
    order = [int(x) for x in take(count)]
    words, doubtful = [], set()
    for p in range(count):
        m = int(one())
        cand = [(WORDS[int(take()[0])], take()[0]) for _ in range(m)]
        abbreviated = frozenset(WORDS[int(x)] for x in take(int(one())))
        fit, doubt = one(), bool(one())
        words.append(WordReading(crop(), cand, abbreviated, fit))
        if doubt:
            doubtful.add(p)
    reading = SeedReading(kind, words, min_seed_probability, complete)
    reading.doubtful = doubtful
    verified, disputed, numbered, ambiguous, incoherent = (bool(x) for x in take(5))
    reading.verified, reading.disputed, reading.numbered = verified, disputed, numbered
    reading.ambiguous_order, reading.numbers_incoherent = ambiguous, incoherent
    fp_crop, fp_other = crop(), crop()
    reading.fingerprint_crop = fp_crop
    reading.fingerprint_others = [fp_other] if fp_other is not None else []
    status = int(one())
    if status >= 0:
        check = fingerprint.FingerprintCheck.__new__(fingerprint.FingerprintCheck)
        check.readings = []
        check.text = "".join(chr(int(x)) for x in take(8))
        matched = "".join(chr(int(x)) for x in take(8))
        check.checked, check.rank, check.match_probability = int(one()), int(one()), one()
        check.digits = np.array(take(8 * 16), np.float64).reshape(8, 16)
        check.status = {0: None, 1: "verified", 2: "mismatch"}[status]
        check.matched = matched if status == 1 else None
        check.rank = check.rank if status == 1 else None
        reading.fingerprint = check
    status = int(one())
    if status >= 0:
        text = "".join(chr(int(x)) for x in take(7))
        llr, probability = one(), one()
        checked = [WORDS[int(x)] for x in take(int(one()))]
        has_suggestion, npositions = int(one()), int(one())
        suggestion = None
        if has_suggestion:
            fixed = [WORDS[int(x)] for x in take(count)]
            suggestion = (fixed, [int(x) for x in take(npositions)])
        letters = np.array(take(6 * 16), np.float64).reshape(6, 16)
        code_crop = crop()
        code_reading = checkcode.CodeReading.__new__(checkcode.CodeReading)
        found = line_outputs(code_crop, scores=False)
        code_reading.log_probs = found[0] if found is not None else None
        code_reading.log_likelihood = None
        code_reading.letters, code_reading.text = letters, "".join(text.split())
        cc = checkcode.CodeCheck.__new__(checkcode.CodeCheck)
        cc.reading, cc.crop, cc.letters, cc.text = code_reading, code_crop, letters, text
        cc.status = {1: "match", 2: "mismatch"}.get(status)
        cc.match_probability, cc.checked, cc.suggestion, cc.corrected = probability, checked, suggestion, False
        cc.llr = llr
        reading.check_code = cc
        # (the log-likelihood of the line read as a code, for CodeReading.probabilities)
        ll, letters2 = fingerprint.digit_posteriors(code_reading.log_probs, prefixes=checkcode.CODE_PREFIXES,
                                                    length=checkcode.LENGTH, classes=checkcode.CODE_CLASSES) \
            if code_reading.log_probs is not None else (float("-inf"), letters)
        code_reading.log_likelihood = ll
    lcount, variants, norders = (int(x) for x in take(3))
    orders = [[int(x) for x in take(lcount)] for _ in range(norders)]
    flat = take(8 * lcount)
    quads = [[(flat[8 * k + 2 * j], flat[8 * k + 2 * j + 1]) for j in range(4)] for k in range(lcount)]
    fill = int(one())
    linked, numbers_read, anchored, incoherent_l, checked_n, orders_found, merged, cards_held, hypothesis, optional, \
        single = (int(x) for x in take(11))
    cut_after = ["across" if x == 0 else "below" for x in take(int(one()))]
    cut_gaps = [round(g, 2) for g in take(int(one()))]
    left = [take(5) for _ in range(int(one()))]
    from .boxes import rectified_crop
    layout = page.WordLayout(kind, lcount, orders, variants, lambda k, variant=0: rectified_crop(gray, quads[k], fill),
                             lambda k: quads[k], complete=complete)
    layout.numbers_linked, layout.numbers_read, layout.anchored = linked, numbers_read, bool(anchored)
    layout.numbers_incoherent, layout.numbers_checked, layout.orders_found = bool(incoherent_l), checked_n, orders_found
    layout.merged, layout.cards_held = bool(merged), bool(cards_held)
    layout.fingerprint_hypothesis, layout.fingerprint_optional, layout.fingerprint_single = \
        bool(hypothesis), bool(optional), bool(single)
    layout.cut_after, layout.cut_gaps = cut_after, cut_gaps
    layout.extra_words = [page.LeftOutWord(s, length, bool(other)) for s, length, other, _, _ in left]
    layout.left_out_centers = [(x, y) for _, _, _, x, y in left]
    reading.layout, reading.order = layout, order
    reading.changed()
    return reading
