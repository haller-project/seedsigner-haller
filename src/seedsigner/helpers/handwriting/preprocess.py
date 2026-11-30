"""
    Word image normalization.

    Turns the crop of one handwritten line (grayscale, any size, possibly with
    ruled or printed lines and bits of the neighboring lines) into the input of
    the word recognizer: an ink map of fixed height, 0 for paper and 255 for ink.

    The same function is used to build the training data, so any change here
    requires retraining the model.
"""
import numpy as np
from PIL import Image

INPUT_HEIGHT = 32
MAX_INPUT_WIDTH = 256

# Lines are reduced to at most this height before processing
WORKING_HEIGHT = 64

# Ruled and printed lines removed by locate_word: horizontal runs from RULE_TEXT_HEIGHTS text heights on, the text
# height taken as the height of the crop divided by RULE_CROP_HEIGHTS (height of the first-reading crop in box
# heights, detector.CROP_VARIANTS). Before (RULE_TEXT_HEIGHTS None): a quarter of the width of the crop, which made the
# threshold depend on the crop rather than on the writing (letter strokes of short crops removed, lines left in long
# ones); 3 chosen on the tuning pages among 2, 2.5, 3, 3.5 and 4
RULE_TEXT_HEIGHTS = 3.0
RULE_CROP_HEIGHTS = 1.6

# box_mean and remove_long_runs computed by the handwriting library (native.hw_box_mean, hw_remove_long_runs: the
# same operations in the same order, bit-identical results); False, or an older library: numpy
NATIVE_PREPROCESS = True
# Grayscale resize by the handwriting library (resize). Separate from NATIVE_PREPROCESS: its Pillow fallback is not
# an exact equivalent (Pillow 13 resizes some sizes in another order), so turning the C ports off to compare them with
# their Python code keeps the library resize.
NATIVE_RESIZE = True


def _library(name: str):
    """
        Function `name` of the handwriting library, or None (NATIVE_PREPROCESS
        off, library not built or older).
    """
    if not NATIVE_PREPROCESS:
        return None
    from . import native
    try:
        return getattr(native.load(), name)
    except (native.LibraryNotBuilt, AttributeError):
        return None




def resize(image: Image.Image, size: tuple[int, int], resample: int) -> Image.Image:
    """
        image.resize(size, resample) for a grayscale image with the BOX or
        BILINEAR filter, computed by the handwriting library as Pillow up to
        12.2 does it (hw_resample_l): Pillow 13 changes the order of the two
        passes for some sizes, hence pixels by one gray level. Pillow itself
        for another mode or filter, without the library, or with
        NATIVE_RESIZE off.
    """
    from . import native
    filters = {Image.BOX: 0, Image.BILINEAR: 1}
    lib = None
    if NATIVE_RESIZE and image.mode == "L" and resample in filters:
        try:
            lib = native.load()
        except native.LibraryNotBuilt:
            lib = None
    run = getattr(lib, "hw_resample_l", None)
    if run is None:
        return image.resize(size, resample)
    (w, h), (ow, oh) = image.size, size
    a = np.ascontiguousarray(np.asarray(image, np.uint8))
    out = np.empty((oh, ow), np.uint8)
    work = np.empty(lib.hw_resample_work_size(w, h, ow, oh, filters[resample]), np.uint8)
    if run(a.ctypes.data, w, h, ow, oh, filters[resample], work.ctypes.data, out.ctypes.data):
        return image.resize(size, resample)
    return Image.fromarray(out)


NUMPY_2 = int(np.__version__.split(".")[0]) >= 2
_percentile_checked = []


def percentile(a: np.ndarray, q) -> np.floating:
    """
        np.percentile(a, q) (method "linear", over every value of `a`), same
        value and type, for a float32 or float64 array and a Python number q:
        the two order statistics come from the handwriting library
        (native.hw_order_pair, a selection instead of numpy's partition), the
        interpolation is numpy's, as numpy computes it: in float64 before
        numpy 2; from numpy 2, with q a Python number, in the type of `a`
        (weak promotion of the interpolation weight). np.percentile itself
        with NATIVE_PREPROCESS off, an older library, a NaN in `a`, or
        another case; checked once against np.percentile.
    """
    run = _library("hw_order_pair")
    if run is None or type(q) not in (int, float) or not 0 <= q <= 100 or a.dtype not in (np.float32, np.float64) \
            or not a.size or (_percentile_checked and not _percentile_checked[0]):
        return np.percentile(a, q)
    if not _percentile_checked:
        _percentile_checked.append(False)
        # six cases, both types, interpolated or not, the largest value (about 0.1 s on a Pi Zero, once per process)
        rng = np.random.default_rng(0)
        tests = [(rng.random(n).astype(t) * 255, v) for n, t, v in
                 ((7, np.float32, 99.5), (100, np.float32, 3), (1, np.float32, 50), (7, np.float64, 90),
                  (100, np.float64, 5), (2, np.float64, 100))]
        ok = all(_native_percentile(run, x, v) is not None and type(np.percentile(x, v)) is type(_native_percentile(run, x, v))
                 and np.percentile(x, v) == _native_percentile(run, x, v) for x, v in tests)
        _percentile_checked[0] = ok
        if not ok:
            return np.percentile(a, q)
    found = _native_percentile(run, a, q)
    return np.percentile(a, q) if found is None else found


def _native_percentile(run, a: np.ndarray, q):
    from .native import address
    x = np.ascontiguousarray(a).ravel()
    n = x.size
    virtual = (n - 1) * np.true_divide(q, 100)          # numpy: get_virtual_index of "linear", float64
    if virtual >= n - 1:
        k, t = n - 1, float(virtual + 1)                 # numpy: previous = next = -1 (the largest), gamma = virtual + 1
    else:
        k = int(np.floor(virtual))
        t = float(virtual - k)
    out = np.empty(2, np.float64)
    work = np.empty(n, x.dtype)
    if run(address(x) if x.flags.writeable else address(x.copy()), int(x.dtype == np.float64), n, k, address(out),
           address(work)):
        return None                                      # NaN: numpy's handling
    if x.dtype == np.float32 and NUMPY_2:
        lo, hi = np.float32(out[0]), np.float32(out[1])
        diff = hi - lo
        return hi - diff * np.float32(1 - t) if t >= 0.5 else lo + diff * np.float32(t)
    if x.dtype == np.float32:
        diff = float(np.float32(out[1]) - np.float32(out[0]))
    else:
        diff = out[1] - out[0]
    lo, hi = float(out[0]), float(out[1])
    return np.float64(hi - diff * (1 - t) if t >= 0.5 else lo + diff * t)


def box_mean(a: np.ndarray, radius: int) -> np.ndarray:
    """
        Mean over a (2r+1) x (2r+1) window, edges replicated (integral image).
    """
    run = _library("hw_box_mean") if a.dtype == np.float32 and a.ndim == 2 and a.size else None
    if run is not None:
        from .native import address
        a = np.ascontiguousarray(a)
        work = np.empty((a.shape[0] + 2 * radius + 2) * (a.shape[1] + 2 * radius + 2), np.float64)
        out = np.empty(a.shape, np.float32)
        run(address(a) if a.flags.writeable else address(a.copy()), a.shape[0], a.shape[1], int(radius),
            address(work), address(out))
        return out
    k = 2 * radius + 1
    p = np.pad(a, radius + 1, mode="edge").astype(np.float64)
    s = p.cumsum(0).cumsum(1)
    total = s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]
    return (total / (k * k))[:a.shape[0], :a.shape[1]].astype(np.float32)



def remove_long_runs(mask: np.ndarray, min_length: int) -> np.ndarray:
    """
        Removes horizontal runs of ink longer than `min_length`: ruled lines and
        printed lines, even slightly tilted (each row then holds a long piece).
        Letter strokes are much shorter.
    """
    run = _library("hw_remove_long_runs") if mask.dtype == np.bool_ and mask.ndim == 2 and mask.size \
        and isinstance(min_length, (int, np.integer)) else None
    if run is not None:
        from .native import address
        m = np.ascontiguousarray(mask).view(np.uint8)
        if not m.flags.writeable:
            m = m.copy()
        out = np.empty(mask.shape, np.uint8)
        run(address(m), mask.shape[0], mask.shape[1], int(min_length), address(out))
        return out.view(np.bool_)
    starts = mask.copy()
    starts[:, 1:] &= ~mask[:, :-1]
    run_ids = np.cumsum(starts.ravel()).reshape(mask.shape) * mask
    lengths = np.bincount(run_ids.ravel())
    lengths[0] = 0
    return mask & ~(lengths >= min_length)[run_ids]



def text_rows(mask: np.ndarray) -> tuple[int, int] | None:
    """
        Rows of the main line of text: the heaviest block of consecutive inked
        rows, extended while ink continues (ascenders, descenders). Pieces of the
        neighboring lines above and below are left out.
    """
    profile = mask.sum(1)
    if profile.max() == 0:
        return None
    active = np.append(profile > max(2, 0.08 * profile.max()), False)
    blocks, start = [], None
    for y, on in enumerate(active):
        if on and start is None:
            start = y
        elif not on and start is not None:
            if blocks and start - blocks[-1][1] <= 2:
                blocks[-1][1] = y
            else:
                blocks.append([start, y])
            start = None
    if not blocks:
        return None
    y0, y1 = max(blocks, key=lambda b: profile[b[0]:b[1]].sum())
    while y0 > 0 and profile[y0 - 1] > 0:
        y0 -= 1
    while y1 < len(profile) and profile[y1] > 0:
        y1 += 1
    return y0, y1



def word_columns(mask: np.ndarray, height: int) -> np.ndarray | None:
    """
        Inked columns of the word: groups of columns separated by gaps wider than
        the line height; groups holding less than 3% of the ink (stray marks,
        remains of a printed line) are dropped. None if no group is left (only
        scattered specks) or if the mask holds no ink at all.
    """
    ink_per_column = mask.sum(0)
    columns = np.nonzero(ink_per_column)[0]
    if columns.size == 0:
        return None
    groups = np.split(columns, np.nonzero(np.diff(columns) > height)[0] + 1)
    total = ink_per_column.sum()
    kept = [g for g in groups if ink_per_column[g].sum() >= 0.03 * total]
    return np.concatenate(kept) if kept else None



def normalize_word(line: Image.Image) -> np.ndarray | None:
    """
        Returns the ink map (uint8, INPUT_HEIGHT x width, width <= MAX_INPUT_WIDTH)
        of the word written on `line`, or None if no ink is found.
    """
    found = locate_word(line)
    return None if found is None else found[0]



def locate_word(line: Image.Image) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """
        normalize_word, also returning the box (left, top, right, bottom) of the
        word in `line` coordinates.
    """
    line = line.convert("L")
    factor = 1
    if line.height > WORKING_HEIGHT:
        factor = -(-line.height // WORKING_HEIGHT)
        line = line.reduce(factor)
    a = np.asarray(line, np.float32)

    # Ink relative to the local paper brightness: insensitive to uneven lighting
    background = box_mean(a, max(4, line.height // 4))
    ink = np.clip((background - a) / np.maximum(0.5 * background, 1), 0, 1)

    # Ink pixels: threshold adapted to the contrast of the darkest strokes, so
    # that faint pencil and dark marker are both kept
    strongest = percentile(ink, 99.5)
    if strongest < 0.08:
        return None
    threshold = max(0.06, 0.35 * strongest)
    mask = ink > threshold

    # Ruled and printed lines, found on a more permissive mask where even a
    # faint line stays continuous, then removed with one pixel of margin
    faint = ink > 0.5 * threshold
    rule = line.width // 4 if RULE_TEXT_HEIGHTS is None else int(RULE_TEXT_HEIGHTS * line.height / RULE_CROP_HEIGHTS)
    long_runs = faint & ~remove_long_runs(faint, max(24, rule))
    long_runs[1:] |= long_runs[:-1]
    long_runs[:-1] |= long_runs[1:]
    mask &= ~long_runs

    rows = text_rows(mask)
    if rows is None:
        return None
    y0, y1 = rows
    height = y1 - y0
    columns = word_columns(mask[y0:y1], height)
    if columns is None:
        return None
    margin_y, margin_x = int(0.15 * height), int(0.2 * height)
    y0, y1 = max(0, y0 - margin_y), min(a.shape[0], y1 + margin_y + 1)
    x0, x1 = max(0, columns[0] - margin_x), min(a.shape[1], columns[-1] + margin_x + 1)

    word = (ink * mask)[y0:y1, x0:x1]
    width = int(round(word.shape[1] * INPUT_HEIGHT / word.shape[0]))
    width = min(max(width, 8), MAX_INPUT_WIDTH)
    resized = resize(Image.fromarray((word * 255).astype(np.uint8)), (width, INPUT_HEIGHT), Image.BILINEAR)
    return np.asarray(resized), (x0 * factor, y0 * factor, x1 * factor, y1 * factor)



def unread_ink(line: Image.Image, share: float = 0.14) -> float:
    """
        Width, in heights of the text, of the faint ink of `line` left out of
        the word that normalize_word gives to the recognizer: strokes on the
        rows of the word, beyond its first or last column, lighter than its
        threshold but darker than `share` of the darkest strokes once averaged
        over 3 x 3 pixels (faded or broken letters). 0.0 if there is none or no
        word is found.
    """
    line = line.convert("L")
    factor = 1
    if line.height > WORKING_HEIGHT:
        factor = -(-line.height // WORKING_HEIGHT)
        line = line.reduce(factor)
    a = np.asarray(line, np.float32)
    background = box_mean(a, max(4, line.height // 4))
    ink = np.clip((background - a) / np.maximum(0.5 * background, 1), 0, 1)
    strongest = percentile(ink, 99.5)
    if strongest < 0.08:
        return 0.0
    threshold = max(0.06, 0.35 * strongest)
    faint_threshold = max(0.03, share * strongest)
    faint = (box_mean(ink, 1) > faint_threshold) & (ink > 0.7 * faint_threshold)
    lines = faint | (ink > 0.5 * threshold)
    long_runs = lines & ~remove_long_runs(lines, max(24, line.width // 4))
    long_runs[1:] |= long_runs[:-1]
    long_runs[:-1] |= long_runs[1:]
    mask = (ink > threshold) & ~long_runs
    faint &= ~long_runs
    rows = text_rows(mask)
    if rows is None:
        return 0.0
    y0, y1 = rows
    height = y1 - y0
    columns = word_columns(mask[y0:y1], height)
    pale = word_columns(faint[y0:y1], height)
    if columns is None or pale is None:
        return 0.0
    return max(0, columns[0] - pale[0], pale[-1] - columns[-1]) / max(height, 1)
