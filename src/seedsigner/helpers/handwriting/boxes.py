"""
    Geometry of the boxes found by the detector: word, number and line boxes
    in output pixels of the detector, along and across the text direction;
    crops of the photo under them.
"""
from __future__ import annotations

import ctypes
import math
import weakref

import numpy as np
from PIL import Image, ImageDraw

from . import native
from . import settings as S
from .preprocess import NUMPY_2   # numpy 1 and 2 do not reduce long arrays in the same order (hw_sum_np_v)

Point = tuple  # (x, y) in output pixels or photo pixels
Margins = tuple  # (horizontal, top, bottom), in box heights



_box_work = [np.empty(0, np.float64)]
_box_out = np.empty(5, np.float64)


def _map(a: np.ndarray) -> np.ndarray:
    """ A map of the detector as C-contiguous float32 or float64 (other types: float64, as numpy computes them). """
    if a.dtype != np.float32:
        a = a.astype(np.float64, copy=False)
    return np.ascontiguousarray(a)



class Box:
    """
        Word or number box in output pixels, in the text direction (ux, uy):
        extent [a0, a1] along it, center c across it, height h, mean
        probability `score` of its kernel, `pixels` of its kernel. `ink`:
        length of the writing found in an anchored slot before the slot was
        widened (numbers.anchored_slots), None otherwise.
    """
    ink: float | None = None
    cover: dict = {}   # share of the kernel under the other channels of a reassigned detector (detector.Detection)

    def __init__(self, pixels: np.ndarray, probability: np.ndarray, height: np.ndarray, angle: float):
        """
            Box of the kernel `pixels` ((y, x) pairs) of the maps `probability`
            and `height` (float32 or float64), in the direction `angle`, by the
            handwriting library (native/harness.c, hw_box_init): h = median
            height under the kernel times HEIGHT_SCALE (at least 1), extent
            along the text of the pixel centers widened by half a pixel and a
            quarter height, c = mean position across, score = mean probability.
        """
        self.ux, self.uy = math.cos(angle), math.sin(angle)
        p = np.ascontiguousarray(pixels, np.int64)
        prob, hm = _map(probability), _map(height)
        if p.ndim != 2 or p.shape[1] != 2 or prob.shape != hm.shape:
            raise ValueError(f"Box of pixels {p.shape} on maps {prob.shape} and {hm.shape}")
        lib = native.load()
        n = len(p)
        size = lib.hw_box_work_size(n)
        if len(_box_work[0]) < size:
            _box_work[0] = np.empty(-(-size // 8), np.float64)
        out = _box_out
        if lib.hw_box_init(p.ctypes.data, n, prob.ctypes.data, prob.dtype == np.float64, hm.ctypes.data,
                           hm.dtype == np.float64, prob.shape[0], prob.shape[1], self.ux, self.uy, S.HEIGHT_SCALE,
                           NUMPY_2, _box_work[0].ctypes.data, _box_work[0].nbytes, out.ctypes.data):
            raise ValueError(f"Box of {n} pixels outside maps of {prob.shape}")
        self.h, self.a0, self.a1, self.c, self.score = out.tolist()
        self.pixels = n


    @property
    def middle(self) -> float:
        return (self.a0 + self.a1) / 2


    @property
    def start(self) -> Point:
        """ Output pixel at the start of the box, on its center line. """
        return self.point(self.a0, self.c)


    @property
    def center(self) -> Point:
        """ Output pixel at the center of the box. """
        return self.point(self.middle, self.c)


    def point(self, a: float, b: float) -> Point:
        """ Output pixel at a along the text and b across it. """
        return a * self.ux - b * self.uy, a * self.uy + b * self.ux


    def quad(self, margins: Margins = (0.0, 0.5, 0.5)) -> list[Point]:
        """
            Corners, clockwise from the top left, with margins in box heights
            (horizontal, top, bottom).
        """
        mx, mt, mb = (m * self.h for m in margins)
        a0, a1, b0, b1 = self.a0 - mx, self.a1 + mx, self.c - mt, self.c + mb
        return [self.point(a, b) for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))]


    def merge(self, other: Box):
        """ Extends this box to `other` (in place); `other` is unchanged. """
        self.a0, self.a1 = min(self.a0, other.a0), max(self.a1, other.a1)
        n = self.pixels + other.pixels
        self.c = (self.c * self.pixels + other.c * other.pixels) / n
        self.h = max(self.h, other.h)
        self.pixels = n


    def copy(self) -> Box:
        """ Copy of the box (merges change boxes in place), as a plain Box. """
        c = Box.__new__(Box)
        c.__dict__.update(self.__dict__)
        return c


    def part(self, a0: float, a1: float) -> Box:
        """ Copy cut to [a0, a1] along the text, its kernel pixels in proportion. """
        piece = self.copy()
        piece.a0, piece.a1 = a0, a1
        piece.pixels = max(1, int(round(self.pixels * (a1 - a0) / (self.a1 - self.a0))))
        return piece



class SlantedBox(Box):
    """
        Box whose center line has a slope `k` (across per along, output pixels)
        about its middle (fingerprint_lines.fit): quad() follows the slope.
    """
    @classmethod
    def of(cls, box: Box, a0: float, a1: float, c: float, k: float) -> SlantedBox:
        fitted = cls.__new__(cls)
        fitted.__dict__.update(box.__dict__)
        fitted.a0, fitted.a1, fitted.k, fitted.c = a0, a1, k, c
        return fitted


    def quad(self, margins: Margins = (0.0, 0.5, 0.5)) -> list[Point]:
        mx, mt, mb = (m * self.h for m in margins)
        a0, a1 = self.a0 - mx, self.a1 + mx
        c0, c1 = self.c + self.k * (a0 - self.middle), self.c + self.k * (a1 - self.middle)
        return [self.point(a0, c0 - mt), self.point(a1, c1 - mt), self.point(a1, c1 + mb), self.point(a0, c0 + mb)]



def copies(boxes: list[Box]) -> list[Box]:
    return [b.copy() for b in boxes]


def median_height(boxes: list[Box]) -> float:
    """ np.median of the heights of the boxes (NaN for none), by the handwriting library (hw_median). """
    h = np.array([b.h for b in boxes], np.float64)
    work = np.empty(2 * len(h) + 1, np.float64)
    return float(native.load().hw_median(h.ctypes.data, len(h), work.ctypes.data))


def merged_line(row: list[Box]) -> Box:
    """ One line covering the boxes of `row` (merged in their order). """
    line = row[0].copy()
    for b in row[1:]:
        line.merge(b)
    return line



def touches_frame(quad: list[Point], size: tuple[int, int], margin: float = 2) -> bool:
    q = np.array(quad)
    return bool(q[:, 0].min() < margin or q[:, 1].min() < margin or q[:, 0].max() > size[0] - margin
                or q[:, 1].max() > size[1] - margin)



def covers(line: Box, point: Point, margin: float = 0.2, across: float = 0.6) -> bool:
    """
        True if the output pixel `point` lies on the box `line`, widened by
        `margin` heights along the text, within `across` heights of its center
        line.
    """
    x, y = point
    a, b = x * line.ux + y * line.uy, -x * line.uy + y * line.ux
    return line.a0 - margin * line.h <= a <= line.a1 + margin * line.h and abs(b - line.c) <= across * line.h


def covered(lines: list[Box], box: Box) -> bool:
    """ True if the center of `box` lies on one of `lines` (covers). """
    return any(covers(line, box.center) for line in lines)



def stacked(a: Box, b: Box) -> bool:
    """
        Two boxes overlapping along the text by more than a third of the
        shorter one: words of two lines, not two pieces of a word.
    """
    return min(a.a1, b.a1) - max(a.a0, b.a0) > 0.33 * min(a.a1 - a.a0, b.a1 - b.a0)



def row_bounds(b: Box, others: list[Box], following: float = math.inf) -> tuple[float, float]:
    """
        (before, after) along the text: ends of the nearest boxes of `others`
        on the row of line `b`, before and after it, and `following` (start of
        the next column) less half a height.
    """
    # any box reaching the height of the line stops it (the words of a slanted line next to it)
    row = [o for o in others if o is not b and abs(o.c - b.c) < 0.5 * (o.h + b.h)
           and (o.a1 <= b.a0 + 0.5 * b.h or o.a0 >= b.a1 - 0.5 * b.h)]
    before = max([o.a1 for o in row if o.middle < b.a0] + [-math.inf])
    after = min([o.a0 for o in row if o.middle > b.a1] + [following - 0.5 * b.h])
    return before, after



def column_at_edge(lines: list[Box], size: tuple[int, int]) -> bool:
    """
        The first or last line of a column is closer than EDGE_LINES line
        spacings to the frame (output pixels of `size`), across the text.
    """
    if len(lines) < 2:
        return False
    spacing = float(np.median(np.diff([b.c for b in lines])))
    w, h = size
    for b, sign in ((lines[0], -1), (lines[-1], 1)):
        x, y = b.point(b.middle, b.c + sign * S.EDGE_LINES * spacing)
        if not (0 <= x <= w and 0 <= y <= h):
            return True
    return False



_pixels = []   # (weak reference to an image, its pixels): the images cropped by the harness in C, never modified


def pixels(image: Image.Image) -> np.ndarray:
    """ Pixels of a grayscale image, converted once while the image lives. """
    _pixels[:] = [(ref, a) for ref, a in _pixels if ref() is not None]
    for ref, a in _pixels:
        if ref() is image:
            return a
    a = np.ascontiguousarray(np.asarray(image, np.uint8))
    _pixels.insert(0, (weakref.ref(image), a))
    return a



def rectified_array(photo: Image.Image, quad: list[Point], fill: int) -> np.ndarray:
    """
        Quad (clockwise from the top left) of a grayscale photo cut out and
        straightened, by the handwriting library (native/harness.c,
        hw_rectified_crop): size from the mean lengths of opposite sides (at
        least 4 pixels), coefficients of page.homography (LU with partial
        pivoting of reference LAPACK, the bits of numpy on the Raspberry Pi),
        Image.transform(PERSPECTIVE, BILINEAR) of Pillow, pixels outside the
        photo of the gray level `fill`. As an array of bytes (rows x columns);
        rectified_crop: the same as an image.
    """
    if photo.mode != "L" or len(quad) != 4 or not 0 <= fill <= 255 or fill != int(fill):
        raise ValueError(f"rectified_crop of a {photo.mode} photo, {len(quad)} corners, fill {fill}")
    lib = native.load()
    q = np.ascontiguousarray(quad, np.float64)
    w, h = ctypes.c_int(), ctypes.c_int()
    lib.hw_crop_size(q.ctypes.data, ctypes.byref(w), ctypes.byref(h))
    out = np.empty((h.value, w.value), np.uint8)
    size = (ctypes.c_int * 2)()
    a = pixels(photo)
    if lib.hw_rectified_crop(a.ctypes.data, photo.width, photo.height, q.ctypes.data, int(fill), out.size,
                             out.ctypes.data, size):
        raise np.linalg.LinAlgError("Singular matrix")
    return out



class ReducedPhoto:
    """
        photo.reduce(factor) of a grayscale photo, never built whole: crop()
        cuts a quad of it (rectified_array) and computes only the reduced
        pixels the crop reads (hw_rectified_crop_reduced: the arithmetic of
        Image.reduce), kept for the next crops.
    """
    def __init__(self, photo: Image.Image, factor: int):
        if photo.mode != "L" or factor < 1:
            raise ValueError(f"ReducedPhoto of a {photo.mode} photo by {factor}")
        self.photo, self.factor = photo, factor
        self.width, self.height = (photo.width - 1) // factor + 1, (photo.height - 1) // factor + 1
        self.cache = np.empty((self.height, self.width), np.uint8)
        self.known = np.zeros((self.height, self.width), np.uint8)


    def crop(self, quad: list[Point], fill: int) -> np.ndarray:
        """ rectified_array(photo.reduce(factor), quad, fill), quad in reduced pixels. """
        if self.factor == 1:
            return rectified_array(self.photo, quad, fill)
        if len(quad) != 4 or not 0 <= fill <= 255 or fill != int(fill):
            raise ValueError(f"rectified crop of {len(quad)} corners, fill {fill}")
        lib = native.load()
        q = np.ascontiguousarray(quad, np.float64)
        w, h = ctypes.c_int(), ctypes.c_int()
        lib.hw_crop_size(q.ctypes.data, ctypes.byref(w), ctypes.byref(h))
        out = np.empty((h.value, w.value), np.uint8)
        size = (ctypes.c_int * 2)()
        a = pixels(self.photo)
        done = lib.hw_rectified_crop_reduced(a.ctypes.data, self.photo.width, self.photo.height, self.factor,
                                             q.ctypes.data, int(fill), out.size, out.ctypes.data, size,
                                             self.cache.ctypes.data, self.known.ctypes.data)
        if done == 1:
            raise np.linalg.LinAlgError("Singular matrix")
        if done:
            raise RuntimeError("hw_rectified_crop_reduced failed")
        return out



def rectified_crop(photo: Image.Image, quad: list[Point], fill: int) -> Image.Image:
    """
        rectified_array as a grayscale image, which keeps the array (read
        only) for gray(): the crops are never modified.
    """
    a = rectified_array(photo, quad, fill)
    a.flags.writeable = False
    image = Image.fromarray(a)
    image.hw_gray = a
    return image



def gray(image: Image.Image) -> np.ndarray:
    """
        Pixels of a grayscale image as a C-contiguous array of bytes: the array
        kept by rectified_crop, without a copy, or a conversion by Pillow.
    """
    a = getattr(image, "hw_gray", None)
    if a is not None and image.mode == "L" and a.shape == (image.height, image.width):
        return a
    return np.ascontiguousarray(np.asarray(image if image.mode == "L" else image.convert("L"), np.uint8))



def sigmoid(z: np.ndarray) -> np.ndarray:
    """
        1 / (1 + exp(-z)), z clipped to [-50, 50], in float32 for a float32
        array (else float64), by the handwriting library (hw_sigmoid_f,
        hw_sigmoid: exp of hw_math.h, the expf and exp of numpy on the Pi).
    """
    z = np.asarray(z)
    single = z.dtype == np.float32
    a = np.ascontiguousarray(z, np.float32 if single else np.float64)
    out = np.empty(a.shape, a.dtype)
    lib = native.load()
    (lib.hw_sigmoid_f if single else lib.hw_sigmoid)(a.ctypes.data, a.size, out.ctypes.data)
    return out



def band_max(logits: np.ndarray, box: Box) -> float:
    """
        Highest probability of a logit map on the central band of a box
        (30 % of its height on either side of its center line).
    """
    h, w = logits.shape
    im = Image.new("1", (w, h), 0)
    ImageDraw.Draw(im).polygon([tuple(p) for p in box.quad((0.0, 0.3, 0.3))], fill=1)
    mask = np.asarray(im)
    return float(sigmoid(logits[mask]).max()) if mask.any() else 0.0
