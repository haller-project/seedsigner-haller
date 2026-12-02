"""
    Word detector of Haller-1: a small fully convolutional network (C library,
    native/handwriting.c) that finds the handwritten words, the line numbers
    and the cards on the photo reduced to 288 x 384 pixels. It is the only
    search of the words, for every kind of backup: the official SeedSigner
    card, other printed cards and free lists on any paper.

    Output maps, at half the input resolution (144 x 192):
      0 word kernel: central band of each word box
      1 number kernel: the same for line numbers, printed or written
      2 card: inner area of a printed card
      3-6 card corners (not used by the reading)
      7 height of the word or number box (output pixels / HEIGHT_SCALE)
      8 card kernel: card area shrunk to KERNEL_SHRINK around its center, which
        separates cards lying side by side
      9 link: band from each number to the start of its word
      10 cut or hidden word (not used by the reading)
    Channels 0-6 and 8-10 are logits, channel 7 a value. A detector with
    reassigned channels declares them in its
    weights manifest (channels.py): fingerprint, check code, text outside the
    list, crossed-out word and cut word in channels 3, 4, 5, 6 and 10.

    This module runs the network and decodes its maps (Detection): word and
    number boxes, cards. The search of the words on them is search.find_words,
    exported here as detector.find_words, the entry point of the reading.
"""
from __future__ import annotations

import ctypes
import io
import math
import os

import numpy as np
from PIL import Image

from . import native
from . import page
from . import settings as S
from .boxes import NUMPY_2, Box, sigmoid
from .channels import HALLER_1, Channels, read_channels, read_height_factor
from .preprocess import resize

DETECTOR_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "resources", "handwriting",
                             "haller-2-detector.npz")

_detector = []



def load_detector():
    """
        (library, network structure, work buffer, channels), loaded once.
    """
    if not _detector:
        lib = native.load()
        with np.load(io.BytesIO(native.read_weights(DETECTOR_PATH))) as data:
            net = native.detector({k: np.ascontiguousarray(data[k]) for k in data.files})
        work = np.zeros(-(-lib.hw_detector_work_size(ctypes.byref(net)) // 4), np.int32)
        _detector.append((lib, net, work, read_channels(DETECTOR_PATH)))
    return _detector[0]



def channels() -> Channels:
    """ Channels of the detector loaded (channels.py). """
    return load_detector()[3]



_height_factor = []



def height_factor() -> float:
    """ Factor of the height map of the detector (channels.read_height_factor), read once. """
    if not _height_factor:
        _height_factor.append(read_height_factor(DETECTOR_PATH))
    return _height_factor[0]



def network_maps(image: np.ndarray) -> np.ndarray:
    """
        Output maps (native.DETECTOR_OUTPUTS = 11, 192, 144) float32 of a
        grayscale image (384, 288) uint8. Raises ValueError for an image of
        another shape.
    """
    lib, net, work, _ = load_detector()
    width, height = native.DETECTOR_SIZE
    image = np.ascontiguousarray(image, np.uint8)
    if image.shape != (height, width):
        raise ValueError(f"detector input of shape {image.shape}, {(height, width)} expected")
    maps = np.empty((native.DETECTOR_OUTPUTS, height // 2, width // 2), np.float32)
    lib.hw_detector_maps(ctypes.byref(net), image.ctypes.data, work.ctypes.data, maps.ctypes.data)
    return maps



def reduce_photo(photo: Image.Image) -> tuple[np.ndarray, float, tuple[int, int], tuple[int, int]]:
    """
        Photo fitted into the input of the network, aspect kept, padded with its
        median gray: (image, scale from the photo to the input, offset of the
        photo in the input, its size there).
    """
    width, height = native.DETECTOR_SIZE
    s = min(width / photo.width, height / photo.height)
    w, h = max(1, round(photo.width * s)), max(1, round(photo.height * s))
    small = resize(photo, (w, h), Image.BOX)
    canvas = Image.new("L", (width, height), int(np.median(np.asarray(small))))
    offset = ((width - w) // 2, (height - h) // 2)
    canvas.paste(small, offset)
    return np.asarray(canvas), s, offset, (w, h)



# ---------- decoding of the maps

def components(mask: np.ndarray) -> list[np.ndarray]:
    """
        (y, x) pixels (numpy intp) of the 8-connected components of a boolean
        mask, in raster order of their first pixel, each in raster order: by
        the handwriting library (hw_component_pixels).
    """
    m = np.ascontiguousarray(mask, np.uint8)
    h, w = m.shape
    labels = np.empty(m.shape, np.int32)
    work = np.empty(m.size + 1, np.int32)
    pixels = np.empty((m.size, 2), np.intp)
    ends = np.empty(m.size + 2, np.int32)
    n = native.load().hw_component_pixels(m.ctypes.data, h, w, labels.ctypes.data, work.ctypes.data,
                                          pixels.ctypes.data, ends.ctypes.data)
    bounds = ends[:n + 1].tolist()
    pixels = pixels[:bounds[n]].copy()   # (not the buffer of the whole map)
    return [pixels[bounds[k]:bounds[k + 1]] for k in range(n)]



def _stacked(kernels: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """ The pixels of the kernels one after the other (intp) and the end of each (int32), for the library. """
    if not kernels:
        return np.zeros((1, 2), np.intp), np.zeros(1, np.int32)
    return (np.ascontiguousarray(np.concatenate(kernels), np.intp),
            np.cumsum([len(p) for p in kernels]).astype(np.int32))



def principal_angle(pixels: np.ndarray) -> tuple[float, float]:
    """
        Angle of the main axis of a set of pixels, and the ratio of its two
        variances (elongation).
    """
    p = np.ascontiguousarray(pixels, np.intp)
    if p.ndim != 2 or p.shape[1] != 2 or not len(p):
        raise ValueError(f"principal_angle of pixels {p.shape}")
    work, moments = np.empty(3 * len(p), np.float64), np.empty(3, np.float64)
    native.load().hw_principal_moments(p.ctypes.data, len(p), NUMPY_2, work.ctypes.data, moments.ctypes.data)
    cxx, cyy, cxy = moments.tolist()   # (x.var(), y.var(), covariance, by the handwriting library)
    angle = 0.5 * math.atan2(2 * cxy, cxx - cyy)
    trace, det = cxx + cyy, cxx * cyy - cxy * cxy
    d = math.sqrt(max(0.0, trace * trace / 4 - det))
    return angle, (trace / 2 + d) / max(trace / 2 - d, 0.05)



def text_angle(kernels: list[np.ndarray]) -> float:
    """
        Direction of the text: mean axis of the elongated word kernels,
        weighted by their size.
    """
    angles, weights = [], []
    for pixels in kernels:
        if len(pixels) >= 6:
            a, elongation = principal_angle(pixels)
            if elongation > 6:
                angles.append(a)
                weights.append(len(pixels))
    if not angles:
        return 0.0
    c = np.average(np.cos(2 * np.array(angles)), weights=weights)
    s = np.average(np.sin(2 * np.array(angles)), weights=weights)
    return 0.5 * math.atan2(s, c)



class Detection:
    """
        Decoded output maps, in output pixels: word and number boxes, cards
        (pixels of each card kernel component), card area. `to_photo(points)`
        maps output pixels to photo pixels, `from_photo` the reverse; `frame`:
        outward normal of each side of the photo seen by the network: its
        position across, in output pixels; `first`: the detection on the
        whole photo when this one is on the document region (detections).

        With reassigned channels (`channels.reassigned`): `lines[role]`, boxes
        of the kernels of LINE_KERNEL_PIXELS pixels or more of the channels
        "fingerprint", "code" and "other_text", decoded like the words (height
        of channel 7, direction of the words); `box.cover[role]` of each word
        box: share of its kernel on which each of those channels is
        positive. The channels "crossed_out" and "cut" are not read
        (: they did not pay with the detector
        measured). `set_aside`: word boxes left out
        of the words by those channels (search.channel_words).
    """
    channels: Channels = HALLER_1
    lines: dict = {}
    set_aside: list = []

    def __init__(self, maps: np.ndarray, to_photo, frame: dict, ch: Channels | None = None):
        ch = ch or channels()
        self.channels = ch
        self.maps = maps
        self.to_photo = to_photo
        self.frame = frame
        self.from_photo = None
        self.first = None
        words, numbers = sigmoid(maps[ch.word]), sigmoid(maps[ch.number])
        word_kernels = [p for p in components(maps[ch.word] > 0) if len(p) >= S.MIN_KERNEL_PIXELS]
        number_kernels = [p for p in components(maps[ch.number] > 0) if len(p) >= S.MIN_KERNEL_PIXELS]
        angle = text_angle(word_kernels)
        self.words = [Box(p, words, maps[ch.height], angle) for p in word_kernels]
        self.numbers = [Box(p, numbers, maps[ch.height], angle) for p in number_kernels]
        self.cards = [p for p in components(maps[ch.card_kernel] > 0) if len(p) >= S.MIN_CARD_KERNEL]
        self.labels = np.zeros(maps.shape[1:], np.int32)
        for i, pixels in enumerate(self.cards, 1):
            self.labels[pixels[:, 0], pixels[:, 1]] = i
        self.card_area = maps[ch.card] > 0
        self.lines = {}
        self.set_aside = []
        if ch.reassigned:
            for role in ("fingerprint", "code", "other_text"):
                k = getattr(ch, role)
                if k is not None:
                    kernels = [p for p in components(maps[k] > 0) if len(p) >= S.LINE_KERNEL_PIXELS]
                    self.lines[role] = [Box(p, sigmoid(maps[k]), maps[ch.height], angle) for p in kernels]
            positive = {role: maps[getattr(ch, role)] > 0 for role in ("fingerprint", "code", "other_text")
                        if getattr(ch, role) is not None}
            # share of each word kernel on each of those channels (the mean of a boolean mask, by the library)
            pixels, ends = _stacked(word_kernels)
            shares = {}
            for role, m in positive.items():
                mask = np.ascontiguousarray(m, np.uint8)
                shares[role] = np.empty(len(word_kernels), np.float64)
                native.load().hw_kernel_cover(pixels.ctypes.data, ends.ctypes.data, len(word_kernels),
                                              mask.ctypes.data, mask.shape[1], shares[role].ctypes.data)
            shares = {role: v.tolist() for role, v in shares.items()}
            for k, b in enumerate(self.words):
                b.cover = {role: v[k] for role, v in shares.items()}


    def found_words(self) -> list[Box]:
        """ Word boxes of a positive score (the others are left out of every search). """
        return [b for b in self.words if b.score > 0]


    def card_of(self, point: tuple[float, float]) -> int:
        """
            Index of the card holding the point (output pixels): the card whose
            kernel holds it once brought KERNEL_SHRINK closer to the card center,
            or the nearest card if it lies on the card area; -1 if none. By the
            handwriting library (hw_card_of; card centers computed once).
        """
        key = (self.cards, self.labels, self.card_area)   # (the same objects: never modified after __init__)
        if getattr(self, "_centers", None) is None or any(a is not b for a, b in zip(self._centers[0], key)):
            pixels, ends = _stacked(self.cards)
            centers = np.empty(2 * len(self.cards) + 1, np.float64)
            native.load().hw_card_centers(pixels.ctypes.data, ends.ctypes.data, len(self.cards), centers.ctypes.data)
            self._centers = (key, centers, np.ascontiguousarray(self.labels, np.int32),
                             np.ascontiguousarray(self.card_area, np.uint8))
        _, centers, labels, area = self._centers
        h, w = labels.shape
        return native.load().hw_card_of(float(point[0]), float(point[1]), len(self.cards), centers.ctypes.data,
                                        labels.ctypes.data, area.ctypes.data, h, w, S.KERNEL_SHRINK)


    def in_document(self, point: tuple[float, float], g: int) -> bool:
        """
            True if the point (output pixels) belongs to document `g` of the
            search (search.documents): its card or no card; any point for the
            document of every word together (ALL).
        """
        return g == S.ALL or self.card_of(point) in (g, -1)


    def on_card(self, point: tuple[float, float], card: int) -> bool:
        """
            True if the point (output pixels) lies on `card`: on its kernel or on
            the card area around it.
        """
        if self.card_of(point) == card:
            return True
        x, y = int(point[0]), int(point[1])
        h, w = self.card_area.shape
        return 0 <= y < h and 0 <= x < w and bool(self.card_area[y, x]) and self.card_of(point) in (card, -1)


    def cut_sides(self, card: int) -> list[tuple[int, int]]:
        """
            Outward normals (x, y) of the sides of the photo (`frame`) touched
            by `card`: by its kernel, or by the card area holding it and no
            other card kernel.
        """
        p = self.cards[card]
        y, x = p[:, 0], p[:, 1]
        for area in components(self.card_area):
            held = set(np.unique(self.labels[area[:, 0], area[:, 1]]).tolist()) - {0}
            if held == {card + 1}:
                y, x = np.concatenate([y, area[:, 0]]), np.concatenate([x, area[:, 1]])
                break
        extent = {(0, -1): -y.min(), (0, 1): y.max() + 1, (-1, 0): -x.min(), (1, 0): x.max() + 1}
        return [n for n, at in self.frame.items() if extent[n] >= at - 1]


    def link_score(self, a: tuple[float, float], b: tuple[float, float]) -> float:
        """
            Mean link probability along the segment from a to b (output pixels):
            np.linspace of max(2, int(hypot)) points, truncated and clipped to
            the map, sigmoid in float32, by the handwriting library
            (hw_link_score).
        """
        link = np.ascontiguousarray(self.maps[self.channels.link], np.float32)
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1])))
        work = np.empty(n + 2, np.float32)
        return native.load().hw_link_score(link.ctypes.data, link.shape[0], link.shape[1], float(a[0]), float(a[1]),
                                           float(b[0]), float(b[1]), NUMPY_2, work.ctypes.data)


    def first_pass_words(self) -> list[Box]:
        """
            Word boxes of the detection on the whole photo (`first`) moved to
            the output pixels of this detection (on the document region): both
            map the photo by a scale and an offset, so a box keeps its direction
            and its extents scale by the ratio of the two. Empty without a first
            detection.
        """
        first = self.first
        if first is None or self.from_photo is None:
            return []
        (x0, y0), (x1, y1) = self.from_photo(first.to_photo([(0.0, 0.0), (1.0, 0.0)]))
        k = math.hypot(x1 - x0, y1 - y0)
        moved = []
        for b in first.words:
            if b.score <= 0:
                continue
            m = b.copy()
            m.a0, m.a1, m.c, m.h = k * b.a0 + x0 * b.ux + y0 * b.uy, k * b.a1 + x0 * b.ux + y0 * b.uy, \
                k * b.c - x0 * b.uy + y0 * b.ux, k * b.h
            moved.append(m)
        return moved


    def too_small(self) -> bool:
        """
            Faint writing lower than any word box: at least SMALL_PIXELS output
            pixels of word probability SMALL_WORD_PROBABILITY or more, of a
            median height under SMALL_HEIGHT output pixels (words too small in
            the photo: the sheet is far from the camera).
        """
        faint = sigmoid(self.maps[self.channels.word]) >= S.SMALL_WORD_PROBABILITY
        return int(faint.sum()) >= S.SMALL_PIXELS \
            and float(np.median(self.maps[self.channels.height][faint])) * S.HEIGHT_SCALE < S.SMALL_HEIGHT



def detect(photo: Image.Image, region: tuple[int, int, int, int] | None = None) -> Detection:
    """
        Detection on an upright grayscale photo, or on the region (left, top,
        right, bottom, photo pixels) of it.
    """
    x0, y0, x1, y1 = region or (0, 0, photo.width, photo.height)
    image, s, (ox, oy), (w, h) = reduce_photo(photo.crop(region) if region else photo)
    # sides of the region that are sides of the photo, where the photo ends in the output maps (padding left out)
    sides = {(0, -1): (y0 <= 0, -oy / 2), (0, 1): (y1 >= photo.height, (oy + h) / 2),
             (-1, 0): (x0 <= 0, -ox / 2), (1, 0): (x1 >= photo.width, (ox + w) / 2)}
    frame = {n: at for n, (on, at) in sides.items() if on}
    maps = network_maps(image)
    if height_factor() != 1.0:
        # height map of the detector brought to the scale of the reference (manifest, channels.HEIGHT_FACTOR_KEY)
        maps[channels().height] *= height_factor()
    det = Detection(maps,
                    lambda points: [((2 * u - ox) / s + x0, (2 * v - oy) / s + y0) for u, v in points], frame)
    det.from_photo = lambda points: [(((x - x0) * s + ox) / 2, ((y - y0) * s + oy) / 2) for x, y in points]
    return det



def document_region(det: Detection, size: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """
        Region of the photo (photo pixels, `size`) holding the words and cards
        found (with a reassigned detector, also the numbers and the lines of
        the fingerprint and the check code), widened by ZOOM_MARGIN of its size on each side, if it covers
        less than ZOOM_SHARE of the area seen by the network: the words are
        then found again on it, at a higher resolution. None otherwise.
    """
    points = [p for b in det.words if b.score > 0 for p in b.quad()]
    points += [p for c in det.cards for p in ((c[:, 1].min(), c[:, 0].min()), (c[:, 1].max() + 1, c[:, 0].max() + 1))]
    if len(points) < 4 * S.MIN_GROUP_WORDS:
        return None
    if det.channels.reassigned:
        # also the numbers and the lines of the fingerprint and check code: they are no longer word boxes (the region
        # of the words alone cut numbers written far to the left and fingerprint lines; phase 2c). Not the card areas
        # nor the text outside the list (losses on the tuning benches)
        points += [p for b in det.numbers if b.score > 0 for p in b.quad()]
        points += [p for role in ("fingerprint", "code") for b in det.lines.get(role, []) for p in b.quad()]
    xs, ys = zip(*det.to_photo(points))
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    mx, my = S.ZOOM_MARGIN * (x1 - x0), S.ZOOM_MARGIN * (y1 - y0)
    x0, x1 = max(0, int(x0 - mx)), min(size[0], int(x1 + mx) + 1)
    y0, y1 = max(0, int(y0 - my)), min(size[1], int(y1 + my) + 1)
    if (x1 - x0) * (y1 - y0) >= S.ZOOM_SHARE * size[0] * size[1] or x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return x0, y0, x1, y1



_detections = {}



def detections(image: Image.Image, step) -> Detection:
    """
        Detection of the document on `image`: on the whole photo, then on the
        region of the document when it covers a small part of it
        (document_region), kept for the other searches on the same photo (the
        last photo only; emptied by handwriting.read_seed).
    """
    key = (id(image), image.size)
    if key not in _detections:
        _detections.clear()
        page.stage(step, "find")
        det = detect(image)
        step(S.DETECTOR_COST)
        region = document_region(det, image.size)
        if region:
            page.stage(step, "closer")
            first, det = det, detect(image, region)
            det.first = first
            step(S.DETECTOR_COST)
        _detections[key] = det
    return _detections[key]



from .search import find_words  # noqa: E402,F401  (entry point of the search, after the names it uses)
