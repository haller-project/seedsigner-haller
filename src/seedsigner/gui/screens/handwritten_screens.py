import time

from dataclasses import dataclass, field
from gettext import gettext as _
from typing import Callable
from PIL import Image, ImageDraw

from seedsigner.gui.components import (Button, FontAwesomeIconConstants, Fonts, GUIConstants, SeedSignerIconConstants,
                                       TextArea)
from seedsigner.hardware.buttons import HardwareButtonsConstants
from seedsigner.hardware.camera import Camera
from seedsigner.helpers.l10n import mark_for_translation as _mft
from seedsigner.models.threads import BaseThread

from .screen import RET_CODE__BACK_BUTTON, BaseScreen, BaseTopNavScreen, ButtonListScreen, ButtonOption, ButtonOptionWithoutTranslation



@dataclass
class HandwrittenScanScreen(BaseScreen):
    """
    Live camera preview to frame the handwritten words. A click takes a still photo at
    the full resolution of the camera and returns it as JPEG data (decoded by
    `Camera.decode_frame()`); KEY_LEFT returns RET_CODE__BACK_BUTTON.

    The preview comes from the camera that takes the photo and shows its whole field of
    view, as large as the display allows: what is photographed is exactly what is shown.
    The controls are shown by two icons, without text, in the bands left free beside the
    image: a back arrow on the side of the joystick, a camera on the side of the buttons,
    which turns to the accent color when the photo is being taken. When the image is
    wider than tall they go in the band below it. Nothing covers the image. The photo is
    taken without delay after the click.

    A click shorter than one preview frame is not missed: while the preview is read and
    drawn, the GPIO library records the falling edges of the buttons, which the loop
    reads between two frames in addition to the current level of the buttons.
    """
    # Full resolution of the OV5647 sensor; the sensor only provides it at up to 15fps,
    # and the framerate also caps the exposure time (1/15s instead of 1/24s in dim light).
    PHOTO_RESOLUTION = (2592, 1944)
    PHOTO_FRAMERATE = 15

    # Size of the preview frames, before rotation (4:3 like the photo)
    PREVIEW_RESOLUTION = (320, 240)


    def __post_init__(self):
        super().__post_init__()

        self.camera = Camera.get_instance()

        self.camera.start_single_frame_mode(resolution=self.PHOTO_RESOLUTION, framerate=self.PHOTO_FRAMERATE)

        self.back_icon_font = Fonts.get_font(GUIConstants.ICON_FONT_NAME__SEEDSIGNER, GUIConstants.ICON_FONT_SIZE, file_extension="otf")
        self.camera_icon_font = Fonts.get_font(GUIConstants.ICON_FONT_NAME__FONT_AWESOME, GUIConstants.ICON_FONT_SIZE - 2)


    def fit_display(self, frame: Image.Image) -> tuple[Image.Image, tuple[int, int]]:
        """
        The whole `frame`, scaled to the largest size that fits in the display, and the
        position that centers it.
        """
        scale = min(self.canvas_width / frame.width, self.canvas_height / frame.height)
        width, height = round(frame.width * scale), round(frame.height * scale)
        return frame.resize((width, height)), ((self.canvas_width - width) // 2, (self.canvas_height - height) // 2)


    def _render_frame(self, frame: Image.Image, camera_color: str):
        """
        Draws the whole `frame`, the back icon in the band on its left and the camera
        icon, in `camera_color`, in the band on its right; both side by side in the band
        below a frame wider than tall.
        """
        image, (x, y) = self.fit_display(frame)
        self.renderer.draw.rectangle((0, 0, self.canvas_width, self.canvas_height), fill=GUIConstants.BACKGROUND_COLOR)
        self.renderer.canvas.paste(image, (x, y))

        if x > 0:
            back_center = (x // 2, self.canvas_height // 2)
            camera_center = (x + image.width + (self.canvas_width - x - image.width) // 2, self.canvas_height // 2)
        else:
            band_center = (y + image.height + self.canvas_height) // 2
            back_center = (self.canvas_width // 4, band_center)
            camera_center = (self.canvas_width * 3 // 4, band_center)

        self.renderer.draw.text(back_center, SeedSignerIconConstants.BACK, fill=GUIConstants.BODY_FONT_COLOR,
                                font=self.back_icon_font, anchor="mm")
        self.renderer.draw.text(camera_center, FontAwesomeIconConstants.CAMERA, fill=camera_color,
                                font=self.camera_icon_font, anchor="mm")


    def _capture_photo(self) -> bytes:
        try:
            return self.camera.capture_jpeg()
        finally:
            self.camera.stop_single_frame_mode()


    # Time given to the release of the opening click to settle: the contacts of a button
    # can bounce for a few milliseconds when released, which makes falling edges.
    RELEASE_SETTLE_S = 0.03


    def _start_edge_detection(self, keys: list[int]) -> list[int]:
        """
        Asks the GPIO library to record the falling edges of `keys` (a press pulls the
        pin low). Returns the keys whose edges are recorded; a pin whose edge detection
        cannot be enabled is read by its level only, as before.
        """
        gpio = self.hw_inputs.GPIO
        watched = []
        for key in keys:
            try:
                gpio.add_event_detect(key, gpio.FALLING)
            except RuntimeError:
                continue
            watched.append(key)
        return watched


    def _stop_edge_detection(self, keys: list[int]):
        gpio = self.hw_inputs.GPIO
        for key in keys:
            try:
                gpio.remove_event_detect(key)
            except RuntimeError:
                pass


    def _pressed_since_last_check(self, keys: list[int], watched: list[int]) -> bool:
        """
        True if one of `keys` was pressed since the previous call, even if already
        released. Reads and clears the recorded edge of every key (no short-circuit).
        """
        gpio = self.hw_inputs.GPIO
        return any([gpio.event_detected(key) for key in keys if key in watched])


    def _run(self):
        # If the user continues holding the button that brought them into this screen,
        # it must not take the photo: only a click after all buttons were released does.
        is_maybe_still_holding = True
        frame = None

        click_keys = list(HardwareButtonsConstants.KEYS__ANYCLICK)
        back_key = HardwareButtonsConstants.KEY_LEFT
        watched = self._start_edge_detection(click_keys + [back_key])
        try:
            while True:
                back_pressed = self._pressed_since_last_check([back_key], watched)
                if self.hw_inputs.check_for_low(back_key) or back_pressed:
                    # Have to manually update last input time since we're not in a wait_for loop
                    self.hw_inputs.update_last_input_time()
                    self.camera.stop_single_frame_mode()
                    return RET_CODE__BACK_BUTTON

                clicked = self._pressed_since_last_check(click_keys, watched)
                if is_maybe_still_holding:
                    if not self.hw_inputs.check_for_low(keys=click_keys):
                        # The opening click is released. Its edges, and those of the
                        # bounces of its release, are not a new click.
                        is_maybe_still_holding = False
                        time.sleep(self.RELEASE_SETTLE_S)
                        self._pressed_since_last_check(click_keys, watched)

                elif clicked or self.hw_inputs.check_for_low(keys=click_keys):
                    self.hw_inputs.update_last_input_time()

                    if frame is not None:
                        with self.renderer.lock:
                            self._render_frame(frame, GUIConstants.ACCENT_COLOR)
                            self.renderer.show_image()

                    return self._capture_photo()

                frame = self.camera.read_single_frame_preview(self.PREVIEW_RESOLUTION)
                with self.renderer.lock:
                    self._render_frame(frame, GUIConstants.BODY_FONT_COLOR)
                    self.renderer.show_image()
        finally:
            self._stop_edge_detection(watched)


class _Document:
    """
    A document found by the reading (haller.Document), as the reading screen draws it:
    its outline on the photo and the outline of each word read so far.
    """
    def __init__(self, document):
        self.id = document.id
        self.kind = document.kind
        self.count = document.count
        self.outline = document.outline
        self.words = {}         # index of a word: its quad on the photo



@dataclass
class HandwrittenReadingScreen(BaseTopNavScreen):
    """
    Runs `read_function(screen)` in a background thread, which shows the photo to the
    screen (`show_photo`) and passes it each event of the reading (`show_progress`,
    haller.Progress).

    Above the bar, two lines say what is being done: the hypothesis on the page (the
    document found, or "Try 2: as a list" when the reading goes back to try another
    one) and the step under way, with its counter ("Reading the words 5/12"). The
    photo is shown while the words are searched, then the area of the document with
    the word being read outlined, next to its number and its first reading; a new
    document gets its own area.

    The bar shows the fraction of the reading given by the engine, which never goes
    back: a new hypothesis is said in words, not by the bar. Its ribs move to the left
    on each redraw, at least every IDLE_INTERVAL seconds, so that the screen changes
    even during a long step that reports nothing (detection, ink of the lines).

    While the words are read, the words already read in the current pass stay
    outlined in a dimmer color (TRAIL), so that every word read shows even when several
    are read between two redraws, and the screen is redrawn when the word outlined
    changes if WORD_INTERVAL seconds have passed (a word is read every 0.15-0.4s on a
    Pi Zero). Otherwise it is redrawn at most every RENDER_INTERVAL seconds: a redraw
    costs the reading about 30ms on a Pi Zero (6ms of drawing, 24ms of conversion and
    transfer to the display, during which the reading thread does not run).

    Returns the value returned by `read_function`; re-raises the exception it raised.
    """
    title: str = _mft("Reading words")
    show_back_button: bool = False
    read_function: Callable = None

    RENDER_INTERVAL = 0.7
    IDLE_INTERVAL = 1.0         # longest time without a redraw (moving ribs)
    WORD_INTERVAL = 0.35        # shortest time between two redraws when the word outlined changes
    TRAIL = True                # words already read in the current pass stay outlined, in TRAIL_COLOR
    TRAIL_COLOR = "#6E4A14"
    TEXT_WIDTH = 100            # width left for the word read, right of the words area
    BAR_HEIGHT = 8
    RIB_PERIOD = 8              # ribs of the bar: one every RIB_PERIOD pixels, moved by RIB_STEP per redraw
    RIB_STEP = 3
    MIN_FONT_SIZE = 12          # a text too long for the screen (translations) is drawn smaller, down to this size
    MAX_TEXTS = 100             # text images kept

    # Step under way, by name of haller.Stage
    STAGE_TEXTS = {
        "LOAD": _mft("Loading the reader"),
        "FIND": _mft("Finding the words"),
        "CLOSER": _mft("Looking closer"),
        "LINES": _mft("Sorting the lines"),
        "NUMBERS": _mft("Reading line numbers"),
        "ORDER": _mft("Checking the order"),
        "WORDS": _mft("Reading the words"),
        "REREAD": _mft("Re-reading unclear words"),
        "FINGERPRINT": _mft("Reading the fingerprint"),
        "CODE": _mft("Reading the Word Check"),
    }
    # Hypothesis tried again on the page (haller.Progress.attempt_kind), with its number
    ATTEMPT_TEXTS = {
        "list": _mft("Try {}: as a list"),
        "crossed": _mft("Try {}: no crossed-out words"),
    }
    LIST_TEXT = _mft("{} lines found")
    CARD_TEXT = _mft("Seed card, {} words")


    def __post_init__(self):
        super().__post_init__()
        self.fraction = 0.0     # fraction of the bar shown
        self.photo = None       # the photo, while the words are being read
        self.whole = None       # thumbnail of the photo
        self.documents = {}     # id of a document: _Document
        self.sheets = {}        # id of a document: (thumbnail of its area, its origin and scale on the photo)
        self.outlined = None    # (document, index) of the word outlined, None for the whole photo
        self.image = None       # image shown above the bar, made from self.outlined when drawn
        self.image_of = None    # the self.outlined it was made from
        self.word = None        # (index, count, text) of the word outlined
        self.texts = {}         # (text, font, color): image of the text (see _text)
        self.fonts = {}         # (text, width): font of the text (see _fit)
        self.first_readings = {}  # (id of the document, index): word of the first reading
        self.context = ""       # first line: the document found, or the hypothesis tried again
        self.step = ("FIND", None, None)  # second line: the step under way (STAGE_TEXTS) and its counter
        self.translated = {}    # text: its translation (gettext looks for files on each call)
        self.described = None   # (kind, count) of the document described on the first line
        self.attempt_number = None  # number of the attempt of the last event
        self.attempt = None     # (kind, number shown) of the hypothesis tried again, None for the first one
        self.tries = 1
        self.try_numbers = {}   # kind of an attempt: its number shown
        self.views = {}         # kind of an attempt left: (outlined, word, context) shown then
        self.ribs = 0           # offset of the ribs of the bar
        self.version = 0        # incremented by the reading thread on each change
        self.trail = (None, [])  # ((id of the document, stage), indices of the words outlined in the stage so far)
        self.trail_image = (None, None, 0)  # (key of the trail, thumbnail with its words outlined, how many)

        self.bar_top = self.canvas_height - GUIConstants.EDGE_PADDING - self.BAR_HEIGHT
        line_height = GUIConstants.LABEL_FONT_SIZE + GUIConstants.LIST_ITEM_PADDING
        self.action_y = self.bar_top - GUIConstants.LIST_ITEM_PADDING - line_height
        self.context_y = self.action_y - line_height
        self.area = (GUIConstants.EDGE_PADDING, self.top_nav.height, self.canvas_width - GUIConstants.EDGE_PADDING,
                     self.context_y - GUIConstants.LIST_ITEM_PADDING)
        self.label_font = Fonts.get_font(GUIConstants.get_body_font_name(), GUIConstants.LABEL_FONT_SIZE)
        self.word_font = Fonts.get_font(GUIConstants.FIXED_WIDTH_EMPHASIS_FONT_NAME, GUIConstants.get_top_nav_title_font_size())

        self.strips = self._ribbed_strips()
        self.drawn = (None, None)   # (image, word) and lines last drawn: _render_reading draws only what changed

        self.reading_thread = HandwrittenReadingScreen.ReadingThread(read_function=self.read_function, screen=self)
        self.threads.append(self.reading_thread)


    @staticmethod
    def thumbnail(image: Image.Image, width: int, height: int) -> Image.Image:
        """ `image` reduced to fit in width x height, in RGB """
        factor = max(1, -(-image.height // height), -(-image.width // width))
        return image.reduce(factor).convert("RGB")


    def show_photo(self, photo: Image.Image):
        """ Called from the reading thread with the upright photo, before the reading """
        left, top, right, bottom = self.area
        self.photo = photo
        self.whole = self.thumbnail(photo, right - left, bottom - top)
        self.version += 1


    def _sheet(self, document) -> tuple:
        """ (thumbnail of the area of the document, its origin and scale on the photo), made once per document """
        sheet = self.sheets.get(document.id)
        if sheet is None:
            # Thumbnail of the area of the words, with a margin
            x0, y0 = min(x for x, _ in document.outline), min(y for _, y in document.outline)
            x1, y1 = max(x for x, _ in document.outline), max(y for _, y in document.outline)
            margin = 0.05 * max(x1 - x0, y1 - y0)
            box = tuple(int(v) for v in (max(0, x0 - margin), max(0, y0 - margin),
                                         min(self.photo.width, x1 + margin), min(self.photo.height, y1 + margin)))
            left, top, right, bottom = self.area
            thumbnail = self.thumbnail(self.photo.crop(box), right - left - self.TEXT_WIDTH, bottom - top)
            sheet = self.sheets[document.id] = (thumbnail, box[:2], thumbnail.width / (box[2] - box[0]))
        return sheet


    def _outline(self, document, k: int, trail_key=None, passed: list = ()) -> Image.Image:
        """
        The area of `document`, word `k` outlined, and with TRAIL the words `passed` in
        the stage `trail_key` outlined in TRAIL_COLOR (drawn once each on a thumbnail
        kept for the stage).
        """
        thumbnail, (x0, y0), scale = self._sheet(document)

        def corners(i):
            return [((x - x0) * scale, (y - y0) * scale) for x, y in document.words[i]]

        if self.TRAIL and passed and trail_key is not None and trail_key[0] == document.id:
            key, base, count = self.trail_image
            if key != trail_key or base is None:
                base, count = thumbnail.copy(), 0
            draw = ImageDraw.Draw(base)
            for i in passed[count:]:
                draw.polygon(corners(i), outline=self.TRAIL_COLOR, width=1)
            self.trail_image = (trail_key, base, len(passed))
            image = base.copy()
        else:
            image = thumbnail.copy()
        ImageDraw.Draw(image).polygon(corners(k), outline=GUIConstants.ACCENT_COLOR, width=2)
        return image


    def current_image(self) -> Image.Image:
        """
        The image to show, made when drawn (in the screen's thread) and only when the
        word outlined changed: the reading thread only says which one it is.
        """
        outlined = self.outlined
        trail_key, trail = self.trail
        state = (outlined, trail_key, len(trail))
        of = self.image_of
        if self.image is None or of is None or of[0] is not outlined or of[1:] != state[1:]:
            self.image = self.whole if outlined is None or self.photo is None \
                else self._outline(*outlined, trail_key, trail[:state[2]])
            self.image_of = state
        return self.image


    def show_progress(self, event):
        """
        Called from the reading thread with each event of the reading (haller.Progress):
        a new attempt changes the first line, a new stage the second one, a new word is
        outlined with its first reading; the bar follows the fraction of the engine.
        """
        if event.attempt != self.attempt_number:
            self.attempt_number = event.attempt
            self._start_attempt(event.attempt_kind)
        document = None
        if event.document is not None:
            document = self.documents.get(event.document.id)
            if document is None:
                document = self.documents[event.document.id] = _Document(event.document)
            if self.attempt is None:
                self._describe(document)
        # only noted here: called often by the reading thread; the texts are made when drawn
        stage = event.stage.name
        if stage in self.STAGE_TEXTS:
            self.step = (stage, event.done, event.total)
        if document is not None and event.word is not None and self.outlined != (document, event.word):
            k = event.word
            document.words[k] = event.word_outline
            text = self.first_readings.setdefault((document.id, k), event.word_text or "…")
            self.outlined = (document, k)
            self.word = (k, document.count, text)
            self._pass(document, k, stage)
        self.fraction = max(self.fraction, min(max(event.fraction, 0.0), 1.0))
        self.version += 1


    def _start_attempt(self, kind: str):
        """ A new attempt of the reading: "first", or a hypothesis tried again (ATTEMPT_TEXTS) """
        # what the attempt left showed is kept; one taken up again shows it again, a new one starts from the photo
        self.views[self.attempt[0] if self.attempt else "first"] = (self.outlined, self.word, self.context)
        if kind in self.views:
            self.outlined, self.word, self.context = self.views[kind]
        else:
            self.outlined, self.word = None, None
        self.trail = (None, [])
        if kind in self.ATTEMPT_TEXTS:
            # numbered once, at its first try
            if kind not in self.try_numbers:
                self.tries += 1
                self.try_numbers[kind] = self.tries
            self.attempt = (kind, self.try_numbers[kind])
            self.context = _(self.ATTEMPT_TEXTS[kind]).format(self.attempt[1])
            self.described = None
        else:
            self.attempt = None
            if self.outlined is not None:
                self._describe(self.outlined[0])


    def _pass(self, document, k: int, stage: str):
        """ Notes word `k` of `document` as read in `stage` (reading thread): the trail of the stage """
        key = (document.id, stage)
        trail_key, trail = self.trail
        if key != trail_key:
            self.trail = (key, [k])
        else:
            trail.append(k)


    def _describe(self, document):
        """ The first line for the first attempt: the document found """
        key = (document.kind, document.count)
        if key != self.described:
            self.described = key
            self.context = _(self.LIST_TEXT if document.kind == "list" else self.CARD_TEXT).format(document.count)


    @property
    def action(self) -> str:
        """ The step under way, translated """
        text = self.STAGE_TEXTS[self.step[0]]
        if text not in self.translated:
            self.translated[text] = _(text)
        return self.translated[text]


    @property
    def counter(self) -> str:
        """ Its counter: "done/total", "done" or "" """
        _name, done, total = self.step
        return "" if done is None else f"{done}/{total}" if total else str(done)


    def _text(self, text: str, font, color: str) -> Image.Image:
        """
        Image of `text` on the background, its origin at the left of its first line
        (anchor "la"), kept for the next redraws (counters and steps come back often).
        """
        key = (text, id(font), color)
        image = self.texts.get(key)
        if image is None:
            if len(self.texts) >= self.MAX_TEXTS:
                self.texts.clear()
                self.fonts.clear()
            width = max(1, int(font.getlength(text)) + 2)
            height = max(1, font.getbbox(text, anchor="la")[3] + 1)
            image = Image.new("RGB", (width, height), GUIConstants.BACKGROUND_COLOR)
            ImageDraw.Draw(image).text((0, 0), text, fill=color, font=font, anchor="la")
            self.texts[key] = image
        return image


    def _fit(self, text: str, width: int):
        """ The label font, smaller if needed for `text` to fit in `width` (kept with the text images) """
        key = (text, width)
        if key in self.fonts:
            return self.fonts[key]
        size = GUIConstants.LABEL_FONT_SIZE
        font = self.label_font
        while size > self.MIN_FONT_SIZE and font.getlength(text) > width:
            size -= 1
            font = Fonts.get_font(GUIConstants.get_body_font_name(), size)
        self.fonts[key] = font
        return font


    def _render(self):
        super()._render()
        self.drawn = (None, None)
        self._render_reading()


    def _render_reading(self):
        """
        Draws what changed since the last call (the canvas keeps the rest): the image and
        the word, the two lines, and always the bar. Text costs most of a redraw on a Pi
        Zero (about 4ms per line), so that a redraw that only moves the ribs is cheap.
        """
        draw = self.renderer.draw
        left, top, right, bottom = self.area
        word = self.word
        image = self.current_image()
        lines = (self.context, self.action, self.counter)
        drawn_image, drawn_lines = self.drawn

        if drawn_image is None or drawn_image[0] is not image or drawn_image[1] != word:
            draw.rectangle((0, self.top_nav.height, self.canvas_width, self.context_y - 1), fill=GUIConstants.BACKGROUND_COLOR)
            if image is not None:
                x = left if word else int((left + right - image.width) / 2)
                self.renderer.canvas.paste(image, (x, top + int((bottom - top - image.height) / 2)))

            if word is not None and image is not None:
                # Number and text of the word, right of the words area (text images kept: words come back in each pass)
                k, count, text = word
                x, y = int((left + image.width + right) / 2), int((top + bottom) / 2)
                number = self._text(f"{k + 1}/{count}", self.label_font, GUIConstants.LABEL_FONT_COLOR)
                self.renderer.canvas.paste(number, (x - number.width // 2, y - GUIConstants.LIST_ITEM_PADDING - number.height))
                word_image = self._text(text, self.word_font, GUIConstants.BODY_FONT_COLOR)
                self.renderer.canvas.paste(word_image, (x - word_image.width // 2, y + GUIConstants.LIST_ITEM_PADDING))

        context, action, counter = lines
        canvas = self.renderer.canvas
        if drawn_lines is None or context != drawn_lines[0]:
            # What is being done: the hypothesis...
            draw.rectangle((0, self.context_y, self.canvas_width, self.action_y - 1), fill=GUIConstants.BACKGROUND_COLOR)
            if context:
                text = self._text(context, self._fit(context, right - left), GUIConstants.LABEL_FONT_COLOR)
                canvas.paste(text, (int((self.canvas_width - text.width) / 2), self.context_y))
        if drawn_lines is None or (action, counter) != drawn_lines[1:]:
            # ... then the step and its counter (text images kept: a counter only changes a small image)
            draw.rectangle((0, self.action_y, self.canvas_width, self.bar_top - 1), fill=GUIConstants.BACKGROUND_COLOR)
            if action:
                number = self._text(counter, self.label_font, GUIConstants.ACCENT_COLOR) if counter else None
                gap = number.width + GUIConstants.COMPONENT_PADDING if number else 0
                text = self._text(action, self._fit(action, right - left - gap), GUIConstants.BODY_FONT_COLOR)
                x = int((self.canvas_width - text.width - gap) / 2)
                canvas.paste(text, (x, self.action_y))
                if number:
                    canvas.paste(number, (x + text.width + GUIConstants.COMPONENT_PADDING, self.action_y))
        self.drawn = ((image, word), lines)

        # Progress bar: the parts of the two ribbed strips, moved by self.ribs, then its outline
        filled = int((right - left) * self.fraction)
        canvas = self.renderer.canvas
        if filled > 0:
            canvas.paste(self.strips[0].crop((self.ribs, 0, self.ribs + filled, self.BAR_HEIGHT + 1)), (left, self.bar_top))
        if filled < right - left:
            canvas.paste(self.strips[1].crop((self.ribs + filled, 0, self.ribs + right - left, self.BAR_HEIGHT + 1)),
                         (left + filled, self.bar_top))
        draw.rectangle((left, self.bar_top, right, self.bar_top + self.BAR_HEIGHT), outline=GUIConstants.INACTIVE_COLOR)


    RIB_FILLED_COLOR = "#C77A00"


    def _ribbed_strips(self) -> tuple[Image.Image, Image.Image]:
        """
        The filled and the empty bar, RIB_PERIOD pixels wider than the bar, with slanted
        ribs every RIB_PERIOD pixels: a part starting at an offset moves them.
        """
        width = self.area[2] - self.area[0] + 2 * self.RIB_PERIOD + self.BAR_HEIGHT
        strips = []
        for background, rib in ((GUIConstants.ACCENT_COLOR, self.RIB_FILLED_COLOR),
                                (GUIConstants.BACKGROUND_COLOR, GUIConstants.INACTIVE_COLOR)):
            strip = Image.new("RGB", (width, self.BAR_HEIGHT + 1), background)
            draw = ImageDraw.Draw(strip)
            for x in range(-self.BAR_HEIGHT, width, self.RIB_PERIOD):
                draw.line((x, self.BAR_HEIGHT, x + self.BAR_HEIGHT, 0), fill=rib, width=2)
            strips.append(strip)
        return tuple(strips)


    def render_due(self, now: float, last_render: float, displayed: int, shown_word) -> bool:
        """
        True if the screen is to be redrawn at `now`: IDLE_INTERVAL seconds after the
        last redraw, or on a change RENDER_INTERVAL seconds after it, or WORD_INTERVAL
        seconds after it if the word outlined is not `shown_word`, the one it showed.
        """
        elapsed = now - last_render
        if elapsed >= self.IDLE_INTERVAL:
            return True
        if displayed == self.version:
            return False
        return elapsed >= self.RENDER_INTERVAL or elapsed >= self.WORD_INTERVAL and self.outlined is not shown_word


    def _run(self):
        displayed, last_render, shown_word = None, 0.0, None
        while self.reading_thread.is_alive():
            now = time.time()
            if self.render_due(now, last_render, displayed, shown_word):
                displayed, last_render, shown_word = self.version, now, self.outlined
                self.ribs = (self.ribs + self.RIB_STEP) % self.RIB_PERIOD
                with self.renderer.lock:
                    self._render_reading()
                    self.renderer.show_image()
            time.sleep(0.05)

        # The screen, its thread and the read_function of the View reference each other: these
        # links are cut once the reading is done, so that the photo, its thumbnails and the
        # reading are freed with the View, not later by the cyclic garbage collector (a few
        # megabytes per photo on a Pi Zero).
        thread, self.reading_thread, self.read_function = self.reading_thread, None, None
        result, error = thread.result, thread.error
        thread.screen = thread.read_function = thread.result = thread.error = None
        if error is not None:
            self.photo = self.whole = None
            raise error

        # The full bar, on the last image before the next screen
        self.fraction = 1.0
        with self.renderer.lock:
            self._render_reading()
            self.renderer.show_image()
        self.photo = self.whole = None
        return result


    class ReadingThread(BaseThread):
        def __init__(self, read_function: Callable, screen):
            super().__init__()
            self.read_function = read_function
            self.screen = screen
            self.result = None
            self.error = None


        def run(self):
            try:
                self.result = self.read_function(self.screen)
            except Exception as e:
                # Re-raised by the screen in the main thread
                self.error = e



@dataclass
class HandwrittenNoticeScreen(BaseTopNavScreen):
    """
    Full screen notice to read before going on: a colored headline, then `gauge`, a
    (level, label) pair drawn as GAUGE_LEVELS segments of which `level` are filled, with
    its label below, then `paragraphs`, (icon name or None, text) pairs, the icon being
    drawn before its paragraph. KEY_DOWN
    and KEY_UP turn the pages of the text. The button below it can only be selected
    from the last page, so that a click made by mistake does not skip the notice.

    Returns 0 when the button is clicked.
    """
    show_back_button: bool = False
    status_headline: str = None
    status_color: str = GUIConstants.WARNING_COLOR
    gauge: tuple = None
    paragraphs: list = None
    icon_color: str = GUIConstants.WARNING_COLOR
    button_data: list = field(default_factory=lambda: [ButtonOption("I understand")])

    ARROW_HALF_WIDTH = 10

    # The gauge: its last segment stands for a seed verified by its fingerprint
    GAUGE_LEVELS = 4
    GAUGE_SEGMENT_WIDTH = 34
    GAUGE_SEGMENT_HEIGHT = 10
    GAUGE_SEGMENT_GAP = 4


    def __post_init__(self):
        super().__post_init__()
        button_y = self.canvas_height - GUIConstants.EDGE_PADDING - GUIConstants.BUTTON_HEIGHT
        self.button = Button(
            text=_(self.button_data[0].button_label),
            screen_x=GUIConstants.EDGE_PADDING,
            screen_y=button_y,
            width=self.canvas_width - 2 * GUIConstants.EDGE_PADDING,
            height=GUIConstants.BUTTON_HEIGHT,
            font_name=GUIConstants.get_button_font_name(),
            font_size=GUIConstants.get_button_font_size(),
            is_scrollable_text=False,
        )
        self.components.append(self.button)

        self.text_top = self.top_nav.height
        # Room left below the text for the down arrow
        self.text_height = button_y - 2 * GUIConstants.COMPONENT_PADDING - self.text_top
        self.text_image, self.lines = self._render_text_image()

        # First line of each page: a page shows the whole lines that fit, and starts
        # with a paragraph unless that paragraph is longer than a page
        self.pages = [0]
        while True:
            top = self.lines[self.pages[-1]][0]
            following = [k for k, (_, bottom, _) in enumerate(self.lines) if bottom > top + self.text_height]
            if not following:
                break
            k = following[0]
            start = min(j for j, line in enumerate(self.lines) if line[2] == self.lines[k][2])
            self.pages.append(start if start > self.pages[-1] else k)
        self.page = 0


    def _render_text_image(self) -> tuple[Image.Image, list[tuple[int, int, int]]]:
        """
        The headline and paragraphs, rendered once into an image as wide as the screen,
        and the (top, bottom, paragraph) of each line of text in it.
        """
        padding = 2 * GUIConstants.EDGE_PADDING
        body_font = Fonts.get_font(GUIConstants.get_body_font_name(), GUIConstants.get_body_font_size())
        headline_font = Fonts.get_font(GUIConstants.get_button_font_name(), GUIConstants.get_body_font_size())
        icon_font = Fonts.get_font(GUIConstants.ICON_FONT_NAME__SEEDSIGNER, GUIConstants.ICON_FONT_SIZE, file_extension="otf")
        ascent, descent = body_font.getmetrics()
        line_height = ascent + descent

        def wrap(text: str, font, width: int) -> list[str]:
            lines = []
            for word in text.split():
                if lines and font.getlength(lines[-1] + " " + word) <= width:
                    lines[-1] += " " + word
                else:
                    lines.append(word)
            return lines

        # (x, y, text, font, color, anchor) of everything to draw, and the gauge segments (box, filled)
        items = []
        segments = []
        lines = []
        y = int(GUIConstants.COMPONENT_PADDING / 2)
        paragraphs = ([(None, self.status_headline)] if self.status_headline else []) + list(self.paragraphs or [])
        for k, (icon_name, text) in enumerate(paragraphs):
            is_headline = k == 0 and self.status_headline
            x = padding
            if icon_name:
                items.append((x, y, icon_name, icon_font, self.icon_color, "la"))
                x += GUIConstants.ICON_FONT_SIZE + GUIConstants.COMPONENT_PADDING
            font = headline_font if is_headline else body_font
            for line in wrap(text, font, self.canvas_width - padding - x):
                if is_headline:
                    items.append((int(self.canvas_width / 2), y, line, font, self.status_color, "ma"))
                else:
                    items.append((x, y, line, font, GUIConstants.BODY_FONT_COLOR, "la"))
                # The headline is kept on the page of the first paragraph
                lines.append((y, y + line_height, max(k, 1) if self.status_headline else k))
                y += line_height
            y += GUIConstants.COMPONENT_PADDING
            if is_headline and self.gauge:
                level, label = self.gauge
                width = self.GAUGE_LEVELS * self.GAUGE_SEGMENT_WIDTH + (self.GAUGE_LEVELS - 1) * self.GAUGE_SEGMENT_GAP
                x0 = int((self.canvas_width - width) / 2)
                for i in range(self.GAUGE_LEVELS):
                    x1 = x0 + i * (self.GAUGE_SEGMENT_WIDTH + self.GAUGE_SEGMENT_GAP)
                    segments.append(((x1, y, x1 + self.GAUGE_SEGMENT_WIDTH - 1, y + self.GAUGE_SEGMENT_HEIGHT - 1), i < level))
                top = y
                y += self.GAUGE_SEGMENT_HEIGHT + int(GUIConstants.COMPONENT_PADDING / 2)
                items.append((int(self.canvas_width / 2), y, label, body_font, GUIConstants.BODY_FONT_COLOR, "ma"))
                y += line_height
                lines.append((top, y, 1))
                y += GUIConstants.COMPONENT_PADDING

        image = Image.new("RGB", (self.canvas_width, y), GUIConstants.BACKGROUND_COLOR)
        draw = ImageDraw.Draw(image)
        for x, y, text, font, color, anchor in items:
            draw.text((x, y), text, font=font, fill=color, anchor=anchor)
        for box, filled in segments:
            if filled:
                draw.rectangle(box, fill=self.status_color)
            else:
                draw.rectangle(box, outline=GUIConstants.BUTTON_BACKGROUND_COLOR, width=2)
        return image, lines


    def _render(self):
        super()._render()
        self._render_text()


    def _render_text(self):
        """ The current page of text, with arrows when there are other pages or the button below """
        first = self.pages[self.page]
        last = self.pages[self.page + 1] if self.page + 1 < len(self.pages) else len(self.lines)
        top, bottom = self.lines[first][0], self.lines[last - 1][1]
        self.image_draw.rectangle((0, self.text_top, self.canvas_width, self.button.screen_y - 1), fill=GUIConstants.BACKGROUND_COLOR)
        self.canvas.paste(self.text_image.crop((0, top, self.canvas_width, bottom)), (0, self.text_top))

        x, w = int(self.canvas_width / 2), self.ARROW_HALF_WIDTH
        if self.page > 0:
            y = self.top_nav.height - 10
            self.image_draw.line((x - w, y + 6, x, y, x + w, y + 6), fill=GUIConstants.BUTTON_FONT_COLOR)
        if not self.button.is_selected:
            y = self.button.screen_y - 2
            self.image_draw.line((x - w, y - 6, x, y, x + w, y - 6), fill=GUIConstants.BUTTON_FONT_COLOR)


    def _run(self):
        while True:
            user_input = self.hw_inputs.wait_for(
                [HardwareButtonsConstants.KEY_UP, HardwareButtonsConstants.KEY_DOWN] + HardwareButtonsConstants.KEYS__ANYCLICK
            )

            with self.renderer.lock:
                if user_input == HardwareButtonsConstants.KEY_DOWN:
                    if self.page + 1 < len(self.pages):
                        self.page += 1
                    else:
                        self.button.is_selected = True

                elif user_input == HardwareButtonsConstants.KEY_UP:
                    if self.button.is_selected:
                        self.button.is_selected = False
                    else:
                        self.page = max(self.page - 1, 0)

                elif user_input in HardwareButtonsConstants.KEYS__ANYCLICK and self.button.is_selected:
                    return 0

                else:
                    continue

                self._render()
                self.renderer.show_image()



def _font(name: str, size: int):
    return Fonts.get_font(name, size)


def _icon_font(size: int = GUIConstants.ICON_INLINE_FONT_SIZE):
    return Fonts.get_font(GUIConstants.ICON_FONT_NAME__SEEDSIGNER, size, file_extension="otf")


def fit_word_image(image: Image.Image, width: int, height: int) -> Image.Image:
    """
    The photographed word scaled to fit (width, height), black ink on white,
    centered on a white box of that size: the paper as the camera saw it.
    """
    word = image.convert("RGB")
    scale = min(width / word.width, height / word.height)
    word = word.resize((max(1, int(word.width * scale)), max(1, int(word.height * scale))), Image.Resampling.LANCZOS)
    # the margins take the color of the paper: the median of the edge pixels of the crop
    gray = image.convert("L")
    edges = [gray.getpixel((x, y)) for x in range(gray.width) for y in (0, gray.height - 1)] + \
            [gray.getpixel((x, y)) for y in range(gray.height) for x in (0, gray.width - 1)]
    paper = sorted(edges)[len(edges) // 2]
    box = Image.new("RGB", (width, height), (paper, paper, paper))
    box.paste(word, (int((width - word.width) / 2), int((height - word.height) / 2)))
    return box



@dataclass
class HandwrittenSelectScreen(BaseScreen):
    """
    A drawn panel at the top (`_draw_panel`, subclasses) and a list of
    selectable items below it: KEY_UP and KEY_DOWN move the selection, a
    click returns the index of the selected item, KEY_LEFT returns
    RET_CODE__BACK_BUTTON (when `allow_back`). Items are buttons
    (`button_data`) unless a subclass draws its own (`_item_boxes`).
    """
    button_data: list = None
    selected_button: int = 0
    allow_back: bool = True
    button_top: int = None          # y of the first button; default: as low as the list allows

    def __post_init__(self):
        super().__post_init__()
        self.buttons = []
        height, gap = GUIConstants.BUTTON_HEIGHT, GUIConstants.LIST_ITEM_PADDING
        count = len(self.button_data or [])
        top = self.button_top if self.button_top is not None else \
            self.canvas_height - GUIConstants.EDGE_PADDING - count * height - (count - 1) * gap
        for i, option in enumerate(self.button_data or []):
            label = option.button_label if isinstance(option, ButtonOptionWithoutTranslation) else _(option.button_label)
            self.buttons.append(Button(
                text=label,
                icon_name=option.icon_name,
                icon_color=option.icon_color or GUIConstants.BUTTON_FONT_COLOR,
                is_icon_inline=True,
                screen_x=GUIConstants.EDGE_PADDING,
                screen_y=top + i * (height + gap),
                width=self.canvas_width - 2 * GUIConstants.EDGE_PADDING,
                height=height,
                font_name=GUIConstants.get_button_font_name(),
                font_size=GUIConstants.get_button_font_size(),
                font_color=option.button_label_color or GUIConstants.BUTTON_FONT_COLOR,
                is_scrollable_text=False,
            ))
        self.list_top = top
        self.components.extend(self.buttons)
        self.selected = self.selected_button
        self._select()


    def item_count(self) -> int:
        return len(self.buttons)


    def _select(self):
        for i, button in enumerate(self.buttons):
            button.is_selected = (i == self.selected - (self.item_count() - len(self.buttons)))


    def _draw_panel(self):
        pass


    def _render(self):
        super()._render()
        self._draw_panel()


    def _run(self):
        while True:
            keys = [HardwareButtonsConstants.KEY_UP, HardwareButtonsConstants.KEY_DOWN] + HardwareButtonsConstants.KEYS__ANYCLICK
            if self.allow_back:
                keys.append(HardwareButtonsConstants.KEY_LEFT)
            user_input = self.hw_inputs.wait_for(keys)
            with self.renderer.lock:
                if user_input == HardwareButtonsConstants.KEY_LEFT:
                    return RET_CODE__BACK_BUTTON
                if user_input in HardwareButtonsConstants.KEYS__ANYCLICK:
                    return self.selected
                if user_input == HardwareButtonsConstants.KEY_UP and self.selected > 0:
                    self.selected -= 1
                elif user_input == HardwareButtonsConstants.KEY_DOWN and self.selected + 1 < self.item_count():
                    self.selected += 1
                else:
                    continue
                self._select()
                self._render()
                self.renderer.show_image()



@dataclass
class HandwrittenChecksScreen(HandwrittenSelectScreen):
    """
    Result of a reading: a neutral `title` (e.g. "Scan result"), one row per
    check of `checks`, (label, state, detail, mono) with state "ok" (passed),
    "bad" (failed) or "none" (nothing to check) and `mono` true for a detail
    drawn in fixed width (a fingerprint, a code), and `note`, an optional text
    below them in `note_color` (the color of the state of the reading).
    """
    title: str = ""
    checks: list = None
    note: str = None
    note_color: str = GUIConstants.BODY_FONT_COLOR
    allow_back: bool = False

    ROW_HEIGHT = 23

    def _draw_panel(self):
        draw = self.image_draw
        width = self.canvas_width
        title_font = _font(GUIConstants.get_button_font_name(), GUIConstants.get_top_nav_title_font_size())
        body = _font(GUIConstants.get_body_font_name(), GUIConstants.get_body_font_size())
        label = _font(GUIConstants.get_body_font_name(), GUIConstants.LABEL_FONT_SIZE)
        detail = _font(GUIConstants.FIXED_WIDTH_EMPHASIS_FONT_NAME, GUIConstants.get_body_font_size() + 1)
        icons = _icon_font(GUIConstants.ICON_FONT_SIZE - 2)
        y = 6
        draw.text((width // 2, y), self.title, font=title_font, fill=GUIConstants.BODY_FONT_COLOR, anchor="ma")
        y += 32
        x0 = GUIConstants.EDGE_PADDING + 4
        for text, state, value, mono in self.checks or []:
            icon, color = {
                "ok": (SeedSignerIconConstants.CHECK, GUIConstants.SUCCESS_COLOR),
                "bad": (SeedSignerIconConstants.ERROR, GUIConstants.DIRE_WARNING_COLOR),
            }.get(state, (None, GUIConstants.LABEL_FONT_COLOR))
            if icon:
                draw.text((x0, y + 1), icon, font=icons, fill=color)
            else:
                draw.line((x0 + 4, y + 11, x0 + 14, y + 11), fill=color, width=2)
            draw.text((x0 + 28, y + 2), text, font=body,
                      fill=GUIConstants.BODY_FONT_COLOR if state != "none" else GUIConstants.LABEL_FONT_COLOR)
            if value:
                draw.text((width - x0, y + 2), value, font=detail if mono else label,
                          fill=color if state == "bad" or mono else GUIConstants.LABEL_FONT_COLOR, anchor="ra")
            y += self.ROW_HEIGHT
        if self.note:
            for line in _wrap(self.note, label, width - 2 * x0)[:max(0, (self.list_top - 2 - y) // 18)]:
                draw.text((x0, y), line, font=label, fill=self.note_color)
                y += 18



def _wrap(text: str, font, width: int) -> list[str]:
    lines = []
    for word in text.split():
        if lines and font.getlength(lines[-1] + " " + word) <= width:
            lines[-1] += " " + word
        else:
            lines.append(word)
    return lines



@dataclass
class HandwrittenWordCheckScreen(HandwrittenSelectScreen):
    """
    One word to check: its position, a mark when the reader is unsure of
    it, the photographed word as large as the screen allows, an optional
    `note` (e.g. the word suggested by the Word Check Code), and the readings
    as buttons, the most likely selected: one click confirms it.
    """
    position: str = ""              # e.g. "Word 5 of 12"
    flag: str = None                # e.g. "Unsure", drawn in the warning color
    word_image: Image.Image = None
    note: str = None

    HEADER = 24

    def __post_init__(self):
        super().__post_init__()
        top = self.HEADER
        bottom = self.list_top - (22 if self.note else 6)
        self.word_box = fit_word_image(self.word_image, self.canvas_width - 2 * 4, bottom - top)
        self.paste_images.append((self.word_box, (4, top)))


    def _draw_panel(self):
        draw = self.image_draw
        label = _font(GUIConstants.get_body_font_name(), GUIConstants.LABEL_FONT_SIZE + 1)
        draw.text((6, 3), self.position, font=label, fill=GUIConstants.BODY_FONT_COLOR)
        if self.flag:
            icons = _icon_font(16)
            text_w = label.getlength(self.flag)
            draw.text((self.canvas_width - 6, 3), self.flag, font=label, fill=GUIConstants.WARNING_COLOR, anchor="ra")
            draw.text((self.canvas_width - 6 - text_w - 20, 4), SeedSignerIconConstants.WARNING, font=icons,
                      fill=GUIConstants.WARNING_COLOR)
        if self.note:
            y = self.list_top - 20
            draw.text((self.canvas_width // 2, y), self.note, font=label, fill=GUIConstants.INFO_COLOR, anchor="ma")



@dataclass
class HandwrittenCheckCodeScreen(ButtonListScreen):
    """
    The Word Check Code of the seed loaded (experimental, docs/handwritten_seeds.md), in large
    fixed-width capitals, with what it brings: written with the words, anywhere on the
    page, it confirms them all at once at the next scan. `warning`, when given, is shown
    below the text, in the warning color; the code and the texts are then set smaller, the
    code right under the top nav, so that the screen does not scroll and no text touches
    the button. Returns 0 when the button is clicked.
    """
    title: str = _mft("Word Check")
    code: str = ""
    text: str = _mft("Your Word Check Code. Write it with your words and the fingerprint: checking them becomes optional. Keep it secret.")
    warning: str = None
    code_font_size: int = 44
    code_font_size_with_warning: int = 32

    def __post_init__(self):
        if not self.button_data:
            self.button_data = [ButtonOption("Done")]
        self.is_bottom_list = True
        super().__post_init__()

        code = TextArea(
            text=self.code,
            width=self.canvas_width,
            screen_y=self.top_nav.height + (0 if self.warning else GUIConstants.COMPONENT_PADDING),
            font_name=GUIConstants.FIXED_WIDTH_EMPHASIS_FONT_NAME,
            font_size=self.code_font_size_with_warning if self.warning else self.code_font_size,
            font_color=GUIConstants.ACCENT_COLOR,
            auto_line_break=False,
        )
        self.components.append(code)

        bottom = self.buttons[0].screen_y
        if not self.warning:
            next_y = code.screen_y + code.height + GUIConstants.COMPONENT_PADDING
            self.components.append(TextArea(
                text=_(self.text),
                width=self.canvas_width,
                height=bottom - next_y,
                screen_y=next_y,
            ))
            return

        # with the warning, the texts are smaller and the paddings reduced to fit 240 x 240
        text = TextArea(
            text=_(self.text),
            width=self.canvas_width,
            screen_y=code.screen_y + code.height + GUIConstants.COMPONENT_PADDING,
            font_size=GUIConstants.BODY_FONT_MIN_SIZE,
        )
        self.components.append(text)
        next_y = text.screen_y + text.height + GUIConstants.COMPONENT_PADDING // 2
        self.components.append(TextArea(
            text=_(self.warning),
            width=self.canvas_width,
            screen_y=next_y,
            font_size=GUIConstants.BODY_FONT_MIN_SIZE,
            font_color=GUIConstants.WARNING_COLOR,
        ))
