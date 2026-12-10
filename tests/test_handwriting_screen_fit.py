"""
The texts of the handwriting screens fit the 240 x 240 display: on the scan result, each
label ends before its value, for the longest values of every row; on the fingerprint and
Word Check screens, no text reaches the button.
"""
import itertools

import pytest
from unittest.mock import MagicMock, patch
from PIL import Image, ImageDraw

# Must import test base before the Controller
from base import BaseTest

from seedsigner.gui.components import GUIConstants, SeedSignerIconConstants, TextArea
from seedsigner.gui.screens.handwritten_screens import HandwrittenCheckCodeScreen, HandwrittenChecksScreen
from seedsigner.gui.screens.screen import ButtonOption, LargeIconStatusScreen
from seedsigner.views import handwritten_views as hv


FINGERPRINT, CODE = "73C5DA0A", "SJZ GJK"
CONFIDENCE = [(hv.HandwrittenStatusView.CONFIDENCE_VALUES[k], "ok" if k == 3 else "bad") for k in (1, 2, 3)]
FINGERPRINTS = [("ok", FINGERPRINT, True), ("bad", FINGERPRINT, True), ("none", "not found", False), ("none", "unreadable", False)]
CODES = [("ok", CODE, True), ("bad", CODE, True), ("none", "not found", False), ("none", "unreadable", False)]
MIN_GAP = 4


class RecordingDraw(ImageDraw.ImageDraw):
    """ An ImageDraw that keeps the bounding box of every text it draws """
    def __init__(self, image):
        super().__init__(image)
        self.texts = []

    def text(self, xy, text, *args, **kwargs):
        bbox_kwargs = {k: v for k, v in kwargs.items() if k in ("font", "anchor")}
        self.texts.append((text, self.textbbox(xy, text, **bbox_kwargs)))
        return super().text(xy, text, *args, **kwargs)


class TestHandwritingScreenFit(BaseTest):
    def setup_method(self):
        super().setup_method()
        from seedsigner.gui.renderer import Renderer
        self.canvas = Image.new("RGB", (240, 240))
        self.draw = RecordingDraw(self.canvas)
        self.mock_renderer = MagicMock()
        self.mock_renderer.canvas_width = 240
        self.mock_renderer.canvas_height = 240
        self.mock_renderer.canvas = self.canvas
        self.mock_renderer.draw = self.draw
        self.renderer_patch = patch.object(Renderer, "get_instance", return_value=self.mock_renderer)


    def assert_texts_above_button(self, screen, button_top: int):
        areas = [c for c in screen.components if isinstance(c, TextArea)]
        assert areas
        for area in areas:
            assert area.screen_y + area.height <= button_top, f"{area.text!r} reaches the button"


    @pytest.mark.parametrize("confidence,fingerprint,code", list(itertools.product(CONFIDENCE, FINGERPRINTS, CODES)))
    def test_scan_result_labels_clear_of_values(self, confidence, fingerprint, code):
        checks = [("Confidence", confidence[1], confidence[0], False), ("Checksum", "ok", "24 words", False),
                  ("Fingerprint", *fingerprint), ("Word Check", *code)]
        with self.renderer_patch:
            screen = HandwrittenChecksScreen(title="Scan result", checks=checks, note="Not verified: no fingerprint. Check each word.",
                                             button_data=[ButtonOption("Check 24 words")])
            screen._draw_panel()
        boxes = dict(self.draw.texts)
        for label, _state, value, _mono in checks:
            assert boxes[label][2] + MIN_GAP <= boxes[value][0], f"{label!r} touches {value!r}"
            assert boxes[value][2] <= 240


    def test_scan_result_label_is_the_one_of_the_view(self):
        """ The label tested above is the one the view gives """
        assert "Confidence" in open(hv.__file__).read().split("def checks")[1].split("return rows")[0]


    def test_fingerprint_text_fits(self):
        with self.renderer_patch:
            screen = LargeIconStatusScreen(title="Fingerprint", status_icon_name=SeedSignerIconConstants.FINGERPRINT,
                                           status_color=GUIConstants.ACCENT_COLOR, status_headline=FINGERPRINT,
                                           text="Fingerprint of your seed. Write it near your words: it lets Haller verify them next time.",
                                           show_back_button=True, button_data=[ButtonOption("Next")])
        self.assert_texts_above_button(screen, screen.buttons[0].screen_y)


    def test_word_check_text_fits(self):
        """ From the backup options: the full text, no warning """
        with self.renderer_patch:
            screen = HandwrittenCheckCodeScreen(code=CODE, button_data=[ButtonOption("Done")])
        self.assert_texts_above_button(screen, screen.buttons[0].screen_y)


    def test_word_check_with_warning_fits(self):
        """ After the words were confirmed: the shorter text of the view and its warning """
        view = hv.HandwrittenWriteCodeView
        with self.renderer_patch:
            screen = HandwrittenCheckCodeScreen(code=CODE, text=view.TEXT, warning=view.WARNING, show_back_button=False,
                                                button_data=[view.NEXT])
        self.assert_texts_above_button(screen, screen.buttons[0].screen_y)


    def test_word_check_full_text_with_warning_does_not_fit(self):
        """ Why the view gives a shorter text with the warning """
        with self.renderer_patch:
            screen = HandwrittenCheckCodeScreen(code=CODE, warning=hv.HandwrittenWriteCodeView.WARNING, show_back_button=False,
                                                button_data=[ButtonOption("Next")])
        with pytest.raises(AssertionError):
            self.assert_texts_above_button(screen, screen.buttons[0].screen_y)
