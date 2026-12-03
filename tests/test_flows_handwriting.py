import io
import sys
import time
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image, ImageColor, ImageDraw

# Must import test base before the Controller
from base import BaseTest, FlowTest, FlowStep, FlowTestInvalidButtonDataSelectionException

from handwriting_stub import not_found, stub_reading
from seedsigner.gui.screens.screen import RET_CODE__BACK_BUTTON
from seedsigner.hardware.camera import Camera
from seedsigner.models.settings_definition import SettingsConstants
from seedsigner.views import handwritten_views, seed_views
from seedsigner.views.view import MainMenuView, View


VALID_MNEMONIC = ["abandon"] * 11 + ["about"]
INVALID_MNEMONIC = ["abandon"] * 12



def make_photo() -> bytes:
    """ JPEG data, as returned by Camera.capture_jpeg() """
    stream = io.BytesIO()
    Image.new("RGB", (2592, 1944), "white").save(stream, format="jpeg")
    return stream.getvalue()



class TestHandwritingFlows(FlowTest):

    def setup_method(self):
        super().setup_method()
        self.settings.set_value(SettingsConstants.SETTING__HANDWRITTEN_SEEDS, SettingsConstants.OPTION__ENABLED)


    def scan_steps(self, reading) -> list[FlowStep]:
        return [
            FlowStep(MainMenuView, button_data_selection=MainMenuView.SEEDS),
            FlowStep(seed_views.SeedsMenuView, is_redirect=True),  # No seeds loaded: redirects to LoadSeedView
            FlowStep(seed_views.LoadSeedView, button_data_selection=seed_views.LoadSeedView.SCAN_HANDWRITTEN),
            FlowStep(handwritten_views.HandwrittenScanView, screen_return_value=make_photo()),
            FlowStep(handwritten_views.HandwrittenReadView, screen_return_value=reading),
        ]


    def test_option_disabled_by_default(self):
        """
        The handwritten seed option is only offered once enabled in the advanced settings.
        """
        from seedsigner.controller import Controller
        self.settings.set_value(SettingsConstants.SETTING__HANDWRITTEN_SEEDS, SettingsConstants.OPTION__DISABLED)

        with pytest.raises(FlowTestInvalidButtonDataSelectionException):
            self.run_sequence([
                FlowStep(seed_views.LoadSeedView, button_data_selection=seed_views.LoadSeedView.SCAN_HANDWRITTEN),
            ])

        with pytest.raises(FlowTestInvalidButtonDataSelectionException):
            self.run_sequence([
                FlowStep(seed_views.SeedSelectSeedView, button_data_selection=seed_views.SeedSelectSeedView.SCAN_HANDWRITTEN),
            ], initial_destination_view_args=dict(flow=Controller.FLOW__VERIFY_SINGLESIG_ADDR))


    def test_reading_failure_flow(self):
        """
        A reading failure offers to retake the photo or to cancel.
        """
        failure = not_found("WRONG_COUNT", 11)
        self.run_sequence(self.scan_steps(failure) + [
            FlowStep(handwritten_views.HandwrittenReadFailedView, button_data_selection=handwritten_views.HandwrittenReadFailedView.RETAKE),
            FlowStep(handwritten_views.HandwrittenScanView, screen_return_value=make_photo()),
            FlowStep(handwritten_views.HandwrittenReadView, screen_return_value=failure),
            FlowStep(handwritten_views.HandwrittenReadFailedView, button_data_selection=handwritten_views.HandwrittenReadFailedView.CANCEL),
            FlowStep(MainMenuView),
        ])


    @pytest.mark.parametrize("failure, found", [("WORDS_CUT_OFF", 0), ("CARD_CUT_OFF", 0), ("TOO_SMALL", 0),
                                                ("WRONG_COUNT", 11), ("NO_WORDS", 0)])
    def test_reading_failure_passed_on(self, failure, found):
        """
        The cause of a failure (words or card cut off, words too small, a number of words
        that is not a seed length) is passed on to the failure screen.
        """
        def check(view: handwritten_views.HandwrittenReadFailedView):
            assert (view.failure, view.found) == (failure, found)

        self.run_sequence(self.scan_steps(not_found(failure, found)) + [
            FlowStep(handwritten_views.HandwrittenReadFailedView, before_run=check, button_data_selection=handwritten_views.HandwrittenReadFailedView.CANCEL),
            FlowStep(MainMenuView),
        ])


    def test_scan_back_button(self):
        self.run_sequence([
            FlowStep(MainMenuView, button_data_selection=MainMenuView.SEEDS),
            FlowStep(seed_views.SeedsMenuView, is_redirect=True),
            FlowStep(seed_views.LoadSeedView, button_data_selection=seed_views.LoadSeedView.SCAN_HANDWRITTEN),
            FlowStep(handwritten_views.HandwrittenScanView, screen_return_value=RET_CODE__BACK_BUTTON),
            FlowStep(seed_views.LoadSeedView),
        ])


    def test_read_function_calls_engine(self):
        """
        The reading screen's function decodes the photo upright and in grayscale, shows it,
        and passes it to `haller.read` with the screen's progress callback.
        """
        from seedsigner.helpers import haller
        reading = stub_reading(VALID_MNEMONIC)
        screen = MagicMock()

        handwritten_views._PhotoHolder.put(make_photo())
        view = handwritten_views.HandwrittenReadView()
        with patch.object(haller, "read", return_value=reading) as read:
            with patch.object(View, "run_screen", side_effect=lambda Screen_cls, read_function: read_function(screen)):
                destination = view.run()

        photo = read.call_args.args[0]
        assert photo.mode == "L" and photo.size == (1944, 2592)
        screen.show_photo.assert_called_once_with(photo)
        read.assert_called_once_with(photo, on_progress=screen.show_progress)
        assert destination.View_cls == handwritten_views.HandwrittenStatusView
        assert destination.view_args["review"].reading is reading
        assert destination.skip_current_view



class HandwrittenScreenTestBase(BaseTest):

    def setup_method(self):
        super().setup_method()

        from seedsigner.gui.renderer import Renderer
        self.mock_renderer = MagicMock()
        self.mock_renderer.canvas_width = 240
        self.mock_renderer.canvas_height = 240
        self.renderer_patch = patch.object(Renderer, "get_instance", return_value=self.mock_renderer)



class TestHandwrittenScanScreen(HandwrittenScreenTestBase):

    def build_screen(self, mock_camera: MagicMock, left_script: list, anyclick_script: list):
        from seedsigner.gui.screens.handwritten_screens import HandwrittenScanScreen

        with self.renderer_patch:
            with patch.object(Camera, "get_instance", return_value=mock_camera):
                screen = HandwrittenScanScreen()

        left_feed = list(left_script)
        anyclick_feed = list(anyclick_script)

        def check_for_low(key=None, keys=None):
            if keys is None:
                return left_feed.pop(0) if left_feed else False
            return anyclick_feed.pop(0) if anyclick_feed else False

        screen.hw_inputs = MagicMock()
        screen.hw_inputs.check_for_low.side_effect = check_for_low
        # No recorded edge unless a test scripts some
        screen.hw_inputs.GPIO.event_detected.return_value = False
        return screen


    def build_edge_screen(self, mock_camera: MagicMock, levels: list, edges: dict, edge_detection: bool = True):
        """
        Screen with concrete key numbers. `levels`: level of the click keys at each
        check (False once exhausted); `edges`: key -> list of results of
        `event_detected` for that key, one per read (False once exhausted).
        """
        from seedsigner.gui.screens import handwritten_screens

        keys = MagicMock()
        keys.KEYS__ANYCLICK = [33, 40, 38, 36]
        keys.KEY_LEFT = 29
        self.keys_patch = patch.object(handwritten_screens, "HardwareButtonsConstants", keys)
        self.keys_patch.start()

        with self.renderer_patch:
            with patch.object(Camera, "get_instance", return_value=mock_camera):
                screen = handwritten_screens.HandwrittenScanScreen()

        level_feed = list(levels)
        edge_feed = {key: list(results) for key, results in edges.items()}

        def check_for_low(key=None, keys=None):
            if keys is None:
                return False
            return level_feed.pop(0) if level_feed else False

        def event_detected(key):
            feed = edge_feed.get(key)
            return feed.pop(0) if feed else False

        def add_event_detect(key, edge):
            if not edge_detection:
                raise RuntimeError("Failed to add edge detection")

        screen.hw_inputs = MagicMock()
        screen.hw_inputs.check_for_low.side_effect = check_for_low
        screen.hw_inputs.GPIO.event_detected.side_effect = event_detected
        screen.hw_inputs.GPIO.add_event_detect.side_effect = add_event_detect
        screen.RELEASE_SETTLE_S = 0
        return screen


    def edge_camera(self) -> MagicMock:
        mock_camera = MagicMock()
        mock_camera.read_single_frame_preview.return_value = Image.new("RGB", (240, 320))
        mock_camera.capture_jpeg.return_value = make_photo()
        return mock_camera


    def test_brief_click_between_two_checks(self):
        """
        A click pressed and released while a preview frame was read and drawn is seen
        by its recorded edge: the photo is taken although no check saw the key low.
        """
        mock_camera = self.edge_camera()
        try:
            # Opening click already released; KEY1 (40) clicked during the third frame.
            # Edge reads of KEY1: release drain, then one per loop turn.
            screen = self.build_edge_screen(mock_camera, levels=[False], edges={40: [False, False, False, False, True]})
            result = screen._run()
        finally:
            self.keys_patch.stop()

        assert result is mock_camera.capture_jpeg.return_value
        assert mock_camera.read_single_frame_preview.call_count == 3
        # Edge detection asked on the four click keys and the back key, removed at the end
        gpio = screen.hw_inputs.GPIO
        assert sorted(c.args[0] for c in gpio.add_event_detect.call_args_list) == [29, 33, 36, 38, 40]
        assert sorted(c.args[0] for c in gpio.remove_event_detect.call_args_list) == [29, 33, 36, 38, 40]


    def test_opening_click_and_its_release_bounces_do_not_take_the_photo(self):
        """
        Edges recorded while the opening click is held, and those of the bounces of its
        release, do not take the photo; a click after it does.
        """
        mock_camera = self.edge_camera()
        try:
            # KEY_PRESS (33): held for two turns with bounces, released on the third
            # (edge of the release bounce read by the drain), then nothing for two
            # turns, then a brief click.
            screen = self.build_edge_screen(
                mock_camera,
                levels=[True, True, False],
                edges={33: [True, True, True, True, False, False, True]},
            )
            result = screen._run()
        finally:
            self.keys_patch.stop()

        assert result is mock_camera.capture_jpeg.return_value
        # Photo at the 7th edge read: turns 1 to 3 (holding, release and drain), 4, 5, 6
        assert mock_camera.read_single_frame_preview.call_count == 5


    def test_brief_back_press(self):
        """A brief press of KEY_LEFT between two checks goes back."""
        mock_camera = self.edge_camera()
        try:
            screen = self.build_edge_screen(mock_camera, levels=[False], edges={29: [False, False, True]})
            result = screen._run()
        finally:
            self.keys_patch.stop()

        assert result == RET_CODE__BACK_BUTTON
        mock_camera.capture_jpeg.assert_not_called()
        mock_camera.stop_single_frame_mode.assert_called_once()
        assert len(screen.hw_inputs.GPIO.remove_event_detect.call_args_list) == 5


    def test_without_edge_detection_the_level_is_read(self):
        """
        When the GPIO library cannot record edges, the screen reads the level of the
        keys as before and removes no edge detection.
        """
        mock_camera = self.edge_camera()
        try:
            screen = self.build_edge_screen(mock_camera, levels=[True, False, False, True], edges={},
                                            edge_detection=False)
            result = screen._run()
        finally:
            self.keys_patch.stop()

        assert result is mock_camera.capture_jpeg.return_value
        screen.hw_inputs.GPIO.event_detected.assert_not_called()
        screen.hw_inputs.GPIO.remove_event_detect.assert_not_called()


    def test_edge_detection_removed_on_error(self):
        """An error while the preview runs still removes the edge detection."""
        mock_camera = self.edge_camera()
        mock_camera.read_single_frame_preview.side_effect = OSError("camera")
        try:
            screen = self.build_edge_screen(mock_camera, levels=[False], edges={})
            with pytest.raises(OSError):
                screen._run()
        finally:
            self.keys_patch.stop()

        assert len(screen.hw_inputs.GPIO.remove_event_detect.call_args_list) == 5


    def test_click_captures_full_resolution_photo(self):
        """
        A click made after the opening click was released takes the photo at the full
        camera resolution and returns it.
        """
        from seedsigner.gui.screens.handwritten_screens import HandwrittenScanScreen
        photo = make_photo()
        mock_camera = MagicMock()
        mock_camera.read_single_frame_preview.return_value = Image.new("RGB", (240, 320))
        mock_camera.capture_jpeg.return_value = photo

        # Opening click still held, then released, then a new click
        screen = self.build_screen(mock_camera, left_script=[], anyclick_script=[True, True, False, True])
        result = screen._run()

        assert result is photo
        # The preview and the photo come from the same camera mode: no switch at the click
        mock_camera.start_video_stream_mode.assert_not_called()
        mock_camera.start_single_frame_mode.assert_called_once_with(
            resolution=HandwrittenScanScreen.PHOTO_RESOLUTION,
            framerate=HandwrittenScanScreen.PHOTO_FRAMERATE,
        )
        mock_camera.capture_jpeg.assert_called_once_with()
        mock_camera.stop_single_frame_mode.assert_called_once()


    def test_preview_shows_whole_frame(self):
        """
        The preview shows the whole camera frame, as large as the display allows, and
        the instructions are drawn beside it without covering it.
        """
        # Portrait frame (as returned after rotation) with lime bands at the top and
        # bottom, which must stay visible
        frame = Image.new("RGB", (240, 320), "red")
        frame.paste("lime", (0, 0, 240, 40))
        frame.paste("lime", (0, 280, 240, 320))
        mock_camera = MagicMock()
        mock_camera.read_single_frame_preview.return_value = frame
        mock_camera.capture_jpeg.return_value = make_photo()

        canvas = Image.new("RGB", (240, 240))
        self.mock_renderer.canvas = canvas
        self.mock_renderer.draw = ImageDraw.Draw(canvas)
        shown = []
        self.mock_renderer.show_image.side_effect = lambda: shown.append(canvas.copy())

        screen = self.build_screen(mock_camera, left_script=[], anyclick_script=[False, True])
        screen._run()

        preview, capturing = shown
        # The image is 180 x 240, centered: its top and bottom bands are visible and
        # nothing is drawn over it
        assert preview.getpixel((120, 2)) == (0, 255, 0) and preview.getpixel((120, 237)) == (0, 255, 0)
        assert all(preview.getpixel((x, y)) == (255, 0, 0) for x in range(31, 209, 4) for y in range(32, 208, 4))
        assert preview.getpixel((29, 120)) == (0, 0, 0) and preview.getpixel((210, 120)) == (0, 0, 0)

        # One icon in each side band, near mid-height, and no text: the lit pixels of
        # each band fit in a box about one icon high
        def lit_box(image, box):
            points = [(x, y) for x in range(box[0], box[2]) for y in range(box[1], box[3]) if image.getpixel((x, y)) != (0, 0, 0)]
            assert points
            xs, ys = [x for x, _ in points], [y for _, y in points]
            return min(xs), min(ys), max(xs), max(ys)
        for box in ((0, 0, 30, 240), (210, 0, 240, 240)):
            left, top, right, bottom = lit_box(preview, box)
            assert bottom - top < 30 and top > 100 and bottom < 140

        # At the click the camera icon turns to the accent color; the image and the
        # back icon do not change
        from seedsigner.gui.components import GUIConstants
        accent = ImageColor.getrgb(GUIConstants.ACCENT_COLOR)
        assert accent not in [preview.getpixel((x, y)) for x in range(210, 240) for y in range(240)]
        assert accent in [capturing.getpixel((x, y)) for x in range(210, 240) for y in range(240)]
        assert capturing.crop((0, 0, 210, 240)).tobytes() == preview.crop((0, 0, 210, 240)).tobytes()

        # A landscape frame (other camera rotation) takes the whole width, the
        # icons go below it
        image, xy = screen.fit_display(Image.new("RGB", (320, 240)))
        assert image.size == (240, 180) and xy == (0, 30)


    def test_back_button(self):
        mock_camera = MagicMock()
        screen = self.build_screen(mock_camera, left_script=[True], anyclick_script=[])

        assert screen._run() == RET_CODE__BACK_BUTTON
        mock_camera.stop_single_frame_mode.assert_called_once()
        mock_camera.capture_jpeg.assert_not_called()



def progress(fraction=0.0, stage="FIND", done=None, total=None, attempt=1, kind="first", document=None, word=None,
             text=None, outline=None):
    """ An event of haller.read (haller.Progress) """
    from seedsigner.helpers.haller import Progress, Stage
    return Progress(fraction, Stage[stage], done, total, attempt, kind, document, word, text, outline)


def document(id=0, count=12, kind="list", top=200, step=100):
    """ A document of 12 words in a column, each word 80 pixels high, `step` pixels apart """
    from seedsigner.helpers.haller import Document
    outline = ((100, top), (900, top), (900, top + step * (count - 1) + 80), (100, top + step * (count - 1) + 80))
    return Document(id, kind, count, outline, True)


def word_outline(k, top=200, step=100, left=100):
    return ((left, top + step * k), (left + 800, top + step * k), (left + 800, top + step * k + 80), (left, top + step * k + 80))



class TestHandwrittenReadingScreen(HandwrittenScreenTestBase):

    def run_screen(self, read_function):
        from seedsigner.gui.screens.handwritten_screens import HandwrittenReadingScreen

        with self.renderer_patch:
            screen = HandwrittenReadingScreen(read_function=read_function)
            screen.reading_thread.start()
            return screen, screen._run()


    def test_returns_reading_result(self):
        fractions = []

        def read_function(screen):
            screen.show_progress(progress(0.5))
            fractions.append(screen.fraction)
            return "result"

        screen, result = self.run_screen(read_function)

        assert result == "result"
        # The bar shows the fraction of the engine
        assert fractions == [0.5]
        # The last image before the next screen shows the full bar
        assert screen.fraction == 1.0


    def test_attempts_said_in_words(self):
        """
        A new attempt is said in words, numbered at its first try; the bar never goes
        back.
        """
        seen = []

        def read_function(screen):
            screen.show_progress(progress(0.6))
            screen.show_progress(progress(0.7, attempt=2, kind="list"))
            seen.append(screen.context)
            screen.show_progress(progress(0.65, attempt=3, kind="crossed"))
            seen.append((screen.context, screen.fraction))
            return None

        self.run_screen(read_function)

        assert seen == ["Try 2: as a list", ("Try 3: no crossed-out words", 0.7)]


    def test_stage_lines(self):
        """
        The second line says the step under way and its counter; the first one the
        document found, during the first attempt. The word outlined is shown with its
        first reading, also when it is read again.
        """
        page = document()
        seen = []

        def read_function(screen):
            screen.show_photo(Image.new("L", (1944, 2592), 200))
            seen.append(screen.action)
            screen.show_progress(progress(0.1, "NUMBERS", 3, 12))
            seen.append((screen.action, screen.counter))
            screen.show_progress(progress(0.2, "FINGERPRINT", 4))
            seen.append((screen.action, screen.counter))
            screen.show_progress(progress(0.3, "WORDS", 5, 12, document=page, word=4, text="humor", outline=word_outline(4)))
            seen.append((screen.context, screen.action, screen.counter, screen.word))
            screen.show_progress(progress(0.4, "REREAD", 1, 12, document=page, word=0, text="abandon", outline=word_outline(0)))
            screen.show_progress(progress(0.5, "REREAD", 2, 12, document=page, word=4, text="human", outline=word_outline(4)))
            seen.append((screen.action, screen.word))
            screen.show_progress(progress(0.6, "CODE"))
            seen.append(screen.action)
            screen._render_reading()
            return None

        self.run_screen(read_function)

        assert seen == [
            "Finding the words",
            ("Reading line numbers", "3/12"),
            ("Reading the fingerprint", "4"),
            ("12 lines found", "Reading the words", "5/12", (4, 12, "humor")),
            ("Re-reading unclear words", (4, 12, "humor")),
            "Reading the check code",
        ]


    def test_new_attempt_starts_from_the_photo(self):
        """
        A new hypothesis shows the whole photo again, then its own area of the words;
        the first one taken up again shows what it showed.
        """
        first, other = document(0), document(1, top=300)
        seen = []

        def read_function(screen):
            screen.show_photo(Image.new("L", (1944, 2592), 200))
            whole = screen.whole
            screen.show_progress(progress(0.5, "WORDS", document=first, word=11, text="zoo", outline=word_outline(11)))
            outlined, word = screen.outlined, screen.word
            screen.show_progress(progress(0.9, attempt=2, kind="list"))
            seen.append(screen.current_image() is whole and screen.word is None)
            screen.show_progress(progress(0.91, "WORDS", attempt=2, kind="list", document=other, word=0, text="abandon",
                                          outline=word_outline(0, top=300)))
            seen.append(screen.outlined[1] == 0 and screen.current_image() is not whole)
            screen.show_progress(progress(0.92, attempt=3, kind="first"))
            seen.append((screen.outlined, screen.word, screen.context) == (outlined, word, "12 lines found"))
            return None

        self.run_screen(read_function)

        assert seen == [True, True, True]


    def test_redraws_while_nothing_is_reported(self):
        """
        The screen is redrawn at least every IDLE_INTERVAL seconds, the ribs of the bar
        moved, even when the reading reports nothing.
        """
        from seedsigner.gui.screens.handwritten_screens import HandwrittenReadingScreen

        def read_function(screen):
            time.sleep(2.5 * HandwrittenReadingScreen.IDLE_INTERVAL)
            return None

        screen, _ = self.run_screen(read_function)

        # two idle redraws at least, plus the last image
        assert self.mock_renderer.show_image.call_count >= 3


    def test_photo_and_words_shown(self):
        """
        The photo, then the area of the words with each word read outlined, are prepared
        by the reading thread and drawn within the screen.
        """
        page = document()
        shown = []

        def read_function(screen):
            screen.show_photo(Image.new("L", (1944, 2592), 200))
            screen._render_reading()
            shown.append(screen.image.size)
            for k in range(12):
                screen.show_progress(progress(0.5, "WORDS", k + 1, 12, document=page, word=k, text="abandon",
                                              outline=word_outline(k)))
                screen._render_reading()
            return screen

        screen, _ = self.run_screen(read_function)

        left, top, right, bottom = screen.area
        assert shown[0][0] <= right - left and shown[0][1] <= bottom - top
        assert screen.word == (11, 12, "abandon")
        assert screen.image.width <= right - left - screen.TEXT_WIDTH and screen.image.height <= bottom - top
        # The word being read is outlined in the accent color
        from seedsigner.gui.components import GUIConstants
        assert ImageColor.getrgb(GUIConstants.ACCENT_COLOR) in screen.image.getdata()


    def test_trail_of_the_words_read(self):
        """
        The words already read in the stage stay outlined in TRAIL_COLOR, the word read
        in the accent color; a new stage starts a new trail.
        """
        from seedsigner.gui.components import GUIConstants
        page = document(step=200)
        seen = []

        def read_function(screen):
            screen.show_photo(Image.new("L", (1944, 2592), 200))
            trail, accent = ImageColor.getrgb(screen.TRAIL_COLOR), ImageColor.getrgb(GUIConstants.ACCENT_COLOR)

            def rows(color):
                # rows of the thumbnail holding the color
                image = screen.current_image()
                return {y for y in range(image.height) for x in range(image.width) if image.getpixel((x, y)) == color}

            def read(k, stage="WORDS"):
                screen.show_progress(progress(0.5, stage, document=page, word=k, text="abandon", outline=word_outline(k, step=200)))

            read(0)
            seen.append((len(rows(trail)), len(rows(accent)) > 0))
            for k in range(1, 4):
                read(k)
            # three words read before the one outlined, drawn on the thumbnail of the stage
            seen.append(screen.trail[1] == [0, 1, 2, 3] and len(rows(trail)) > 0)
            first_pass = len(rows(trail))
            read(0, "REREAD")
            seen.append(screen.trail[1] == [0] and len(rows(trail)) < first_pass)
            return None

        self.run_screen(read_function)

        assert seen == [(0, True), True, True]


    def test_redraw_on_each_word(self):
        """
        A change of the word outlined is drawn WORD_INTERVAL seconds after the last
        redraw; other changes RENDER_INTERVAL seconds after it.
        """
        page = document()
        seen = []

        def read_function(screen):
            screen.WORD_INTERVAL = 0.2
            screen.show_progress(progress(0.1, "WORDS", document=page, word=0, text="abandon", outline=word_outline(0)))
            shown, version = screen.outlined, screen.version
            screen.show_progress(progress(0.2, "WORDS", document=page, word=1, text="ability", outline=word_outline(1)))
            seen.append(screen.render_due(10.25, 10.0, version, shown))
            seen.append(screen.render_due(10.15, 10.0, version, shown))
            # a change of the counter only
            screen.show_progress(progress(0.3, "FINGERPRINT", 2, document=page, word=1, text="ability", outline=word_outline(1)))
            seen.append(screen.render_due(10.25, 10.0, version, screen.outlined))
            seen.append(screen.render_due(10.75, 10.0, version, screen.outlined))
            seen.append(screen.render_due(10.5, 10.0, screen.version, screen.outlined))
            return None

        self.run_screen(read_function)

        assert seen == [True, False, False, True, False]


    def test_reraises_reading_error(self):
        def read_function(screen):
            raise ValueError("No seed words found")

        with pytest.raises(ValueError, match="No seed words found"):
            self.run_screen(read_function)



class TestHandwrittenNoticeScreen(HandwrittenScreenTestBase):

    def build_screen(self, inputs: list):
        from seedsigner.gui.screens.handwritten_screens import HandwrittenNoticeScreen
        self.mock_renderer.canvas = Image.new("RGB", (240, 240))

        with self.renderer_patch:
            screen = HandwrittenNoticeScreen(
                title="12 words read",
                status_headline="Words to check: 2",
                paragraphs=[(None, "Some words could not be read with certainty. " * 4)] * 3,
            )
        screen.hw_inputs = MagicMock()
        screen.hw_inputs.wait_for.side_effect = inputs
        return screen


    def run(self, screen):
        # The hardware buttons module is mocked: give it a real list of click keys
        from seedsigner.hardware.buttons import HardwareButtonsConstants as Keys
        with patch.object(Keys, "KEYS__ANYCLICK", [Keys.KEY_PRESS]):
            return screen._run()


    def test_click_ignored_until_end_of_text(self):
        """
        Clicks do nothing until the last page of text is shown and the button selected.
        """
        from seedsigner.hardware.buttons import HardwareButtonsConstants as Keys
        pages = len(self.build_screen([]).pages)
        assert pages > 1

        screen = self.build_screen([Keys.KEY_PRESS] + [Keys.KEY_DOWN] * (pages - 1) + [Keys.KEY_PRESS, Keys.KEY_DOWN, Keys.KEY_PRESS])
        assert self.run(screen) == 0
        assert screen.page == pages - 1
        assert screen.hw_inputs.wait_for.call_count == pages + 3


    def test_up_deselects_button(self):
        from seedsigner.hardware.buttons import HardwareButtonsConstants as Keys
        screen = self.build_screen([Keys.KEY_DOWN] * 20 + [Keys.KEY_UP, Keys.KEY_PRESS, Keys.KEY_DOWN, Keys.KEY_PRESS])
        assert self.run(screen) == 0
        assert screen.hw_inputs.wait_for.call_count == 24
