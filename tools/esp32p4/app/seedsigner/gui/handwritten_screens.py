"""
Native screens of the reading of a handwritten seed (module _haller of the firmware, haller_screens.cpp) and the
camera loop that takes its photo. Views pass the result screens to ``View.run_screen`` like any native screen
(``run_screen(checks_screen, title=..., button_data=...)``): the runner assembles the cfg and polls for the result.
"""
import gc
import json

import _haller

from seedsigner.compat.l10n import gettext as _
from seedsigner.compat.time import sleep_ms
from seedsigner.gui import lvgl_screen_runner as runner
from seedsigner.helpers.l10n import mark_for_translation as _mft
from seedsigner.views.view import RET_CODE__BACK_BUTTON


def checks_screen(cfg):
    """ The result of the reading: cfg ``checks`` [{icon, color, label, value}], ``note``, ``note_color`` """
    _haller.checks_screen(json.dumps(cfg))


def word_screen(image):
    """ One word to check, with its crop (gray bytes, width, height): cfg ``flag``, ``flag_icon``, ``flag_color``, ``note`` """
    gray, width, height = image

    def build(cfg):
        _haller.word_screen(json.dumps(cfg), gray, width, height)
    return build


def code_screen(cfg):
    """ The Word Check Code of a seed: cfg ``code`` (large, in the accent color, fixed width), ``text``, ``warning`` (optional) """
    _haller.code_screen(json.dumps(cfg))


# Step under way (haller_stage, in its order) and hypotheses tried again (haller_progress.attempt_kind)
STAGE_TEXTS = (_mft("Loading the reader"), _mft("Finding the words"), _mft("Looking closer"), _mft("Sorting the lines"),
               _mft("Reading line numbers"), _mft("Checking the order"), _mft("Reading the words"),
               _mft("Re-reading unclear words"), _mft("Reading the fingerprint"), _mft("Reading the Word Check Code"))
ATTEMPT_TEXTS = ("", _mft("Try {}: as a list"), _mft("Try {}: no crossed-out words"))


def show_reading_screen():
    """
    Shows the reading screen and returns at once: the reading (haller.read) draws its progress on it.
    """
    runner.ensure_lvgl_runtime()
    card = _("Seed card, {} words")
    cfg = {
        "top_nav": {"title": _("Reading words"), "show_back_button": False},
        "stages": [_(t) for t in STAGE_TEXTS],
        "attempts": [_(t) if t else "" for t in ATTEMPT_TEXTS],
        "card12": card,
        "card24": card,
        "list": _("{} lines found"),
        "allow_screensaver": False,
    }
    _haller.reading_screen(json.dumps(cfg))


def run_handwritten_camera() -> bool:
    """
    The camera_entropy preview of Keith Mukai, for a photo of the whole field (960 x 1280): back cancels, the
    shutter takes the photo, which goes straight to the reading (no confirmation;
    a failed reading offers to take it again). The photo stays in the firmware, in gray (haller.take_photo), with
    the camera stopped: no copy in the Python heap.
    Returns True when a photo is kept, False on cancel or if the camera did not start.
    """
    from seedsigner.helpers import haller
    runner.ensure_lvgl_runtime()
    import camera_entropy
    lv = runner._lv
    lv.set_screensaver_timeout(0)
    try:
        camera_entropy.set_labels(
            _("Capturing image..."),
            _("Read"),
            "< " + _("back") + "  |  " + _("click a button"),
            "",
        )
        haller.drop_photo()
        # free room in the Python heap before the preview: a heap area added while the buffers of the camera hold the
        # memory would stay between them and split the free memory the reading needs afterwards
        gc.collect()
        haller.request_still()
        try:
            camera_entropy.start(None)
        except OSError:
            haller.drop_photo()   # the gray photo taken for the capture
            return False
        try:
            lv.clear_result_queue()
            # the shutter, or back (the sentinel in the index slot, tested first)
            event = _wait(lv)
            if event[1] == RET_CODE__BACK_BUTTON:
                camera_entropy.stop()
                haller.drop_photo()   # the gray photo taken for the capture, after the buffers of the camera
                return False
            camera_entropy.capture()
            while not haller.photo_ready():
                sleep_ms(5)
            return haller.take_photo()
        finally:
            camera_entropy.stop()   # no effect once take_photo stopped it
    finally:
        lv.set_screensaver_timeout(runner._screensaver_timeout_ms)


def _wait(lv):
    """ The next button_selected event of the camera overlay """
    while True:
        event = lv.poll_for_result()
        if event is not None and event[0] == "button_selected":
            return event
        sleep_ms(20)
