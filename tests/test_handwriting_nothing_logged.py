"""The Controller logs every Destination with its `view_args` (INFO, the default level of main.py): neither the
photo of a seed nor any word read may travel in them (endurance test of 03/12/2026 on the Pi: each photo written
four times in the log, the other readings of a word on "Other")."""
import logging

# Must import test base before the Controller
from base import FlowStep, FlowTest

from handwriting_stub import not_found, stub_reading
from test_flows_handwriting import VALID_MNEMONIC, make_photo
from test_flows_handwriting_review import TestHandwritingReviewFlows as _Review

from seedsigner.models.settings_definition import SettingsConstants
from seedsigner.views import handwritten_views as hv
from seedsigner.views.view import Destination, MainMenuView

DOUBTFUL = {5: ["paddle", "fiscal", "gossip"]}


class TestNothingLogged(FlowTest):
    scan_steps = _Review.scan_steps
    word = _Review.word
    record = _Review.record

    def setup_method(self):
        super().setup_method()
        self.settings.set_value(SettingsConstants.SETTING__HANDWRITTEN_SEEDS, SettingsConstants.OPTION__ENABLED)
        self.destinations = []
        init = Destination.__init__

        def recording_init(destination, *args, **kwargs):
            init(destination, *args, **kwargs)
            self.destinations.append(destination)
        Destination.__init__ = recording_init
        self._init = init

    def teardown_method(self):
        Destination.__init__ = self._init
        super().teardown_method() if hasattr(super(), "teardown_method") else None

    def check_nothing_secret(self, caplog, words=()):
        for d in self.destinations:
            for v in (d.view_args or {}).values():
                assert not isinstance(v, (bytes, bytearray, memoryview)), repr(d)
                assert not (isinstance(v, (list, tuple)) and any(isinstance(x, str) for x in v)), repr(d)
        logged = caplog.text
        assert "photo" not in logged and "\\xff\\xd8" not in logged
        for word in words:
            assert word not in logged
        assert hv._PhotoHolder._photo is None

    def test_photo_never_in_a_destination(self, caplog):
        """ Reading failed, photo retaken, read again: the photo only goes through the single-use holder """
        caplog.set_level(logging.INFO)
        failure = not_found("NO_WORDS")
        self.run_sequence(self.scan_steps(failure) + [
            FlowStep(hv.HandwrittenReadFailedView, button_data_selection=hv.HandwrittenReadFailedView.RETAKE),
            FlowStep(hv.HandwrittenScanView, screen_return_value=make_photo()),
            FlowStep(hv.HandwrittenReadView, screen_return_value=stub_reading(VALID_MNEMONIC)),
            FlowStep(hv.HandwrittenStatusView, screen_return_value=0),
        ])
        assert any(d.View_cls is hv.HandwrittenReadView for d in self.destinations)
        self.check_nothing_secret(caplog)

    def test_holder_single_use(self):
        photo = make_photo()
        hv._PhotoHolder.put(photo)
        view = hv.HandwrittenReadView()
        assert view.photo is photo and hv._PhotoHolder._photo is None
        assert hv.HandwrittenReadView().photo is None

    def test_other_readings_not_in_view_args(self, caplog):
        """ "Other" on a word: its other readings are listed by HandwrittenWordOptionsView itself """
        caplog.set_level(logging.INFO)
        reading = stub_reading(VALID_MNEMONIC, doubtful=DOUBTFUL)
        screens = []
        self.run_sequence(self.scan_steps(reading) + [
            FlowStep(hv.HandwrittenStatusView, screen_return_value=0),
            self.word(5, ret=2),
            FlowStep(hv.HandwrittenWordOptionsView, before_run=self.record(screens), screen_return_value=0),
        ])
        labels = [b.button_label for b in screens[0][2]["button_data"]]
        assert labels[:2] == ["fiscal", "gossip"]
        self.check_nothing_secret(caplog, words=["paddle", "fiscal", "gossip"])
