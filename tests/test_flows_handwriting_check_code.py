"""The check code of a loaded seed (experimental, helpers.haller.check_code): the vectors of the draft "Mnemonic Check
Code" 0.3.0, and the screen offered in the backup options when the reading of written seeds is enabled."""
import json
import os

# Must import test base before the Controller
from base import FlowStep, FlowTest
import pytest

from seedsigner.gui.screens.handwritten_screens import HandwrittenCheckCodeScreen
from seedsigner.helpers import haller
from seedsigner.models.seed import Seed
from seedsigner.models.settings_definition import SettingsConstants
from seedsigner.views import handwritten_views as hv, seed_views

VECTORS = json.load(open(os.path.join(os.path.dirname(__file__), "handwriting_checkcode_vectors.json")))["vectors"]
MNEMONIC = "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about".split()


@pytest.mark.parametrize("vector", VECTORS, ids=lambda v: v["code_r2"])
def test_check_code_vectors(vector):
    code = haller.check_code(vector["mnemonic"].split())
    assert code == vector["code_r2"][:3] + " " + vector["code_r2"][3:]


@pytest.mark.parametrize("words", [MNEMONIC[:11], MNEMONIC + ["about"], MNEMONIC[:11] + ["bitcoins"]])
def test_check_code_refuses(words):
    with pytest.raises(haller.HallerError):
        haller.check_code(words)


class TestCheckCodeFlow(FlowTest):
    def load_seed(self):
        self.controller.storage.set_pending_seed(Seed(MNEMONIC))
        self.controller.storage.finalize_pending_seed()

    def test_check_code_shown_on_request(self):
        self.settings.set_value(SettingsConstants.SETTING__HANDWRITTEN_SEEDS, SettingsConstants.OPTION__ENABLED)
        self.load_seed()
        shown = []

        def record(view):
            run_screen = view.run_screen
            view.run_screen = lambda *args, **kwargs: shown.append((args, kwargs)) or run_screen(*args, **kwargs)

        self.run_sequence([
            FlowStep(seed_views.SeedOptionsView, button_data_selection=seed_views.SeedOptionsView.BACKUP),
            FlowStep(seed_views.SeedBackupView, button_data_selection=seed_views.SeedBackupView.CHECK_CODE),
            FlowStep(hv.HandwrittenCheckCodeView, before_run=record, screen_return_value=0),
            FlowStep(seed_views.SeedBackupView),
        ], initial_destination_view_args=dict(seed=self.controller.storage.seeds[0]))

        (screen, *_), kwargs = shown[0]
        assert screen is HandwrittenCheckCodeScreen
        assert kwargs["code"] == "RGN KXR"
        assert "warning" not in kwargs       # the warning is for the code offered after a reading only

    def test_check_code_absent_without_handwritten_seeds(self):
        self.settings.set_value(SettingsConstants.SETTING__HANDWRITTEN_SEEDS, SettingsConstants.OPTION__DISABLED)
        self.load_seed()

        def no_check_code(view):
            run_screen = view.run_screen

            def check(*args, **kwargs):
                assert seed_views.SeedBackupView.CHECK_CODE not in kwargs["button_data"]
                return run_screen(*args, **kwargs)
            view.run_screen = check

        self.run_sequence([
            FlowStep(seed_views.SeedOptionsView, button_data_selection=seed_views.SeedOptionsView.BACKUP),
            FlowStep(seed_views.SeedBackupView, before_run=no_check_code,
                     button_data_selection=seed_views.SeedBackupView.VIEW_WORDS),
            FlowStep(seed_views.SeedWordsWarningView),
        ], initial_destination_view_args=dict(seed=self.controller.storage.seeds[0]))
