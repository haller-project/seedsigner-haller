"""Flows of the handwritten seed screens on the Haller engine: result of the checks, the
words checked one at a time (those pointed at by the Word Check Code or marked by the reader first), the check of the words
offered (not required, "Load seed" selected) when checksum, fingerprint and Word Check Code all agree."""
from dataclasses import replace

# Must import test base before the Controller
from base import FlowStep, FlowTest

from handwriting_stub import stub_reading
from test_flows_handwriting import TestHandwritingFlows as _Base, VALID_MNEMONIC

from seedsigner.gui.screens.handwritten_screens import HandwrittenCheckCodeScreen
from seedsigner.gui.screens.screen import RET_CODE__BACK_BUTTON
from seedsigner.helpers import haller
from seedsigner.helpers.haller import Caveat, LineState, Status
from seedsigner.models.seed import Seed
from seedsigner.models.settings_definition import SettingsConstants
from seedsigner.views import handwritten_views as hv, seed_views
from seedsigner.views.view import MainMenuView

FINGERPRINT = Seed(list(VALID_MNEMONIC)).get_fingerprint()


class TestHandwritingReviewFlows(FlowTest):
    scan_steps = _Base.scan_steps

    def setup_method(self):
        super().setup_method()
        self.settings.set_value(SettingsConstants.SETTING__HANDWRITTEN_SEEDS, SettingsConstants.OPTION__ENABLED)

    def record(self, screens):
        def before(view):
            run_screen = view.run_screen
            view.run_screen = lambda *args, **kwargs: screens.append((view, args, kwargs)) or run_screen(*args, **kwargs)
        return before

    def word(self, k, ret=0, screens=None):
        def check(view):
            assert view.review.order[view.step] == k
            if screens is not None:
                self.record(screens)(view)
        return FlowStep(hv.HandwrittenCheckView, before_run=check, screen_return_value=ret)

    def words_12(self, skip=()):
        """One click per word: the most likely reading, selected, confirmed."""
        return [self.word(k) for k in range(12) if k not in skip]

    def write_code(self, screens=None):
        """The code of the seed loaded, offered to be written when the page has none that matches it."""
        return [FlowStep(hv.HandwrittenWriteCodeView, before_run=self.record(screens) if screens is not None else None,
                         button_data_selection=hv.HandwrittenWriteCodeView.NEXT)]

    def finalize(self):
        return [
            FlowStep(seed_views.SeedFinalizeView, button_data_selection=seed_views.SeedFinalizeView.FINALIZE),
            FlowStep(seed_views.SeedOptionsView),
        ]

    def finish_unverified(self, code=True):
        return [FlowStep(hv.HandwrittenFingerprintView, button_data_selection=hv.HandwrittenFingerprintView.NEXT)] \
            + (self.write_code() if code else []) + self.finalize()

    def finish_verified(self, code=True):
        return (self.write_code() if code else []) + self.finalize()

    def optional_reading(self):
        return stub_reading(VALID_MNEMONIC, verified=True, fingerprint_text=FINGERPRINT, code=LineState.MATCH)

    def test_unverified_reading_every_word_checked(self):
        """No fingerprint: the result, then the 12 words one at a time, then the fingerprint screen."""
        screens = []
        self.run_sequence(self.scan_steps(stub_reading(VALID_MNEMONIC)) + [
            FlowStep(hv.HandwrittenStatusView, before_run=self.record(screens), screen_return_value=0),
        ] + self.words_12() + self.finish_unverified())
        kwargs = screens[0][2]
        assert kwargs["title"] == "Scan result"
        assert kwargs["note"].startswith("Not verified")
        assert [state for _, state, _, _ in kwargs["checks"]] == ["ok", "ok", "none", "none"]
        assert kwargs["checks"][0] == ("Confidence", "ok", "High", False)
        assert len(kwargs["button_data"]) == 1
        assert self.controller.storage.seeds[0].mnemonic_list == VALID_MNEMONIC

    def test_uncertain_words_first(self):
        """The words the reader is unsure of come first, flagged, then the others, not flagged."""
        reading = stub_reading(VALID_MNEMONIC, doubtful={5: ["able"], 9: ["acid"]})
        screens = []
        self.run_sequence(self.scan_steps(reading) + [
            FlowStep(hv.HandwrittenStatusView, screen_return_value=0),
            self.word(5, screens=screens),
            self.word(9),
            self.word(0, screens=screens),
        ] + self.words_12(skip=(0, 5, 9)) + self.finish_unverified())
        kwargs = screens[0][2]
        assert kwargs["flag"] == "Unsure"
        assert [b.button_label for b in kwargs["button_data"][:2]] == ["abandon", "able"]
        assert screens[1][2]["flag"] is None and screens[1][2]["position"] == "Word 1 of 12"

    def test_verified_reading_still_checked(self):
        """A fingerprint that matches does not spare the check of the words; no fingerprint screen after it."""
        reading = stub_reading(VALID_MNEMONIC, verified=True, fingerprint_text=FINGERPRINT)
        screens = []
        self.run_sequence(self.scan_steps(reading) + [
            FlowStep(hv.HandwrittenStatusView, before_run=self.record(screens), screen_return_value=0),
        ] + self.words_12() + self.finish_verified())
        kwargs = screens[0][2]
        assert kwargs["note"].startswith("Verified") and len(kwargs["button_data"]) == 1
        assert kwargs["checks"][2] == ("Fingerprint", "ok", FINGERPRINT, True)

    def test_check_optional_load_seed(self):
        """Checksum, fingerprint and code agree: "Load seed" selected, the seed loaded in one click."""
        screens = []
        self.run_sequence(self.scan_steps(self.optional_reading()) + [
            FlowStep(hv.HandwrittenStatusView, before_run=self.record(screens),
                     button_data_selection=hv.HandwrittenStatusView.LOAD),
        ] + self.finish_verified(code=False))
        kwargs = screens[0][2]
        assert kwargs["title"] == "Scan result" and kwargs["note"] is None
        assert [state for _, state, _, _ in kwargs["checks"]] == ["ok", "ok", "ok", "ok"]
        assert kwargs["checks"][3] == ("Word Check", "ok", "RGN KXR", True)
        assert kwargs["button_data"][kwargs["selected_button"]] == hv.HandwrittenStatusView.LOAD
        assert self.controller.storage.seeds[0].mnemonic_list == VALID_MNEMONIC

    def test_check_optional_check_anyway(self):
        self.run_sequence(self.scan_steps(self.optional_reading()) + [
            FlowStep(hv.HandwrittenStatusView, button_data_selection=hv.HandwrittenStatusView.CHECK),
        ] + self.words_12() + self.finish_verified(code=False))

    def test_word_changed_takes_the_skip_away(self):
        """A word changed during the check of an optional review: back on the result, the check is required again."""
        screens = []
        self.run_sequence(self.scan_steps(self.optional_reading()) + [
            FlowStep(hv.HandwrittenStatusView, button_data_selection=hv.HandwrittenStatusView.CHECK),
            self.word(0, ret=1),                               # only one reading: "Type the word"
            FlowStep(hv.HandwrittenWordEntryView, screen_return_value="zoo"),
            self.word(1, ret=RET_CODE__BACK_BUTTON),
            self.word(0, ret=RET_CODE__BACK_BUTTON),
            FlowStep(hv.HandwrittenStatusView, before_run=self.record(screens), screen_return_value=0),
        ])
        kwargs = screens[0][2]
        assert len(kwargs["button_data"]) == 1
        assert kwargs["checks"][1][1] == "bad" and kwargs["checks"][2] == ("Fingerprint", "bad", FINGERPRINT, True)

    def test_no_skip_without_every_check(self):
        """Code matches but no fingerprint: one button, the words to check."""
        reading = stub_reading(VALID_MNEMONIC, code=LineState.MATCH)
        screens = []
        self.run_sequence(self.scan_steps(reading) + [
            FlowStep(hv.HandwrittenStatusView, before_run=self.record(screens), screen_return_value=0),
            self.word(0),
        ])
        kwargs = screens[0][2]
        assert kwargs["note"] == "Not verified: Word Check matches, no fingerprint. Check each word."
        assert len(kwargs["button_data"]) == 1

    def test_words_confidence_before_verification(self):
        """A verified seed read with a low confidence: the confidence of the reader is shown as is, and decides nothing."""
        screens = []
        reading = replace(self.optional_reading(), confidence=Status.LOW)
        self.run_sequence(self.scan_steps(reading) + [
            FlowStep(hv.HandwrittenStatusView, before_run=self.record(screens),
                     button_data_selection=hv.HandwrittenStatusView.LOAD),
        ] + self.finish_verified(code=False))
        kwargs = screens[0][2]
        assert kwargs["checks"][0] == ("Confidence", "bad", "Low", False)
        assert hv.HandwrittenStatusView.LOAD in kwargs["button_data"]

    def test_fingerprint_mismatch(self):
        """A fingerprint read that matches no seed read: the result says so, the fingerprint as read is shown."""
        reading = stub_reading(VALID_MNEMONIC, fingerprint=LineState.MISMATCH, fingerprint_text="73c5da0b")
        screens = []
        self.run_sequence(self.scan_steps(reading) + [
            FlowStep(hv.HandwrittenStatusView, before_run=self.record(screens), screen_return_value=0),
            self.word(0),
        ])
        kwargs = screens[0][2]
        assert kwargs["checks"][2] == ("Fingerprint", "bad", "73c5da0b", True)
        assert kwargs["note"] == "Not verified: a word or a digit may be misread."

    def test_word_typed_then_next_word(self):
        """A word typed on the keyboard, then on to the next word; back to it shows the word typed first."""
        screens = []
        self.run_sequence(self.scan_steps(stub_reading(VALID_MNEMONIC)) + [
            FlowStep(hv.HandwrittenStatusView, screen_return_value=0),
            self.word(0),
            self.word(1, ret=1),                               # no other reading: "Type the word"
            FlowStep(hv.HandwrittenWordEntryView, screen_return_value="zoo"),
            self.word(2, ret=RET_CODE__BACK_BUTTON),
            self.word(1, screens=screens),
        ])
        assert screens[0][2]["button_data"][0].button_label == "zoo"

    def test_code_suggestion_first(self):
        """The word pointed at by the Word Check Code comes first, the code's word offered first if the reader had it."""
        reading = stub_reading(VALID_MNEMONIC, doubtful={6: ["able"]}, code=LineState.MISMATCH, suggestions={6: "able"})
        screens = []
        self.run_sequence(self.scan_steps(reading) + [
            FlowStep(hv.HandwrittenStatusView, before_run=self.record(screens), screen_return_value=0),
            self.word(6, screens=screens),
            self.word(0),
        ])
        assert screens[0][2]["note"] == "Not verified. Word Check points at word 7: shown first."
        kwargs = screens[1][2]
        assert kwargs["button_data"][0].button_label == "able"
        assert kwargs["note"] == "Suggested by the Word Check"

    def test_back_goes_to_the_previous_step(self):
        self.run_sequence(self.scan_steps(stub_reading(VALID_MNEMONIC)) + [
            FlowStep(hv.HandwrittenStatusView, screen_return_value=0),
            self.word(0),
            self.word(1, ret=RET_CODE__BACK_BUTTON),
            self.word(0, ret=RET_CODE__BACK_BUTTON),
            FlowStep(hv.HandwrittenStatusView, screen_return_value=0),
        ])

    def test_invalid_after_check(self):
        """Words checked whose checksum fails: the Invalid Mnemonic screen."""
        screens = []
        self.run_sequence(self.scan_steps(stub_reading(["abandon"] * 12)) + [
            FlowStep(hv.HandwrittenStatusView, before_run=self.record(screens), screen_return_value=0),
        ] + self.words_12() + [
            FlowStep(hv.HandwrittenInvalidView, button_data_selection=hv.HandwrittenInvalidView.DISCARD),
            FlowStep(MainMenuView),
        ])
        kwargs = screens[0][2]
        assert kwargs["checks"][1][1] == "bad" and kwargs["note"].startswith("Not a valid seed")

    def test_ambiguous_order(self):
        reading = stub_reading(VALID_MNEMONIC, caveat=Caveat.AMBIGUOUS_ORDER)
        screens = []
        self.run_sequence(self.scan_steps(reading) + [
            FlowStep(hv.HandwrittenStatusView, before_run=self.record(screens), screen_return_value=0),
            self.word(0),
        ])
        assert screens[0][2]["note"] == "Not verified. Two orders are possible: check the numbers."

    def test_seed_select_flow_entry(self):
        from seedsigner.controller import Controller
        self.run_sequence([
            FlowStep(seed_views.SeedSelectSeedView, button_data_selection=seed_views.SeedSelectSeedView.SCAN_HANDWRITTEN),
            FlowStep(hv.HandwrittenScanView),
        ], initial_destination_view_args=dict(flow=Controller.FLOW__VERIFY_SINGLESIG_ADDR))


class TestWriteCodeAfterLoad(TestHandwritingReviewFlows):
    """
    The code to write with the words, after the seed is loaded:
    offered, with a warning, only when the user confirmed every word and no usable code was read (LineState.ABSENT or
    UNREADABLE); never after "Load seed", nor when a code was read, matching or not.
    """
    def test_offered_after_every_word_confirmed(self):
        screens = []
        self.run_sequence(self.scan_steps(stub_reading(VALID_MNEMONIC, verified=True, fingerprint_text=FINGERPRINT)) + [
            FlowStep(hv.HandwrittenStatusView, screen_return_value=0),
        ] + self.words_12() + self.write_code(screens) + self.finalize())
        (_view, (screen, *_), kwargs), = screens
        assert screen is HandwrittenCheckCodeScreen
        assert kwargs["code"] == "RGN KXR" and kwargs["button_data"] == [hv.HandwrittenWriteCodeView.NEXT]
        assert kwargs["show_back_button"] is False
        assert kwargs["warning"] == hv.HandwrittenWriteCodeView.WARNING
        assert self.controller.storage.seeds[0].mnemonic_list == VALID_MNEMONIC

    def test_offered_for_the_words_corrected(self):
        """A word corrected during the check: the code offered is that of the seed loaded."""
        screens = []
        words = ["abandon"] * 11 + ["able"]
        self.run_sequence(self.scan_steps(stub_reading(words)) + [
            FlowStep(hv.HandwrittenStatusView, screen_return_value=0),
        ] + [self.word(k) for k in range(11)] + [
            self.word(11, ret=1),                              # only one reading: "Type the word"
            FlowStep(hv.HandwrittenWordEntryView, screen_return_value="about"),
            FlowStep(hv.HandwrittenFingerprintView, button_data_selection=hv.HandwrittenFingerprintView.NEXT),
        ] + self.write_code(screens) + self.finalize())
        assert screens[0][2]["code"] == haller.check_code(VALID_MNEMONIC)

    def test_offered_after_continue_anyway(self):
        reading = stub_reading(VALID_MNEMONIC, fingerprint=LineState.MISMATCH, fingerprint_text="73c5da0b")
        self.run_sequence(self.scan_steps(reading) + [
            FlowStep(hv.HandwrittenStatusView, screen_return_value=0),
        ] + self.words_12() + [
            FlowStep(hv.HandwrittenFingerprintView, screen_return_value=0),
            FlowStep(hv.HandwrittenFingerprintChoiceView,
                     button_data_selection=hv.HandwrittenFingerprintChoiceView.CONTINUE),
        ] + self.write_code() + self.finalize())

    def test_not_offered_after_load_seed(self):
        self.run_sequence(self.scan_steps(self.optional_reading()) + [
            FlowStep(hv.HandwrittenStatusView, button_data_selection=hv.HandwrittenStatusView.LOAD),
        ] + self.finalize())

    def test_offered_when_the_code_is_unreadable(self):
        """A line that may hold a code, not read: the code is offered, with the warning, after the check."""
        screens = []
        reading = stub_reading(VALID_MNEMONIC, verified=True, fingerprint_text=FINGERPRINT, code=LineState.UNREADABLE)
        self.run_sequence(self.scan_steps(reading) + [
            FlowStep(hv.HandwrittenStatusView, screen_return_value=0),
        ] + self.words_12() + self.write_code(screens) + self.finalize())
        (_view, (screen, *_), kwargs), = screens
        assert kwargs["code"] == "RGN KXR" and kwargs["warning"] == hv.HandwrittenWriteCodeView.WARNING

    def test_not_offered_when_a_code_was_read(self):
        """A code that matches or one that does not: nothing offered, even after the check."""
        for code, text in ((LineState.MATCH, "RGN KXR"), (LineState.MISMATCH, "RGN KXA")):
            self.setup_method()
            reading = stub_reading(VALID_MNEMONIC, verified=True, fingerprint_text=FINGERPRINT, code=code, code_text=text)
            self.run_sequence(self.scan_steps(reading) + [
                FlowStep(hv.HandwrittenStatusView, button_data_selection=hv.HandwrittenStatusView.CHECK
                         if code is LineState.MATCH else None, screen_return_value=None if code is LineState.MATCH else 0),
            ] + self.words_12() + self.finalize())
