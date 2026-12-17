"""Flows of the calculation of the last word (Tools) with the first 11 or 23 words scanned from the page where they are
written: every word is checked on its own screen, in the order written, with no shortcut, before the last word is
calculated as after the keyboard."""
# Must import test base before the Controller
from base import FlowStep, FlowTest

from handwriting_stub import not_found, stub_reading
from test_flows_handwriting import make_photo

from seedsigner.gui.screens.screen import RET_CODE__BACK_BUTTON
from seedsigner.models.settings_definition import SettingsConstants
from seedsigner.views import handwritten_views as hv, seed_views, tools_views
from seedsigner.views.view import MainMenuView

SEED_12 = "forum undo fragile fade shy sign arrest garment culture tube off merit".split()
SEED_24 = ("attack pizza motion avocado network gather crop fresh patrol unusual wild holiday candy pony ranch winter "
           "theme error hybrid van cereal salon goddess expire").split()


class TestHandwritingLastWordFlows(FlowTest):

    def setup_method(self):
        super().setup_method()
        self.settings.set_value(SettingsConstants.SETTING__HANDWRITTEN_SEEDS, SettingsConstants.OPTION__ENABLED)

    def record(self, screens):
        def before(view):
            run_screen = view.run_screen
            view.run_screen = lambda *args, **kwargs: screens.append((view, args, kwargs)) or run_screen(*args, **kwargs)
        return before

    def start(self, length=12):
        num_words = tools_views.ToolsCalcFinalWordNumWordsView
        return [
            FlowStep(MainMenuView, button_data_selection=MainMenuView.TOOLS),
            FlowStep(tools_views.ToolsMenuView, button_data_selection=tools_views.ToolsMenuView.KEYBOARD),
            FlowStep(num_words, button_data_selection=num_words.TWELVE if length == 12 else num_words.TWENTY_FOUR),
        ]

    def scan(self, reading, length=12, screens=None):
        method = tools_views.ToolsCalcFinalWordEntryMethodView
        return self.start(length) + [
            FlowStep(method, button_data_selection=method.SCAN,
                     before_run=self.record(screens) if screens is not None else None),
            FlowStep(hv.HandwrittenScanView, screen_return_value=make_photo()),
            FlowStep(hv.HandwrittenReadView, screen_return_value=reading),
        ]

    def word(self, k, ret=0, screens=None):
        def check(view):
            assert view.review.order[view.step] == k
            if screens is not None:
                self.record(screens)(view)
        return FlowStep(hv.HandwrittenCheckView, before_run=check, screen_return_value=ret)

    def finish_with_zeros(self):
        prompt = tools_views.ToolsCalcFinalWordFinalizePromptView
        return [
            FlowStep(prompt, button_data_selection=prompt.ZEROS),
            FlowStep(tools_views.ToolsCalcFinalWordShowFinalWordView,
                     button_data_selection=tools_views.ToolsCalcFinalWordShowFinalWordView.NEXT),
            FlowStep(tools_views.ToolsCalcFinalWordDoneView,
                     button_data_selection=tools_views.ToolsCalcFinalWordDoneView.LOAD),
            FlowStep(seed_views.SeedFinalizeView),
        ]

    def test_scan_offered_only_with_handwritten_seeds_in_english(self):
        """Without the reading of handwritten seeds, or with another wordlist, the words are typed, as upstream."""
        self.settings.set_value(SettingsConstants.SETTING__HANDWRITTEN_SEEDS, SettingsConstants.OPTION__DISABLED)
        self.run_sequence(self.start() + [FlowStep(seed_views.SeedMnemonicEntryView)])
        self.settings.set_value(SettingsConstants.SETTING__HANDWRITTEN_SEEDS, SettingsConstants.OPTION__ENABLED)
        self.settings.set_value(SettingsConstants.SETTING__WORDLIST_LANGUAGE, SettingsConstants.WORDLIST_LANGUAGE__FRENCH)
        self.run_sequence(self.start() + [FlowStep(seed_views.SeedMnemonicEntryView)])

    def test_type_the_words(self):
        """The keyboard stays available: the flow of upstream SeedSigner."""
        method = tools_views.ToolsCalcFinalWordEntryMethodView
        screens = []
        self.run_sequence(self.start() + [
            FlowStep(method, button_data_selection=method.TYPE, before_run=self.record(screens)),
            FlowStep(seed_views.SeedMnemonicEntryView),
        ])
        assert screens[0][2]["title"] == "First 11 words"

    def test_11_words_scanned_then_checked_one_by_one(self):
        """The 11 words, each on its own screen in the order written, then the last word as after the keyboard."""
        reading = stub_reading(SEED_12[:11], doubtful={4: ["shine"]})
        screens = []
        self.run_sequence(self.scan(reading) + [self.word(k, screens=screens) for k in range(11)]
                          + self.finish_with_zeros())
        seed = self.controller.storage.get_pending_seed()
        assert seed.mnemonic_list[:11] == SEED_12[:11] and len(seed.mnemonic_list) == 12
        assert len(screens) == 11
        for k, (view, args, kwargs) in enumerate(screens):
            assert kwargs["position"] == f"Word {k + 1} of 11"
            # the word, its readings and the keyboard; no flag, no note, no way past the word
            assert kwargs["flag"] is None and kwargs["note"] is None
            labels = [b.button_label for b in kwargs["button_data"]]
            assert labels[0] == SEED_12[k] and labels[-1] in ("Type the word", "Other word")
            assert len(labels) <= 3

    def test_a_word_corrected_with_the_keyboard(self):
        reading = stub_reading(SEED_12[:11], doubtful={3: ["fame"]})
        self.run_sequence(self.scan(reading) + [self.word(k) for k in range(3)] + [
            FlowStep(hv.HandwrittenCheckView, button_data_selection=hv.HandwrittenCheckView.TYPE_WORD),
            FlowStep(hv.HandwrittenWordEntryView, screen_return_value="zoo"),
        ] + [self.word(k) for k in range(4, 11)] + self.finish_with_zeros())
        assert self.controller.storage.get_pending_seed().mnemonic_list[:11] == SEED_12[:3] + ["zoo"] + SEED_12[4:11]

    def test_23_words(self):
        reading = stub_reading(SEED_24[:23])
        self.run_sequence(self.scan(reading, length=24) + [self.word(k) for k in range(23)] + self.finish_with_zeros())
        seed = self.controller.storage.get_pending_seed()
        assert seed.mnemonic_list[:23] == SEED_24[:23] and len(seed.mnemonic_list) == 24

    def test_back_from_the_first_word_scans_again(self):
        reading = stub_reading(SEED_12[:11])
        self.run_sequence(self.scan(reading) + [
            self.word(0, ret=RET_CODE__BACK_BUTTON),
            FlowStep(hv.HandwrittenScanView),
        ])

    def test_back_one_word(self):
        """Going back shows the previous word again; the last word is reached only after every word."""
        reading = stub_reading(SEED_12[:11])
        self.run_sequence(self.scan(reading) + [self.word(0), self.word(1), self.word(2, ret=RET_CODE__BACK_BUTTON),
                                                self.word(1)] + [self.word(k) for k in range(2, 11)]
                          + [FlowStep(tools_views.ToolsCalcFinalWordFinalizePromptView)])

    def test_no_last_word_before_every_word_is_checked(self):
        """The calculation of the last word is never reached with a word not confirmed by the user."""
        review = hv.HandwrittenReview(stub_reading(SEED_12[:11]), 11)
        for k in range(11):
            if k != 6:
                review.reading = review.reading.confirm(k, review.reading.words[k])
        destination = hv.next_step_destination(self.controller, review, 10)
        assert destination.View_cls is hv.HandwrittenCheckView and destination.view_args["step"] == 6
        review.reading = review.reading.confirm(6, SEED_12[6])
        destination = hv.next_step_destination(self.controller, review, 10)
        assert destination.View_cls is tools_views.ToolsCalcFinalWordFinalizePromptView
        assert self.controller.storage.pending_mnemonic == SEED_12[:11] + [None]

    def test_wrong_number_of_words(self):
        screens = []
        self.run_sequence(self.scan(not_found("WRONG_COUNT", 8)) + [
            FlowStep(hv.HandwrittenReadFailedView, before_run=self.record(screens),
                     button_data_selection=hv.HandwrittenReadFailedView.RETAKE),
            FlowStep(hv.HandwrittenScanView),
        ])
        assert screens[0][2]["status_headline"] == "8 words found"
        assert screens[0][2]["text"] == "Scan the first 11 words."
