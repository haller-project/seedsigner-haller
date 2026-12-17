"""
Loads a seed by scanning its handwritten words: a SeedSigner 12-word or 24-word
seed card, or a free list of words.

Flow: photo (HandwrittenScanView), reading (HandwrittenReadView),
result (HandwrittenStatusView: checksum, fingerprint written on the page, Word Check Code
written on the page, and the confidence of the reader for information), check of the
words (HandwrittenCheckView: one word at a time, the words pointed at by the Word Check Code
or marked by the reader first), then, when the seed was not verified by its
fingerprint, its fingerprint (HandwrittenFingerprintView), when every word was confirmed
and the page shows no trace of a Word Check Code, the code to write on the page
(HandwrittenWriteCodeView), and the standard SeedFinalizeView. Checking the words is
always required, except when the checksum, the fingerprint and the Word Check Code all agree
(`Reading.review_optional`): it is then offered.

The calculation of the last word (tools_views) uses the same scan for the first 11 or 23
words of a seed (`words_only`, haller.read(words=n)): no checksum, fingerprint or Word Check
Code can check them, so there is no result screen; every word is checked, one at a time, in
the order written, and the last word is then calculated
(tools_views.ToolsCalcFinalWordFinalizePromptView).

The reading is the engine Haller, behind `seedsigner.helpers.haller` (one call,
`haller.read`, and an immutable result, `haller.Reading`).
The photo is only kept in memory (as JPEG data), and only until the reading is done.
"""
import threading

from gettext import gettext as _

from seedsigner.gui.components import FontAwesomeIconConstants, GUIConstants, SeedSignerIconConstants
from seedsigner.gui.screens import (RET_CODE__BACK_BUTTON, ButtonListScreen, DireWarningScreen,
    LargeIconStatusScreen, WarningScreen)
from seedsigner.gui.screens.handwritten_screens import (HandwrittenCheckCodeScreen, HandwrittenChecksScreen,
    HandwrittenNoticeScreen, HandwrittenReadingScreen, HandwrittenScanScreen, HandwrittenWordCheckScreen)
from seedsigner.gui.screens.screen import ButtonOption, ButtonOptionWithoutTranslation
from seedsigner.gui.screens.seed_screens import SeedMnemonicEntryScreen
from seedsigner.hardware.camera import Camera
from seedsigner.helpers.l10n import mark_for_translation as _mft
from seedsigner.models.seed import InvalidSeedException, Seed
from seedsigner.models.settings import SettingsConstants
from seedsigner.views.view import BackStackView, Destination, MainMenuView, View



class HandwrittenReview:
    """
    The reading of the photo, shared by the review Views through their `view_args`, so
    that going back finds the words already confirmed. `reading` is the only state that
    changes: each word confirmed replaces it by `reading.confirm(k, word)`. `first` is the
    reading as made from the photo; it fixes the order of the check and the seed that
    its fingerprint verified. The default `repr()` keeps the words out of the
    Controller's back_stack logs. `words_only`: the number of words of a reading of the
    first words of a seed (calculation of its last word), else None.
    """
    def __init__(self, reading, words_only: int = None):
        self.first = reading
        self.reading = reading
        self.words_only = words_only


    @property
    def order(self) -> tuple:
        """
        Positions in the order they are checked, set by the reading: the words pointed
        at by the Word Check Code, then the words the reader is unsure of, then the others.
        The first words of a seed: in the order written.
        """
        if self.words_only:
            return tuple(range(len(self.first.words)))
        return self.first.review_order


    def verified_fingerprint(self) -> str:
        """
        The fingerprint of the seed verified by the reading (the one written on the
        paper, read with at most a doubtful character), or None if no seed was verified.
        """
        if not self.first.verified:
            return None
        return Seed(list(self.first.words)).get_fingerprint()



class HandwrittenScanView(View):
    """ `words_only`: scan the first 11 or 23 words of a seed (calculation of its last word). """
    def __init__(self, words_only: int = None):
        super().__init__()
        self.words_only = words_only


    def run(self):
        # The networks are loaded while the photo is framed: the preview is limited by
        # the camera, not by the processor. A failure is left to the reading, which
        # loads them again.
        from seedsigner.helpers import haller
        threading.Thread(target=haller.preload, daemon=True).start()

        photo = self.run_screen(HandwrittenScanScreen)

        if photo == RET_CODE__BACK_BUTTON:
            return Destination(BackStackView)

        _PhotoHolder.put(photo)
        if self.words_only:
            return Destination(HandwrittenReadView, view_args={"words_only": self.words_only})
        return Destination(HandwrittenReadView)



class _PhotoHolder:
    """
    Hands the photo from HandwrittenScanView to HandwrittenReadView outside of the
    Destination: the Controller logs every Destination with its `view_args`, and the
    photo of a seed must never be written anywhere. Single use: the reading takes it and
    the holder is emptied at once.
    """
    _photo = None

    @classmethod
    def put(cls, photo: bytes):
        cls._photo = photo


    @classmethod
    def take(cls) -> bytes:
        photo, cls._photo = cls._photo, None
        return photo



class HandwrittenReadView(View):
    """
    Reads the words in a background thread while the screen displays the progress.
    Removed from the back_stack once done.

    The photo (JPEG data from the camera, decoded in the reading thread) is taken from
    `_PhotoHolder` when the View is created (the View is never in the back_stack once
    done, so it is not created again without a new photo), and released once decoded.
    """
    def __init__(self, words_only: int = None):
        super().__init__()
        self.photo = _PhotoHolder.take()
        self.words_only = words_only


    def run(self):
        from seedsigner.helpers import haller

        def read_function(screen):
            jpeg, self.photo = self.photo, None
            photo = Camera.get_instance().decode_frame(jpeg, expand=True, grayscale=True)
            screen.show_photo(photo)
            if self.words_only:
                return haller.read(photo, on_progress=screen.show_progress, words=self.words_only)
            return haller.read(photo, on_progress=screen.show_progress)

        reading = self.run_screen(HandwrittenReadingScreen, read_function=read_function)
        if reading.status is haller.Status.NOT_FOUND:
            failed = {"failure": reading.failure.name, "found": reading.found_count}
            if self.words_only:
                failed["words_only"] = self.words_only
            return Destination(HandwrittenReadFailedView, view_args=failed, skip_current_view=True)

        if self.words_only:
            # The first words of a seed: nothing to show before the words themselves, each checked in turn
            return Destination(HandwrittenCheckView, view_args={"review": HandwrittenReview(reading, self.words_only),
                                                                "step": 0}, skip_current_view=True)

        return Destination(HandwrittenStatusView, view_args={"review": HandwrittenReview(reading)}, skip_current_view=True)



class HandwrittenReadFailedView(View):
    """
    `failure`: name of the haller.Failure of the reading (NO_WORDS, WORDS_CUT_OFF,
    CARD_CUT_OFF, TOO_SMALL, WRONG_COUNT).
    `found`: number of words found, for WRONG_COUNT.
    `words_only`: the number of words scanned for the calculation of the last word, else None.
    """
    RETAKE = ButtonOption("Scan again", FontAwesomeIconConstants.CAMERA)
    CANCEL = ButtonOption("Cancel")

    def __init__(self, failure: str = "NO_WORDS", found: int = 0, words_only: int = None):
        super().__init__()
        self.failure = failure
        self.found = found
        self.words_only = words_only


    def run(self):
        if self.failure == "CARD_CUT_OFF":
            status_headline = _("Card cut off")
            text = _("Move the camera back to fit the whole card.")
        elif self.failure == "WORDS_CUT_OFF":
            status_headline = _("Words cut off")
            text = _("Move the camera back to fit all the words.")
        elif self.failure == "TOO_SMALL":
            status_headline = _("Words too small")
            text = _("Move the camera closer. Good light, no blur.")
        elif self.failure == "WRONG_COUNT" and self.found and self.words_only:
            status_headline = _("{} words found").format(self.found)
            # TRANSLATOR_NOTE: Inserts the number of words to scan before the last word is calculated (e.g. "11")
            text = _("Scan the first {} words.").format(self.words_only)
        elif self.failure == "WRONG_COUNT" and self.found:
            status_headline = _("{} words found").format(self.found)
            text = _("A seed has 12, 15, 18, 21 or 24 words.")
        else:
            status_headline = _("Words not found")
            text = _("Frame all the words, in good light, no blur.")

        button_data = [self.RETAKE, self.CANCEL]
        selected_menu_num = self.run_screen(
            WarningScreen,
            title=_("Scan Failed"),
            status_headline=status_headline,
            text=text,
            show_back_button=False,
            button_data=button_data,
        )
        # the memory of the reading, wiped in the background since the reading ended, is clear before the flow
        # goes on (every way out of the flow passes here)
        from seedsigner.helpers import haller
        haller.settle()

        if button_data[selected_menu_num] == self.RETAKE:
            return Destination(BackStackView)

        elif button_data[selected_menu_num] == self.CANCEL:
            return Destination(MainMenuView)



class HandwrittenStatusView(View):
    """
    Result of the reading: a neutral title, one row per check
    (checksum, fingerprint written on the page, Word Check Code written on the page), the
    confidence of the reader (first row, for information only), and, unless the review is
    optional, a line in the color of the state (verified, not verified, not a valid
    seed).
    The words are then checked, unless the checksum, the fingerprint and the Word Check Code
    all agree (`reading.review_optional`): loading the seed is then the button selected,
    checking the words the other one.
    """
    CHECK = ButtonOption("Check words")
    LOAD = ButtonOption("Load seed")

    # Value of each level of confidence of the reader in the words (haller.Status LOW to HIGH)
    CONFIDENCE_VALUES = {
        1: _mft("Low"),
        2: _mft("Medium"),
        3: _mft("High"),
    }

    def __init__(self, review: HandwrittenReview):
        super().__init__()
        self.review = review


    def checks(self) -> list:
        """
        One row per check: (label, "ok" | "bad" | "none", detail, detail in fixed width).
        First, the confidence of the reader in the words of the photo, before any
        verification (Reading.confidence of the first reading): information on how well
        the words are written, it decides nothing.
        """
        from seedsigner.helpers.haller import LineState, Status
        reading = self.review.reading
        confidence = int(self.review.first.confidence)
        rows = [(_("Confidence"), "ok" if confidence == Status.HIGH else "bad",
                 _(self.CONFIDENCE_VALUES[confidence]), False),
                (_("Checksum"), "ok" if reading.checksum_valid else "bad",
                 # TRANSLATOR_NOTE: Inserts the number of words read (e.g. "12 words")
                 _("{} words").format(len(reading.words)), False)]
        if reading.verified:
            rows.append((_("Fingerprint"), "ok", self.review.verified_fingerprint(), True))
        elif self.review.first.verified:
            # the user changed a word of the seed that the fingerprint verified
            rows.append((_("Fingerprint"), "bad", self.review.verified_fingerprint(), True))
        elif reading.fingerprint is LineState.MISMATCH:
            rows.append((_("Fingerprint"), "bad", reading.fingerprint_text, True))
        elif reading.fingerprint is LineState.UNREADABLE:
            rows.append((_("Fingerprint"), "none", _("unreadable"), False))
        else:
            rows.append((_("Fingerprint"), "none", _("not found"), False))
        if reading.check_code is LineState.MATCH:
            rows.append((_("Word Check"), "ok", reading.check_code_text, True))
        elif reading.check_code is LineState.MISMATCH:
            rows.append((_("Word Check"), "bad", reading.check_code_text, True))
        elif reading.check_code is LineState.UNREADABLE:
            rows.append((_("Word Check"), "none", _("unreadable"), False))
        else:
            rows.append((_("Word Check"), "none", _("not found"), False))
        return rows


    def note(self) -> tuple:
        """ The line below the checks, in the color of the state: (text or None, color) """
        from seedsigner.helpers.haller import Caveat, LineState
        reading = self.review.reading
        code_mismatch = reading.check_code is LineState.MISMATCH
        if not reading.checksum_valid:
            return _("Not a valid seed: some words were misread."), GUIConstants.DIRE_WARNING_COLOR
        if reading.review_optional:
            return None, GUIConstants.SUCCESS_COLOR
        if reading.verified:
            if code_mismatch:
                return _("Verified, but Word Check does not match: check each word."), GUIConstants.SUCCESS_COLOR
            return _("Verified by the fingerprint. Still check each word."), GUIConstants.SUCCESS_COLOR
        if code_mismatch and reading.suggestions:
            # TRANSLATOR_NOTE: Inserts the number of the word pointed at by the Word Check Code (e.g. "7")
            text = _("Not verified. Word Check points at word {}: shown first.").format(min(reading.suggestions) + 1)
        elif reading.caveat is Caveat.FINGERPRINT_MISMATCH or self.review.first.verified:
            text = _("Not verified: a word or a digit may be misread.")
        elif reading.caveat is Caveat.CARD_AT_EDGE:
            text = _("Not verified. The card reaches the edge of the frame.")
        elif reading.caveat is Caveat.AMBIGUOUS_ORDER:
            text = _("Not verified. Two orders are possible: check the numbers.")
        elif reading.check_code is LineState.MATCH:
            text = _("Not verified: Word Check matches, no fingerprint. Check each word.")
        else:
            text = _("Not verified: no fingerprint. Check each word.")
        return text, GUIConstants.WARNING_COLOR


    def run(self):
        reading = self.review.reading
        checks = self.checks()
        note, color = self.note()
        if reading.review_optional:
            button_data = [self.LOAD, self.CHECK]
        else:
            # TRANSLATOR_NOTE: Inserts the number of words to check (e.g. "Check 12 words")
            button_data = [ButtonOptionWithoutTranslation(_("Check {} words").format(len(reading.words)))]
        selected_menu_num = self.run_screen(
            HandwrittenChecksScreen,
            title=_("Scan result"),
            checks=checks,
            note=note,
            note_color=color,
            button_data=button_data,
            selected_button=0,
        )
        # the memory of the reading, wiped in the background since the reading ended, is clear before the flow
        # goes on (every way out of the flow passes here)
        from seedsigner.helpers import haller
        haller.settle()

        if reading.review_optional and button_data[selected_menu_num] == self.LOAD:
            return finish_destination(self.controller, self.review)
        return Destination(HandwrittenCheckView, view_args={"review": self.review, "step": 0}, skip_current_view=True)



def finish_destination(controller, review: HandwrittenReview) -> Destination:
    """
    Once the words are checked (or the check skipped): the seed of the words confirmed is
    loaded, through the fingerprint screen when it was not verified by the fingerprint
    written with the words.
    """
    try:
        seed = Seed(list(review.reading.words))
    except InvalidSeedException:
        return Destination(HandwrittenInvalidView)
    controller.storage.set_pending_seed(seed)
    if not review.reading.verified:
        return Destination(HandwrittenFingerprintView, view_args={"review": review})
    return loaded_destination(controller, review)



def offers_check_code(review: HandwrittenReview, seed: Seed) -> bool:
    """
    The code of the seed loaded is offered to be written with the words only when the
    user confirmed every word, and when no usable code was read: none on the page
    (LineState.ABSENT) or a line that may hold one, not read (LineState.UNREADABLE). Never
    when the code read matches; nor when it does not match, a sign that something was
    misread, maybe a word: no other code is offered then.
    """
    from seedsigner.helpers.haller import LineState
    every_word_confirmed = len(review.reading.confirmed) == len(review.reading.words)
    return (every_word_confirmed and review.first.check_code in (LineState.ABSENT, LineState.UNREADABLE)
            and HandwrittenCheckCodeView.available(seed))



def loaded_destination(controller, review: HandwrittenReview) -> Destination:
    """ Once the seed is loaded (pending): the code to write, when offered, then SeedFinalizeView. """
    from seedsigner.views.seed_views import SeedFinalizeView
    if offers_check_code(review, controller.storage.get_pending_seed()):
        return Destination(HandwrittenWriteCodeView)
    return Destination(SeedFinalizeView)



def last_word_destination(controller, review: HandwrittenReview) -> Destination:
    """
    The first words of a seed, every one confirmed or typed by the user: they become the
    pending mnemonic, and the last word is calculated as after the keyboard
    (ToolsCalcFinalWordFinalizePromptView). A word not confirmed yet is shown again first:
    the calculation is never reached before every word was checked.
    """
    from seedsigner.helpers import haller
    from seedsigner.views.tools_views import ToolsCalcFinalWordFinalizePromptView
    for step, k in enumerate(review.order):
        if k not in review.reading.confirmed:
            return Destination(HandwrittenCheckView, view_args={"review": review, "step": step}, skip_current_view=True)
    words = review.reading.words
    controller.storage.init_pending_mnemonic(len(words) + 1)
    for k, word in enumerate(words):
        controller.storage.update_pending_mnemonic(word, k)
    # the memory of the reading, wiped in the background since the reading ended, is clear before the flow goes on
    haller.settle()
    return Destination(ToolsCalcFinalWordFinalizePromptView)



def next_step_destination(controller, review: HandwrittenReview, step: int) -> Destination:
    """
    After the word of `step` is confirmed: the next word, or the seed once the last word
    is confirmed (the first words of a seed: the calculation of its last word).
    """
    if step + 1 >= len(review.order):
        if review.words_only:
            return last_word_destination(controller, review)
        return finish_destination(controller, review)
    return Destination(HandwrittenCheckView, view_args={"review": review, "step": step + 1}, skip_current_view=True)



def confirm_word(review: HandwrittenReview, k: int, word: str):
    """ Word k confirmed (the word read) or corrected (another one) by the user """
    review.reading = review.reading.confirm(k, word)



def word_options(review: HandwrittenReview, k: int) -> list[str]:
    """
    The readings proposed for word k, most likely first, with the word suggested by
    the Word Check Code: first if the reader had it among its readings, else second. A
    word already confirmed comes first.
    """
    reading = review.reading
    words = [word for word, _p in reading.choices(k, count=5)]
    suggested = reading.suggestions.get(k)
    if suggested is not None:
        if suggested in words:
            words.remove(suggested)
            words.insert(0, suggested)
        else:
            words.insert(min(1, len(words)), suggested)
    if k in reading.confirmed:
        current = reading.words[k]
        if current in words:
            words.remove(current)
        words.insert(0, current)
    return words



class HandwrittenCheckView(View):
    """
    One step of the check of the words (HandwrittenReview.order): one word on its own
    screen (HandwrittenWordCheckScreen), its photographed crop and the readings proposed,
    the most likely selected: one click confirms it and goes on to the next word.
    KEY_LEFT goes back one step; after the last one, the seed is loaded.
    """
    OTHER = ButtonOption("Other word")
    TYPE_WORD = ButtonOption("Type the word", FontAwesomeIconConstants.KEYBOARD)

    def __init__(self, review: HandwrittenReview, step: int):
        super().__init__()
        self.review = review
        self.step = step


    def back(self) -> Destination:
        if self.step == 0 and self.review.words_only:
            return Destination(BackStackView)   # no result screen: back to the scan
        if self.step == 0:
            return Destination(HandwrittenStatusView, view_args={"review": self.review}, skip_current_view=True)
        return Destination(HandwrittenCheckView, view_args={"review": self.review, "step": self.step - 1}, skip_current_view=True)


    def word_options(self, k: int) -> list[str]:
        return word_options(self.review, k)


    def run(self):
        k = self.review.order[self.step]
        reading = self.review.reading
        words = self.word_options(k)
        shown = words[:2]
        # The word proposed, selected, carries a check mark: one click confirms it
        button_data = [ButtonOptionWithoutTranslation(word, return_data=word,
                                                      icon_name=SeedSignerIconConstants.CHECK if i == 0 else None)
                       for i, word in enumerate(shown)]
        button_data.append(self.OTHER if len(words) > 2 else self.TYPE_WORD)
        # the first words of a seed: the word, its readings and the keyboard only
        flagged = not self.review.words_only and (k in self.review.first.doubtful or k in self.review.first.suggestions)
        selected_menu_num = self.run_screen(
            HandwrittenWordCheckScreen,
            # TRANSLATOR_NOTE: Inserts the word number and the number of words (e.g. "Word 5 of 12")
            position=_("Word {} of {}").format(k + 1, len(reading.words)),
            flag=_("Unsure") if flagged else None,
            word_image=reading.images[k],
            note=_("Suggested by the Word Check") if reading.suggestions.get(k) in shown else None,
            button_data=button_data,
        )
        if selected_menu_num == RET_CODE__BACK_BUTTON:
            return self.back()
        choice = button_data[selected_menu_num]
        if choice == self.OTHER:
            # The other readings are listed again by HandwrittenWordOptionsView: words never go
            # in view_args, which the Controller logs
            return Destination(HandwrittenWordOptionsView, view_args={"review": self.review, "step": self.step,
                                                                      "word_index": k})
        if choice == self.TYPE_WORD:
            return Destination(HandwrittenWordEntryView, view_args={"review": self.review, "step": self.step, "word_index": k})
        confirm_word(self.review, k, choice.return_data)
        return next_step_destination(self.controller, self.review, self.step)



class HandwrittenWordOptionsView(View):
    """
    The other readings of a word, then the keyboard.
    """
    TYPE_WORD = ButtonOption("Type the word", FontAwesomeIconConstants.KEYBOARD)

    def __init__(self, review: HandwrittenReview, step: int, word_index: int):
        super().__init__()
        self.review = review
        self.step = step
        self.word_index = word_index
        self.words = word_options(review, word_index)[2:]


    def run(self):
        button_data = [ButtonOptionWithoutTranslation(word, return_data=word) for word in self.words] + [self.TYPE_WORD]
        selected_menu_num = self.run_screen(
            HandwrittenWordCheckScreen,
            # TRANSLATOR_NOTE: Inserts the word number and the number of words (e.g. "Word 5 of 12")
            position=_("Word {} of {}").format(self.word_index + 1, len(self.review.reading.words)),
            word_image=self.review.reading.images[self.word_index],
            button_data=button_data,
        )
        if selected_menu_num == RET_CODE__BACK_BUTTON:
            return Destination(BackStackView)
        if button_data[selected_menu_num] == self.TYPE_WORD:
            return Destination(HandwrittenWordEntryView, view_args={"review": self.review, "step": self.step,
                                                                    "word_index": self.word_index}, skip_current_view=True)
        confirm_word(self.review, self.word_index, button_data[selected_menu_num].return_data)
        return next_step_destination(self.controller, self.review, self.step)



class HandwrittenWordEntryView(View):
    def __init__(self, review: HandwrittenReview, step: int, word_index: int):
        super().__init__()
        self.review = review
        self.step = step
        self.word_index = word_index


    def run(self):
        current_word = self.review.reading.words[self.word_index]

        word = self.run_screen(
            SeedMnemonicEntryScreen,
            # TRANSLATOR_NOTE: Inserts the word number (e.g. "Seed Word #6")
            title=_("Seed Word #{}").format(self.word_index + 1),  # Human-readable 1-indexing!
            initial_letters=list(current_word),
            wordlist=Seed.get_wordlist(),
        )

        if word == RET_CODE__BACK_BUTTON:
            return Destination(HandwrittenCheckView, view_args={"review": self.review, "step": self.step}, skip_current_view=True)

        confirm_word(self.review, self.word_index, word)
        return next_step_destination(self.controller, self.review, self.step)



class HandwrittenFingerprintView(View):
    """
    Shown when the seed loaded was not verified by a fingerprint written with its words,
    once the user has confirmed every word.

    The fingerprint of the words alone is only offered to be written next to them when no
    fingerprint line was found with them, and is said to stand for the words confirmed;
    the fingerprint shown by the wallet that made the seed is recommended first. When a
    line was found but not read, it is only to be compared with that line. A fingerprint
    read on the paper that does not match is never to be replaced: a word or a character
    may be misread, and every word is to be compared with the paper again. The fingerprint
    of the words is then only given for information.
    """
    NEXT = ButtonOption("Next")

    def __init__(self, review: HandwrittenReview):
        super().__init__()
        self.review = review


    def written_fingerprint(self):
        """
        The fingerprint written with the words, as checked by the reading, or None if none
        was read.
        """
        from seedsigner.helpers.haller import LineState
        first = self.review.first
        if first.verified:
            # Verified seed in which the user changed a word
            return self.review.verified_fingerprint()
        if first.fingerprint is LineState.MISMATCH:
            return first.fingerprint_text
        return None


    def run(self):
        from seedsigner.helpers.haller import LineState
        # Fingerprint of the words alone
        pending_seed = self.controller.storage.get_pending_seed()
        seed_fingerprint = Seed(pending_seed.mnemonic_list, wordlist_language_code=pending_seed.wordlist_language_code).get_fingerprint()
        written = self.written_fingerprint()

        if written is None:
            if self.review.first.fingerprint is LineState.UNREADABLE:
                # A fingerprint line was found but could not be read
                text = _("For the words you confirmed: compare it with the fingerprint written with them.")
            else:
                text = _("Fingerprint of your seed. Write it on its own line with your words: it lets Haller verify them.")
            selected_menu_num = self.run_screen(
                LargeIconStatusScreen,
                title=_("Fingerprint"),
                status_icon_name=SeedSignerIconConstants.FINGERPRINT,
                status_color=GUIConstants.ACCENT_COLOR,
                status_headline=seed_fingerprint,
                text=text,
                show_back_button=True,
                button_data=[self.NEXT],
            )
            if selected_menu_num == RET_CODE__BACK_BUTTON:
                return Destination(BackStackView)
            return loaded_destination(self.controller, self.review)

        if written == seed_fingerprint:
            # A fingerprint read that matched none of the seeds read matches the words as
            # confirmed by the user
            selected_menu_num = self.run_screen(
                LargeIconStatusScreen,
                title=_("Fingerprint"),
                status_icon_name=SeedSignerIconConstants.FINGERPRINT,
                status_color=GUIConstants.ACCENT_COLOR,
                status_headline=seed_fingerprint,
                # TRANSLATOR_NOTE: Inserts the fingerprint as read on the paper (e.g. "73c5da0a")
                text=_("Yours, {}, matches the words you confirmed.").format(written),
                show_back_button=True,
                button_data=[self.NEXT],
            )
            if selected_menu_num == RET_CODE__BACK_BUTTON:
                return Destination(BackStackView)
            return loaded_destination(self.controller, self.review)

        self.run_screen(
            HandwrittenNoticeScreen,
            title=_("Fingerprint"),
            status_headline=_("Does not match"),
            paragraphs=[
                # TRANSLATOR_NOTE: Inserts the fingerprint as read on the paper (e.g. "73c5da0a")
                (None, _("Your fingerprint, read {}, does not match the words you confirmed.").format(written)),
                (SeedSignerIconConstants.WARNING, _("A word or a character may be misread: compare each word with your paper.")),
                # TRANSLATOR_NOTE: Inserts the fingerprint of the words confirmed (e.g. "73c5da0a")
                (None, _("For information, these words give {}. Keep the fingerprint you wrote.").format(seed_fingerprint)),
            ],
            button_data=[self.NEXT],
        )
        return Destination(HandwrittenFingerprintChoiceView, view_args={"review": self.review}, skip_current_view=True)



class HandwrittenFingerprintChoiceView(View):
    """
    After a fingerprint that does not match the words confirmed: back to the words, or
    on with the seed as confirmed.
    """
    REVIEW = ButtonOption("Review words")
    CONTINUE = ButtonOption("Continue anyway")

    def __init__(self, review: HandwrittenReview):
        super().__init__()
        self.review = review


    def run(self):
        button_data = [self.REVIEW, self.CONTINUE]
        selected_menu_num = self.run_screen(
            ButtonListScreen,
            title=_("Does not match"),
            button_data=button_data,
            show_back_button=False,
        )
        if button_data[selected_menu_num] == self.CONTINUE:
            return loaded_destination(self.controller, self.review)
        return Destination(BackStackView)



class HandwrittenInvalidView(View):
    EDIT = ButtonOption("Review & edit")
    DISCARD = ButtonOption("Discard", button_label_color="red")

    def run(self):
        button_data = [self.EDIT, self.DISCARD]
        selected_menu_num = self.run_screen(
            DireWarningScreen,
            title=_("Invalid Mnemonic!"),
            status_icon_name=SeedSignerIconConstants.ERROR,
            status_headline=None,
            text=_("Checksum failure; not a valid seed phrase."),
            show_back_button=False,
            button_data=button_data,
        )

        if button_data[selected_menu_num] == self.EDIT:
            return Destination(BackStackView)

        elif button_data[selected_menu_num] == self.DISCARD:
            return Destination(MainMenuView)



class HandwrittenCheckCodeView(View):
    """
    The Word Check Code of a seed (experimental: helpers.haller.check_code), shown only on
    request from the backup options. Like the words, it is never shown on an export screen
    nor in a QR code.
    """
    def __init__(self, seed: Seed):
        super().__init__()
        self.seed = seed

    @staticmethod
    def available(seed: Seed) -> bool:
        """ A Word Check Code is defined for 12 to 24 English words. """
        return (seed.wordlist_language_code == SettingsConstants.WORDLIST_LANGUAGE__ENGLISH
                and len(seed.mnemonic_list) in (12, 15, 18, 21, 24))

    def run(self):
        from seedsigner.helpers import haller
        self.run_screen(HandwrittenCheckCodeScreen, code=haller.check_code(self.seed.mnemonic_list))
        return Destination(BackStackView)



class HandwrittenWriteCodeView(View):
    """
    After every word was confirmed by the user and the seed loaded, when no usable check
    code was read (offers_check_code): the code of the seed, to write with the words
    (experimental), with a warning, since a code may be on the page
    and not read. Shown on this screen only, like on request from the backup options;
    never on an export screen nor in a QR code.
    """
    NEXT = ButtonOption("Next")
    # Shorter than the text of HandwrittenCheckCodeScreen: with the warning, both fit 240 x 240
    # above the button only in three lines each
    TEXT = _mft("Write it with the fingerprint: checking your words becomes optional. Keep it secret.")
    WARNING = _mft("Your backup already has a code? Haller could not read it. Check it and your words.")

    def run(self):
        from seedsigner.helpers import haller
        from seedsigner.views.seed_views import SeedFinalizeView
        self.run_screen(
            HandwrittenCheckCodeScreen,
            code=haller.check_code(self.controller.storage.get_pending_seed().mnemonic_list),
            text=self.TEXT,
            warning=self.WARNING,
            show_back_button=False,
            button_data=[self.NEXT],
        )
        return Destination(SeedFinalizeView, skip_current_view=True)
