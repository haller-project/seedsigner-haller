"""
Loads a seed from a photo of its handwritten words: a SeedSigner 12-word or 24-word seed card, or a free list of
words. The views of the Raspberry Pi (seedsigner.views.handwritten_views) on the
native screens of the ESP32-P4 (seedsigner.gui.handwritten_screens).

Flow: photo (HandwrittenScanView: the camera of image entropy, photo of the whole field kept in the firmware),
reading (HandwrittenReadView), result (HandwrittenStatusView: checksum, fingerprint written with the words, check
code below the last word, and the confidence of the reader for information), check of the words
(HandwrittenCheckView: one word at a time, the words pointed at by the Word Check Code or marked by the reader first),
then, when the seed was not verified by its fingerprint, its fingerprint (HandwrittenFingerprintView), and the
standard SeedFinalizeView. Checking the words is always required, except when the checksum, the fingerprint and the
Word Check Code all agree (`Reading.review_optional`): it is then offered. Once the user has
confirmed every word, and only if the page shows no trace of a Word Check Code, the Word Check Code
of the seed is offered to be written (HandwrittenWriteCodeView, rule of 2026-12-03).

The reading is the engine Haller, behind `seedsigner.helpers.haller`. The photo is only kept in the memory of the
firmware, and only until the reading is done.
"""
import logging

from embit import bip39

from seedsigner.compat.l10n import gettext as _

from seedsigner.gui.constants import FontAwesomeIconConstants, GUIConstants, SeedSignerIconConstants, StatusType
from seedsigner.gui.handwritten_screens import (checks_screen, code_screen, run_handwritten_camera,
    show_reading_screen, word_screen)
from seedsigner.helpers import haller
from seedsigner.helpers.haller import Caveat, LineState, Status
from seedsigner.helpers.l10n import mark_for_translation as _mft
from seedsigner.models.seed import InvalidSeedException, Seed
from seedsigner.models.settings import SettingsConstants
from seedsigner.views.view import (BackStackView, ButtonOption, ButtonOptionWithoutTranslation, Destination,
    MainMenuView, RET_CODE__BACK_BUTTON, View)

logger = logging.getLogger(__name__)



class HandwrittenReview:
    """
    The reading of the photo, shared by the review Views through their `view_args`, so
    that going back finds the words already confirmed. `reading` is the only state that
    changes: each word confirmed replaces it by `reading.confirm(k, word)`. `first` is the
    reading as made from the photo; it fixes the order of the check and the seed that
    its fingerprint verified. The `repr()` keeps the words out of the Controller's
    back_stack logs.
    """
    def __init__(self, reading):
        self.first = reading
        self.reading = reading
        self.pulsed = False     # the button that confirms a word was pulsed once, on the first word checked


    def __repr__(self):
        return "HandwrittenReview()"


    @property
    def order(self) -> tuple:
        """
        Positions in the order they are checked, set by the reading: the words pointed
        at by the Word Check Code, then the words the reader is unsure of, then the others.
        """
        return self.first.review_order


    def verified_fingerprint(self) -> str:
        """
        The fingerprint of the seed verified by the reading, or None if no seed was verified.
        """
        if not self.first.verified:
            return None
        return Seed(list(self.first.words)).get_fingerprint()



class HandwrittenScanView(View):
    def run(self):
        if not run_handwritten_camera():
            return Destination(BackStackView)
        return Destination(HandwrittenReadView)



class HandwrittenReadView(View):
    """
    Reads the photo taken while the reading screen shows the progress. Removed from the
    back_stack once done: going back from the result takes a new photo.
    """
    def run(self):
        show_reading_screen()
        try:
            reading = haller.read()
        except haller.HallerError as e:
            logger.error("handwritten reading failed: %s", e)
            return Destination(HandwrittenReadFailedView, view_args={"failure": "ENGINE"}, skip_current_view=True)

        if reading.status == Status.NOT_FOUND:
            return Destination(HandwrittenReadFailedView, view_args={"failure": haller.Failure.name(reading.failure),
                                                                     "found": reading.found_count},
                               skip_current_view=True)

        return Destination(HandwrittenStatusView, view_args={"review": HandwrittenReview(reading)}, skip_current_view=True)



class HandwrittenReadFailedView(View):
    """
    `failure`: name of the haller.Failure of the reading (NO_WORDS, WORDS_CUT_OFF,
    CARD_CUT_OFF, TOO_SMALL, WRONG_COUNT), or ENGINE when the reading could not finish.
    `found`: number of words found, for WRONG_COUNT.
    """
    RETAKE = ButtonOption("Retake photo", FontAwesomeIconConstants.CAMERA)
    CANCEL = ButtonOption("Cancel")

    def __init__(self, failure: str = "NO_WORDS", found: int = 0):
        super().__init__()
        self.failure = failure
        self.found = found


    def run(self):
        if self.failure == "CARD_CUT_OFF":
            status_headline = _("Card cut off")
            text = _("Move the camera back so the whole card fits in the photo.")
        elif self.failure == "WORDS_CUT_OFF":
            status_headline = _("Words cut off")
            text = _("Move the camera back so all the words fit in the photo.")
        elif self.failure == "TOO_SMALL":
            status_headline = _("Words too small")
            text = _("Move the camera closer so the words fill more of the photo, with good light and no blur.")
        elif self.failure == "WRONG_COUNT" and self.found:
            status_headline = _("{} words found").format(self.found)
            text = _("A seed has 12, 15, 18, 21 or 24 words. Check that none is missing.")
        elif self.failure == "ENGINE":
            status_headline = _("Reading stopped")
            text = _("The reading could not finish. Take the photo again.")
        else:
            status_headline = _("Words not found")
            text = _("Fit all the words in the photo, with good light and no blur.")

        button_data = [self.RETAKE, self.CANCEL]
        selected_menu_num = self.run_status_screen(
            status_type=StatusType.WARNING,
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
    (checksum, fingerprint written with the words, Word Check Code below the last word), the
    confidence of the reader, for information only and left out when every check
    passes, and a line in the color of the state (verified, not verified, not a valid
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

    # The mark of a check: passed, failed, nothing to check
    MARKS = {
        "ok": (SeedSignerIconConstants.CHECK, GUIConstants.SUCCESS_COLOR),
        "bad": (SeedSignerIconConstants.ERROR, GUIConstants.DIRE_WARNING_COLOR),
        "none": ("", GUIConstants.LABEL_FONT_COLOR),
    }

    def __init__(self, review: HandwrittenReview):
        super().__init__()
        self.review = review


    def checks(self) -> list:
        """
        One row per check: (label, "ok" | "bad" | "none", detail). First, the confidence of
        the reader in the words of the photo, before any verification (confidence of the
        first reading): information on how well the words are written, it decides nothing.
        """
        reading = self.review.reading
        confidence = self.review.first.confidence
        rows = [(_("Confidence"), "ok" if confidence == Status.HIGH else "bad",
                 _(self.CONFIDENCE_VALUES[confidence])),
                (_("Checksum"), "ok" if reading.checksum_valid else "bad",
                 # TRANSLATOR_NOTE: Inserts the number of words read (e.g. "12 words")
                 _("{} words").format(len(reading.words)))]
        if reading.verified:
            rows.append((_("Fingerprint"), "ok", self.review.verified_fingerprint()))
        elif self.review.first.verified:
            # the user changed a word of the seed that the fingerprint verified
            rows.append((_("Fingerprint"), "bad", self.review.verified_fingerprint()))
        elif reading.fingerprint == LineState.MISMATCH:
            rows.append((_("Fingerprint"), "bad", reading.fingerprint_text))
        elif reading.fingerprint == LineState.UNREADABLE:
            rows.append((_("Fingerprint"), "none", _("unreadable")))
        else:
            rows.append((_("Fingerprint"), "none", _("not found")))
        if reading.check_code == LineState.MATCH:
            rows.append((_("Word Check"), "ok", reading.check_code_text))
        elif reading.check_code == LineState.MISMATCH:
            rows.append((_("Word Check"), "bad", reading.check_code_text))
        elif reading.check_code == LineState.UNREADABLE:
            rows.append((_("Word Check"), "none", _("unreadable")))
        else:
            rows.append((_("Word Check"), "none", _("not found")))
        return rows


    def note(self) -> tuple:
        """ The line below the checks, in the color of the state: (text or None, color) """
        reading = self.review.reading
        code_mismatch = reading.check_code == LineState.MISMATCH
        if not reading.checksum_valid:
            return _("Not a valid seed: some words were misread."), GUIConstants.DIRE_WARNING_COLOR
        if reading.review_optional:
            return None, GUIConstants.SUCCESS_COLOR
        if reading.verified:
            if code_mismatch:
                return _("Verified, but the code does not match: check each word."), GUIConstants.SUCCESS_COLOR
            return _("Verified by the fingerprint. Still check each word."), GUIConstants.SUCCESS_COLOR
        if code_mismatch and reading.suggestions:
            # TRANSLATOR_NOTE: Inserts the number of the word pointed at by the Word Check Code (e.g. "7")
            text = _("Not verified. The code points at word {}: shown first.").format(min(reading.suggestions) + 1)
        elif reading.caveat == Caveat.FINGERPRINT_MISMATCH or self.review.first.verified:
            text = _("Not verified: a word or a digit may be misread.")
        elif reading.caveat == Caveat.CARD_AT_EDGE:
            text = _("Not verified. The card reaches the edge of the photo.")
        elif reading.caveat == Caveat.AMBIGUOUS_ORDER:
            text = _("Not verified. Two orders are possible: check the numbers.")
        elif reading.check_code == LineState.MATCH:
            text = _("Not verified: code matches, no fingerprint. Check each word.")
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
        rows = []
        for label, state, value in checks:
            icon, icon_color = self.MARKS[state]
            rows.append({"icon": icon, "color": icon_color, "label": label, "value": value or ""})
        selected_menu_num = self.run_screen(
            checks_screen,
            title=_("Scan result"),
            show_back_button=False,
            checks=rows,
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
    words = list(review.reading.words)
    # A wrong checksum is tested here, before Seed(): on MicroPython, Seed reports it by a TypeError of its logging
    # (seed.py, logger.info(..., exc_info=True), an argument the logging of MicroPython does not take) instead of
    # InvalidSeedException
    if not bip39.mnemonic_is_valid(" ".join(words)):
        return Destination(HandwrittenInvalidView)
    try:
        seed = Seed(words)
    except InvalidSeedException:
        return Destination(HandwrittenInvalidView)
    controller.storage.set_pending_seed(seed)
    if not review.reading.verified:
        return Destination(HandwrittenFingerprintView, view_args={"review": review})
    return loaded_destination(controller, review)



def offers_check_code(review: HandwrittenReview, seed: Seed) -> bool:
    """
    The Word Check Code is offered to be written only when the user confirmed every word and
    no usable code was read: none on the page, or a line that may hold one, not read
    Never after "Load seed" (check skipped), never when
    a code was read, matching or not.
    """
    reading = review.reading
    return (len(reading.confirmed) == len(reading.words)
            and review.first.check_code in (LineState.ABSENT, LineState.UNREADABLE)
            and HandwrittenCheckCodeView.available(seed))



def loaded_destination(controller, review: HandwrittenReview) -> Destination:
    """ The seed is loaded: its Word Check Code to write when offered, then SeedFinalizeView """
    if offers_check_code(review, controller.storage.get_pending_seed()):
        return Destination(HandwrittenWriteCodeView)
    from seedsigner.views.seed_views import SeedFinalizeView
    return Destination(SeedFinalizeView)



def next_step_destination(controller, review: HandwrittenReview, step: int) -> Destination:
    """
    After the word of `step` is confirmed: the next word, or the seed once the last word
    is confirmed.
    """
    if step + 1 >= len(review.order):
        return finish_destination(controller, review)
    return Destination(HandwrittenCheckView, view_args={"review": review, "step": step + 1}, skip_current_view=True)



def confirm_word(review: HandwrittenReview, k: int, word: str):
    """ Word k confirmed (the word read) or corrected (another one) by the user """
    review.reading = review.reading.confirm(k, word)



def run_word_screen(view: View, review: HandwrittenReview, k: int, button_data: list, flag: bool = False,
                    note: str = None, pulse_index: int = None) -> int:
    """
    The screen of word k: its number (with the warning icon when the reader is unsure of it
    or the Word Check Code points at it), its crop, a note and the readings as buttons.
    """
    reading = review.reading
    return view.run_screen(
        word_screen(reading.images[k]),
        # TRANSLATOR_NOTE: Inserts the word number and the number of words (e.g. "Word 5 of 12")
        title=_("Word {} of {}").format(k + 1, len(reading.words)),
        top_nav_icon_name=SeedSignerIconConstants.WARNING if flag else None,
        top_nav_icon_color=GUIConstants.WARNING_COLOR if flag else None,
        note=note,
        button_data=button_data,
        pulse_index=pulse_index,
    )



def word_options(review, k: int) -> list:
    """
    The readings proposed for word k, most likely first, with the word suggested by
    the Word Check Code: first if the reader had it among its readings, else second. A
    word already confirmed comes first.
    """
    reading = review.reading
    words = [word for word, _p in reading.choices(k, 5)]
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
    screen, its photographed crop and the readings proposed, the most likely first: one
    click confirms it and goes on to the next word. Back goes back one step; after the
    last one, the seed is loaded.
    """
    OTHER = ButtonOption("Other word")
    TYPE_WORD = ButtonOption("Type the word", FontAwesomeIconConstants.KEYBOARD)

    def __init__(self, review: HandwrittenReview, step: int):
        super().__init__()
        self.review = review
        self.step = step


    def back(self) -> Destination:
        if self.step == 0:
            return Destination(HandwrittenStatusView, view_args={"review": self.review}, skip_current_view=True)
        return Destination(HandwrittenCheckView, view_args={"review": self.review, "step": self.step - 1}, skip_current_view=True)


    def word_options(self, k: int) -> list:
        return word_options(self.review, k)


    def run(self):
        k = self.review.order[self.step]
        reading = self.review.reading
        words = self.word_options(k)
        shown = words[:2]
        # the word proposed (first) with a check mark: one click confirms it
        button_data = [ButtonOptionWithoutTranslation(word, icon_name=SeedSignerIconConstants.CHECK if i == 0 else None,
                                                      return_data=word) for i, word in enumerate(shown)]
        button_data.append(self.OTHER if len(words) > 2 else self.TYPE_WORD)
        flagged = k in self.review.first.doubtful or k in self.review.first.suggestions
        # its button pulses once, on the first word checked
        pulse = None if self.review.pulsed else 0
        self.review.pulsed = True
        selected_menu_num = run_word_screen(
            self, self.review, k, button_data, flag=flagged, pulse_index=pulse,
            note=_("Suggested by the Word Check Code") if reading.suggestions.get(k) in shown else None)
        if selected_menu_num == RET_CODE__BACK_BUTTON:
            return self.back()
        choice = button_data[selected_menu_num]
        if choice == self.OTHER:
            # the other readings are listed again by HandwrittenWordOptionsView: words never go in view_args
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
        selected_menu_num = run_word_screen(self, self.review, self.word_index, button_data)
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
        word = self.run_screen(
            "seed_mnemonic_entry_screen",
            # TRANSLATOR_NOTE: Inserts the word number (e.g. "Seed Word #6")
            title=_("Seed Word #{}").format(self.word_index + 1),  # Human-readable 1-indexing!
            initial_letters=list(self.review.reading.words[self.word_index]),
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
        first = self.review.first
        if first.verified:
            # Verified seed in which the user changed a word
            return self.review.verified_fingerprint()
        if first.fingerprint == LineState.MISMATCH:
            return first.fingerprint_text
        return None


    def fingerprint_screen(self, fingerprint: str, text: str) -> int:
        return self.run_status_screen(
            status_type=StatusType.CUSTOM,
            title=_("Fingerprint"),
            icon=SeedSignerIconConstants.FINGERPRINT,
            icon_color=GUIConstants.ACCENT_COLOR,
            status_headline=fingerprint,
            text=text,
            show_back_button=True,
            button_data=[self.NEXT],
        )


    def run(self):
        # Fingerprint of the words alone
        pending_seed = self.controller.storage.get_pending_seed()
        seed_fingerprint = Seed(pending_seed.mnemonic_list, wordlist_language_code=pending_seed.wordlist_language_code).get_fingerprint()
        written = self.written_fingerprint()

        if written is None:
            if self.review.first.fingerprint == LineState.UNREADABLE:
                # A fingerprint line was found but could not be read
                text = _("For the words you confirmed: compare it with the fingerprint written with them.")
            else:
                text = _("Fingerprint of your seed. Write it near your words: it lets Haller verify them next time.")
            if self.fingerprint_screen(seed_fingerprint, text) == RET_CODE__BACK_BUTTON:
                return Destination(BackStackView)
            return loaded_destination(self.controller, self.review)

        if written == seed_fingerprint:
            # A fingerprint read that matched none of the seeds read matches the words as
            # confirmed by the user
            # TRANSLATOR_NOTE: Inserts the fingerprint as read on the paper (e.g. "73c5da0a")
            text = _("Yours, {}, matches the words you confirmed.").format(written)
            if self.fingerprint_screen(seed_fingerprint, text) == RET_CODE__BACK_BUTTON:
                return Destination(BackStackView)
            return loaded_destination(self.controller, self.review)

        self.run_status_screen(
            status_type=StatusType.WARNING,
            title=_("Fingerprint"),
            status_headline=_("Does not match"),
            text="\n\n".join((
                # TRANSLATOR_NOTE: Inserts the fingerprint as read on the paper (e.g. "73c5da0a")
                _("Your fingerprint, read {}, does not match the words you confirmed.").format(written),
                _("A word or a character may be misread: compare each word with your paper."),
                # TRANSLATOR_NOTE: Inserts the fingerprint of the words confirmed (e.g. "73c5da0a")
                _("For information, these words give {}. Keep the fingerprint you wrote.").format(seed_fingerprint),
            )),
            show_back_button=False,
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
        selected_menu_num = self.run_button_list_screen(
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
        selected_menu_num = self.run_status_screen(
            status_type=StatusType.DIRE_WARNING,
            title=_("Invalid Mnemonic!"),
            status_headline=None,
            text=_("Checksum failure; not a valid seed phrase."),
            show_back_button=False,
            button_data=button_data,
        )

        if button_data[selected_menu_num] == self.EDIT:
            return Destination(BackStackView)

        elif button_data[selected_menu_num] == self.DISCARD:
            return Destination(MainMenuView)



def run_check_code_screen(view: View, seed: Seed, button: ButtonOption, warning: str = None) -> int:
    """ The Word Check Code of the seed, large, what it brings and, when given, a warning (haller_code_screen) """
    from seedsigner.helpers import haller
    return view.run_screen(
        code_screen,
        title=_("Word Check Code"),
        code=haller.check_code(seed.mnemonic_list),
        text=_("Word Check Code of your seed. Write it near your words: checking them becomes optional next time. Keep it secret."),
        warning=warning,
        show_back_button=False,
        button_data=[button],
    )



class HandwrittenWriteCodeView(View):
    """
    After a seed confirmed word by word by the user when no usable Word Check Code was read
    (offers_check_code): its Word Check Code to write with the words (experimental), with a
    warning, since a code may be on the page and not read; then SeedFinalizeView.
    """
    NEXT = ButtonOption("Next")

    def run(self):
        run_check_code_screen(self, self.controller.storage.get_pending_seed(), self.NEXT, warning=_(
            "Your backup already has a code? Haller could not read it. Check the code and your words."))
        from seedsigner.views.seed_views import SeedFinalizeView
        return Destination(SeedFinalizeView, skip_current_view=True)



class HandwrittenCheckCodeView(View):
    """
    The Word Check Code of a seed (experimental), shown only on request from the backup
    options. Like the words, it is never shown on an export screen nor in a QR code.
    """
    DONE = ButtonOption("Done")

    def __init__(self, seed: Seed):
        super().__init__()
        self.seed = seed

    @staticmethod
    def available(seed: Seed) -> bool:
        """ A Word Check Code is defined for 12 to 24 English words. """
        return (seed.wordlist_language_code == SettingsConstants.WORDLIST_LANGUAGE__ENGLISH
                and len(seed.mnemonic_list) in (12, 15, 18, 21, 24))

    def run(self):
        run_check_code_screen(self, self.seed, self.DONE)
        return Destination(BackStackView)
