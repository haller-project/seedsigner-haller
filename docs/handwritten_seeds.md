# Handwritten seeds

SeedSigner can load a seed by scanning its handwritten words. Point the
camera at the official SeedSigner 12- or 24-word card, or at a list of 12,
15, 18, 21 or 24 words you wrote yourself: on blank or ruled paper, in one or
two columns, with or without numbers. Haller, the reader built into this
fork, reads the words on the device. You do not type them one by one, but you
still compare them with your paper (see [Review of the words](#review-of-the-words)).

Haller-2 is the version shipped here. It has two small networks, a word
detector and a multitask reader, both run in 16-bit integers by a C library.
Haller-1 was the first published version. Its full measurements are kept in
the history sections below. Where a setting of Haller-2 was chosen with
Haller-1, "How it works" gives the Haller-1 measurement behind it, marked
"Measured with Haller-1".

The feature is disabled by default. Enable Settings → Advanced →
"Handwritten seeds": "Scan written seed" then appears next to "Scan a SeedQR"
in the seed loading menus.

## Status

**Proof of concept.** The reading engine is complete; the user experience is
not final. Use test seeds only. Known limits:

- Only the English BIP39 word list is read.
- A blank official card is read as 12 uncertain words instead of being
  rejected.
- A scan cannot be cancelled once the reading has started.
- The words read and the images of the words, held by the Python application,
  are not wiped from memory (see [Limits and threat model](#limits-and-threat-model)).
- Accuracy and reading times: see [Accuracy](#accuracy) and
  [Timings](#timings), which point to the model card and the evaluation
  report of the Haller release.

## What to write on the page

- **The words**, in the order of the seed. Capitals are recommended; cursive
  is read less reliably.
- **The fingerprint** (recommended, not required): the 8 hexadecimal digits of
  the master key fingerprint of the words alone, without a passphrase.
  SeedSigner shows it when a seed is loaded, before the passphrase step. With
  it, Haller can tell you that the seed is **verified**.
- **The Word Check Code** (WCC; recommended, not required, experimental): six
  capital letters in two groups of three, computed from the words. SeedSigner
  shows it under Seed options → Backup seed → Word Check Code, when
  handwritten seeds are enabled. With the fingerprint, it makes the review of
  the words optional. Keep it as secret as the words. Definition: the
  [Word Check Code specification](https://hallerseed.org/spec.html) (24 bits:
  two Reed-Solomon parity symbols of the word indices, written with a
  16-letter alphabet).

Write the fingerprint and the WCC each on its own line, anywhere on the page.
A label such as "FP:", "xfp" or "fingerprint" is optional. The front of the
official SeedSigner card has no fingerprint field, and Haller reads one side
only: write the fingerprint on the front, beside the words.

## Scan and review

### Scan

1. The camera preview opens while the weights load in the background. A click takes a full-resolution still (2592 × 1944),
   kept in memory as JPEG data.
2. Haller reads the still on the device: several seconds on a Pi Zero (see
   [Timings](#timings)). The progress bar moves at a steady pace. The screen
   shows the still while the words are searched, then the area of the words,
   with the word being read outlined, and that word.
3. The result screen ("Scan result") shows one row per check, passed (green),
   failed (red) or with nothing to check (gray):
   - **Checksum**: the BIP39 checksum of the words read (the row also shows the
     number of words);
   - **Fingerprint**: the fingerprint written on the page (see
     [Trust in a reading](#trust-in-a-reading));
   - **Word Check**: the WCC written on the page.

   A **Confidence** row comes first: the level of the reader, for information
   only (it decides nothing). Below the rows, a line in the color of the state
   explains the result. It starts with "Verified" (green) only when the
   fingerprint written on the page is read and matches the words. Otherwise it
   starts with "Not verified" and says why: no fingerprint, a fingerprint that
   does not match, the card at the edge of the image, two possible orders, or
   the word the WCC points at. It says "Not a valid seed" when the checksum
   fails. When the review is optional (all three checks agree), the rows say it
   all and no line is shown.

### Review of the words

You confirm every word, verified seed or not, with one exception. The review becomes optional only when all three
checks agree:

- the BIP39 checksum passes;
- the fingerprint written on the page matches the words;
- the WCC written on the page matches the same seed.

The result screen then offers "Load seed" (selected) and "Check words". The
review is still recommended. Changing any word removes the exception. For a
12-word seed: 13 clicks (the result, then 12 words), or 1 click when the review
is optional.

The review shows one word per screen: its image, as large as the screen
allows, and the readings proposed. The most likely one is selected, so that
one click confirms it and shows the next word. "Other word" gives the other
readings, then the keyboard. The left key goes back one word. The order of the
words:

1. the words the WCC points at (with the word it suggests first, when the
   reader had it among its readings);
2. the words the reader is unsure of (marked "Unsure");
3. the other words, in the order of the seed.

### After the review

- When the seed was not verified (no fingerprint, a fingerprint that does not
  match, or a word of a verified seed changed by you), a screen shows the
  fingerprint of the words. Write it on its own line, on the same page: the next scan of that page can
  then be verified. If a fingerprint was read and does not match, the screen
  quotes it, and you must compare every word with the paper.
- When you confirmed every word and no WCC was read, the WCC screen is offered
  once. This happens when the page has no code, or when a line that may hold
  one could not be read. The screen then
  warns: "Your backup already has a code? Haller could not read it. Check it
  and your words." It is never offered after "Load seed" (review skipped), nor
  when a code was read, matching or not: a code that does not match is a sign
  that something was misread, maybe a word.
- The seed then goes to the standard flow (fingerprint, passphrase).

The WCC is shown on request only, never on an export screen nor in a QR code.
Nothing is written to disk: the still and the readings only live in memory
and are dropped with the views.

### Calculating the last word from scanned words

Tools → "Calc 12th/24th word" computes the last word of a seed (its BIP39
checksum word) from the first 11 or 23 words. When "Handwritten seeds" is
enabled and the wordlist is English, it asks how you enter those words:

- "Type the words": the keyboard, as in upstream SeedSigner.
- "Scan written words": point the camera at the page with the first 11 or
  23 words. The last line may be blank, or missing. A last word already
  written there is ignored.

Nothing can check these words: a seed without its last word has no BIP39
checksum, no fingerprint and no WCC. You therefore check every word, one at
a time, in the order written: the word as read with its crop from the page,
the other likely readings, and the keyboard. There is no result screen and
no way to skip a word. Once every word is confirmed or typed, you choose
the entropy of the last word (coin flips, a word, or zeros), as after the
keyboard. "Back" on the first word scans again.

The engine reads such a page with `haller.read(photo, words=11)` (or 23):
see [C library](#c-library).


## Trying it on a development machine

The [headless emulator](emulator.md) runs the whole device on a development
machine: screens, keys, and an image in front of the camera.
`tools/read_image.py IMAGE...` prints the result of the engine for each image.
To call the engine from Python (Python 3.10 or later, a C compiler and
`make`):

```bash
pip install -r requirements.txt && pip install -e .
make -C src/seedsigner/helpers/haller/native
```

then read an image (upright, full resolution) with the engine:

```python
from PIL import Image
from seedsigner.helpers import haller

def show(p):                                      # a haller.Progress
    print(f"{p.fraction:.0%}", p.stage.name)

reading = haller.read(Image.open("page.jpg"), on_progress=show)
print(reading.status.name, reading.caveat, reading.checksum_valid)
print(" ".join(reading.words), sorted(reading.doubtful))
print(reading.fingerprint.name, reading.fingerprint_text,
      reading.check_code.name, reading.check_code_text)
print(reading.choices(0))                         # readings of the first word
reading = reading.confirm(0, reading.words[0])    # a new Reading
```

`reading.status` is `VERIFIED` (the fingerprint written on the page matches
the words), `HIGH`, `MEDIUM` or `LOW` (see
[Trust in a reading](#trust-in-a-reading)), or `NOT_FOUND` when no card or
list of 12 to 24 words is found. `reading.failure` then says why (`NO_WORDS`,
`WORDS_CUT_OFF`, `CARD_CUT_OFF`, `TOO_SMALL`, `WRONG_COUNT` with
`found_count`). An image without a seed is not an error: `haller.read` raises
`HallerError` only for a technical error (argument, memory, weights).
`checksum_valid` describes the BIP39 checksum of the words proposed, not
whether they are right. Use images of test seeds only (for example the BIP39
test vectors written by hand), never a real seed.

The screens of the feature are rendered by the screenshot generator, as in the
CI (`python setup.py compile_catalog` first, see `tests/README.md`):
`python -m pytest tests/screenshot_generator/generator.py` writes them to
`seedsigner-screenshots/<language>/handwritten_seed_views/`.


## How it works

This section is for developers. Terms used below:

- **Tuning pages**: simulated pages used to set the thresholds, kept apart
  from every test set.
- **Test sets**: simulated pages and real photos of test seeds, read only to
  measure (described in [Haller-1 (history)](#haller-1-history)).
- **Regression set**: `tests/handwriting_regression/`, one synthetic page
  per fix of the reading code.
- **Free reading** of a line: its most likely string of letters, digits and
  spaces, decoded without the BIP39 dictionary.
- **Reading code**: the C code around the two networks: layout of the page,
  order of the words, search of the seed, checks.

The engine has three parts:

- `seedsigner.helpers.haller` (`src/seedsigner/helpers/haller/`), the
  public module: `read`, `preload`, `settle`, `check_code`, `fingerprint_of`
  and the types of the result (`Reading`, `Progress`, `Document`, `Status`,
  `Failure`, `Caveat`,
  `LineState`, `Stage`, `HallerError`). `_native.py` holds the private
  `ctypes` bindings of the C library. `bench.py` is internal, for the test
  sets and the tests; the views and the screens never import it.
- `libhaller.so`, built from `src/seedsigner/helpers/haller/native/`: the
  whole reading, in C. Its public header, `haller.h`, is the contract between
  the library and its host. See [C library](#c-library).
- The weights, one blob: `src/seedsigner/resources/haller/haller-2.bin`. See
  [The Haller-2 model](#the-haller-2-model).

`haller.read(photo, on_progress)` converts the image to gray, reads it with
the C library in a memory block provided by Python, and returns an immutable
`Reading`. Its fields:

- `status`, and `confidence` (the same level without the check of the
  fingerprint);
- `failure` and `found_count`, when no seed is found;
- `caveat`: what limits the confidence (a fingerprint that does not match, the
  card at the edge of the image, two possible orders, numbers that disagree, a
  word read where the reader sees no BIP39 word, no fingerprint);
- `checksum_valid`, `words`, `doubtful`, `confirmed`, and `images` (the image
  of each word, in memory only);
- `fingerprint` and `fingerprint_text`, `check_code` and `check_code_text`.
  `fingerprint_text` is the line as read: on a match it can differ by a digit
  from the fingerprint of the seed, which `fingerprint_of(words)` gives (see
  [Check of the fingerprint](#check-of-the-fingerprint));
- `suggestions`: the words the WCC read would correct;
- `review_optional` and `review_order`.

`Reading.choices(k)` gives the readings of word `k` compatible with the
other confirmed words. `Reading.confirm(k, word)` returns a new `Reading`,
computed from the candidates kept (30 per word) without reading the image
again. A confirmation never makes a reading `VERIFIED`. A verified reading
keeps that status while every confirmed word is the word of the verified
seed. The `repr()` of a `Reading` shows no word.

There is no letter segmentation: the network reads the whole word, and the
dictionary decoding only returns BIP39 words. The checksum then rules out
most wrong combinations. A word is certain only when its probability, given
the image and the checksum, is at least 0.95 (`min_confident_word`).

The thresholds named below are fields of `hw_settings`, set in
`native/hw_settings_default.c`, each with its reason.

### Calibration

The word scores of the decoder are divided by a temperature (`temperature`)
to serve as log-likelihoods. The temperature is 2.2 for Haller-2, chosen on
the tuning pages only. The method was set with Haller-1: take the lowest
temperature at which no wrong seed is reported as valid.

The probability of a valid seed is its reading probability divided by the
total probability of all valid seeds. That total covers the seeds the beam
search kept, plus an estimate for the combinations it dropped (1 in 16 of
them passes a 12-word checksum by chance). At most 8 readings of probability
at least 0.001 are kept per word (`max_readings`, `min_alternative`), and at
most 512 combinations are followed (`beam_width`). The probability of a word
is the sum over the valid seeds that contain it. This is the percentage shown
next to each proposed word in the review.

Measured with Haller-1, on 1,605 real and simulated test images (expected
calibration error 0.005; 0.020 on cursive):

| Probability shown | Share of words right |
|---|---|
| 15% | 8% |
| 45% | 52% |
| 75% | 82% |
| 86% | 89% |

The temperature of Haller-1 was set on 640 simulated pages kept apart from the
test sets (EMNIST test capitals and two lowercase fonts never used
elsewhere); at 1.3 and 1.8, two wrong seeds passed. One temperature fits all
writings only approximately: for Haller-1, capitals alone would take 2.6,
cards and cursive about 1.7.

While the seed is not valid, at most 8 words, least probable first, are read
again on other crops (`max_rereads`), and both readings of each are combined.

A seed is not reported as valid below a probability of 0.5
(`min_seed_probability`). A seed can be invalid, or valid but improbable
(probability below 0.1, `min_plausible_seed`). Then a misread word can have a
high probability of its own while the other words pass the checksum by
chance, so every word is marked uncertain. The same applies when text is left
out of the crops of a list (a missed line, two columns read as one): the
number of words is then uncertain too.

A list in two columns of equal length is read column by column, or row by
row when only that order gives a valid seed. A permutation of a seed passes
the checksum once in 16 for 12 words (once in 256 for 24), with every word
read with high probability. So when both orders give a plausible seed, the
order written is unknown. Every word is then marked uncertain, and the status
line asks you to check the order of the words against the paper.

Line numbers, when written, tell the order. The reader reads them on the
number cut off the line. When a number is written against its word ("7)WORD"),
it is read on the crop of the word itself, whose network outputs are already
computed. The probability of each number, 1 to the number of words, is that
of the digits read being exactly its digits, letters, punctuation and spaces
aside: a "10" read as "1o" gives no probable number. A number read with a
probability of at least 0.9 (`number_probability`) votes for the orders in
which its word has that position. The first and last words do not vote: they
have the same position in both orders. An order with at least three votes
(`min_number_votes`), the other having none, is the order written: its
reading is kept, even if it does not pass the checksum, and the words are not
marked for the order. Otherwise nothing changes.

Measured with Haller-1, on 317 simulated two-column lists kept apart for this
setting (row by row or column by column, numbers "1.", "1)" or "1", written
apart or against the word): the order was told on 218, never wrongly. On the
40 test lists written row by row with numbers, all uncertain before, 29
became valid and exact.

### Word detector

The word detector finds the words with no rule about the kind of document: a
SeedSigner card, another card, a list on any paper. It is a small fully
convolutional network (U-Net, 16-bit integer arithmetic, like the reader) on
the image reduced to 288 × 384 pixels. Its 11 output maps, at half that
resolution, are named by the manifest of the weights (`detector_channels`):

- handwritten word, line number, card;
- fingerprint line, WCC line, other text, crossed-out word;
- height of the word boxes;
- card core (the inner area of a card, used to separate cards that touch);
- link from a number to its word;
- cut (where the frame of the image cuts a document).

It puts no box on printed text. The search of the words (`hw_search.c`,
`hw_layout.c`, `hw_numbers.c`, `hw_find.c`, `hw_words.c`):

1. When the document covers less than half of the image (`zoom_share`; cards
   and lists far from the camera), the detector runs again on its region.
2. The word boxes are grouped into documents, one per card core found. A
   document with fewer than 3 words (`min_group_words`) is a blank card or
   noise. The words of a document are counted by its numbers when they are
   read. A document cut by the frame of the image comes after a whole one.
3. A word box whose detected pixels lie for more than half on a line map
   (fingerprint, WCC, other text; `cover_share`) is set aside.
4. The words are grouped into lines, columns and grids. Each word goes to the
   slot of its number. A word written off the line of its number goes to the
   nearest free slot, after correcting the vertical drift between words and
   their numbers (perspective, writing height). A word box that spans two
   numbered lines is shared between them.
5. The direction of reading comes from the numbers (written before or after
   the words); otherwise the words are read both ways.
6. The order of the words comes from the numbers read when they tell it,
   otherwise from the columns and rows. When both orders of two columns pass
   the checksum, no word is certain.
7. A card is cut by the frame when its area reaches a real edge of the image
   beyond its text, and a word or number of the card is seen beyond the text
   on that side. Otherwise the card is whole when the number of its last slot
   reads as the number of words. For a seed shorter than the longest one,
   the end of the photo inside a larger picture counts as the frame: when
   two or more line numbers beyond the text have their word slot hidden
   (the slot leaves the photo or ends in one flat gray), the reading is
   incomplete (uncertain); when one and the same flat gray follows the text
   on at least half of the rows, the card is cut after the text (low
   trust); when it comes just before the text, the first number read must
   be 1. An empty slot on visible paper is never one flat gray (camera
   noise), so a 12-word seed written on a 24-word card keeps its trust.

When the numbers read disagree with the layout of several cards in the
image, the words of every document are read again as one list. When the
first reading is neither verified nor valid, a second search is made without
the words that may be scribbled over (a share of dark pixels at least
`crossed_out` times the median). The better of the two readings is kept.
`Progress.attempt` and `Progress.attempt_kind` report these searches.

Haller reports a seed found by the detector as valid, at level `HIGH` at
most, only if two conditions hold:

- its probability is at least 0.9 (`min_detector_seed_probability`);
- no handwritten word detected with a score of at least 0.8 and a length of
  at least one text height is left out of the crops (`left_out_score`,
  `left_out_length`).

Otherwise every word is marked uncertain. A word whose free reading holds two
digits or more after its first letter is never certain (`digit_words`). These
guards were set on tuning pages and on real photos of test seeds kept for
development, never on the test sets.

### Fingerprint line

You can write the fingerprint of the master key above or below the words, or
anywhere else on the page, with or without a label such as "FP:", "xfp" or
"fingerprint". It is 8 hexadecimal digits: the first 4 bytes of the HASH160
of the BIP32 master public key, as shown by wallets and by SeedSigner.

The detector marks such a line on its fingerprint map. The search also tries
as the fingerprint:

- at most 3 lines outside the words, at least 2 text heights long
  (`fingerprint_max_lines`, `fingerprint_min_length`);
- the first or last row of a list, when it holds at most 3 pieces and the
  other words make a valid count (`max_extra_row_pieces`);
- the last piece of the first or last line of a column, written apart from its
  word (`tail_gap`).

Each line tried is read by the reader (`hw_read.c`):

- Its outputs are decoded by CTC, constrained to one of the prefixes ""
  (none), "fp", "xfp", "mfp" or "fingerprint", followed by exactly 8
  hexadecimal digits. The sum over every string of 8 digits is the likelihood
  of the line being a fingerprint.
- The line is a fingerprint when the log-ratio of that likelihood to the
  likelihood of its best BIP39 word, and to that of its free reading less 38
  (`other_text_penalty`), is at least 17 (`fingerprint_llr`).
- When no line passes, the one line whose ratio is at least 0
  (`loose_fingerprint_llr`) is set aside as a possible fingerprint. If it
  matches none of the seeds read, every word is uncertain and the level is
  `LOW`.

A line set aside as the fingerprint is not a word of the seed.

### Check of the fingerprint

The engine derives no key: its only cryptographic function is the SHA-256 of
the BIP39 checksum. The host computes the fingerprint of a candidate seed, through the function given to `haller_set_fingerprint`
(`hw_verify.c`). The Python module computes it with embit
(`haller.fingerprint_of`): PBKDF2-HMAC-SHA512 with 2,048 rounds on the words
alone, no passphrase, master key, HASH160 of the master public key, first 4
bytes. A failure of the host makes the reading fail (`HallerError`), never a
match.

The line is read again as 8 digits, and as 7 or 9 digits with a prior of
0.05 each (`shifts`, `shift_prior`: a digit missed or one too many). This is
done on the line as cut, then trimmed by 2% of its height at the top, then at
the bottom (`fingerprint_trim`). The probability of a fingerprint is the mean
of the three. It is compared with the fingerprints of the most probable valid
seeds of the reading, in order of probability: at most 3 seeds per image
(`fingerprint_candidates`), both searches included, 2 of them from the first
search (`first_search_checks`).

- A candidate matches if the probability of its fingerprint given the line,
  among all strings of 8 hexadecimal digits, is at least 7e-4
  (`min_match_probability`). These probabilities sum to 1, so at most 1,428
  strings reach it. The fingerprint of a wrong seed, uniform over 2^32
  values, then matches by chance with a probability of at most
  1 / (7e-4 × 2^32) = 3.3e-7 per seed compared, and at most 1e-6 per image,
  whatever the calibration of the reader.
- The first candidate that matches is the seed written: the reading is
  `VERIFIED`, every word certain, even when the reading hesitated (order of
  the columns, words that look alike, truncated words, a list taken for a
  card). The screen says "Verified" and shows the fingerprint computed.
- When none matches, the seed is never called wrong: a word or a digit may
  be misread. The words read are kept, and you must check every one of them.
  The screen says that the fingerprint read does not match these words, and
  the level is `LOW` (caveat `FINGERPRINT_MISMATCH`).

### Word Check Code

The Word Check Code (WCC; experimental, not part of BIP39) is six capitals in
two groups of three, computed from the words
([specification](https://hallerseed.org/spec.html)). You write it on its own
line, anywhere on the page. Haller tries, in this order, until the code of
the seed matches on one of them:

1. the lines the detector marks on its WCC map, anywhere on the page;
2. for a seed verified by its fingerprint, the other lines left out of the
   words, then the lines read as a code or nearly so, widened along their
   length;
3. the lines at 1 and 1.4 line pitches below the last word
   (`code_line_steps`).

At most 12 lines are compared with the seed (`code_max_compared`): the code
of a wrong seed has as many chances to match. A line is read as a code when
its likelihood as a code exceeds by 10 (`code_llr`) those of its best BIP39
word, of a fingerprint, and of its free reading less 25. The code matches a
seed when its probability given the line, among the 2^24 codes, is at least
0.5 (`code_match_probability`): at most one code can match. A code that
matches another seed than the one proposed points at the words it would
correct (`Reading.suggestions`), reviewed first.

### Trust in a reading

Rule: a seed is **verified**, the only state in which it is announced as
right, when and only when the fingerprint written on the page is read and
matches its words. Without a fingerprint, or when it does not match, the
screens never say "valid", "sure" or "verified", even when every word has a
probability of 1. The checksum and the networks can agree on a wrong seed (a
truncated word read as another BIP39 word, for instance).

The level is computed in C when the reading ends and after each
confirmation (`finish` in `native/haller.c`).

| Level | When | Share of seeds read exactly (bound set with Haller-1, not yet measured on Haller-2) |
|---|---|---|
| `VERIFIED` | the fingerprint matches; a word confirmed by you that differs from the verified seed removes this level | all |
| `HIGH` | not verified, and the checksum analysis leaves no word uncertain | at least 90% |
| `MEDIUM` | not verified, the seed is valid with words to check, and its probability is at least 0.5 (`min_medium_seed_probability`) | at least 40% |
| `LOW` | anything else: improbable or invalid seed, a fingerprint read that matches none of the seeds read, the card at the edge of the image, two possible orders, numbers that disagree with every order, or a word read where the reader sees no BIP39 word (`word_fit_low`) | no claim |

The caveat reported is the first that applies, in this order:
`FINGERPRINT_MISMATCH`, `CARD_AT_EDGE`, `AMBIGUOUS_ORDER`,
`NUMBERS_DISAGREE`, `UNKNOWN_WORD`, `NO_FINGERPRINT`. A verified reading has
none. The level does not change the reading itself.

The lower bounds (`trust_rates`) were chosen with Haller-1, on tuning pages
only (usual pages, tight columns and lists with a fingerprint, 2,757 pages).
With the Haller-1 detector, the 95% Wilson lower bound of the measured share
was 97.6% for `HIGH` (845 of 858 seeds right) and 66.7% for `MEDIUM` (302 of
426). The bounds were kept at 90% and 40%: a bound of 60% for `MEDIUM` would
have been too optimistic on the pages built to provoke wrong readings (79 of
194). On every Haller-1 test set, the measured share was at or above the
bound. These shares have not been measured yet on Haller-2: see the model
card of the release ([Accuracy](#accuracy)).

The review may be skipped (`review_optional`) only when the checksum passes,
the seed is verified, and the WCC read matches the same seed.

The fingerprint is not secret, but it is kept in the reading object and
dropped with it, like the words.

### Progress and screen

`haller.read(photo, on_progress)` calls `on_progress(Progress)` from the
reading, for display only: at most every 0.1 s for the bar, and on each
change of stage or word. `Progress` gives:

- the `fraction` (0 to 1, never decreasing);
- the `stage` (`LOAD`, `FIND`, `CLOSER`, `LINES`, `NUMBERS`, `ORDER`, `WORDS`,
  `REREAD`, `FINGERPRINT`, `CODE`);
- the `attempt`, and the `document` tried (kind, number of words, outline on
  the image);
- the word just read, with its first reading and its outline.

Each step of the reading is weighted by its expected duration on a Pi Zero
(`*_cost` settings) and moves the fraction by its share of the work expected
to remain. The bar moves steadily when the estimates are right, and never
goes back nor stops long when they are not.

The still is taken through `Camera`, with two optional arguments added for
this feature. Their defaults keep the behavior of the other callers:

- `start_single_frame_mode(framerate=...)`: the 2592 × 1944 sensor mode runs
  at up to 15 frames per second, and the framerate caps the exposure time. At
  the default 24, the exposure is limited to 1/24 s, which darkens the still
  in dim light (measured on a Pi Zero: 41 ms instead of 63 ms in the same
  scene).
- `capture_frame(expand=True)`: rotating a landscape frame to portrait without
  expansion keeps a 2592 × 1944 canvas and drops a quarter of the image (the
  top and bottom of the page).

Two methods split `capture_frame()`, which keeps its behavior:
`capture_jpeg()` takes the still and returns the JPEG data of the camera, and
`decode_frame(jpeg, expand, grayscale)` decodes and rotates it. The scan screen
only takes the JPEG (0.6 s on a Pi Zero). The still is decoded in the reading
thread, under the progress bar, as luminance only: 0.5 s instead of 1.9 s
for a color decoding, rotation and conversion to gray, and 5 MB of memory
instead of 15 MB.

The reading screen is redrawn at most every 0.7 s (0.35 s when the word
outlined changes), and at least every second, with images prepared by the
reading thread. A redraw costs about 11 ms of processor time on a Pi Zero; the
transfer to the display takes 37 ms, during which the reading goes on.


## C library

The whole reading is in C, in `src/seedsigner/helpers/haller/native/`, built
into `libhaller.so` and loaded by `_native.py` with `ctypes`. There is no
Python fallback.

| File | Role |
|---|---|
| `haller.h`, `haller.c` | public API and entry point: model on the weights blob, context on the memory of the caller, `haller_read`, `haller_read_words`, `haller_confirm`, `haller_choices`, `haller_word_image`, `haller_check_code`; trust level, caveat and review order (`finish`) |
| `handwriting.c` | integer networks (reader and detector), log-softmax, dictionary decoding, connected components, CTC lattice of a fingerprint line, beam over the seeds and BIP39 checksum, resampling |
| `harness.c` | numeric and geometric functions of the reading code: crops and homography, ink columns, line numbers, analysis of the seeds, grouping of the boxes into lines and columns, links of the numbers, WCC (encoding and decoding) |
| `hw_read.c` | outputs of the networks on a crop, kept once per crop for an image; reading of a line as a fingerprint or a WCC |
| `hw_search.c` | boxes of the detector maps, detection of the document, detection again on its region |
| `hw_layout.c` | lines, columns and grids of the boxes |
| `hw_numbers.c` | line numbers: slots anchored on the numbers, reading orders, reading of a number |
| `hw_find.c` | lines tried as the fingerprint or the WCC |
| `hw_words.c` | search of the words: documents, layout, fingerprint and code lines, numbers read |
| `hw_reading.c` | reading of the words of a layout and analysis of the seed |
| `hw_verify.c` | reading of the fingerprint line and its check against the most probable valid seeds, within the budget of the image |
| `hw_seed.c` | guards of a valid seed, WCC lines and their check, trust, the searches of an image |
| `hw_bip39.c` | the English BIP39 word list, as a static table |
| `hw_settings_default.c` | every threshold of the reading, with its reason |
| `hw_math.c`, `hw_exp.c`, `hw_log.c`, `hw_hypot.c`, `hw_atan2.c`, `hw_sin.c`, `hw_cos.c` | mathematical functions with the same bits on every machine (CORE-MATH, musl, fdlibm, ARM optimized routines) |

`haller_read_words` reads the first 11, 14, 17, 20 or 23 words of a seed
whose last word is not written yet. It runs the same search and reading of
the words as `haller_read`, and leaves out what needs the whole seed: the
BIP39 checksum (the beam over the seeds counts every combination as valid),
the fingerprint and the WCC. A layout of n or n + 1 words is accepted; word
n + 1, when written, is left out. Its result is never verified and its
checksum is never valid. Every branch of this mode depends on it: the
readings of whole seeds are the same bit for bit (frozen reference of
`tests/haller_internal/test_regression.py`).

`native/tools/haller_tools.c` (settings of a context, analysis behind a result,
outputs of the networks for the reference vectors) is built only into
`libhaller_tools.so`, for the test sets and the tests, and is never shipped.
`fuzz/fuzz.c` holds the fuzzing targets.

The library allocates nothing and does not use the CPython API. The host
provides:

- the weights blob, aligned on 16 bytes and read in place
  (`haller_model_open`), and a block of `haller_model_memory_size()` bytes
  for the model;
- a block of `haller_memory_size(width, height)` bytes for the context of a
  reading, and optionally a smaller one of `haller_review_memory_size()`
  bytes (about 0.5 MB) for `haller_confirm` and `haller_choices`;
- the fingerprint function (`haller_set_fingerprint`), called at most 3
  times per image.

The Python module checks the SHA-256 of the blob against
`resources/haller/haller-weights.json` before opening it. It keeps one block
for the readings, grown to the largest image read, and runs the corrections
in the small separate block. It wipes the block (`haller_wipe`) after each
reading and each correction, so that no word stays in it. `haller_wipe`
clears what the reading wrote, not the whole block: each part of the block
(the cache of the outputs of the networks, the work of one call, the copy of
the image and its objects) records the highest end of what it handed out,
and the wipe clears up to it. `tests/haller_internal/test_wipe.py` paints the
block, reads, wipes, and finds only the paint and zeros. After a reading,
the wipe runs in a thread of the lowest priority while the result is shown,
off the time of the reading. The next reading, a correction and
`haller.settle()` wait for it. The views call `haller.settle()` on the first
screen after a reading, so that the memory is clear before the flow is left.

The library is C99, compiled with `-ffp-contract=off`. Its mathematical
functions are its own (`hw_math.h`), so that results do not depend on the C
library: of it, only `ceil` (exact everywhere) is called
(`tests/haller_internal/test_no_libm.py` checks it).
Results are bit-identical on x86 and ARMv6 (Pi Zero). On the RISC-V cores of
the ESP32-P4, the vector code is written to give the same bits; up to release
0.8.7-haller.1 it could read a stale value (see
[ESP32-P4](haller_build_recipes.md#4-esp32-p4)).
On ARMv6 the networks use the `SMLAD` instruction, on x86 SSE2
(AVX2 with `CFLAGS_ARCH=-mavx2`); `-DHW_GENERIC` selects portable C. All
give the same bits.

```bash
# development machine
make -C src/seedsigner/helpers/haller/native
# on a Pi Zero running Raspberry Pi OS
make -C src/seedsigner/helpers/haller/native CFLAGS_ARCH="-mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard"
# tools library for the tests and the test sets (never shipped)
make -C src/seedsigner/helpers/haller/native tools
```

The Makefile also builds variants of the tools library with other sizes of
the parts of the memory of a reading (`make variant`), and the fuzzing
targets under AddressSanitizer and UBSan (`make fuzz-gcc`, or `make fuzz`
with clang and libFuzzer).

The built libraries are ignored by git. The device has no compiler, so the
library is built either into a SeedSigner OS image or on a Pi installed by
hand:

- The [Haller fork of SeedSigner OS](https://github.com/haller-project/seedsigner-os)
  (branch `haller-2`) builds the library for each board when the image is
  built (Buildroot package `seedsigner-handwriting`). The Buildroot toolchain
  wrapper adds the CPU flags of the board (pi0:
  `-mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard`); the other flags are those
  of the Makefile. The official SeedSigner OS images do not include Haller.
- On a Pi installed by hand
  ([Raspberry Pi OS build instructions](raspberry_pi_os_build_instructions.md)),
  build the library on the Pi with the second command above, or cross build
  it on an x86-64 host into the same file, bit for bit.

Dependencies: no new Python dependency. Pillow and embit already ship with
SeedSigner OS. The engine and its tests need no numpy: `bench.py` imports it
only to pack the weights from `.npz` files (optional extra `tools`,
`pip install -e ".[tools]"`).

Build recipes for a development machine, the Pi Zero, SeedSigner OS and the
ESP32-P4, and the rebuild of the weights blob:
[haller_build_recipes.md](haller_build_recipes.md).

### Reference vectors

Each set of weights comes with reference vectors, written by the training
code of the Haller repository and kept in `tests/haller_vectors/`:

- `haller-2-reader-vectors.json`, written by `haller.vectors`: 124 ink
  strips, all synthetic (40 in capitals, 40 mixed-case, 40 cursive, 2 empty
  and 2 of noise of the maximum width). Each comes with the SHA-256 of the
  logits of the reader, the SHA-256 of the scores of the 2,048 BIP39 words,
  and the 5 best words.
- `haller-2-detector-vectors.json`, written by `haller.detector_export`: two
  synthetic images (a page of strokes, a card with printed lines) and the
  SHA-256 of the 11 output maps of the detector.

Each file names the `.npz` weights it was written from and their SHA-256.
`tests/haller_internal/test_vectors.py` checks that these are the sources of
the blob listed in `haller-weights.json`. It then reads every strip and image
through the tools library (`haller_tools_reader_logits`,
`haller_tools_detector_maps`) and compares the SHA-256 of the logits and of
the maps, bit for bit.

Bit-identical results across platforms rely on integer arithmetic in the
networks, on IEEE arithmetic without contraction (`-ffp-contract=off`)
elsewhere, on the mathematical functions of the library, and on a constant
table for the log-add of the decoder: computed with the `log1pf` and `expf` of
glibc, 12 of the 1,025 values of this table differ in the last bit between
x86-64 and armhf.

The Haller repository also checks, when it writes the vectors, that the
quantized model reads them like the float model it comes from (PyTorch): see
its README for the tolerance.

The vectors must be written again for every new set of weights, and for any
change of the networks in `handwriting.c` that alters their output. None is
expected: a change that keeps the results must keep the vectors.

```bash
# in the Haller repository; EVAL.npz, SHARD.npz and CURSIVE_VAL.npz are
# strip sets of that repository (see its README)
python -m haller.vectors READER.npz --strips capitals=EVAL.npz \
    --strips mixed=SHARD.npz --strips cursive=CURSIVE_VAL.npz \
    --float MODEL_FLOAT.npz
```

then copy the file written next to the weights into `tests/haller_vectors/`.

### Tests

- `tests/test_haller_api.py`: the public API as a view uses it (reading of
  drawn pages without and with a fingerprint line, progress, review of a word,
  correction, image without words, fingerprint of the host, failing host),
  and that the views and screens use the public API only.
- `tests/haller_internal/`, through the tools library (built when missing):
  - `test_regression.py`: the pages of the regression set
    (`tests/handwriting_regression/`, one synthetic page per fix of the
    reading code and per safety trap, see the `README.md` there) with their
    expected reading. It also checks the frozen reference of every reading in
    `haller_reference.json`: SHA-256 of the raw result, of the word images, of
    the choices of every position, and of a confirmation and a correction. A
    change of a reading must be intended, and the reference written again
    (`HALLER_REFERENCE_WRITE=1`).
  - `test_memory.py`: variants of the tools library with a smaller cache (no
    reading changes) and with the memory of the ESP32-P4 board.
  - `test_vectors.py`: the reference vectors of the networks.
  - `test_fuzz.py`: the fuzzing targets of `native/fuzz/fuzz.c` under
    AddressSanitizer and UBSan (gcc), and with libFuzzer when clang provides
    it.
  - `test_bench.py`: the internal module `bench.py`.
- `tests/test_flows_handwriting*.py`: the views and their flows, on a stub
  reading (`tests/handwriting_stub.py`) built without the engine.

The CI workflow (`.github/workflows/tests.yml`) builds `libhaller.so` and
`libhaller_tools.so`, then runs the whole test suite and the screenshot
generator.


## Accuracy

The accuracy of the weights of this repository (`haller-2.1`) is given by the
model card and the evaluation report of the
[Haller-2.1 release](https://github.com/haller-project/haller/releases/tag/haller-2.1)
of the Haller repository, with the test sets it is measured on. No figure of
the history below applies to Haller-2 or Haller-2.1.

### Haller-1 (history)

<details>
<summary>Measurements of Haller-1, the previous version (kept as a record)</summary>

Haller-1 had two word networks and a fingerprint network; its reading code
was written in Python around the C networks.

The test sets named in the tables:

- **Real photos, development half and test half**: real photos of
  handwritten test seeds, split in two halves. Rules and thresholds were set
  on the development half only; the test half was only read to measure.
- **Seed cards of an evaluation set**: blank seed cards of other makers,
  photographed, with simulated writing; never used in training.
- **Usual simulated pages**: simulated cards and lists, usual framing.
- **Badly framed**: simulated pages cut by the frame, too close, too far,
  turned, in perspective, under objects or shadows.
- **Pages built to provoke wrong readings**: look-alike words, word order
  traps, extra lines and documents.
- **Supports kept apart**: simulated writing on photos of blank writing
  supports (papers, notebooks, cards) never used in training.
- **Several columns, tight columns**: lists in three or more columns, and
  two columns close to each other.
- **With a fingerprint line**: the same kinds of pages, with the fingerprint
  written above or below the words.
- **Previous engine (rules on the page)**: the engine before the word
  detector: the layout found by rules on the page, the detector used only
  when they found no valid seed.

Haller-1 as shipped (word detector alone, fingerprint check, trust levels),
measured on 2026-11-21 against the previous engine. Each cell: seeds verified
by their fingerprint (of which wrong) / seeds exact (every word right,
whatever the trust level) / words read correctly.

| Test set | Previous engine | Detector alone |
|---|---|---|
| Real photos, development half (38) | 0 (0) / 20 / 361 | 0 (0) / 23 / 443 |
| Real photos, test half (38) | 0 (0) / 24 / 389 | 0 (0) / 24 / 380 |
| Seed cards of an evaluation set (70) | 0 (0) / 0 / 7 | 0 (0) / 10 / 238 |
| Usual simulated pages (1,560) | 0 (0) / 1,340 / 20,519 | 0 (0) / 1,374 / 20,494 |
| Badly framed (1,167) | 0 (0) / 616 / 11,534 | 0 (0) / 710 / 12,906 |
| Built to provoke wrong readings (845) | 0 (0) / 509 / 8,542 | 0 (0) / 551 / 8,579 |
| Supports kept apart (900) | 0 (0) / 148 / 4,104 | 0 (0) / 267 / 6,363 |
| Several columns (240) | 0 (0) / 1 / 63 | 0 (0) / 31 / 769 |
| Tight columns (200) | 0 (0) / 28 / 578 | 0 (0) / 60 / 1,499 |
| Lists with a fingerprint line (1,200) | 207 (0) / 700 / 11,545 | 228 (0) / 802 / 12,741 |
| Built to provoke wrong readings, with a fingerprint line (838) | 307 (0) / 384 / 6,106 | 320 (0) / 434 / 6,349 |

**0 wrong seeds verified in 548 fingerprint checks** on the test sets (173
more on the tuning pages, none wrong). Losses of more than 1% of exact seeds
in a category: SeedSigner cards among the pages built to provoke wrong
readings, with a fingerprint line (55 to 50) and without (48 to 47); real
lowercase photos of the development half (5 to 4); one real card of another
model and one mixed writing of the test half (1 to 0 each).

The rest of this section records earlier stages. The test sets grew between
stages, so the counts differ slightly from one table to the next.

On 835 images (800 simulated cards and lists with varied hands, paper,
lighting and framing; 35 real photos), the engine read 86% of the seeds
exactly and reported 83% as valid and exact, with no wrong seed reported as
valid. On 460 other simulated pages, generated independently: 88% exact,
85% valid and exact, no wrong seed reported as valid. Of the real photos,
17 of 18 cards and the 6 sharp lists were read exactly and reported as valid;
the 11 blurry ones were never reported as valid.

These pages were written in capitals. Lowercase and cursive writing were read
less well:

| Writing | Images | Valid and exact | Exact | Wrong but valid | Words right |
|---|---|---|---|---|---|
| Capitals (images above) | 1,295 | 1,083 | 1,121 | 0 | 87% |
| Neat cursive (simulated) | 301 | 95 | 147 | 0 | 70% |
| Real photos, lowercase and cursive | 4 | 0 | 2 | 0 | 41 of 48 |

The simulated cursive pages are written in 13 handwriting fonts (10
Playwrite school scripts, League Script, Meddon, Fleur De Leah) never used
in training. Most cursive seeds were read exactly but reported with words to
check. The usual confusions: joined letters (`nn`/`r`, `ak`/`ar`) and a
cursive `j` read as `s`. A fast, sloppy cursive was read worst (8 to 9 of 12
words on real photos). In every case the uncertain words were marked, and a
seed read with low confidence had all its words marked.

Most failures were lists cut by the frame. When the ink of a list reaches the
edge of the image, the screen asks you to move the camera back (36 of 39 such
images in the measurement above); otherwise, to scan again. A card with a
word line out of the image is refused the same way ("Card cut off").

Framing was measured on 735 other simulated pages (capitals and neat cursive;
cards and lists cut by the frame, close, far, at an angle, turned, upside
down, among other cards, under objects and shadows, under uneven light), 35
per kind of defect and support. A card fitting step was added then: it
aligns a card found only in part on its printed lines. Seeds valid and exact
on cards, before and after this step (in brackets: seeds read with words
moved to the wrong slot):

| Defect | Before | After |
|---|---|---|
| Cut at the top | 8 (4) | 15 (3) |
| Cut on a side | 11 (2) | 14 (0) |
| Close | 18 | 22 |
| Turned up to 30 degrees | 13 | 29 |
| Upside down | 0 | 21 |
| At an angle | 15 | 16 |
| Under objects | 16 (7) | 17 (4) |
| Among other cards | 21 | 23 |
| Far from the camera (read exactly, never reported as valid) | 0 | 16 |

Lists turned up to 30 degrees: 11 to 27. No wrong seed was reported as valid
on cards (one before); the one wrong valid list (cut at the bottom) was
unchanged. A whole printed sheet of cards and an upside down list were not
read. A card found whole took the same path as before; the fitting step only
ran on a card found in part or at the edge of the image (5 to 6 s more for
the search on a Pi Zero).

The word detector was then measured on the same images. Each cell: seeds
valid and exact / exact / wrong but reported as valid / words read
correctly:

| Images | Before | With the detector |
|---|---|---|
| 1,605 images of the measurement above | 1,195 / 1,291 / 0 / 83.9% | 1,231 / 1,370 / 0 / 90.9% |
| of which capitals (1,301) | 1,092 / 1,135 / 0 / 87.0% | 1,116 / 1,191 / 0 / 93.3% |
| of which neat cursive (301) | 103 / 155 / 0 / 70.6% | 115 / 178 / 0 / 80.8% |
| 1,167 badly framed pages (735 above and 432 others) | 420 / 520 / 2 / 50.5% | 460 / 615 / 2 / 62.7% |
| 20 real photos taken by the device | 11 / 17 / 0 / 95.4% | 11 / 17 / 0 / 95.8% |

The two wrong valid seeds of the badly framed pages were the same before and
after (a list cut at the bottom, a card in strong perspective). On 920 pages
built to provoke wrong valid seeds (see the test sets above), the detector added
none (24 before and after, on the same pages). Its guards were set on 1,331
other simulated pages, apart from all these.

The fingerprint line and its check were measured on simulated pages that
carry the fingerprint of their seed, written under or above the list, in
capitals or in the font of the page, sometimes after "FP", "xfp" or
"fingerprint". They were the 920 pages built to provoke wrong readings, with
the fingerprint line added (cards have none), and 600 ordinary lists (12 or
24 words, one or two columns): 1,357 with a fingerprint in all. Each cell:
seeds valid and exact / exact / wrong but reported as valid.

| Pages with a fingerprint | Before | Line left out | Checked, word networks | Checked, fingerprint network |
|---|---|---|---|---|
| All (1,357) | 13 / 67 / 7 | 455 / 582 / 18 | 425 / 596 / 7 | 559 / 603 / 7 |
| Ordinary lists, capitals (364) | 5 / 24 / 4 | 149 / 180 / 4 | 122 / 180 / 4 | 160 / 181 / 4 |
| Ordinary lists, lowercase (236) | 3 / 10 / 0 | 38 / 57 / 1 | 37 / 58 / 0 | 55 / 59 / 0 |
| Built to provoke wrong readings, capitals (441) | 4 / 22 / 3 | 217 / 264 / 7 | 208 / 270 / 3 | 262 / 273 / 3 |
| Built to provoke wrong readings, lowercase (316) | 1 / 11 / 0 | 51 / 81 / 6 | 58 / 88 / 0 | 82 / 90 / 0 |

Before, the extra line made most lists unreadable ("13 lines found"). With
the check by the fingerprint network (last column), 546 seeds were verified
by their fingerprint, all of them right. The wrong valid seeds left were all
on pages where the fingerprint line was not told apart (kept as a line,
merged with a word, or the list then had a valid number of lines): wherever a
fingerprint was left out and read, no wrong seed was reported as valid. A
right seed whose fingerprint was misread lost its certain words: 17 seeds
with the fingerprint network, 144 when the line was read by the two word
networks (fourth column). The matching seed was the chosen one in 91% of the
cases. On the images without a fingerprint (the 1,605 images above, the 920
pages built to provoke wrong readings, the 1,167 badly framed pages and the
real photos), nothing changed: no line was left out (the thresholds keep a
margin), and every reading was the same.

</details>

## Timings

The reading times of Haller-2 on a Raspberry Pi Zero and on the ESP32-P4 are
given by the model card of the
[Haller-2 release](https://github.com/haller-project/haller/releases/tag/haller-2).
The `haller-2.1` weights have the same networks, sizes and int16 format: only
the values of the reader weights changed, so the reading time is expected to
be the same. On the ESP32-P4 it was measured again: 5.24 s per page on average
over the 16 demonstration pages of the board (5.20 s with the Haller-2
weights), then 5.17 s with the engine of release 0.8.7-haller.2. On a
Raspberry Pi Zero it was not measured again.

### Haller-1 (history)

<details>
<summary>Reading times of Haller-1 (kept as a record)</summary>

Haller-1 ran its reading code in Python around the C networks. Measured on a
Raspberry Pi Zero with the C library, the application stopped, on stills
taken by the device (12 words), from the click to the result screen:

| Step | card | list, capitals | list, lowercase or cursive |
|---|---|---|---|
| still taken (JPEG) | 0.6 s | 0.6 s | 0.6 s |
| still decoded (gray, upright) | 0.6 s | 0.6 s | 0.6 s |
| card or list found | 0.6 s | 4.3 s | 4.3 s |
| card rectified | 1.6 s | | |
| words read, checksum | 2.0 s | 2.2 s | 2.5 to 4.8 s |
| display of the reading | 0.5 s | 0.6 s | 0.6 to 0.8 s |
| result screen | 0.2 s | 0.2 s | 0.2 s |
| **total** | **6.1 s** | **8.1 to 8.4 s** | **9.2 to 11.4 s** |

The calibrated analysis and the widening of the list crops added, on the same
stills: nothing on the card, 0.4 s on the lists in capitals, 0.5 to 1.9 s on
the lowercase and cursive lists (more readings of each word to combine).

With the detector alone (Pi Zero, 2026-11-21, application stopped, two runs
within 0.7 s of each other), on 9 images: test seeds scanned by the device,
and public sample images of handwritten word lists. Reading times: 1.7 to
11.0 s, median 5.9 s, against 2.1 to 23.2 s, median 4.6 s, for the engine
made of rules only. A card took 5.9 to 8.6 s (4.4 to 23.2 s before: the
detection on the region of the card adds a pass of the detector), a list 4.3
to 11.0 s; a list the rules refused was read in 4.3 s. The line numbers added
nothing measurable: they are read from network outputs already computed,
except for numbers cut off the line.

The word models of Haller-1 (1 s) were loaded while the camera preview ran;
the preview ran at 3.3 instead of 5 frames per second during that second.
The progress bar never stayed still for more than 0.9 s. The display of the
reading cost 3 to 5% of processor time.

A list with a fingerprint line cost 2 to 5 s more (measured on a Pi Zero with
the numpy and embit of the device, 2026-11-21):

- each line that may be a fingerprint was read by both word networks and
  decoded (0.2 to 0.35 s per network);
- the line left out was read again by the fingerprint network, loaded the
  first time (1 to 2 s), with the probability of each digit (0.3 to 0.5 s);
- the fingerprint of the chosen seed was computed (0.071 s: PBKDF2 0.062 s,
  master key 0.005 s, libsecp256k1 of embit);
- when it did not match, those of the other candidates (16 at most then:
  1.1 s, and 0.6 to 1.1 s to compare them with the line).

An image without a fingerprint line took the same time as before.

</details>

## The Haller-2 model

Haller-2 is the second version of the Haller word recognizer. It has two
networks:

- the **detector** finds the words, the line numbers, the cards, and the
  fingerprint and WCC lines ([Word detector](#word-detector));
- the **reader**, a single multitask network, reads the words, the line
  numbers, the fingerprint and the WCC. It replaces the two word networks and
  the fingerprint network of Haller-1. Its output has 38 classes: the CTC
  blank, 26 letters, 10 digits, and a space between two written tokens, so
  that a line number and its word can be read in one strip.

The detector and the reader are packed into one blob,
`src/seedsigner/resources/haller/haller-2.bin`, with the BIP39 prefix tree and
the channels and height factor of the detector. Its format, HWB1, is a table
of named arrays, each on a multiple of 16 bytes, read in place.
`resources/haller/haller-weights.json` names the Haller version
(`haller-2.1`: the Haller-2 detector and the Haller-2 reader fine-tuned on
rendered metal plates), the SHA-256 of the blob (checked when it is loaded), its release
page, and the SHA-256 of the `.npz` files of the training it was packed from:

| Weights | Role | SHA-256 |
|---|---|---|
| `haller-2.bin` | the blob read by the engine | `6e2a7f0e70fdaac5cdd4320dc10545e65afa1dd19acb7f5606beaf7ff3e7c161` |
| `haller-2-reader.npz` (source) | multitask reader (24/48/96 channels, 192 hidden units, 38 classes): words, line numbers, fingerprint, WCC | `1ad36b91d247bc4677e9a94ccbb87ebd0c811e114f1154a8aa87903106f5924d` |
| `haller-2-detector.npz` (source) | detector (twice the width of the Haller-1 detector, distilled from an ensemble of detectors): the 11 maps of [Word detector](#word-detector) (channels named by `detector_channels` in the manifest; height map scaled by `detector_height_factor`, 0.957) | `327a33b8a1323bc70648c75752c55de6ef664c163f90188332b25a37e868f01e` |

The blob is written from the weights of the training by:

```bash
python -m seedsigner.helpers.haller.bench pack DETECTOR.npz READER.npz MANIFEST.json OUT.bin
```

which enters its SHA-256 in a `haller-weights.json` written beside `OUT.bin`.
`MANIFEST.json` is the shipped `haller-weights.json` (channels and height
factor of the detector under `sources.detector`). `pack` prints the SHA-256 of
the sources and of the blob against those it lists
([recipe](haller_build_recipes.md#2-weights-blob-from-the-trained-weights)).

The reader was trained in three stages:

1. A base reader, trained from scratch on 2.4 million synthetic and public
   strips (about 8 passes, warmup-stable-decay schedule): multitask strips
   (numbered words, fingerprints with or without a prefix, words alone;
   handwriting fonts, NIST SD19 and composed fonts), GNHK words, cursive
   fonts and Emuru.
2. A fine-tuning of 2 passes over 1.2 million strips, 12% of them strips of
   the WCC, with a learning rate of 1e-4 and the batch normalization frozen,
   so that it also reads the WCC. The letters of the WCC strips were taken
   only from handwritten glyphs that the base reader recognizes.
3. Since `haller-2.1`: a second fine-tuning of the same kind (2 passes over
   1.2 million strips) in which 15% of the strips are words stamped into
   metal plates, cut from rendered photos of stamped seed plates. On web
   photos of real stamped plates, with each seed word cut at its known
   position, it reads 57.1% of the seed words instead of 48.1% (13 sources);
   reading whole plates end to end, as the device does, it finds and reads
   35.3% of the words instead of 28.9% (17 sources), and it read no whole
   metal seed exactly. On paper, the difference is not significant. The
   evaluation report of the release gives the losses (labels read as BIP39
   words, the one real plate written with 4-letter abbreviations).

The separate [Haller](https://github.com/haller-project/haller) repository
rebuilds the weights with its recipes (tag `haller-2.1`): synthetic words,
real handwritten words, rendered metal plates, training, then
quantization. No
photo sent by a user is used to train the weights.

The weights stay in this repository, since the device works offline. The
[Haller-2.1 release](https://github.com/haller-project/haller/releases/tag/haller-2.1)
of the Haller repository carries the two `.npz` files the blob is packed
from, with the model card, the recipe and the evaluation report.
`tools/fetch_weights.py` downloads them and checks their SHA-256
([recipe](haller_build_recipes.md#2-weights-blob-from-the-trained-weights)).

Haller is named after Neil M. Haller of Bellcore, author of RFC 1760, "The
S/KEY One-Time Password System" (1995). S/KEY, designed with Phil Karn and
John Walden on an idea by Leslie Lamport, already wrote a secret as words
from a 2,048-word dictionary, 11 bits per word, with spare bits as a
checksum: the same layout BIP39 would use eighteen years later.

Training data of these weights:

- Synthetic words written with handwriting fonts from Google Fonts (SIL Open
  Font License 1.1 or Apache License 2.0) and with EMNIST letters (Cohen,
  Afshar, Tapson and van Schaik, "EMNIST: an extension of MNIST to
  handwritten letters", 2017, derived from NIST Special Database 19).
- Word images from GNHK, the GoodNotes Handwriting Kollection (Lee, Chung and
  Lee, "GNHK: A Dataset for English Handwriting in the Wild", ICDAR 2021,
  https://goodnotes.com/gnhk/), licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The word images
  were cropped, straightened and normalized for training; no GNHK image is
  included here.
- The BIP39 English word list, and the BIP39 lists of the other Latin-script
  languages (accents removed) as non-target words.
- Word detector only: simulated pages of cards and lists (the same fonts and
  EMNIST letters, laid out on simulated paper and rendered with framing defects:
  cut, close, far, turned, in perspective, among other cards, under shadows)
  and GNHK pages with their word boxes.
- Reader: words written as whole words in cursive fonts, and BIP39 words
  written in the hands of GNHK writers by Emuru (Pippi et al., "Zero-Shot
  Styled Text Image Generation, but Make It Autoregressive", CVPR 2025; model
  under the MIT license), each image checked automatically for legibility.


## Limits and threat model

- A reading can be wrong even with a valid checksum. Compare the words with
  your paper: the review is required, except when the checksum, the
  fingerprint and the WCC all agree (`review_optional`), and recommended even
  then.
- The camera sees the whole seed, as when scanning a SeedQR. SeedSigner keeps
  the still in memory only. On a Pi Zero without Wi-Fi, it has no network.
- The C library wipes what a reading or a correction wrote in its memory
  block (`haller_wipe`): after a reading, in the background while the result
  is shown, and always before the next reading or the end of the flow. The
  Python objects of a reading (the words, the images of the words, the still)
  are not wiped: Python strings and images cannot be cleared in place, the
  same limit as the rest of SeedSigner. They are dropped with the views.
- A wrong seed is verified by chance with a probability of at most 1e-6 per
  image (see [Check of the fingerprint](#check-of-the-fingerprint)).
- Blurry images, very small writing and unusual layouts fail; the screen asks
  you to scan again.
