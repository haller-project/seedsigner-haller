# Handwritten seeds

## Status

**Proof of concept.** The reading engine is complete (figures: see
[Accuracy](#accuracy)); the user experience is not final. Known limits:

- A blank official card is read as 12 uncertain words instead of being
  rejected.
- The reading cannot be cancelled once started: `haller.read` returns only
  when the photo is read, and its progress callback cannot stop it.
- The words and the crops of the words held by Python (`Reading.words`,
  `Reading.images`) are not wiped: see
  [Limits and threat model](#limits-and-threat-model).


SeedSigner can load a seed from a photo of its handwritten words: the official
SeedSigner 12- or 24-word card, or a free list of 12, 15, 18, 21 or 24 words
(blank or ruled paper, one or two columns, with or without numbers). The
feature is disabled by default: once "Handwritten seeds" is enabled in the
advanced settings, "Scan written seed" is offered next to "Scan a SeedQR" in
the seed loading menus.

The words read must always be compared with the paper before the seed is
used.


## Flow

1. Camera preview, while the weights are loaded in the background
   (`haller.preload`); a click takes a full-resolution photo (2592x1944), kept
   as JPEG data.
2. The photo is read on the device (several seconds on a Pi Zero, see
   [Timings](#timings)). The progress bar moves at a steady pace from the
   click; the screen shows the photo while the words are searched, then the
   area of the words with the word being read outlined, and that word.
3. Result ("Scan result"): one row per check, each passed (green), failed
   (red) or with nothing to check (gray): **Checksum** (the number of words),
   **Fingerprint** (the fingerprint written with the words, see
   [Trust in a reading](#trust-in-a-reading)) and **Word Check** (the Word Check Code, WCC: the code of
   six letters written below the last word, experimental, see
   `haller.check_code`). Below them, the confidence of the reader
   (`Reading.confidence`), in gray and for information only (it decides
   nothing), and a line in the color of the state: "Verified" (green) only
   when the fingerprint written with the words is read and matches them;
   otherwise "Not verified", with what happened (no fingerprint, a
   fingerprint that does not match, the card at the edge of the photo, two
   possible orders, the word pointed at by the Word Check Code), or "Not a valid
   seed" when the checksum fails.
4. Check of the words, one word per screen: its photographed crop, as large
   as the screen allows, and the readings of the reader
   (`Reading.choices(k)`), the most likely one selected, so that one click
   confirms it (`Reading.confirm(k, word)`) and shows the next word; "Other
   word" gives the other readings, then the keyboard. The words pointed at by
   the Word Check Code come first (the code's word offered first when the reader
   had it among its readings), then the words the reader is unsure of
   (marked "Unsure"), then the others, in order (`Reading.review_order`).
   The left key goes back one word. Every word is checked, verified seed or
   not, with one exception (`Reading.review_optional`): when the checksum
   passes, the fingerprint written with the words matches them and the check
   code read on its own line matches the same seed (with a probability of at
   least 0.5 among the 2^24 codes, `code_match_probability`), the result
   offers "Load seed", selected, and "Check words". A word changed by the
   user takes this exception away. For a 12-word seed: 13 clicks (the result,
   then 12 words), or 1 click when the check is optional.
5. When the seed was not verified (no fingerprint, a fingerprint that does
   not match, or a word of a verified seed changed by the user), a screen
   shows the fingerprint of the words alone, to be written next to them, so
   that the next reading can be verified; when a fingerprint was read and did
   not match, it is quoted and every word is to compare with the paper.
6. The seed then goes to the standard flow (fingerprint, passphrase).

Writing the Word Check Code (experimental): with handwritten seeds enabled, Seed
options → Backup seed → "Word Check Code" shows the code of the seed loaded
(`haller.check_code(words)`, 12 to 24 English words), two groups of three
capitals to write with the words: the reader finds it anywhere on the page, and
when it matches, the next reading confirms every word at once (no word-by-word
check). It is shown on request only, never on an export screen nor in a QR code:
it is as secret as the words. The same screen is offered once, right after the
seed is loaded, when the user confirmed every word and no usable code was read:
none on the page (`check_code` is `ABSENT`), or a line that may hold one, not
read (`UNREADABLE`). It then carries a warning: "Your backup already has a
code? Haller could not read it. Check it and your words." It is never
offered after "Load seed" (the check skipped), nor when a code was read, matching or not
(a code that does not match is a sign that something was misread, maybe a
word).

Nothing is written to disk: the photo and the readings only live in memory and
are dropped with the views.


## Trying it on a development machine

The [headless emulator](emulator.md) runs the whole device on a development
machine: screens, keys, and a photo in front of the camera.
`tools/read_photo.py PHOTO...` prints the result of the engine for each photo.
To call the engine from Python (Python 3.10 or later, a C compiler and
`make`):

```bash
pip install -r requirements.txt && pip install -e .
make -C src/seedsigner/helpers/haller/native
```

then read a photo (upright, full resolution) with the engine:

```python
from PIL import Image
from seedsigner.helpers import haller

def show(p):                                      # a haller.Progress
    print(f"{p.fraction:.0%}", p.stage.name)

reading = haller.read(Image.open("photo.jpg"), on_progress=show)
print(reading.status.name, reading.caveat, reading.checksum_valid)
print(" ".join(reading.words), sorted(reading.doubtful))
print(reading.fingerprint.name, reading.fingerprint_text,
      reading.check_code.name, reading.check_code_text)
print(reading.choices(0))                         # readings of the first word
reading = reading.confirm(0, reading.words[0])    # a new Reading
```

`reading.status` is `VERIFIED` (the fingerprint written with the words
matches them), `HIGH`, `MEDIUM` or `LOW` (see
[Trust in a reading](#trust-in-a-reading)), or `NOT_FOUND` when no card or
list of 12 to 24 words is found; `reading.failure` then says why (`NO_WORDS`,
`WORDS_CUT_OFF`, `CARD_CUT_OFF`, `TOO_SMALL`, `WRONG_COUNT` with
`found_count`). A photo without a seed is not an error: `haller.read` raises
`HallerError` only for a technical error (argument, memory, weights).
`checksum_valid` describes the BIP39 checksum of the words proposed, not
whether they are right. Use test photos only (for example the BIP39 test
vectors written by hand), never a real seed.

The screens of the feature are rendered by the screenshot generator, as in the
CI (`python setup.py compile_catalog` first, see `tests/README.md`):
`python -m pytest tests/screenshot_generator/generator.py` writes them to
`seedsigner-screenshots/<language>/handwritten_seed_views/`.


## How it works

The engine has three parts:

- `seedsigner.helpers.haller` (`src/seedsigner/helpers/haller/`), the
  public module: `read`, `preload`, `check_code`, `fingerprint_of` and the
  types of the result (`Reading`, `Progress`, `Status`, `Failure`, `Caveat`,
  `LineState`, `Stage`, `HallerError`). `_native.py` holds the private
  `ctypes` bindings of the C library; `bench.py` is internal, for the benches
  and the tests, and is never imported by the views or the screens.
- `libhaller.so`, built from `src/seedsigner/helpers/haller/native/`: the
  whole reading, in C. Its public header, `haller.h`, is the contract between
  the library and its host. See [C library](#c-library).
- The weights, one blob: `src/seedsigner/resources/haller/haller-2.bin`. See
  [The Haller-2 model](#the-haller-2-model).

`haller.read(photo, on_progress)` converts the photo to gray, reads it in a
context of the library and returns an immutable `Reading`: `status`,
`confidence` (the level without the verification by the fingerprint),
`failure`, `found_count`, `caveat` (what bounds the confidence: a fingerprint
that does not match, the card at the edge of the photo, two possible orders,
numbers that disagree, a word read where the reader sees no BIP39 word, no
fingerprint), `checksum_valid`, `words`, `doubtful`, `confirmed`, `images`
(the crop of each word, in memory only), `fingerprint` and
`fingerprint_text`, `check_code` and `check_code_text`, `suggestions` (words
the Word Check Code read would correct), `review_optional` and `review_order`.
`Reading.choices(k)` gives the readings of word `k` compatible with the
other confirmed words; `Reading.confirm(k, word)` returns a new `Reading`,
computed from the candidates kept (30 per word) without reading the photo
again. A confirmation never makes a reading `VERIFIED`; it keeps that status
while every confirmed word is the word of the verified seed. The `repr()` of
a `Reading` shows no word.

There is no letter segmentation: the network reads the whole word, and the
dictionary decoding only ever returns BIP39 words. The checksum then rules out
most wrong combinations; a word is certain only when its probability given the
photo and the checksum is at least 0.95 (`min_confident_word`).

The thresholds named below are fields of `hw_settings`, set in
`native/hw_settings_default.c`, each with its reason.

### Calibration

The word scores of the decoder are divided by a temperature (`temperature`,
2.2, chosen for the multitask reader on the tuning pages only) to serve as
log-likelihoods. The analysis then computes the probability of each valid
seed given the photo and the checksum: its reading probability divided by
that of all the valid seeds, the ones enumerated and the share of the
combinations left out that passes the checksum by chance (1 in 16 for 12
words). At most 8 readings of probability at least 0.001 are kept per word
(`max_readings`, `min_alternative`) and at most 512 combinations are followed
(`beam_width`). The probability of a word is the sum over the valid seeds that
contain it. This is the percentage shown next to each proposed word when the
user reviews an uncertain word.

The temperature and the thresholds were first chosen for Haller-1 on 640
simulated pages kept apart from the test photos (EMNIST test capitals and two
lowercase fonts never used elsewhere): the lowest temperature with no wrong
seed reported as valid (at 1.3 and 1.8, two wrong seeds pass), then the
threshold on the words. On the 1,605 test photos read by Haller-1, a word
shown at 15 % is right 8 % of the time, at 45 % 52 %, at 75 % 82 %, at 86 %
89 % (expected calibration error 0.005; 0.020 on cursive); before this
calibration, words shown at 15 to 35 % were right 16 to 23 % of the time, and
seeds given 15 to 35 % were right 70 to 75 % of the time (calibration error of
the seed probability 0.070, then 0.016). One temperature fits all writings
only approximately: capitals alone would take 2.6, cards and cursive about
1.7.

While the seed is not valid, at most 8 words, least probable first, are read
again on other crops (`max_rereads`), and both readings of each are combined.

A seed is not reported as valid below a probability of 0.5
(`min_seed_probability`). When the seed is invalid, or valid but improbable
(probability below 0.1, `min_plausible_seed`), a misread word can be read with
high probability of its own while the checksum is passed by chance by the
other words: every word is then marked uncertain. So it is when text is left
out of the crops of a list (a missed line, two columns read as one): the
number of words is then uncertain.

A list in two columns of equal length is read column by column, or row by
row when only that order gives a valid seed. A permutation of a seed passes
the checksum once in 16 for 12 words (once in 256 for 24), with every word
read with high probability: when both orders give a plausible seed, the order
written is unknown. Every word is then marked uncertain, and the status
notice asks to check the order of every word against the paper.

Line numbers, when they are written, tell the order. They are read by the
reader, on the number cut off the line or, when it is written against the
word ("7)WORD"), on the crop of the word itself, whose network outputs are
already computed. The probability of each number 1 to the number of words is
that of the digits read being exactly its digits, letters, punctuation and
blanks aside: a "10" read as "1o" gives no probable number. A number read
with a probability of at least 0.9 (`number_probability`) votes for the
orders in which its word has that position (the first and last words, at the
same position in both orders, do not vote). An order with at least three
votes (`min_number_votes`), the other having none, is the order written: its
reading is kept, even if it does not pass the checksum, and the words are not
marked for the order. Otherwise nothing changes. Measured with Haller-1: on
317 simulated two-column lists kept apart for this setting (row by row or
column by column, numbers "1.", "1)" or "1", written apart or against the
word), the order was told on 218, and never wrongly; on the 40 test lists
written row by row with numbers, which were all uncertain, 29 became valid
and exact.

### Word detector

The words are found by the word detector of Haller-2, with no rule about the
kind of document: a SeedSigner card, another card, a list on any paper. The
detector is a small fully convolutional network (U-Net, 16-bit integer
arithmetic as the reader) on the photo reduced to 288 x 384 pixels. Its 11
output maps, at half that resolution, are assigned by the manifest of the
weights (`detector_channels`): handwritten word, line number, card,
fingerprint line, Word Check Code line, other text, crossed-out word, height of
the boxes, card kernel, link from a number to its word, cut. It puts no box on
printed text. The search of the words (`hw_search.c`, `hw_layout.c`,
`hw_numbers.c`, `hw_find.c`, `hw_words.c`):

1. detects again on the region of the document when it covers less than half
   of the photo (`zoom_share`; cards and lists far from the camera);
2. makes documents of the card kernels (a document with fewer than 3 words,
   `min_group_words`, is a blank card or noise), and counts the words of a
   document by its numbers when they are read; a document cut by the frame of
   the photo comes after a whole one;
3. sets aside the boxes that lie on a line channel (fingerprint, Word Check Code,
   other text) for more than half of their kernel (`cover_share`);
4. groups the words into lines, columns and grids; each word is placed in the
   slot of its number, and a word written off the line of its number goes to
   the nearest free slot, after the drift of the words from the lines of their
   numbers (perspective, height of the writing) is taken out; a word box that
   spans two numbered lines is shared between them;
5. tells the direction of reading by the numbers (before or after the words),
   otherwise reads the words both ways;
6. takes the order of the words from the numbers read when they tell it,
   otherwise from the columns and rows; when both orders of two columns pass
   the checksum, no word is certain;
7. tells a card cut by the frame of the photo: its area reaches a real edge of
   the photo beyond its text, and a word or number of the card is seen beyond
   the text on that side; otherwise the card is whole when the number of its
   last slot reads as the number of words.

When the numbers read disagree with the layout of several cards held in the
photo, the words of every document are read again as one list. When the
first reading is neither verified nor valid, a second search is made without
the words that may be scribbled over (a share of dark pixels at least
`crossed_out` times the median); the better of the two readings is kept.
`Progress.attempt` and `Progress.attempt_kind` report these searches.

A seed found this way is only valid (`HIGH` at most, see
[Trust in a reading](#trust-in-a-reading)) if its probability is at least 0.9
(`min_detector_seed_probability`), and no handwritten word detected with a
score of at least 0.8 and a length of at least one text height is left out of
the crops (`left_out_score`, `left_out_length`). A word whose free reading
holds two digits or more after its first letter is never certain
(`digit_words`). Otherwise every word is marked uncertain. These guards were
set on simulated tuning pages and on the development half of the real photos,
never on the test photos.

### Fingerprint line

Many users write the fingerprint of the master key (8 hexadecimal digits,
the first 4 bytes of the HASH160 of the BIP32 master public key, as shown by
wallets and by SeedSigner) under or above their words, sometimes after
"FP:", "xfp" or "fingerprint". The detector marks such a line on its
fingerprint channel; the search also tries, as the fingerprint, at most 3
lines outside the words at least 2 text heights long
(`fingerprint_max_lines`, `fingerprint_min_length`), the first or last row of
a list that holds at most 3 pieces when the other words make a valid count
(`max_extra_row_pieces`), and the last piece of the first or last line of a
column written apart from its word (`tail_gap`). Each line tried is read by
the reader (`hw_read.c`):

- its outputs are decoded by CTC constrained to one of the prefixes "",
  "fp", "xfp", "mfp", "fingerprint" followed by exactly 8
  hexadecimal digits: the sum over every string of 8 digits is the
  likelihood of the line being a fingerprint;
- the line is a fingerprint when the log-ratio of that likelihood to the
  likelihood of its best BIP39 word, and to that of its free reading less
  38 (`other_text_penalty`), is at least 17 (`fingerprint_llr`);
- when no line passes, the one line whose ratio is at least 0
  (`loose_fingerprint_llr`) is set aside as a fingerprint hypothesis: if it
  matches none of the seeds read, every word is uncertain and the level is
  `LOW`.

The line set aside is not a word of the seed. The official SeedSigner card
has no such line: its fingerprint box is on the back.

### Check of the fingerprint

The engine holds no cryptography. The fingerprint of a candidate seed is
computed by the host, through the function given to `haller_set_fingerprint`
(`hw_verify.c`): the Python module computes it with embit
(`haller.fingerprint_of`: PBKDF2-HMAC-SHA512 with 2048 rounds on the words
alone, no passphrase, master key, HASH160 of the master public key, first 4
bytes). A failure of the host makes the reading fail (`HallerError`), never
a match.

The line is read again as 8 digits, and as 7 or 9 digits with a prior of
0.05 each (`shifts`, `shift_prior`: a digit missed or one too many), on the
line as cut and on the line trimmed by 2 % of its height at the top, then at
the bottom (`fingerprint_trim`); the probability of a fingerprint is the mean
of the three. It is compared with the fingerprints of the most probable valid
seeds of the reading, in order of probability: at most 3 seeds per photo
(`fingerprint_candidates`), both searches included, 2 of them from the first
search (`first_search_checks`).

- A candidate matches if the probability of its fingerprint given the line,
  among all strings of 8 hexadecimal digits, is at least 7e-4
  (`min_match_probability`). These probabilities sum to 1, so at most 1 428
  strings reach it: the fingerprint of a wrong seed, uniform over 2^32
  values, matches by chance with a probability of at most
  1 / (7e-4 x 2^32) = 3.3e-7 per seed compared, and at most 1e-6 per photo,
  whatever the calibration of the reader.
- The first candidate that matches is the seed written: the reading is
  `VERIFIED`, every word certain, even when the reading hesitated (order of
  the columns, twin words, truncated words, a list taken for a card). The
  screen says "Verified" and shows the fingerprint computed.
- When none matches, the seed is never called wrong: a word or a digit may
  be misread. The words read are kept and every one of them is to check; the
  screen says that the fingerprint read does not match these words, and the
  level is `LOW` (caveat `FINGERPRINT_MISMATCH`).

### Word Check Code

The Word Check Code (experimental, not part of BIP39) is six capitals in two
groups, written below the last word. The detector marks it on its Word Check Code
channel, and the lines at 1 and 1.4 line pitches below the last word are
tried (`code_line_steps`). A line is read as a code when its likelihood as a
code exceeds by 10 (`code_llr`) those of its best BIP39 word, of a
fingerprint and of its free reading less 25. The code matches a seed when its
probability given the line, among the 2^24 codes, is at least 0.5
(`code_match_probability`): at most one code can match. A code that matches
another seed than the one proposed points at the words it would correct
(`Reading.suggestions`), reviewed first.

### Trust in a reading

Rule: a seed is **verified**, the only state in which it is
announced as right, when and only when the fingerprint written with its
words is read and matches them. Without a fingerprint, or when it does not
match, the screens never say "valid", "sure" or "verified", even when
every word has a probability of 1: the checksum and the networks can agree on
a wrong seed (a truncated word read as another BIP39 word, for instance).

The level is computed in C when the reading ends and after each
confirmation (`finish` in `native/haller.c`); `Reading.confidence` is the
same level without the verification by the fingerprint.

| Level | When | Announced share of fully right seeds |
|---|---|---|
| `VERIFIED` | the fingerprint matches; a word confirmed by the user that differs from the verified seed takes it away | all |
| `HIGH` | not verified, and the checksum analysis leaves no word uncertain | at least 90 % |
| `MEDIUM` | not verified, the seed is valid with words to check, and its probability is at least 0.5 (`min_medium_seed_probability`) | at least 40 % |
| `LOW` | anything else: improbable or invalid seed, a fingerprint read that matches none of the seeds read, the card at the edge of the photo, two possible orders, numbers that disagree with every order, or a word read where the reader sees no BIP39 word (`word_fit_low`) | none |

The caveat reported is the first that applies, in this order:
`FINGERPRINT_MISMATCH`, `CARD_AT_EDGE`, `AMBIGUOUS_ORDER`,
`NUMBERS_DISAGREE`, `UNKNOWN_WORD`, `NO_FINGERPRINT`. A verified reading has
none.

The announced shares (`trust_rates`) were chosen with Haller-1 on simulated
tuning pages only (usual pages, tight columns and lists with a fingerprint,
2 757 pages). With the detector alone, the 95 % Wilson lower bound of the measured
share was 97.6 % for `HIGH` (845 of 858 seeds right) and 66.7 % for `MEDIUM`
(302 of 426); the announced shares stay 90 % and 40 % (a share of 60 % for
`MEDIUM` would be too optimistic on the red team: 79 of 194). On every test
bench and on the real photos, the measured share was at or above the
announced one. The level does not change the reading itself.

The review may be skipped (`review_optional`) only when the checksum passes,
the seed is verified and the Word Check Code read matches the same seed.

After a seed is loaded without being verified, SeedSigner shows its
fingerprint, that of the words alone, to be written next to them:
the next reading of that paper can then be verified.

The fingerprint is not secret; it stays in the reading, as the words do.

### Progress and screen

`haller.read(photo, on_progress)` calls `on_progress(Progress)` from the
reading, for display only: at most every 0.1 s for the bar, and on each
change of stage or word. `Progress` gives the `fraction` (0 to 1, never
decreasing), the `stage` (`LOAD`, `FIND`, `CLOSER`, `LINES`, `NUMBERS`,
`ORDER`, `WORDS`, `REREAD`, `FINGERPRINT`, `CODE`), the `attempt`, the
`document` tried (kind, number of words, outline on the photo), and the word
just read with its first reading and its outline. Each step of the reading is
weighted by its expected duration on a Pi Zero (`*_cost` settings) and moves
the fraction by its share of the work expected to remain: the bar moves
steadily when the estimates are right, and never goes back nor stops long
when they are not.

The photo is taken through `Camera`, with two optional arguments added for
this feature; their defaults keep the behavior of the other callers unchanged:

- `start_single_frame_mode(framerate=...)`: the 2592x1944 sensor mode runs at
  up to 15 frames per second, and the framerate caps the exposure time. At the
  default 24 the exposure is limited to 1/24 s, which darkens photos in dim
  light (measured on a Pi Zero: 41 ms instead of 63 ms in the same scene).
- `capture_frame(expand=True)`: rotating a landscape frame to portrait without
  expansion keeps a 2592x1944 canvas and drops a quarter of the photo (the
  top and bottom of the page).

and two methods that split `capture_frame()`, which keeps its behavior:
`capture_jpeg()` takes the photo and returns the camera's JPEG data, and
`decode_frame(jpeg, expand, grayscale)` decodes and rotates it. The scan screen
only takes the JPEG (0.6 s on a Pi Zero); the photo is decoded in the reading
thread, under the progress bar, and luminance only: 0.5 s instead of 1.9 s
for a color decoding, rotation and conversion to gray, and 5 MB of memory
instead of 15 MB.

The reading screen is redrawn at most every 0.7 second, or 0.35 second when
the word outlined changes, and at least every second, with images prepared
by the reading thread: a redraw costs about 11 ms of processor time on a Pi
Zero (the transfer to the display takes 37 ms, during which the reading goes
on).


## C library

The whole reading is in C, in `src/seedsigner/helpers/haller/native/`, built
into `libhaller.so` and loaded by `_native.py` with `ctypes`. There is no
Python fallback.

| File | Role |
|---|---|
| `haller.h`, `haller.c` | public API and entry point: model on the weights blob, context on the memory of the caller, `haller_read`, `haller_confirm`, `haller_choices`, `haller_word_image`, `haller_check_code`; trust level, caveat and review order (`finish`) |
| `handwriting.c` | integer networks (reader and detector), log-softmax, dictionary decoding, connected components, CTC lattice of a fingerprint line, beam over the seeds and BIP39 checksum, resampling |
| `harness.c` | numeric and geometric functions of the reading: crops and homography, ink columns, line numbers, analysis of the seeds, grouping of the boxes into lines and columns, links of the numbers, Word Check Code (encoding and decoding) |
| `hw_read.c` | outputs of the networks on a crop, kept once per crop for a photo; reading of a line as a fingerprint or a Word Check Code |
| `hw_search.c` | boxes of the detector maps, detection of the document, detection again on its region |
| `hw_layout.c` | lines, columns and grids of the boxes |
| `hw_numbers.c` | line numbers: slots anchored on the numbers, reading orders, reading of a number |
| `hw_find.c` | lines tried as the fingerprint or the Word Check Code |
| `hw_words.c` | search of the words: documents, layout, fingerprint and code lines, numbers read |
| `hw_reading.c` | reading of the words of a layout and analysis of the seed |
| `hw_verify.c` | reading of the fingerprint line and its check against the most probable valid seeds, within the budget of the photo |
| `hw_seed.c` | guards of a valid seed, Word Check Code below the words, trust, the searches of a photo |
| `hw_bip39.c` | the English BIP39 word list, as a static table |
| `hw_settings_default.c` | every threshold of the reading, with its reason |
| `hw_math.c`, `hw_exp.c`, `hw_log.c`, `hw_hypot.c`, `hw_atan2.c`, `hw_sin.c`, `hw_cos.c` | mathematical functions with the same bits on every machine (CORE-MATH, musl, fdlibm, ARM optimized routines) |

`native/tools/haller_tools.c` (settings of a context, analysis behind a result,
outputs of the networks for the reference vectors) is built only into
`libhaller_tools.so`, for the benches and the tests, and is never shipped.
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
  times per photo.

The Python module checks the SHA-256 of the blob against
`resources/haller/haller-weights.json` before opening it, keeps one block for
the readings, grown to the largest photo read, and runs the corrections in
the small separate block. It wipes the block (`haller_wipe`) after each
reading and each correction, so that no word stays in it. `haller_wipe`
clears what the reading wrote, not the whole block: each part of the block
(the cache of the outputs of the networks, the work of one call, the copy of
the photo and its objects) records the highest end of what it handed out,
and the wipe clears up to it (`tests/haller_internal/test_wipe.py` paints the
block, reads, wipes, and finds only the paint and zeros). After a reading,
the wipe runs in a thread of the lowest priority while the result is shown,
off the time of the reading; the next reading, a correction and
`haller.settle()` wait for it. The views call `haller.settle()` on the first
screen after a reading, so that the memory is clear before the flow is
left.

The library is C99, compiled with `-ffp-contract=off`. Its mathematical
functions are its own (`hw_math.h`), so that results do not depend on the C
library: of it, only `ceil` (exact everywhere) is called
(`tests/haller_internal/test_no_libm.py` checks it).
Results are bit-identical on x86, ARMv6 (Pi Zero) and the RISC-V cores of the
ESP32-P4. On ARMv6 the network uses the `SMLAD` instruction, on x86 SSE2
(AVX2 with `CFLAGS_ARCH=-mavx2`); `-DHW_GENERIC` selects portable C; all
give the same bits.

```bash
# development machine
make -C src/seedsigner/helpers/haller/native
# on a Pi Zero running Raspberry Pi OS
make -C src/seedsigner/helpers/haller/native CFLAGS_ARCH="-mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard"
# tools library for the tests and the benches (never shipped)
make -C src/seedsigner/helpers/haller/native tools
```

The Makefile also builds variants of the tools library with other sizes of
the parts of the memory of a reading (`make variant`), and the fuzzing
targets under AddressSanitizer and UBSan (`make fuzz-gcc`, or `make fuzz`
with clang and libFuzzer).

The built libraries are ignored by git. SeedSigner OS builds the library for
each board when the image is built (Buildroot package
`seedsigner-handwriting`, branch `haller-2` of the SeedSigner OS
fork, not published yet): the Buildroot toolchain wrapper adds the board's
CPU flags (pi0: `-mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard`), the other
flags are those of the Makefile. The package must build `libhaller.so` in
`src/seedsigner/helpers/haller/native`. The device has no compiler. Until
that fork is published, the feature runs on a Pi installed by hand
([Raspberry Pi OS build instructions](raspberry_pi_os_build_instructions.md)),
with the library built on the Pi by the second command above.

Dependencies: no new Python dependency. Pillow and embit already ship with
SeedSigner OS; the engine and its tests need no numpy (`bench.py` imports it
only to pack the weights from `.npz` files: optional extra `tools`,
`pip install -e ".[tools]"`).

Build recipes for a development machine, the Pi Zero (on the Pi, or cross
built on an x86-64 host into the same file, bit for bit), SeedSigner OS and the
ESP32-P4, and the rebuild of the weights blob:
[haller_build_recipes.md](haller_build_recipes.md).

### Reference vectors

Each set of weights comes with reference vectors, written by the training
(Haller repository) and kept in `tests/haller_vectors/`:

- `haller-2-reader-vectors.json`, written by `haller.vectors`: 124 ink
  strips, all synthetic (40 in capitals, 40 mixed-case, 40 cursive, 2 empty
  and 2 of noise of the maximum width), each with the SHA-256 of the logits of
  the reader, the SHA-256 of the scores of the 2,048 BIP39 words and the 5
  best words.
- `haller-2-detector-vectors.json`, written by `haller.detector_export`: two
  synthetic images (a page of strokes, a card with printed lines) and the
  SHA-256 of the 11 output maps of the detector.

Each file names the `.npz` weights it was written from and their SHA-256.
`tests/haller_internal/test_vectors.py` checks that these are the sources of
the blob listed in `haller-weights.json`, then reads every strip and image
through the tools library (`haller_tools_reader_logits`,
`haller_tools_detector_maps`) and compares the SHA-256 of the logits and of
the maps, bit for bit.

Bit-identical results across platforms rely on integer arithmetic in the
networks, on IEEE arithmetic without contraction (`-ffp-contract=off`)
elsewhere, on the mathematical functions of the library, and on a constant
table for the log-add of the decoder: `log1pf`/`expf` of glibc differ in the
last bit between x86-64 and armhf on 12 of its 1,025 values.

Haller also checks, when it writes the vectors, that the quantized model reads
them as the float model it comes from (PyTorch): see the Haller README for
the tolerance.

The vectors must be written again for every new set of weights, and for any
change of the networks in `handwriting.c` that alters their output (none is
expected: a change that keeps the results must keep the vectors):

```bash
# in the Haller repository
python -m haller.vectors READER.npz --strips capitals=EVAL.npz \
    --strips mixed=SHARD.npz --strips cursive=CURSIVE_VAL.npz \
    --float MODEL_FLOAT.npz
```

then copy the file written next to the weights into `tests/haller_vectors/`.

### Tests

- `tests/test_haller_api.py`: the public API as a view uses it (reading of
  drawn pages without and with a fingerprint line, progress, review of a word,
  correction, photo without words, fingerprint of the host, failing host),
  and that the views and screens use the public API only.
- `tests/haller_internal/`, through the tools library (built when missing):
  - `test_regression.py`: the regression pages of
    `tests/handwriting_regression/` (one synthetic page per fix of the reading
    and per safety trap, `README.md` there) with their expected reading, and
    the frozen reference of every reading in `haller_reference.json` (SHA-256
    of the raw result, of the word crops, of the choices of every position and
    of a confirmation and a correction). A change of a reading must be
    intended and the reference written again (`HALLER_REFERENCE_WRITE=1`).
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

**Haller-2: TBD.** The accuracy of Haller-2, the engine and weights of this
repository, will be given by the model card of the
[Haller-2 release](https://github.com/haller-project/haller/releases/tag/haller-2) of the Haller repository, with the
benches it is measured on. Until then, no figure of this document applies to
Haller-2.

### Haller-1 (history)

The figures below were measured on Haller-1, the previous version (two word
networks and a fingerprint network, with a Python harness around the C
networks). They are kept as a record of how the engine was built.

The benches named in the tables:

- **Real photos, development half and test half**: real photos of
  handwritten test seeds, split in two halves. Rules and thresholds were set
  on the development half only; the test half was only read to measure.
- **Seed cards of an evaluation set**: blank seed cards of other makers,
  photographed, with simulated writing; never used in training.
- **Usual simulated photos**: simulated cards and lists, usual framing.
- **Badly framed**: simulated pages cut by the frame, too close, too far,
  turned, in perspective, under objects or shadows.
- **Red team**: simulated pages built to provoke wrong readings
  (look-alike words, word order traps, extra lines and documents).
- **Supports kept apart**: simulated writing on photos of writing supports
  (papers, notebooks, cards) never used in training.
- **Several columns, tight columns**: lists in three or more columns, and
  two columns close to each other.
- **With a fingerprint line**: the same kinds of pages with the fingerprint
  written above or below the words.
- **Tuning pages**: simulated pages used to set thresholds, apart from every
  bench above.
- **Previous engine (rules on the page)**: the engine before the word
  detector: the layout found by rules on the page, the detector used only
  when they found no valid seed.

Haller-1 as shipped (word detector alone, fingerprint check, trust gauge),
measured on 2026-11-21 against the previous engine (rules on the page, the
detector when they found no valid seed). Seeds verified by their fingerprint
(wrong ones) / seeds exact (every word right, whatever the trust level) /
words read correctly:

| Photos | Previous engine | Detector alone |
|---|---|---|
| Real photos, development half (38) | 0 (0) / 20 / 361 | 0 (0) / 23 / 443 |
| Real photos, test half (38) | 0 (0) / 24 / 389 | 0 (0) / 24 / 380 |
| Seed cards of an evaluation set, photographed (70) | 0 (0) / 0 / 7 | 0 (0) / 10 / 238 |
| Usual simulated photos (1 560) | 0 (0) / 1 340 / 20 519 | 0 (0) / 1 374 / 20 494 |
| Badly framed (1 167) | 0 (0) / 616 / 11 534 | 0 (0) / 710 / 12 906 |
| Red team (845) | 0 (0) / 509 / 8 542 | 0 (0) / 551 / 8 579 |
| Supports kept apart (900) | 0 (0) / 148 / 4 104 | 0 (0) / 267 / 6 363 |
| Several columns (240) | 0 (0) / 1 / 63 | 0 (0) / 31 / 769 |
| Tight columns (200) | 0 (0) / 28 / 578 | 0 (0) / 60 / 1 499 |
| Lists with a fingerprint line (1 200) | 207 (0) / 700 / 11 545 | 228 (0) / 802 / 12 741 |
| Red team with a fingerprint line (838) | 307 (0) / 384 / 6 106 | 320 (0) / 434 / 6 349 |

**0 wrong seeds verified in 548 fingerprint checks** (test benches; 173 more
on the tuning pages, none wrong). Losses of more than 1 % of exact seeds in a
category: SeedSigner cards of the red team with a fingerprint line (55 to 50)
and of the red team (48 to 47), real lowercase photos of the development half
(5 to 4), one real card of another model and one mixed writing of the test
half (1 to 0 each). The rest of this section records earlier stages.

Measured on 835 photos (800 simulated: cards and free lists, varied hands,
paper, lighting and framing; 35 real), the engine reads 86 % of the seeds
exactly and reports 83 % as valid and exact, with no wrong seed reported as
valid. On 460 other simulated photos, generated independently: 88 % exact,
85 % valid and exact, no wrong seed reported as valid. Of the real photos,
17 of 18 cards and the 6 sharp lists are read exactly and reported as valid;
the 11 blurry ones are never reported as valid.

These photos are written in capitals. Lowercase and cursive writing is read
less well. By type of writing (seeds valid and exact / exact / wrong but
reported as valid; words read correctly):

| Writing | Photos | Valid and exact | Exact | Wrong valid | Words |
|---|---|---|---|---|---|
| Capitals (photos above) | 1295 | 1083 | 1121 | 0 | 87 % |
| Neat cursive (simulated) | 301 | 95 | 147 | 0 | 70 % |
| Real photos, lowercase and cursive | 4 | 0 | 2 | 0 | 41 of 48 |

The simulated cursive pages are written in 13 handwriting fonts (10
Playwrite school scripts, League Script, Meddon, Fleur De Leah) never used
in training, laid out and photographed like the other simulated pages. Most
cursive seeds are read exactly but reported with words to check: joined
letters (`nn`/`r`, `ak`/`ar`) and cursive `j` read as `s` are the usual
confusions. A fast, sloppy cursive is read worst (8 to 9 of 12 words on real
photos). In every case the uncertain words are marked, and a seed read with
low confidence has all its words marked.

Most failures are lists cut by the frame of the photo. When the ink of a list
reaches the edge of the photo, the user is asked to move the camera back
(36 of 39 such photos in the measurement above); otherwise to retake the photo.
A card with a word line out of the photo is refused the same way ("Card cut
off").

Framing was measured on 735 other simulated photos (capitals and neat
cursive; cards and lists cut by the frame, close, far, at an angle, turned,
upside down, among other cards, under objects and shadows, under uneven
light), 35 per kind of defect and support. Cards, seeds valid and exact
before and after the registration on the printed lines, and seeds read with
words shifted to another place: cut at the top 8 to 15 (shifted 4 to 3),
cut on a side 11 to 14 (2 to 0), close 18 to 22, turned up to 30 degrees 13
to 29, upside down 0 to 21, at an angle 15 to 16, under objects 16 to 17
(shifted 7 to 4), among other cards 21 to 23; far from the camera, 0 to 16
read exactly, never reported as valid. Lists turned up to 30 degrees: 11 to
27. No wrong seed is reported as valid on cards (one before); the one wrong
valid list (cut at the bottom) is unchanged. A whole printed sheet of cards
in the photo and an upside down list are not read. A card that is found
whole takes the same path as before; the registration only runs on a card
found on part of its lines or on the frame of the photo (5 to 6 s more for
the search on a Pi Zero, where a shifted reading used to take 21 s).

The word detector was measured on the same photos (seeds valid and exact /
exact / wrong but reported as valid; words read correctly), before and after:

| Photos | Before | With the detector |
|---|---|---|
| 1 605 photos of the measurement above | 1 195 / 1 291 / 0 / 83.9 % | 1 231 / 1 370 / 0 / 90.9 % |
| of which capitals (1 301) | 1 092 / 1 135 / 0 / 87.0 % | 1 116 / 1 191 / 0 / 93.3 % |
| of which neat cursive (301) | 103 / 155 / 0 / 70.6 % | 115 / 178 / 0 / 80.8 % |
| 1 167 badly framed photos (735 above and 432 others) | 420 / 520 / 2 / 50.5 % | 460 / 615 / 2 / 62.7 % |
| 20 real photos taken by the device | 11 / 17 / 0 / 95.4 % | 11 / 17 / 0 / 95.8 % |

The two wrong valid seeds of the badly framed photos are the same before and
after (a list cut at the bottom, a card in strong perspective). On 920
photos built to provoke wrong valid seeds (see the threat model), the
detector adds none (24 before and after, the same photos). Its guards were set
on 1 331 other simulated photos, apart from all these.

The fingerprint line and its check were measured on simulated photos that
carry the fingerprint of their seed (written by the generator of the red team
under or above the list, in capitals or in the font of the page, sometimes
after "FP", "xfp" or "fingerprint"): the 920 photos of the red team with
the same pages plus the fingerprint line (cards have none), and 600 ordinary
lists (12 or 24 words, one or two columns), 1 357 of them with a fingerprint.
Seeds valid and exact / exact / wrong but reported as valid:

| Photos with a fingerprint | Before | Line left out | Checked, word networks | Checked, fingerprint network |
|---|---|---|---|---|
| All (1 357) | 13 / 67 / 7 | 455 / 582 / 18 | 425 / 596 / 7 | 559 / 603 / 7 |
| Ordinary lists, capitals (364) | 5 / 24 / 4 | 149 / 180 / 4 | 122 / 180 / 4 | 160 / 181 / 4 |
| Ordinary lists, lowercase (236) | 3 / 10 / 0 | 38 / 57 / 1 | 37 / 58 / 0 | 55 / 59 / 0 |
| Red team, capitals (441) | 4 / 22 / 3 | 217 / 264 / 7 | 208 / 270 / 3 | 262 / 273 / 3 |
| Red team, lowercase (316) | 1 / 11 / 0 | 51 / 81 / 6 | 58 / 88 / 0 | 82 / 90 / 0 |

Before, the extra line made most lists unreadable ("13 lines found").
With the check by the fingerprint network of Haller-1 (last column), 546
seeds are verified by their fingerprint, all of them right; the wrong valid
seeds left are all on photos where the fingerprint line was not told apart
(kept as a line, merged with a word, or the list then had a valid number of
lines): wherever a fingerprint was left out and read, no wrong seed is
reported as valid. A right seed whose fingerprint is misread loses its
certain words: 17 seeds with the fingerprint network, 144 when the line was
read by the two word networks (fourth column). The matching seed was the
chosen one in 91 % of the cases. On the 1 605 photos of the measurement
above, the 920 of the red team, the 1 167 badly framed ones and the real
photos, which carry no fingerprint, nothing changes: no line is left out (the
thresholds keep a margin) and the readings are the same, photo for photo.

## Timings

**Haller-2: TBD.** The reading times of Haller-2 on a Raspberry Pi Zero and
on the ESP32-P4 will be given by the model card of the
[Haller-2 release](https://github.com/haller-project/haller/releases/tag/haller-2).

### Haller-1 (history)

The figures below were measured on Haller-1 (Python harness around the C
networks), as a record.

Measured on a Raspberry Pi Zero with the C library, the application stopped,
on photos taken by the device (12 words), from the click to the result screen:

| Step | card | list, capitals | list, lowercase or cursive |
|---|---|---|---|
| photo taken (JPEG) | 0.6 s | 0.6 s | 0.6 s |
| photo decoded (gray, upright) | 0.6 s | 0.6 s | 0.6 s |
| card or list found | 0.6 s | 4.3 s | 4.3 s |
| card rectified | 1.6 s | | |
| words read, checksum | 2.0 s | 2.2 s | 2.5 to 4.8 s |
| display of the reading | 0.5 s | 0.6 s | 0.6 to 0.8 s |
| result screen | 0.2 s | 0.2 s | 0.2 s |
| **total** | **6.1 s** | **8.1 to 8.4 s** | **9.2 to 11.4 s** |

The calibrated analysis and the widening of the list crops add, on the same
photos: nothing on the card, 0.4 s on the lists in capitals, 0.5 to 1.9 s on
the lowercase and cursive lists (more readings of each word to combine).

With the detector alone (Pi Zero, 2026-11-21, application stopped, 9 photos
taken by the device or found online, two runs within 0.7 s of each other):
1.7 to 11.0 s, median 5.9 s, against 2.1 to 23.2 s, median 4.6 s, for the
engine made of rules only. A card takes 5.9 to 8.6 s (4.4 to 23.2 s
before: the detection on the region of the card adds a pass of the
detector), a list 4.3 to 11.0 s; a list the rules refused is read in 4.3 s.
The line numbers add nothing measurable: they are read from network outputs
already computed, except for numbers cut off the line.

The word models of Haller-1 (1 s) were loaded while the photo was framed; the
camera preview ran at 3.3 instead of 5 frames per second during that second.
The progress bar never stayed still for more than 0.9 s. The display of the
reading cost 3 to 5 % of processor time.

A list with a fingerprint line cost more (Haller-1, measured on a Pi Zero
with the numpy and embit of the device, 2026-11-21): each line that may be a
fingerprint was read by both networks and decoded (0.2 to 0.35 s per network
for the decoding), the line left out was read again by the fingerprint
network, loaded the first time (1 to 2 s), with the probability of each digit
(0.3 to 0.5 s), the fingerprint of the chosen seed was computed (0.071 s:
PBKDF2 0.062 s, master key 0.005 s, libsecp256k1 of embit) and, when it did
not match, those of the other candidates (16 at most then: 1.1 s, and 0.6 to
1.1 s to compare them with the line). About 2 to 5 s in all; a photo without
a fingerprint line took the same time as before.

## The Haller-2 model

The words are read by Haller-2, the second version of the Haller word
recognizer. A single multitask reader reads the words, the line numbers, the
fingerprint line and the Word Check Code; it replaces the two word networks and
the fingerprint network of Haller-1. Its output has 38 classes: the CTC
blank, the letters, the digits and a space class (37) between two written
tokens, so that a line number and its word can be read in one strip.

Both networks are packed into one blob,
`src/seedsigner/resources/haller/haller-2.bin` (format HWB1: a table of
named arrays, each on a multiple of 16 bytes, read in place), with the BIP39 prefix tree and the channels and height
factor of the detector. `resources/haller/haller-weights.json` names the
Haller version (`haller-2`), the SHA-256 of the blob, checked when it is
loaded, its release page, and the SHA-256 of the `.npz` files of the training
it was packed from:

| Weights | Role | SHA-256 |
|---|---|---|
| `haller-2.bin` | the blob read by the engine | `a073ef30ea0abab6ac7ddbe33631238f409d203fbd1790a809cd2fb6a9d08b17` |
| `haller-2-reader.npz` (source) | multitask reader (24/48/96 channels, 192 hidden units, 38 classes): words, line numbers, fingerprint, Word Check Code | `aed55c75c37505c8dcdcccc0d8d71b7b9ecf362cbed9c89e98b3e7a3a150eeee` |
| `haller-2-detector.npz` (source) | detector (twice the width of the Haller-1 detector, distilled from an ensemble of detectors): word, line number, card, fingerprint, Word Check Code, other text, crossed-out word, height, card kernel, link and cut maps (channels named by `detector_channels` in the manifest; height map scaled by `detector_height_factor`, 0.957) | `327a33b8a1323bc70648c75752c55de6ef664c163f90188332b25a37e868f01e` |

The blob is written from the weights of the training by:

```bash
python -m seedsigner.helpers.haller.bench pack DETECTOR.npz READER.npz MANIFEST.json OUT.bin
```

which enters its SHA-256 in `haller-weights.json` beside `OUT.bin`.
`MANIFEST.json` is the shipped `haller-weights.json` (channels and height
factor of the detector under `sources.detector`); `pack` prints the SHA-256 of
the sources and of the blob against those it lists
([recipe](haller_build_recipes.md#2-weights-blob-from-the-trained-weights)).

The reader was first trained from scratch on 1.2 million synthetic and public
strips: multitask strips (numbered words, fingerprints with or without a
prefix, words alone; handwriting fonts, NIST SD19 and composed fonts), GNHK
words, cursive fonts and Emuru. It was then fine-tuned for 2 epochs of 1.2
million strips with 12 % strips of the 6-letter Word Check Code (filtered letter by
letter), a learning rate of 1e-4 and the batch normalization frozen, so that
it also reads the Word Check Code below the words.

They are produced, from scratch and reproducibly, by the separate
[Haller](https://github.com/haller-project/haller) repository (tag
`haller-2` at release): synthetic words, real handwritten
words, training, then quantization. Photos taken by users are never used.

The weights stay in this repository, since the device works offline; the
[Haller-2 release](https://github.com/haller-project/haller/releases/tag/haller-2)
(not published yet) carries the two `.npz` files the blob is packed from,
with the model card, the recipe and the evaluation report;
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
- Word detector only: simulated photos of cards and lists (the same fonts and
  EMNIST letters, laid out on paper and photographed with framing defects:
  cut, close, far, turned, in perspective, among other cards, under shadows)
  and GNHK pages with their word boxes.
- Reader: words written as whole words in cursive fonts, and BIP39 words
  written in the hands of GNHK writers by Emuru (Pippi et al., "Zero-Shot
  Styled Text Image Generation, but Make It Autoregressive", CVPR 2025; model
  under the MIT license), checked by a vision model.


## Limits and threat model

- A reading can be wrong even with a valid checksum: the review against the
  paper is not optional, except when checksum, fingerprint and Word Check Code all
  agree (`review_optional`).
- The photo shows the whole seed to the camera. SeedSigner keeps it in memory
  only, like the frames of a SeedQR scan, and has no network.
- The C library wipes what a reading or a correction wrote in its memory
  block (`haller_wipe`); after a reading, in the background while the result
  is shown, and always before the next reading or the end of the flow. The Python objects of a reading (the words, the
  crops of the words, the photo) are not wiped: Python strings and images
  cannot be cleared in place, the same limit as the rest of SeedSigner. They
  are dropped with the views.
- A wrong seed is verified by chance with a probability of at most 1e-6 per
  photo (see [Check of the fingerprint](#check-of-the-fingerprint)).
- Blurry photos, very small writing and unusual layouts fail; the user is asked
  to retake the photo.
