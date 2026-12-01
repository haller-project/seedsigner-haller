"""
    Settings of the harness of the handwriting reader: every threshold of the
    search of the words (layout) and of their reading, grouped by mechanism.

    The code reads them at call time (`settings.NAME`), so that a bench may
    set one on this module (HW_SET of the private benches). Each entry
    gives its unit, its role and, when one exists, the regression case that
    protects it (tests/handwriting_regression; "r-"
    cases are private real photos). Distances along or across the text are in
    heights of word boxes unless stated otherwise; "output pixels" are the
    pixels of the maps of the detector (half its input resolution).

    Paths marked [2b] are expected to become useless once the detector gives
    the fingerprint, check code, text outside the list and crossed-out words in
    channels of their own.
"""
import math

# ---------------------------------------------------------------- decoding of the maps of the detector

HEIGHT_SCALE = 8.0            # output pixels per unit of the height map (channel 7)
MIN_KERNEL_PIXELS = 2         # smaller word or number kernels (output pixels) are noise

# ---------------------------------------------------------------- channels of a reassigned detector (channels.py)

# Decoding of the line channels (fingerprint, check code, text outside the list), as the words (
# § 7): kernels of fewer output pixels are noise
LINE_KERNEL_PIXELS = 12
COVER_SHARE = 0.5             # a word box whose kernel lies on a line channel on more than this share belongs to it

# ---------------------------------------------------------------- documents (cards, sheets)

KERNEL_SHRINK = 0.88          # card kernel = card area shrunk to this share around its center (training target)
MIN_CARD_KERNEL = 150         # output pixels of a card kernel component; smaller ones are stray kernels on lists
#                               (chosen on simulated pages kept apart from the tests)
MIN_GROUP_WORDS = 3           # a document with fewer words is a blank card or noise (s-fingerprint-hypothesis-12/-24)
ALL = -2                      # index of the document made of every word found, cards and free words together
MIN_OTHER_WORDS = 6           # words of another whole document making every word uncertain

# ---------------------------------------------------------------- zoom on the document

ZOOM_SHARE = 0.5              # documents covering less than this share of the photo are detected again on their region
#                               (0.4 before the detector of 21/11/2026) (r-landscape-zoom)
ZOOM_MARGIN = 0.15            # margin of that region, share of its size on each side

# ---------------------------------------------------------------- card cut by the frame

CUT_AFTER_GAP = 2.5           # frame closer than this after the text of a card reaching it: a further column may be out
#                               of the photo, numbers included (COLUMN_GAP plus about the width of a number)
#                               (s-safety-half-card-high-trust, s-card-numbers-beyond-frame)
BEYOND_TEXT = 0.3             # writing of a card farther than this beyond its text: the card is cut there
# A card reaching the frame across its columns, after its text (layout.cut_after contains "across"): words of the card
# may be out of the photo and those seen may make a valid seed of their own (a card of 24 cut after its first column):
# the reading gets the low trust level, its words unchanged (s-safety-half-card-high-trust)

# ---------------------------------------------------------------- lines and columns (grouping.group_lines)

SAME_LINE = 0.55              # two boxes closer than this across the text are on one line (r-numbered-bands, r-rows-of-five,
#                               r-tight-numbered-columns, r-ink-reach-alarm and 13 others)
SAME_WORD = 0.3               # two boxes closer than this across the text are on one line even when stacked
MIN_HEIGHT_SHARE = 0.6        # boxes lower than this share of the median height are dropped when the count is wrong
COLUMN_GAP = 1.5              # empty width between two columns
EDGE_LINES = 0.6              # first or last line closer to the frame than this many line spacings: the list may go on
#                               beyond the photo, no word is certain
MIN_COLUMN_LINES = 3          # a column of fewer lines mostly on the frame is text of another sheet; also the smallest
#                               column whose lines are aligned by the ink extension (r-ink-reach-alarm, r-ink-reach-dinosaur,
#                               r-faint-pencil-slots, r-title-over-columns-fingerprint and 5 others)

# ---------------------------------------------------------------- grids, rows, bands (grouping)

GRID_WORD_GAP = 0.9           # gap along a row above which two pieces are two words of a grid (r-numbered-bands, r-rows-of-five,
#                               r-tight-numbered-columns, s-numbered-bands and 3 others)
MIN_GRID_ROWS_SHARE = 0.75    # share of the rows of a grid holding its full number of words
PIECE_GAP = 0.0               # gap between boxes (margins included) above which two pieces may be two words of aligned
#                               columns: a blank of half a height
MIN_CUT_LENGTH = 1.2          # length of each part of a piece cut at the start of the next column (aligned_columns)
ALIGNMENT = 1.0               # largest step between the sorted starts of the words of a column (a slanted page drifts)
MIN_WORD_LENGTH = 2.0         # median length of the words of a column, numbers written against them included
MIN_ROW_WORDS = 3             # words of each row but the last of words written in rows (row_words)
MIN_ROW_WORD_LENGTH = 1.2     # length of every word written in rows (three letters at least)
BAND_GAP = 1.2                # largest gap between two lines of every column at the same row, above this many median
#                               line spacings: the page may be two bands read one after the other

# ---------------------------------------------------------------- valid count reached too early

ANCHOR_LEFT_OUT_LENGTH = 1.0  # a word box left out by the slots of the numbers counts from this length (heights of the
#                               median box): a layout of the lines with a larger valid count is then read
#                               (r-slanted-fingerprint, r-fingerprint-hypothesis)
DOUBLE_LINES_GAP = 0.9        # gap between two pieces of a line that makes two words (GRID_WORD_GAP) (r-double-lines)
DOUBLE_LINES_SHARE = 0.5      # share of the lines of a column holding two words apart

# ---------------------------------------------------------------- numbers, anchored slots, order

MIN_ANCHOR_NUMBERS = 6        # numbers of a document from which its slots are anchored on them (anchored_slots)
WRITTEN = 0.5                 # word probability in an empty slot above which it holds a missed word
SLOT_LENGTH = 8.0             # length of a slot with no word found, in number heights
MIN_DRIFT_WORDS = 6           # words on the lines of their numbers needed to fit the drift of the lines
MAX_DRIFT = 0.2               # largest slope of the lines from the text direction
SLOT_SLACK = 1.8              # a word off every number line goes to a free slot this many times SAME_LINE away
NUMBER_WORD_GAP = 0.15        # start of a slot word after the end of its number, in number heights
LINK_THRESHOLD = 0.3          # mean link probability (channel 9) along a number-word segment
# option of the ablation of the detector outputs: False, a number is linked to a word by the geometry only
# (the nearest line within NUMBER_GAP heights), the link channel is not read
LINK_CHANNEL = True
NUMBER_GAP = 3.0              # word heights between a number and its word, without link
NUMBER_CROP_MARGINS = (0.4, 0.9, 0.9)  # crop of a number around the center line of its box (horizontal, top, bottom)
MAX_NUMBER = 33               # largest line number read
NUMBER_TRUST = 0.7            # a number reading is right with this probability, otherwise any value
MIN_NUMBERS_READ = 3          # numbers read before an order may be decided by them (r-numbered-bands, r-rows-of-five,
#                               r-tight-numbered-columns, s-numbered-bands and 3 others)
ORDER_MARGIN = math.log(1e4)  # log-likelihood lead of the best order over the others
NUMBER_SURE = 0.9             # probability of the value of a number read taken into account by the coherence check:
#                               numbers read that contradict every order make the list incoherent
# Reading of the numbers by the word reader, for the order of a layout that leaves several (handwriting.LayoutReader):
NUMBER_PROBABILITY = 0.9      # a number read with this probability votes for the orders giving its word that position
MIN_NUMBER_VOTES = 3          # votes of the order written, the others having none

# ---------------------------------------------------------------- word crops

# Word crops around the box, in box heights (horizontal, top, bottom): first reading, taller band, wider band
CROP_VARIANTS = ((0.6, 0.85, 0.75), (0.6, 1.1, 1.0), (1.2, 0.8, 0.7))

# ---------------------------------------------------------------- boxes off the sheet, specks, crossed-out words

# A word box whose background (OFF_SHEET_PERCENTILE of the gray levels of its crop) is darker than OFF_SHEET times the
# median background of the words of its document is off the sheet, left out when the count is wrong (real photos of
# the Pi, 21/11/2026: phantom words on the dark table at 0.02 to 0.11, words on paper at 0.79 or more)
OFF_SHEET = 0.4
OFF_SHEET_PERCENTILE = 90
# A word box at least MAX_HEIGHT_SHARE times taller than the median is an object around the sheet, left out when the
# count is wrong (series of the Pi of 21/11/2026: an object at the top of the frame read as a word 2.5 times taller)
MAX_HEIGHT_SHARE = 2.0
# Gray levels under the boxes are measured on the photo reduced this many times, on the box widened by STATS_MARGIN
# heights above and below
STATS_REDUCE = 4
STATS_MARGIN = 0.35
# A word kernel of fewer than SPECK times the median pixels of the kernels of its document is a speck or text seen
# through the sheet, left out when the count is wrong (same photo: 4 and 7 pixels against a median of 90)
SPECK = 0.15
# [2b] A word box with a share of dark pixels at least CROSSED_OUT times the median share of the words of the photo may
# be a word scribbled over (real photo of the Pi, 21/11/2026: 0.66 for the line crossed out, 0.24 to 0.40 for the 15
# words; up to 2.7 times the median for short or bold words of other photos): left out, with the number written
# against it, by a second search made when the first reading is neither verified nor valid (handwriting.read_seed)
CROSSED_OUT = 1.8

# ---------------------------------------------------------------- writing too small (message to the user)

# No word box found but at least SMALL_PIXELS output pixels of word probability SMALL_WORD_PROBABILITY or more, of a
# median height under SMALL_HEIGHT output pixels: words too small to be found (real photo of the Pi, 21/11/2026)
SMALL_WORD_PROBABILITY = 0.2
SMALL_PIXELS = 4
SMALL_HEIGHT = 4.8

# ---------------------------------------------------------------- extension of the lines by their ink (ink.InkReach)

# The word map may cover only part of a word (first or last letters lost: real photos of the site, 22/11/2026). Each
# line is extended on either side while strokes follow one another, up to the next box of its row, the next column or
# INK_REACH heights. Protected by r-c1-*, r-c2-*, r-c3-*, s-ink-reach-one-column, s-ink-reach-word-cut-short.
INK_REACH = 6.0               # farthest a line is extended on either side
INK_GAP = 0.8                 # largest gap between two strokes of one word (GRID_WORD_GAP: between words)
INK_BAND = 0.3                # strokes are looked for this many heights on either side of the center line
INK_STRIP = 16                # height of a line in the strip analysed, in pixels (the photo is reduced to it)
INK_LEVEL = 0.5               # ink: darker than this share of the way from the background to the darkest strokes
INK_CONTRAST = 24             # gray levels between background and strokes below which nothing is done
INK_RULE = 2.0                # horizontal runs longer than this are ruled or printed lines, not strokes
INK_DARK = 0.95               # a column of the strip dark on this share of its rows is the edge of the sheet or a shadow:
#                               a line is never extended across it
INK_THICK = 0.15              # a stroke covers at least this much of the central band, across the text
INK_EDGE = 0.5                # columns closer than this to a dark column are no strokes
INK_SHIFT = 0.35              # strokes whose mean height differs by more than this from those of the line belong to
#                               another line
INK_ALIGN = 0.5               # a line of a column of MIN_COLUMN_LINES or more does not start more than this before the
#                               median start of the lines of its column
INK_MIN_LEAD = 1.0            # a line grows before its start by this much at least (a number missed by the detector is
#                               shorter than lost letters)
INK_MIN_GROWTH = 0.5          # a line grows after its end by this much at least (a letter)
INK_MIN_WORD = 1.0            # ink at least this long in an empty numbered slot may be a word (anchored_slots)

# ---------------------------------------------------------------- [2b] fingerprint line among the word boxes

# Crops of a line given to the fingerprint judge, first one accepted: first reading, lower band
FINGERPRINT_CROPS = (CROP_VARIANTS[0], (0.6, 0.6, 0.5))
# Lines outside the words tried as the fingerprint: at least this long (8 hexadecimal digits are longer), the longest
# ones first, at most this many
FINGERPRINT_MIN_LENGTH = 2.0
FINGERPRINT_MAX_LINES = 3
INK_DIGIT_GAP = 1.8           # INK_GAP for a line tried as the fingerprint (digits written apart: "0c5 23866")
TAIL_GAP = 1.5                # the last piece of the first or last line of a column, this far from the word or more, is
#                               tried as the fingerprint ("12. GUARD 2cd9b02c")
# A number box ending at most this far before the start of a line tried as the fingerprint, or starting at most this
# far after its end, is taken in with it (its first or last digits read as a number), the line alone tried next
FINGERPRINT_NUMBER_GAP = 0.6
# A first or last row of a list holding at most this many pieces is tried as the fingerprint when the other words make
# a valid count ("FP: 1a2b 3c4d"); the same bound for the rows of the search without extra lines
MAX_EXTRA_ROW_PIECES = 3
# Frame of a line tried as the fingerprint fitted to its ink (fingerprint_lines.fit): the center line follows the slope
# of the strokes (a fingerprint written rising or falling), the line grows along it by strokes that follow one another
FP_FIT_MIN_SLOPE = 0.02       # slopes below this (about 1.1 degree) leave the direction of the line unchanged
FP_FIT_MAX_SLOPE = 0.2        # slopes above this are not followed (another line in the strip)
FP_FIT_BAND = 0.6             # strokes of the line: within this of its center line (then of the fitted one)
FP_FIT_REACH = 1.5            # farthest the line grows on either side
FP_FIT_GAP = 0.6              # largest gap between two strokes when it grows
FP_FIT_MIN_GROWTH = 0.3       # a side grows only by this much or more
FP_FIT_MAX_EXTENT = 1.2       # half height of the strip analysed, less half a height

# ---------------------------------------------------------------- reading of the words (handwriting.reading)

CANDIDATES = 30               # readings kept per word (the following ones are negligible)
# While the seed is not valid, at most MAX_REREADS words, least probable first, are read again on their other crop
# variants; both readings are combined, a word missing from one of them getting FUSION_FLOOR there. 8 with the multitask
# reader, chosen on the tuning pages only (4 with the two networks of Haller-1)
MAX_REREADS = 8
FUSION_FLOOR = math.log(1e-4)
STATUS_RANK = {"invalid": 0, "uncertain": 1, "valid": 2}
# Word scores of the reader are divided by a temperature so that they are calibrated log-likelihoods for
# checksum.Analysis. Chosen on the tuning pages only.
TEMPERATURE = 2.2
# Cost, per frame, of a digit or a space in the prefix of a word (decoder.Decoder.raw), for the words of the layout only.
# The multitask reader reads the first letter of a word as a digit or a space more often than the networks of Haller-1
# (S, O, I, G, B, Z, D read as 5, 0, 1, 6, 8, 2, 0); a free prefix then absorbs it and a shorter word wins. Chosen on the
# tuning words and pages only.
PREFIX_COST = 3.0
# Words abbreviated to their first 4 letters (decoder.ABBREVIATION_LETTERS): a layout on which at least
# ABBREVIATED_MIN_WORDS words, and ABBREVIATED_SHARE of its words, read better as an abbreviation than as any word
# written in full by ABBREVIATION_EVIDENCE is an abbreviated list, read again with ABBREVIATED_PAGE_PENALTY. Chosen on
# the tuning pages only (22/11/2026) (s-abbreviated-card-12, s-abbreviated-card-24)
ABBREVIATED_PAGE_PENALTY = 0.0
ABBREVIATION_EVIDENCE = 3.0
ABBREVIATED_MIN_WORDS = 3
ABBREVIATED_SHARE = 0.25

# ---------------------------------------------------------------- lines read as a fingerprint, a label or no word

# A line is a fingerprint if the log-ratio of the likelihoods of both grammars (line_roles.line_llr: optional prefix and
# 8 hexadecimal digits against the best BIP39 word, or any other text less OTHER_TEXT_PENALTY) is at least
# FINGERPRINT_LLR. Chosen on the tuning pages only.
FINGERPRINT_LLR = 17.0
OTHER_TEXT_PENALTY = 38.0
# [2b] Loose margin: with no line passing FINGERPRINT_LLR, the one line whose ratio is at least LOOSE_FINGERPRINT_LLR is
# left out as a fingerprint hypothesis, kept as read if its fingerprint matches no seed (every word uncertain, low
# trust) (r-fingerprint-hypothesis, s-fingerprint-hypothesis-12/-24)
LOOSE_FINGERPRINT_LLR = 0.0
# [2b] Rows at the start or end of a list read without them (search without extra lines): a row is a label if its best
# label (fingerprint.LABELS) reads better than its best BIP39 word by LABEL_MARGIN and falls short of the free reading
# by at most -LABEL_FIT; it reads as no word if its best BIP39 word falls short of the free reading by more than
# -NO_WORD_FIT. Chosen on the tuning pages only (21/11/2026) (r-fingerprint-label, r-fingerprint-label-2048, b-etiquette-*)
LABEL_MARGIN = 0.0
LABEL_FIT = -15.0
NO_WORD_FIT = -25.0

# ---------------------------------------------------------------- bound of the seeds compared with a fingerprint

# The fingerprint line is checked against the FINGERPRINT_CANDIDATES most probable valid seeds, over the whole reading of
# a photo (verification.FingerprintBudget): a wrong seed is verified by chance with a probability of at most
# 3 x 3.3e-7 = 1e-6 per photo. Safety bound: never raised (s-safety-neighbor-seed-15, max_seeds_compared).
FINGERPRINT_CANDIDATES = 3
# Seeds of the first search compared at once, before a second search may be made; the others are compared at the end
# with those of the second search (chosen on the 19 frozen benches, 22/11/2026)
FIRST_SEARCH_CHECKS = 2
# The fingerprint line is read as cut, and without FINGERPRINT_TRIM of its height at the top, then at the bottom; the
# probability of a fingerprint is the mean of the three (a single cut is too sensitive to its edges) (r-fingerprint-label-2048)
FINGERPRINT_TRIM = 0.02

# ---------------------------------------------------------------- guards of a valid seed (line_roles)

MIN_DETECTOR_SEED_PROBABILITY = 0.9  # least probability of a valid seed that passed the guards
LEFT_OUT_SCORE = 0.8          # a word box of this score or more ...
LEFT_OUT_LENGTH = 1.0         # ... and at least this long, left out of the reading, makes every word uncertain
DIGIT_WORDS = 2               # a word whose free reading holds this many digits after its first letter is never certain
#                               ("24 words", a date, a fingerprint after the word); one digit and the loose fingerprint
#                               margin likewise (s-fingerprint-on-last-row)

# ---------------------------------------------------------------- trust levels (gauge)

# TRUST_VERIFIED: seed verified by its fingerprint. TRUST_HIGH: no word uncertain; TRUST_MEDIUM: seed valid with a
# probability of at least MIN_MEDIUM_SEED_PROBABILITY; TRUST_LOW otherwise, or a fingerprint read that matches no seed.
# TRUST_RATES: lowest share of fully right seeds each level stands for (Wilson lower bound on 2 757 tuning pages).
TRUST_LOW = 1
TRUST_MEDIUM = 2
TRUST_HIGH = 3
TRUST_VERIFIED = 4
MIN_MEDIUM_SEED_PROBABILITY = 0.5
TRUST_RATES = {TRUST_LOW: 0.0, TRUST_MEDIUM: 0.4, TRUST_HIGH: 0.9, TRUST_VERIFIED: 1.0}
# A word of the seed whose best BIP39 word scores WORD_FIT_LOW or more below the free reading of the reader (nats,
# space merged into the blank) is read where the reader sees no BIP39 word (a date, "1/2", a derivation path read as
# a row of words): the seed is not trusted above TRUST_LOW. Diagnosis (trap pages, parasites): words of the parasite lines
# -29 to -66, words of the list -6 at most; -25 lowers 1 real photo (wrong) and 19 right simulated tuning pages
# (-15: 70; -30: 13, -40: 3 with Medium at 2/9 on trap pages). .
WORD_FIT_LOW = -25.0

# ---------------------------------------------------------------- expected durations on a Pi Zero (progress), seconds

DETECTOR_COST = 1.8           # network and decoding of the maps
NUMBER_COST = 0.15            # reading of a line number
LOAD_COST = 0.8               # loading of the reader
WORD_COST = 0.3               # reading of a word (crop, normalization, network, decoder)
REREAD_COST = 0.6             # re-reading of a word on its other crops
FINGERPRINT_COST = 0.1        # fingerprint of one seed (PBKDF2, 2048 rounds) and its check
