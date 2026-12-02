"""
    Unit tests of the channels of a reassigned detector (phase 2b,
    ): reading of the channel assignment from the
    weights manifest (channels), decoding of the line channels and coverage
    of the word kernels (detector.Detection), words set aside by the channels
    (search.channel_words), obstacles of the ink extension (search.obstacles),
    and fingerprint lines of channel 3 (fingerprint_channel.channel_lines).
    Maps and boxes are built by hand; boxes run along x.
"""
import json

import pytest

np = pytest.importorskip("numpy")

from seedsigner.helpers.handwriting import boxes, channels, detector, fingerprint_channel, search  # noqa: E402
from seedsigner.helpers.handwriting import settings as S  # noqa: E402
from seedsigner.helpers.handwriting.channels import HALLER_1, Channels  # noqa: E402

REASSIGNED = Channels(word=0, number=1, card=2, fingerprint=3, code=4, other_text=5, crossed_out=6, height=7,
                      card_kernel=8, link=9, cut=10)


def box(a0, a1, c, h=10.0, cover=None):
    b = object.__new__(boxes.Box)
    b.ux, b.uy = 1.0, 0.0
    b.a0, b.a1, b.c, b.h = float(a0), float(a1), float(c), float(h)
    b.score, b.pixels = 0.9, 100
    if cover is not None:
        b.cover = cover
    return b


# ---------- manifest

def write_manifest(tmp_path, content):
    (tmp_path / "haller-weights.json").write_text(json.dumps(content))
    return str(tmp_path / "haller-2-detector.npz")


def test_manifest_without_channels_is_haller_1(tmp_path):
    path = write_manifest(tmp_path, {"weights": {"haller-2-detector.npz": "0" * 64}})
    assert channels.read_channels(path) == HALLER_1
    assert not HALLER_1.reassigned
    assert channels.read_channels(str(tmp_path / "absent" / "d.npz")) == HALLER_1


def test_manifest_reassigned_channels(tmp_path):
    path = write_manifest(tmp_path, {"weights": {}, "detector_channels": {
        "word": 0, "number": 1, "card": 2, "fingerprint": 3, "code": 4, "other_text": 5, "crossed_out": 6,
        "height": 7, "card_kernel": 8, "link": 9, "cut": 10}})
    ch = channels.read_channels(path)
    assert ch == REASSIGNED and ch.reassigned


def test_manifest_rejects_unknown_roles_and_channels(tmp_path):
    with pytest.raises(ValueError):
        channels.read_channels(write_manifest(tmp_path, {"detector_channels": {"corner": 3}}))
    with pytest.raises(ValueError):
        channels.read_channels(write_manifest(tmp_path, {"detector_channels": {"fingerprint": 11}}))


def test_manifest_height_factor(tmp_path):
    # factor of the height map, 1.0 without the key; a positive number otherwise
    assert channels.read_height_factor(write_manifest(tmp_path, {"weights": {}})) == 1.0
    assert channels.read_height_factor(str(tmp_path / "absent" / "d.npz")) == 1.0
    assert channels.read_height_factor(write_manifest(tmp_path, {"detector_height_factor": 0.95})) == 0.95
    for bad in (0, -1.0, "0.9", True):
        with pytest.raises(ValueError):
            channels.read_height_factor(write_manifest(tmp_path, {"detector_height_factor": bad}))


# ---------- decoding

def maps_with(rects):
    """ Logits -5 everywhere, +5 on the rectangles {channel: [(y0, y1, x0, x1)]}; height 1.25 (10 output pixels). """
    m = np.full((11, 60, 80), -5.0, np.float32)
    m[7] = 10.0 / S.HEIGHT_SCALE
    for ch, rs in rects.items():
        for y0, y1, x0, x1 in rs:
            m[ch, y0:y1, x0:x1] = 5.0
    return m


def test_detection_decodes_line_channels_and_coverage():
    # a word, a word half under the other-text channel, a fingerprint line apart from the words
    m = maps_with({0: [(10, 12, 5, 25), (30, 32, 5, 25)], 3: [(50, 52, 10, 40)], 5: [(29, 33, 5, 20)]})
    det = detector.Detection(m, lambda p: p, {}, REASSIGNED)
    assert len(det.words) == 2 and len(det.lines["fingerprint"]) == 1 and len(det.lines["other_text"]) == 1
    first, second = sorted(det.words, key=lambda b: b.c)
    assert first.cover["other_text"] == 0.0 and second.cover["other_text"] == pytest.approx(0.75)
    assert first.cover["fingerprint"] == 0.0
    fp = det.lines["fingerprint"][0]
    assert fp.h == pytest.approx(10.0) and fp.a1 - fp.a0 > 30


def test_detection_with_haller_1_channels_reads_no_line_channel():
    m = maps_with({0: [(10, 12, 5, 25)], 3: [(50, 52, 10, 40)]})
    det = detector.Detection(m, lambda p: p, {}, HALLER_1)
    assert det.lines == {} and det.words[0].cover == {}


# ---------- words set aside

class FakeDetection:
    def __init__(self, words, ch=REASSIGNED, lines=None):
        self.channels, self.words, self.lines, self.set_aside = ch, words, lines or {}, []
        self.numbers = []

    def found_words(self):
        return [b for b in self.words if b.score > 0]

    def in_document(self, point, g):
        return detector.Detection.in_document(self, point, g)


def test_channel_words_sets_aside_fingerprint_code_and_other_text():
    word = box(0, 50, 10, cover={"fingerprint": 0.0, "other_text": 0.1})
    fp = box(0, 80, 30, cover={"fingerprint": 0.9})
    code = box(0, 60, 50, cover={"code": 0.6})
    title = box(0, 60, 70, cover={"other_text": 0.8})
    det = FakeDetection([word, fp, code, title])
    same, apart = search.channel_words(det)
    assert same is det and apart == [fp, code, title]
    kept = search.without_words(det, apart)
    assert kept.words == [word] and kept.set_aside == [fp, code, title]
    assert det.words == [word, fp, code, title]            # the detection itself is unchanged


def test_channel_words_does_nothing_with_haller_1_channels():
    det = FakeDetection([box(0, 50, 10, cover={"fingerprint": 0.9})], ch=HALLER_1)
    assert search.channel_words(det) == (det, [])
    assert search.obstacles(det) == []


def test_obstacles_leave_out_lines_on_words():
    word = box(0, 50, 10)
    on_word = box(40, 70, 11)          # other text overlapping the end of the word: not an obstacle
    after = box(80, 120, 10)           # fingerprint after the word on its row: an obstacle
    det = FakeDetection([word], lines={"other_text": [on_word], "fingerprint": [after]})
    assert search.obstacles(det) == [after]


# ---------- fingerprint lines of channel 3

def test_channel_lines_group_the_pieces_of_a_line():
    class Det(FakeDetection):
        def card_of(self, point):
            return -1
    pieces = [box(0, 20, 100), box(24, 44, 101), box(0, 30, 140)]
    det = Det([], lines={"fingerprint": pieces})
    lines = fingerprint_channel.channel_lines(det, -1)
    assert len(lines) == 2
    assert sorted((round(b.a0), round(b.a1)) for b in lines) == [(0, 30), (0, 44)]
    assert pieces[0].a1 == 20                       # pieces copied, not merged in place



def test_channel_lines_of_every_card_for_the_document_of_every_word():
    class Det(FakeDetection):
        def card_of(self, point):
            return 0 if point[1] < 120 else 1
    lines = [box(0, 40, 100), box(0, 40, 140)]
    det = Det([], lines={"other_text": lines})
    assert len(fingerprint_channel.channel_lines(det, 0, "other_text")) == 1
    assert len(fingerprint_channel.channel_lines(det, S.ALL, "other_text")) == 2 #
    assert fingerprint_channel.channel_lines(det, S.ALL) == []

# ---------- region of the second detection (phase 2c)

def region_of(reassigned: bool):
    """ document_region of 12 words in a column (output map units = photo pixels), a number far to their left and a
    fingerprint line under them, on a photo of 1 000 x 1 000 pixels. """
    import types
    det = types.SimpleNamespace(
        words=[box(400, 450, 300 + 20 * i) for i in range(12)], cards=[], numbers=[box(100, 110, 300)],
        lines={"fingerprint": [box(400, 480, 600)], "other_text": [box(900, 990, 900)]},
        channels=REASSIGNED if reassigned else HALLER_1, to_photo=lambda points: points)
    return detector.document_region(det, (1000, 1000))


def test_region_of_a_reassigned_detector_holds_numbers_and_fingerprint():
    x0, y0, x1, y1 = region_of(True)
    assert x0 <= 100 and y1 >= 605      # the number far to the left, the fingerprint line under the words
    assert x1 < 900 and y1 < 895        # not the text outside the list
    x0, y0, x1, y1 = region_of(False)
    assert x0 > 100 and y1 < 600        # detector of Haller-1: the words only


# ---------- words set aside by the channels (search.with_optional_words)

def arrangements(counts, leaves_out=False):
    """ arranged(det) of with_optional_words: a layout of counts[len(det.words)] lines (WordsNotFound if absent). """
    def arranged(det):
        n = len(det.words)
        if n not in counts:
            raise search.WordsNotFound("no words")
        layout = search.Layout([[box(0, 50, 10 * i) for i in range(counts[n])]], counts[n],
                               leaves_out=leaves_out and n < max(counts))
        return None, None, False, layout
    return arranged


def test_optional_words_left_out_when_the_count_stays_valid():
    words = [box(0, 50, 10 * i) for i in range(12)]
    title = box(0, 60, 200, cover={"other_text": 0.8})
    det = FakeDetection(words + [title])
    read, arranged = search.with_optional_words(det, [title], arrangements({12: 12, 13: 13}))
    assert read.words == words and arranged[3].count == 12


def test_optional_words_kept_when_the_count_without_them_is_wrong():
    words = [box(0, 50, 10 * i) for i in range(11)]
    last = box(0, 60, 200, cover={"code": 0.8})
    det = FakeDetection(words + [last])
    read, arranged = search.with_optional_words(det, [last], arrangements({11: 11, 12: 12}))
    assert read is det and arranged[3].count == 12


def test_optional_words_kept_when_partial_numbers_leave_words_out():
    # 23 word boxes without the word under a check code line: the slots of 15 numbers give a valid count of 15 but
    # leave word boxes out, the 24 lines with that word are read (b-check-code-under-2-columns)
    words = [box(0, 50, 10 * i) for i in range(23)]
    crowd = box(0, 60, 400, cover={"code": 0.8})
    det = FakeDetection(words + [crowd])
    read, arranged = search.with_optional_words(det, [crowd], arrangements({23: 15, 24: 24}, leaves_out=True))
    assert read is det and arranged[3].count == 24
    # the same slots leaving no word box out are kept (a title of the other-text channel over a numbered list)
    read, arranged = search.with_optional_words(det, [crowd], arrangements({23: 15, 24: 24}))
    assert read.words == words and arranged[3].count == 15
    # and the slots are kept if the layout with the word has no larger valid count
    read, arranged = search.with_optional_words(det, [crowd], arrangements({23: 15, 24: 25}, leaves_out=True))
    assert read.words == words and arranged[3].count == 15
