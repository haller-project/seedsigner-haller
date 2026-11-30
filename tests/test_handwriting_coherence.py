"""
    Numbers read that contradict the order of the words (numbers_contradict),
    and the cache of the networks shared by the searches of one photo.
"""
import pytest

np = pytest.importorskip("numpy")

from seedsigner.helpers.handwriting import numbers  # noqa: E402


def test_numbers_in_order_agree():
    order = list(range(12))
    assert not numbers.numbers_contradict([order], {k: k + 1 for k in range(12)})
    # one number misread: not enough
    assert not numbers.numbers_contradict([order], {0: 1, 1: 7, 2: 3, 3: 4})


def test_numbers_of_a_list_missing_its_first_words_contradict():
    # 21 lines read, the first five words missing: lines numbered from 6
    order = list(range(21))
    values = {k: k + 6 for k in range(3)} | {k: k + 5 for k in range(5, 12)}
    assert numbers.numbers_contradict([order], values)


def test_the_best_order_is_taken():
    by_columns, by_rows = [0, 1, 2, 3], [0, 2, 1, 3]
    values = {1: 3, 2: 2}
    assert not numbers.numbers_contradict([by_columns, by_rows], values)
    assert numbers.numbers_contradict([by_columns], values)


def test_no_number_read_no_contradiction():
    assert not numbers.numbers_contradict([[0, 1, 2]], {})


def test_a_crop_read_again_reuses_the_networks(monkeypatch):
    """ Two readers of the same crops (two searches of one photo) run the networks once per crop. """
    import seedsigner.helpers.handwriting as hw
    Image = pytest.importorskip("PIL.Image")
    ImageDraw = pytest.importorskip("PIL.ImageDraw")
    crops = []
    for i in range(3):
        im = Image.new("L", (120, 40), 235)
        ImageDraw.Draw(im).rectangle((10 + 20 * i, 10, 40 + 20 * i, 30), fill=30)
        crops.append(im)
    calls = []

    class Net:
        def log_probs(self, ink):
            calls.append(1)
            return np.zeros((8, 4))

    class Dec:
        words = ["abandon", "ability", "able", "about"]

        def scores(self, log_probs):
            return np.arange(4, dtype=float)

        def raw(self, log_probs, prefix_cost=0.0):
            return self.scores(log_probs), np.full(4, -np.inf)

    from seedsigner.helpers.handwriting import engine, reading
    monkeypatch.setattr(engine, "load_engine", lambda: (Net(), Dec()))
    monkeypatch.setattr(reading, "normalize_word", lambda crop: np.asarray(crop, np.float32))

    class Layout:
        def crop(self, k, variant):
            return crops[k]

    reading.clear_caches()
    for _ in range(2):
        reader = hw.LayoutReader(Layout())
        for k in range(3):
            reader.read(k, 0)
    assert len(calls) == 3
