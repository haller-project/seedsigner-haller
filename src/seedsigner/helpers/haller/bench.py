"""
    What the benches, the tests and the tools of the training need beside the public API (see haller.h). Never imported by the views or the screens: it reads the engine through libhaller_tools.so, built by
    `make tools` and never shipped.

        bench = Bench()                                   # the weights of the package, or Bench("other.bin")
        bench.set(ZOOM_SHARE=0.4)                         # a setting of the harness (hw_settings_default.c)
        record = bench.read_record(photo)                 # the record of a reading, as the benches write it

        python -m seedsigner.helpers.haller.bench pack DETECTOR.npz READER.npz MANIFEST.json OUT.bin
            the weights blob of an engine (HWB1, read in place by haller_model_open) from the int16 weights of the
            training: the reader and the detector, the BIP39 prefix tree, the channels and the height factor of the
            detector from MANIFEST (a haller-weights.json, keys detector_channels and detector_height_factor under
            sources.detector, or at its top level); its SHA-256 entered in haller-weights.json beside OUT.bin
            (written from MANIFEST when there is none). Prints the SHA-256 of the sources and of the blob, each
            compared with the one MANIFEST lists under the same file name. Needs numpy (pip install numpy, or the
            extra "tools": pip install -e .[tools]).
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import struct
import sys

from PIL import Image

from . import RESOURCES, WEIGHTS, Engine, Status, _check, _host_fingerprint, _native, _reading, fingerprint_of

TOOLS_LIBRARY = "libhaller_tools.so"
# the ink strip of the reader (native/handwriting.h HW_INPUT_HEIGHT; at most 256 columns, room left for more)
_WORD_INK_HEIGHT = 32
_WORD_INK_CAPACITY = 32 * 1024


# ---------------------------------------------------------------- settings of the harness

def _settings_structure() -> type:
    """ The ctypes mirror of hw_settings (native/hw_settings.h): fields double, int, double[n] and double[n][m]. """
    with open(os.path.join(_native.NATIVE, "hw_settings.h")) as f:
        body = f.read().split("typedef struct {", 1)[1].split("} hw_settings;", 1)[0]
    body = re.sub(r"/\*.*?\*/", "", body, flags=re.S)
    fields = []
    for kind, name, dims in re.findall(r"\b(double|int)\s+(\w+)((?:\[\d+\])*)\s*;", body):
        t = ctypes.c_double if kind == "double" else ctypes.c_int
        for n in reversed([int(d) for d in re.findall(r"\[(\d+)\]", dims)]):
            t = t * n
        fields.append((name, t))
    return type("Settings", (ctypes.Structure,), {"_fields_": fields})


Settings = _settings_structure()


def _value(v):
    if isinstance(v, ctypes.Array):
        return [_value(x) for x in v]
    return v


# ---------------------------------------------------------------- the bench

class Bench(Engine):
    """
        The engine on the weights `path` (default: those of the package) through the tools `library` (a variant of
        other memory sizes: Makefile, make variant): the settings of
        its context may be changed (set), each reading counts the seeds compared with a fingerprint, and gives the
        probability of its seed and of each word (analysis).
    """

    def __init__(self, path: str = os.path.join(RESOURCES, WEIGHTS), library: str = TOOLS_LIBRARY):
        super().__init__(path, library)
        lib = self.lib
        lib.haller_tools_settings.restype, lib.haller_tools_settings.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
        lib.haller_tools_settings_size.restype = ctypes.c_size_t
        lib.haller_tools_analysis.restype = ctypes.c_int
        lib.haller_tools_analysis.argtypes = [ctypes.c_void_p] * 4
        if lib.haller_tools_settings_size() != ctypes.sizeof(Settings):
            raise RuntimeError("native/hw_settings.h does not match the library: build it again (make tools)")
        self.overrides: dict = {}
        self.fingerprints = 0

        @_native.FINGERPRINT_FN
        def counted(mnemonic, length, out, user):
            self.fingerprints += 1
            return _host_fingerprint(mnemonic, length, out, user)
        self._fingerprint = counted

    def prepare(self, ctx: ctypes.c_void_p):
        """ The fingerprints of the host counted, the settings changed by set(). """
        self.lib.haller_set_fingerprint(ctx, self._fingerprint, None)
        s = Settings.from_address(self.lib.haller_tools_settings(ctx))
        for name, v in self.overrides.items():
            if isinstance(v, (list, tuple)):
                target = getattr(s, name)
                for i, x in enumerate(v):
                    if isinstance(x, (list, tuple)):
                        for j, y in enumerate(x):
                            target[i][j] = y
                    else:
                        target[i] = x
                if hasattr(s, name + "_count"):
                    setattr(s, name + "_count", len(v))
            else:
                setattr(s, name, v)

    def settings(self) -> dict:
        """ The settings of a context, by name (the fields of hw_settings). """
        with self.lock, self.context() as ctx:
            s = Settings.from_address(self.lib.haller_tools_settings(ctx))
            return {name: _value(getattr(s, name)) for name, _ in Settings._fields_}

    def set(self, **overrides):
        """ Settings changed for the next readings, by field of hw_settings (ZOOM_SHARE or zoom_share); the others
        back to their default. A list sets an array (and its count, for the arrays that have one). """
        overrides = {k.lower(): v for k, v in overrides.items()}
        unknown = [k for k in overrides if k not in dict(Settings._fields_)]
        if unknown:
            raise KeyError(f"no such setting: {', '.join(unknown)}")
        self.overrides = overrides

    def read(self, photo: Image.Image, words: int | None = None):
        """ (the Reading of `photo`, its raw result) as haller.read(photo, words=words) gives it, crops of the words
            left out. """
        gray = photo.convert("L")
        width, height = gray.size
        r = _native.Result()
        self.fingerprints = 0
        no_progress = _native.PROGRESS_FN(lambda p, u: None)
        with self.lock, self.context(width, height) as ctx:
            if words is None:
                error = self.lib.haller_read(ctx, gray.tobytes(), width, height, width, no_progress, None,
                                             ctypes.byref(r))
            else:
                error = self.lib.haller_read_words(ctx, gray.tobytes(), width, height, width, words, no_progress, None,
                                                   ctypes.byref(r))
            _check(self.lib, error)
        return _reading(self, r, ()), r

    def analysis(self, r: _native.Result) -> tuple[float, list[float]]:
        """ (probability of the seed of `r` given its readings and the checksum, probability of each word). """
        probability = ctypes.c_double()
        words = (ctypes.c_double * _native.MAX_WORDS)()
        with self.lock, self.context() as ctx:
            _check(self.lib, self.lib.haller_tools_analysis(ctx, ctypes.byref(r), ctypes.byref(probability), words))
        return probability.value, list(words[:r.count])

    def word_ink(self, crop):
        """
            The ink strip the reader reads for `crop` (a gray image, numpy uint8 array or PIL image) taken as one word
            box, as the engine makes it (line found, ruled lines removed, height normalized): a numpy array of
            input height x width uint8, or None when the crop holds no ink. Used to cut reader training strips
            exactly as the engine cuts them (needs numpy).
        """
        import numpy as np
        a = np.ascontiguousarray(np.asarray(crop.convert("L") if isinstance(crop, Image.Image) else crop, np.uint8))
        if a.ndim != 2:
            raise ValueError("word_ink: a gray image is needed")
        f = self.lib.haller_tools_word_ink
        f.restype = ctypes.c_int
        f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
        out = np.zeros(_WORD_INK_CAPACITY, np.uint8)
        width = f(self.model, a.ctypes.data, a.shape[1], a.shape[0], out.ctypes.data, out.size)
        if width < 0:
            _check(self.lib, width)
        if width == 0:
            return None
        return out[:_WORD_INK_HEIGHT * width].reshape(_WORD_INK_HEIGHT, width).copy()

    def read_record(self, photo: Image.Image, words: int | None = None) -> dict:
        """
            The record of a reading written by the benches of the project: status (checksum analysis:
            "valid", "uncertain", "invalid", or "not_found"), count, words (the words read), verified, fingerprint
            and fingerprint_text (the fingerprint line), level (Status, 1 to 4), confidence (the level without the
            fingerprint), probability (probability of the seed), min_word_probability (least probability of a
            word), uncertain (number of uncertain words), review_optional, check_code and check_code_text (the Word
            Check Code line), caveat (Caveat name or None), seeds_compared (seeds whose fingerprint was computed);
            error and found when the seed is not found. With `words` (haller.read(words=n), no checksum): status
            "words" ("uncertain" if a word is uncertain) instead of "valid" or "invalid".
        """
        reading, r = self.read(photo, words)
        words_only = words is not None
        out = dict(seeds_compared=self.fingerprints)
        if reading.status is Status.NOT_FOUND:
            return dict(out, status="not_found", count=0, words=[], verified=False, error=reading.failure.name,
                        found=reading.found_count)
        probability, words = self.analysis(r)
        line = {2: "verified", 3: "mismatch"}
        out.update(
            status=("uncertain" if reading.doubtful else "words") if words_only
            else "invalid" if not reading.checksum_valid else "uncertain" if reading.doubtful else "valid",
            count=len(reading.words), words=list(reading.words), verified=reading.verified,
            fingerprint=line.get(reading.fingerprint), fingerprint_text=reading.fingerprint_text,
            level=int(reading.status), confidence=int(reading.confidence), probability=probability,
            min_word_probability=min(words), uncertain=len(reading.doubtful),
            review_optional=reading.review_optional, check_code={2: "match", 3: "mismatch"}.get(reading.check_code),
            check_code_text=reading.check_code_text, caveat=reading.caveat.name if reading.caveat else None)
        return out


def seed_fingerprint(words) -> str:
    """ The fingerprint of a seed as written on a backup: 8 hexadecimal digits. """
    return fingerprint_of(" ".join(words)).hex()


# ---------------------------------------------------------------- the weights blob

ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"   # the classes of the reader after the blank
ABBREVIATION_LETTERS = 4                           # a word of more letters may be written as its first four
CHANNEL_NAMES = ("word", "number", "card", "height", "card_kernel", "link", "fingerprint", "code", "other_text")


def _prefix_tree(words: list[str]) -> tuple[list[int], list[int], list[int]]:
    """ (parent, letter, node of each word) of the prefix tree of `words`, a parent before its children, 0 the root,
        letters by their class (1 + index in ALPHABET). """
    index, parent, letter = {"": 0}, [0], [0]
    for prefix in sorted({w[:i] for w in words for i in range(1, len(w) + 1)}, key=lambda s: (len(s), s)):
        index[prefix] = len(parent)
        parent.append(index[prefix[:-1]])
        letter.append(ALPHABET.index(prefix[-1]) + 1)
    return parent, letter, [index[w] for w in words]


def entries(detector: str, reader: str, manifest: str) -> list[tuple[str, bytes]]:
    import numpy as np
    out = []
    for prefix, path in (("D.", detector), ("R.", reader)):
        with np.load(path) as w:
            for k in w.files:
                out.append((prefix + k, np.ascontiguousarray(w[k]).tobytes()))
    with open(manifest) as f:
        return out + table_entries(json.load(f))


def table_entries(manifest: dict) -> list[tuple[str, bytes]]:
    """ The entries of the blob that are not weights: the BIP39 prefix tree, the abbreviations, the word list, the
        channels and the height factor of the detector. """
    lib = _native.load()
    words = [lib.haller_bip39_word(i).decode() for i in range(2048)]
    abbreviable = [i for i, w in enumerate(words) if len(w) > ABBREVIATION_LETTERS]
    parent, letter, word_end = _prefix_tree(words + [words[i][:ABBREVIATION_LETTERS] for i in abbreviable])
    m = detector_manifest(manifest)
    channels = m["detector_channels"]
    return [("trie_parent", struct.pack(f"<{len(parent)}i", *parent)),
            ("trie_letter", struct.pack(f"<{len(letter)}h", *letter)),
            ("trie_word_end", struct.pack(f"<{len(word_end)}i", *word_end)),
            ("abbrev", struct.pack(f"<{len(abbreviable)}i", *abbreviable)),
            ("words", "\n".join(words).encode()),
            ("channels", struct.pack("<9i", *(channels.get(n, -1) for n in CHANNEL_NAMES))),
            ("height_factor", struct.pack("<d", float(m["detector_height_factor"])))]


def detector_manifest(m: dict) -> dict:
    """ The keys detector_channels and detector_height_factor of a manifest: under sources.detector in the
        haller-weights.json of a package, or at the top level of an older source manifest. """
    detector = m.get("sources", {}).get("detector", {})
    found = detector if "detector_channels" in detector else m
    if "detector_channels" not in found:
        raise KeyError("the manifest has no detector_channels (at its top level or under sources.detector)")
    return {"detector_channels": found["detector_channels"],
            "detector_height_factor": found.get("detector_height_factor", 1.0)}


def unpack(blob: bytes) -> list[tuple[str, bytes]]:
    """ The entries of a blob HWB1, as pack takes them. """
    if blob[:4] != b"HWB1":
        raise ValueError("not a blob HWB1")
    n, = struct.unpack_from("<I", blob, 4)
    out = []
    for i in range(n):
        name, at, length = struct.unpack_from("<40sII", blob, 8 + 48 * i)
        out.append((name.rstrip(b"\0").decode(), blob[at:at + length]))
    return out


def pack(items: list[tuple[str, bytes]]) -> bytes:
    """ The blob HWB1: "HWB1", the number of entries (uint32), one row of 48 bytes per entry (name of at most 39 bytes
        padded with NUL to 40, offset and length as uint32), each array on a multiple of 16 bytes. Little-endian. """
    head = 8 + 48 * len(items)
    at = (head + 15) // 16 * 16
    table, data = [], []
    for name, value in items:
        if len(name.encode()) >= 40:
            raise ValueError(f"name too long: {name}")
        table.append(struct.pack("<40sII", name.encode(), at, len(value)))
        pad = -len(value) % 16
        data.append(value + b"\0" * pad)
        at += len(value) + pad
    return b"HWB1" + struct.pack("<I", len(items)) + b"".join(table) + b"\0" * (-head % 16) + b"".join(data)


def write_blob(detector: str, reader: str, manifest: str, out: str) -> list[str]:
    """ The blob written to `out` and its SHA-256 entered in the manifest of its directory (haller-weights.json,
        started from `manifest` when the directory has none), with the SHA-256 of the weights it was packed from.
        Returns one line per file: its SHA-256 and whether it is the one `manifest` lists under its name. """
    blob = pack(entries(detector, reader, manifest))
    with open(out, "wb") as f:
        f.write(blob)
    with open(manifest) as f:
        source = json.load(f)
    listed = os.path.join(os.path.dirname(os.path.abspath(out)), "haller-weights.json")
    if os.path.exists(listed):
        with open(listed) as f:
            m = json.load(f)
    else:
        m = {k: source[k] for k in ("version", "release", "published", "downloads") if k in source}
    expected = dict(source.get("weights", {}))
    for part in source.get("sources", {}).values():
        expected.update({k: v for k, v in part.items() if isinstance(v, str)})
    digests = {os.path.basename(detector): _sha256(detector), os.path.basename(reader): _sha256(reader),
               os.path.basename(out): hashlib.sha256(blob).hexdigest()}
    m.setdefault("weights", {})[os.path.basename(out)] = digests[os.path.basename(out)]
    m["sources"] = dict(detector={os.path.basename(detector): digests[os.path.basename(detector)],
                                  **detector_manifest(source)},
                        reader={os.path.basename(reader): digests[os.path.basename(reader)]})
    m["packed_by"] = "python -m seedsigner.helpers.haller.bench pack"
    with open(listed, "w") as f:
        json.dump(m, f, indent=2)
    report = []
    for name, digest in digests.items():
        known = expected.get(name)
        state = "not listed in the manifest" if known is None else ("as listed" if known == digest else
                                                                     f"DIFFERS from the manifest ({known})")
        report.append(f"{digest}  {name}  {state}")
    return report


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


if __name__ == "__main__":
    if len(sys.argv) != 6 or sys.argv[1] != "pack":
        sys.exit(__doc__)
    missing = [p for p in sys.argv[2:5] if not os.path.isfile(p)]
    if missing:
        sys.exit("pack: file not found: " + ", ".join(missing))
    os.makedirs(os.path.dirname(os.path.abspath(sys.argv[5])), exist_ok=True)
    print("\n".join(write_blob(*sys.argv[2:6])))
