"""
    The weights blob "HWB1" read in place by haller_model_open (haller.h): the detector (D.<array>), the reader
    (R.<array>), the prefix tree of the BIP39 dictionary (full words then abbreviated forms, as decoder.Decoder builds
    it), the word of each abbreviated form, the word list and the channels of the detector.

    Layout: "HWB1", the number of entries (uint32), then one row of 48 bytes per entry (name of at most 39 bytes, NUL
    padded to 40, offset and length as uint32), each array starting on a multiple of 16 bytes. Little-endian.
    height_factor (float64): the factor of the height map of the detector (detector_height_factor of the manifest);
    a blob without it reads as 1.

    python -m seedsigner.helpers.haller.blob OUT.bin
"""
import io
import struct
import sys

import numpy as np

CHANNEL_NAMES = ("word", "number", "card", "height", "card_kernel", "link", "fingerprint", "code", "other_text")


def entries() -> list:
    from ..handwriting import decoder, detector, native, word_model
    out = []
    for prefix, path in (("D.", detector.DETECTOR_PATH), ("R.", word_model.MODEL_PATH)):
        with np.load(io.BytesIO(native.read_weights(path))) as w:
            for k in w.files:
                out.append((prefix + k, np.ascontiguousarray(w[k]).tobytes()))
    d = decoder.Decoder()
    parent, letter, word_end = (np.ctypeslib.as_array(a) for a in d.trie.arrays)
    out += [("trie_parent", parent.astype("<i4").tobytes()), ("trie_letter", letter.astype("<i2").tobytes()),
            ("trie_word_end", word_end.astype("<i4").tobytes()),
            ("abbrev", d.abbreviable.astype("<i4").tobytes()),
            ("words", "\n".join(d.words).encode())]
    ch = detector.channels()   # -1: a channel the detector does not give
    out.append(("channels", np.array([-1 if getattr(ch, n) is None else getattr(ch, n) for n in CHANNEL_NAMES],
                                     "<i4").tobytes()))
    out.append(("height_factor", np.array([detector.height_factor()], "<f8").tobytes()))
    return out


def pack(items: list = None) -> bytes:
    items = entries() if items is None else items
    head = 8 + 48 * len(items)
    pos = (head + 15) // 16 * 16
    table, data = [], []
    for name, value in items:
        if len(name.encode()) >= 40:
            raise ValueError(f"name too long: {name}")
        table.append(struct.pack("<40sII", name.encode(), pos, len(value)))
        pad = (len(value) + 15) // 16 * 16 - len(value)
        data.append(value + b"\0" * pad)
        pos += len(value) + pad
    return (b"HWB1" + struct.pack("<I", len(items)) + b"".join(table) + b"\0" * ((head + 15) // 16 * 16 - head)
            + b"".join(data))


if __name__ == "__main__":
    with open(sys.argv[1], "wb") as f:
        f.write(pack())
