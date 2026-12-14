#!/usr/bin/env python3
"""
Reads images of handwritten seeds with the engine of this checkout, on a development machine, without a device
or a screen. Prints what the device would show after the reading: the status, the BIP39 checksum, the fingerprint
and the Word Check Code (WCC) lines, the words to review, and the time of the reading on this machine.

    python tools/read_image.py IMAGE [IMAGE...] [--show-words] [--json]

The page must be upright in the image (its EXIF orientation is applied): small slants and perspective are
followed, a page upside down or turned a quarter turn is not found. The image is read as given; the emulator
(docs/emulator.md) first pads it to the 4:3 frame of the camera, which can change the reading.
The words are hidden unless --show-words is given. Use test seeds only, never a real seed.
Setup: pip install -r requirements.txt && pip install -e . && make -C src/seedsigner/helpers/haller/native
"""
import argparse
import json
import sys
import time

from PIL import Image, ImageOps

from seedsigner.helpers import haller


def summary(reading: haller.Reading, show_words: bool) -> dict:
    out = {"status": reading.status.name,
           "confidence": reading.confidence.name if reading.confidence is not None else None,
           "failure": reading.failure.name if reading.failure is not None else None,
           "caveat": reading.caveat.name if reading.caveat is not None else None,
           "count": len(reading.words) or reading.found_count,
           "checksum_valid": reading.checksum_valid,
           "fingerprint": reading.fingerprint.name,
           "fingerprint_text": reading.fingerprint_text,      # the line as read
           # the fingerprint of the seed verified (the one written on the page); it can differ from the line as read
           "fingerprint_of_seed": haller.fingerprint_of(" ".join(reading.words)).hex() if reading.verified else None,
           "check_code": reading.check_code.name,
           "check_code_text": reading.check_code_text,
           "to_review": sorted(i + 1 for i in reading.doubtful),
           "review_optional": reading.review_optional}
    if show_words:
        out["words"] = list(reading.words)
        out["suggestions"] = {str(k + 1): w for k, w in reading.suggestions.items()}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", metavar="IMAGE")
    ap.add_argument("--show-words", action="store_true", help="print the words read (test seeds only)")
    ap.add_argument("--json", action="store_true", help="one JSON object per image")
    args = ap.parse_args(argv)
    haller.preload()
    status = 0
    for path in args.images:
        try:
            photo = ImageOps.exif_transpose(Image.open(path))   # the orientation of the camera, as a device has it
        except OSError as e:
            print(f"{path}: cannot open the image ({e.strerror or e})", file=sys.stderr)
            status = 1
            continue
        t0 = time.perf_counter()
        reading = haller.read(photo)
        s = summary(reading, args.show_words) | {"seconds": round(time.perf_counter() - t0, 3)}
        haller.settle()
        if args.json:
            print(json.dumps({"image": path} | s))
            continue
        print(path)
        for k, v in s.items():
            if v not in (None, [], {}):
                print(f"  {k}: {' '.join(v) if k == 'words' else v}")
    return status


if __name__ == "__main__":
    sys.exit(main())
