#!/usr/bin/env python3
"""
Reads a photo of a handwritten seed with the engine of this checkout, on a development machine, without a device
or a screen. Prints what the device would show after the reading: the status, the BIP39 checksum, the fingerprint
and the Word Check Code (WCC) lines, the words to review, and the time of the reading on this machine.

    python tools/read_photo.py PHOTO [PHOTO...] [--show-words] [--json]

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
           "fingerprint_text": reading.fingerprint_text,
           "check_code": reading.check_code.name,
           "check_code_text": reading.check_code_text,
           "to_review": sorted(i + 1 for i in reading.doubtful),
           "review_optional": reading.review_optional}
    if show_words:
        out["words"] = list(reading.words)
        out["suggestions"] = {str(k + 1): w for k, w in reading.suggestions.items()}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--show-words", action="store_true", help="print the words read (test seeds only)")
    ap.add_argument("--json", action="store_true", help="one JSON object per photo")
    args = ap.parse_args(argv)
    haller.preload()
    for path in args.photos:
        photo = ImageOps.exif_transpose(Image.open(path))   # the orientation of the camera, as a device has it
        t0 = time.perf_counter()
        reading = haller.read(photo)
        s = summary(reading, args.show_words) | {"seconds": round(time.perf_counter() - t0, 3)}
        haller.settle()
        if args.json:
            print(json.dumps({"photo": path} | s))
            continue
        print(path)
        for k, v in s.items():
            if v not in (None, [], {}):
                print(f"  {k}: {' '.join(v) if k == 'words' else v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
