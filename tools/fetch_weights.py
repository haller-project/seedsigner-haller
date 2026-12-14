#!/usr/bin/env python3
"""
Fetch the int16 weights the shipped blob is packed from, and check their SHA-256.

    python3 tools/fetch_weights.py [--out DIR] [--from DIR] [--manifest haller-weights.json]

The files and their SHA-256 are those listed in the manifest of the package,
src/seedsigner/resources/haller/haller-weights.json: `sources` gives the name and SHA-256 of each file,
`downloads` its address (an asset of the release of the Haller repository named by `release`).

--from DIR (or the environment variable HALLER_WEIGHTS_DIR): take the files from a local directory instead of
downloading them, for example a copy of the release assets. A file of DIR is used only if its SHA-256 is the
listed one.

The files are written to --out (default: haller-2-weights). A file that does not match its SHA-256 is never kept:
the script stops with an error. Python standard library only.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "src", "seedsigner", "resources", "haller", "haller-weights.json")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def listed(manifest: dict) -> dict:
    """ {file name: SHA-256} of the weight files the blob is packed from. """
    out = {}
    for part in manifest.get("sources", {}).values():
        out.update({k: v for k, v in part.items() if k.endswith(".npz") and isinstance(v, str)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="haller-2-weights", help="directory of the files (default: %(default)s)")
    ap.add_argument("--from", dest="local", default=os.environ.get("HALLER_WEIGHTS_DIR"),
                    help="local directory holding the files (default: $HALLER_WEIGHTS_DIR)")
    ap.add_argument("--manifest", default=MANIFEST, help="manifest listing the files (default: the shipped one)")
    o = ap.parse_args()
    with open(o.manifest) as f:
        manifest = json.load(f)
    files = listed(manifest)
    if not files:
        sys.exit(f"{o.manifest}: no .npz file listed under sources")
    os.makedirs(o.out, exist_ok=True)
    for name, expected in files.items():
        target = os.path.join(o.out, name)
        if os.path.exists(target) and sha256(target) == expected:
            print(f"{expected}  {name}  already there")
            continue
        partial = target + ".part"
        if o.local:
            source = os.path.join(o.local, name)
            if not os.path.exists(source):
                sys.exit(f"{source}: not found")
            shutil.copyfile(source, partial)
        else:
            url = manifest.get("downloads", {}).get(name)
            if not url:
                sys.exit(f"{name}: no address under downloads in {o.manifest}; use --from DIR")
            print(f"downloading {url}", flush=True)
            try:
                with urllib.request.urlopen(url, timeout=60) as r, open(partial, "wb") as f:
                    shutil.copyfileobj(r, f)
            except OSError as e:
                if os.path.exists(partial):
                    os.remove(partial)
                sys.exit(f"{url}: {e}\nThe release may not be published yet: get the files and use --from DIR.")
        digest = sha256(partial)
        if digest != expected:
            os.remove(partial)
            sys.exit(f"{name}: SHA-256 {digest}, {expected} expected; file removed")
        os.replace(partial, target)
        print(f"{digest}  {name}  OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
