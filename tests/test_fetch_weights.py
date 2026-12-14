"""
tools/fetch_weights.py: the weight files listed in the manifest of the package, taken from a local directory, kept
only when their SHA-256 is the listed one.
"""
import hashlib
import json
import os
import subprocess
import sys

TOOL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "fetch_weights.py")


def run(tmp_path, files: dict, listed: dict):
    local = tmp_path / "local"
    local.mkdir()
    for name, data in files.items():
        (local / name).write_bytes(data)
    manifest = tmp_path / "haller-weights.json"
    manifest.write_text(json.dumps({"sources": {"detector": dict(listed, detector_channels={"word": 0})}}))
    out = tmp_path / "out"
    p = subprocess.run([sys.executable, "-I", TOOL, "--manifest", str(manifest), "--from", str(local), "--out", str(out)],
                       capture_output=True, text=True)
    return p, out


def test_listed_files_are_copied(tmp_path):
    data = b"weights"
    p, out = run(tmp_path, {"a.npz": data}, {"a.npz": hashlib.sha256(data).hexdigest()})
    assert p.returncode == 0, p.stderr
    assert (out / "a.npz").read_bytes() == data


def test_a_wrong_file_is_not_kept(tmp_path):
    p, out = run(tmp_path, {"a.npz": b"other"}, {"a.npz": hashlib.sha256(b"weights").hexdigest()})
    assert p.returncode != 0 and "expected" in p.stderr
    assert not (out / "a.npz").exists() and not (out / "a.npz.part").exists()


def test_the_shipped_manifest_lists_both_weight_files():
    sys.path.insert(0, os.path.dirname(TOOL))
    import fetch_weights
    with open(fetch_weights.MANIFEST) as f:
        manifest = json.load(f)
    files = fetch_weights.listed(manifest)
    assert sorted(files) == ["haller-2-detector.npz", "haller-2-reader.npz"]
    assert all(manifest["downloads"][name].endswith("/" + name) for name in files)
