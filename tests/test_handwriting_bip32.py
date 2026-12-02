"""
    The fingerprint of the BIP32 master key (fingerprint.seed_fingerprint, by the handwriting library with the
    primitives of libsecp256k1 and trezor-crypto, native/vendor/VENDOR.md): the official BIP39 test vectors (passphrase
    TREZOR: the seed and its fingerprint), the BIP32 test vectors (master fingerprints 3442193e and bd16bee5), and
    random seeds compared with embit. Random seeds only, never written anywhere.
"""
import ctypes
import json
import os
import secrets

import pytest

VECTORS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "handwriting_bip_vectors.json")


def library():
    from seedsigner.helpers.handwriting import native
    try:
        lib = native.load()
    except native.LibraryNotBuilt:
        pytest.skip("library not built")
    if not hasattr(lib, "hw_bip32_fingerprint"):
        pytest.skip("library without hw_bip32_fingerprint")
    return lib


def seed_fingerprint_c(seed: bytes) -> str:
    out = ctypes.create_string_buffer(4)
    assert library().hw_bip32_seed_fingerprint(seed, len(seed), None, out) == 0
    return out.raw.hex()


def test_official_vectors():
    from embit import bip32
    from seedsigner.helpers.handwriting.fingerprint import seed_fingerprint
    library()
    vectors = json.load(open(VECTORS))
    for v in vectors["bip39"]:
        seed = bytes.fromhex(v["seed"])
        expected = bip32.HDKey.from_seed(seed).my_fingerprint.hex()
        assert seed_fingerprint(v["mnemonic"].split(), "TREZOR") == expected
        assert seed_fingerprint_c(seed) == expected
    for seed_hex, fp in vectors["bip32_master_fingerprints_known"].items():
        assert seed_fingerprint_c(bytes.fromhex(seed_hex)) == fp
    for seed_hex in vectors["bip32_seeds"]:
        seed = bytes.fromhex(seed_hex)
        assert seed_fingerprint_c(seed) == bip32.HDKey.from_seed(seed).my_fingerprint.hex()


def test_random_seeds_as_embit():
    from embit import bip32, bip39
    from seedsigner.helpers.handwriting.fingerprint import seed_fingerprint
    library()
    for i in range(int(os.environ.get("HW_BIP32_SEEDS", "300"))):
        words = bip39.mnemonic_from_bytes(secrets.token_bytes([16, 20, 24, 28, 32][i % 5])).split()
        passphrase = "" if i % 3 else secrets.token_hex(4)
        expected = bip32.HDKey.from_seed(bip39.mnemonic_to_seed(" ".join(words), passphrase)).my_fingerprint.hex()
        assert seed_fingerprint(words, passphrase) == expected


def test_invalid_arguments():
    lib = library()
    out = ctypes.create_string_buffer(4)
    assert lib.hw_bip32_seed_fingerprint(b"\\0" * 8, 8, None, out) == -1     # a seed shorter than 16 bytes
    assert lib.hw_bip32_fingerprint(b"abandon", 7, b"x" * 2000, 2000, None, out) == -1   # passphrase too long
