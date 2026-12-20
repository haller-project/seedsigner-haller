# seedsigner-haller 0.8.7-haller.1

The first release of seedsigner-haller, a fork based on SeedSigner 0.8.7 that
loads a seed by scanning its handwritten words. It reads with the Haller-2.1
weights, `haller-2.1`
([model release](https://github.com/haller-project/haller/releases/tag/haller-2.1)).

**Status: proof of concept.** Handwritten seeds are disabled by default
(Settings → Advanced → "Handwritten seeds"). Use test seeds only: this is
new, unaudited software. Haller saves you typing your words; it never
replaces reading them. Compare every word read with your paper. The review
becomes optional, in one click, only when the BIP39 checksum, the
fingerprint and the Word Check Code (WCC) all agree, and it stays
recommended even then. The WCC
([specification](https://hallerseed.org/spec.html)) is six letters computed
from the words: keep it as secret as the words.

## What it does

- **Scan written seed**: point the camera at your words, written on paper or
  on a seed card, in capitals (recommended) or lowercase. The fork reads the
  12 or 24 words, then shows each word for review.
- **Verified** only when the master key fingerprint (BIP32, 8 hexadecimal
  digits, without a passphrase) written on the page is read and matches the
  words. Writing the fingerprint and the WCC is recommended, not required.
- **Calculate the last word from scanned words** (Tools → "Calc 12th/24th
  word" → "Scan written words"): scan the first 11 or 23 words, then choose
  the last word as in SeedSigner.

## Changes since the Haller-2 weights

The branch shipped the Haller-2 weights before this first release. Since
then:

- **Haller-2.1 weights**: the Haller-2 reader fine-tuned on synthetic images
  of words stamped into metal plates. On web photos of real stamped plates,
  with each seed word cropped at its known position, without the word
  detector, it reads 57.1 % of the seed words instead
  of 48.1 % (13 sources); reading whole plates end to end, 35.3 % of the
  words instead of 28.9 % (17 sources), and no whole metal seed was read
  exactly. On paper, the difference from Haller-2 is not significant (62
  exact seeds instead of 64 on 98 test photos). The measurements are in the
  [evaluation report](https://github.com/haller-project/haller/blob/haller-2.1/releases/haller-2.1/EVALUATION.md).
- **Losses of Haller-2.1**: on metal plates, text that is not a BIP39 word
  (a brand, `KEYS`, `SATS`) is more often read as the nearest BIP39 word,
  sometimes with a score high enough to be shown as sure; on the one real
  plate written with 4-letter abbreviations, it reads 77.8 % of the words
  instead of 98.1 %. Compare every word with your plate.
- **Cards cut where the photo ends**: a card cut by the edge of the photo,
  inside a larger picture, could give part of a 24-word card as a valid
  12-word seed shown as sure. Such a reading is now uncertain or low trust,
  and three regression cases cover it. A 12-word seed written on a 24-word
  card keeps its trust.

## Verify the weights

`src/seedsigner/resources/haller/haller-2.bin` has the SHA-256
`6e2a7f0e70fdaac5cdd4320dc10545e65afa1dd19acb7f5606beaf7ff3e7c161`, the
`haller-2.bin` of the model release. `python3 tools/fetch_weights.py`
downloads the two weight files of the model release and checks their
SHA-256; the
[build recipes](https://github.com/haller-project/seedsigner-haller/blob/0.8.7-haller.1/docs/haller_build_recipes.md#2-weights-blob-from-the-trained-weights)
pack them again into the same `haller-2.bin`, bit for bit.

## Devices

- **Raspberry Pi Zero**: build a microSD image with the
  [Haller fork of SeedSigner OS](https://github.com/haller-project/seedsigner-os)
  (its build script takes `--app-commit-id`: give it the commit of the tag
  `0.8.7-haller.1`), or install by hand
  ([recipe](https://github.com/haller-project/seedsigner-haller/blob/0.8.7-haller.1/docs/haller_build_recipes.md#3-raspberry-pi-zero)).
  No OS image is attached to this release. The haller-2.1 weights have not
  yet run on a Raspberry Pi Zero: the reading time there is expected to stay
  that of Haller-2, not measured.
- **ESP32-P4** (Waveshare ESP32-P4-WIFI6-Touch-LCD-4.3): the MicroPython
  application, built with `tools/esp32p4/`
  ([recipe](https://github.com/haller-project/seedsigner-haller/blob/0.8.7-haller.1/docs/haller_build_recipes.md#4-esp32-p4)).
  Built from this release with that recipe, the firmware read the 16
  demonstration pages of the board with the same status and the same
  number of words as on x86, in 5.24 s per page on average (5.20 s for the
  previous firmware with the Haller-2 weights).
- **PC**: the [emulator](https://github.com/haller-project/seedsigner-haller/blob/0.8.7-haller.1/docs/emulator.md).

How it works, its limits and its threat model:
[Handwritten seeds](https://github.com/haller-project/seedsigner-haller/blob/0.8.7-haller.1/docs/handwritten_seeds.md).
