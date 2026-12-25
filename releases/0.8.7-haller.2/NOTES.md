# seedsigner-haller 0.8.7-haller.2

A correction for the ESP32-P4.

- **ESP32-P4: if you built a firmware from 0.8.7-haller.1 or earlier, build it
  again from this release and flash it to your board.** Run
  `git fetch origin --tags`, then `git checkout 0.8.7-haller.2` in your clone
  of this repository, and follow the
  [ESP32-P4 recipe](https://github.com/haller-project/seedsigner-haller/blob/0.8.7-haller.2/docs/haller_build_recipes.md#4-esp32-p4).
- **Raspberry Pi Zero or PC: nothing to do.** The corrected code is not compiled
  there, and the reader is the same as in 0.8.7-haller.1.

It reads with the Haller-2.1 weights, `haller-2.1`
([model release](https://github.com/haller-project/haller/releases/tag/haller-2.1)),
the same as 0.8.7-haller.1.

**Status: proof of concept.** Handwritten seeds are disabled by default
(Settings → Advanced → "Handwritten seeds"). Use test seeds only: this is
new, unaudited software. Haller saves you typing your words; it never
replaces reading them. Compare every word read with your paper.

## What was wrong

On the ESP32-P4, an ordinary load that closely follows a vector store can
return what the memory held before the store. I established this by
measurement, on one board, chip revision v3.2; other revisions were not
tested, and I found no vendor document that describes it. The vector code of
the engine stored sums and read them back in this way, so the network that
reads the words could compute an output from an old value.

## What it could do

- Internal values of a reading could differ from those of a PC. In my
  repeated readings of the 16 demonstration pages with the engine of
  0.8.7-haller.1, no word, status, fingerprint or Word Check Code changed.
  This is no bound for other pages: a changed word is possible in principle.
- How often it happens depends on the compiled firmware: a rate measured on
  mine does not hold for yours.
- "Verified" still means that the fingerprint computed from the words (BIP32)
  matches the one read on the page: the fault does not touch this
  computation. A page without a fingerprint has no such protection: compare
  every word.

## What changed

- **Engine, ESP32-P4 only**: these sums are now read through registers, never
  through memory. With one FreeRTOS setting changed (the watchpoint at the end
  of the stack turned off), which makes the fault frequent, the complete result
  (every internal value, not only the words) differed from that of a PC in 28
  of 112 readings of the 16 demonstration pages with the previous engine, and
  in 0 of 119 with the corrected one. The words, status, fingerprint and Word
  Check Code were those of the PC in all of them.
- With the normal settings, the corrected firmware gave the complete result of
  a PC in all 512 readings of these pages, in 5.17 s per page on average. The
  firmware with the previous engine showed no difference with these settings
  either (189 readings, 5.23 s per page; the notes of 0.8.7-haller.1 give
  5.24 s, from an earlier series). Earlier firmwares with the same vector code
  gave a different internal result in 1 of 198 readings, with the same words and
  status; I could not reproduce it. This fault can explain it; I have not
  proven that it does. Treat the fault as rare with these settings, not absent.
- **Test**: a new test checks the source for a vector store that no barrier
  follows. A PC cannot show the fault itself.
- **Documentation**: it says what was measured on the board, and no longer
  claims the same bits there as on a PC.
- **README**: it links to the
  [ready-made microSD image](https://github.com/haller-project/seedsigner-os/releases/tag/0.8.7-haller.1)
  for the Raspberry Pi Zero, a test image that I have started only in an
  emulator. That image carries the number 0.8.7-haller.1; the fault does not
  affect it, and there is no new image for this release.

## Verify the weights

`src/seedsigner/resources/haller/haller-2.bin` has the SHA-256
`6e2a7f0e70fdaac5cdd4320dc10545e65afa1dd19acb7f5606beaf7ff3e7c161`, the
`haller-2.bin` of the model release.

How the reader works, its limits and its threat model:
[Handwritten seeds](https://github.com/haller-project/seedsigner-haller/blob/0.8.7-haller.2/docs/handwritten_seeds.md).
What the reader does and its measurements:
[notes of 0.8.7-haller.1](https://github.com/haller-project/seedsigner-haller/releases/tag/0.8.7-haller.1).
