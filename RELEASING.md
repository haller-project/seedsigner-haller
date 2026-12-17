# Releasing seedsigner-haller

This fork of SeedSigner adds the reading of handwritten seeds with the Haller
model. It has its own releases, separate from the model's.

## Version numbers

Each component of the project has its own version number.

| Component | Repository | Version |
|---|---|---|
| Model (weights, reading results) | [haller-project/haller](https://github.com/haller-project/haller) | `haller-N[.M]`, e.g. `haller-2`, `haller-2.1` |
| This fork | haller-project/seedsigner-haller | upstream SeedSigner version + own counter: `<upstream>-haller.<n>`, e.g. `0.8.7-haller.1`, `0.8.7-haller.2` |
| SeedSigner OS images | [haller-project/seedsigner-os](https://github.com/haller-project/seedsigner-os) | the number of the fork release they embed, e.g. `0.8.7-haller.2` |

Rules for this fork:

- `<upstream>` is the SeedSigner release the fork is based on. The fork
  currently starts from SeedSigner `0.8.7` (the `version` of
  `pyproject.toml`), with one later upstream commit of `dev`. When the fork
  is rebased on a newer upstream release, `<upstream>` changes and the
  counter starts again at 1.
- `<n>` increases by one for each release of the fork. A change of screens,
  flows or integration engine bumps only this counter; it does not change the
  model version.
- Embedding a new model (a new `version` in
  `src/seedsigner/resources/haller/haller-weights.json`) is also a new fork
  release.
- The notes of every release name the model it embeds, for example "reads
  with the Haller-2 weights, `haller-2`".
- An OS image takes the number of the fork release it embeds. An OS image is
  never published for a fork commit that has no release.
- A published tag is never moved or deleted. A mistake is fixed by a new
  release.

Every release, of any component, needs the maintainer's approval. Branch
pushes never carry tags.
