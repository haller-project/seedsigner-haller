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

## Steps

A release tags a commit of the published `handwritten-seed` branch. The
script `tools/release.sh` checks and tags; it publishes only with
`--publish`.

1. **Prepare** in a commit on the branch: `releases/VERSION/NOTES.md` (the
   text of the GitHub release, in English, naming the model it embeds as in
   `haller-weights.json`, e.g. `haller-2.1`, with no `TBD`), and any change of
   the README. The model release must already be public, with `"published":
   true` in `src/seedsigner/resources/haller/haller-weights.json`, so that the
   download addresses of the manifest work.
2. **Publish the branch** with the usual branch push, without tags. Then
   `git fetch`.
3. **Tag locally**:

   ```bash
   tools/release.sh VERSION --dry-run
   tools/release.sh VERSION
   ```

   The script checks the version (`<upstream>-haller.<n>`, `<upstream>` being
   the `version` of `pyproject.toml`), a clean working tree, the notes, the
   manifest, that the tag exists neither locally nor on the remote, and that
   the commit to tag is the head of `REMOTE/handwritten-seed` (default remote
   `origin`, whose URL must be the one of `haller-project/seedsigner-haller`),
   with the tree of `HEAD`, the identity of `git config` and UTC dates, and
   that `haller-2.bin` matches the manifest. It creates the annotated tag,
   dated like the tagged commit, whose message names the model and the
   SHA-256 of `haller-2.bin`. It publishes nothing.
4. **Publish, only with the maintainer's approval**:

   ```bash
   HALLER_FORK_PUBLISH_APPROVED=VERSION tools/release.sh VERSION --publish
   ```

   It pushes the tag alone (`refs/tags/VERSION`) and creates the GitHub
   release with the notes of the tagged commit (`gh`, or the client named by
   `GH`, logged in to an account that may create releases; the script checks
   it before pushing the tag). No binary is attached: the weights are attached to the model
   release, and an OS image is published by `seedsigner-os`.
5. **Check** the release page, the tag on the remote, and
   `python3 tools/fetch_weights.py` in a fresh clone of the tag.
