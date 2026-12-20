#!/bin/bash
# Release of seedsigner-haller (RELEASING.md, "Steps").
#   tools/release.sh VERSION [--dry-run]     checks, then the annotated tag VERSION created locally; publishes nothing
#   tools/release.sh VERSION --publish       pushes the tag alone and creates the GitHub release; needs
#                                            HALLER_FORK_PUBLISH_APPROVED=VERSION (the maintainer's approval)
# Environment: REMOTE (default origin; its URL must be the one of REPO), BRANCH (default handwritten-seed),
# REPO (default haller-project/seedsigner-haller), GH (default gh, a client logged in to an account that may
# create releases on REPO). The tag carries the date of the tagged commit, not the time it is made.
set -euo pipefail
VERSION=${1:?usage: tools/release.sh VERSION [--dry-run|--publish]}
MODE=${2:-tag}
REMOTE=${REMOTE:-origin}; BRANCH=${BRANCH:-handwritten-seed}; REPO=${REPO:-haller-project/seedsigner-haller}
GH=${GH:-gh}
die() { echo "release: error: $*" >&2; exit 1; }
info() { echo "release: $*"; }
cd "$(git rev-parse --show-toplevel)"
NOTES=releases/$VERSION/NOTES.md
URL=$(git remote get-url "$REMOTE" 2>/dev/null) || die "no remote $REMOTE"
[[ "$URL" =~ [:/]${REPO}(\.git)?$ ]] || die "remote $REMOTE ($URL) is not $REPO"
MANIFEST=src/seedsigner/resources/haller/haller-weights.json

[[ "$VERSION" =~ ^([0-9]+\.[0-9]+\.[0-9]+)-haller\.[1-9][0-9]*$ ]] || die "VERSION must be <upstream>-haller.<n>"
UPSTREAM=${BASH_REMATCH[1]}

if [ "$MODE" = --publish ]; then
    [ "${HALLER_FORK_PUBLISH_APPROVED:-}" = "$VERSION" ] || die "set HALLER_FORK_PUBLISH_APPROVED=$VERSION once the maintainer has approved the release"
    [ "$(git cat-file -t "refs/tags/$VERSION" 2>/dev/null)" = tag ] || die "no annotated tag $VERSION (run without --publish first)"
    COMMIT=$(git rev-parse "$VERSION^{commit}")
    git fetch -q "$REMOTE" "refs/heads/$BRANCH"
    git merge-base --is-ancestor "$COMMIT" FETCH_HEAD || die "the commit of $VERSION is not on $REMOTE/$BRANCH"
    git show "$COMMIT:$NOTES" > /dev/null 2>&1 || die "$NOTES is not in the tagged commit"
    "$GH" repo view "$REPO" > /dev/null || die "$GH cannot reach $REPO (log in, or set GH)"
    T=$(mktemp); trap 'rm -f "$T"' EXIT
    git show "$COMMIT:$NOTES" > "$T"
    info "pushing tag $VERSION ($COMMIT) to $REMOTE"
    git push "$REMOTE" "refs/tags/$VERSION:refs/tags/$VERSION"
    info "creating the release $VERSION on $REPO"
    "$GH" release create "$VERSION" --repo "$REPO" --verify-tag --title "seedsigner-haller $VERSION" --notes-file "$T"
    info "done; check the release page and the tag on $REPO"
    exit 0
fi
[ "$MODE" = tag ] || [ "$MODE" = --dry-run ] || die "unknown option $MODE"

[ -z "$(git status --porcelain)" ] || die "the working tree is not clean (git status)"
grep -q "^version = \"$UPSTREAM\"" pyproject.toml || die "pyproject.toml is not at upstream version $UPSTREAM"
[ -f "$NOTES" ] || die "no release notes $NOTES"
! grep -q -w TBD "$NOTES" || die "TBD placeholders in $NOTES"
MODEL=$(python3 -I -c "import json,sys; m=json.load(open(sys.argv[1])); print(m['version'], m['published'])" "$MANIFEST")
read -r MODEL_VERSION PUBLISHED <<< "$MODEL"
[ "$PUBLISHED" = True ] || die "$MANIFEST: the model release $MODEL_VERSION is not marked published"
grep -q -- "$MODEL_VERSION" "$NOTES" || die "$NOTES does not name the model it embeds ($MODEL_VERSION)"
! git rev-parse -q --verify "refs/tags/$VERSION" > /dev/null || die "tag $VERSION exists locally"
git fetch -q "$REMOTE" "refs/heads/$BRANCH"
! git ls-remote --exit-code --tags "$REMOTE" "refs/tags/$VERSION" > /dev/null || die "tag $VERSION exists on $REMOTE"
COMMIT=$(git rev-parse FETCH_HEAD)
[ "$(git rev-parse "$COMMIT^{tree}")" = "$(git rev-parse "HEAD^{tree}")" ] \
    || die "HEAD and $REMOTE/$BRANCH differ: tag only a published commit whose tree is the checked-out one"
NAME=$(git config user.name) || die "git config user.name is not set"
EMAIL=$(git config user.email) || die "git config user.email is not set"
for f in an cn; do [ "$(git log -1 --format=%$f "$COMMIT")" = "$NAME" ] || die "commit $COMMIT: %$f is not $NAME"; done
for f in ae ce; do [ "$(git log -1 --format=%$f "$COMMIT")" = "$EMAIL" ] || die "commit $COMMIT: %$f is not $EMAIL"; done
for f in ad cd; do
    [ "$(git log -1 --format=%$f --date=format:%z "$COMMIT")" = +0000 ] || die "commit $COMMIT: %$f is not in UTC"
done
BLOB=$(sha256sum src/seedsigner/resources/haller/haller-2.bin | cut -d' ' -f1)
WANT=$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['weights']['haller-2.bin'])" "$MANIFEST")
[ "$BLOB" = "$WANT" ] || die "haller-2.bin does not match the SHA-256 of $MANIFEST"
MSG="seedsigner-haller $VERSION

Reads with the $MODEL_VERSION weights (haller-2.bin SHA-256 $BLOB).
Release notes: $NOTES."
if [ "$MODE" = --dry-run ]; then
    info "dry run: tag $VERSION not created; it would point to $COMMIT with the message:"
    echo "$MSG" | sed 's/^/  | /'
    exit 0
fi
GIT_COMMITTER_DATE="$(git log -1 --format=%cd --date=iso-strict "$COMMIT")" TZ=UTC git tag -a "$VERSION" "$COMMIT" -m "$MSG"
info "tag $VERSION created locally on $COMMIT; nothing is published"
info "next step, only with the approval of the maintainer: HALLER_FORK_PUBLISH_APPROVED=$VERSION tools/release.sh $VERSION --publish"
