#!/usr/bin/env bash
# Generate clean release archives and SHA256SUMS into dist/ (ignored by git).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VERSION="$(python3 -c '
import tomllib
with open("pyproject.toml", "rb") as f:
    print(tomllib.load(f)["project"]["version"])
')"
TAG="v${VERSION}"
DIST_DIR="${REPO_ROOT}/dist"
mkdir -p "$DIST_DIR"

TAR_NAME="spark_cli-${VERSION}.tar.gz"
ZIP_NAME="spark_cli-${VERSION}.zip"

echo "==> Building git archive for ${TAG}..."
git archive --format=tar.gz --prefix="spark_cli-${VERSION}/" -o "${DIST_DIR}/${TAR_NAME}" HEAD
git archive --format=zip --prefix="spark_cli-${VERSION}/" -o "${DIST_DIR}/${ZIP_NAME}" HEAD

echo "==> Generating dist/SHA256SUMS..."
(
    cd "$DIST_DIR"
    sha256sum "$TAR_NAME" "$ZIP_NAME" > SHA256SUMS
    sha256sum -c SHA256SUMS
)

echo "✔ Release artifacts created in ${DIST_DIR}:"
ls -lh "${DIST_DIR}/${TAR_NAME}" "${DIST_DIR}/${ZIP_NAME}" "${DIST_DIR}/SHA256SUMS"
