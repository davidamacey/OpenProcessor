#!/bin/bash
# Build-time helper: install the one pinned ExifTool (docker/buildlib/exiftool.pin).
#
#   install_exiftool.sh [PREFIX]    unpack the pinned release into PREFIX (default /opt/exiftool)
#                                   and link PREFIX/exiftool as /usr/local/bin/exiftool
#
# EXIFTOOL_BIN_DIR names another folder for the link (tests/test_exiftool_pin.py installs into a
# scratch folder).
#
# The product images and the CI jobs call this instead of a distro package, so the ExifTool the
# tests read is the one that ships (a distro package drifts: Debian trixie has 13.25, Ubuntu 26.04
# has 13.50, and 13.33 changed how multi-fix GoPro samples are printed). The download is checked
# against the pinned sha256 and the installed `exiftool -ver` against the pinned version. Needs
# curl, perl and tar; run as root. ExifTool resolves a symlink to find its own lib directory.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=docker/buildlib/exiftool.pin
source "$here/exiftool.pin"

prefix="${1:-/opt/exiftool}"
bin_dir="${EXIFTOOL_BIN_DIR:-/usr/local/bin}"
url="https://backpan.perl.org/authors/id/E/EX/EXIFTOOL/Image-ExifTool-${EXIFTOOL_VERSION}.tar.gz"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

curl -fsSL --retry 3 --retry-connrefused --max-time 300 -o "$work/exiftool.tar.gz" "$url"
echo "${EXIFTOOL_SHA256}  $work/exiftool.tar.gz" | sha256sum --check --quiet

rm -rf "$prefix"
mkdir -p "$prefix"
tar -xzf "$work/exiftool.tar.gz" -C "$prefix" --strip-components=1
ln -sf "$prefix/exiftool" "$bin_dir/exiftool"

got="$("$bin_dir/exiftool" -ver)"
if [[ "$got" != "$EXIFTOOL_VERSION" ]]; then
    echo "install_exiftool.sh: installed ExifTool $got, pinned $EXIFTOOL_VERSION" >&2
    exit 1
fi
echo "ExifTool $got installed in $prefix"
