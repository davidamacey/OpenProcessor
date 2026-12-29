#!/bin/bash
# Prints the folder of the source a crate is built from, for the licence texts the image copies: a
# registry folder or a git checkout, as `cargo metadata` names it
# (https://doc.rust-lang.org/cargo/commands/cargo-metadata.html). Not exactly one such source is an error.
#
#   crate_source.sh <crate> <manifest>
#
# The build image has no jq: the JSON is cut at its commas and each manifest_path matched.
set -euo pipefail

usage="usage: crate_source.sh <crate> <manifest>"
crate=${1:?$usage}
manifest=${2:?$usage}

metadata=$(cargo metadata --locked --format-version 1 --manifest-path "$manifest")
found=$(tr ',' '\n' <<< "$metadata" | sed -n \
    -e "s#.*\"manifest_path\":\"\([^\"]*/registry/src/[^\"/]*/${crate}-[0-9][^\"/]*\)/Cargo\.toml\".*#\1#p" \
    -e "s#.*\"manifest_path\":\"\([^\"]*/git/checkouts/${crate}-[0-9a-f]*/[^\"/]*\)/Cargo\.toml\".*#\1#p")

count=0
[[ -z $found ]] || count=$(wc -l <<< "$found")
if ((count != 1)); then
    echo "crate_source.sh: $count sources of $crate in the build, expected one" >&2
    exit 1
fi
printf '%s\n' "$found"
