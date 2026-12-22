#!/bin/bash
# The view of a model repository that an install of one GPU profile has, beside the source.
#
#   scripts/test/profile_test_models.sh --from DIR --to DIR --profile NAME [--gpu N]
#   scripts/test/profile_test_models.sh --from DIR --diff
#
#   --from DIR       the source model repository (<model>/config.pbtxt, <model>/<version>/...); never written
#   --to DIR         the view: a hard-link copy of --from (same filesystem) whose configs are the profile's
#   --profile NAME   a profile of config_templates/profiles (micro, minimal, small, library, standard, full)
#   --gpu N          the card written into the configs (default 0)
#   --diff           print each model whose config in --from differs from the tracked one; change nothing
#   --help           this text
#
# Each config of the view is the tracked models/<name>/config.pbtxt (the source's own where none is tracked) after the
# installer's profile functions (generate_all_configs, scripts/lib/config.sh). The configs are made in a scratch
# folder and copied into the view with `cp --remove-destination`: the installer writes with `cat >` and `cp`, which
# through a hard link would change the source. The source's config.pbtxt.backup files are not linked into the view.
# A second run adds what is missing and leaves a config that is already right.
set -euo pipefail
shopt -s nullglob dotglob

usage() { sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; }

from='' to='' profile='' gpu=0 diff=0
while [[ $# -gt 0 ]]; do
    case $1 in
        --from)
            from=${2:?--from needs a folder}; shift 2
            ;;
        --to)
            to=${2:?--to needs a folder}; shift 2
            ;;
        --profile)
            profile=${2:?--profile needs a name}; shift 2
            ;;
        --gpu)
            gpu=${2:?--gpu needs a number}; shift 2
            ;;
        --diff)
            diff=1; shift
            ;;
        --help | -h)
            usage; exit 0
            ;;
        *)
            echo "unknown argument: $1" >&2
            usage >&2; exit 2
            ;;
    esac
done
root="$(cd "${BASH_SOURCE[0]%/*}/../.." && pwd)"
[[ -d $from ]] || {
    echo "--from: no folder $from" >&2; exit 2
}
from=$(cd "$from" && pwd)

if [[ $diff -eq 1 ]]; then
    for dir in "$from"/*/; do
        name=$(basename "$dir")
        tracked="$root/models/$name/config.pbtxt"
        [[ -f $tracked ]] || continue
        cmp -s "$tracked" "$dir/config.pbtxt" || echo "$name"
    done
    exit 0
fi

[[ -n $to && -n $profile ]] || {
    echo "--to and --profile are required" >&2; exit 2
}
[[ -f $root/config_templates/profiles/$profile.json ]] || {
    echo "--profile: no profile '$profile'" >&2; exit 2
}
[[ $gpu =~ ^[0-9]+$ ]] || {
    echo "--gpu takes a card number" >&2; exit 2
}
to=$(realpath -m "$to")
[[ $to != "$from" && $to != "$from"/* ]] || {
    echo "--to must be a folder beside the source, not in it" >&2; exit 2
}
probe=$to
[[ -e $probe ]] || probe=$(dirname "$to")
[[ -d $probe ]] || {
    echo "--to: no folder $probe" >&2; exit 2
}
if [[ $(stat -c %d "$from") != $(stat -c %d "$probe") ]]; then
    echo "the view must be on the filesystem of the source: hard links cannot cross it" >&2
    exit 2
fi

mkdir -p "$to"
# -l hard links the files, --update=none leaves what the view already has (GNU coreutils cp)
for entry in "$from"/*; do
    if [[ ! -d $entry ]]; then
        cp -al --update=none "$entry" "$to/"
        continue
    fi
    mkdir -p "$to/$(basename "$entry")"
    for part in "$entry"/*; do
        [[ $part == */config.pbtxt.backup ]] || cp -al --update=none "$part" "$to/$(basename "$entry")/"
    done
done

stage=$(mktemp -d "${TMPDIR:-/tmp}/op-profile-view.XXXXXX")
trap 'rm -rf -- "${stage:?}"' EXIT
mkdir "$stage/models"
ln -s "$root/config_templates" "$stage/config_templates"
for dir in "$to"/*/; do
    name=$(basename "$dir")
    config="$root/models/$name/config.pbtxt"
    [[ -f $config ]] || config="$dir/config.pbtxt"
    [[ -f $config ]] || continue
    mkdir "$stage/models/$name"
    cp "$config" "$stage/models/$name/config.pbtxt"
done
# shellcheck disable=SC2016  # the positional parameters are the inner shell's
PROJECT_DIR="$stage" bash -c 'source "$1/scripts/lib/config.sh" && generate_all_configs "$2" "$3"' \
    _ "$root" "$profile" "$gpu" >&2

for made in "$stage"/models/*/config.pbtxt; do
    name=$(basename "$(dirname "$made")")
    [[ -d $to/$name ]] || continue
    dest="$to/$name/config.pbtxt"
    if [[ -f $dest && ! $dest -ef "$from/$name/config.pbtxt" ]] && cmp -s "$made" "$dest"; then
        continue
    fi
    chmod 644 "$made" # the engine's container reads it as another user
    cp --remove-destination "$made" "$dest"
done
