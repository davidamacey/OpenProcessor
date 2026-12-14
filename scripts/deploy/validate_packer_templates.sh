#!/bin/bash
# Check every Packer template under deploy/cloud: `packer fmt -check` and `packer validate -syntax-only`.
# A missing packer is a failure, never a skip. `-syntax-only` needs no plugin download and no cloud
# credentials (the full `packer validate` after `packer init` is in deploy/cloud/digitalocean/README.md).
#
# Usage: scripts/deploy/validate_packer_templates.sh
# Tool: packer (https://developer.hashicorp.com/packer/install), on PATH or in .venv/bin.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PATH="${PATH}:${root}/.venv/bin"
command -v packer > /dev/null || {
    echo "error: packer is not installed (see the header of this script)" >&2
    exit 1
}

found=0
for dir in "${root}"/deploy/cloud/*/; do
    compgen -G "${dir}*.pkr.hcl" > /dev/null || continue
    found=1
    echo "== ${dir#"${root}"/}"
    packer fmt -check -diff "$dir"
    # Placeholder values: the template's variables have no defaults where a real value is the owner's.
    case "$(basename "$dir")" in
        digitalocean)
            vars=(-var openprocessor_version=0.0.0 -var base_image=placeholder -var droplet_size=placeholder
                -var do_token=placeholder)
            ;;
        *) vars=(-var openprocessor_version=0.0.0) ;;
    esac
    packer validate -syntax-only "${vars[@]}" "$dir"
done
[[ "$found" == 1 ]] || {
    echo "error: no Packer template under deploy/cloud" >&2
    exit 1
}
