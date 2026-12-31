#!/usr/bin/env bash
# Install one stack from a release bundle on one card, under its own compose project, folder and ports, and leave it
# running for the release owner to try. It drives the bundle's own installer (setup-openprocessor.sh --help) and
# nothing else; the round's phase `owner-stack` calls it (scripts/test/lib/round_release.sh).
set -euo pipefail

usage() {
    cat << 'EOF'
Usage: scripts/release/owner_stack.sh --bundle DIR --gpu N --project-name NAME [options]

  --bundle DIR         a release bundle (scripts/release/build_deploy_bundle.sh): setup-openprocessor.sh,
                       SHA256SUMS and openprocessor-deploy-vX.Y.Z.tar.gz
  --gpu N              the card every service of the stack sits on (nvidia-smi index)
  --project-name NAME  the compose project name of the stack
  --image-tag TAG      run the local images op-local/<image>:TAG (an unpinned local bundle needs it)
  --dir DIR            the install folder (default: owner-stack beside the bundle)
  --tiers LIST         default core,cropwright,render,curation,vlm,trainer
  --port-base N        first port of the stack (default 6100; the installer moves a port that is taken)
  --model-store DIR    a read-only folder of downloaded model files (the installer's --model-store)
  --force-existing-dir  the install folder holds converted models and engines already (the installer's option)
  --dry-run            print the installer command and run nothing
EOF
}

die() {
    echo "owner_stack.sh: $1" >&2
    exit 2
}

bundle='' gpu='' project='' image_tag='' dir='' tiers=core,cropwright,render,curation,vlm,trainer port_base=6100 store='' adopt=0 dry_run=0
while (($#)); do
    case "$1" in
        -h | --help)
            usage
            exit 0
            ;;
        --dry-run)
            dry_run=1
            shift
            continue
            ;;
        --force-existing-dir)
            adopt=1
            shift
            continue
            ;;
        --bundle | --gpu | --project-name | --image-tag | --dir | --tiers | --port-base | --model-store) ;;
        *) die "unknown option $1 (--help)" ;;
    esac
    [[ -n ${2:-} ]] || die "$1 needs a value"
    case "$1" in
        --bundle) bundle=$2 ;;
        --gpu) gpu=$2 ;;
        --project-name) project=$2 ;;
        --image-tag) image_tag=$2 ;;
        --dir) dir=$2 ;;
        --tiers) tiers=$2 ;;
        --port-base) port_base=$2 ;;
        --model-store) store=$2 ;;
    esac
    shift 2
done

[[ $gpu =~ ^[0-9]+$ ]] || die "--gpu takes one card index"
[[ $port_base =~ ^[0-9]+$ ]] || die "--port-base takes a port number"
# compose project names: https://docs.docker.com/compose/how-tos/project-name/
[[ $project =~ ^[a-z0-9][a-z0-9_-]*$ ]] || die "--project-name takes lowercase letters, digits, hyphens and underscores"
[[ -d $bundle && -f $bundle/setup-openprocessor.sh && -f $bundle/SHA256SUMS ]] \
    || die "--bundle is not a release bundle folder: ${bundle:-not given}"
bundle=$(cd "$bundle" && pwd)
archives=("$bundle"/openprocessor-deploy-v*.tar.gz)
[[ ${#archives[@]} == 1 && -f ${archives[0]} ]] || die "the bundle must hold one openprocessor-deploy-v*.tar.gz"
version=${archives[0]##*/openprocessor-deploy-}
version=${version%.tar.gz}
[[ -n $dir ]] || dir="${bundle%/*}/owner-stack"

installer=(env -u OP_SECRETS_DIR -u COMPOSE_PROFILES -u COMPOSE_FILE -u COMPOSE_ENV_FILES)
[[ -z $image_tag ]] || installer+=(OP_IMAGE_REPO=op-local)
installer+=("$bundle/setup-openprocessor.sh" --unattended --dir "$dir" --project "$project" --tiers "$tiers"
    --port-base "$port_base" --gpu-plan "engine=$gpu,segmenter=$gpu,vlm=$gpu,trainer=$gpu"
    --release-dir "$bundle" --version "$version")
[[ -z $image_tag ]] || installer+=(--image-tag "$image_tag")
[[ -z $store ]] || installer+=(--model-store "$store")
((adopt == 0)) || installer+=(--force-existing-dir)

if ((dry_run)); then
    printf '%q ' "${installer[@]}"
    printf '\n'
    exit 0
fi
exec "${installer[@]}"
