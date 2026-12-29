#!/bin/bash
# Validate the Helm chart under deploy/helm: `helm lint --strict`, `helm template`, and kubeconform on the
# rendered objects (Kubernetes schemas plus the KEDA CRDs). A missing tool is a failure, never a skip.
#
# Usage: scripts/deploy/validate_helm_chart.sh [--kube-version X.Y.Z]
#
# Tools: helm (https://helm.sh/docs/intro/install/) and kubeconform (https://github.com/yannh/kubeconform,
# a release binary on PATH or in .venv/bin). kubeconform fetches the JSON schemas from the network the first
# time and keeps them in KUBECONFORM_CACHE (default .claude/tmp/kubeconform-cache).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
chart="${root}/deploy/helm/openprocessor"
kube_version="1.31.0"
crd_schemas='https://raw.githubusercontent.com/datreeio/CRDs-catalog/main/{{.Group}}/{{.ResourceKind}}_{{.ResourceAPIVersion}}.json'

while [[ $# -gt 0 ]]; do
    case "$1" in
        --kube-version)
            kube_version="${2:?--kube-version needs a value}"
            shift 2
            ;;
        -h | --help)
            sed -n '2,10p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "unknown option: $1" >&2
            exit 2
            ;;
    esac
done

PATH="${PATH}:${root}/.venv/bin"
for tool in helm kubeconform; do
    command -v "$tool" > /dev/null || {
        echo "error: ${tool} is not installed (see the header of this script)" >&2
        exit 1
    }
done

cache="${KUBECONFORM_CACHE:-${root}/.claude/tmp/kubeconform-cache}"
mkdir -p "$cache"

helm lint --strict "$chart"
# The default values, then the optional parts switched on, so no template branch goes unchecked.
for sets in "" "ingress.enabled=true,ingress.host=photos.example.test,ingress.tlsSecretName=tls" \
    "workers.cluster.enabled=true,workers.autolabel.enabled=true,workers.assist_loop.enabled=true,workers.gpu_probe.enabled=true,workers.media_render.enabled=true" \
    "postgresql.mode=external,postgresql.external.host=pg.internal,valkey.mode=external,valkey.external.host=cache.internal,valkey.external.tls=true,secrets.existingSecret=mine,secrets.engineClientsSecret=own" \
    "keda.enabled=false,apiPy.autoscaling.enabled=false,persistence.source.create=true" \
    "segmenter.enabled=true,segmenter.load=on_demand,segmenter.idleUnloadS=300"; do
    args=(--namespace ops)
    [[ -z "$sets" ]] || args+=(--set "$sets")
    echo "== helm template ${sets:-(defaults)}"
    helm template op "$chart" "${args[@]}" \
        | kubeconform -strict -summary -kubernetes-version "$kube_version" -cache "$cache" \
            -schema-location default -schema-location "$crd_schemas"
done
