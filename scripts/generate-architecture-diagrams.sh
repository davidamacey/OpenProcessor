#!/bin/bash
# Regenerate the interactive architecture diagrams shown at /architecture on the
# docs site from their checked-in specs.
#
# The specs (docs-site/architecture-diagrams/specs/*.json) are the source of
# truth — hand-authored from real repo evidence (src/routers/, src/services/,
# src/config/, scripts/curation/, models/, docker-compose.yml), not
# something a static-analysis tool produced. The rendered HTML
# (docs-site/static/architecture/*.html) is a build artifact: regenerate it
# here rather than hand-editing it.
#
# Requires the Archify Claude Code skill (MIT, https://github.com/tt-a1i/archify):
#   npx skills add tt-a1i/archify -g
#
# Usage:
#   scripts/generate-architecture-diagrams.sh              # regenerate all
#   scripts/generate-architecture-diagrams.sh system-overview   # just one spec

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SPEC_DIR="$REPO_ROOT/docs-site/architecture-diagrams/specs"
OUT_DIR="$REPO_ROOT/docs-site/static/architecture"

if ! command -v node > /dev/null 2>&1; then
    echo "error: node is required" >&2
    exit 1
fi
if ! command -v python3 > /dev/null 2>&1; then
    echo "error: python3 is required" >&2
    exit 1
fi

ARCHIFY_DIR="${ARCHIFY_SKILL_DIR:-}"
if [[ -z "$ARCHIFY_DIR" ]]; then
    for candidate in "$HOME/.agents/skills/archify" "$HOME/.claude/skills/archify"; do
        if [[ -f "$candidate/bin/archify.mjs" ]]; then
            ARCHIFY_DIR="$candidate"
            break
        fi
    done
fi
if [[ -z "$ARCHIFY_DIR" ]] || [[ ! -f "$ARCHIFY_DIR/bin/archify.mjs" ]]; then
    echo "error: Archify skill not found." >&2
    echo "  Install it with: npx skills add tt-a1i/archify -g" >&2
    echo "  Or point at an existing checkout: ARCHIFY_SKILL_DIR=/path/to/archify $0" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"
report_dir="$(mktemp -d)"
trap 'rm -rf "$report_dir"' EXIT

shopt -s nullglob
specs=("$SPEC_DIR"/*.json)
shopt -u nullglob
if [[ "${#specs[@]}" -eq 0 ]]; then
    echo "error: no specs found in $SPEC_DIR" >&2
    exit 1
fi

filter="${1:-}"
status=0
for spec in "${specs[@]}"; do
    name="$(basename "$spec")"
    name="${name%.*.json}"
    if [[ -n "$filter" ]] && [[ "$name" != "$filter" ]]; then
        continue
    fi
    diagram_type="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['diagram_type'])" "$spec")"
    out="$OUT_DIR/$name.html"
    report="$report_dir/$name.json"
    echo "==> $name ($diagram_type)"
    quality="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['meta'].get('quality_profile', 'showcase'))" "$spec")"
    if ! node "$ARCHIFY_DIR/bin/archify.mjs" validate "$diagram_type" "$spec" --quality "$quality" --repo-root "$REPO_ROOT" --json > "$report" 2>&1; then
        echo "    VALIDATION FAILED — see $report" >&2
        status=1
        continue
    fi
    node "$ARCHIFY_DIR/bin/archify.mjs" deliver "$diagram_type" "$spec" "$out" --quality "$quality" --repo-root "$REPO_ROOT" --json \
        | python3 -c "import json,sys; d=json.load(sys.stdin); print('    delivered:', d['validation']['compositionStatus'], d['artifact']['bytes'], 'bytes')"
    # Archify >= 3 writes a <name>.delivery.json provenance sidecar beside the HTML; it is not shipped.
    rm -f "${out%.html}.delivery.json"
done

exit $status
