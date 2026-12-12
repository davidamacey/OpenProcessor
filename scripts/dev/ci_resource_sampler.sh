#!/usr/bin/env bash
# Print the runner's memory, disk and per-container memory to stdout every INTERVAL seconds, for at
# most BOUND seconds. The CI db job starts it beside pytest so the job log keeps the last readings
# of a runner GitHub shuts down ("The runner has received a shutdown signal", exit 143), which
# runs no later step.
#
#   scripts/dev/ci_resource_sampler.sh [--help]      env: INTERVAL (default 30), BOUND (default 2640)
set -u

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    sed -n '2,7p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 0
fi

INTERVAL=${INTERVAL:-30}
BOUND=${BOUND:-2640}
end=$((SECONDS + BOUND))
while ((SECONDS < end)); do
    mem=$(free -m | awk 'NR==2 {print "mem used " $3 " of " $2 " MB, available " $7 " MB"}')
    disk=$(df -h / | awk 'NR==2 {print "root disk " $5 " used"}')
    boxes=$(docker stats --no-stream --format '{{.Name}} {{.MemUsage}}' 2> /dev/null | tr '\n' ';')
    echo "resources $(date -u +%T): ${mem}; ${disk}; containers: ${boxes:-none}"
    sleep "$INTERVAL"
done
