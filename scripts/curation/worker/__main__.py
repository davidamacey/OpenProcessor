#!/usr/bin/env python3
"""Entry point of the curation detection worker (``python -m scripts.curation.worker``).

Argument parsing and ``main``; the pipeline itself is in the rest of the
``scripts/curation/worker/`` package.
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from src.core.logging import configure_logging_from_settings, get_logger
from src.db.engine import run_with_engine
from src.services.projects.script_binding import (
    add_project_argument,
    bind_script_actor,
    bind_script_project,
)


logger = get_logger('curation_worker')


from scripts.curation.worker.runner import run
from scripts.curation.worker.state import (
    DEFAULT_FRAME_ENGINE,
    DEFAULT_SEGMENTER_URL,
    DEFAULT_SEGMENTER_URLS,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Build the CLI parser. Defaults match production environment vars."""
    p = argparse.ArgumentParser(
        description='Async secondary-segmenter detection worker (Phase 0c).',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--frame-engine', default=DEFAULT_FRAME_ENGINE)
    p.add_argument(
        '--segmenter-url',
        default=DEFAULT_SEGMENTER_URLS or DEFAULT_SEGMENTER_URL,
        help=(
            'Secondary-segmenter base URL. May be a comma-separated list '
            'to round-robin across multiple segmenter services on '
            'different GPUs (env OP_SEGMENTER_URLS=http://segmenter-gpu0:8000,'
            'http://segmenter-gpu1:8000).'
        ),
    )
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument(
        '--concurrency',
        type=int,
        default=16,
        help='Concurrent per-crop pipelines. The shared VLM container is sized '
        'for 32 in-flight decode slots (--max-num-seqs 32); 16 here keeps that '
        'pipeline reasonably full while leaving headroom for the class-labeling '
        'worker. The secondary segmenter has its own dual-instance lock pool so '
        'high concurrency queues there, not at this worker.',
    )
    p.add_argument('--pool-size', type=int, default=8)
    p.add_argument(
        '--poll-interval',
        type=float,
        default=2.0,
        help='Sleep between polls when the queue is empty (continuous mode only).',
    )
    p.add_argument(
        '--claim-poll-interval',
        type=float,
        default=10.0,
        help='Seconds to sleep between GPU-claim checks while paused.',
    )
    p.add_argument(
        '--max-iterations',
        type=int,
        default=0,
        help='Exit after this many bulk iterations (0 = unlimited). Useful for '
        'one-shot backfill mode.',
    )
    p.add_argument(
        '--continuous',
        action='store_true',
        help='Run forever (Docker daemon mode). Polls every poll-interval '
        'until SIGINT/SIGTERM. Without this flag, exits on the first empty poll.',
    )
    add_project_argument(p)
    # Default: every active project (projects_plan.md §5.1); --project
    # restricts the worker to that one project.
    p.set_defaults(project=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from src.config.engine_client import require_engine_secret
    from src.config.retired_env import reject_retired_env

    reject_retired_env()
    require_engine_secret()
    configure_logging_from_settings()
    args = parse_args(argv)
    # Compose starts the worker without --project and it reads the project registry first, which the
    # database refuses to an unbound process (actor_not_set).
    bind_script_actor('curation detection worker')
    if args.project:
        bind_script_project(args.project)
    try:
        return asyncio.run(run_with_engine(run(args), 'op-detection-worker'))
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())
