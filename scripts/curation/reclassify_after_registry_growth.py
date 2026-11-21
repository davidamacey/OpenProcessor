#!/usr/bin/env python3
"""Reclassify unmatched VLM answers after the class registry grows.

The recurring registry-growth loop:

    1. ``GET /curation/review/unmatched_terms``: see which raw VLM labels
       the registry could not resolve, most frequent first.
    2. Add the genuinely new classes to the registry (``POST
       /curation/classes``), or add phrasing variants as synonyms in the
       active prompt pack (``OP_PROMPT_PACK_PATH``).
    3. Run this script. Every unmatched VLM answer whose raw label now
       resolves to an active class (same resolver the live labeler uses:
       exact, normalised, then synonym) is rewritten as a ``reclassified``
       opinion of that class on the project's record.

``class_validated`` is NOT set: a reclassified item is still a machine
suggestion for a human to confirm. An item a person decided, a validated
import's item and a ``test_holdout`` item are never touched. Idempotent (a
rewritten opinion is no longer unmatched) and resumable for the same reason.

    # Count matches, no writes.
    .venv/bin/python scripts/curation/reclassify_after_registry_growth.py

    # Convert.
    .venv/bin/python scripts/curation/reclassify_after_registry_growth.py --apply

Reads and writes the project's PostgreSQL record (``OP_*`` database settings);
the API does not need to be running.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


from src.db.engine import run_with_engine
from src.services.classes.registry import get_class_registry
from src.services.curation.registry_reclassify import active_name_to_id, reclassify_unmatched
from src.services.projects.script_binding import add_project_argument, bind_script_project


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-7s | %(name)s | %(message)s',
)
logger = logging.getLogger('curation_reclassify_after_registry_growth')


async def _async_main(args: argparse.Namespace) -> int:
    registry = await get_class_registry().snapshot()
    if not active_name_to_id(registry):
        logger.error('the class registry has no active classes: nothing to match')
        return 2
    result = await reclassify_unmatched(registry=registry, dry_run=args.dry_run)
    print(json.dumps(result.to_dict(), indent=2))
    if args.dry_run:
        print('\nDry-run only. Pass --apply to write the reclassifications.')
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument('--dry-run', action='store_true', default=True)
    g.add_argument('--apply', dest='dry_run', action='store_false')
    add_project_argument(p)
    args = p.parse_args()
    bind_script_project(args.project)
    return asyncio.run(run_with_engine(_async_main(args), 'op-reclassify-after-registry-growth'))


if __name__ == '__main__':
    raise SystemExit(main())
