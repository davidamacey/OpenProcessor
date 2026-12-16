#!/usr/bin/env python3
"""Keep-last prune of auto-named export directories (ST-4).

``export_dataset`` (``src/services/curation/export.py``) auto-runs this
best-effort after every successful export, but a deployment that hasn't
exported in a while (or ran with an older API image) can still have a
backlog. This is the operator-facing equivalent: same planning logic
(:mod:`src.services.curation.export_retention`), read-only by default.

Never touches: a custom-named export dir, the ``current`` symlink's
target, or any export dir a training job, a finished run's lineage, or a
queued/running bake-off still references.

Loops over every active AND archived project by default, pruning each
project's own exports under its own binding.
``--project SLUG`` restricts the run to just that one project.

    # See what would be removed, every project.
    python3 scripts/curation/prune_exports.py

    # Actually remove, every project.
    python3 scripts/curation/prune_exports.py --apply

    # One project only.
    python3 scripts/curation/prune_exports.py --project cars --apply

    # Different retention window.
    python3 scripts/curation/prune_exports.py --keep-last 10
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from typing import TYPE_CHECKING

from scripts.curation._prune_cli import new_prune_parser, run_over_projects
from src.services.curation.export_retention import (
    apply_export_prune,
    collect_export_pins,
    plan_export_prune,
)
from src.services.curation.export_support import export_store, exports_key
from src.services.server_settings import store


if TYPE_CHECKING:
    import argparse


def _run_one_project(args: argparse.Namespace) -> int:
    """Prune exports for whatever project is currently bound.
    The pins come from the bound project's own training runs."""
    exports = exports_key()

    pins = collect_export_pins()
    plan = plan_export_prune(export_store().list_folders(exports), args.keep_last, pins)

    if not plan:
        print(f'Nothing to prune under {exports} (keep_last={args.keep_last}).')
        return 0

    print(f'{len(plan)} export dir(s) planned for removal (keep_last={args.keep_last}):')
    for name in plan:
        print(f'  {name}')

    if not args.apply:
        print('Dry-run only. Pass --apply to remove.')
        return 0

    result = apply_export_prune(plan)
    print(f'removed={result["removed"]} removed_bytes={result["removed_bytes"]}')
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = new_prune_parser(__doc__)
    p.add_argument(
        '--keep-last',
        type=int,
        default=None,
        help='finished exports to keep (default: the server setting Exports, keep last)',
    )
    return p


async def _run(args: argparse.Namespace) -> int:
    if args.keep_last is None:
        args.keep_last = (await store.current()).exports.keep_last
    return await run_over_projects(args, _run_one_project)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return asyncio.run(_run(args))


if __name__ == '__main__':
    sys.exit(main())
