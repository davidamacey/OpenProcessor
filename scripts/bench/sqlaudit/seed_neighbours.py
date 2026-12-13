#!/usr/bin/env python3
"""Seed the neighbour projects of the one database (plan 18, section 5.2, row N). Bench only.

Twenty small projects of 1,000 to 10,000 items and one of 100,000 items, each made by ``seed_project.seed`` (same
shape as P1, scaled), so the generic plans and the row-level-security filters read other projects' rows. The 50k
library of row N is the restored source library, not seeded here. One fixed seed, so a re-seed gives equal rows.

    seed_neighbours.py --embeddings DIR --free-gb 500 --keep <source library slug> [--report OUT.json]

The disk of all of them is checked once before the first starts (``size_check.py``). Run it under the host lock, in
the same kind of container as ``seed_project.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from scripts.bench.sqlaudit import seed_plan as plan, seed_project, size_check
from scripts.bench.sqlaudit.real_vectors import RealVectorError


if TYPE_CHECKING:
    from collections.abc import Sequence


def total_estimate() -> int:
    """The disk estimate of every neighbour together (their parts plus one WAL headroom)."""
    parts = sum(
        size_check.estimate_for(plan.plan_for_photos(photos)) - size_check.WAL_HEADROOM_BYTES
        for _, photos in plan.neighbour_photos()
    )
    return parts + size_check.WAL_HEADROOM_BYTES


def seed_all(embeddings: Path, dim: int, keep: Sequence[str], free_bytes: int) -> dict[str, Any]:
    size_check.check_free(total_estimate(), free_bytes, 'seeding the neighbour projects')
    reports = {}
    for slug, photos in plan.neighbour_photos():
        reports[slug] = seed_project.seed(slug, photos, embeddings, dim, keep, free_bytes)
        sys.stderr.write(f'neighbour {slug}: {photos} photos done\n')
    return reports


def parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--embeddings', type=Path, required=True)
    parser.add_argument('--vector-dim', type=int, default=1024)
    parser.add_argument(
        '--keep', action='append', default=[], help='slug of the restored source library'
    )
    parser.add_argument('--free-gb', type=float, required=True)
    parser.add_argument('--report', type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    from scripts.validation.ch2_seed_rows import GateScriptError
    from src.services.projects.script_binding import bind_script_actor

    a = parse(argv)
    bind_script_actor('sqlaudit neighbour seed')
    try:
        reports = seed_all(a.embeddings, a.vector_dim, a.keep, int(a.free_gb * 1e9))
    except (
        seed_project.SeedError,
        RealVectorError,
        size_check.StopRuleError,
        GateScriptError,
    ) as exc:
        sys.stderr.write(f'error: {exc}\n')
        return 2
    if a.report:
        a.report.write_text(json.dumps(reports, indent=2, default=str) + '\n', encoding='utf-8')
    sys.stdout.write('\n'.join(reports) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
