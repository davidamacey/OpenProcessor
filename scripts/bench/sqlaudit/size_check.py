#!/usr/bin/env python3
"""Disk sizes of the seeded bench data, re-derived from measured bytes per row, and the stop rule (plan 18, 5.4).

The disk table of section 5.4 starts from estimated bytes per row. Its first step is to measure them:

    size_check.py measure --out sizes.json          # pg_total_relation_size and rows per table (run once on L100k and
                                                    # once on a 100k-item project, each alone in its database)
    size_check.py table --sizes sizes.json --photos 1000000 --free-gb 600     # the re-derived 5.4 table, the verdict

A step whose estimate exceeds the free space stops before it starts (:func:`check_free`); the optional P2 runs only if
the free space after P1 is at least twice its estimate (:func:`p2_allowed`). The estimates are per part
(:data:`PARTS`); a part's bytes per row is the measured one when ``--sizes`` has it, else the plan's estimate.
Bench only; read-only on the database.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from psycopg import sql

from scripts.bench.sqlaudit import seed_plan as plan


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

GB: Final = 1e9
RESERVE_FACTOR: Final = 75 / 49
"""The plan reserves 75 GB for a 49 GB estimate."""
WAL_HEADROOM_BYTES: Final = int(12 * GB)
"""WAL during ``COPY`` and index builds, the source dump and the capped pass B logs (section 5.4)."""
P2_FREE_FACTOR: Final = 2.0
VECTOR_PART: Final = 'vectors'


class StopRuleError(RuntimeError):
    """A step's disk estimate exceeds the free space: stop before starting it."""


@dataclass(frozen=True)
class Part:
    name: str
    tables: tuple[str, ...]
    """The tables whose bytes the part sums (the vector tables of the ``vec`` schema belong to :data:`VECTOR_PART`)."""
    default_bytes_per_row: int
    """The plan's estimate (section 5.4), used until a measured one replaces it."""


PARTS: Final = (
    Part('photos_items', ('photos', 'items', 'photo_capture', 'photo_state', 'item_state', 'box_state',
                          'region_boxes', 'box_texts', 'text_lines', 'txt.item_line_text'), 2_500),
    Part('claims_results', ('claims', 'detections', 'class_opinions'), 400),
    Part(VECTOR_PART, (), 2_400),
    Part('partitions', ('cluster_partitions', 'partition_clusters', 'cluster_memberships', 'cluster_identities',
                        'sum_cluster', 'sum_cluster_class', 'sum_cluster_review', 'sum_cluster_dup',
                        'sum_cluster_card'), 100),
    Part('near_dups', ('near_dup_runs', 'near_dup_groups', 'near_dup_members'), 150),
    Part('jobs_events_others', ('jobs', 'job_items', 'events', 'label_operations', 'dataset_imports',
                                'dataset_import_images', 'dataset_exports', 'training_runs', 'bakeoff_runs',
                                'config_documents', 'config_revisions'), 500),
)  # fmt: skip


def part_rows(project: plan.ProjectPlan) -> dict[str, int]:
    """The rows each part holds for ``project``, from the shape of the seed (items hold a detection, half a class
    opinion and 18 % a claim; a region box on every item and a second on one in four; a vector per item and per box;
    three partitions per space; jobs, events and record rows)."""
    items = project.items
    boxes = round(items * 1.25)
    return {
        'photos_items': project.photos + items + boxes + project.photos,
        VECTOR_PART: items + boxes,
        'claims_results': round(items * 1.68),
        'partitions': 3 * (items + boxes),
        'near_dups': round(items * plan.NEAR_DUP_SHARE * 1.3),
        'jobs_events_others': project.jobs + project.events + project.import_entries * 2 + project.label_ops * 3,
    }  # fmt: skip


@dataclass(frozen=True)
class PartEstimate:
    name: str
    rows: int
    bytes_per_row: float
    measured: bool

    @property
    def total(self) -> int:
        return round(self.rows * self.bytes_per_row)


def bytes_per_row_by_part(measured: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """The measured bytes per row of each part: the part's tables' bytes over their rows (a table with no rows adds
    nothing). Parts with no measured table are left out."""
    out: dict[str, float] = {}
    for part in PARTS:
        names = (
            [n for n in measured if n.startswith('vec.')]
            if part.name == VECTOR_PART
            else part.tables
        )
        size = sum(measured[n]['bytes'] for n in names if n in measured)
        rows = sum(measured[n]['rows'] for n in names if n in measured)
        if rows:
            out[part.name] = size / rows
    return out


def estimate_parts(
    project: plan.ProjectPlan, measured: Mapping[str, Mapping[str, float]] | None = None
) -> list[PartEstimate]:
    """The per-part estimates of ``project`` (measured bytes per row where ``measured`` has them)."""
    known = bytes_per_row_by_part(measured or {})
    rows = part_rows(project)
    return [
        PartEstimate(
            p.name, rows[p.name], known.get(p.name, p.default_bytes_per_row), p.name in known
        )
        for p in PARTS
    ]


def estimate_for(
    project: plan.ProjectPlan, measured: Mapping[str, Mapping[str, float]] | None = None
) -> int:
    """The bytes a seed of ``project`` needs: its parts plus the WAL headroom."""
    return sum(p.total for p in estimate_parts(project, measured)) + WAL_HEADROOM_BYTES


def check_free(estimate: int, free: int, what: str) -> None:
    """Stop (raise) when ``estimate`` bytes do not fit in ``free`` bytes."""
    if estimate > free:
        raise StopRuleError(
            f'{what} needs about {estimate / GB:.1f} GB and {free / GB:.1f} GB are free: stopping before it starts'
        )


def p2_allowed(free_after_p1: int, p2_estimate: int) -> bool:
    """P2 (4M photos, 10M items) runs only if the free space after P1 is at least twice its estimate."""
    return free_after_p1 >= P2_FREE_FACTOR * p2_estimate


def table_rows(parts: Sequence[PartEstimate]) -> list[dict[str, Any]]:
    """The rows of the re-derived section 5.4 table: part, rows, bytes per row, total GB, measured or estimated, and the
    total with the WAL headroom and the reserve."""
    rows = [
        {'part': p.name, 'rows': p.rows, 'bytes_per_row': round(p.bytes_per_row), 'gb': round(p.total / GB, 2),
         'source': 'measured' if p.measured else 'plan estimate'}
        for p in parts
    ]  # fmt: skip
    primary = sum(p.total for p in parts) + WAL_HEADROOM_BYTES
    rows.append({'part': 'WAL headroom, dump, logs', 'gb': round(WAL_HEADROOM_BYTES / GB, 2)})
    rows.append({'part': 'primary total', 'gb': round(primary / GB, 1)})
    rows.append({'part': 'reserve', 'gb': round(primary * RESERVE_FACTOR / GB, 1)})
    return rows


# ---------------------------------------------------------------- measuring the database

SIZE_QUERY: Final = (
    'SELECT pg_total_relation_size(c.oid)::bigint, c.reltuples::bigint '
    'FROM pg_class c WHERE c.oid = to_regclass(%s)'
)
VECTOR_TABLES_QUERY: Final = (
    "SELECT format('%I.%I', n.nspname, c.relname) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
    "WHERE n.nspname = 'vec' AND c.relkind = 'r' ORDER BY 1"
)


def measure(conn: Any, *, exact: bool = False) -> dict[str, dict[str, int]]:
    """``{table: {bytes, rows}}`` for every table of :data:`PARTS` and every vector table. ``rows`` is the planner's
    estimate after ``ANALYZE`` (``reltuples``), or ``count(*)`` with ``exact``."""
    names = [t for part in PARTS for t in part.tables]
    names += [r[0] for r in conn.execute(VECTOR_TABLES_QUERY).fetchall()]
    out: dict[str, dict[str, int]] = {}
    for name in names:
        found = conn.execute(SIZE_QUERY, (name,)).fetchone()
        if found is None:
            continue
        size, estimated = found
        rows = (
            int(
                conn.execute(
                    sql.SQL('SELECT count(*) FROM {}').format(sql.Identifier(*name.split('.')))
                ).fetchone()[0]
            )
            if exact
            else max(0, estimated)
        )
        out[name] = {'bytes': int(size), 'rows': rows}
    return out


def parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    m = sub.add_parser(
        'measure', help='bytes and rows per table of the database in the environment'
    )
    m.add_argument('--out', type=Path, required=True)
    m.add_argument('--exact', action='store_true', help='count(*) instead of the planner estimate')
    t = sub.add_parser('table', help='the re-derived 5.4 table and the stop-rule verdict')
    t.add_argument('--sizes', type=Path, help='the JSON of `measure` (else the plan estimates)')
    t.add_argument('--photos', type=int, default=plan.P1_PHOTOS)
    t.add_argument('--free-gb', type=float)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    a = parse(argv)
    if a.command == 'measure':
        from scripts.validation.ch2_seed_rows import connect_super, raw_of

        with connect_super() as sa:
            sizes = measure(raw_of(sa), exact=a.exact)
        a.out.write_text(json.dumps(sizes, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        sys.stdout.write(f'{len(sizes)} tables measured -> {a.out}\n')
        return 0
    measured = json.loads(a.sizes.read_text(encoding='utf-8')) if a.sizes else None
    project = plan.plan_for_photos(a.photos)
    parts = estimate_parts(project, measured)
    sys.stdout.write(json.dumps(table_rows(parts), indent=2) + '\n')
    if a.free_gb is not None:
        try:
            check_free(estimate_for(project, measured), int(a.free_gb * GB), f'{a.photos} photos')
        except StopRuleError as exc:
            sys.stderr.write(f'stop: {exc}\n')
            return 3
    return 0


if __name__ == '__main__':
    sys.exit(main())
