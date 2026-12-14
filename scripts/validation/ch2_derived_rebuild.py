#!/usr/bin/env python3
"""Chapter 2 acceptance steps 2 and 3: the derived tables come back from the record (plan 15c section 4).

``--step states`` (step 2): snapshot ``item_state`` and ``box_state`` (a hash per row, without
``created_at``, ``updated_at`` and identity columns) and every summary (its ``_now`` view, zero rows left out),
delete them with the summary tables and ``sum_deltas`` of the project, rebuild with ``rebuild_states`` and
``rebuild_tallies`` (the product's path for every summary kind), and every state row and every summary row must
equal its earlier value. ``rebuild_tallies`` must correct no key of a kind the fold feeds; the photo summary
(``KIND_PHOTOS``) comes from photo and capture rows the fold does not replay, so it is restored by a
correction and only its result is compared. The vector tables are hashed before and after: the rebuild must not touch them.
(There is no ``VectorIndex.rebuild`` in the tree yet; the approximate index is gate B's.)

``--step results`` (step 3): save every rebuildable result row (no ``op_id``, no ``import_id``) of the
tables in ``REPLAY_TABLES``, empty them, write them back, drop and rebuild the state as in step 2. Every
claim must still attach to an item and every state row must equal its earlier hash. The analysers
themselves are not run: this checks the record and the fold, the analysers' output is the saved copy.

The snapshots live in the schema ``ch2_gate``, which a run drops at its end. A schema found at the start is a
killed run's (the timeout of ``ch2_gate.sh`` kills mid-rebuild, so no ``finally`` ran): the derived rows may be
half built, so the run empties and rebuilds them from the record before it snapshots anything. The script takes
no lock and prints progress lines, counts and differences, and no bar on a time. Exit 0 green, 1 a difference,
2 a usage error.

Usage: python scripts/validation/ch2_derived_rebuild.py --project <slug> [--step states|results|all]
"""

from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ch2_fold_ranges as fold
import ch2_seed_rows as seed


SCHEMA: Final = 'ch2_gate'
STATE_TABLES: Final = {
    'item_state': 'item_key::text',
    'box_state': "item_key::text || '/' || box_id",
}
VOLATILE: Final = ('created_at', 'updated_at')
REPLAY_TABLES: Final = (
    'detections', 'class_opinions', 'item_region_results', 'probe_predictions', 'item_scores',
    'item_projections', 'assist_answers',
)  # fmt: skip
"""Result tables no other table points at (a key that changes on re-insert would orphan a child)."""
SHOW: Final = 20


@dataclass
class Diff:
    """Rows of two snapshots that differ: present on one side only, or with another hash."""

    missing: list[str] = field(default_factory=list)
    """In the earlier snapshot, gone after the rebuild."""
    extra: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    total: int = 0

    @property
    def ok(self) -> bool:
        return not (self.missing or self.extra or self.changed or self.total)

    def render(self, name: str) -> str:
        if self.ok:
            return f'{name}: equal'
        return (
            f'{name}: {self.total} rows differ; missing={self.missing[:SHOW]} '
            f'extra={self.extra[:SHOW]} changed={self.changed[:SHOW]}'
        )


def classify(pairs: Sequence[tuple[str, str | None, str | None]], total: int | None = None) -> Diff:
    """``pairs`` are ``(key, hash before, hash after)`` for rows whose hashes differ."""
    diff = Diff(total=len(pairs) if total is None else total)
    for key, before, after in pairs:
        if after is None:
            diff.missing.append(key)
        elif before is None:
            diff.extra.append(key)
        else:
            diff.changed.append(key)
    return diff


def _hash_exclusions(conn: Any, table: str) -> list[str]:
    """The columns a row's hash leaves out: the timestamps, and every identity column (a surrogate key
    such as ``box_state.box_row_key`` is new whenever the row is inserted again)."""
    identity = conn.execute(
        'SELECT column_name FROM information_schema.columns WHERE table_schema = %s '
        "AND table_name = %s AND is_identity = 'YES' ORDER BY ordinal_position",
        ('public', table),
    ).fetchall()
    return [*VOLATILE, *(row[0] for row in identity)]


def _snapshot(conn: Any, project: uuid.UUID, table: str, key: str, tag: str) -> None:
    drops = ', '.join(f"'{c}'" for c in _hash_exclusions(conn, table))
    conn.execute(
        f'CREATE TABLE {SCHEMA}.{table}_{tag} AS SELECT {key} AS k, '  # nosec B608  fixed names
        f'md5((to_jsonb(t) - ARRAY[{drops}])::text) AS h FROM {table} t WHERE project_id = %s',
        (project,),
    )
    conn.execute(f'ALTER TABLE {SCHEMA}.{table}_{tag} ADD PRIMARY KEY (k)')  # nosec B608


def _compare(conn: Any, table: str) -> Diff:
    b, a = f'{SCHEMA}.{table}_before', f'{SCHEMA}.{table}_after'
    where = f'FROM {b} b FULL JOIN {a} a ON a.k = b.k WHERE b.h IS DISTINCT FROM a.h'
    total = conn.execute(f'SELECT count(*) {where}').fetchone()[0]  # nosec B608
    rows = conn.execute(
        f'SELECT coalesce(b.k, a.k), b.h, a.h {where} ORDER BY 1 LIMIT {SHOW}'  # nosec B608
    ).fetchall()
    return classify(rows, total)


def _vector_digest(conn: Any, project: uuid.UUID) -> dict[str, tuple[int, int]]:
    """Per vector table of the project: row count and an order-free sum of row hashes.

    The name is the catalog's ``vector_table`` (``src/db/vector_ddl.py`` builds it); never rebuilt by hand.
    """
    names = conn.execute(
        'SELECT s.vector_table FROM embedding_spaces s WHERE s.project_id = %s ORDER BY 1',
        (project,),
    ).fetchall()
    out = {}
    for (name,) in names:
        out[name] = conn.execute(
            f"SELECT count(*), coalesce(sum(('x' || left(md5(t::text), 15))::bit(60)::bigint), 0) FROM {name} t"  # nosec B608
        ).fetchone()
    return out


def _drop_derived(conn: Any, project: uuid.UUID) -> None:
    """Empty the derived tables of the project: the state, every summary and the delta log."""
    from src.db.repos.sum_compact import SPECS

    tables = [*STATE_TABLES, *(spec.table for spec in SPECS), 'sum_deltas']
    for table in dict.fromkeys(tables):
        conn.execute(f'DELETE FROM {table} WHERE project_id = %s', (project,))  # nosec B608  names of the code


def _summary_snapshot(conn: Any, project: uuid.UUID, tag: str) -> list[str]:
    """Copy each summary's ``_now`` view, summed per key (keys with a non-zero measure), into ``ch2_gate``."""
    from src.db.repos.sum_compact import SPECS

    made = []
    for spec in SPECS:
        keys = ', '.join(spec.keys)
        sums = ', '.join(f'sum({m}) AS {m}' for m in spec.measures)
        live = ' OR '.join(f'sum({m}) <> 0' for m in spec.measures)
        name = f'{SCHEMA}.s{spec.kind}_{tag}'
        # the _now view is the base table and the delta rows, not grouped: the same counts can sit in
        # different rows (a rebuild in key ranges leaves other delta rows than one in a single range)
        conn.execute(
            f'CREATE TABLE {name} AS SELECT {keys}, {sums} FROM {spec.view} '  # nosec B608  names of the code
            f'WHERE project_id = %s GROUP BY {keys} HAVING {live}',
            (project,),
        )
        made.append(f's{spec.kind}')
    return made


def _compare_summaries(conn: Any) -> dict[str, int]:
    """Per summary: rows that differ between the ``before`` and ``after`` copies (either side only)."""
    differ = {}
    from src.db.repos.sum_compact import SPECS

    for spec in SPECS:
        b, a = f'{SCHEMA}.s{spec.kind}_before', f'{SCHEMA}.s{spec.kind}_after'
        differ[spec.table] = conn.execute(
            f'SELECT (SELECT count(*) FROM (SELECT * FROM {b} EXCEPT SELECT * FROM {a}) x) '  # nosec B608
            f'+ (SELECT count(*) FROM (SELECT * FROM {a} EXCEPT SELECT * FROM {b}) y)'
        ).fetchone()[0]
    return differ


def _anchor(conn: Any, project: uuid.UUID) -> int:
    """Claims about an item or box that no item row of its photo matches (must be none)."""
    return int(
        conn.execute(
            "SELECT count(*) FROM claims c WHERE c.project_id = %s AND c.subject_kind IN ('item', 'box') "
            'AND NOT EXISTS (SELECT 1 FROM items i WHERE i.photo_key = c.photo_key AND i.crop_id = c.subject_crop_id)',
            (project,),
        ).fetchone()[0]
    )


def _run_rebuild(project: uuid.UUID) -> tuple[Any, dict[int, int]]:
    """``rebuild_states`` (it writes the deltas of the rows it stores), then ``rebuild_tallies``."""
    from src.db.engine import run_with_engine

    async def both() -> tuple[Any, dict[int, int]]:
        outcome = await fold.refold(project)
        return outcome, await seed.settle(project)

    return asyncio.run(run_with_engine(both(), 'op-ch2-rebuild'))


def _say(message: str) -> None:
    sys.stdout.write(f'.. {message}\n')
    sys.stdout.flush()


def _killed_run_left_state(conn: Any) -> bool:
    return (
        conn.execute(
            'SELECT 1 FROM information_schema.schemata WHERE schema_name = %s', (SCHEMA,)
        ).fetchone()
        is not None
    )


def recover_killed_run(conn: Any, project: uuid.UUID) -> bool:
    """Start clean: a ``ch2_gate`` schema is a killed run's, whose derived rows may be half built.

    Drops the schema, empties the derived tables and rebuilds them from the record, so the next snapshot is
    of a complete state. Returns whether a killed run was found.
    """
    if not _killed_run_left_state(conn):
        return False
    _say(f'schema {SCHEMA} exists: a killed run; emptying and rebuilding the derived rows first')
    conn.rollback()
    conn.execute(f'DROP SCHEMA {SCHEMA} CASCADE')
    _drop_derived(conn, project)
    conn.commit()
    _run_rebuild(project)
    conn.commit()
    return True


def _report(name: str, ok: bool, detail: str) -> bool:
    sys.stdout.write(f'{"PASS" if ok else "FAIL"} {name}: {detail}\n')
    return ok


def _states_round(
    conn: Any, project: uuid.UUID, disturb: Callable[[], None] | None = None
) -> list[bool]:
    _say('snapshot of item_state and box_state, digest of the vector tables')
    for table, key in STATE_TABLES.items():
        _snapshot(conn, project, table, key, 'before')
    _summary_snapshot(conn, project, 'before')
    vectors_before = _vector_digest(conn, project)
    states_before = {t: conn.execute(f'SELECT count(*) FROM {t} WHERE project_id = %s', (project,)).fetchone()[0]  # nosec B608
                     for t in STATE_TABLES}  # fmt: skip
    if disturb is not None:
        disturb()
    _say('emptying the derived tables of the project')
    _drop_derived(conn, project)
    conn.commit()
    _say('rebuilding from the record, then the tallies')
    outcome, corrected = _run_rebuild(project)
    conn.commit()
    results = [
        _report(
            'rebuild_states',
            outcome.finished,
            f'{outcome.items_seen} items, {outcome.rows_written} rows written',
        )
    ]
    for table, key in STATE_TABLES.items():
        _snapshot(conn, project, table, key, 'after')
        diff = _compare(conn, table)
        results.append(
            _report(
                f'{table} equals before ({states_before[table]} rows)', diff.ok, diff.render(table)
            )
        )
    from src.domain.tallies import KIND_PHOTOS

    fold_kinds = {kind: n for kind, n in corrected.items() if kind != KIND_PHOTOS}
    results.append(
        _report(
            'rebuild_tallies corrects no key of a kind the fold feeds',
            not any(fold_kinds.values()),
            f'corrected per kind: {corrected}',
        )
    )
    _summary_snapshot(conn, project, 'after')
    differ = _compare_summaries(conn)
    results.append(
        _report(
            'every summary equals before (rebuild_tallies restored it)',
            not any(differ.values()),
            f'rows that differ per summary: {differ}',
        )
    )
    results.append(
        _report(
            'vector tables untouched',
            _vector_digest(conn, project) == vectors_before,
            f'{len(vectors_before)} table(s)',
        )
    )
    return results


def _replay_results(conn: Any, project: uuid.UUID) -> dict[str, int]:
    """Save, empty and write back the rebuildable result rows; the rows saved per table."""
    saved: dict[str, int] = {}
    for table in REPLAY_TABLES:
        cols = [
            r[0]
            for r in conn.execute(
                'SELECT column_name FROM information_schema.columns WHERE table_name = %s '
                "AND table_schema = 'public' AND is_identity = 'NO' ORDER BY ordinal_position",
                (table,),
            )
        ]
        marks = [f'{c} IS NULL' for c in ('op_id', 'import_id') if c in cols]
        rebuildable = ' AND '.join(['project_id = %s', *marks])
        names = ', '.join(cols)
        copy = f'{SCHEMA}.{table}_saved'
        conn.execute(
            f'CREATE TABLE {copy} AS SELECT {names} FROM {table} WHERE {rebuildable}',  # nosec B608
            (project,),
        )
        saved[table] = conn.execute(f'SELECT count(*) FROM {copy}').fetchone()[0]  # nosec B608
        conn.execute(f'DELETE FROM {table} WHERE {rebuildable}', (project,))  # nosec B608
        conn.execute(f'INSERT INTO {table} ({names}) SELECT {names} FROM {copy}')  # nosec B608
    return saved


def _results_round(conn: Any, project: uuid.UUID) -> list[bool]:
    saved: dict[str, int] = {}

    def disturb() -> None:
        saved.update(_replay_results(conn, project))

    results = _states_round(conn, project, disturb)
    unattached = _anchor(conn, project)
    results.append(_report('result rows written back', True, str(saved)))
    results.append(
        _report('every claim attaches to an item', unattached == 0, f'{unattached} unattached')
    )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = seed.project_parser(__doc__.split('\n\n')[0])
    parser.add_argument('--step', choices=('states', 'results', 'all'), default='all')
    args = parser.parse_args(argv)
    try:
        slug = seed.require_project(args.project)
        seed.bind_gate_actor('rebuild the derived rows of the gate project')
        with seed.connect_super() as sa:
            conn = seed.raw_of(sa)
            project = seed.project_id_of(conn, slug)
            recover_killed_run(conn, project)
            conn.execute(f'DROP SCHEMA IF EXISTS {SCHEMA} CASCADE')
            conn.execute(f'CREATE SCHEMA {SCHEMA}')
            results: list[bool] = []
            try:
                if args.step in ('states', 'all'):
                    results += _states_round(conn, project)
                    conn.execute(f'DROP SCHEMA {SCHEMA} CASCADE')
                    conn.execute(f'CREATE SCHEMA {SCHEMA}')
                if args.step in ('results', 'all'):
                    results += _results_round(conn, project)
            finally:
                conn.rollback()
                conn.execute(f'DROP SCHEMA IF EXISTS {SCHEMA} CASCADE')
                conn.commit()
    except seed.GateScriptError as exc:
        sys.stderr.write(f'error: {exc}\n')
        return 2
    return 0 if all(results) else 1


if __name__ == '__main__':
    sys.exit(main())
