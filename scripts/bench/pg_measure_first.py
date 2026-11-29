"""The Postgres "measure first" rows of ``docs/research/postgres_extensions_survey.md``, before and after.

Rows (``--row trigram|tile_key|lz4|all``), each on a SCRATCH copy of the 500,000-photo replica
(``library_build_scale_replica.py``), three repetitions, the host load average recorded per repetition:

* ``trigram``  (survey 3.2): place and region suggestions with and without ``gin_trgm_ops`` indexes on
  ``geo_places`` and with the statement driven from ``photo_places``. Measurement, no bar.
* ``tile_key`` (survey 3.4): the map grid statement at zooms 2, 8 and 14, the product's against a stored
  interleaved tile key. Bar: p95 at most 300 ms at 500k (the ``map_cells`` budget).
* ``lz4``      (survey 3.7): pglz against lz4 for ``claims.payload``, ``events.payload`` and
  ``media_tracks.simplified``: write time, WAL, size, read time. Measurement, no bar.

The changes under test (indexes, the tile key column, the compression setting) are made ONLY in the scratch
database; the product's schema is never touched. ``--database`` must start with ``scratch_`` and must not
be the product's. ``--source-database`` makes the copy first with ``CREATE DATABASE ... TEMPLATE``
(https://www.postgresql.org/docs/18/manage-ag-templatedbs.html), which needs the source to have no other
connection: stop the API and workers of the replica stack first. Connect as the superuser through the libpq
environment (``PGHOST``, ``PGPORT``, ``PGUSER``, ``PGPASSWORD`` or ``PGPASSFILE``; never on the command
line). Statements run as the application role under row-level security.

    nice -n 15 .venv/bin/python scripts/bench/pg_measure_first.py --row all \\
        --source-database openprocessor --database scratch_pgm --project bench-main \\
        --out artifacts_local/bench/pg_measure_first

Writes ``pg_measure_first.json``, ``pg_measure_first.md`` and ``explain/<row>_<variant>.txt`` to ``--out``.
Run under the host lock (``oplock.sh shared``); label every result "replica". Offline checks of the
statements and the plan expectations: ``tests/bench/test_pg_measure_first.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo


REPO_ROOT: Final = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.bench import _pgm_harness as h, _pgm_rows as rows
from src.config.database import DatabaseSettings


if TYPE_CHECKING:
    from collections.abc import Sequence

DEFAULT_RUNS: Final = 30
DEFAULT_REPETITIONS: Final = 3
DEFAULT_LZ4_ROWS: Final = 200_000


def parse(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--row', choices=(*rows.ROWS, 'all'), default='all')
    p.add_argument('--database', required=True, help='the scratch database (scratch_*)')
    p.add_argument(
        '--source-database', help='copy this database to --database first (needs it idle)'
    )
    p.add_argument(
        '--recreate', action='store_true', help='drop an existing scratch database first'
    )
    p.add_argument('--project', required=True, help='slug of the replica project')
    p.add_argument('--runs', type=int, default=DEFAULT_RUNS, help='rounds per repetition')
    p.add_argument('--repetitions', type=int, default=DEFAULT_REPETITIONS)
    p.add_argument('--lz4-rows', type=int, default=DEFAULT_LZ4_ROWS)
    p.add_argument('--out', required=True, type=Path)
    return p.parse_args(argv)


def prepare_scratch(a: argparse.Namespace, product: str) -> None:
    """Refuse a non-scratch name, then (when asked) drop and copy the source."""
    h.check_scratch_name(a.database, product)
    if not a.source_database:
        return
    with psycopg.connect(make_conninfo(dbname='postgres'), autocommit=True) as admin:
        exists = admin.execute(
            'SELECT 1 FROM pg_database WHERE datname = %s', (a.database,)
        ).fetchone()
        if exists and not a.recreate:
            raise h.MeasureError(
                f'{a.database} exists: pass --recreate to drop it, or omit --source-database'
            )
        if exists:
            admin.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(a.database)))
        admin.execute(
            sql.SQL('CREATE DATABASE {} TEMPLATE {}').format(
                sql.Identifier(a.database), sql.Identifier(a.source_database)
            )
        )


def project_id(conn: psycopg.Connection[Any], slug: str) -> uuid.UUID:
    got = conn.execute('SELECT id FROM projects WHERE slug = %s', (slug,)).fetchone()
    if got is None:
        raise h.MeasureError(f'no project {slug!r} in the scratch database')
    return uuid.UUID(str(got[0]))


def main(argv: Sequence[str] | None = None) -> int:
    a = parse(argv)
    settings = DatabaseSettings.from_env()
    try:
        prepare_scratch(a, settings.name)
        plans = a.out / 'explain'
        plans.mkdir(parents=True, exist_ok=True)

        def save_plan(row: str, variant: str, text: str) -> None:
            (plans / f'{row}_{variant}.txt').write_text(text + '\n', encoding='utf-8')

        with psycopg.connect(make_conninfo(dbname=a.database), autocommit=True) as conn:
            if conn.execute('SELECT current_database()').fetchone() != (a.database,):
                raise h.MeasureError('connected to a different database than --database')
            ctx = rows.Context(
                conn, project_id(conn, a.project), settings.app_user, a.runs, a.repetitions,
                a.lz4_rows, save_plan,
            )  # fmt: skip
            names = list(rows.ROWS) if a.row == 'all' else [a.row]
            report: dict[str, Any] = {
                'label': 'replica',
                'database': a.database,
                'host': {'cpus': os.cpu_count(), 'load_avg': os.getloadavg()},
                'server': conn.execute('SHOW server_version').fetchone()[0],  # type: ignore[index]
                'rows': [rows.ROWS[n](ctx) for n in names],
            }
    except h.MeasureError as exc:
        print(f'refused: {exc}', file=sys.stderr)
        return 2
    (a.out / 'pg_measure_first.json').write_text(
        json.dumps(report, indent=2, default=str), encoding='utf-8'
    )
    (a.out / 'pg_measure_first.md').write_text(h.render_markdown(report), encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
