"""The three rows of ``pg_measure_first.py``: statements, DDL and the pure tile-key arithmetic.

Each row measures one plain-Postgres change of ``docs/research/postgres_extensions_survey.md`` (3.2
trigram index for place suggestions, 3.4 stored map tile key, 3.7 lz4 TOAST compression) as before and
after on the scratch copy. The product's own statements are imported, so a changed read changes the
row; the changes under test exist only in the scratch database.
"""

from __future__ import annotations

import math
import os
import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from psycopg import sql

from scripts.bench import _pgm_harness as h
from src.db.queries.item_filter.photos import in_box
from src.db.queries.item_filter.scope import Binder
from src.db.repos import library_search_reads as lsr
from src.db.repos.library_map_reads import cells_sql
from src.domain.geo_box import GeoBox


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import psycopg

MAP_BAR_MS: Final = 300.0
"""The 500k-photo p95 budget of ``map_cells`` in ``library_bench_budgets.py``."""
MAP_CELLS: Final = 500
SUGGEST_LIMIT: Final = 8

# -- trigram (survey 3.2) -------------------------------------------------------------------------

PREFIXES: Final = ('par', 'san f', 'new y', 'lon', 'mun', 'sao p', 'tok', 'spr')
PLACES_CURRENT: Final = lsr._PLACES.format(kept='')
ADMIN1_CURRENT: Final = lsr._ADMIN1.format(kept='')
PLACES_DRIVEN: Final = (
    'SELECT g.geonames_id, g.name, g.country_code, g.admin1_code, g.admin1_name '
    'FROM (SELECT DISTINCT pp.country_code, pp.admin1, pp.geonames_id FROM photo_places pp '
    'WHERE pp.project_id = :project) h JOIN geo_places g ON g.country_code = h.country_code '
    'AND g.admin1_code IS NOT DISTINCT FROM h.admin1 AND g.geonames_id = h.geonames_id '
    'WHERE (g.ascii_name ILIKE :pattern OR g.name ILIKE :pattern) '
    'ORDER BY g.population DESC NULLS LAST, g.geonames_id LIMIT :n'
)
ADMIN1_DRIVEN: Final = (
    'SELECT DISTINCT g.country_code, g.admin1_code, g.admin1_name '
    'FROM (SELECT DISTINCT pp.country_code, pp.admin1 FROM photo_places pp '
    'WHERE pp.project_id = :project AND pp.admin1 IS NOT NULL) h '
    'JOIN geo_places g ON g.country_code = h.country_code AND g.admin1_code = h.admin1 '
    'WHERE g.admin1_name ILIKE :pattern AND g.admin1_code IS NOT NULL '
    'ORDER BY g.admin1_name, g.country_code LIMIT :n'
)
TRIGRAM_INDEXES: Final = (
    ('ix_bench_geo_places_name_trgm', 'name'),
    ('ix_bench_geo_places_ascii_trgm', 'ascii_name'),
    ('ix_bench_geo_places_admin1_trgm', 'admin1_name'),
)
TRIGRAM_PLAN: Final = ('ix_bench_geo_places_name_trgm', 'ix_bench_geo_places_ascii_trgm')


def trigram_index_ddl() -> list[str]:
    """``CREATE INDEX`` of the three suggestion columns with ``gin_trgm_ops``
    (https://www.postgresql.org/docs/18/pgtrgm.html#PGTRGM-INDEX)."""
    return [
        f'CREATE INDEX {name} ON geo_places USING gin ({column} gin_trgm_ops)'
        for name, column in TRIGRAM_INDEXES
    ]


def trigram_calls(places: str, admin1: str, project: uuid.UUID) -> list[tuple[str, dict[str, Any]]]:
    """Every prefix against both statements, as one round of calls."""
    calls: list[tuple[str, dict[str, Any]]] = []
    for prefix in PREFIXES:
        binds = {'project': project, 'pattern': lsr._like(prefix), 'n': SUGGEST_LIMIT}
        calls += [(places, binds), (admin1, binds)]
    return calls


# -- map tile key (survey 3.4) --------------------------------------------------------------------

KEY_ZOOM: Final = 20
MAP_ZOOMS: Final = (2, 8, 14)
MAX_LAT: Final = 85.0511287798


def spread_bits(v: int) -> int:
    """The bits of a 20-bit number moved to the even positions (Morton code,
    https://en.wikipedia.org/wiki/Z-order_curve)."""
    for shift, mask in SPREAD_STEPS:
        v = (v | v << shift) & mask
    return v


def morton(x: int, y: int) -> int:
    return spread_bits(x) << 1 | spread_bits(y)


def tile_xy(lon: float, lat: float, zoom: int) -> tuple[int, int]:
    """The web-mercator tile of a point: the product's cell formula
    (``photo_reads.map_grid_statement``), clamped to the map."""
    n = 1 << zoom
    lat = max(-MAX_LAT, min(MAX_LAT, lat))
    r = math.radians(lat)
    x = math.floor((lon + 180) / 360 * n)
    y = math.floor((1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * n)
    return max(0, min(n - 1, x)), max(0, min(n - 1, y))


def tile_key(lon: float, lat: float) -> int:
    """The interleaved tile key at ``KEY_ZOOM``; the cell at zoom ``z`` is ``key >> 2 * (20 - z)``."""
    return morton(*tile_xy(lon, lat, KEY_ZOOM))


def tile_box(x0: int, y0: int, x1: int, y1: int, zoom: int) -> GeoBox:
    """The degrees box that exactly covers tiles ``x0..x1`` by ``y0..y1`` (inclusive) at ``zoom``."""
    n = 1 << zoom

    def lat_of(y: int) -> float:
        return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))

    return GeoBox(
        west=x0 / n * 360 - 180,
        south=lat_of(y1 + 1),
        east=(x1 + 1) / n * 360 - 180,
        north=lat_of(y0),
    )


def viewport_tiles(lon: float, lat: float, zoom: int) -> tuple[int, int, int, int]:
    """The tile rectangle of a viewport: the whole world at zoom 2 or less, else 3 by 3 tiles
    around the point."""
    n = 1 << zoom
    if zoom <= 2:
        return 0, 0, n - 1, n - 1
    x, y = tile_xy(lon, lat, zoom)
    return max(0, x - 1), max(0, y - 1), min(n - 1, x + 1), min(n - 1, y + 1)


def key_ranges(rect: tuple[int, int, int, int], zoom: int) -> tuple[list[int], list[int]]:
    """The inclusive key range of every tile of the rectangle at ``KEY_ZOOM``."""
    x0, y0, x1, y1 = rect
    shift = 2 * (KEY_ZOOM - zoom)
    los, his = [], []
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            cell = morton(x, y)
            los.append(cell << shift)
            his.append(((cell + 1) << shift) - 1)
    return los, his


SPREAD_STEPS: Final = (
    (16, 0x0000FFFF0000FFFF),
    (8, 0x00FF00FF00FF00FF),
    (4, 0x0F0F0F0F0F0F0F0F),
    (2, 0x3333333333333333),
    (1, 0x5555555555555555),
)


def _spread_sql(v: str) -> str:
    """The SQL of :func:`spread_bits`: one call of the step function per step, each using its input once."""
    expr = v
    for shift, mask in SPREAD_STEPS:
        expr = f'public.bench_spread_step({expr}, {shift}, {mask}::bigint)'
    return expr


def tile_key_function_ddl() -> list[str]:
    """The immutable function the stored column calls (a stored generated column may call only
    immutable functions; https://www.postgresql.org/docs/18/ddl-generated-columns.html)."""
    n = 1 << KEY_ZOOM
    x = f'least({n - 1}, greatest(0, floor((p_lon + 180) / 360 * {n})::bigint))'
    r = f'radians(least({MAX_LAT}, greatest(-{MAX_LAT}, p_lat)))'
    y = f'least({n - 1}, greatest(0, floor((1 - ln(tan({r}) + 1 / cos({r})) / pi()) / 2 * {n})::bigint))'
    return [
        (
            'CREATE OR REPLACE FUNCTION public.bench_spread_step(p_v bigint, p_shift int, p_mask bigint) '
            'RETURNS bigint LANGUAGE sql IMMUTABLE PARALLEL SAFE AS $$ SELECT (p_v | (p_v << p_shift)) & p_mask $$'
        ),
        (
            'CREATE OR REPLACE FUNCTION public.bench_spread_bits(p_v bigint) RETURNS bigint '
            f'LANGUAGE sql IMMUTABLE PARALLEL SAFE AS $$ SELECT {_spread_sql("p_v")} $$'
        ),
        (
            'CREATE OR REPLACE FUNCTION public.bench_tile_key(p_lon double precision, p_lat double precision) '
            'RETURNS bigint LANGUAGE sql IMMUTABLE PARALLEL SAFE AS $$ SELECT '
            f'public.bench_spread_bits({x}) << 1 | public.bench_spread_bits({y}) $$'
        ),
    ]


TILE_KEY_INDEX: Final = 'ix_bench_photo_state_tile'
TILE_KEY_PLAN: Final = ('Index Only Scan', TILE_KEY_INDEX)


def tile_key_column_ddl(app_role: str) -> list[str]:
    """The stored column, its covering index and the read grant, on the scratch ``photo_state``."""
    return [
        (
            'ALTER TABLE photo_state ADD COLUMN tile_key bigint '
            'GENERATED ALWAYS AS (public.bench_tile_key(lon, lat)) STORED'
        ),
        (
            f'CREATE INDEX {TILE_KEY_INDEX} ON photo_state (project_id, tile_key) '
            'INCLUDE (lat, lon, photo_key) WHERE lat IS NOT NULL'
        ),
        sql.SQL('GRANT SELECT (tile_key) ON photo_state TO {}')
        .format(sql.Identifier(app_role))
        .as_string(),
    ]


MAP_AFTER: Final = (
    'SELECT s.tile_key >> :shift AS cell, count(*) AS n, avg(s.lat) AS clat, avg(s.lon) AS clon, '
    'min(s.photo_key) AS pin FROM photo_state s '
    'JOIN unnest(CAST(:los AS bigint[]), CAST(:his AS bigint[])) AS r(lo, hi) '
    'ON s.tile_key BETWEEN r.lo AND r.hi '
    'WHERE s.project_id = :project AND s.lat IS NOT NULL GROUP BY 1 LIMIT :cells'
)


def map_before(box: GeoBox) -> tuple[str, dict[str, Any]]:
    """The product's cell statement over the viewport box (the definer function reads the GiST
    index, as ``library_map_reads.map_grid`` does), and its binds besides the project and zoom."""
    binder = Binder(prefix='mbx')
    conjunct = in_box(box, binder, 's', 'photo_state')
    return cells_sql([conjunct], coarse=False, with_pin=True), dict(binder.params)


# -- lz4 (survey 3.7) -----------------------------------------------------------------------------

LZ4_COLUMNS: Final = (
    ('claims', 'payload'),
    ('events', 'payload'),
    ('media_tracks', 'simplified'),
)
SAMPLE_CAP: Final = 100_000
LZ4_METHODS: Final = ('pglz', 'lz4')


def lz4_statements(table: str, column: str, method: str, rows: int) -> dict[str, str]:
    """The statements of one variant: create the copy, set the column's method (applies to values
    written afterwards; https://www.postgresql.org/docs/18/sql-altertable.html), fill it by repeating
    the source rows, read it back, and the sizes."""
    if method not in LZ4_METHODS:
        raise h.MeasureError(f'unknown compression method {method!r}')
    copy = f'bench_{table}_{method}'
    ident = sql.Identifier
    return {
        'drop': f'DROP TABLE IF EXISTS {copy}',
        'create': f'CREATE TABLE {copy} (LIKE {table} INCLUDING DEFAULTS)',
        'method': sql.SQL('ALTER TABLE {} ALTER COLUMN {} SET COMPRESSION {}')
        .format(ident(copy), ident(column), sql.SQL(method))
        .as_string(),
        'fill': (
            f'INSERT INTO {copy} SELECT s.* FROM (SELECT * FROM {table} LIMIT {SAMPLE_CAP}) s '  # nosec B608  fixed names
            f'CROSS JOIN generate_series(1, {{k}}) LIMIT {rows}'
        ),
        'read': f'SELECT sum(octet_length({column}::text)) FROM {copy}',  # nosec B608  fixed names
        'methods': (
            f"SELECT coalesce(pg_column_compression({column}), 'none'), count(*) FROM {copy} "  # nosec B608  fixed names
            'GROUP BY 1'
        ),
        'sizes': (
            f"SELECT pg_table_size('{copy}'::regclass), "  # nosec B608  fixed names
            f"pg_table_size(reltoastrelid) FROM pg_class WHERE oid = '{copy}'::regclass"
        ),
    }


def sample_repeat(source_rows: int, rows: int) -> int:
    """How many times the sampled rows repeat to reach ``rows``."""
    return max(1, math.ceil(rows / max(1, min(source_rows, SAMPLE_CAP))))


# -- the runs (bench window only) -----------------------------------------------------------------


@dataclass(frozen=True)
class Context:
    conn: psycopg.Connection[Any]
    project: uuid.UUID
    app_role: str
    runs: int
    repetitions: int
    lz4_rows: int
    save_plan: Callable[[str, str, str], None]
    """Called with (row, variant, plan text) to store a plan."""


def _row(name: str, measures: str, bar: str, columns: Sequence[str]) -> dict[str, Any]:
    return {'name': name, 'measures': measures, 'bar': bar, 'columns': list(columns), 'results': []}


def run_trigram(c: Context) -> dict[str, Any]:
    row = _row(
        'trigram',
        'p50/p95 of every place and region suggestion (8 prefixes, both statements) as the app '
        'role: current statements without an index, the same driven from photo_places, and with '
        'three gin_trgm_ops indexes (build time and size recorded).',
        'measurement, no bar; adopt the index only if the plan uses it and p95 beats the '
        'no-index run by more than the repetitions differ',
        ['p50_ms', 'p95_ms', 'plan_ok', 'load_1m', 'index_mb', 'build_s'],
    )
    variants = {
        'no_index': (PLACES_CURRENT, ADMIN1_CURRENT),
        'driven': (PLACES_DRIVEN, ADMIN1_DRIVEN),
    }
    extra: dict[str, Any] = {}
    p95s: dict[str, list[float]] = {}
    for stage in ('before', 'after'):
        if stage == 'after':
            started = time.perf_counter()
            for ddl in trigram_index_ddl():
                h.run(c.conn, ddl)
            h.run(c.conn, 'ANALYZE geo_places')
            extra = {
                'build_s': round(time.perf_counter() - started, 2),
                'index_mb': round(_index_bytes(c.conn) / 1e6, 1),
            }
            variants = {'trigram': (PLACES_CURRENT, ADMIN1_CURRENT)}
        for variant, (places, admin1) in variants.items():
            calls = trigram_calls(places, admin1, c.project)
            plan = h.explain(c.conn, c.app_role, c.project, places, calls[0][1])
            c.save_plan('trigram', variant, plan)
            for rep in range(1, c.repetitions + 1):
                s = h.summarise(h.time_statements(c.conn, c.app_role, c.project, calls, c.runs))
                p95s.setdefault(variant, []).append(s.p95)
                row['results'].append(
                    {'variant': variant, 'rep': rep, **h.spread_dict(s), **extra}
                    | {'plan_ok': h.plan_has(plan, TRIGRAM_PLAN) if variant == 'trigram' else 'n/a'}
                )
    row['verdict'] = ', '.join(f'{v}: max p95 {max(p):.1f} ms' for v, p in p95s.items())
    return row


def _index_bytes(conn: psycopg.Connection[Any]) -> int:
    names = [n for n, _ in TRIGRAM_INDEXES]
    got = conn.execute(
        'SELECT sum(pg_relation_size(c.oid)) FROM pg_class c WHERE c.relname = ANY(%s)', (names,)
    ).fetchone()
    return int(got[0]) if got and got[0] else 0


def _centre(conn: psycopg.Connection[Any], project: uuid.UUID) -> tuple[float, float, int]:
    got = conn.execute(
        'SELECT avg(lon), avg(lat), count(*) FROM photo_state WHERE project_id = %s AND lat IS NOT NULL',
        (project,),
    ).fetchone()
    if not got or not got[2]:
        raise h.MeasureError('the project has no located photos: the map row needs the replica')
    return float(got[0]), float(got[1]), int(got[2])


def run_tile_key(c: Context) -> dict[str, Any]:
    lon, lat, located = _centre(c.conn, c.project)
    row = _row(
        'tile_key',
        f'p95 of the map grid statement at zooms {", ".join(map(str, MAP_ZOOMS))} over {located} '
        'located photos as the app role: the product statement (GiST box read) against a stored '
        'interleaved tile key with a covering index and a key-range join. Cell counts and the photo '
        'total of both are compared per zoom.',
        f'p95 at most {MAP_BAR_MS:.0f} ms at 500k (the `map_cells` budget of library_bench_budgets.py)',
        ['zoom', 'p50_ms', 'p95_ms', 'cells', 'photos', 'plan_ok', 'load_1m'],
    )
    verdicts: dict[str, list[float]] = {}
    for stmt in tile_key_function_ddl():
        h.run(c.conn, stmt)
    for stage in ('before', 'after'):
        if stage == 'after':
            started = time.perf_counter()
            for ddl in tile_key_column_ddl(c.app_role):
                h.run(c.conn, ddl)
            h.run(c.conn, 'ANALYZE photo_state')
            row['build_s'] = round(time.perf_counter() - started, 2)
            row['key_mismatches'] = _key_mismatches(c)
        for zoom in MAP_ZOOMS:
            rect = viewport_tiles(lon, lat, zoom)
            if stage == 'before':
                statement, binds = map_before(tile_box(*rect, zoom))
                binds |= {'project': c.project, 'z': zoom, 'cells': MAP_CELLS + 1}
            else:
                los, his = key_ranges(rect, zoom)
                statement = MAP_AFTER
                binds = {
                    'project': c.project, 'shift': 2 * (KEY_ZOOM - zoom), 'los': los, 'his': his,
                    'cells': MAP_CELLS + 1,
                }  # fmt: skip
            variant = 'product' if stage == 'before' else 'tile_key'
            plan = h.explain(c.conn, c.app_role, c.project, statement, binds)
            c.save_plan('tile_key', f'{variant}_z{zoom}', plan)
            cells, photos = _answer(c, statement, binds)
            for rep in range(1, c.repetitions + 1):
                s = h.summarise(
                    h.time_statements(c.conn, c.app_role, c.project, [(statement, binds)], c.runs)
                )
                verdicts.setdefault(variant, []).append(s.p95)
                row['results'].append(
                    {'variant': variant, 'rep': rep, 'zoom': zoom, **h.spread_dict(s)}
                    | {'cells': cells, 'photos': photos}
                    | {'plan_ok': h.plan_has(plan, TILE_KEY_PLAN) if stage == 'after' else 'n/a'}
                )
    row['verdict'] = f'key mismatches {row["key_mismatches"]}; ' + '; '.join(
        f'{v}: {h.over_bar(p, MAP_BAR_MS)} (max p95 {max(p):.1f} ms)' for v, p in verdicts.items()
    )
    return row


def _key_mismatches(c: Context) -> int:
    """Rows of a 1,000-row sample whose stored key differs from the Python reference: the SQL function
    must agree with :func:`tile_key` or the after-run measures a wrong key."""
    sample = h.run(
        c.conn,
        'SELECT lon, lat, tile_key FROM photo_state WHERE lat IS NOT NULL LIMIT 1000',
    ).fetchall()
    return sum(1 for lon, lat, key in sample if tile_key(lon, lat) != key)


def _answer(c: Context, statement: str, binds: dict[str, Any]) -> tuple[int, int]:
    """``(cells, photos)`` the statement returns, the photos from its ``n`` column."""
    with h.app_scope(c.conn, c.app_role, c.project):
        cursor = h.run(c.conn, h.to_psycopg(statement), binds)
        names = [d.name for d in cursor.description or ()]
        rows = cursor.fetchall()
    return len(rows), sum(int(r[names.index('n')]) for r in rows)


def run_lz4(c: Context) -> dict[str, Any]:
    row = _row(
        'lz4',
        'write time, WAL bytes, table and TOAST size and full-read time of a copy of '
        'claims.payload, events.payload and media_tracks.simplified filled to the same row count '
        'by repeating the real rows of the replica, once with pglz and once with lz4 per column.',
        'measurement, no bar; adopt lz4 if the copy is smaller and writes and reads are not slower '
        'than the repetitions differ. Values under the 2 kB TOAST threshold are not compressed by '
        'either method',
        ['table', 'write_s', 'wal_mb', 'table_mb', 'toast_mb', 'read_s', 'methods', 'load_1m'],
    )
    skipped: list[str] = []
    for table, column in LZ4_COLUMNS:
        n = _scalar(c.conn, f'SELECT count(*) FROM {table}')  # nosec B608  fixed names
        if not n:
            skipped.append(f'{table}: no rows to sample')
            continue
        k = sample_repeat(int(n), c.lz4_rows)
        for rep in range(1, c.repetitions + 1):
            for method in LZ4_METHODS:
                row['results'].append(_lz4_once(c, table, column, method, rep, k))
    if skipped:
        row['skipped'] = '; '.join(skipped) if not row['results'] else ''
        row['notes'] = skipped
    row['verdict'] = 'see the table: compare lz4 with pglz per table'
    return row


def _scalar(
    conn: psycopg.Connection[Any], statement: str, params: Sequence[Any] | None = None
) -> Any:
    got = h.run(conn, statement, params).fetchone()
    return got[0] if got else None


def _lz4_once(c: Context, table: str, column: str, method: str, rep: int, k: int) -> dict[str, Any]:
    st = lz4_statements(table, column, method, c.lz4_rows)
    for name in ('drop', 'create', 'method'):
        h.run(c.conn, st[name])
    lsn0 = _scalar(c.conn, 'SELECT pg_current_wal_lsn()')
    started = time.perf_counter()
    h.run(c.conn, st['fill'].format(k=k))
    write_s = time.perf_counter() - started
    wal = _scalar(c.conn, 'SELECT pg_wal_lsn_diff(pg_current_wal_lsn(), %s)', (lsn0,))
    h.run(c.conn, f'VACUUM ANALYZE bench_{table}_{method}')  # nosec B608  fixed names
    started = time.perf_counter()
    h.run(c.conn, st['read']).fetchall()
    read_s = time.perf_counter() - started
    table_b, toast_b = h.run(c.conn, st['sizes']).fetchone() or (0, 0)
    methods = dict(h.run(c.conn, st['methods']).fetchall())
    h.run(c.conn, st['drop'])
    return {
        'variant': method, 'rep': rep, 'table': table, 'write_s': round(write_s, 2),
        'wal_mb': round(float(wal) / 1e6, 1), 'table_mb': round(table_b / 1e6, 1),
        'toast_mb': round((toast_b or 0) / 1e6, 1), 'read_s': round(read_s, 2),
        'methods': methods, 'load_1m': os.getloadavg()[0],
    }  # fmt: skip


ROWS: Final = {'trigram': run_trigram, 'tile_key': run_tile_key, 'lz4': run_lz4}
