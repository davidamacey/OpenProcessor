"""The pure parts of the Postgres measure-first bench: statements build and bind completely, the tile key
agrees with the product's cell formula, the plan expectations name the indexes the DDL creates."""

from __future__ import annotations

import re
import uuid

import pytest

from scripts.bench import _pgm_harness as h, _pgm_rows as r


PROJECT = uuid.UUID('00000000-0000-4000-8000-000000000001')
_NAME = re.compile(r'(?<![:\w]):([a-z_][a-z0-9_]*)')


def _unbound(statement: str, binds: dict[str, object]) -> set[str]:
    return set(_NAME.findall(statement)) - set(binds)


@pytest.mark.parametrize('name', ['openprocessor', 'prod_scratch', 'Scratch_A', 'scratch-x', ''])
def test_scratch_name_refuses_anything_else(name: str) -> None:
    with pytest.raises(h.MeasureError):
        h.check_scratch_name(name, 'openprocessor')


def test_scratch_name_refuses_the_product_even_with_the_prefix() -> None:
    with pytest.raises(h.MeasureError, match='product'):
        h.check_scratch_name('scratch_live', 'scratch_live')
    assert h.check_scratch_name('scratch_pgm', 'openprocessor') == 'scratch_pgm'


def test_to_psycopg_keeps_casts_and_doubles_percent() -> None:
    out = h.to_psycopg("SELECT CAST(:a AS int), :b::text, 'x%' WHERE y = :a")
    assert out == "SELECT CAST(%(a)s AS int), %(b)s::text, 'x%%' WHERE y = %(a)s"


def test_trigram_calls_bind_every_name_and_cover_both_statements() -> None:
    calls = r.trigram_calls(r.PLACES_CURRENT, r.ADMIN1_CURRENT, PROJECT)
    assert len(calls) == 2 * len(r.PREFIXES)
    for statement, binds in calls:
        assert _unbound(statement, binds) == set()
    for statement in (r.PLACES_DRIVEN, r.ADMIN1_DRIVEN):
        assert _unbound(statement, {'project': 1, 'pattern': 1, 'n': 1}) == set()


def test_trigram_prefix_is_escaped_like_the_product() -> None:
    (_, binds), *_ = r.trigram_calls(r.PLACES_CURRENT, r.ADMIN1_CURRENT, PROJECT)
    assert binds['pattern'] == 'par%'


def test_trigram_plan_expectation_names_indexes_the_ddl_creates() -> None:
    ddl = ' '.join(r.trigram_index_ddl())
    assert all(name in ddl for name in r.TRIGRAM_PLAN)
    assert ddl.count('gin_trgm_ops') == 3
    assert 'ILIKE' in r.PLACES_CURRENT
    plan = 'Bitmap Index Scan on ix_bench_geo_places_name_trgm\nBitmap Index Scan on ix_bench_geo_places_ascii_trgm'
    assert h.plan_has(plan, r.TRIGRAM_PLAN)
    assert not h.plan_has('Seq Scan on geo_places', r.TRIGRAM_PLAN)


def test_morton_orders_and_parent_shift_matches_the_product_cell() -> None:
    assert r.morton(0, 0) == 0
    assert r.morton(1, 0) == 2
    assert r.morton(0, 1) == 1
    for lon, lat in [(-122.4, 37.8), (2.35, 48.85), (151.2, -33.9), (0.0, 0.0), (-179.9, 84.0)]:
        key = r.tile_key(lon, lat)
        assert key < 1 << (2 * r.KEY_ZOOM)
        for zoom in r.MAP_ZOOMS:
            x, y = r.tile_xy(lon, lat, zoom)
            assert key >> 2 * (r.KEY_ZOOM - zoom) == r.morton(x, y)


def test_tile_xy_known_points_and_clamp() -> None:
    assert r.tile_xy(0.0, 0.0, 1) == (1, 1)
    assert r.tile_xy(-180.0, 89.9, 3) == (0, 0)
    assert r.tile_xy(180.0, -89.9, 3) == (7, 7)


def test_key_ranges_cover_the_rectangle_and_nothing_else() -> None:
    zoom, lon, lat = 8, 8.54, 47.37
    rect = r.viewport_tiles(lon, lat, zoom)
    los, his = r.key_ranges(rect, zoom)
    assert len(los) == 9
    inside = r.tile_key(lon, lat)
    assert any(lo <= inside <= hi for lo, hi in zip(los, his, strict=True))
    far = r.tile_key(lon + 20, lat)
    assert not any(lo <= far <= hi for lo, hi in zip(los, his, strict=True))


def test_world_viewport_at_zoom_two_is_sixteen_tiles() -> None:
    los, _ = r.key_ranges(r.viewport_tiles(10.0, 10.0, 2), 2)
    assert len(los) == 16


def test_tile_box_contains_the_tiles_it_covers() -> None:
    zoom, lon, lat = 14, -73.98, 40.75
    rect = r.viewport_tiles(lon, lat, zoom)
    box = r.tile_box(*rect, zoom)
    assert box.west < lon < box.east
    assert box.south < lat < box.north
    assert r.tile_xy(box.west + 1e-9, box.north - 1e-9, zoom) == (rect[0], rect[1])


def test_map_before_is_the_product_statement_with_the_box_read() -> None:
    statement, binds = r.map_before(r.tile_box(1, 1, 3, 3, 8))
    assert 'op_state_photos_in_box' in statement
    assert 'FROM photo_state s' in statement
    assert _unbound(statement, {**binds, 'project': 1, 'z': 8, 'cells': 501}) == set()


def test_map_after_binds_and_uses_the_indexed_columns() -> None:
    binds = {'project': 1, 'shift': 24, 'los': [0], 'his': [1], 'cells': 501}
    assert _unbound(r.MAP_AFTER, binds) == set()
    assert 's.tile_key BETWEEN' in r.MAP_AFTER
    ddl = ' '.join(r.tile_key_column_ddl('op_app'))
    assert r.TILE_KEY_INDEX in ddl
    assert 'GENERATED ALWAYS AS' in ddl
    assert 'STORED' in ddl
    assert 'INCLUDE (lat, lon, photo_key)' in ddl
    assert '"op_app"' in ddl


def test_tile_key_function_calls_each_step_once_with_the_python_masks() -> None:
    step, spread, key = r.tile_key_function_ddl()
    assert 'IMMUTABLE' in step
    assert spread.count('bench_spread_step(') == len(r.SPREAD_STEPS)
    for shift, mask in r.SPREAD_STEPS:
        assert f', {shift}, {mask}::bigint)' in spread
    assert key.count('bench_spread_bits(') == 2
    assert str(1 << r.KEY_ZOOM) in key
    assert r.spread_bits(0b101) == 0b10001


def test_lz4_statements_per_method_and_refusal() -> None:
    st = r.lz4_statements('claims', 'payload', 'lz4', 1000)
    assert 'SET COMPRESSION lz4' in st['method']
    assert '"bench_claims_lz4"' in st['method']
    assert 'LIKE claims' in st['create']
    assert 'LIMIT 1000' in st['fill']
    assert st['fill'].format(k=3).count('generate_series(1, 3)') == 1
    assert 'pg_column_compression(payload)' in st['methods']
    with pytest.raises(h.MeasureError):
        r.lz4_statements('claims', 'payload', 'zstd', 10)


def test_lz4_columns_exist_in_the_schema() -> None:
    from pathlib import Path

    schema = (
        Path(__file__).resolve().parents[2] / 'engine/crates/op_db/schema/head.sql'
    ).read_text()
    for table, column in r.LZ4_COLUMNS:
        body = schema.split(f'CREATE TABLE public.{table} (', 1)[1].split('\n);', 1)[0]
        assert f'    {column} jsonb' in body


def test_sample_repeat() -> None:
    assert r.sample_repeat(10, 100) == 10
    assert r.sample_repeat(1_000_000, 200_000) == 2
    assert r.sample_repeat(0, 5) == 5


def test_over_bar_and_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    assert h.over_bar([100, 250], 300) == 'pass'
    assert h.over_bar([100, 350], 300) == 'over'
    assert h.over_bar([5], None) == 'measurement'
    monkeypatch.setattr(h.os, 'getloadavg', lambda: (1.5, 0.0, 0.0))
    s = h.summarise([float(i) for i in range(1, 101)])
    assert (s.p50, s.p95, s.p99, s.n, s.load_1m) == (50.0, 95.0, 99.0, 100, 1.5)


def test_markdown_renders_rows_and_skips() -> None:
    report = {
        'host': {'cpus': 4}, 'database': 'scratch_x',
        'rows': [
            {'name': 'a', 'measures': 'm', 'bar': 'none', 'columns': ['p95_ms'],
             'results': [{'variant': 'v', 'rep': 1, 'p95_ms': 2.5}], 'verdict': 'ok'},
            {'name': 'b', 'measures': 'm', 'bar': 'none', 'columns': [], 'results': [], 'skipped': 'no rows'},
        ],
    }  # fmt: skip
    md = h.render_markdown(report)
    assert '| v | 1 | 2.5 |' in md
    assert 'Skipped: no rows' in md
