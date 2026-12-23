"""The scale replica builder and the budget bench: guards, statements and budget logic (offline), and a
1,000-photo build against PostgreSQL (``db`` tier)."""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest

from scripts.bench import library_bench_budgets as bench, library_build_scale_replica as rep


SRC, DST = uuid.uuid4(), uuid.uuid4()
PHOTOS = 1_000


def test_the_target_must_be_an_empty_bench_library() -> None:
    rep.check_target('bench-a', 'library', 0)
    for slug, kind, photos in (
        ('prod', 'library', 0),
        ('bench-a', 'workspace', 0),
        ('bench-a', 'library', 3),
    ):
        with pytest.raises(rep.ReplicaError):
            rep.check_target(slug, kind, photos)


def test_the_source_must_be_another_library_with_photos() -> None:
    rep.check_source('base', 'library', 5, 'bench-a')
    for args in (('bench-a', 'library', 5), ('base', 'workspace', 5), ('base', 'library', 0)):
        with pytest.raises(rep.ReplicaError):
            rep.check_source(*args, 'bench-a')


def test_a_photo_select_changes_ids_and_drops_the_hash_and_keeps_key_order() -> None:
    spec = rep.PLAN[0]
    cols = ['project_id', 'image_id', 'imohash', 'content_sha256', 'storage_key']
    text = rep.build_select(spec, cols, copy=3, source=SRC, target=DST).as_string()
    assert f'\'{DST}\'::uuid AS "project_id"' in text
    assert "md5(s.image_id::text || ':3')::uuid" in text
    assert 'NULL AS "content_sha256"' in text
    assert 's.storage_key AS "storage_key"' in text
    assert text.endswith('ORDER BY s.photo_key')


def test_a_dependant_select_joins_the_replica_photo_by_id_and_shifts_time() -> None:
    spec = next(s for s in rep.PLAN if s.table == 'photo_state')
    text = rep.build_select(
        spec, ['photo_key', 'taken_local', 'lat'], copy=2, source=SRC, target=DST
    ).as_string()
    assert 'np.photo_key AS "photo_key"' in text
    assert 's.taken_local - make_interval(years => 2)' in text
    assert 'greatest(-90, least(90, s.lat +' in text
    assert "np.image_id = md5(op.image_id::text || ':2')::uuid" in text


def test_a_photo_membership_select_remaps_the_subject_and_keeps_photo_rows_only() -> None:
    spec = next(s for s in rep.PLAN if s.table == 'membership_state')
    text = rep.build_select(
        spec, ['entity_key', 'subject_key'], copy=1, source=SRC, target=DST
    ).as_string()
    assert 'np.photo_key AS "subject_key"' in text
    assert "s.subject_kind = 'photo'" in text
    assert 'op.photo_key = s."subject_key"' in text


def test_a_face_select_follows_the_replica_photo_and_leaves_no_item_or_video_link() -> None:
    spec = next(s for s in rep.PLAN if s.table == 'faces')
    text = rep.build_select(
        spec,
        ['photo_key', 'face_id', 'person_item_key', 'track_no', 'bbox'],
        copy=2,
        source=SRC,
        target=DST,
    ).as_string()
    assert 'np.photo_key AS "photo_key"' in text
    assert 'md5(s.face_id::text || \':2\')::uuid AS "face_id"' in text
    assert 'NULL AS "person_item_key"' in text
    assert 'NULL AS "track_no"' in text
    assert 's.bbox AS "bbox"' in text
    assert 's.video_frame_key IS NULL' in text


def test_the_copied_people_are_a_fixed_share_chosen_by_a_stable_hash_of_the_person() -> None:
    cols = ['entity_id', 'project_id', 'kind', 'cluster_uid']
    text = rep.build_person_select('entities', cols, copy=1, source=SRC, target=DST).as_string()
    assert 'md5(s.entity_id::text || \':1\')::uuid AS "entity_id"' in text
    assert 'NULL AS "cluster_uid"' in text
    assert "s.kind = 'person'" in text
    assert f'% 100) < {rep.PERSON_SHARE_PCT}' in text
    state = rep.build_person_select(
        'entity_state',
        ['entity_key', 'parent_key', 'member_count', 'name'],
        copy=1,
        source=SRC,
        target=DST,
    ).as_string()
    assert 'ne.entity_key AS "entity_key"' in state
    assert 'NULL AS "parent_key"' in state
    assert '0 AS "member_count"' in state
    assert 's.name AS "name"' in state
    assert "ne.entity_id = md5(se.entity_id::text || ':1')::uuid" in state


def test_a_face_of_a_copied_person_goes_to_the_replica_person_and_any_other_keeps_the_source_person() -> (
    None
):
    text = rep.build_face_state_select(
        ['face_key', 'project_id', 'person_entity_key', 'person_state'],
        copy=0,
        source=SRC,
        target=DST,
    ).as_string()
    assert 'nf.face_key AS "face_key"' in text
    assert "nf.face_id = md5(sf.face_id::text || ':0')::uuid" in text
    assert 'WHEN se.entity_key IS NULL THEN NULL' in text
    assert (
        f'% 100) < {rep.PERSON_SHARE_PCT} THEN ne.entity_key ELSE s.person_entity_key END' in text
    )
    assert 's.person_state AS "person_state"' in text


def test_a_vector_select_rekeys_a_face_vector_by_face_and_a_frame_vector_by_photo() -> None:
    face = rep.build_vector_select('face', 'vec.v1_x_k', copy=1, source=SRC, target=DST).as_string()
    assert 'nk.face_key' in face
    assert 'FROM vec.v1_x_k s' in face
    assert "nk.face_id = md5(sf.face_id::text || ':1')::uuid" in face
    frame = rep.build_vector_select(
        'frame', 'vec.v1_f_k', copy=1, source=SRC, target=DST
    ).as_string()
    assert 'nk.photo_key' in frame
    assert "nk.image_id = md5(op.image_id::text || ':1')::uuid" in frame
    assert rep.VECTOR_COLUMNS == ('subject_key', 'project_id', 'input_rev', 'embedding')


def test_percentiles_are_nearest_rank_and_the_verdict_uses_the_worst_repetition() -> None:
    values = list(range(1, 101))
    assert bench.percentile(values, 0.5) == 50
    assert bench.percentile(values, 0.95) == 95
    assert bench.percentile(values, 0.99) == 99
    assert bench.percentile([7], 0.99) == 7
    with pytest.raises(ValueError, match='no values'):
        bench.percentile([], 0.5)
    assert bench.verdict([90, 100], 100) == 'pass'
    assert bench.verdict([90, 101], 100) == 'over'


def test_the_people_option_selects_only_people_rows_and_every_row_has_both_budgets() -> None:
    assert {b.name for b in bench.select_rows('people')} == {'people', 'person_photos'}
    assert len(bench.select_rows('all')) == len(bench.BUDGETS)
    assert all(b.ms_500k <= b.ms_5m for b in bench.BUDGETS)
    with pytest.raises(ValueError, match='--rows'):
        bench.select_rows('faces')


def test_every_probe_a_row_needs_exists_and_a_summary_reports_load_and_verdict() -> None:
    assert set(bench.probes_needed(bench.BUDGETS)) <= set(bench.PROBES)
    row = bench.row_summary(bench.BUDGETS[0], '5m', [[10.0] * 5, [500.0] * 5], 1.5)
    assert row['budget_p95_ms'] == 400
    assert row['verdict'] == 'over'
    assert row['load_avg_1m'] == 1.5


def _one(conn: psycopg.Connection, query: str, args: tuple[Any, ...] = ()) -> tuple[Any, ...]:
    row = conn.execute(query, args).fetchone()
    assert row is not None
    return row


def _seed_source(conn: psycopg.Connection, slug: str) -> uuid.UUID:
    project = uuid.uuid4()
    conn.execute('INSERT INTO project_slugs (slug) VALUES (%s)', (slug,))
    conn.execute(
        'INSERT INTO projects (id, slug, display_name, status, storage_prefix, model_prefix, '
        "mlflow_experiment, created_by, kind) VALUES (%s, %s, %s, 'active', %s, %s, %s, 'test', 'library')",
        (project, slug, slug, f'projects/{slug}', f'{slug}__', slug),
    )
    return project


def _fill(conn: psycopg.Connection, project: uuid.UUID) -> None:
    conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, content_sha256, storage_key, size_bytes, '
        'width, height, frame, decode_route, source) SELECT %s, gen_random_uuid(), '
        "decode(lpad(to_hex(n), 32, '0'), 'hex'), sha256(convert_to(n::text, 'UTF8')), 'k/' || n, 10, "
        "640, 480, 1, 'gpu', 'test' FROM generate_series(1, %s) AS n ORDER BY n",
        (project, PHOTOS),
    )
    conn.execute(
        "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('detector', 'p', '1', %s) "
        'ON CONFLICT DO NOTHING',
        ('c' * 64,),
    )
    analyser = _one(conn, "SELECT analyser_id FROM analysers WHERE name = 'p'")[0]
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, lat, lon, revision, updated_at) '
        "SELECT photo_key, project_id, TIMESTAMP '2024-01-15' + (photo_key %% 300) * interval '1 day', "
        'CASE WHEN photo_key %% 2 = 0 THEN 89.995 END, CASE WHEN photo_key %% 2 = 0 THEN 10 END, 1, now() '
        'FROM photos WHERE project_id = %s',
        (project,),
    )
    conn.execute(
        'INSERT INTO photo_capture (photo_key, project_id, analyser_id, taken_local, exif_status) '
        "SELECT photo_key, project_id, %s, taken_local, 'ok' FROM photo_state WHERE project_id = %s",
        (analyser, project),
    )
    conn.execute(
        "INSERT INTO photo_search (photo_key, project_id, doc) SELECT photo_key, project_id, to_tsvector('simple', 'w' || photo_key) "
        'FROM photos WHERE project_id = %s',
        (project,),
    )


@pytest.mark.db
def test_a_build_copies_every_table_with_new_ids_shifted_dates_and_clamped_positions(pg) -> None:
    with (
        psycopg.connect(pg.conninfo('super'), autocommit=True) as read,
        psycopg.connect(pg.conninfo('super')) as write,
    ):
        src = _seed_source(read, 'lib-base')
        dst = _seed_source(read, 'bench-replica')
        _fill(read, src)
        written = rep.build(
            read, write, source_slug='lib-base', target_slug='bench-replica', copies=3,
            deg=0.01, max_bytes=10**12,
        )  # fmt: skip
        assert written['photos'] == 3 * PHOTOS
        assert (
            written['photo_state']
            == written['photo_capture']
            == written['photo_search']
            == 3 * PHOTOS
        )
        one = _one(
            read,
            'SELECT count(*), count(DISTINCT image_id), count(DISTINCT imohash), count(content_sha256) '
            'FROM photos WHERE project_id = %s',
            (dst,),
        )
        assert one == (3 * PHOTOS, 3 * PHOTOS, 3 * PHOTOS, 0)
        years: dict[int, int] = dict(
            read.execute(
                "SELECT date_part('year', taken_local)::int, count(*) FROM photo_state WHERE project_id = %s GROUP BY 1",
                (dst,),
            ).fetchall()
        )
        assert set(years) == {2024, 2023, 2022}
        high = _one(
            read,
            'SELECT max(lat), count(DISTINCT lat) FROM photo_state WHERE project_id = %s',
            (dst,),
        )
        assert high[0] <= 90
        assert high[1] > 100  # jittered, and held inside the valid range
        orphans = _one(
            read,
            'SELECT count(*) FROM photo_capture c LEFT JOIN photo_state s USING (photo_key) '
            'WHERE c.project_id = %s AND s.photo_key IS NULL',
            (dst,),
        )[0]
        assert orphans == 0
        assert _one(read, 'SELECT count(*) FROM photos WHERE project_id = %s', (src,))[0] == PHOTOS
        with pytest.raises(rep.ReplicaError, match='already holds'):
            rep.build(
                read, write, source_slug='lib-base', target_slug='bench-replica', copies=1,
                deg=0.01, max_bytes=10**12,
            )  # fmt: skip


@pytest.mark.db
def test_a_build_copies_the_still_faces_and_a_share_of_the_people(pg) -> None:
    with (
        psycopg.connect(pg.conninfo('super'), autocommit=True) as read,
        psycopg.connect(pg.conninfo('super')) as write,
    ):
        src = _seed_source(read, 'lib-faces')
        dst = _seed_source(read, 'bench-faces')
        # What autovacuum can do at any moment: statistics that know neither library (both estimated at one row).
        _fill(read, _seed_source(read, 'lib-other'))
        read.execute('ANALYZE photos, photo_state, photo_capture, photo_search')
        _fill(read, src)
        analyser = _one(read, "SELECT analyser_id FROM analysers WHERE name = 'p'")[0]
        read.execute(
            "INSERT INTO entities (project_id, kind) SELECT %s, 'person' FROM generate_series(1, 40)",
            (src,),
        )
        read.execute(
            'INSERT INTO entity_state (entity_key, project_id, kind, name, state, revision, updated_at) '
            "SELECT entity_key, project_id, kind, 'p' || entity_key, 'named', 1, now() FROM entities WHERE project_id = %s",
            (src,),
        )
        read.execute(
            'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox) SELECT project_id, photo_key, '
            'gen_random_uuid(), %s, ARRAY[0.1, 0.1, 0.4, 0.4]::real[] FROM photos WHERE project_id = %s',
            (analyser, src),
        )
        read.execute(
            'INSERT INTO face_state (face_key, project_id, person_entity_key, person_state) SELECT f.face_key, f.project_id, '
            "(SELECT min(entity_key) + f.face_key %% 40 FROM entities WHERE project_id = f.project_id), 'assigned' "
            'FROM faces f WHERE f.project_id = %s',
            (src,),
        )
        written = rep.build(
            read, write, source_slug='lib-faces', target_slug='bench-faces', copies=2,
            deg=0.01, max_bytes=10**12,
        )  # fmt: skip
        assert written['faces'] == written['face_state'] == 2 * PHOTOS
        faces = _one(
            read,
            'SELECT count(*), count(DISTINCT face_id) FROM faces WHERE project_id = %s',
            (dst,),
        )
        assert faces == (2 * PHOTOS, 2 * PHOTOS)
        people = _one(
            read, "SELECT count(*) FROM entities WHERE project_id = %s AND kind = 'person'", (dst,)
        )[0]
        assert 0 < people < 2 * 40
        replica = _one(
            read,
            'SELECT count(*) FROM face_state f JOIN entities e ON e.entity_key = f.person_entity_key '
            'WHERE f.project_id = %s AND e.project_id = %s',
            (dst, dst),
        )[0]
        shared = _one(
            read,
            'SELECT count(*) FROM face_state f JOIN entities e ON e.entity_key = f.person_entity_key '
            'WHERE f.project_id = %s AND e.project_id = %s',
            (dst, src),
        )[0]
        assert replica > 0
        assert shared > 0
        assert replica + shared == 2 * PHOTOS
        assert written['person_counts_set'] == people
        assert (
            _one(read, 'SELECT min(member_count) FROM entity_state WHERE project_id = %s', (dst,))[
                0
            ]
            > 0
        )


@pytest.mark.db
def test_a_build_refuses_a_target_outside_the_bench_prefix_and_a_too_large_estimate(pg) -> None:
    with (
        psycopg.connect(pg.conninfo('super'), autocommit=True) as read,
        psycopg.connect(pg.conninfo('super')) as write,
    ):
        src = _seed_source(read, 'lib-two')
        _seed_source(read, 'real-library')
        _seed_source(read, 'bench-small')
        _fill(read, src)
        with pytest.raises(rep.ReplicaError, match='bench-'):
            rep.build(
                read, write, source_slug='lib-two', target_slug='real-library', copies=2,
                deg=0.01, max_bytes=10**12,
            )  # fmt: skip
        with pytest.raises(rep.ReplicaError, match='max-gb'):
            rep.build(
                read, write, source_slug='lib-two', target_slug='bench-small', copies=2,
                deg=0.01, max_bytes=1,
            )  # fmt: skip


@pytest.mark.db
@pytest.mark.asyncio
async def test_settle_makes_the_timeline_true_and_the_bench_runs_every_statement(
    pg_env, bound_async_engine, tmp_path
) -> None:
    import argparse

    with (
        psycopg.connect(pg_env.conninfo('super'), autocommit=True) as read,
        psycopg.connect(pg_env.conninfo('super')) as write,
    ):
        src = _seed_source(read, 'lib-three')
        dst = _seed_source(read, 'bench-three')
        _fill(read, src)
        rep.build(
            read, write, source_slug='lib-three', target_slug='bench-three', copies=2,
            deg=0.01, max_bytes=10**12,
        )  # fmt: skip
        write.autocommit = True
        for table in rep.ANALYZED:
            write.execute(f'ANALYZE {table}')
    corrected = await rep.settle(dst)
    assert corrected[11] > 0
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        timeline = _one(
            conn, 'SELECT coalesce(sum(n), 0) FROM sum_timeline_now WHERE project_id = %s', (dst,)
        )[0]
        assert timeline == 2 * PHOTOS
    args = argparse.Namespace(rows='all', scale='500k', runs=2, repetitions=2, out=str(tmp_path))
    report = await bench.run(args, dst)
    by_name = {r['row']: r for r in report['rows']}
    assert set(by_name) == {b.name for b in bench.BUDGETS}
    assert {n for n, r in by_name.items() if r['verdict'] == 'skipped'} == {
        'track',
        'person_photos',
    }
    assert all('p99_ms' in r for r in by_name.values() if r['verdict'] != 'skipped')
    assert (
        (tmp_path / 'explain' / 'timeline_buckets.txt')
        .read_text()
        .startswith(('Sort', 'GroupAggregate', 'HashAggregate', 'Aggregate', 'Finalize'))
    )
    assert (tmp_path / 'bench.json').exists()


def test_the_budgets_kit_never_asks_for_the_super_password(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    import scripts.validation.ch2_seed_rows as seed
    import src.services.config_store.bound_project as bound
    from src.db import engine

    def no_super() -> None:
        raise AssertionError('the budgets kit asked for the super connection')

    project = uuid.uuid4()
    seen: list[Any] = []

    async def fake_project_id_for(slug: str) -> uuid.UUID:
        seen.append(slug)
        return project

    async def fake_run(a: Any, p: uuid.UUID) -> dict[str, Any]:
        assert p == project
        return {'rows': []}

    async def fake_engine(awaitable: Any, name: str) -> Any:
        return await awaitable

    monkeypatch.setattr(seed, 'connect_super', no_super)
    monkeypatch.setattr(bound, 'project_id_for', fake_project_id_for)
    monkeypatch.setattr(engine, 'run_with_engine', fake_engine)
    monkeypatch.setattr(bench, 'run', fake_run)
    assert bench.main(['--project', 'p', '--scale', '5m', '--out', str(tmp_path)]) == 0
    assert seen == ['p']
