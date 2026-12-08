"""Training protection on a real database (pending the wave run: needs PostgreSQL 18).

The export, run and model rows are written by the writers the trainer uses (``insert_export``,
``insert_run``, ``insert_model``), never by hand. ``photos``, ``items`` and an import's provenance
rows are seeded in SQL: nothing about them is under test beyond the keys the reads follow.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import psycopg
import pytest
from _research_seed import make_job

from src.core.exceptions import RequestRejectedError
from src.db.repos import dataset_exports, models as models_repo, training_runs
from src.db.repos.training_protection import models_protecting_import
from src.db.session import async_session_factory, project_tx
from src.domain.wire_ids import to_wire
from src.services.curation.dataset_import import undo
from src.services.curation.training_protection import protected_by_models


pytest_plugins = ['_records_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PHOTOS = 12


def _connect(pg: Any) -> psycopg.Connection[Any]:
    return psycopg.connect(pg.conninfo('super'), autocommit=True)


def _photos(pg: Any, project: uuid.UUID, count: int = PHOTOS) -> list[tuple[int, str]]:
    """``count`` photos with one bare item each, as ``(photo_key, image id)`` in key order."""
    with _connect(pg) as conn:
        conn.execute(
            'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, '
            'height, frame, decode_route, source) SELECT %s, gen_random_uuid(), '
            "decode(repeat('00', 16), 'hex'), 'k' || g, 1, 1, 1, 1, 'x', 'camera' "
            'FROM generate_series(1, %s) g',
            (project, count),
        )
        conn.execute(
            'INSERT INTO items (project_id, photo_key, crop_id) '
            'SELECT project_id, photo_key, gen_random_uuid() FROM photos WHERE project_id = %s',
            (project,),
        )
        rows = conn.execute(
            'SELECT photo_key, image_id FROM photos WHERE project_id = %s ORDER BY photo_key',
            (project,),
        ).fetchall()
    return [(r[0], to_wire(r[1])) for r in rows]


async def _export(project: uuid.UUID, keys: list[int], kind: str = 'yolo') -> uuid.UUID:
    async with async_session_factory()() as session, project_tx(session, project):
        export_id = await dataset_exports.new_export_id(session)
        await dataset_exports.insert_export(
            session,
            project,
            export_id,
            kind=kind,
            class_names=['car'],
            manifest_sha256='ab' * 32,
            artifact_prefix=f'projects/p/derived/exports/{export_id}',
            split_seed=1,
            job_id=None,
            photo_keys=keys,
        )
    return export_id


async def _run_and_model(
    pg: Any,
    project: uuid.UUID,
    export_id: uuid.UUID | None,
    name: str,
    origin: str = 'trained',
) -> uuid.UUID:
    """A training run over ``export_id`` and a model of ``origin`` from it; the run's job id."""
    with _connect(pg) as conn:
        job_id = make_job(conn, project, 'train')
    async with async_session_factory()() as session, project_tx(session, project):
        await session.run_sync(
            lambda s: training_runs.insert_run(
                s,
                project_id=project,
                job_id=job_id,
                spec={},
                class_names=['car'],
                family='yolo26',
                base_model='yolo26n',
                artifact_prefix=f'projects/p/derived/runs/{job_id}',
                gpu_uuids=[],
                dataset_export_id=export_id,
            )
        )
    with _connect(pg) as conn:
        run_id = conn.execute(
            'SELECT id FROM training_runs WHERE job_id = %s', (job_id,)
        ).fetchone()
    assert run_id is not None
    async with async_session_factory()() as session, project_tx(session, project):
        await models_repo.insert_model(
            session,
            models_repo.NewModel(
                project_id=project,
                name=name,
                origin=origin,
                family='yolo26',
                task='detect',
                labels=['car'],
                artifact_storage_key=f'models/{name}/1/model.onnx',
                created_by='test',
                training_run_id=run_id[0],
            ),
        )
    return job_id


async def _protected(project: uuid.UUID, image_ids: list[str]) -> dict[str, str]:
    async with async_session_factory()() as session, project_tx(session, project):
        return await protected_by_models(session, project, image_ids)


def test_a_photo_of_an_export_a_trained_models_run_used_names_the_model(
    pg_env: Any, world: uuid.UUID
) -> None:
    photos = _photos(pg_env, world)
    export_id = asyncio.run(_export(world, [photos[0][0], photos[1][0]]))
    asyncio.run(_run_and_model(pg_env, world, export_id, 'cars_v1'))
    found = asyncio.run(_protected(world, [image for _key, image in photos]))
    assert found == {photos[0][1]: 'cars_v1', photos[1][1]: 'cars_v1'}


def test_the_oldest_model_of_a_photo_is_named(pg_env: Any, world: uuid.UUID) -> None:
    photos = _photos(pg_env, world)
    export_id = asyncio.run(_export(world, [photos[0][0]]))
    asyncio.run(_run_and_model(pg_env, world, export_id, 'first'))
    asyncio.run(_run_and_model(pg_env, world, export_id, 'second'))
    assert asyncio.run(_protected(world, [photos[0][1]])) == {photos[0][1]: 'first'}


def test_a_crop_only_export_protects_its_photo(pg_env: Any, world: uuid.UUID) -> None:
    photos = _photos(pg_env, world)
    export_id = asyncio.run(_export(world, [photos[2][0]], kind='single_class'))
    asyncio.run(_run_and_model(pg_env, world, export_id, 'crops_v1'))
    assert asyncio.run(_protected(world, [photos[2][1]])) == {photos[2][1]: 'crops_v1'}


def test_a_photo_no_trained_model_saw_is_not_protected(pg_env: Any, world: uuid.UUID) -> None:
    photos = _photos(pg_env, world)
    # an export no run used
    asyncio.run(_export(world, [photos[0][0]]))
    # an uploaded model whose run used an export
    uploaded = asyncio.run(_export(world, [photos[1][0]]))
    asyncio.run(_run_and_model(pg_env, world, uploaded, 'uploaded_v1', origin='uploaded'))
    # a run with no export
    asyncio.run(_run_and_model(pg_env, world, None, 'no_export_v1'))
    # photos[3] is in no export at all
    assert asyncio.run(_protected(world, [image for _key, image in photos])) == {}


def test_an_unknown_image_id_is_not_protected(pg_env: Any, world: uuid.UUID) -> None:
    assert asyncio.run(_protected(world, [uuid.uuid4().hex])) == {}


def test_deleting_an_export_no_run_references_removes_its_member_rows(
    pg_env: Any, world: uuid.UUID
) -> None:
    photos = _photos(pg_env, world)
    export_id = asyncio.run(_export(world, [p[0] for p in photos]))

    async def remove() -> None:
        async with async_session_factory()() as session, project_tx(session, world):
            assert await session.run_sync(lambda s: dataset_exports.delete_export(s, export_id))

    asyncio.run(remove())
    with _connect(pg_env) as conn:
        row = conn.execute(
            'SELECT count(*) FROM dataset_export_photos WHERE export_id = %s', (export_id,)
        ).fetchone()
    assert row == (0,)


# ---- the undo of an import of 450 photos: three pages of the walk ----

IMPORT_PHOTOS = 450


def _import(pg: Any, project: uuid.UUID) -> tuple[uuid.UUID, list[tuple[int, str]]]:
    photos = _photos(pg, project, IMPORT_PHOTOS)
    with _connect(pg) as conn:
        row = conn.execute(
            'INSERT INTO dataset_imports (project_id, source_key, format, mapping, options) '
            "VALUES (%s, 'src', 'yolo', '[]', '{}') RETURNING id",
            (project,),
        ).fetchone()
        assert row is not None
        conn.execute(
            'INSERT INTO photo_provenance (photo_key, project_id, kind, import_id, label_state) '
            "SELECT photo_key, project_id, 'import', %s, 'unlabeled' FROM photos "
            'WHERE project_id = %s ORDER BY photo_key',
            (row[0], project),
        )
        conn.execute(
            'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, 0)', (project,)
        )
    return row[0], photos


def _count(pg: Any, table: str, project: uuid.UUID) -> int:
    with _connect(pg) as conn:
        row = conn.execute(
            f'SELECT count(*) FROM {table} WHERE project_id = %s', (project,)
        ).fetchone()
    assert row is not None
    return int(row[0])


def _drop_models(pg: Any, project: uuid.UUID) -> None:
    with _connect(pg) as conn:
        conn.execute('DELETE FROM models WHERE project_id = %s', (project,))


@pytest.mark.parametrize('dry_run', [True, False])
def test_an_import_whose_last_page_holds_a_protected_photo_is_refused_whole(
    pg_env: Any, world: uuid.UUID, dry_run: bool
) -> None:
    import_id, photos = _import(pg_env, world)
    export_id = asyncio.run(_export(world, [photos[-1][0]]))
    asyncio.run(_run_and_model(pg_env, world, export_id, 'cars_v1'))

    with pytest.raises(RequestRejectedError) as raised:
        asyncio.run(undo.undo_record(str(import_id), dry_run=dry_run))

    assert raised.value.status_code == 409
    assert raised.value.detail['error'] == 'protected_by_model'
    assert '"cars_v1"' in raised.value.detail['message']
    assert _count(pg_env, 'photo_provenance', world) == IMPORT_PHOTOS
    assert _count(pg_env, 'items', world) == IMPORT_PHOTOS
    assert _count(pg_env, 'photos', world) == IMPORT_PHOTOS


def test_the_same_undo_runs_after_the_model_is_removed(pg_env: Any, world: uuid.UUID) -> None:
    import_id, photos = _import(pg_env, world)
    export_id = asyncio.run(_export(world, [photos[-1][0]]))
    asyncio.run(_run_and_model(pg_env, world, export_id, 'cars_v1'))
    with pytest.raises(RequestRejectedError):
        asyncio.run(undo.undo_record(str(import_id)))

    _drop_models(pg_env, world)
    report = asyncio.run(undo.undo_record(str(import_id)))

    assert report.images_kept == IMPORT_PHOTOS
    assert _count(pg_env, 'photo_provenance', world) == 0
    assert _count(pg_env, 'photos', world) == IMPORT_PHOTOS


def test_an_import_no_trained_model_saw_is_not_refused_by_the_read(
    pg_env: Any, world: uuid.UUID
) -> None:
    import_id, photos = _import(pg_env, world)
    export_id = asyncio.run(_export(world, [photos[0][0]]))
    asyncio.run(_run_and_model(pg_env, world, export_id, 'up_v1', origin='uploaded'))

    async def names() -> list[str]:
        async with async_session_factory()() as session, project_tx(session, world):
            return await models_protecting_import(session, world, import_id)

    assert asyncio.run(names()) == []
