"""Emptying the trash: the counts, ``confirm_count`` (409), the watermark, the jobs and the sources.

The runner is lane ER-a's and ``kept_preview`` lane ER-b's (their own tests prove them); here a fake
stands in where the answer is the point, and the real runner runs where the state is: a photo trashed
after the watermark stays, a source folder is never touched, a killed job resumes with the same counts.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import sys
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import psycopg
import pydantic
import pytest

from src.schemas.curation.library_organise import LibrarySelection
from src.schemas.curation.library_trash import KeptForModels, TrashEmptyRequest
from src.services.erasure import files, kept, runner
from src.services.library import tiles, trash
from src.services.library.annotations import run_photo_act, trash_act
from src.services.periodic.runner import TickProject


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
from _library_organise_seed import OrganiseWorld, organise_world


KEPT = kept.kept_answer({'cars': 2})


def test_confirm_count_is_required_unless_it_is_a_dry_run() -> None:
    TrashEmptyRequest(dry_run=True)
    TrashEmptyRequest(confirm_count=0)
    with pytest.raises(pydantic.ValidationError, match='confirm_count'):
        TrashEmptyRequest()


def test_the_expiry_job_and_the_empty_job_run_the_runner_on_the_trash_up_to_a_watermark() -> None:
    mark = dt.datetime(2026, 11, 1, 12, tzinfo=dt.UTC)
    assert trash.erasure_params(mark) == {'subject': 'trash', 'watermark': mark.isoformat()}


@pytest.fixture
def world(pg: Any, bound_async_engine: Any, monkeypatch: pytest.MonkeyPatch) -> OrganiseWorld:
    from src.services.jobs import dispatch as dispatching

    monkeypatch.setattr(tiles, 'project_api_base', lambda: '/curation/projects/shelf')
    monkeypatch.setattr(dispatching, 'dispatch', lambda _kind, _job_id: None)
    return organise_world(pg, 'empty', 6)


@pytest.fixture
def front(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    client.forget_derived = AsyncMock(return_value=1)
    client.forget_originals = AsyncMock(return_value=1)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: client)
    return client


@pytest.fixture
def fake_kept(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """``kept_preview`` answering ``KEPT``; the subjects it was asked about."""
    asked: list[Any] = []

    async def preview(project: uuid.UUID, subject: Any) -> KeptForModels:
        asked.append((project, subject))
        return KEPT

    monkeypatch.setattr(trash, 'kept_preview', preview)
    return asked


def _trash(world: OrganiseWorld, *indexes: int) -> None:
    sel = LibrarySelection(image_ids=world.image_ids(*indexes))
    asyncio.run(run_photo_act(world.project, trash_act(), sel, dry=False))


def _children(world: OrganiseWorld, items: dict[int, int], faces: dict[int, int]) -> None:
    from _storage_seed import BOX, analyser

    with psycopg.connect(world.conninfo, autocommit=True) as conn:
        det = analyser(conn, 'face_detector', 'scrfd')
        for index, n in items.items():
            for _ in range(n):
                conn.execute(
                    'INSERT INTO items (project_id, photo_key, crop_id) VALUES (%s, %s, %s)',
                    (world.project, world.keys[index], uuid.uuid4()),
                )
        for index, n in faces.items():
            for _ in range(n):
                conn.execute(
                    'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, '
                    'landmarks, det_score) VALUES (%s, %s, %s, %s, %s::real[], '
                    "'{0,0,0,0,0,0,0,0,0,0}', 0.9)",
                    (world.project, world.keys[index], uuid.uuid4(), det, BOX),
                )


def _empty(world: OrganiseWorld, *, dry_run: bool, confirm: int | None) -> Any:
    return asyncio.run(trash.empty_trash(world.project, dry_run=dry_run, confirm_count=confirm))


def _jobs(world: OrganiseWorld, kind: str) -> list[tuple[Any, ...]]:
    with psycopg.connect(world.conninfo, autocommit=True) as conn:
        return conn.execute(
            'SELECT id, params FROM jobs WHERE project_id = %s AND kind = %s',
            (world.project, kind),
        ).fetchall()


def _photos(world: OrganiseWorld) -> set[int]:
    with psycopg.connect(world.conninfo, autocommit=True) as conn:
        rows = conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s', (world.project,)
        ).fetchall()
    return {r[0] for r in rows}


@pytest.mark.db
def test_a_dry_run_counts_photos_objects_and_faces_and_writes_nothing(
    world: OrganiseWorld, fake_kept: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _trash(world, 0, 1, 2)
    _children(world, items={0: 2, 1: 1, 4: 5}, faces={1: 3, 2: 1, 5: 7})
    erase = AsyncMock()
    monkeypatch.setattr(runner, 'erase_photos', erase)
    answer = _empty(world, dry_run=True, confirm=None)
    assert (answer.n_photos, answer.n_items, answer.n_faces) == (3, 3, 4)
    assert answer.kept_for_models == KEPT
    assert answer.dry_run is True
    assert answer.job_id is None
    assert _jobs(world, 'library_trash_empty') == []
    erase.assert_not_called()
    assert _photos(world) == set(world.keys)
    project, subject = fake_kept[0]
    assert project == world.project
    assert isinstance(subject, runner.TrashedBefore)


@pytest.mark.db
def test_a_confirmed_count_that_is_not_the_trash_is_refused_with_the_new_number(
    world: OrganiseWorld, fake_kept: list[Any]
) -> None:
    _trash(world, 0, 1)
    with pytest.raises(
        trash.TrashChangedError, match=r'The trash changed: 2 photos are in it now\.'
    ):
        _empty(world, dry_run=False, confirm=3)
    assert _jobs(world, 'library_trash_empty') == []
    assert fake_kept == [], 'a refused request does not walk the kept copies'


@pytest.mark.db
def test_a_confirmed_empty_starts_the_job_with_the_watermark_and_answers_the_counts(
    world: OrganiseWorld, fake_kept: list[Any]
) -> None:
    _trash(world, 0, 1)
    _children(world, items={0: 1, 1: 2}, faces={0: 4})
    answer = _empty(world, dry_run=False, confirm=2)
    assert (answer.n_photos, answer.n_items, answer.n_faces) == (2, 3, 4)
    assert answer.kept_for_models == KEPT
    [(job_id, params)] = _jobs(world, 'library_trash_empty')
    assert answer.job_id == str(job_id)
    assert params['subject'] == 'trash'
    assert fake_kept[0][1].watermark.isoformat() == params['watermark']
    assert _photos(world) == set(world.keys), 'the request erases nothing: the job does'


@pytest.mark.db
def test_the_job_result_carries_the_runners_kept_answer_and_the_watermark(
    world: OrganiseWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []

    async def fake_runner(job_id: uuid.UUID, project: uuid.UUID, subject: Any, **kw: Any) -> Any:
        seen.append((project, subject, kw))
        return runner.ErasureResult(2, 3, 4, 9, KEPT)

    monkeypatch.setattr(runner, 'erase_photos', fake_runner)
    mark = dt.datetime(2026, 11, 1, 12, tzinfo=dt.UTC)
    ctx = MagicMock(
        job_id=uuid.uuid4(),
        project_id=world.project,
        params=trash.erasure_params(mark),
        progress=AsyncMock(),
    )
    result = asyncio.run(runner.run(ctx))
    assert result == {
        'n_photos': 2,
        'n_items': 3,
        'n_faces': 4,
        'n_videos': 0,
        'n_tracks': 0,
        'n_track_points': 0,
        'kept_for_models': KEPT.model_dump(mode='json'),
    }
    assert seen == [
        (
            world.project,
            runner.TrashedBefore(mark),
            {'reach_copies': True, 'progress': ctx.progress},
        )
    ]


def _tree_hash(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob('*'))
        if p.is_file()
    }


@pytest.mark.db
def test_the_job_erases_the_trash_up_to_the_watermark_and_never_touches_a_source_folder(
    world: OrganiseWorld, front: MagicMock, fake_kept: list[Any], tmp_path: Path
) -> None:
    source = tmp_path / 'photos'
    source.mkdir()
    for key in world.keys:
        (source / f'{key}.jpg').write_bytes(f'bytes of {key}'.encode())
    with psycopg.connect(world.conninfo, autocommit=True) as conn:
        for key in world.keys:
            conn.execute(
                'UPDATE photos SET storage_key = %s WHERE photo_key = %s',
                (f'source/photos/{key}.jpg', key),
            )
    _trash(world, 0, 1, 2)
    _children(world, items={0: 1, 1: 1, 2: 1, 3: 1}, faces={1: 2})
    before = _tree_hash(source)
    answer = _empty(world, dry_run=False, confirm=3)
    with psycopg.connect(world.conninfo, autocommit=True) as conn:
        # trashed after the person looked: past the watermark, so the runner leaves it
        conn.execute(
            "UPDATE photo_state SET trashed_at = now() + interval '1 hour' WHERE photo_key = %s",
            (world.keys[3],),
        )
    ctx = MagicMock(job_id=uuid.UUID(answer.job_id), project_id=world.project, progress=AsyncMock())
    ctx.params = _jobs(world, 'library_trash_empty')[0][1]
    result = asyncio.run(runner.run(ctx))
    assert (result['n_photos'], result['n_items'], result['n_faces']) == (3, 3, 2)
    assert _photos(world) == set(world.keys[3:])
    assert _tree_hash(source) == before
    assert front.forget_originals.await_count == 0, 'a source file is not an uploaded original'


@pytest.mark.db
def test_a_killed_empty_job_resumes_and_ends_with_the_same_counts(
    world: OrganiseWorld, front: MagicMock, fake_kept: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _trash(world, 0, 1, 2, 3, 4)
    _children(world, items=dict.fromkeys(range(5), 1), faces=dict.fromkeys(range(5), 1))
    answer = _empty(world, dry_run=False, confirm=5)
    params = _jobs(world, 'library_trash_empty')[0][1]
    ctx = MagicMock(
        job_id=uuid.UUID(answer.job_id),
        project_id=world.project,
        params=params,
        progress=AsyncMock(),
    )
    monkeypatch.setattr(runner, 'CHUNK', 2)
    real = runner._photo_chunk
    calls = 0

    async def killed(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('worker killed')
        return await real(*args, **kwargs)

    monkeypatch.setattr(runner, '_photo_chunk', killed)
    with pytest.raises(RuntimeError, match='killed'):
        asyncio.run(runner.run(ctx))
    assert 0 < len(_photos(world)) < len(world.keys), 'the first chunk was committed'
    monkeypatch.setattr(runner, '_photo_chunk', real)
    result = asyncio.run(runner.run(ctx))
    assert (result['n_photos'], result['n_items'], result['n_faces']) == (5, 5, 5)
    assert _photos(world) == {world.keys[5]}


def _tick_project(world: OrganiseWorld, kind: str = 'library') -> TickProject:
    return TickProject(world.project, 'shelf', 1, MagicMock(kind=kind))


@pytest.mark.db
def test_the_expiry_starts_a_job_only_for_a_library_with_an_expired_photo(
    world: OrganiseWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.config.retention import TRASH_RETENTION_DAYS
    from src.services.periodic import library_trash

    started: list[tuple[uuid.UUID, str, str, dict[str, str]]] = []

    async def start(project: uuid.UUID, kind: str, key: str, *, params: dict[str, str]) -> bool:
        started.append((project, kind, key, params))
        return True

    monkeypatch.setattr(library_trash, 'start_job_or_busy', start)
    _trash(world, 0, 1)
    with psycopg.connect(world.conninfo, autocommit=True) as conn:
        conn.execute(
            'UPDATE photo_state SET trashed_at = now() - make_interval(days => %s) '
            'WHERE photo_key = %s',
            (TRASH_RETENTION_DAYS - 1, world.keys[0]),
        )
    asyncio.run(library_trash.expire_one(_tick_project(world)))
    assert started == [], 'nothing has outlived the retention yet'
    with psycopg.connect(world.conninfo, autocommit=True) as conn:
        conn.execute(
            'UPDATE photo_state SET trashed_at = now() - make_interval(days => %s) '
            'WHERE photo_key = %s',
            (TRASH_RETENTION_DAYS + 1, world.keys[0]),
        )
    asyncio.run(library_trash.expire_one(_tick_project(world)))
    [(project, kind, key, params)] = started
    assert (project, kind) == (world.project, 'library_trash_expire')
    assert key.startswith(f'library_trash_expire:{world.project}:')
    assert params['subject'] == 'trash'
    cutoff = dt.datetime.fromisoformat(params['watermark'])
    expected = dt.datetime.now(dt.UTC) - dt.timedelta(days=TRASH_RETENTION_DAYS)
    assert cutoff == expected.replace(hour=0, minute=0, second=0, microsecond=0)


@pytest.mark.db
def test_a_workspace_project_is_not_ticked(
    world: OrganiseWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.periodic import library_trash

    start = AsyncMock()
    monkeypatch.setattr(library_trash, 'start_job_or_busy', start)
    asyncio.run(library_trash.expire_one(_tick_project(world, kind='workspace')))
    start.assert_not_called()
