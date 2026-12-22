"""The built-in ``core`` library: created once (also by processes that start together), hidden,
undeletable, and its spaces follow ``OP_CORE_ENCODER``."""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from typing import Any

import psycopg
import pytest
from sqlalchemy import text

from src.config.projects import CORE_SLUG, is_valid_slug
from src.config.settings import ServedModels
from src.core.exceptions import RequestRejectedError
from src.db import lock_retry, vector_ddl
from src.db.repos import photos as photos_repo, projects as repo
from src.db.session import async_session_factory, deployment_tx, project_tx
from src.domain.embedding_spaces import EmbeddingSpaceError
from src.services import core_library
from src.services.models.model_control import ModelControlService
from src.services.models.model_readiness import active_core_models
from src.services.projects import delete, lifecycle, listing, pause
from src.services.projects.records import new_project_for


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry')]

_SPACES = text(
    'SELECT s.target, s.role, s.status, s.space_key FROM embedding_spaces s '
    'WHERE s.project_id = :p ORDER BY s.target, s.space_key'
)
PE_FRAME = 'pe_core_l14_336_v1'


async def _spaces(project_id: Any) -> list[tuple[Any, ...]]:
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        return [tuple(r) for r in (await session.execute(_SPACES, {'p': project_id})).all()]


async def _add_photo(project_id: Any) -> None:
    photo = photos_repo.NewPhoto(
        image_id=uuid.uuid4().hex,
        imohash=b'\x01' * 16,
        content_sha256=b'\x02' * 32,
        storage_key='originals/x',
        size_bytes=10,
        width=4,
        height=4,
        frame=1,
        decode_route='gpu',
        source='test',
    )
    async with async_session_factory()() as session, project_tx(session, project_id):
        await photos_repo.insert_photos(session, project_id, [photo])


@pytest.fixture(autouse=True)
def _frame_engine_serves_the_core_engines(monkeypatch: pytest.MonkeyPatch) -> None:
    """A switch is refused unless the frame engine lists the target encoder's engines READY."""

    async def index(_self: ModelControlService) -> list[dict[str, Any]]:
        return [{'name': n, 'version': '1', 'state': 'READY'} for n in active_core_models()]

    monkeypatch.setattr(ModelControlService, 'get_repository_index', index)


def _encoder(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    monkeypatch.setattr(ServedModels, 'CORE_ENCODER', key)


def test_core_is_a_reserved_library_with_the_core_encoders_spaces() -> None:
    async def run() -> Any:
        record = await core_library.ensure_core_library()
        return record, await _spaces(record.id)

    record, spaces = asyncio.run(run())
    assert (record.slug, record.kind, record.reserved, record.status) == (
        CORE_SLUG,
        'library',
        True,
        'active',
    )
    by_target = {s[0]: s[3] for s in spaces if s[2] == 'ready'}
    assert by_target['frame'] == by_target['video_frame'] == PE_FRAME
    assert set(by_target) == {'box', 'face', 'frame', 'item', 'video_frame', 'video_track'}


def test_two_processes_starting_together_make_one_core() -> None:
    async def run() -> Any:
        async with asyncio.TaskGroup() as group:
            first = group.create_task(core_library.ensure_core_library())
            second = group.create_task(core_library.ensure_core_library())
        return first.result(), second.result()

    first, second = asyncio.run(run())
    assert first.id == second.id

    async def count() -> int:
        async with async_session_factory()() as session, deployment_tx(session, 'test'):
            return int(
                await session.scalar(
                    text('SELECT count(*) FROM projects WHERE slug = :s'), {'s': CORE_SLUG}
                )
            )

    assert asyncio.run(count()) == 1


def test_a_second_start_changes_nothing() -> None:
    async def run() -> Any:
        record = await core_library.ensure_core_library()
        before = await _spaces(record.id)
        await core_library.ensure_core_library()
        return before, await _spaces(record.id)

    before, after = asyncio.run(run())
    assert before == after


def test_the_check_the_api_runs_finds_the_core_the_migrate_step_made() -> None:
    async def run() -> Any:
        await core_library.ensure_core_library()
        return await core_library.core_library_problem()

    assert asyncio.run(run()) is None


def test_the_check_names_a_core_whose_encoder_setting_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> Any:
        await core_library.ensure_core_library()
        _encoder(monkeypatch, 'mobileclip')
        return await core_library.core_library_problem()

    problem = asyncio.run(run())
    assert problem is not None
    assert 'OP_CORE_ENCODER=mobileclip' in problem


def test_a_person_project_with_the_slug_stops_the_start_naming_it() -> None:
    async def run() -> None:
        async with async_session_factory()() as session, deployment_tx(session, 'test'):
            await repo.create_project(
                session, new_project_for(CORE_SLUG, display_name='Mine', status='active')
            )
        await core_library.ensure_core_library()

    with pytest.raises(core_library.CoreSlugTakenError, match="'core'"):
        asyncio.run(run())


def test_the_slug_is_not_one_a_person_can_create() -> None:
    assert not is_valid_slug(CORE_SLUG)


def test_an_empty_core_follows_the_setting_both_ways(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> Any:
        record = await core_library.ensure_core_library()
        _encoder(monkeypatch, 'mobileclip')
        await core_library.ensure_core_library()
        clip = await _spaces(record.id)
        _encoder(monkeypatch, 'pe')
        await core_library.ensure_core_library()
        return clip, await _spaces(record.id)

    clip, back = asyncio.run(run())
    ready = {(s[0], s[3]) for s in clip if s[2] == 'ready' and s[1] == 'primary'}
    assert ('frame', 'mobileclip2_s2_v2') in ready
    assert ('item', 'mobileclip2_s2_v2') in ready
    primary_back = {(s[0], s[3]) for s in back if s[1] == 'primary'}
    assert ('frame', PE_FRAME) in primary_back
    assert not any(s[3].startswith('mobileclip') for s in back if s[1] == 'primary')


def test_a_switch_to_an_encoder_without_engines_is_refused_and_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def empty_index(_self: ModelControlService) -> list[dict[str, Any]]:
        return [{'name': 'mobileclip2_s2_image_encoder'}]

    async def run() -> tuple[Any, Any]:
        record = await core_library.ensure_core_library()
        before = await _spaces(record.id)
        _encoder(monkeypatch, 'mobileclip')
        monkeypatch.setattr(ModelControlService, 'get_repository_index', empty_index)
        with pytest.raises(EmbeddingSpaceError, match='models install --only mobileclip'):
            await core_library.ensure_core_library()
        return before, await _spaces(record.id)

    before, after = asyncio.run(run())
    assert before == after


def test_the_ingest_guard_accepts_core_after_a_switch_to_mobileclip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.config.project_context import bind_project
    from src.domain.embedding_spaces import Target
    from src.services.embedding_spaces.encoder_guard import require_encoder_for

    async def run() -> None:
        _encoder(monkeypatch, 'mobileclip')
        record = await core_library.ensure_core_library()
        with bind_project(record):
            await require_encoder_for(Target.ITEM, Target.BOX, Target.FRAME)

    asyncio.run(run())


def test_a_switch_waits_out_a_routine_write_lock_on_projects_and_then_makes_its_tables(
    monkeypatch: pytest.MonkeyPatch, pg: Any
) -> None:
    """Pending wave run (needs the test database). A session holds ``ROW EXCLUSIVE`` on ``projects``,
    as any open transaction that writes it does; the vector table's foreign key needs ``SHARE ROW
    EXCLUSIVE`` there. The switch retries in 1 s tries and finishes once the holder commits."""
    hold_s = 3.0
    monkeypatch.setattr(
        lock_retry,
        'DDL_POLICY',
        lock_retry.LockRetryPolicy(
            lock_timeout_s=1,
            budget_s=60,
            backoff_initial_s=0.2,
            backoff_max_s=1,
            probe_interval_s=0.3,
        ),
    )
    record = asyncio.run(core_library.ensure_core_library())
    assert record.lock_key is not None
    _encoder(monkeypatch, 'mobileclip')
    tables = [
        vector_ddl.qualified(record.lock_key, target, 'mobileclip2_s2_v2')
        for target in ('frame', 'item', 'box')
    ]
    with psycopg.connect(pg.conninfo('super')) as holder:
        holder.execute('LOCK TABLE projects IN ROW EXCLUSIVE MODE')
        release = threading.Timer(hold_s, holder.commit)
        release.start()
        started = time.monotonic()
        try:
            asyncio.run(core_library.ensure_core_library())
        finally:
            release.join()
        waited = time.monotonic() - started
        made = [
            row[0]
            for t in tables
            for row in holder.execute('SELECT to_regclass(%s)', (t,)).fetchall()
        ]
    assert waited >= hold_s - 0.5
    assert len(made) == 3
    assert all(made)


def test_a_swap_of_the_core_spaces_advances_the_epoch_every_process_polls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the bump a running API keeps its cached primary space (the retired one)."""

    async def epoch(project_id: Any) -> int:
        async with async_session_factory()() as session, deployment_tx(session, 'test'):
            return int(
                await session.scalar(
                    text('SELECT config_epoch FROM projects WHERE id = :p'), {'p': project_id}
                )
                or 0
            )

    async def run() -> tuple[int, int, int]:
        record = await core_library.ensure_core_library()
        first = await epoch(record.id)
        await core_library.ensure_core_library()  # nothing to swap: the epoch stays
        same = await epoch(record.id)
        _encoder(monkeypatch, 'mobileclip')
        await core_library.ensure_core_library()
        return first, same, await epoch(record.id)

    first, same, swapped = asyncio.run(run())
    assert same == first
    assert swapped > first


def test_a_core_with_photos_refuses_the_other_encoder_naming_both(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        record = await core_library.ensure_core_library()
        await _add_photo(record.id)
        _encoder(monkeypatch, 'mobileclip')
        await core_library.ensure_core_library()

    with pytest.raises(EmbeddingSpaceError, match='OP_CORE_ENCODER=mobileclip') as raised:
        asyncio.run(run())
    assert raised.value.code == 'embedding_model_unavailable'
    assert PE_FRAME in raised.value.detail
    assert 'DELETE /query/image' in raised.value.detail


def test_core_is_not_listed_for_a_person() -> None:
    async def run() -> Any:
        await core_library.ensure_core_library()
        async with async_session_factory()() as session:
            return await listing.fetch_page(
                session,
                statuses=('active', 'archived'),
                q=None,
                sort=listing.sort_by_id(listing.DEFAULT_SORT),
                cursor=None,
                limit=50,
            )

    records, _cursor, total = asyncio.run(run())
    assert CORE_SLUG not in [r.slug for r in records]
    assert total == 0


@pytest.mark.parametrize(
    'refuse',
    [
        lambda: lifecycle.patch_project(
            slug=CORE_SLUG, display_name='x', description=None, expected_revision=1
        ),
        lambda: lifecycle.archive_project(slug=CORE_SLUG, expected_revision=1),
        lambda: lifecycle.unarchive_project(slug=CORE_SLUG, expected_revision=1),
        lambda: pause.set_paused(CORE_SLUG, paused=True),
        lambda: delete.delete_project(slug=CORE_SLUG, confirm=CORE_SLUG),
    ],
    ids=['patch', 'archive', 'unarchive', 'pause', 'delete'],
)
def test_core_cannot_be_changed_archived_paused_or_deleted(refuse: Any) -> None:
    async def run() -> None:
        await core_library.ensure_core_library()
        await refuse()

    with pytest.raises(RequestRejectedError) as raised:
        asyncio.run(run())
    assert raised.value.status_code == 409
    assert raised.value.detail['error'] == 'project_reserved'
