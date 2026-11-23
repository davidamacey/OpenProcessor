"""The files of an erased video (lane L-V4, chapter 4).

A video read in place from a source folder is never touched (the row goes, and a tombstone keeps it from
coming back); a video the project owns (an upload copy) is removed; the motion clip of a Live Photo is a
member of its still and goes with the still's own erase: it is no ``library_videos`` row.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import sys
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.services.erasure import files, runner


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))

PROJECT_KEY = 7
SLUG = 'cars'
SHA = 'ab' * 32


def test_only_a_file_the_project_owns_has_an_entry() -> None:
    upload = f'source/project_state/{SLUG}/uploads/set/a.mov'
    original = f'store/projects/{PROJECT_KEY}/originals/ab/{SHA}'
    assert files.owned_entries(
        [upload, original, 'source/clips/b.mov', upload], PROJECT_KEY, SLUG
    ) == [f'upload:{upload}', f'original:{original}']
    assert files.owned_entries(['source/clips/b.mov'], PROJECT_KEY, SLUG) == []


@pytest.fixture
def front(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    client.forget_derived = AsyncMock(return_value=1)
    client.forget_originals = AsyncMock(return_value=1)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: client)
    store = MagicMock()
    monkeypatch.setattr(files, 'build_rooted_store', lambda _roots: store)
    monkeypatch.setattr(files, 'storage_root_paths', list)
    client.store = store
    return client


def _job(pg: Any, project: uuid.UUID) -> uuid.UUID:
    import psycopg

    job = uuid.uuid4()
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by) '
            "VALUES (%s, %s, 'library_erasure', 'library', 'queued', interval '1 hour', 'test')",
            (job, project),
        )
    return job


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_a_live_photos_clip_goes_with_its_still_and_is_no_video_row(
    pg: Any, front: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg
    from _library_gf_seed import builder_for, library_photos, library_project

    from src.domain.claim_kinds import ClaimKind
    from src.domain.claim_payloads import Empty
    from src.services.erasure import media
    from src.services.record import human

    project = library_project(pg, 'live')
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        ((slug,),) = conn.execute('SELECT slug FROM projects WHERE id = %s', (project,)).fetchall()
    still = f'source/project_state/{slug}/uploads/IMG_1.heic'
    clip = f'source/project_state/{slug}/uploads/IMG_1.mov'
    monkeypatch.setattr(media, 'start_cache_reap', AsyncMock(return_value=True))

    async def scenario() -> runner.ErasureResult:
        (key,) = await library_photos(project, 1)
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            conn.execute('UPDATE photos SET storage_key = %s WHERE photo_key = %s', (still, key))
            conn.execute(
                'INSERT INTO photo_files (photo_key, project_id, role, storage_key, size_bytes) '
                "VALUES (%s, %s, 'motion', %s, 10)",
                (key, project, clip),
            )
        await human.run_gallery_act(
            project,
            kind='trash',
            params={},
            photo_keys=[key],
            build_for=builder_for(ClaimKind.TRASHED, Empty()),
        )
        async with asyncio.timeout(120):
            return await runner.erase_photos(
                _job(pg, project),
                project,
                runner.TrashedBefore(dt.datetime.now(dt.UTC)),
                reach_copies=True,
            )

    result = asyncio.run(scenario())
    assert result.n_photos == 1
    removed = {c.args[0] for c in front.store.delete_upload.call_args_list}
    assert removed == {still, clip}
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert conn.execute(
            'SELECT count(*) FROM library_videos WHERE project_id = %s', (project,)
        ).fetchone() == (0,)
        assert conn.execute(
            'SELECT count(*) FROM photo_files WHERE project_id = %s', (project,)
        ).fetchone() == (0,)


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_a_video_read_in_place_is_never_touched_and_an_upload_copy_is_removed(
    pg: Any, front: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from _library_media_trash_seed import media_world

    from src.services.erasure import media
    from src.services.library import media_trash

    world = media_world(pg, 'inplace')
    monkeypatch.setattr(media, 'start_cache_reap', AsyncMock(return_value=True))

    async def fingerprint(keys: list[str]) -> list[Any]:
        return [SimpleNamespace(sha256='cd' * 32) for _ in keys]

    front.fingerprint = fingerprint
    monkeypatch.setattr(media, 'get_photo_path_client', lambda: front)

    async def scenario() -> None:
        from src.db.session import async_session_factory

        async with async_session_factory()() as session:
            await media_trash.move_media(
                session,
                world.project,
                'video',
                [str(i) for i in world.video_ids],
                trash=True,
                dry_run=False,
            )
        async with asyncio.timeout(120):
            await runner.erase_photos(
                _job(pg, world.project),
                world.project,
                runner.TrashedBefore(dt.datetime.now(dt.UTC)),
                reach_copies=True,
            )

    asyncio.run(scenario())
    removed = [c.args[0] for c in front.store.delete_upload.call_args_list]
    assert removed == [f'source/project_state/{world.slug}/uploads/c.mov']
    front.forget_originals.assert_not_called()
    assert world.rows(
        'SELECT count(*) FROM library_videos WHERE project_id = %s', world.project
    ) == [(0,)]
