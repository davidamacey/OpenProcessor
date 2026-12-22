"""The copies of an erased library photo in other projects (lane ER-b, step 3).

Offline: the walk's decisions on plain values. ``db`` tests erase a trashed library through the runner
against a real PostgreSQL: its copies go with their files, two levels down, found by (slug, image id);
a photo a workspace ingested on its own that combine only matched stays and loses its link.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

import pytest
from _copy_world import (
    add_copy,
    combine_run,
    job,
    library_world,
    lock_key,
    rows,
    slug_of,
    trash,
    workspace,
)

from src.clients.storage.roots import RootedStore
from src.db.repos.claims import append_claims
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders_library_meta import text_set
from src.services.erasure import copies, files, kept, runner


if TYPE_CHECKING:
    from pathlib import Path
    from unittest.mock import MagicMock

pytest_plugins = ['_copy_world']
TIMEOUT_S = 120
SHA = bytes(range(32))
SHA_HEX = SHA.hex()


def _copy(project: int, key: int, *, combined: bool, origin: str = 'lib') -> copies.Copy:
    return copies.Copy(
        uuid.UUID(int=project), f'p{project}', key, uuid.UUID(int=key), combined, origin
    )


def _layer(found: list[copies.Copy], stay: dict[uuid.UUID, frozenset[int]]) -> copies.Layer:
    plan = kept.KeptPlan(kept.kept_answer({}), stay)
    return copies.Layer({'lib': (uuid.UUID(int=1),)}, {}, tuple(found), plan)


def test_a_copy_a_combine_run_made_and_no_model_saw_is_erased_and_the_rest_lose_their_link() -> (
    None
):
    found = [
        _copy(1, 10, combined=True),
        _copy(1, 11, combined=True),
        _copy(1, 12, combined=False),
        _copy(2, 20, combined=True),
    ]
    layer = _layer(found, {uuid.UUID(int=1): frozenset({11})})
    assert layer.erase_keys() == {uuid.UUID(int=1): [10], uuid.UUID(int=2): [20]}
    assert layer.link_groups() == {(uuid.UUID(int=1), 'lib'): [11, 12]}


def test_a_photo_with_a_copy_row_and_a_matched_row_is_erased() -> None:
    found = [_copy(1, 10, combined=False), _copy(1, 10, combined=True, origin='other')]
    layer = _layer(found, {})
    assert layer.erase_keys() == {uuid.UUID(int=1): [10]}
    assert layer.link_groups() == {}


def test_the_next_level_looks_up_only_what_was_erased_by_its_projects_slug() -> None:
    found = [_copy(1, 10, combined=True), _copy(1, 11, combined=True), _copy(2, 20, combined=False)]
    layer = _layer(found, {uuid.UUID(int=1): frozenset({11})})
    assert copies._next_frontier(layer) == {'p1': {uuid.UUID(int=10)}}


@pytest.fixture
def rooted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The upload folders of the copy projects under ``tmp_path``, for the file step."""
    store = RootedStore(
        {'projects': tmp_path / 'projects', 'store': tmp_path / 'store'},
        {'project_state': tmp_path / 'state', 'source_root': tmp_path / 'photos'},
    )
    monkeypatch.setattr(files, 'build_rooted_store', lambda _paths: store)
    monkeypatch.setattr(files, 'storage_root_paths', dict)
    return tmp_path


def _upload(root: Path, project_slug: str, rest: str) -> tuple[str, Path]:
    path = root / 'state' / project_slug / 'uploads' / rest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'x')
    return f'source/project_state/{project_slug}/uploads/{rest}', path


def _execute(pg: Any, sql: str, params: tuple[Any, ...]) -> None:
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(sql, params)


def _erase(pg: Any, library: uuid.UUID) -> runner.ErasureResult:
    async def go() -> runner.ErasureResult:
        subject = runner.TrashedBefore(dt.datetime.now(dt.UTC))
        async with asyncio.timeout(TIMEOUT_S):
            return await runner.erase_photos(job(pg, library), library, subject, reach_copies=True)

    return asyncio.run(go())


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_an_erased_library_photo_goes_from_every_workspace_two_levels_down_with_its_files(
    pg: Any,
    front: MagicMock,
    rooted: Path,
) -> None:
    async def seed() -> tuple[uuid.UUID, list[int], list[uuid.UUID]]:
        library, keys, ids = await library_world(pg, 3)
        await trash(library, keys[:2])
        return library, keys, ids

    library, keys, ids = asyncio.run(seed())
    lib = slug_of(pg, library)
    a, b, c = (workspace(pg, n) for n in 'abc')
    sa, sb, sc = slug_of(pg, a), slug_of(pg, b), slug_of(pg, c)
    original = f'store/projects/{lock_key(pg, a)}/originals/{SHA_HEX[:2]}/{SHA_HEX}'
    up_a, path_a = _upload(rooted, sa, f'combined/{lib}/a1.jpg')
    up_b, path_b = _upload(rooted, sb, f'combined/{sa}/b0.jpg')
    up_c, path_c = _upload(rooted, sc, 'combined/other/c0.jpg')
    a0 = add_copy(pg, a, ids[0], (lib, ids[0]), storage_key=original, sha256=SHA)
    a1 = add_copy(pg, a, ids[1], (lib, ids[1]), storage_key=up_a)
    a2 = add_copy(pg, a, ids[2], (lib, ids[2]))
    b0 = add_copy(pg, b, ids[0], (sa, ids[0]), storage_key=up_b)
    c0 = add_copy(pg, c, ids[0], ('other', ids[0]), storage_key=up_c)

    result = _erase(pg, library)

    left = {
        r[0]
        for r in rows(pg, 'SELECT photo_key FROM photos WHERE project_id = ANY(%s)', ([a, b, c],))
    }
    assert left == {a2, c0}
    assert not {a0, a1, b0} & left
    assert (result.n_photos, result.kept_for_models.n_photos) == (2 + 2 + 1, 0)
    assert not path_a.exists()
    assert not path_b.exists()
    assert path_c.exists()
    front.forget_originals.assert_any_await(lock_key(pg, a), [original])
    states = rows(
        pg,
        'SELECT project_id, state FROM erasure_jobs WHERE job_id = (SELECT max(job_id::text)::uuid FROM erasure_jobs WHERE project_id = %s)',
        (library,),
    )
    assert {p for p, _ in states} == {library, a, b}
    assert {s for _, s in states} == {'done'}
    assert keys


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine', 'front')
def test_a_photo_sent_to_a_workspace_goes_with_the_library_photo_and_the_dry_run_says_so(
    pg: Any,
) -> None:
    """The send path writes what a combine page writes (the run's job id as the photo's run tag and as
    the provenance row's ``combine_job_id``), so emptying the trash erases the sent copy unless a
    trained model saw it. Another library's own photo of the same file (same image id, a provenance row
    naming another origin) is not a copy of this library's photo and stays untouched. The dry run, the
    run and the rows left agree: nothing is kept for a model."""

    async def seed() -> tuple[uuid.UUID, list[int], list[uuid.UUID]]:
        library, keys, ids = await library_world(pg, 2)
        await trash(library, keys)
        return library, keys, ids

    library, keys, ids = asyncio.run(seed())
    lib = slug_of(pg, library)
    workspace_id, other_library = workspace(pg, 'train'), workspace(pg, 'people')
    run = combine_run(pg, workspace_id)
    sent = add_copy(pg, workspace_id, ids[0], (lib, ids[0]), run_tag=str(run), combine_job=run)
    same_file = add_copy(pg, other_library, ids[1], ('some-other-library', ids[1]))

    subject = runner.TrashedBefore(dt.datetime.now(dt.UTC))
    dry = asyncio.run(kept.kept_preview(library, subject))
    result = _erase(pg, library)

    assert dry.n_photos == 0
    assert result.kept_for_models == dry
    left = {
        r[0]
        for r in rows(
            pg,
            'SELECT photo_key FROM photos WHERE photo_key = ANY(%s)',
            ([sent, same_file],),
        )
    }
    assert left == {same_file}
    assert rows(
        pg, 'SELECT count(*) FROM photo_provenance WHERE origin_project_slug = %s', (lib,)
    ) == [(0,)]
    assert rows(
        pg,
        'SELECT origin_project_slug, origin_image_id FROM photo_provenance WHERE photo_key = %s',
        (same_file,),
    ) == [('some-other-library', ids[1])]
    assert keys


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine', 'front')
def test_a_still_sent_from_a_video_goes_with_the_video_it_is_a_combine_copy_like_a_photo(
    pg: Any,
) -> None:
    """A kept still a send landed in a workspace names its video as origin with the still's time (provenance kind
    ``combine``, the send's run as the photo's run tag), so the walk of the copies finds and erases it as it does a
    photo's copy, unless a model saw it."""

    async def seed() -> tuple[uuid.UUID, list[int], list[uuid.UUID]]:
        library, keys, ids = await library_world(pg, 1)
        await trash(library, keys)
        return library, keys, ids

    library, keys, ids = asyncio.run(seed())
    lib = slug_of(pg, library)
    _execute(pg, "UPDATE photos SET media_kind = 'video' WHERE photo_key = %s", (keys[0],))
    workspace_id = workspace(pg, 'train')
    run = combine_run(pg, workspace_id)
    still = add_copy(
        pg, workspace_id, uuid.uuid4(), (lib, ids[0]), run_tag=str(run), combine_job=run
    )
    _execute(pg, 'UPDATE photo_provenance SET origin_t_s = 12.5 WHERE photo_key = %s', (still,))

    _erase(pg, library)

    assert rows(pg, 'SELECT count(*) FROM photos WHERE photo_key = %s', (still,)) == [(0,)]


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine', 'front')
def test_a_photo_combine_only_matched_stays_with_its_labels_and_loses_its_link(pg: Any) -> None:
    async def seed() -> tuple[uuid.UUID, list[int], list[uuid.UUID]]:
        library, keys, ids = await library_world(pg, 1)
        await trash(library, keys)
        return library, keys, ids

    library, _keys, ids = asyncio.run(seed())
    lib = slug_of(pg, library)
    a = workspace(pg, 'a')
    run = combine_run(pg, a)
    matched = add_copy(pg, a, ids[0], (lib, ids[0]), run_tag='its-own-ingest', combine_job=run)

    result = _erase(pg, library)

    assert result.n_photos == 1
    assert rows(pg, 'SELECT photo_key FROM photos WHERE project_id = %s', (a,)) == [(matched,)]
    assert rows(pg, 'SELECT count(*) FROM items WHERE photo_key = %s', (matched,)) == [(1,)]
    assert rows(
        pg,
        'SELECT origin_project_slug, origin_image_id FROM photo_provenance WHERE photo_key = %s',
        (matched,),
    ) == [(None, None)]
    assert result.kept_for_models.n_photos == 0


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine', 'front')
def test_two_videos_erased_one_after_the_other_in_one_send_take_their_labelled_stills(
    pg: Any,
) -> None:
    """A send erases the copies page by page under its one job id. Each pass needs a ``running`` erasure
    row: a person's claim on a copy can be deleted only under one."""

    async def seed() -> tuple[uuid.UUID, list[uuid.UUID], uuid.UUID, uuid.UUID, list[int]]:
        library, _keys, ids = await library_world(pg, 2)
        workspace_id = workspace(pg, 'train')
        run = combine_run(pg, workspace_id)
        lib = slug_of(pg, library)
        stills = [
            add_copy(pg, workspace_id, uuid.uuid4(), (lib, i), run_tag=str(run), combine_job=run)
            for i in ids
        ]
        async with async_session_factory()() as session, project_tx(session, workspace_id):
            await append_claims(
                session,
                workspace_id,
                [text_set(k, title='Mine', caption=None, op_id=None) for k in stills],
            )
        return library, ids, workspace_id, run, stills

    library, ids, workspace_id, run, stills = asyncio.run(seed())

    async def passes() -> None:
        async with asyncio.timeout(TIMEOUT_S):
            for image_id in ids:
                await runner.erase_copies_of(run, library, [image_id])

    asyncio.run(passes())

    assert rows(pg, 'SELECT count(*) FROM photos WHERE photo_key = ANY(%s)', (stills,)) == [(0,)]
    assert rows(
        pg,
        'SELECT state FROM erasure_jobs WHERE job_id = %s AND project_id = %s',
        (run, workspace_id),
    ) == [('done',), ('done',)]


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine', 'front')
def test_a_withdrawn_photo_goes_from_the_project_and_leaves_no_tombstone(pg: Any) -> None:
    """A send takes back the stills of a video the rules held back while they landed: a later send
    must be able to bring them."""
    workspace_id = workspace(pg, 'train')
    run = combine_run(pg, workspace_id)
    key = add_copy(
        pg, workspace_id, uuid.uuid4(), None, storage_key='source/x/a.jpg', run_tag=str(run)
    )

    async def go() -> None:
        async with asyncio.timeout(TIMEOUT_S):
            await runner.withdraw_photos(run, workspace_id, [key])

    asyncio.run(go())

    assert rows(pg, 'SELECT count(*) FROM photos WHERE photo_key = %s', (key,)) == [(0,)]
    assert rows(
        pg, 'SELECT count(*) FROM erased_originals WHERE project_id = %s', (workspace_id,)
    ) == [(0,)]
