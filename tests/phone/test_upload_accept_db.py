"""The accept step of ``pre-finish`` on a real PostgreSQL (pending the wave run): the rows and the job it leaves, and
the races its locks decide (plan ``docs/design/phone_async_ingest_plan.md`` sections 6.1, 6.4 and 9.3).

The front is a fake (it keeps and finds files by name); the database, the unique content key, the share lock on an
original's row, the hash lock and the job table are real. The offline rules are ``test_upload_accept_offline.py``.
"""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from fixtures.job_rows import make_project, sql
from sqlalchemy import text

from phone._upload_world import CREDENTIAL, DEVICE_ID, LOCAL_REF, FakeAccess, FakeOutbox
from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import new_project_record
from src.db.repos import phone_uploads as uploads
from src.db.repos.photos import NewPhoto, insert_photos
from src.db.session import async_session_factory, project_tx
from src.schemas.curation.phone import AdoptAnswer
from src.services.phone import upload_accept, upload_admission, upload_facts
from src.services.phone.upload_refusal import UploadRefusedError


if TYPE_CHECKING:
    from collections.abc import Iterator

    from src.services.phone.upload_admission import Admitted

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

TIMEOUT_S = 60


def _sha(n: int) -> str:
    return hashlib.sha256(f'file {n}'.encode()).hexdigest()


def _kept(key: int, sha: str) -> str:
    return f'store/projects/{key}/originals/{sha[:2]}/{sha}'


@pytest.fixture
def library(pg: Any) -> Iterator[tuple[uuid.UUID, int]]:
    """A library and its lock key, bound for the test as the request that serves a hook binds it: the dedup read
    after the keep resolves the bound project's id."""
    project = make_project(pg)
    sql(pg, "UPDATE projects SET kind = 'library' WHERE id = %s", project)
    [(slug, key)] = sql(pg, 'SELECT slug, lock_key FROM projects WHERE id = %s', project)
    with bind_project(replace(new_project_record(slug, base_curation_config()), kind='library')):
        yield project, key


def _device(pg: Any, project: uuid.UUID) -> int:
    return sql(
        pg,
        'INSERT INTO phone_devices (project_id, device_id, credential_ref, name, platform, os_version, '
        "app_version) VALUES (%s, %s, %s, 'phone', 'ios', '26.1', '1.0') RETURNING device_key",
        project,
        DEVICE_ID,
        CREDENTIAL,
    )[0][0]


def _binder(project: uuid.UUID, key: int) -> Any:
    async def bind(_slug: str) -> Any:
        return SimpleNamespace(kind='library', id=project, lock_key=key)

    return bind


def _admit(
    project: uuid.UUID, key: int, sha: str, role: str = 'original', of: str | None = None
) -> Admitted:
    facts = upload_facts.UploadFacts('photos', uuid.UUID(DEVICE_ID), role, sha, LOCAL_REF, of)
    return asyncio.run(
        asyncio.wait_for(
            upload_admission.admit(
                'Bearer op_k_s', facts, access=FakeAccess(), bind=_binder(project, key)
            ),
            TIMEOUT_S,
        )
    )


def _front(monkeypatch: pytest.MonkeyPatch, key: int, sha: str) -> None:
    """The front: a finished upload adopts to a landing key, keeps to its content key, and every kept original
    is there. Nothing is dispatched to a broker."""

    class Client:
        async def adopt_upload(self, _project: int, _path: str, expect: str) -> AdoptAnswer:
            return AdoptAnswer(
                landing_key=f'landing/{key}/{expect}.0',
                sha256=expect,
                imohash=expect[:32],
                size=1234,
            )

        async def keep(self, _project: int, keys: list[str]) -> list[Any]:
            return [SimpleNamespace(key=_kept(key, k.split('/')[-1].split('.')[0])) for k in keys]

        async def originals_present(self, _project: int, keys: list[str]) -> list[bool]:
            return [True for _ in keys]

    monkeypatch.setattr(upload_accept.photo_path, 'get_photo_path_client', lambda: Client())

    async def room(_project: uuid.UUID, _incoming: int) -> None:
        return None

    monkeypatch.setattr(upload_accept.quota, 'precheck_project', room)
    monkeypatch.setattr(upload_accept, 'Outbox', FakeOutbox)


def _finish(admitted: Admitted) -> Any:
    return asyncio.wait_for(upload_accept.accept_upload(admitted, '/data/x/12-abc'), TIMEOUT_S)


def _rows(pg: Any, project: uuid.UUID) -> list[tuple[str, str, str]]:
    return sql(
        pg,
        "SELECT role, state, encode(content_sha256, 'hex') FROM phone_uploads WHERE project_id = %s "
        'ORDER BY upload_key',
        project,
    )


def _jobs(pg: Any, project: uuid.UUID) -> int:
    return sql(
        pg,
        "SELECT count(*) FROM jobs WHERE project_id = %s AND kind = 'phone_upload_process' "
        "AND status IN ('queued', 'running')",
        project,
    )[0][0]


def _photo(pg: Any, project: uuid.UUID, sha: str) -> tuple[int, str]:
    new = NewPhoto(
        uuid.uuid4().hex, uuid.uuid4().bytes, bytes.fromhex(sha), 'p/0.jpg', 10, 4, 3, 1, 'gpu', 'upload'
    )  # fmt: skip

    async def run() -> int:
        async with async_session_factory()() as session, project_tx(session, project):
            return next(iter((await insert_photos(session, project, [new])).values()))

    key = asyncio.run(asyncio.wait_for(run(), TIMEOUT_S))
    return key, sql(
        pg, "SELECT replace(image_id::text, '-', '') FROM photos WHERE photo_key = %s", key
    )[0][0]


def test_two_concurrent_accepts_of_the_same_bytes_make_one_row_and_one_active_job(
    pg: Any, monkeypatch: pytest.MonkeyPatch, library: tuple[uuid.UUID, int]
) -> None:
    project, key = library
    _device(pg, project)
    sha = _sha(1)
    _front(monkeypatch, key, sha)
    admitted = _admit(project, key, sha)

    async def both() -> tuple[Any, Any]:
        return await asyncio.gather(_finish(admitted), _finish(admitted))

    first, second = asyncio.run(both())

    assert first == second
    assert first.result == 'accepted'
    assert _rows(pg, project) == [('original', 'queued', sha)]
    assert _jobs(pg, project) == 1


def test_a_repeat_after_the_job_started_answers_the_same_id_and_joins_the_active_job(
    pg: Any, monkeypatch: pytest.MonkeyPatch, library: tuple[uuid.UUID, int]
) -> None:
    project, key = library
    _device(pg, project)
    sha = _sha(2)
    _front(monkeypatch, key, sha)
    admitted = _admit(project, key, sha)

    first = asyncio.run(_finish(admitted))
    again = asyncio.run(_finish(admitted))

    assert again == first
    assert len(_rows(pg, project)) == 1
    assert _jobs(pg, project) == 1


def test_a_member_inserted_before_the_close_of_its_original_is_released_by_it(
    pg: Any, monkeypatch: pytest.MonkeyPatch, library: tuple[uuid.UUID, int]
) -> None:
    """The hook holds the share lock of the original's row: the close, which deletes that row, waits for it and then
    finds the waiting member and queues it."""
    project, key = library
    _device(pg, project)
    original, clip = _sha(3), _sha(4)
    _front(monkeypatch, key, original)
    accepted = asyncio.run(_finish(_admit(project, key, original)))
    wire = accepted.image_id
    sql(pg, "UPDATE phone_uploads SET state = 'processing', job_id = %s", uuid.uuid4())

    async def run() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            await uploads.lock_original(session, project, uuid.UUID(wire))
            closer = asyncio.create_task(_close(project, original))
            await asyncio.sleep(0.2)
            assert not closer.done(), 'the close waits for the share lock'
            await uploads.accept(session, project, _member_row(clip, wire, 'waiting'))
        await asyncio.wait_for(closer, TIMEOUT_S)

    asyncio.run(run())

    states = {(r[0], r[1]) for r in _rows(pg, project)}
    assert states == {('motion', 'queued')}


def test_a_member_inserted_after_the_close_sees_the_photo_stored_and_is_queued(
    pg: Any, monkeypatch: pytest.MonkeyPatch, library: tuple[uuid.UUID, int]
) -> None:
    project, key = library
    _device(pg, project)
    original, clip = _sha(5), _sha(6)
    _front(monkeypatch, key, clip)
    photo, image = _photo(pg, project, original)

    answer = asyncio.run(_finish(_admit(project, key, clip, 'motion', image)))

    assert (answer.image_id, answer.result) == (image, 'member')
    assert _rows(pg, project) == [('motion', 'queued', clip)]
    assert photo


def test_a_member_of_an_original_that_failed_is_refused_not_stranded(
    pg: Any, monkeypatch: pytest.MonkeyPatch, library: tuple[uuid.UUID, int]
) -> None:
    project, key = library
    _device(pg, project)
    original, clip = _sha(7), _sha(8)
    _front(monkeypatch, key, original)
    accepted = asyncio.run(_finish(_admit(project, key, original)))
    sql(
        pg,
        "UPDATE phone_uploads SET state = 'failed', last_error_code = 'format_undetected', "
        "last_error_message = 'x' WHERE project_id = %s",
        project,
    )
    _front(monkeypatch, key, clip)

    with pytest.raises(UploadRefusedError) as refused:
        asyncio.run(_finish(_admit(project, key, clip, 'motion', accepted.image_id)))

    assert refused.value.code == 'upload_original_not_stored'
    assert [r[0] for r in _rows(pg, project)] == ['original']


async def _close(project: uuid.UUID, sha: str) -> None:
    """What the drain's close does to a stored original: delete its row, release the members that wait."""
    async with async_session_factory()() as session, project_tx(session, project):
        keys = [
            r.upload_key
            for r in (await uploads.by_content(session, project, [bytes.fromhex(sha)]))[
                bytes.fromhex(sha)
            ]
        ]
        job = (
            await session.execute(
                text('SELECT job_id FROM phone_uploads WHERE upload_key = ANY(:k)'),
                {'k': keys},
            )
        ).scalar_one()
        ids = await uploads.finish_stored(session, project, job, keys)
        await uploads.release_members(session, project, ids)


def _member_row(sha: str, of_wire: str, state: str) -> uploads.NewUpload:
    return uploads.NewUpload(
        device_key=None,
        role='motion',
        content_sha256=bytes.fromhex(sha),
        imohash=sha[:32],
        size_bytes=10,
        kept_key='store/x',
        extension='',
        image_id=None,
        of_image_id=uuid.UUID(of_wire),
        local_ref=None,
        client_name=None,
        state=state,
    )
