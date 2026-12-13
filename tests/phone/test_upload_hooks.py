"""The upload service against a real PostgreSQL (pending the wave run): the device an upload names, and
what a finished member leaves: an accepted row for the job to record, never a ``photo_files`` row of its own.

Row-level security is the application role's: the service opens ``project_tx`` for the library it bound,
so a device of another library is invisible to it. The front and the engine are fakes (the front's own
tests are ``cargo test -p op_api adopt_upload``; the first-seen and the duplicate ingest of an original
are the existing ingest tests and the evaluation kit's ``upload`` row on a stack with ``phone-upload``).
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from fixtures.job_rows import make_project, sql

from phone._upload_world import CREDENTIAL, DEVICE_ID, LOCAL_REF, SHA, FakeAccess, FakeOutbox
from src.clients.photo_path_errors import PhotoPathRefusedError
from src.db.repos.photos import NewPhoto, insert_photos
from src.db.session import async_session_factory, project_tx
from src.schemas.curation.phone import AdoptAnswer
from src.services.phone import upload_accept, upload_admission, upload_facts
from src.services.phone.upload_refusal import UploadRefusedError


if TYPE_CHECKING:
    from src.services.phone.upload_admission import Admitted

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

TIMEOUT_S = 60
KEPT = 'store/projects/{key}/originals/ab/' + 'ab' + 'cd' * 31
ADOPTED = AdoptAnswer(
    landing_key='landing/7/0f3a9c1e5b7d.jpg',
    sha256=SHA,
    imohash='1c0f5a7b9d2e4f6a8b0c1d3e5f7a9b2c',
    size=1234,
)


def _library(pg: Any) -> tuple[uuid.UUID, int]:
    project = make_project(pg)
    sql(pg, "UPDATE projects SET kind = 'library' WHERE id = %s", project)
    return project, sql(pg, 'SELECT lock_key FROM projects WHERE id = %s', project)[0][0]


def _photo(pg: Any, project: uuid.UUID) -> tuple[int, str]:
    new = NewPhoto(uuid.uuid4().hex, uuid.uuid4().bytes, uuid.uuid4().bytes * 2, 'p/0.jpg',
                   10, 4, 3, 1, 'gpu', 'upload')  # fmt: skip

    async def run() -> int:
        async with async_session_factory()() as session, project_tx(session, project):
            return next(iter((await insert_photos(session, project, [new])).values()))

    key = asyncio.run(asyncio.wait_for(run(), TIMEOUT_S))
    return key, sql(
        pg, "SELECT replace(image_id::text, '-', '') FROM photos WHERE photo_key = %s", key
    )[0][0]


def _device(pg: Any, project: uuid.UUID, credential: uuid.UUID = CREDENTIAL) -> int:
    return sql(
        pg,
        'INSERT INTO phone_devices (project_id, device_id, credential_ref, name, platform, os_version, '
        "app_version) VALUES (%s, %s, %s, 'phone', 'ios', '26.1', '1.0') RETURNING device_key",
        project,
        DEVICE_ID,
        credential,
    )[0][0]


def _facts(role: str = 'original', of: str | None = None) -> upload_facts.UploadFacts:
    return upload_facts.UploadFacts('photos', uuid.UUID(DEVICE_ID), role, SHA, LOCAL_REF, of)


def _binder(project: uuid.UUID, key: int) -> Any:
    async def bind(_slug: str) -> Any:
        return SimpleNamespace(kind='library', id=project, lock_key=key)

    return bind


def _admit(project: uuid.UUID, key: int, facts: upload_facts.UploadFacts) -> Admitted:
    return asyncio.run(
        asyncio.wait_for(
            upload_admission.admit(
                'Bearer op_k_s', facts, access=FakeAccess(), bind=_binder(project, key)
            ),
            TIMEOUT_S,
        )
    )


def _fake_front(monkeypatch: pytest.MonkeyPatch, key: int, *, refuse: bool = False) -> list[str]:
    calls: list[str] = []

    class Client:
        async def adopt_upload(self, _project: int, _path: str, _sha: str) -> AdoptAnswer:
            calls.append('adopt')
            if refuse:
                raise PhotoPathRefusedError('adopt_upload', 'digest_mismatch', 'differs')
            return ADOPTED

        async def keep(self, _project: int, _keys: list[str]) -> list[Any]:
            calls.append('keep')
            return [SimpleNamespace(key=KEPT.format(key=key))]

        async def originals_present(self, _project: int, keys: list[str]) -> list[bool]:
            return [True for _ in keys]

    async def room(_project: uuid.UUID, _incoming: int) -> None:
        return None

    monkeypatch.setattr(upload_accept.photo_path, 'get_photo_path_client', lambda: Client())
    monkeypatch.setattr(upload_accept.quota, 'precheck_project', room)
    monkeypatch.setattr(upload_accept, 'Outbox', FakeOutbox)
    return calls


def _accepted(pg: Any, project: uuid.UUID) -> list[tuple[str, str, str]]:
    """The accepted rows of the library: ``(role, state, kept key)``."""
    return sql(
        pg,
        'SELECT role, state, kept_key FROM phone_uploads WHERE project_id = %s ORDER BY upload_key',
        project,
    )


def _photo_files(pg: Any, photo: int) -> int:
    return sql(pg, 'SELECT count(*) FROM photo_files WHERE photo_key = %s', photo)[0][0]


def test_a_device_is_found_in_its_own_library_only_and_only_for_its_own_key(pg: Any) -> None:
    project, key = _library(pg)
    other, _ = _library(pg)
    device = _device(pg, project)

    assert _admit(project, key, _facts()).device_key == device
    _device(pg, other)  # the same wire id in another library does not answer for this one
    assert _admit(project, key, _facts()).device_key == device

    sql(
        pg,
        'UPDATE phone_devices SET credential_ref = %s WHERE device_key = %s',
        uuid.uuid4(),
        device,
    )
    with pytest.raises(UploadRefusedError) as refused:
        _admit(project, key, _facts())
    assert refused.value.code == 'device_not_found'


def test_a_library_with_no_such_device_refuses_it(pg: Any) -> None:
    project, key = _library(pg)
    _device(pg, _library(pg)[0])
    with pytest.raises(UploadRefusedError) as refused:
        _admit(project, key, _facts())
    assert refused.value.code == 'device_not_found'


@pytest.mark.parametrize('role', ['edited', 'recipe', 'motion'])
def test_a_finished_member_is_accepted_once_for_the_job_and_the_hook_writes_no_file_row(
    pg: Any, monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    project, key = _library(pg)
    _device(pg, project)
    photo, image = _photo(pg, project)
    _fake_front(monkeypatch, key)
    admitted = _admit(project, key, _facts(role, image))

    for _ in range(2):  # a second identical upload changes nothing
        outcome = asyncio.run(
            asyncio.wait_for(upload_accept.accept_upload(admitted, '/data/x/12-abc'), TIMEOUT_S)
        )
        assert (outcome.image_id, outcome.result) == (image, 'member')

    assert _accepted(pg, project) == [(role, 'queued', KEPT.format(key=key))]
    assert _photo_files(pg, photo) == 0, 'a member is recorded by the drain, not by the hook'


def test_the_edit_and_its_recipe_are_two_members_of_the_one_original(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, key = _library(pg)
    _device(pg, project)
    _key, image = _photo(pg, project)
    _fake_front(monkeypatch, key)
    for role, sha in (('edited', SHA), ('recipe', 'cd' * 32)):
        facts = upload_facts.UploadFacts(
            'photos', uuid.UUID(DEVICE_ID), role, sha, LOCAL_REF, image
        )
        admitted = _admit(project, key, facts)
        asyncio.run(
            asyncio.wait_for(upload_accept.accept_upload(admitted, f'/data/x/{role}'), TIMEOUT_S)
        )
    assert sorted(role for role, _, _ in _accepted(pg, project)) == ['edited', 'recipe']


def test_a_member_whose_original_is_not_in_the_library_writes_nothing_and_never_moves(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, key = _library(pg)
    _device(pg, project)
    calls = _fake_front(monkeypatch, key)
    admitted = _admit(project, key, _facts('edited', uuid.uuid4().hex))

    with pytest.raises(UploadRefusedError) as refused:
        asyncio.run(
            asyncio.wait_for(upload_accept.accept_upload(admitted, '/data/x/12-abc'), TIMEOUT_S)
        )

    assert refused.value.code == 'upload_original_unknown'
    assert calls == []
    assert _accepted(pg, project) == []


def test_a_digest_mismatch_leaves_no_photo_and_no_row(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, key = _library(pg)
    _device(pg, project)
    photo, image = _photo(pg, project)
    calls = _fake_front(monkeypatch, key, refuse=True)
    before = sql(pg, 'SELECT count(*) FROM photos WHERE project_id = %s', project)

    for facts in (_facts(), _facts('edited', image)):
        admitted = _admit(project, key, facts)
        with pytest.raises(UploadRefusedError) as refused:
            asyncio.run(
                asyncio.wait_for(upload_accept.accept_upload(admitted, '/data/x/12-abc'), TIMEOUT_S)
            )
        assert refused.value.code == 'digest_mismatch'

    assert calls == ['adopt', 'adopt']
    assert sql(pg, 'SELECT count(*) FROM photos WHERE project_id = %s', project) == before
    assert _accepted(pg, project) == []
    assert _photo_files(pg, photo) == 0
