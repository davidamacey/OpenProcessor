"""The presence check and verify on a real PostgreSQL (pending the wave run): the answers equal what the
library holds, and a deletion is only allowed for an equal SHA-256 whose file is stored."""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from collections.abc import Sequence
from typing import Any

import pytest
from fixtures.job_rows import sql

from src.clients.photo_path_errors import PhotoPathError
from src.core.exceptions import RequestRejectedError
from src.db.repos.photos import NewPhoto, insert_photos
from src.db.session import async_session_factory, project_tx
from src.domain.phone_processing import UPLOAD_ROLES
from src.schemas.curation.phone_backup import (
    BackupCheckRequest,
    CheckItem,
    VerifyItem,
    VerifyRequest,
)
from src.services.phone import backup, devices
from tests.phone.test_sync_marks import _library


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

TIMEOUT_S = 60
KEY = uuid.uuid4()
CALLER = devices.DeviceCaller(user_key=1, api_key_id=KEY)
PROJECT_KEY = 7


def _run(coro: Any) -> Any:
    return asyncio.run(asyncio.wait_for(coro, TIMEOUT_S))


class _Front:
    """The front's ``originals_present``: a key is stored unless the test says it is not."""

    def __init__(self, missing: set[str] | None = None, refused: set[str] | None = None) -> None:
        self.missing = missing or set()
        self.refused = refused or set()
        self.asked: list[list[str]] = []

    async def originals_present(
        self, _project_key: int, keys: Sequence[str]
    ) -> list[bool | PhotoPathError]:
        self.asked.append(list(keys))
        return [
            PhotoPathError(k, 'not_an_original', 'not an original of this project')
            if k in self.refused
            else k not in self.missing
            for k in keys
        ]


def _library_with(pg: Any, n: int) -> tuple[uuid.UUID, list[str], list[bytes]]:
    """A library with a registered device and ``n`` photos with a known SHA-256 each."""
    project = _library(pg)
    shas = [hashlib.sha256(f'file {i}'.encode()).digest() for i in range(n)]
    new = [
        NewPhoto(uuid.uuid4().hex, uuid.uuid4().bytes, shas[i], f'store/p/{i}.jpg', 10, 4, 3, 1, 'gpu', 'upload')
        for i in range(n)
    ]  # fmt: skip

    async def add() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            await insert_photos(session, project, new)

    _run(add())
    device = uuid.uuid4()
    sql(
        pg,
        'INSERT INTO phone_devices (project_id, device_id, credential_ref, name, platform, os_version, '
        "app_version) VALUES (%s, %s, %s, 'Phone', 'ios', '18', '1')",
        project,
        device,
        KEY,
    )
    _DEVICES[project] = str(device)
    return project, [p.image_id for p in new], shas


_DEVICES: dict[uuid.UUID, str] = {}


def _check(project: uuid.UUID, ids: list[str], caller: devices.DeviceCaller = CALLER) -> Any:
    body = BackupCheckRequest(
        device_id=_DEVICES[project],
        items=[CheckItem(ref=f'ref{i}', image_id=image) for i, image in enumerate(ids)],
    )

    async def go() -> Any:
        async with async_session_factory()() as session:
            return await backup.check(session, project, caller, body)

    return _run(go())


def _verify(project: uuid.UUID, items: list[tuple[str, bytes]], front: _Front) -> Any:
    body = VerifyRequest(
        device_id=_DEVICES[project],
        items=[
            VerifyItem(ref=f'ref{i}', image_id=image, sha256=sha.hex())
            for i, (image, sha) in enumerate(items)
        ],
    )

    async def go() -> Any:
        async with async_session_factory()() as session:
            return await backup.verify(session, project, PROJECT_KEY, CALLER, body, front)

    return _run(go())


def test_presence_answers_equal_the_stored_set_in_the_order_asked(pg: Any) -> None:
    project, ids, _ = _library_with(pg, 3)
    unknown = [uuid.uuid4().hex, 'not-a-wire-id']
    answered = _check(project, [ids[2], unknown[0], ids[0], unknown[1], ids[1]])
    assert [(i.ref, i.state) for i in answered.items] == [
        ('ref0', 'present'),
        ('ref1', 'absent'),
        ('ref2', 'present'),
        ('ref3', 'absent'),
        ('ref4', 'present'),
    ]


def test_presence_does_not_see_another_librarys_photo(pg: Any) -> None:
    project, _ids, _ = _library_with(pg, 1)
    _other, theirs, _ = _library_with(pg, 1)
    assert [i.state for i in _check(project, theirs).items] == ['absent']


def test_a_device_of_another_key_or_no_key_is_refused(pg: Any) -> None:
    project, ids, _ = _library_with(pg, 1)
    with pytest.raises(RequestRejectedError) as other:
        _check(project, ids, devices.DeviceCaller(user_key=1, api_key_id=uuid.uuid4()))
    assert other.value.status_code == 404
    with pytest.raises(RequestRejectedError) as none:
        _check(project, ids, devices.DeviceCaller(user_key=1, api_key_id=None))
    assert none.value.status_code == 401


def test_verify_keeps_only_an_equal_sha256_whose_file_is_stored(pg: Any) -> None:
    project, ids, shas = _library_with(pg, 4)
    front = _Front(missing={'store/p/1.jpg'}, refused={'store/p/2.jpg'})
    answered = _verify(
        project,
        [
            (ids[0], shas[0]),  # equal, stored
            (ids[1], shas[1]),  # equal, the store lost the file
            (ids[2], shas[2]),  # equal, the front refuses the key
            (ids[3], shas[0]),  # same id, other bytes
            (uuid.uuid4().hex, shas[0]),  # not in the library
        ],
        front,
    )
    assert [i.result for i in answered.items] == [
        'kept',
        'not_stored',
        'not_stored',
        'different',
        'missing',
    ]
    assert front.asked == [
        ['store/p/0.jpg', 'store/p/1.jpg', 'store/p/2.jpg']
    ]  # only the equal ones


@pytest.mark.parametrize('role', [r for r in UPLOAD_ROLES if r != 'original'])
def test_every_file_a_phone_sends_beside_the_original_is_proved_by_its_own_bytes(
    pg: Any, role: str
) -> None:
    """A Live clip, the rendering of an edit and its recipe all carry their photo's image id."""
    project, ids, shas = _library_with(pg, 1)
    member, lost = (hashlib.sha256(f'{role} {n}'.encode()).digest() for n in range(2))
    for sha, key in ((member, 'store/p/member'), (lost, 'store/p/lost')):
        sql(
            pg,
            'INSERT INTO photo_files (photo_key, project_id, role, storage_key, size_bytes, content_sha256) '
            'SELECT photo_key, project_id, %s, %s, 10, %s FROM photos WHERE project_id = %s',
            role,
            key,
            sha,
            project,
        )
    front = _Front(missing={'store/p/lost'})
    other = hashlib.sha256(b'other bytes').digest()
    answered = _verify(project, [(ids[0], sha) for sha in (shas[0], member, lost, other)], front)
    assert [i.result for i in answered.items] == ['kept', 'kept', 'not_stored', 'different']


def test_a_photo_with_no_sha256_yet_is_never_kept(pg: Any) -> None:
    project, ids, shas = _library_with(pg, 1)
    sql(pg, 'UPDATE photos SET content_sha256 = NULL WHERE project_id = %s', project)
    front = _Front()
    answered = _verify(project, [(ids[0], shas[0])], front)
    assert [i.result for i in answered.items] == ['not_stored']
    assert front.asked == []


def test_a_photo_in_the_trash_is_never_kept_until_it_is_restored(pg: Any) -> None:
    project, ids, shas = _library_with(pg, 1)
    sql(
        pg,
        'UPDATE photo_state SET trashed_at = now() WHERE photo_key IN (SELECT photo_key FROM photos WHERE project_id = %s)',
        project,
    )
    front = _Front()
    assert [i.result for i in _verify(project, [(ids[0], shas[0])], front).items] == ['not_stored']
    assert front.asked == []
    sql(pg, 'UPDATE photo_state SET trashed_at = NULL WHERE project_id = %s', project)
    assert [i.result for i in _verify(project, [(ids[0], shas[0])], front).items] == ['kept']


def _accept(pg: Any, project: uuid.UUID, sha: bytes, state: str, **columns: Any) -> None:
    """One ``phone_uploads`` row of the library (the table the hook writes and the job closes)."""
    values = {'role': 'original', 'last_error_code': None, 'last_error_message': None, **columns}
    if state == 'failed':
        values['last_error_code'] = values['last_error_code'] or 'format_undetected'
    sql(
        pg,
        'INSERT INTO phone_uploads (project_id, role, content_sha256, imohash, size_bytes, kept_key, image_id, '
        'state, last_error_code, last_error_message) VALUES (%s, %s, %s, %s, 10, %s, gen_random_uuid(), %s, %s, %s)',
        project,
        values['role'],
        sha,
        sha.hex()[:32],
        f'store/u/{sha.hex()[:8]}',
        state,
        values['last_error_code'],
        values['last_error_message'],
    )


def test_bytes_an_accepted_upload_holds_are_processing_failed_ones_are_not_stored(pg: Any) -> None:
    project, ids, shas = _library_with(pg, 1)
    moving, held_up, refused, unknown = (
        hashlib.sha256(f'up {n}'.encode()).digest() for n in range(4)
    )
    _accept(pg, project, moving, 'processing')
    _accept(pg, project, held_up, 'queued', last_error_message='The photo engine is not running.')
    _accept(pg, project, refused, 'failed', last_error_message='Unreadable.')
    front = _Front()
    answered = _verify(
        project,
        [
            (uuid.uuid4().hex, moving),
            (uuid.uuid4().hex, held_up),
            (uuid.uuid4().hex, refused),
            (uuid.uuid4().hex, unknown),
            (ids[0], shas[0]),
        ],
        front,
    )
    assert [(i.result, i.reason) for i in answered.items] == [
        ('processing', None),
        ('processing', 'The photo engine is not running.'),
        ('not_stored', 'Unreadable.'),
        ('missing', None),
        ('kept', None),
    ]
    assert answered.recheck_after_s == 60


def test_the_presence_check_counts_an_accepted_original_as_present(pg: Any) -> None:
    project, ids, _ = _library_with(pg, 1)
    sha = hashlib.sha256(b'accepted').digest()
    _accept(pg, project, sha, 'queued')
    wire = sql(
        pg,
        "SELECT replace(image_id::text, '-', '') FROM phone_uploads WHERE project_id = %s",
        project,
    )[0][0]
    other = sql(pg, "SELECT replace(gen_random_uuid()::text, '-', '')")[0][0]
    answered = _check(project, [ids[0], wire, other])
    assert [i.state for i in answered.items] == ['present', 'present', 'absent']
