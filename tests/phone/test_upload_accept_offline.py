"""The end of an upload, offline (plan ``docs/design/phone_async_ingest_plan.md`` sections 2, 3 and 6.1): ``pre-finish``
keeps the bytes, records that the upload was accepted, queues the job and answers.

What these prove that no other test does: the hook never reaches the engine and answers at once; the answer names the
id the content gives and one of ``accepted``, ``duplicate``, ``member``; a repeat of the same bytes is never a second
row; a member waits for, or follows, its original and is refused when that original was refused or is unknown; a busy
database is a retry later and not a failure; no database session is open across the front's adopt and keep. The
fakes are ``tests/phone/_upload_world.py``; the database-backed rows are ``tests/phone/test_upload_accept_db.py``
(pending the wave run).
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import TYPE_CHECKING, Any

import pytest
import structlog
from sqlalchemy.exc import OperationalError, TimeoutError as PoolTimeoutError

from phone._upload_world import (
    ADOPTED,
    DEVICE_ID,
    HELD_IMAGE,
    KEPT_KEY,
    LOCAL_REF,
    ORIGINAL,
    PROJECT_ID,
    SHA,
    FakeAccess,
    FakeOutbox,
    World,
    create,
    device_of_key,
    hook,
    install_world,
    refusal_of,
)
from src.clients.photo_path_errors import (
    PhotoPathError,
    PhotoPathRefusedError,
    PhotoPathUnavailableError,
)
from src.domain import phone_words
from src.domain.wire_ids import to_uuid
from src.services.near_duplicates.content_key import content_image_id
from src.services.phone import upload_hooks


if TYPE_CHECKING:
    from src.schemas.curation.phone_upload_hooks import HookRequest


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return install_world(monkeypatch)


STORED = {
    'OP-Library': 'photos',
    'OP-Device': DEVICE_ID,
    'OP-Role': 'original',
    'OP-Sha256': SHA,
    'OP-Local-Ref': LOCAL_REF,
}
PATH = '/data/store/phone-uploads/12-0f3a9c1e'
ID = content_image_id(ADOPTED.imohash)
SHA_ID = content_image_id(SHA)
DRAIN = 'phone_upload_process'


def finish(**over: str) -> HookRequest:
    return hook(
        'pre-finish', header={}, metadata={**STORED, **over}, upload_id='12-0f3a9c1e', path=PATH
    )


def member(role: str = 'motion') -> HookRequest:
    return finish(**{'OP-Role': role, 'OP-Of': ORIGINAL})


def headers_of(answer: dict[str, Any]) -> dict[str, str]:
    return answer['HTTPResponse']['Header']


# --- an original -------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pre_finish_answers_before_any_engine_work(world: World) -> None:
    started = time.monotonic()
    answer = await create(finish())

    assert time.monotonic() - started < 10  # a hang check, not a speed one
    assert headers_of(answer) == {'OP-Image-Id': ID, 'OP-Result': 'accepted'}
    assert world.engine_calls == [], 'the analysis of the photo is the job, never the hook'
    assert world.started == [DRAIN]
    assert FakeOutbox.sent == [PROJECT_ID], 'the job message goes out after the commit'


@pytest.mark.asyncio
async def test_a_new_original_is_adopted_kept_and_recorded_as_one_queued_row(world: World) -> None:
    await create(finish(**{'OP-Name': 'IMG_1234.HEIC'}))

    assert world.adopted == [(7, PATH, SHA)]
    assert world.quota_asked == [(PROJECT_ID, ADOPTED.size)]
    assert world.kept == [(7, [ADOPTED.landing_key])]
    assert world.hash_locks == [[SHA]], 'the original is locked before its row is written'
    assert world.looked_up == [[KEPT_KEY]]
    (row,) = world.uploads.accepts
    assert (row.role, row.state, row.image_id) == ('original', 'queued', to_uuid(ID))
    assert (row.content_sha256, row.imohash, row.size_bytes) == (
        bytes.fromhex(SHA),
        ADOPTED.imohash,
        ADOPTED.size,
    )
    assert (row.kept_key, row.extension, row.local_ref, row.client_name, row.device_key) == (
        KEPT_KEY,
        '',
        LOCAL_REF,
        'IMG_1234.HEIC',
        12,
    )
    assert row.of_image_id is None


@pytest.mark.asyncio
async def test_a_video_is_recorded_with_its_container_extension(world: World) -> None:
    world.adopt_answer = ADOPTED.model_copy(update={'video_extension': '.mov'})
    await create(finish())
    assert world.uploads.accepts[0].extension == '.mov'


@pytest.mark.asyncio
async def test_the_id_is_the_sha_ids_when_another_photo_holds_the_imohashs(world: World) -> None:
    """The dedup says the imohash's id is taken by other bytes (its key is the SHA-256)."""
    world.resolved_key = SHA
    assert headers_of(await create(finish()))['OP-Image-Id'] == SHA_ID


@pytest.mark.asyncio
async def test_the_id_is_the_sha_ids_when_a_live_original_holds_the_imohashs(world: World) -> None:
    world.uploads.add(
        content_sha256=bytes(32), image_id=to_uuid(ID), imohash=ADOPTED.imohash, state='processing'
    )
    answer = await create(finish())
    assert headers_of(answer) == {'OP-Image-Id': SHA_ID, 'OP-Result': 'accepted'}
    assert [a.image_id for a in world.uploads.accepts] == [to_uuid(ID), to_uuid(SHA_ID)]


@pytest.mark.asyncio
async def test_bytes_the_library_already_holds_answer_duplicate_with_no_row_and_no_job(
    world: World,
) -> None:
    world.held_by = HELD_IMAGE
    answer = await create(finish())

    assert headers_of(answer) == {'OP-Image-Id': HELD_IMAGE, 'OP-Result': 'duplicate'}
    assert world.uploads.accepts == []
    assert world.started == []
    assert world.engine_calls == []


@pytest.mark.asyncio
async def test_a_repeat_of_a_live_row_answers_the_same_id_and_a_busy_drain_is_fine(
    world: World,
) -> None:
    first = headers_of(await create(finish()))
    world.job_busy = True
    again = headers_of(await create(finish()))

    assert first == again == {'OP-Image-Id': ID, 'OP-Result': 'accepted'}
    assert len(world.uploads.rows) == 1
    assert world.started == [DRAIN, DRAIN], (
        'a repeat asks for a drain too: the first start may have been lost'
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('code', 'status', 'words'),
    [
        ('format_undetected', 422, 'its stored sentence'),
        ('photo_too_large', 413, 'its stored sentence with the cap'),
    ],
)
async def test_a_repeat_of_a_file_the_server_refused_is_refused_again_with_its_words(
    world: World, code: str, status: int, words: str
) -> None:
    world.uploads.add(
        image_id=to_uuid(ID), state='failed', last_error_code=code, last_error_message=words
    )
    answer = await create(finish())
    assert refusal_of(answer) == (status, code, words)
    assert world.started == []


@pytest.mark.asyncio
@pytest.mark.parametrize('code', ['processing_failed', 'quota_exceeded'])
async def test_a_repeat_of_a_row_the_server_could_not_finish_is_queued_again(
    world: World, code: str
) -> None:
    world.uploads.add(
        image_id=to_uuid(ID), state='failed', last_error_code=code, last_error_message='m'
    )
    answer = await create(finish())

    assert headers_of(answer) == {'OP-Image-Id': ID, 'OP-Result': 'accepted'}
    assert world.uploads.requeued == [(1, 'queued')]
    assert world.started == [DRAIN]


# --- a member ----------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize('role', ['edited', 'recipe', 'motion'])
async def test_a_member_of_a_stored_original_is_queued_for_the_drain(
    world: World, role: str
) -> None:
    answer = await create(member(role))

    assert headers_of(answer) == {'OP-Image-Id': ORIGINAL, 'OP-Result': 'member'}
    (row,) = world.uploads.accepts
    assert (row.role, row.state, row.image_id, row.of_image_id) == (
        role,
        'queued',
        None,
        to_uuid(ORIGINAL),
    )
    assert world.started == [DRAIN]
    assert world.engine_calls == []


@pytest.mark.asyncio
async def test_a_member_of_an_original_still_processing_waits_for_it(world: World) -> None:
    world.photos = {}
    world.uploads.add(
        role='original', image_id=to_uuid(ORIGINAL), content_sha256=bytes(32), state='processing'
    )
    answer = await create(member())

    assert headers_of(answer) == {'OP-Image-Id': ORIGINAL, 'OP-Result': 'member'}
    (row,) = world.uploads.accepts
    assert row.state == 'waiting'
    assert world.started == [], 'the close of its original releases it; nothing is queued yet'
    assert world.uploads.locked[-1] == to_uuid(ORIGINAL), 'under the share lock of its original'


@pytest.mark.asyncio
async def test_a_member_of_an_original_the_server_could_not_store_is_refused(
    world: World,
) -> None:
    world.photos = {}
    world.uploads.add(
        role='original',
        image_id=to_uuid(ORIGINAL),
        content_sha256=bytes(32),
        state='failed',
        last_error_code='format_undetected',
    )
    answer = await create(member())
    assert refusal_of(answer) == (
        409,
        'upload_original_not_stored',
        phone_words.REFUSAL_WORDS['upload_original_not_stored'],
    )
    assert world.adopted == [], 'refused before the file moves'


@pytest.mark.asyncio
async def test_a_member_of_an_unknown_original_is_refused_before_the_file_moves(
    world: World,
) -> None:
    world.photos = {}
    assert refusal_of(await create(member()))[:2] == (409, 'upload_original_unknown')
    assert world.adopted == []


@pytest.mark.asyncio
async def test_a_member_whose_bytes_the_photo_already_holds_writes_nothing(world: World) -> None:
    world.verify_rows[to_uuid(ORIGINAL)] = SimpleHeld(SHA)
    answer = await create(member('edited'))

    assert headers_of(answer) == {'OP-Image-Id': ORIGINAL, 'OP-Result': 'member'}
    assert world.uploads.accepts == []
    assert world.started == []


@pytest.mark.asyncio
async def test_a_repeat_of_a_failed_member_waits_again_while_its_original_is_not_stored(
    world: World,
) -> None:
    world.photos = {}
    world.uploads.add(
        role='original', image_id=to_uuid(ORIGINAL), content_sha256=bytes(32), state='queued'
    )
    world.uploads.add(
        role='motion',
        of_image_id=to_uuid(ORIGINAL),
        state='failed',
        last_error_code='upload_original_not_stored',
        last_error_message='m',
    )
    answer = await create(member())

    assert headers_of(answer)['OP-Result'] == 'member'
    assert world.uploads.requeued == [(2, 'waiting')]
    assert world.started == []


# --- a database or a store that is not ready --------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'error', [PoolTimeoutError('pool'), OperationalError('s', {}, Exception())]
)
async def test_a_busy_database_is_a_retry_later_not_an_exception(
    world: World, error: Exception
) -> None:
    world.uploads.error = error
    answer = await create(finish())

    status, code, _ = refusal_of(answer)
    assert (status, code) == (503, 'storage_unavailable')
    assert answer['HTTPResponse']['Header']['Retry-After'] == '30'
    assert 'RejectUpload' not in answer
    assert world.started == []


@pytest.mark.asyncio
async def test_a_quota_that_has_no_room_refuses_before_the_keep(world: World) -> None:
    from src.services.accounts import AccountRefusalError

    world.quota_error = AccountRefusalError(413, 'quota_exceeded')
    assert refusal_of(await create(finish()))[:2] == (413, 'quota_exceeded')
    assert world.kept == []
    assert world.uploads.accepts == []


@pytest.mark.asyncio
async def test_an_original_an_erasure_forgot_is_kept_again_once(world: World) -> None:
    world.present = [False, True]
    answer = await create(finish())

    assert headers_of(answer)['OP-Result'] == 'accepted'
    assert len(world.kept) == 2
    assert len(world.looked_up) == 2


@pytest.mark.asyncio
async def test_an_original_that_is_gone_twice_is_a_retry_later_and_writes_nothing(
    world: World,
) -> None:
    world.present = [False]
    answer = await create(finish())

    assert refusal_of(answer)[:2] == (503, 'storage_unavailable')
    assert len(world.kept) == 2
    assert world.uploads.accepts == []
    assert world.started == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'answer', [PhotoPathError('k', 'failed', 'head'), PhotoPathUnavailableError('down')]
)
async def test_a_store_that_cannot_be_asked_is_a_retry_later(world: World, answer: Any) -> None:
    if isinstance(answer, Exception):
        world.present = []
        world.lookup_error = answer
    else:
        world.present = [answer]
    assert refusal_of(await create(finish()))[:2] == (503, 'storage_unavailable')
    assert world.uploads.accepts == []


@pytest.mark.asyncio
async def test_a_digest_mismatch_keeps_nothing_and_answers_its_code(world: World) -> None:
    world.adopt_error = PhotoPathRefusedError('adopt_upload', 'digest_mismatch', 'differs')
    answer = await create(finish())

    assert refusal_of(answer) == (
        422,
        'digest_mismatch',
        phone_words.REFUSAL_WORDS['digest_mismatch'],
    )
    assert 'RejectUpload' not in answer
    assert world.kept == []
    assert world.uploads.accepts == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'error',
    [
        PhotoPathRefusedError('adopt_upload', 'not_allowed', 'outside'),
        PhotoPathRefusedError('adopt_upload', 'cross_device', 'volume'),
        PhotoPathRefusedError('adopt_upload', 'not_found', 'gone'),
        PhotoPathUnavailableError('down'),
    ],
)
async def test_a_front_that_cannot_adopt_is_a_retry_later_not_a_photo(
    world: World, error: Exception
) -> None:
    world.adopt_error = error
    answer = await create(finish())
    status, code, _ = refusal_of(answer)
    assert (status, code) == (503, 'storage_unavailable')
    assert answer['HTTPResponse']['Header']['Retry-After'].isdigit()
    assert world.uploads.accepts == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'kept', [PhotoPathError('landing/7/x', 'failed', 'disk'), PhotoPathUnavailableError('down')]
)
async def test_a_keep_that_failed_is_a_retry_later_and_records_nothing(
    world: World, kept: Any
) -> None:
    world.keep_answer = kept
    assert refusal_of(await create(finish()))[:2] == (503, 'storage_unavailable')
    assert world.uploads.accepts == []


# --- the checks that do not change -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_credential_is_checked_again_before_anything_moves(world: World) -> None:
    answer = await create(finish(), FakeAccess(None))
    assert refusal_of(answer)[:2] == (401, 'credential_refused')
    assert world.adopted == []


@pytest.mark.asyncio
async def test_a_device_that_is_no_longer_the_keys_is_refused_at_the_end_too(world: World) -> None:
    world.device = device_of_key(uuid.uuid4())
    assert refusal_of(await create(finish()))[:2] == (404, 'device_not_found')
    assert world.adopted == []


@pytest.mark.asyncio
async def test_no_database_session_is_open_across_the_front_or_the_engine(world: World) -> None:
    await create(finish())
    await create(member('edited'))
    assert world.sessions_open_during_calls
    assert set(world.sessions_open_during_calls) == {0}
    assert set(world.sessions_open_during_lookup) == {1}, (
        'the one documented exception: the store is asked for the kept original under its hash lock'
    )


@pytest.mark.asyncio
async def test_a_finish_that_outlasts_its_budget_is_a_retry_later(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def slow(*_args: Any, **_kwargs: Any) -> Any:
        await asyncio.sleep(5)

    monkeypatch.setattr(upload_hooks, 'FINISH_BUDGET_S', 0.05)
    monkeypatch.setattr(upload_hooks, 'accept_upload', slow)
    assert refusal_of(await create(finish()))[:2] == (503, 'storage_unavailable')


@pytest.mark.asyncio
async def test_a_finish_with_no_stored_path_is_refused(world: World) -> None:
    request = hook('pre-finish', header={}, metadata=STORED, upload_id='x')
    assert refusal_of(await create(request))[:2] == (422, 'invalid_request')


@pytest.mark.asyncio
async def test_the_finish_is_logged_with_its_result_and_the_time_it_took(world: World) -> None:
    with structlog.testing.capture_logs() as logged:
        await create(finish())
    (done,) = [e for e in logged if e['event'] == 'phone_upload_finished']
    assert (done['role'], done['result']) == ('original', 'accepted')
    assert isinstance(done['elapsed_ms'], int)
    assert done['elapsed_ms'] < 10_000  # milliseconds, not another unit or a clock reading


# --- pre-create --------------------------------------------------------------------------------------


def _create(**over: str | None) -> HookRequest:
    from phone._upload_world import headers

    return hook('pre-create', header=headers(**over))


@pytest.mark.asyncio
async def test_a_member_of_a_live_original_is_admitted_at_creation(world: World) -> None:
    world.photos = {}
    world.uploads.add(
        role='original', image_id=to_uuid(ORIGINAL), content_sha256=bytes(32), state='queued'
    )
    answer = await create(_create(**{'Op-Role': 'motion', 'Op-Of': ORIGINAL}))
    assert 'RejectUpload' not in answer
    assert 'ChangeFileInfo' in answer


@pytest.mark.asyncio
async def test_a_member_of_an_unknown_original_is_refused_at_creation(world: World) -> None:
    world.photos = {}
    answer = await create(_create(**{'Op-Role': 'motion', 'Op-Of': ORIGINAL}))
    assert answer['RejectUpload'] is True
    assert refusal_of(answer)[:2] == (409, 'upload_original_unknown')


@pytest.mark.asyncio
async def test_a_member_of_a_refused_original_is_refused_at_creation(world: World) -> None:
    world.photos = {}
    world.uploads.add(
        role='original', image_id=to_uuid(ORIGINAL), content_sha256=bytes(32), state='failed'
    )
    answer = await create(_create(**{'Op-Role': 'edited', 'Op-Of': ORIGINAL}))
    assert refusal_of(answer)[:2] == (409, 'upload_original_not_stored')


@pytest.mark.asyncio
async def test_a_library_at_its_backlog_is_refused_before_a_byte_is_sent(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_PHONE_PROCESSING_MAX_PENDING', '50')
    for n in range(50):
        world.uploads.add(content_sha256=bytes([n]) * 32, image_id=uuid.uuid4())

    answer = await create(_create())

    assert answer['RejectUpload'] is True
    assert refusal_of(answer) == (
        503,
        'processing_backlog',
        phone_words.REFUSAL_WORDS['processing_backlog'],
    )
    assert answer['HTTPResponse']['Header']['Retry-After'] == '60'


@pytest.mark.asyncio
async def test_a_library_under_its_backlog_admits_the_upload(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_PHONE_PROCESSING_MAX_PENDING', '50')
    for n in range(49):
        world.uploads.add(content_sha256=bytes([n]) * 32, image_id=uuid.uuid4())
    assert 'ChangeFileInfo' in await create(_create())


@pytest.mark.asyncio
async def test_failed_rows_do_not_count_against_the_backlog(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_PHONE_PROCESSING_MAX_PENDING', '50')
    for n in range(60):
        world.uploads.add(content_sha256=bytes([n]) * 32, image_id=uuid.uuid4(), state='failed')
    assert 'ChangeFileInfo' in await create(_create())


# --- the budget against compose ---------------------------------------------------------------------


def test_the_finish_budget_is_inside_the_hook_timeout_of_the_compose_service() -> None:
    from compose._helpers import _services

    command = _services()['phone-upload']['command']
    timeout = next(a.split('=', 1)[1] for a in command if a.startswith('-hooks-http-timeout='))
    assert int(timeout.removesuffix('s')) > upload_hooks.FINISH_BUDGET_S


class SimpleHeld:
    """A ``VerifyRow`` of a photo whose original has these bytes."""

    def __init__(self, sha_hex: str) -> None:
        self.content_sha256 = bytes.fromhex(sha_hex)
        self.storage_key = KEPT_KEY
        self.clips: tuple[Any, ...] = ()
        self.trashed = False
