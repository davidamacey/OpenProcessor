"""The end of an upload, offline (chapter 16, lane L-UP): ``pre-finish`` adopts, ingests or links the file.

What these prove that no other test does: the final response of a finished upload names the photo and the
result; a digest mismatch ingests nothing; a member is recorded on its original and is never a photo of
its own; no database session is open while the front or the engine is called. The fakes are
``tests/phone/_upload_world.py``; the database-backed rows are ``tests/phone/test_upload_hooks.py``
(pending the wave run).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from phone._upload_world import (
    ADOPTED,
    DEVICE_ID,
    IMAGE,
    LOCAL_REF,
    ORIGINAL,
    PROJECT_ID,
    SHA,
    FakeAccess,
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
from src.config import frame_engine
from src.core.exceptions import EngineUnavailableError
from src.domain import phone_words
from src.services.curation.ingest_models import IngestResult
from src.services.phone import upload_hooks


if TYPE_CHECKING:
    from src.schemas.curation.phone_upload_hooks import HookRequest


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return install_world(monkeypatch)


# --- pre-finish -------------------------------------------------------------------------------------

STORED = {
    'OP-Library': 'photos',
    'OP-Device': DEVICE_ID,
    'OP-Role': 'original',
    'OP-Sha256': SHA,
    'OP-Local-Ref': LOCAL_REF,
}
PATH = '/data/store/phone-uploads/12-0f3a9c1e'


def finish(**over: str) -> HookRequest:
    return hook(
        'pre-finish', header={}, metadata={**STORED, **over}, upload_id='12-0f3a9c1e', path=PATH
    )


@pytest.mark.asyncio
async def test_a_new_original_is_adopted_and_ingested_as_one_phone_photo(world: World) -> None:
    answer = await create(finish())

    assert answer == {'HTTPResponse': {'Header': {'OP-Image-Id': IMAGE, 'OP-Result': 'ingested'}}}
    assert world.adopted == [(7, PATH, SHA)]
    (request,) = world.ingested
    assert request.source == 'phone'
    assert request.project_key == 7
    (photo,) = request.photos
    assert photo.identifier == LOCAL_REF
    assert photo.key == ADOPTED.landing_key
    assert photo.extension == '', (
        'the landing name has no extension: the photo engine reads the bytes'
    )
    assert (photo.size, photo.imohash, photo.sha256) == (
        ADOPTED.size,
        ADOPTED.imohash,
        ADOPTED.sha256,
    )


VIDEO = ADOPTED.model_copy(update={'video_extension': '.mov'})


@pytest.mark.asyncio
async def test_a_video_original_is_handed_to_the_ingest_under_its_container_extension(
    world: World,
) -> None:
    """The landing name ends in the upload's index (``.0``), never a type: only the extension the front
    named from the file's first bytes lets the ingest register the file as a video (the one video path of the
    folder scan) instead of sending it to the photo engine, which refused every phone video."""
    world.adopt_answer = VIDEO
    answer = await create(finish())

    assert answer == {'HTTPResponse': {'Header': {'OP-Image-Id': IMAGE, 'OP-Result': 'ingested'}}}
    (request,) = world.ingested
    (video,) = request.photos
    assert video.extension == '.mov'
    assert (video.key, video.identifier, video.sha256) == (
        VIDEO.landing_key,
        LOCAL_REF,
        VIDEO.sha256,
    )


@pytest.mark.asyncio
async def test_a_video_the_library_already_holds_answers_duplicate(world: World) -> None:
    world.adopt_answer = VIDEO
    world.ingest = IngestResult(status='duplicate', image_id=IMAGE)
    answer = await create(finish())
    assert answer['HTTPResponse']['Header'] == {'OP-Image-Id': IMAGE, 'OP-Result': 'duplicate'}


@pytest.mark.asyncio
async def test_a_video_that_does_not_read_is_refused_in_words_about_a_video(world: World) -> None:
    world.adopt_answer = VIDEO
    world.ingest = IngestResult(status='failed', error='x', error_kind='decode_failed')
    assert refusal_of(await create(finish())) == (
        422,
        'format_undetected',
        phone_words.UPLOAD_UNREADABLE_VIDEO_WORDS,
    )


@pytest.mark.asyncio
async def test_a_photo_the_engine_refuses_for_its_size_is_refused_as_too_large_not_unreadable(
    world: World,
) -> None:
    world.ingest = IngestResult(status='failed', error='big', error_kind='too_large')
    status, code, message = refusal_of(await create(finish()))
    assert (status, code) == (413, 'photo_too_large')
    assert f'{frame_engine.max_message_mib()} MiB' in message


@pytest.mark.asyncio
async def test_a_photo_the_library_already_holds_answers_duplicate(world: World) -> None:
    world.ingest = IngestResult(status='duplicate', image_id=IMAGE)
    answer = await create(finish())
    assert answer['HTTPResponse']['Header'] == {'OP-Image-Id': IMAGE, 'OP-Result': 'duplicate'}


@pytest.mark.asyncio
async def test_a_digest_mismatch_ingests_nothing_and_answers_its_code(world: World) -> None:
    world.adopt_error = PhotoPathRefusedError('adopt_upload', 'digest_mismatch', 'differs')
    answer = await create(finish())
    assert refusal_of(answer) == (
        422,
        'digest_mismatch',
        phone_words.REFUSAL_WORDS['digest_mismatch'],
    )
    assert 'RejectUpload' not in answer
    assert world.ingested == []
    assert world.recorded == []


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
    assert world.ingested == []


@pytest.mark.asyncio
async def test_an_engine_that_is_not_ready_is_a_retry_later(world: World) -> None:
    world.ingest = EngineUnavailableError('engine not ready')
    assert refusal_of(await create(finish()))[:2] == (503, 'storage_unavailable')


@pytest.mark.asyncio
async def test_a_file_that_is_not_a_photo_is_refused_for_good(world: World) -> None:
    world.ingest = IngestResult(status='failed', error='cannot decode', error_kind='decode')
    assert refusal_of(await create(finish()))[:2] == (422, 'format_undetected')


@pytest.mark.asyncio
async def test_a_keep_that_failed_is_a_retry_later(world: World) -> None:
    world.ingest = IngestResult(status='failed', error='x', error_kind='keep_failed')
    assert refusal_of(await create(finish()))[:2] == (503, 'storage_unavailable')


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
    await create(finish(**{'OP-Role': 'edited', 'OP-Of': ORIGINAL}))
    assert world.sessions_open_during_calls
    assert set(world.sessions_open_during_calls) == {0}


@pytest.mark.asyncio
@pytest.mark.parametrize('role', ['edited', 'recipe'])
async def test_a_member_is_kept_and_recorded_on_the_photo_of_its_original(
    world: World, role: str
) -> None:
    answer = await create(finish(**{'OP-Role': role, 'OP-Of': ORIGINAL}))

    assert answer['HTTPResponse']['Header'] == {'OP-Image-Id': ORIGINAL, 'OP-Result': 'member'}
    assert world.kept == [(7, [ADOPTED.landing_key])]
    ((project_id, project_key, rows),) = world.recorded
    assert (project_id, project_key) == (PROJECT_ID, 7)
    (row,) = rows
    assert (row.photo_key, row.role, row.size_bytes) == (55, role, ADOPTED.size)
    assert row.storage_key == world.keep_answer.key
    assert world.ingested == [], 'a member is never a photo of its own'


@pytest.mark.asyncio
async def test_a_live_clip_is_kept_with_its_stream_facts_read_outside_any_session(
    world: World,
) -> None:
    answer = await create(finish(**{'OP-Role': 'motion', 'OP-Of': ORIGINAL}))

    assert answer['HTTPResponse']['Header'] == {'OP-Image-Id': ORIGINAL, 'OP-Result': 'member'}
    assert world.recorded == [], 'a motion member is written by the one motion writer'
    assert world.tracked == [(world.keep_answer.key, ADOPTED.size)]
    ((project_id, project_key, members),) = world.clips
    assert (project_id, project_key) == (PROJECT_ID, 7)
    (clip,) = members
    assert (clip.photo_key, clip.storage_key, clip.size_bytes) == (
        55,
        world.keep_answer.key,
        ADOPTED.size,
    )
    assert (clip.facts.codec, clip.facts.codec_string, clip.facts.container) == (
        'hvc1',
        'hvc1.2.4.L120.B0',
        'mov',
    )
    assert clip.facts.size_bytes == ADOPTED.size
    assert set(world.sessions_open_during_calls) == {0}


@pytest.mark.asyncio
async def test_a_live_clip_whose_facts_do_not_read_is_refused_and_kept_nowhere(
    world: World,
) -> None:
    world.tracks_answer = PhotoPathError(key='k', kind='failed', detail='exiftool')
    answer = await create(finish(**{'OP-Role': 'motion', 'OP-Of': ORIGINAL}))
    assert refusal_of(answer)[:2] == (503, 'storage_unavailable')
    assert world.clips == []
    assert world.recorded == []


@pytest.mark.asyncio
async def test_a_member_whose_original_is_gone_is_refused_before_the_file_moves(
    world: World,
) -> None:
    world.photos = {}
    answer = await create(finish(**{'OP-Role': 'motion', 'OP-Of': ORIGINAL}))
    assert refusal_of(answer)[:2] == (409, 'upload_original_unknown')
    assert world.adopted == []
    assert world.recorded == []


@pytest.mark.asyncio
async def test_a_member_the_store_could_not_keep_records_nothing(world: World) -> None:
    world.keep_answer = PhotoPathError(key='landing/7/x', kind='failed', detail='disk')
    answer = await create(finish(**{'OP-Role': 'edited', 'OP-Of': ORIGINAL}))
    assert refusal_of(answer)[:2] == (503, 'storage_unavailable')
    assert world.recorded == []


@pytest.mark.asyncio
async def test_a_finish_that_outlasts_its_budget_is_a_retry_later(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def slow(*_args: Any, **_kwargs: Any) -> Any:
        await asyncio.sleep(5)

    monkeypatch.setattr(upload_hooks, 'FINISH_BUDGET_S', 0.05)
    monkeypatch.setattr(upload_hooks, 'finish_upload', slow)
    assert refusal_of(await create(finish()))[:2] == (503, 'storage_unavailable')


@pytest.mark.asyncio
async def test_a_finish_with_no_stored_path_is_refused(world: World) -> None:
    request = hook('pre-finish', header={}, metadata=STORED, upload_id='x')
    assert refusal_of(await create(request))[:2] == (422, 'invalid_request')


# --- the budget against compose ---------------------------------------------------------------------


def test_the_finish_budget_is_inside_the_hook_timeout_of_the_compose_service() -> None:
    from compose._helpers import _services

    command = _services()['phone-upload']['command']
    timeout = next(a.split('=', 1)[1] for a in command if a.startswith('-hooks-http-timeout='))
    assert int(timeout.removesuffix('s')) > upload_hooks.FINISH_BUDGET_S
