"""The creation and the end of an upload, offline (chapter 16, lane L-UP): every refusal of ``pre-create``.

What these prove that no other test does: a request that fails any check answers its served code and
status and creates no upload id, and an admitted one is named by its device. The fakes are
``tests/phone/_upload_world.py``; the database-backed rows are ``tests/phone/test_upload_hooks.py``
(pending the wave run).
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import pytest

from phone._upload_world import (
    AUTH,
    DEVICE_ID,
    LOCAL_REF,
    ORIGINAL,
    SHA,
    FakeAccess,
    World,
    create,
    device_of_key,
    headers,
    hook,
    install_world,
    refusal_of,
)
from src.domain import phone_words
from src.domain.wire_ids import to_uuid
from src.schemas.curation.phone_upload_hooks import HookRequest


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return install_world(monkeypatch)


# --- tusd's JSON ------------------------------------------------------------------------------------


def test_the_hook_json_of_tusd_parses() -> None:
    """The shape of the hooks page's example (field names and header lists as tusd writes them)."""
    sample = {
        'Type': 'pre-create',
        'Event': {
            'Upload': {
                'ID': '',
                'Size': 432724,
                'SizeIsDeferred': False,
                'Offset': 0,
                'MetaData': {'OP-Library': 'photos', 'filetype': 'image/jpeg'},
                'IsPartial': False,
                'IsFinal': False,
                'PartialUploads': None,
                'Storage': None,
            },
            'HTTPRequest': {
                'Method': 'POST',
                'URI': '/phone/v1/uploads/',
                'RemoteAddr': '172.18.0.1:59395',
                'Header': {'Authorization': [AUTH], 'Tus-Resumable': ['1.0.0']},
            },
        },
    }
    parsed = HookRequest.model_validate(sample)
    assert parsed.type == 'pre-create'
    assert parsed.event.upload.size == 432724
    assert parsed.event.upload.metadata['OP-Library'] == 'photos'
    assert parsed.event.http_request.header['Authorization'] == [AUTH]


# --- pre-create: every refusal answers its served code and creates nothing -------------------------

REFUSALS = [
    pytest.param({'access': FakeAccess(None)}, {}, 401, 'credential_refused', id='no-or-bad-key'),
    pytest.param(
        {'access': FakeAccess(owns=False)}, {}, 403, 'library_not_writable', id='not-owner'
    ),
    pytest.param(
        {}, {'Op-Library': 'elsewhere'}, 403, 'library_not_writable', id='unknown-library'
    ),
    pytest.param({'device': 'none'}, {}, 404, 'device_not_found', id='unknown-device'),
    pytest.param({'device': 'other'}, {}, 404, 'device_not_found', id='another-principals-device'),
    pytest.param({}, {'Op-Role': 'thumbnail'}, 422, 'upload_role_invalid', id='bad-role'),
    pytest.param({}, {'Op-Role': 'edited'}, 409, 'upload_original_unknown', id='member-without-of'),
    pytest.param(
        {},
        {'Op-Role': 'motion', 'Op-Of': '0' * 32},
        409,
        'upload_original_unknown',
        id='no-original',
    ),
    pytest.param({}, {'Op-Sha256': 'xyz'}, 422, 'invalid_request', id='bad-digest'),
    pytest.param({}, {'Op-Device': 'not-a-uuid'}, 422, 'invalid_request', id='bad-device-id'),
    pytest.param({}, {'Op-Local-Ref': None}, 422, 'invalid_request', id='no-local-ref'),
    pytest.param({'size': 51 * 1024 * 1024}, {}, 413, 'upload_too_large', id='too-large'),
    pytest.param({'size': None}, {}, 422, 'invalid_request', id='deferred-length'),
    pytest.param({'access': FakeAccess(left=1000)}, {}, 413, 'quota_exceeded', id='over-quota'),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(('given', 'header', 'status', 'code'), REFUSALS)
async def test_a_refused_creation_answers_its_code_and_creates_no_upload(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    given: dict[str, Any],
    header: dict[str, str | None],
    status: int,
    code: str,
) -> None:
    monkeypatch.setenv('OP_PHONE_UPLOAD_MAX_BYTES', str(50 * 1024 * 1024))
    if given.get('device') == 'none':
        world.device = None
    if given.get('device') == 'other':
        world.device = device_of_key(uuid.uuid4())
    size = given.get('size', 3_481_920)
    request = hook('pre-create', header=headers(**header), size=size)

    answer = await create(request, given.get('access'))

    assert answer['RejectUpload'] is True
    assert 'ChangeFileInfo' not in answer
    got_status, got_code, sentence = refusal_of(answer)
    assert (got_status, got_code) == (status, code)
    assert answer['HTTPResponse']['Header']['Content-Type'] == 'application/json'
    if code in phone_words.REFUSAL_WORDS:
        assert sentence == phone_words.REFUSAL_WORDS[code]


@pytest.mark.asyncio
async def test_the_refusal_of_a_missing_credential_does_not_look_up_the_library(
    world: World,
) -> None:
    """A caller with no key learns nothing of which libraries or devices exist."""
    world.device = None
    answer = await create(
        hook('pre-create', header=headers(**{'Op-Library': 'elsewhere'})), FakeAccess(None)
    )
    assert refusal_of(answer)[1] == 'credential_refused'


@pytest.mark.asyncio
async def test_the_forwarded_authorization_header_is_what_is_checked(world: World) -> None:
    access = FakeAccess()
    await create(hook('pre-create'), access, auth='Bearer op_x_y')
    assert access.seen == ['Bearer op_x_y']


@pytest.mark.asyncio
async def test_an_admitted_creation_names_the_upload_by_device_and_keeps_the_facts(
    world: World,
) -> None:
    given = {'filetype': 'image/jpeg', 'op-library': 'photos'}
    answer = await create(hook('pre-create', metadata=given, header=headers()))

    assert 'RejectUpload' not in answer
    changes = answer['ChangeFileInfo']
    assert re.fullmatch(
        r'12-[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}', changes['ID']
    )
    stored = changes['MetaData']
    assert stored['filetype'] == 'image/jpeg'
    assert stored['OP-Library'] == 'photos'
    assert 'op-library' not in stored
    assert stored['OP-Role'] == 'original'
    assert stored['OP-Sha256'] == SHA
    assert stored['OP-Local-Ref'] == LOCAL_REF
    assert 'OP-Of' not in stored


@pytest.mark.asyncio
async def test_the_ids_of_two_uploads_differ(world: World) -> None:
    first = (await create(hook('pre-create')))['ChangeFileInfo']['ID']
    second = (await create(hook('pre-create')))['ChangeFileInfo']['ID']
    assert first != second


@pytest.mark.asyncio
async def test_a_member_names_its_original_and_the_facts_come_from_upload_metadata(
    world: World,
) -> None:
    """A tus 1.0 client sends the facts as ``Upload-Metadata``, not as headers."""
    meta = {
        'OP-Library': 'photos',
        'OP-Device': DEVICE_ID,
        'OP-Role': 'edited',
        'OP-Of': ORIGINAL,
        'OP-Sha256': SHA,
        'OP-Local-Ref': LOCAL_REF,
    }
    answer = await create(hook('pre-create', header={}, metadata=meta))
    assert answer['ChangeFileInfo']['MetaData']['OP-Of'] == ORIGINAL


@pytest.mark.asyncio
async def test_the_limit_is_the_served_ingest_limit_unless_set(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('OP_PHONE_UPLOAD_MAX_BYTES', raising=False)
    cap = 4 * 1024**3
    assert refusal_of(await create(hook('pre-create', size=cap + 1)))[1] == 'upload_too_large'
    assert 'ChangeFileInfo' in await create(hook('pre-create', size=cap))


# --- pre-create: a member of an accepted original, and the backlog bound ---------------------------------


def _member_creation() -> HookRequest:
    return hook('pre-create', header=headers(**{'Op-Role': 'motion', 'Op-Of': ORIGINAL}))


@pytest.mark.asyncio
async def test_a_member_of_an_original_accepted_and_not_stored_yet_is_admitted(
    world: World,
) -> None:
    world.photos = {}
    world.uploads.add(
        role='original', image_id=to_uuid(ORIGINAL), content_sha256=bytes(32), state='queued'
    )
    answer = await create(_member_creation())
    assert 'RejectUpload' not in answer
    assert 'ChangeFileInfo' in answer


@pytest.mark.asyncio
async def test_a_member_of_an_original_the_server_could_not_store_is_refused(
    world: World,
) -> None:
    world.photos = {}
    world.uploads.add(
        role='original', image_id=to_uuid(ORIGINAL), content_sha256=bytes(32), state='failed'
    )
    answer = await create(_member_creation())
    assert answer['RejectUpload'] is True
    assert refusal_of(answer) == (
        409,
        'upload_original_not_stored',
        phone_words.REFUSAL_WORDS['upload_original_not_stored'],
    )


@pytest.mark.asyncio
async def test_a_library_at_its_backlog_is_refused_before_a_byte_is_sent(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_PHONE_PROCESSING_MAX_PENDING', '50')
    for n in range(50):
        world.uploads.add(content_sha256=bytes([n]) * 32, image_id=uuid.uuid4())

    answer = await create(hook('pre-create'))

    assert answer['RejectUpload'] is True
    assert refusal_of(answer) == (
        503,
        'processing_backlog',
        phone_words.REFUSAL_WORDS['processing_backlog'],
    )
    assert answer['HTTPResponse']['Header']['Retry-After'] == '60'


@pytest.mark.asyncio
async def test_a_library_under_its_backlog_admits_the_upload_and_failed_rows_do_not_count(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_PHONE_PROCESSING_MAX_PENDING', '50')
    for n in range(49):
        world.uploads.add(content_sha256=bytes([n]) * 32, image_id=uuid.uuid4())
    for n in range(100, 160):
        world.uploads.add(content_sha256=bytes([n]) * 32, image_id=uuid.uuid4(), state='failed')
    assert 'ChangeFileInfo' in await create(hook('pre-create'))


@pytest.mark.parametrize('value', ['49', '100001', 'many'])
def test_a_backlog_bound_out_of_range_refuses_the_start(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    from src.config.env import EnvError
    from src.config.phone import processing_max_pending

    monkeypatch.setenv('OP_PHONE_PROCESSING_MAX_PENDING', value)
    with pytest.raises(EnvError, match='OP_PHONE_PROCESSING_MAX_PENDING'):
        processing_max_pending()


def test_the_backlog_bound_is_two_thousand_unless_set(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.config.phone import processing_max_pending

    monkeypatch.delenv('OP_PHONE_PROCESSING_MAX_PENDING', raising=False)
    assert processing_max_pending() == 2_000


@pytest.mark.parametrize(
    ('code', 'retry'), [('processing_backlog', '60'), ('storage_unavailable', '30')]
)
def test_a_503_refusal_says_when_to_come_back_by_its_own_code(code: str, retry: str) -> None:
    from src.services.phone.upload_refusal import UploadRefusedError

    sent = UploadRefusedError(code).to_http_response().model_dump(by_alias=True)
    assert sent['StatusCode'] == 503
    assert sent['Header']['Retry-After'] == retry


# --- post-terminate and other events -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_terminated_upload_is_only_logged(world: World) -> None:
    assert await create(hook('post-terminate', header={}, upload_id='12-abc')) == {}


@pytest.mark.asyncio
async def test_an_event_the_service_does_not_use_is_ignored(world: World) -> None:
    assert await create(hook('post-finish')) == {}
