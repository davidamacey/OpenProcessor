"""The asset's own file name travels with an upload as ``OP-Name`` and is stored with the photo.

The phone sends ``PHAssetResource.originalFilename`` as tus metadata; ``pre-create`` validates it with the other
facts (UTF-8, at most 255 bytes, no path separator) and ``pre-finish`` records it with the accepted upload and the
job that analyses the upload hands it to the ingest as the photo's client metadata, which the viewer serves as its
file name. A name is optional: a phone that sends none still uploads.
The fakes are ``tests/phone/_upload_world.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from phone._upload_world import (
    DEVICE_ID,
    LOCAL_REF,
    SHA,
    World,
    create,
    headers,
    hook,
    install_world,
    refusal_of,
)
from src.services.phone import upload_facts
from src.services.phone.upload_facts import read_facts


if TYPE_CHECKING:
    from src.schemas.curation.phone_upload_hooks import HookRequest


META = {
    'OP-Library': 'photos',
    'OP-Device': DEVICE_ID,
    'OP-Role': 'original',
    'OP-Sha256': SHA,
    'OP-Local-Ref': LOCAL_REF,
}
PATH = '/data/store/phone-uploads/12-0f3a9c1e'


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return install_world(monkeypatch)


def _finish(**extra: str) -> HookRequest:
    return hook(
        'pre-finish', header={}, metadata={**META, **extra}, upload_id='12-0f3a9c1e', path=PATH
    )


def test_the_name_is_read_with_the_other_facts_and_kept_in_the_upload_metadata() -> None:
    facts = read_facts({}, {**META, 'OP-Name': 'IMG_1234.HEIC'})
    assert facts.name == 'IMG_1234.HEIC'
    assert facts.as_metadata()[upload_facts.NAME] == 'IMG_1234.HEIC'


def test_a_name_in_a_header_wins_like_the_other_facts() -> None:
    facts = read_facts({'Op-Name': ['A.HEIC']}, {**META, 'OP-Name': 'B.HEIC'})
    assert facts.name == 'A.HEIC'


def test_no_name_is_no_name_and_the_metadata_has_none() -> None:
    facts = read_facts({}, META)
    assert facts.name is None
    assert upload_facts.NAME not in facts.as_metadata()


@pytest.mark.parametrize(
    'bad', ['../x.jpg', 'a/b.jpg', 'a\\b.jpg', 'x' * 256, 'a\x07b.jpg', 'IMG_\ufffd.HEIC']
)
def test_a_name_that_is_not_a_plain_file_name_is_refused_with_invalid_request(bad: str) -> None:
    with pytest.raises(upload_facts.UploadRefusedError) as refused:
        read_facts({}, {**META, 'OP-Name': bad})
    assert refused.value.code == 'invalid_request'
    assert 'OP-Name' in refused.value.message


@pytest.mark.asyncio
async def test_an_original_is_recorded_with_its_name_for_the_job_to_hand_the_ingest(
    world: World,
) -> None:
    answer = await create(_finish(**{'OP-Name': 'IMG_1234.HEIC'}))
    assert answer['HTTPResponse']['Header']['OP-Result'] == 'accepted'
    assert [a.client_name for a in world.uploads.accepts] == ['IMG_1234.HEIC']


@pytest.mark.asyncio
async def test_an_original_with_no_name_is_recorded_with_none(world: World) -> None:
    await create(_finish())
    assert [a.client_name for a in world.uploads.accepts] == [None]


@pytest.mark.asyncio
async def test_a_bad_name_refuses_the_upload_at_creation(world: World) -> None:
    request = hook('pre-create', header=headers(**{'Op-Name': 'a/b.jpg'}), metadata={})
    assert refusal_of(await create(request))[:2] == (422, 'invalid_request')
