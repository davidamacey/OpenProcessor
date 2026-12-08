"""``decode_input``: the picture a camera RAW carries goes to the engine, anything else is unchanged."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pytest

from src.clients.photo_path_answers import RawPreview
from src.clients.photo_path_errors import PhotoPathCallError, PhotoPathError
from src.clients.storage.roots import RootedStore
from src.domain.content_ref import ContentRef, PhotoFile
from src.domain.derived_keys import raw_preview_path
from src.services.curation import raw_preview as module
from src.services.curation.raw_preview import (
    NO_EMBEDDED_JPEG,
    NOT_A_RAW,
    UNAVAILABLE,
    UNREADABLE,
    RawPreviewError,
    decode_input,
)


if TYPE_CHECKING:
    from pathlib import Path

PROJECT = 12
SHA = 'ab' + '0' * 62
JPEG = b'\xff\xd8\xff\xe0 the picture inside the RAW'


def _raw(key: str = 'source/source_root/shots/IMG_1.CR2') -> PhotoFile:
    return PhotoFile(key, ContentRef(size=20, imohash='1' * 32, sha256=SHA))


@dataclass
class FakeFront:
    """The front's ``raw_preview``: answers per key, and writes the picture into the store."""

    store: Path
    answers: dict[str, PhotoPathError | RawPreview | Exception] = field(default_factory=dict)
    calls: list[tuple[int, list[str]]] = field(default_factory=list)

    async def raw_preview(
        self, project_key: int, keys: list[str]
    ) -> list[RawPreview | PhotoPathError]:
        self.calls.append((project_key, list(keys)))
        answer = self.answers[keys[0]]
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, RawPreview) and answer.key is not None:
            target = self.store / answer.key.removeprefix('store/')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(JPEG)
        return [answer]


@pytest.fixture
def front(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeFront:
    fake = FakeFront(tmp_path)
    monkeypatch.setattr(module, 'current_project_key', lambda: PROJECT)
    monkeypatch.setattr(module, 'storage_root_paths', lambda: None)
    monkeypatch.setattr(
        module, 'build_rooted_store', lambda _paths: RootedStore({'store': tmp_path})
    )
    monkeypatch.setattr(module.photo_path, 'get_photo_path_client', lambda: fake)
    return fake


def _preview_key() -> str:
    return f'store/projects/{PROJECT}/derived/{raw_preview_path(SHA)}'


@pytest.mark.asyncio
async def test_bytes_and_a_file_that_is_no_raw_candidate_go_to_the_engine_unchanged(
    front: FakeFront,
) -> None:
    jpeg = _raw('source/source_root/a/IMG_1.jpg')
    assert await decode_input(b'client bytes') == b'client bytes'
    assert await decode_input(jpeg) is jpeg
    assert front.calls == []


@pytest.mark.asyncio
async def test_a_raw_is_decoded_from_the_picture_the_front_keeps_and_the_front_is_asked_once(
    front: FakeFront,
) -> None:
    raw = _raw()
    front.answers[raw.key] = RawPreview(key=_preview_key(), size=len(JPEG), created=True)

    assert await decode_input(raw) == JPEG
    assert await decode_input(raw) == JPEG

    assert front.calls == [(PROJECT, [raw.key])]


@pytest.mark.asyncio
async def test_a_raw_whose_picture_is_already_kept_is_read_without_a_call(
    front: FakeFront, tmp_path: Path
) -> None:
    kept = tmp_path / _preview_key().removeprefix('store/')
    kept.parent.mkdir(parents=True)
    kept.write_bytes(JPEG)

    assert await decode_input(_raw()) == JPEG
    assert front.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('kind', 'expected'),
    [
        ('not_a_raw', NOT_A_RAW),
        ('no_embedded_jpeg', NO_EMBEDDED_JPEG),
        ('not_found', UNREADABLE),
        ('not_readable', UNREADABLE),
        ('failed', UNAVAILABLE),
    ],
)
async def test_a_refusal_names_the_file_and_the_reason(
    front: FakeFront, kind: str, expected: str
) -> None:
    raw = _raw()
    front.answers[raw.key] = PhotoPathError(raw.key, kind, 'this IIQ file carries no embedded JPEG')

    with pytest.raises(RawPreviewError) as caught:
        await decode_input(raw)

    assert caught.value.kind == expected
    assert raw.key in caught.value.detail
    assert 'carries no embedded JPEG' in caught.value.detail


@pytest.mark.asyncio
@pytest.mark.parametrize('name', ['page.raw', 'phone.dng', 'IMG_1.CR2'])
async def test_a_file_with_a_raw_name_that_is_a_picture_is_decoded_as_it_is(
    front: FakeFront, name: str
) -> None:
    jpeg = _raw(f'source/source_root/shots/{name}')
    front.answers[jpeg.key] = RawPreview(key=None, size=20, created=False)

    assert await decode_input(jpeg) is jpeg
    assert front.calls == [(PROJECT, [jpeg.key])]


@pytest.mark.asyncio
@pytest.mark.parametrize('name', ['page.TIF', 'page.tiff', 'nice__ f3 - 16bit (4:3).sti'])
async def test_a_tiff_that_is_no_raw_is_decoded_as_the_photo_it_is(
    front: FakeFront, name: str
) -> None:
    scan = _raw(f'source/source_root/scans/{name}')
    front.answers[scan.key] = PhotoPathError(
        scan.key, 'not_a_raw', 'ExifTool reads this file as TIFF, not as a camera RAW'
    )

    assert await decode_input(scan) is scan


@pytest.mark.asyncio
async def test_a_raw_suffix_that_is_no_raw_is_refused_even_when_the_file_is_a_tiff(
    front: FakeFront,
) -> None:
    fake = _raw('source/source_root/scans/page.CR2')
    front.answers[fake.key] = PhotoPathError(
        fake.key, 'not_a_raw', 'ExifTool reads this file as TIFF, not as a camera RAW'
    )

    with pytest.raises(RawPreviewError) as caught:
        await decode_input(fake)

    assert caught.value.kind == NOT_A_RAW


@pytest.mark.asyncio
async def test_a_front_that_cannot_answer_is_a_transient_error_not_a_refusal(
    front: FakeFront,
) -> None:
    raw = _raw()
    front.answers[raw.key] = PhotoPathCallError('answered 500')

    with pytest.raises(RawPreviewError) as caught:
        await decode_input(raw)

    assert caught.value.kind == UNAVAILABLE
