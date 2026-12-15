"""``decode_input``: the JPEG a camera RAW carries serves as its picture when it is large enough, else the RAW goes
to the engine to be decoded in full; anything that is no RAW is unchanged (plan 08 section 4.7)."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pytest

from src.clients.photo_path_answers import RawPreview
from src.clients.photo_path_errors import PhotoPathCallError, PhotoPathError
from src.clients.storage.roots import RootedStore
from src.core.metrics import OP_RAW_DECODE_SOURCE_TOTAL
from src.domain.content_ref import ContentRef, PhotoFile
from src.domain.derived_keys import raw_preview_path
from src.domain.frame_engine_derived import CutSpec, DerivedSpec
from src.services.curation import raw_preview as module
from src.services.curation.raw_preview import (
    NOT_A_RAW,
    UNAVAILABLE,
    UNREADABLE,
    DecodeInput,
    RawPreviewError,
    decode_input,
)


if TYPE_CHECKING:
    from pathlib import Path

PROJECT = 12
SHA = 'ab' + '0' * 62
WHOLE = (0.0, 0.0, 1.0, 1.0)


def _jpeg(width: int, height: int) -> bytes:
    """A header-only JPEG (SOI, SOF0 claiming ``width x height``, EOI): what the size rule reads."""
    sof = b'\xff\xc0' + struct.pack('>HBHHB', 11, 8, height, width, 1) + b'\x01\x11\x00'
    return b'\xff\xd8' + sof + b'\xff\xd9'


# The X-H2: a 4,416 px preview of a 7,752 x 5,178 RAW (plan 08 section 3.6).
PREVIEW = _jpeg(4416, 2944)
FULL = (7752, 5178)


def _raw(key: str = 'source/source_root/shots/IMG_1.RAF') -> PhotoFile:
    return PhotoFile(key, ContentRef(size=20, imohash='1' * 32, sha256=SHA))


def _spec(*cuts: CutSpec) -> DerivedSpec:
    return DerivedSpec(project_key=PROJECT, image_id='a' * 32, cuts=cuts)


@dataclass
class FakeFront:
    """The front's ``raw_preview``: answers per key, and writes the picture into the store."""

    store: Path
    picture: bytes = PREVIEW
    lose_the_picture: bool = False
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
            if not self.lose_the_picture:
                target.write_bytes(self.picture)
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


def _kept(full: tuple[int, int] | None = FULL) -> RawPreview:
    return RawPreview(key=_preview_key(), size=len(PREVIEW), created=True, full_size=full)


def _count(source: str, reason: str) -> float:
    return OP_RAW_DECODE_SOURCE_TOTAL.labels(source=source, reason=reason)._value.get()


@pytest.mark.asyncio
async def test_bytes_and_a_file_that_is_no_raw_candidate_go_to_the_engine_unchanged(
    front: FakeFront,
) -> None:
    jpeg = _raw('source/source_root/a/IMG_1.jpg')
    assert await decode_input(b'client bytes') == DecodeInput(b'client bytes')
    assert (await decode_input(jpeg)).photo is jpeg
    assert front.calls == []


@pytest.mark.asyncio
async def test_a_preview_of_3000_pixels_or_more_serves_and_the_engine_gets_its_bytes(
    front: FakeFront,
) -> None:
    raw = _raw()
    front.answers[raw.key] = _kept()
    before = _count('preview', 'served')

    got = await decode_input(raw)

    assert got == DecodeInput(PREVIEW, 'served', preview_size=(4416, 2944), full_size=FULL)
    assert _count('preview', 'served') == before + 1


@pytest.mark.asyncio
async def test_a_preview_that_is_too_small_sends_the_raw_with_its_reason_and_the_counter_says_so(
    front: FakeFront,
) -> None:
    raw = _raw('source/source_root/shots/P1000116.RW2')
    front.picture = _jpeg(1920, 1440)  # the GH6
    front.answers[raw.key] = _kept(full=(11544, 8664))
    before = _count('full', 'preview_small')

    got = await decode_input(raw)

    assert got.photo is raw
    assert (got.reason, got.preview_size, got.full_size) == (
        'preview_small',
        (1920, 1440),
        (11544, 8664),
    )
    assert _count('full', 'preview_small') == before + 1


@pytest.mark.asyncio
async def test_a_preview_cropped_to_another_aspect_sends_the_raw(front: FakeFront) -> None:
    raw = _raw()
    front.picture = _jpeg(4416, 3500)
    front.answers[raw.key] = _kept()

    got = await decode_input(raw)

    assert (got.photo is raw, got.reason) == (True, 'preview_aspect')


@pytest.mark.asyncio
async def test_a_raw_with_no_embedded_jpeg_is_sent_as_the_raw_not_refused(
    front: FakeFront,
) -> None:
    raw = _raw('source/source_root/shots/IQ4_150MP_L_14.iiq')  # the Phase One
    front.answers[raw.key] = PhotoPathError(
        raw.key, 'no_embedded_jpeg', 'this IIQ file carries no embedded JPEG'
    )
    before = _count('full', 'no_embedded_jpeg')

    got = await decode_input(raw)

    assert got == DecodeInput(raw, 'no_embedded_jpeg')
    assert _count('full', 'no_embedded_jpeg') == before + 1


@pytest.mark.asyncio
async def test_a_listed_jpeg_that_is_none_is_sent_as_the_raw_with_its_own_reason(
    front: FakeFront,
) -> None:
    raw = _raw()
    front.answers[raw.key] = PhotoPathError(raw.key, 'not_a_jpeg', 'lists JpgFromRaw but no JPEG')

    assert (await decode_input(raw)).reason == 'not_a_jpeg'


@pytest.mark.asyncio
async def test_a_kept_picture_with_no_frame_header_is_not_a_jpeg_and_the_raw_goes(
    front: FakeFront,
) -> None:
    raw = _raw()
    front.picture = b'\xff\xd8\xff\xd9 no frame'
    front.answers[raw.key] = _kept()

    got = await decode_input(raw)

    assert (got.photo is raw, got.reason, got.preview_size) == (True, 'not_a_jpeg', None)


@pytest.mark.asyncio
async def test_a_cut_of_8192_pixels_on_a_4416_pixel_preview_sends_the_raw(
    front: FakeFront,
) -> None:
    raw = _raw()
    front.answers[raw.key] = _kept()
    spec = _spec(CutSpec(WHOLE, max_side=2048), CutSpec(WHOLE, max_side=8192))

    got = await decode_input(raw, spec)

    assert (got.photo is raw, got.reason, got.preview_size) == (True, 'cut_too_large', (4416, 2944))
    assert (await decode_input(raw, _spec(CutSpec(WHOLE, max_side=4096)))).reason == 'served'


@pytest.mark.asyncio
async def test_the_front_is_asked_every_time_because_the_rule_needs_the_full_size(
    front: FakeFront,
) -> None:
    raw = _raw()
    front.answers[raw.key] = _kept()

    await decode_input(raw)
    await decode_input(raw)

    assert front.calls == [(PROJECT, [raw.key])] * 2


@pytest.mark.asyncio
async def test_a_raw_libraw_cannot_read_is_served_by_its_preview_whatever_its_size(
    front: FakeFront,
) -> None:
    raw = _raw()
    front.picture = _jpeg(1920, 1440)
    front.answers[raw.key] = _kept(full=None)

    got = await decode_input(raw, _spec(CutSpec(WHOLE, max_side=8192)))

    assert got == DecodeInput(front.picture, 'served', preview_size=(1920, 1440), full_size=None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('kind', 'expected'),
    [
        ('not_a_raw', NOT_A_RAW),
        ('not_found', UNREADABLE),
        ('not_readable', UNREADABLE),
        ('failed', UNAVAILABLE),
    ],
)
async def test_a_refusal_names_the_file_and_the_reason(
    front: FakeFront, kind: str, expected: str
) -> None:
    raw = _raw()
    front.answers[raw.key] = PhotoPathError(raw.key, kind, 'the front says why')

    with pytest.raises(RawPreviewError) as caught:
        await decode_input(raw)

    assert caught.value.kind == expected
    assert raw.key in caught.value.detail
    assert 'the front says why' in caught.value.detail


@pytest.mark.asyncio
@pytest.mark.parametrize('name', ['page.raw', 'phone.dng', 'IMG_1.CR2'])
async def test_a_file_with_a_raw_name_that_is_a_picture_is_decoded_as_it_is(
    front: FakeFront, name: str
) -> None:
    jpeg = _raw(f'source/source_root/shots/{name}')
    front.answers[jpeg.key] = RawPreview(key=None, size=20, created=False, full_size=None)

    got = await decode_input(jpeg)

    assert got == DecodeInput(jpeg)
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

    assert (await decode_input(scan)) == DecodeInput(scan)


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


@pytest.mark.asyncio
async def test_a_kept_picture_the_store_lost_is_a_transient_error(front: FakeFront) -> None:
    raw = _raw()
    front.lose_the_picture = True
    front.answers[raw.key] = _kept()

    with pytest.raises(RawPreviewError) as caught:
        await decode_input(raw)

    assert caught.value.kind == UNAVAILABLE
    assert raw.key in caught.value.detail
