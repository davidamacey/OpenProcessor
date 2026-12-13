"""The face tile of a video face is cut from the kept still of its frame, never from the poster (no database, no
engine): ``face_source``, the thumbnail route that calls it, and the refusal of a face-box cut of a video.
The statement that reads the still is planned in ``tests/db/test_video_plans.py`` (V43)."""

from __future__ import annotations

import contextlib
import json
import uuid
from typing import Any

import pytest
from fastapi import HTTPException

from src.clients import frame_engine, photo_path_errors
from src.core.exceptions import RequestRejectedError
from src.db.repos import library_people_reads as reads
from src.domain import frame_engine_outputs as engine_out, video_keys
from src.domain.content_ref import ContentRef
from src.routers.curation import library_people
from src.schemas.curation.library_people import FaceThumbnailQuery
from src.services.curation import derived_files
from src.services.curation.derived_files import WHOLE_FRAME, DerivedPhoto
from src.services.library.people import faces


STILL = 'store/projects/7/derived/video/abc/stills/002000.jpg'
IMAGE = uuid.UUID(int=5)
BOX = (0.3, 0.3, 0.5, 0.5)


def _faces_shown(monkeypatch: pytest.MonkeyPatch, *, covered: bool = False) -> None:
    """The route reads the in-app action of faces in a short transaction first: answer it without a database."""

    @contextlib.asynccontextmanager
    async def transaction(*_a: Any) -> Any:
        yield None

    async def is_covered(*_a: Any) -> bool:
        return covered

    monkeypatch.setattr(library_people, 'project_tx', transaction)
    monkeypatch.setattr(library_people, 'faces_covered', is_covered)


def _video() -> DerivedPhoto:
    return DerivedPhoto(IMAGE.hex, '/data/clip.mp4', 'source/clip.mp4', None, 'video')


def _found(still: str | None) -> reads.FaceForCrop:
    return reads.FaceForCrop(1, BOX, IMAGE, 1920, 1080, still)


def test_a_still_face_is_cut_from_its_photo() -> None:
    photo = DerivedPhoto(IMAGE.hex, '/data/a.jpg', 'source/a.jpg')
    assert faces.face_source(photo, _found(None)) is photo


def test_a_video_face_is_cut_from_its_kept_still_filed_under_the_videos_id() -> None:
    cut = faces.face_source(_video(), _found(STILL))
    assert (cut.storage_key, cut.image_path, cut.media_kind, cut.content) == (
        STILL,
        STILL,
        'photo',
        None,
    )
    assert cut.image_id == IMAGE.hex


def test_a_video_face_with_no_kept_still_is_a_404_never_the_poster() -> None:
    with pytest.raises(RequestRejectedError) as refused:
        faces.face_source(_video(), _found(None))
    assert refused.value.status_code == 404


def test_the_crop_statement_reads_the_still_of_the_frame_by_its_key() -> None:
    sql = ' '.join(str(reads._FACE_FOR_CROP).split())
    assert 'LEFT JOIN video_frames vf ON vf.video_frame_key = f.video_frame_key' in sql
    assert 'vf.still_key' in sql


@pytest.mark.asyncio
async def test_the_thumbnail_of_a_video_face_asks_the_engine_for_a_cut_of_the_still(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[DerivedPhoto] = []

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield object()

    async def face_crop(*_a: Any) -> tuple[reads.FaceForCrop, str]:
        return _found(STILL), IMAGE.hex

    async def find(*_a: Any) -> Any:
        return object()

    async def crop_store_key(photo: DerivedPhoto, *_a: Any, **_k: Any) -> str:
        asked.append(photo)
        return 'crop-key'

    async def send(key_of: Any, *_a: Any, **_k: Any) -> str:
        return await key_of

    monkeypatch.setattr(library_people, 'async_session_factory', lambda: lambda: session())
    monkeypatch.setattr(library_people, 'current_project_id', lambda: uuid.UUID(int=1))
    _faces_shown(monkeypatch)
    monkeypatch.setattr(library_people.faces, 'face_crop', face_crop)
    monkeypatch.setattr(library_people, 'find_photo', find)
    monkeypatch.setattr(library_people, 'derived_photo', lambda _source: _video())
    monkeypatch.setattr(faces, 'crop_store_key', crop_store_key)
    monkeypatch.setattr(library_people, 'send_derived', send)
    answer: Any = await library_people.get_face_thumbnail(
        uuid.UUID(int=9).hex, FaceThumbnailQuery(size=160)
    )
    assert answer == 'crop-key'
    [photo] = asked
    assert photo.storage_key == STILL
    assert photo.media_kind == 'photo'


@pytest.mark.asyncio
async def test_no_face_picture_is_served_while_faces_are_blurred_or_covered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A face crop is the covered subject whole: the route answers 404 before it reads the face or cuts anything."""
    read: list[str] = []

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield object()

    async def face_crop(*_a: Any) -> tuple[reads.FaceForCrop, str]:
        read.append('face_crop')
        return _found(STILL), IMAGE.hex

    monkeypatch.setattr(library_people, 'async_session_factory', lambda: lambda: session())
    monkeypatch.setattr(library_people, 'current_project_id', lambda: uuid.UUID(int=1))
    monkeypatch.setattr(library_people.faces, 'face_crop', face_crop)
    _faces_shown(monkeypatch, covered=True)
    with pytest.raises(RequestRejectedError) as refused:
        await library_people.get_face_thumbnail(uuid.UUID(int=9).hex, FaceThumbnailQuery(size=160))
    assert refused.value.status_code == 404
    assert read == []


@pytest.mark.asyncio
async def test_a_face_box_cut_of_a_video_is_refused_and_a_whole_frame_cut_is_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def nothing_missing(*_a: Any) -> list[derived_files.CropCut]:
        return []

    monkeypatch.setattr(derived_files, 'missing_crop_cuts', nothing_missing)
    monkeypatch.setattr(derived_files, 'current_project_key', lambda: 7)
    with pytest.raises(ValueError, match='poster'):
        await derived_files.crop_store_key(_video(), BOX, max_side=160)
    key = await derived_files.crop_store_key(_video(), WHOLE_FRAME, max_side=1024)
    assert key


class _FrontAnswering:
    """The photo front, answering every key with one error (no front, no store)."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.asked: list[str] = []

    async def fingerprint(self, keys: Any) -> list[Any]:
        self.asked.extend(keys)
        return [photo_path_errors.PhotoPathError(k, self.kind, 'refused') for k in keys]


def _front_refusing(monkeypatch: pytest.MonkeyPatch, kind: str) -> _FrontAnswering:
    front = _FrontAnswering(kind)

    async def nothing_stored(*_a: Any) -> list[derived_files.CropCut]:
        return [derived_files.CropCut(BOX, max_side=160)]

    monkeypatch.setattr(derived_files, 'missing_crop_cuts', nothing_stored)
    monkeypatch.setattr(derived_files, 'current_project_key', lambda: 7)
    monkeypatch.setattr(derived_files.photo_path, 'get_photo_path_client', lambda: front)
    return front


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['bad_key', 'not_allowed', 'not_readable', 'not_found'])
async def test_a_still_the_front_cannot_read_is_a_missing_source_not_a_render_failure(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    front = _front_refusing(monkeypatch, kind)
    still = faces.face_source(_video(), _found(STILL))
    with pytest.raises(FileNotFoundError):
        await derived_files.crop_store_key(still, BOX, max_side=160)
    assert front.asked == [STILL]


@pytest.mark.asyncio
async def test_the_thumbnail_of_a_video_face_whose_still_cannot_be_read_is_the_typed_404_never_a_500(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _front_refusing(monkeypatch, 'bad_key')

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield object()

    async def face_crop(*_a: Any) -> tuple[reads.FaceForCrop, str]:
        return _found(STILL), IMAGE.hex

    async def find(*_a: Any) -> Any:
        return object()

    monkeypatch.setattr(library_people, 'async_session_factory', lambda: lambda: session())
    monkeypatch.setattr(library_people, 'current_project_id', lambda: uuid.UUID(int=1))
    _faces_shown(monkeypatch)
    monkeypatch.setattr(library_people.faces, 'face_crop', face_crop)
    monkeypatch.setattr(library_people, 'find_photo', find)
    monkeypatch.setattr(library_people, 'derived_photo', lambda _source: _video())
    with pytest.raises(HTTPException) as refused:
        await library_people.get_face_thumbnail(uuid.UUID(int=9).hex, FaceThumbnailQuery(size=160))
    assert refused.value.status_code == 404
    detail: Any = refused.value.detail
    assert detail['error'] == 'source_missing'


class _FrontReading:
    """The photo front, answering every key with one content (a file it could read)."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    async def fingerprint(self, keys: Any) -> list[Any]:
        self.asked.extend(keys)
        return [ContentRef(size=900, imohash='ab' * 16, sha256='cd' * 32) for _ in keys]


@pytest.mark.asyncio
async def test_a_video_face_is_rendered_from_the_still_key_the_native_front_and_engine_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The key the front fingerprints and the engine is told to read is the Rust form of the kept still
    (``projects/<n>/derived/video/<32 hex>/stills/<9 digits>.jpg``, the one shape of ``check_stored_source``
    in ``engine/crates/op_local_file/src/key.rs``), and the files are written under the same project."""
    still = video_keys.still_file(7, IMAGE, 12.5)
    front = _FrontReading()
    sent: dict[str, Any] = {}

    async def nothing_stored(*_a: Any) -> list[derived_files.CropCut]:
        return [derived_files.CropCut(BOX, max_side=160)]

    async def call_engine(_pool: Any, source: Any, _plan: Any, **kwargs: Any) -> Any:
        sent['source'] = source
        sent['derived'] = kwargs['derived']
        name = derived_files.CropCut(BOX, max_side=160).name
        return type('Answer', (), {'outputs': {engine_out.DERIVED_NAMES: [name.encode()]}})()

    @contextlib.asynccontextmanager
    async def pool() -> Any:
        yield object()

    monkeypatch.setattr(derived_files, 'missing_crop_cuts', nothing_stored)
    monkeypatch.setattr(derived_files, 'current_project_key', lambda: 7)
    monkeypatch.setattr(derived_files.photo_path, 'get_photo_path_client', lambda: front)
    monkeypatch.setattr(derived_files, 'call_engine', call_engine)
    monkeypatch.setattr(derived_files, '_engine_pool', pool)
    cut = faces.face_source(_video(), _found(still))
    await derived_files.crop_store_key(cut, BOX, max_side=160)

    assert still == f'store/projects/7/derived/video/{IMAGE.hex}/stills/000012500.jpg'
    assert front.asked == [still]
    assert json.loads(frame_engine.source_document(sent['source']))['key'] == still.removeprefix(
        'store/'
    )
    assert (sent['derived'].project_key, sent['derived'].image_id) == (7, IMAGE.hex)
