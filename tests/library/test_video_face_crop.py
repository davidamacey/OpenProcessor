"""The face tile of a video face is cut from the kept still of its frame, never from the poster (no database, no
engine): ``face_source``, the thumbnail route that calls it, and the refusal of a face-box cut of a video.
The statement that reads the still is planned in ``tests/db/test_video_plans.py`` (V43)."""

from __future__ import annotations

import contextlib
import uuid
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos import library_people_reads as reads
from src.routers.curation import library_people
from src.schemas.curation.library_people import FaceThumbnailQuery
from src.services.curation import derived_files
from src.services.curation.derived_files import WHOLE_FRAME, DerivedPhoto
from src.services.library.people import faces


STILL = 'store/projects/7/derived/video/abc/stills/002000.jpg'
IMAGE = uuid.UUID(int=5)
BOX = (0.3, 0.3, 0.5, 0.5)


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
    monkeypatch.setattr(library_people.faces, 'face_crop', face_crop)
    monkeypatch.setattr(library_people, 'find_photo', find)
    monkeypatch.setattr(library_people, 'derived_photo', lambda _source: _video())
    monkeypatch.setattr(faces, 'crop_store_key', crop_store_key)
    monkeypatch.setattr(library_people, 'send_derived', send)
    answer: Any = await library_people.get_face_thumbnail(
        str(uuid.UUID(int=9)), FaceThumbnailQuery(size=160)
    )
    assert answer == 'crop-key'
    [photo] = asked
    assert photo.storage_key == STILL
    assert photo.media_kind == 'photo'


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
