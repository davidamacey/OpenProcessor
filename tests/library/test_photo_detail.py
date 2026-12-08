"""``read_photo_detail`` and its parts: the effective capture, the policy, faces and people, files."""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException

from src.core.exceptions import RequestRejectedError
from src.db.repos import library_photo_reads as reads
from src.routers.curation import library_photos
from src.services.library import photo_detail
from src.services.library.photo_detail import (
    _files,
    _people_and_faces,
    annotations_of,
    effective_capture,
    stored_folder,
)


def _row(**over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        'exif_status': 'ok', 'read_local': dt.datetime.fromisoformat('2019-06-14T18:22:05'),
        'read_time_source': 'exif_original', 'read_offset_source': 'exif_offset',
        'time_precision': 'second', 'camera_make': 'Fujifilm', 'camera_model': 'X-T3',
        'lens_model': None, 'focal_length_mm': 35.0, 'focal_length_35mm': None, 'orientation': 1,
        'has_location': True, 'altitude_m': 12.0, 'location_accuracy_m': 5.0, 'heading_deg': None,
        'camera_serial': 'AB124821', 'software': None, 'read_title': None, 'read_caption': None,
        'keywords_read': ['food'], 'gps_speed_mps': None, 'gps_direction_ref': None,
        'gps_datum': 'WGS-84', 'taken_local': dt.datetime.fromisoformat('2019-06-14T18:22:05'),
        'taken_utc': dt.datetime.fromisoformat('2019-06-14T17:22:05'), 'time_source': 'exif_original',
        'lat': 38.7223, 'lon': -9.1393, 'location_source': 'exif',
    }  # fmt: skip
    row.update(over)
    return row


def test_the_read_time_keeps_the_files_sources() -> None:
    cap = effective_capture(_row(), 'store', 'capture@2')
    assert (cap.time_source, cap.offset_source, cap.offset_minutes) == (
        'exif_original',
        'exif_offset',
        60,
    )
    assert cap.serial_suffix == '4821'
    assert cap.location is not None
    assert (cap.location.altitude_m, cap.location.datum) == (12.0, 'WGS-84')


def test_a_corrected_time_comes_from_the_folded_state_and_says_user() -> None:
    row = _row(
        taken_local=dt.datetime.fromisoformat('2019-06-14T20:00:00'), taken_utc=dt.datetime.fromisoformat('2019-06-14T19:00:00'),
        time_source='user',
    )  # fmt: skip
    cap = effective_capture(row, 'store', None)
    assert cap.taken_local == '2019-06-14T20:00:00'
    assert (cap.time_source, cap.offset_source, cap.time_precision) == ('user', 'user', 'second')


def test_a_corrected_position_drops_the_files_fix_details() -> None:
    cap = effective_capture(_row(lat=1.5, lon=2.5, location_source='user'), 'store', None)
    assert cap.location is not None
    assert (cap.location.latitude, cap.location.altitude_m, cap.location.datum) == (1.5, None, None)


def test_no_time_is_none_everywhere() -> None:
    cap = effective_capture(_row(taken_local=None, taken_utc=None, time_source=None), 'store', None)
    assert (cap.time_source, cap.offset_source, cap.offset_minutes) == ('none', 'none', None)


@pytest.mark.parametrize(('policy', 'expected'), [('drop', None), ('store_coarse', (38.72, -9.14))])
def test_the_location_policy_decides_the_served_position(policy: str, expected: Any) -> None:
    cap = effective_capture(_row(), policy, None)
    got = None if cap.location is None else (cap.location.latitude, cap.location.longitude)
    assert got == expected
    assert cap.has_location is True


def test_the_folder_of_a_name() -> None:
    assert stored_folder('Trips\\2019\\IMG_1.JPG', 'k/x') == 'Trips/2019'
    assert stored_folder(None, 'a/b/c') == 'a/b'
    assert stored_folder('IMG_1.JPG', 'a/b') == ''


def test_a_role_with_two_files_carries_n(bound_library) -> None:
    files = _files(
        'a' * 32,
        [('edited', 'k/IMG_E1.JPG', 11), ('raw', 'k/a.RAF', 22), ('raw', 'k/b.RAF', 33)],
    )
    paths = [f.path.split('/library/photos/')[1] for f in files]
    assert paths == [
        f'{"a" * 32}/files/edited',
        f'{"a" * 32}/files/raw?n=0',
        f'{"a" * 32}/files/raw?n=1',
    ]
    assert [f.display_name for f in files] == ['IMG_E1.JPG', 'a.RAF', 'b.RAF']


def test_each_file_of_a_bundle_carries_its_size_and_format(bound_library) -> None:
    files = _files(
        'a' * 32,
        [
            ('edited', 'k/IMG_E1.jpeg', 4096),
            ('raw', 'k/IMG_1.CR2', 25_000_000),
            ('recipe', 'k/x.AAE', 0),
        ],
    )
    assert [(f.size_bytes, f.format) for f in files] == [
        (4096, 'JPEG'),
        (25_000_000, 'CR2'),
        (0, 'AAE'),
    ]


@pytest.mark.parametrize(
    ('name', 'expected'),
    [
        ('IMG_1.JPG', 'JPEG'),
        ('IMG_1.jpeg', 'JPEG'),
        ('IMG_1.HEIF', 'HEIC'),
        ('IMG_1.heic', 'HEIC'),
        ('1002__Canon - EOS M3 - RAW (3:2).CR2', 'CR2'),
        ('a.tif', 'TIF'),
        ('noext', ''),
    ],
)
def test_the_format_of_a_file_is_its_suffix_in_words(name: str, expected: str) -> None:
    assert photo_detail.file_format(name) == expected


@pytest.mark.asyncio
async def test_faces_show_a_person_only_when_assigned_and_follow_merges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    faces = [
        {'face_id': uuid.UUID(int=1), 'bbox': [0.1, 0.1, 0.2, 0.2], 'person_state': 'suggested', 'person_entity_key': 5},
        {'face_id': uuid.UUID(int=2), 'bbox': [0.3, 0.3, 0.4, 0.4], 'person_state': 'confirmed', 'person_entity_key': 6},
        {'face_id': uuid.UUID(int=3), 'bbox': [0.5, 0.5, 0.6, 0.6], 'person_state': 'unassigned', 'person_entity_key': None},
    ]  # fmt: skip
    ended = uuid.UUID(int=99)
    asked: list[list[int]] = []

    async def photo_faces(*_a: Any) -> list[dict[str, Any]]:
        return faces

    async def ends(_s: Any, _p: Any, keys: list[int]) -> dict[int, tuple[uuid.UUID, str]]:
        asked.append(list(keys))
        return {6: (ended, 'Ana')}

    monkeypatch.setattr(reads, 'photo_faces', photo_faces)
    monkeypatch.setattr(reads, 'merged_person_ends', ends)
    people, wire = await _people_and_faces(None, uuid.uuid4(), 1)  # type: ignore[arg-type]
    assert asked == [[6]]
    assert [(f.person_id, f.name) for f in wire] == [
        (None, None),
        (str(ended), 'Ana'),
        (None, None),
    ]
    assert [(p.person_id, p.name) for p in people] == [(str(ended), 'Ana')]


@pytest.mark.asyncio
async def test_a_malformed_id_is_404(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(library_photos, 'current_project_id', uuid.uuid4)
    with pytest.raises(RequestRejectedError) as caught:
        await library_photos.get_photo_detail('not-an-id', SimpleNamespace())  # type: ignore[arg-type]
    assert caught.value.status_code == 404


@pytest.mark.asyncio
async def test_a_photo_that_vanishes_is_404(bound_library, monkeypatch: pytest.MonkeyPatch) -> None:
    @asynccontextmanager
    async def tx(*_a: Any):
        yield

    async def found(*_a: Any) -> Any:
        return SimpleNamespace(photo_key=1)

    async def scope(*_a: Any, **_k: Any) -> Any:
        return SimpleNamespace(location_policy='store')

    async def nothing(*_a: Any) -> None:
        return None

    monkeypatch.setattr(library_photos, 'project_tx', tx)
    monkeypatch.setattr(library_photos, 'current_project_id', uuid.uuid4)
    monkeypatch.setattr(library_photos, 'find_photo', found)
    monkeypatch.setattr(library_photos, 'library_scope', scope)
    monkeypatch.setattr(library_photos, 'read_photo_detail', nothing)
    with pytest.raises(HTTPException) as caught:
        await library_photos.get_photo_detail('a' * 32, SimpleNamespace())  # type: ignore[arg-type]
    assert caught.value.status_code == 404
    assert photo_detail.read_photo_detail is not None


@pytest.mark.asyncio
async def test_by_content_asks_the_unique_image_id_and_a_malformed_id_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.routers.curation.library_photos import get_photo_by_content

    @asynccontextmanager
    async def tx(*_a: Any):
        yield

    asked: list[uuid.UUID] = []

    async def present(_s: Any, _p: Any, image_id: uuid.UUID, **_k: Any) -> bool:
        asked.append(image_id)
        return image_id.int % 2 == 1

    monkeypatch.setattr(library_photos, 'project_tx', tx)
    monkeypatch.setattr(library_photos, 'current_project_id', uuid.uuid4)
    monkeypatch.setattr(reads, 'image_present', present)
    held = await get_photo_by_content(uuid.UUID(int=3).hex, SimpleNamespace())  # type: ignore[arg-type]
    absent = await get_photo_by_content(uuid.UUID(int=4).hex, SimpleNamespace())  # type: ignore[arg-type]
    junk = await get_photo_by_content('not-an-id', SimpleNamespace())  # type: ignore[arg-type]
    assert (held.present, absent.present, junk.present) == (True, False, False)
    assert asked == [uuid.UUID(int=3), uuid.UUID(int=4)]


def test_a_photo_is_held_under_an_id_only_while_the_id_names_its_bytes() -> None:
    # an edited photo keeps its id but not its bytes: neither derivation of the stored bytes equals it
    from src.db.repos import library_photo_reads as reads

    for statement in (reads.IMAGE_PRESENT_SQL, reads.IMAGE_PRESENT_UNLOCKED_SQL):
        sql = ' '.join(str(statement).split())
        assert 'p.image_id = CAST(substr(encode(sha256(convert_to(encode(p.imohash,' in sql
        assert (
            'OR p.image_id = CAST(substr(encode(sha256(convert_to(encode(p.content_sha256,' in sql
        )


def test_the_annotations_serve_whether_the_photo_is_in_the_locked_folder() -> None:
    """A viewer that opens a photo from the folder must know to offer the move out; the kit reads it for a video."""
    row = {'favourite': False, 'pick': None, 'archived': False, 'hidden': True, 'trashed_at': None}
    assert annotations_of({**row, 'locked': True}).locked is True
    assert annotations_of({**row, 'locked': False}).locked is False
    assert 's.locked' in reads.BASE_SQL.text, 'the detail statement reads the state the wire serves'
