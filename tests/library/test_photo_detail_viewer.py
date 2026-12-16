"""``read_photo_detail`` serves the viewer's ``focus`` and ``levels``, and a covered face is no target (plan 17 section 4)."""

from __future__ import annotations

import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.domain.blur_cause import ALL_SOFT_WORDS, Cause
from src.domain.focus_targets import FaceFacts, SubjectFacts
from src.services.library import photo_detail, viewer_facts, viewer_quality
from src.services.privacy.redact_boxes import PhotoRedaction


PROJECT = uuid.uuid4()
SESSION: Any = None
IMAGE = uuid.UUID(int=5)
FACE = FaceFacts(face_key=1, box=(0.1, 0.1, 0.2, 0.2), sharpness=9.0, side_px=80)
CAR = SubjectFacts(class_name='car', box=(0.3, 0.3, 0.9, 0.8))


def _base(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        'image_id': IMAGE, 'content_sha256': b'\x01' * 32, 'imohash': b'\x02' * 16,
        'source_identifier': 'IMG_1.JPG', 'client_name': None, 'storage_key': 'a/b/c.jpg',
        'source_state': 'present', 'width': 6000, 'height': 4000, 'size_bytes': 10,
        'media_kind': 'photo', 'capture_analyser': None, 'taken_local': dt.datetime.fromisoformat('2020-01-01T00:00:00'),
        'taken_utc': None, 'favourite': False, 'pick': None, 'hidden': False, 'archived': False,
        'locked': False, 'trashed_at': None, 'title': None, 'caption': None, 'projection': None,
        'hdr_kind': None, 'exif_status': 'ok', 'read_local': None, 'read_time_source': None,
        'read_offset_source': None, 'time_precision': None, 'camera_make': None, 'camera_model': None,
        'lens_model': None, 'focal_length_mm': None, 'focal_length_35mm': None, 'orientation': 1,
        'has_location': False, 'altitude_m': None, 'location_accuracy_m': None, 'heading_deg': None,
        'camera_serial': None, 'read_title': None, 'read_caption': None, 'software': None,
        'keywords_read': [], 'gps_speed_mps': None, 'gps_direction_ref': None, 'gps_datum': None,
        'time_source': None, 'lat': None, 'lon': None, 'location_source': None,
    }  # fmt: skip
    base.update(over)
    return base


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch, bound_library: Any) -> dict[str, Any]:
    """Everything the detail reads is answered empty, except what the viewer's part needs."""
    state: dict[str, Any] = {'base': _base(), 'styles': {}, 'faces_on': True, 'faces_read': False}

    async def empty(*_a: Any, **_k: Any) -> Any:
        return []

    async def none(*_a: Any, **_k: Any) -> Any:
        return None

    async def base(*_a: Any) -> dict[str, Any]:
        return state['base']

    async def styles(*_a: Any) -> dict[str, str]:
        return state['styles']

    async def redaction(_s: Any, _p: Any, keys: Any, _st: Any) -> dict[int, PhotoRedaction]:
        return {k: PhotoRedaction() for k in keys}

    async def faces(_s: Any, _p: Any, keys: Any) -> dict[int, list[FaceFacts]]:
        state['faces_read'] = True
        return {k: [FACE] for k in keys}

    async def subjects(_s: Any, _p: Any, keys: Any) -> dict[int, SubjectFacts]:
        return dict.fromkeys(keys, CAR)

    async def values(_s: Any, _p: Any) -> Any:
        return SimpleNamespace(faces_enabled=state['faces_on'], machine_captions=False)

    async def quality(_s: Any, _p: Any, keys: Any, *, faces_shown: bool) -> dict[int, Any]:
        state['quality_shown'] = faces_shown
        return {
            k: viewer_quality.Quality(
                (2, 3) if faces_shown else None, Cause('all_soft', ALL_SOFT_WORDS)
            )
            for k in keys
        }

    monkeypatch.setattr(photo_detail, 'quality_of', quality)
    for name in ('place_row', 'text_read', 'motion_reason', 'photo_signal_row', 'covering_track'):
        monkeypatch.setattr(photo_detail.reads, name, none)
    monkeypatch.setattr(photo_detail.reads, 'text_read', _text_read)
    for name in ('photo_collections', 'object_counts', 'photo_member_files', 'photo_faces'):
        monkeypatch.setattr(photo_detail.reads, name, empty)
    monkeypatch.setattr(photo_detail.reads, 'photo_base', base)
    monkeypatch.setattr(photo_detail, 'surface_styles', styles)
    monkeypatch.setattr(photo_detail, 'redact_for_photos', redaction)
    monkeypatch.setattr(photo_detail, 'photo_groups', _groups)
    monkeypatch.setattr(photo_detail, 'info_text', _info_text)
    monkeypatch.setattr(photo_detail, 'photo_summary', _plate_summary)
    monkeypatch.setattr(photo_detail, 'reasons_for_photo', empty)
    monkeypatch.setattr(photo_detail, 'served_hints', empty)
    monkeypatch.setattr(viewer_facts.reads, 'focus_faces', faces)
    monkeypatch.setattr(viewer_facts.reads, 'main_subjects', subjects)
    monkeypatch.setattr(viewer_facts.settings, 'read_values', values)
    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    return state


async def _text_read(*_a: Any) -> tuple[None, None]:
    return (None, None)


async def _groups(*_a: Any) -> dict[int, Any]:
    return {}


async def _info_text(*_a: Any) -> tuple[str, bool]:
    return ('', False)


async def _plate_summary(*_a: Any, **_k: Any) -> Any:
    from src.schemas.curation.library_photo_detail import PhotoPlateText

    return PhotoPlateText(state='off', count=0, to_check=0)


@pytest.mark.asyncio
async def test_the_detail_serves_the_focus_targets_and_the_pyramid(served: dict[str, Any]) -> None:
    detail = await photo_detail.read_photo_detail(SESSION, PROJECT, 'store', 9)
    assert detail is not None
    assert [(t.kind, t.label) for t in detail.focus] == [
        ('face', 'Sharpest face'),
        ('subject', 'Main subject: car'),
    ]
    assert [lv.width for lv in detail.levels] == [1600, 2560, 4096, 6000]
    assert detail.levels[0].url.endswith('/preview?c=' + detail.preview_url.rsplit('c=', 1)[1])
    assert [f.label for f in detail.quality_facts] == ['Why it is soft', 'Smiles']
    assert not any('eye' in f.label.lower() for f in detail.quality_facts)


@pytest.mark.asyncio
async def test_a_covered_face_is_no_focus_target_in_the_detail(served: dict[str, Any]) -> None:
    served['styles'] = {'face': 'blur'}
    detail = await photo_detail.read_photo_detail(SESSION, PROJECT, 'store', 9)
    assert detail is not None
    assert served['faces_read'] is False
    assert [t.kind for t in detail.focus] == ['subject']
    assert detail.faces_hidden is True
    assert served['quality_shown'] is False
    assert [f.label for f in detail.quality_facts] == ['Why it is soft']


@pytest.mark.asyncio
async def test_faces_off_for_the_library_is_no_focus_target_in_the_detail(
    served: dict[str, Any],
) -> None:
    served['faces_on'] = False
    detail = await photo_detail.read_photo_detail(SESSION, PROJECT, 'store', 9)
    assert detail is not None
    assert served['faces_read'] is False
    assert [t.kind for t in detail.focus] == ['subject']
    assert served['quality_shown'] is False
    assert 'Smiles' not in [f.label for f in detail.quality_facts]


@pytest.mark.asyncio
async def test_a_video_has_no_pyramid_and_no_target(served: dict[str, Any]) -> None:
    served['base'] = _base(media_kind='video')
    detail = await photo_detail.read_photo_detail(SESSION, PROJECT, 'store', 9)
    assert detail is not None
    assert (detail.focus, detail.levels, detail.quality_facts) == ([], [], [])
