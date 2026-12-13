"""``read_compare``: the members of a compare of two to four photos (plan 17 section 5)."""

from __future__ import annotations

import datetime as dt
import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos.library_compare_reads import CompareState
from src.db.repos.photo_reads import PhotoSource
from src.domain.blur_cause import FACES_SOFT_WORDS, Cause
from src.domain.focus_targets import FaceFacts, SubjectFacts
from src.schemas.curation.privacy_display import RedactBox
from src.services.accounts import locked_access
from src.services.library import compare, viewer_facts, viewer_quality
from src.services.privacy.redact_boxes import PhotoRedaction


PROJECT = uuid.uuid4()
SESSION: Any = None
IDS = [uuid.UUID(int=n).hex for n in (1, 2, 3, 4, 5)]
FACE = FaceFacts(face_key=1, box=(0.1, 0.1, 0.2, 0.2), sharpness=90.0, side_px=80)
CAR = SubjectFacts(class_name='car', box=(0.3, 0.3, 0.9, 0.8))
COVER = RedactBox(kind='face', style='blur', box=[0.1, 0.1, 0.2, 0.2])


def _photo(n: int, **over: Any) -> PhotoSource:
    fields: dict[str, Any] = {
        'photo_key': n, 'image_id': IDS[n - 1], 'storage_key': 'a/b/c.jpg', 'size_bytes': 10,
        'imohash': '02' * 16, 'content_sha256': 'ab' * 32, 'width': 4000, 'height': 3000,
    }  # fmt: skip
    return PhotoSource(**(fields | over))


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, bound_library: Any) -> dict[str, Any]:
    state: dict[str, Any] = {
        'photos': {uuid.UUID(IDS[n]): _photo(n + 1) for n in range(5)},
        'styles': {},
        'faces_on': True,
        'redact': {},
        'asked': [],
    }

    async def sources(_s: Any, _p: Any, ids: Any) -> dict[uuid.UUID, PhotoSource]:
        state['asked'].append(('sources', len(ids)))
        return {i: state['photos'][i] for i in ids if i in state['photos']}

    async def states(_s: Any, _p: Any, keys: Any) -> dict[int, CompareState]:
        state['asked'].append(('states', len(keys)))
        return {
            k: CompareState(dt.datetime.fromisoformat('2019-06-14T18:22:05'), 100.0 + k, 0.02)
            for k in keys
        }

    async def faces(_s: Any, _p: Any, keys: Any) -> dict[int, list[FaceFacts]]:
        state['asked'].append(('faces', len(keys)))
        return {k: [FACE] for k in keys}

    async def subjects(_s: Any, _p: Any, keys: Any) -> dict[int, SubjectFacts]:
        return dict.fromkeys(keys, CAR)

    async def values(_s: Any, _p: Any) -> Any:
        return SimpleNamespace(faces_enabled=state['faces_on'])

    async def styles(*_a: Any) -> dict[str, str]:
        return state['styles']

    async def redaction(_s: Any, _p: Any, keys: Any, _st: Any) -> dict[int, PhotoRedaction]:
        return {k: state['redact'].get(k, PhotoRedaction()) for k in keys}

    async def quality(_s: Any, _p: Any, keys: Any, *, faces_shown: bool) -> dict[int, Any]:
        state['asked'].append(('quality', len(keys)))
        state['quality_shown'] = faces_shown
        return {
            k: viewer_quality.Quality(
                (1, 2) if faces_shown else None,
                Cause('faces_soft', FACES_SOFT_WORDS) if state.get('cause') else None,
            )
            for k in keys
        }

    monkeypatch.setattr(compare, 'quality_of', quality)
    monkeypatch.setattr(compare.photo_reads, 'photo_sources', sources)
    monkeypatch.setattr(compare.reads, 'compare_states', states)
    monkeypatch.setattr(viewer_facts.reads, 'focus_faces', faces)
    monkeypatch.setattr(viewer_facts.reads, 'main_subjects', subjects)
    monkeypatch.setattr(viewer_facts.settings, 'read_values', values)
    monkeypatch.setattr(compare, 'surface_styles', styles)
    monkeypatch.setattr(compare, 'redact_for_photos', redaction)
    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    return state


@pytest.mark.asyncio
async def test_the_members_come_in_the_order_asked_with_their_pyramid_focus_and_facts(
    world: dict[str, Any],
) -> None:
    got = await compare.read_compare(SESSION, PROJECT, [IDS[2], IDS[0]])
    assert [m.image_id for m in got.members] == [IDS[2], IDS[0]]
    first = got.members[0]
    assert (first.width, first.height, first.taken) == (4000, 3000, '2019-06-14T18:22:05')
    assert [lv.width for lv in first.levels] == [1600, 2560, 4000]
    assert [t.kind for t in first.focus] == ['face', 'subject']
    assert [f.label for f in first.facts] == [
        'Sharpness',
        'Face sharpness',
        'Smiles',
        'Clipped pixels',
    ]
    assert first.facts[0].value == '103'


@pytest.mark.asyncio
async def test_the_smile_count_and_the_blur_cause_are_served_as_facts_and_there_is_no_eyes_fact(
    world: dict[str, Any],
) -> None:
    world['cause'] = True
    got = await compare.read_compare(SESSION, PROJECT, [IDS[0], IDS[1]])
    labels = [f.label for f in got.members[0].facts]
    assert labels == ['Sharpness', 'Why it is soft', 'Face sharpness', 'Smiles', 'Clipped pixels']
    assert [f.text for f in got.members[0].facts if f.label == 'Smiles'] == [
        'Smiling faces: 1 of 2'
    ]
    assert not any(
        'eye' in f.label.lower() or 'eye' in f.text.lower() for f in got.members[0].facts
    )


@pytest.mark.asyncio
async def test_a_compare_reads_once_for_all_its_photos(world: dict[str, Any]) -> None:
    await compare.read_compare(SESSION, PROJECT, IDS[:4])
    assert sorted(world['asked']) == [('faces', 4), ('quality', 4), ('sources', 4), ('states', 4)]


@pytest.mark.asyncio
@pytest.mark.parametrize('ids', [[IDS[0]], IDS, [IDS[0], IDS[0]]])
async def test_fewer_than_two_more_than_four_or_repeated_photos_are_refused(
    world: dict[str, Any], ids: list[str]
) -> None:
    with pytest.raises(RequestRejectedError) as caught:
        await compare.read_compare(SESSION, PROJECT, ids)
    assert caught.value.status_code == 422


@pytest.mark.asyncio
async def test_an_id_the_library_does_not_hold_is_a_404_and_so_is_a_malformed_one(
    world: dict[str, Any],
) -> None:
    foreign = uuid.UUID(int=99).hex
    for ids in ([IDS[0], foreign], [IDS[0], 'not-an-id']):
        with pytest.raises(RequestRejectedError) as caught:
            await compare.read_compare(SESSION, PROJECT, ids)
        assert caught.value.status_code == 404


@pytest.mark.asyncio
async def test_a_locked_photo_is_the_absent_shape_while_the_folder_is_shut(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    world['photos'][uuid.UUID(IDS[1])] = _photo(2, locked=True)
    monkeypatch.setattr(locked_access, 'is_open', lambda: False)
    with pytest.raises(RequestRejectedError) as caught:
        await compare.read_compare(SESSION, PROJECT, [IDS[0], IDS[1]])
    assert caught.value.status_code == 404


@pytest.mark.asyncio
async def test_a_locked_photo_is_served_while_the_folder_is_open(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    world['photos'][uuid.UUID(IDS[1])] = _photo(2, locked=True)
    extended: list[int] = []

    async def extend() -> None:
        extended.append(1)

    monkeypatch.setattr(locked_access, 'is_open', lambda: True)
    monkeypatch.setattr(locked_access, 'extend', extend)
    got = await compare.read_compare(SESSION, PROJECT, [IDS[0], IDS[1]])
    assert len(got.members) == 2
    assert extended == [1]


@pytest.mark.asyncio
async def test_a_video_is_refused(world: dict[str, Any]) -> None:
    world['photos'][uuid.UUID(IDS[1])] = _photo(2, media_kind='video')
    with pytest.raises(RequestRejectedError) as caught:
        await compare.read_compare(SESSION, PROJECT, [IDS[0], IDS[1]])
    assert caught.value.status_code == 422


@pytest.mark.asyncio
async def test_a_covered_face_is_no_target_and_has_no_fact_and_the_cover_is_served(
    world: dict[str, Any],
) -> None:
    world['styles'] = {'face': 'blur'}
    world['redact'] = {1: PhotoRedaction((COVER,), pending=True)}
    got = await compare.read_compare(SESSION, PROJECT, [IDS[0], IDS[1]])
    assert [t.kind for t in got.members[0].focus] == ['subject']
    assert [f.label for f in got.members[0].facts] == ['Sharpness', 'Clipped pixels']
    assert world['quality_shown'] is False
    assert got.members[0].redact == [COVER]
    assert got.members[0].redact_pending is True
    assert got.members[1].redact == []


@pytest.mark.asyncio
async def test_faces_off_for_the_library_serves_no_face_target_and_no_face_fact(
    world: dict[str, Any],
) -> None:
    world['faces_on'] = False
    got = await compare.read_compare(SESSION, PROJECT, [IDS[0], IDS[1]])
    for member in got.members:
        assert [t.kind for t in member.focus] == ['subject']
        assert 'Face sharpness' not in [f.label for f in member.facts]
        assert 'Smiles' not in [f.label for f in member.facts]
    assert world['quality_shown'] is False


def test_the_route_asks_for_two_to_four_ids_in_the_contract() -> None:
    contract = json.loads(
        (Path(__file__).resolve().parents[2] / 'contracts/openapi/curation.json').read_text()
    )
    get = contract['paths']['/curation/projects/{project}/library/compare']['get']
    ids = next(p for p in get['parameters'] if p['name'] == 'image_ids')
    assert (ids['schema']['minItems'], ids['schema']['maxItems']) == (2, 4)
    assert ids['required'] is True
