"""Phone hints and title drafts with the database replaced (chapter 17, lane L-HN).

The services run with their sessions, repository calls and the view rule replaced, so what is checked is the
service's own decision: which hints are kept, what is refused while a setting is off, what a draft use sends
to the title edit. The statements are checked against a real database in ``test_hints.py`` and
``test_title_drafts.py`` (pending wave run).
"""

from __future__ import annotations

import contextlib
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos import phone_hints as repo
from src.schemas.curation.admin_settings import PhoneSettings as PhoneSection
from src.schemas.curation.phone import HintBatch, HintItem
from src.schemas.curation.phone_hints import LabelsHintPayload, ScoreHintPayload, TextHintPayload
from src.schemas.curation.phone_titles import TitleDraftBatch, TitleDraftItem
from src.services.library import settings as library_settings
from src.services.phone import hints, title_facts, titles


PROJECT = uuid.uuid4()
DEVICE = '6f1c2d3e-4a5b-4c6d-8e7f-9a0b1c2d3e4f'
IMAGE_A, IMAGE_B = uuid.UUID(int=0xA).hex, uuid.UUID(int=0xB).hex


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None


@contextlib.asynccontextmanager
async def _tx(_session: Any, _project: Any) -> Any:
    yield


def _factory() -> Any:
    return _Session


def _run(coro: Any) -> Any:
    import asyncio

    return asyncio.run(coro)


def _labels(image: str) -> HintItem:
    return HintItem(
        image_id=image,
        kind='labels',
        model='Vision, iOS 26.1',
        payload=LabelsHintPayload.model_validate(
            {'labels': [{'label': 'beach', 'confidence': 0.9}]}
        ),
    )


ON = PhoneSection()
"""Both phone features on, the default of the server settings."""


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: dict[str, Any] = {'upserts': []}
    for module in (hints, titles):
        monkeypatch.setattr(module, 'async_session_factory', _factory)
        monkeypatch.setattr(module, 'project_tx', _tx)

    async def device_key(*_a: Any, **_k: Any) -> int:
        return 7

    monkeypatch.setattr(hints.acks, 'device_key', device_key)
    monkeypatch.setattr(titles.acks, 'device_key', device_key)

    async def keys(_s: Any, _p: Any, ids: list[str]) -> dict[str, int]:
        return {i: n for n, i in enumerate(sorted(ids), start=1)}

    monkeypatch.setattr(hints, 'photo_keys_by_image_id', keys)

    async def scope(*_a: Any, **_k: Any) -> Any:
        return SimpleNamespace()

    monkeypatch.setattr(hints.query, 'library_scope', scope)

    async def in_view(_s: Any, _scope: Any, wanted: Any) -> set[int]:
        return {k for k in wanted if k != seen.get('hidden')}

    monkeypatch.setattr(hints, 'phone_view_keys', in_view)

    async def upsert(_s: Any, _p: Any, device: int, rows: Any) -> None:
        seen['upserts'].append((device, rows))

    monkeypatch.setattr(repo, 'upsert_hints', upsert)

    async def values(_s: Any, _p: Any) -> library_settings.LibraryValues:
        return library_settings.LibraryValues(faces_enabled=seen.get('library_faces', True))

    monkeypatch.setattr(library_settings, 'read_values', values)

    async def location_policy(_s: Any, _p: Any) -> str:
        return 'store'

    monkeypatch.setattr(titles.settings_repo, 'location_policy_in', location_policy)

    monkeypatch.setenv('OP_FACES_ENABLED', '1')
    return seen


def test_a_hint_for_a_photo_outside_the_view_is_dropped_and_counted(wired: dict[str, Any]) -> None:
    wired['hidden'] = 2  # IMAGE_B sorts second
    answer = _run(
        hints.store(
            PROJECT,
            HintBatch(device_id=DEVICE, items=[_labels(IMAGE_A), _labels(IMAGE_B)]),
            None,
            ON,
        )
    )
    assert (answer.stored, answer.dropped) == (1, 1)
    assert answer.dropped_sentence
    ((device, rows),) = wired['upserts']
    assert device == 7
    assert [r['photo_key'] for r in rows] == [1]


def test_a_photo_that_is_not_in_the_library_is_dropped_too(wired: dict[str, Any]) -> None:
    item = _labels(IMAGE_A).model_copy(update={'image_id': 'not-an-id'})
    answer = _run(hints.store(PROJECT, HintBatch(device_id=DEVICE, items=[item]), None, ON))
    assert (answer.stored, answer.dropped) == (0, 1)
    assert wired['upserts'] == [(7, [])]


def test_one_hint_of_a_kind_for_a_photo_is_kept_when_a_batch_names_it_twice(
    wired: dict[str, Any],
) -> None:
    newer = _labels(IMAGE_A).model_copy(update={'model': 'Vision, iOS 26.2'})
    answer = _run(
        hints.store(PROJECT, HintBatch(device_id=DEVICE, items=[_labels(IMAGE_A), newer]), None, ON)
    )
    ((_device, rows),) = wired['upserts']
    assert [r['model'] for r in rows] == ['Vision, iOS 26.2']
    assert answer.stored == 1


def test_the_payload_is_stored_as_the_wire_shape(wired: dict[str, Any]) -> None:
    item = HintItem(
        image_id=IMAGE_A,
        kind='quality',
        model='Vision, iOS 26.1',
        payload=ScoreHintPayload(name='faceCaptureQuality', value=0.5),
    )
    _run(hints.store(PROJECT, HintBatch(device_id=DEVICE, items=[item]), None, ON))
    ((_d, rows),) = wired['upserts']
    assert rows[0]['payload'] == {'name': 'faceCaptureQuality', 'value': 0.5}


def test_hints_off_refuses_and_stores_nothing(
    wired: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(RequestRejectedError) as caught:
        _run(
            hints.store(
                PROJECT,
                HintBatch(device_id=DEVICE, items=[_labels(IMAGE_A)]),
                None,
                PhoneSection(hints=False),
            )
        )
    assert caught.value.detail['error'] == 'hints_off'
    assert wired['upserts'] == []


def test_title_drafts_are_refused_while_the_setting_is_off(
    wired: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    off = PhoneSection(title_drafts=False)
    memory = str(uuid.uuid4())
    body = TitleDraftBatch(
        device_id=DEVICE, items=[TitleDraftItem(memory_id=memory, facts_revision=1, draft='x')]
    )
    with pytest.raises(RequestRejectedError) as caught:
        _run(titles.store(PROJECT, body, None, off))
    assert caught.value.detail['error'] == 'title_drafts_off'
    with pytest.raises(RequestRejectedError) as asked:
        _run(titles.requests(PROJECT, DEVICE, None, None, off))
    assert asked.value.detail['error'] == 'title_drafts_off'


def test_a_draft_the_database_did_not_keep_is_refused_as_facts_changed(
    wired: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    kept_id, stale_id = uuid.uuid4(), uuid.uuid4()

    async def store(_s: Any, _p: Any, _d: int, rows: Any) -> set[uuid.UUID]:
        wired['rows'] = rows
        return {kept_id}

    monkeypatch.setattr(repo, 'store_drafts', store)
    body = TitleDraftBatch(
        device_id=DEVICE,
        items=[
            TitleDraftItem(memory_id=str(kept_id), facts_revision=4, draft='Five days in Lisbon'),
            TitleDraftItem(memory_id=str(stale_id), facts_revision=2, draft='Old'),
        ],
    )
    answer = _run(titles.store(PROJECT, body, None, ON))
    assert answer.stored == 1
    assert [(r.memory_id, r.code) for r in answer.refused] == [
        (str(stale_id), 'title_facts_changed')
    ]
    assert {r['revision'] for r in wired['rows']} == {4, 2}


def test_the_facts_are_words_with_no_key_and_no_place_or_person_yet() -> None:
    memory = repo.WantingMemory(
        5, uuid.uuid4(), 'trip', dt.date(2026, 6, 10), dt.date(2026, 6, 14), 3, None
    )
    facts = title_facts.facts_of(
        memory, places=[], people=[], events=[], southern=False
    ).model_dump()
    assert facts['period'] == 'June 2026'
    assert facts['days'] == 5
    assert not [k for k in facts if k.endswith('_key')]
    assert (
        title_facts.period_words(dt.date(2025, 12, 30), dt.date(2026, 1, 2))
        == 'December 2025 to January 2026'
    )
    assert (
        title_facts.period_words(dt.date(2026, 6, 28), dt.date(2026, 8, 2)) == 'June to August 2026'
    )


def test_using_a_draft_sets_the_title_through_the_one_title_edit_at_the_revision_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    memory = str(uuid.uuid4())
    row = SimpleNamespace(entity_key=9, revision=4)
    draft = repo.Draft(
        9, 'Five days in Lisbon', 4, 'offered', 7, dt.datetime(2026, 12, 4, tzinfo=dt.UTC)
    )
    sent: dict[str, Any] = {}

    async def offered(_p: Any, _m: str) -> Any:
        return row, draft

    async def patch(project: Any, memory_id: str, body: Any) -> None:
        sent.update(project=project, memory_id=memory_id, body=body)

    async def mark(_p: Any, _m: str, key: int, state: str) -> str:
        sent['marked'] = (key, state)
        return 'memory'

    monkeypatch.setattr(titles, '_offered', offered)
    monkeypatch.setattr(titles.edits, 'patch_memory', patch)
    monkeypatch.setattr(titles, '_mark', mark)
    assert _run(titles.use(PROJECT, memory)) == 'memory'
    assert sent['body'].title == 'Five days in Lisbon'
    assert sent['body'].expected_revision == 4
    assert sent['marked'] == (9, 'used')


def test_using_a_draft_of_an_older_revision_is_refused_and_edits_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = SimpleNamespace(entity_key=9, revision=5)
    draft = repo.Draft(9, 'Old', 4, 'offered', 7, dt.datetime(2026, 12, 4, tzinfo=dt.UTC))
    called: list[str] = []

    async def offered(_p: Any, _m: str) -> Any:
        return row, draft

    async def patch(*_a: Any) -> None:
        called.append('patch')

    monkeypatch.setattr(titles, '_offered', offered)
    monkeypatch.setattr(titles.edits, 'patch_memory', patch)
    with pytest.raises(RequestRejectedError) as caught:
        _run(titles.use(PROJECT, str(uuid.uuid4())))
    assert caught.value.detail['error'] == 'title_facts_changed'
    assert called == []


def test_the_statements_are_the_shapes_the_plan_tests_explain() -> None:
    assert 'ON CONFLICT (photo_key, kind) DO UPDATE' in repo.UPSERT_HINTS
    assert (
        'WHERE photo_key = ANY(CAST(:photos AS bigint[])) ORDER BY photo_key, kind'
        in repo.HINTS_OF_PHOTOS
    )
    assert 'OFFSET' not in repo.MEMORIES_WANTING_DRAFTS
    assert 'LIMIT :limit' in repo.MEMORIES_WANTING_DRAFTS
    assert 'WHERE memory_entity_key = :memory' in repo.DRAFT_OF_MEMORY


def _quality(image: str) -> HintItem:
    return HintItem(
        image_id=image,
        kind='quality',
        model='Vision, iOS 26.1',
        payload=ScoreHintPayload(name='faceCaptureQuality', value=0.5),
    )


def _text(image: str) -> HintItem:
    return HintItem(
        image_id=image,
        kind='text',
        model='Vision, iOS 26.1',
        payload=TextHintPayload.model_validate(
            {'lines': [{'text': 'AB 12 CD', 'box': [0.1, 0.4, 0.4, 0.5], 'confidence': 0.9}]}
        ),
    )


def _stored_kinds(wired: dict[str, Any]) -> list[str]:
    return [r['kind'] for _device, rows in wired['upserts'] for r in rows]


def test_a_face_quality_hint_is_dropped_while_the_library_has_faces_off(
    wired: dict[str, Any],
) -> None:
    wired['library_faces'] = False
    body = HintBatch(device_id=DEVICE, items=[_labels(IMAGE_A), _quality(IMAGE_A)])
    answer = _run(hints.store(PROJECT, body, None, ON))
    assert _stored_kinds(wired) == ['labels']
    assert (answer.stored, answer.dropped) == (1, 1)
    assert answer.dropped_sentence


def test_a_face_quality_hint_is_dropped_while_the_deployment_has_faces_off(
    wired: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    _run(hints.store(PROJECT, HintBatch(device_id=DEVICE, items=[_quality(IMAGE_A)]), None, ON))
    assert _stored_kinds(wired) == []


def test_an_unreadable_face_switch_keeps_no_face_quality_hint(
    wired: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'maybe')
    body = HintBatch(device_id=DEVICE, items=[_labels(IMAGE_A), _quality(IMAGE_A)])
    _run(hints.store(PROJECT, body, None, ON))
    assert _stored_kinds(wired) == ['labels']


def test_a_text_hint_is_kept_with_plate_text_off_or_on(wired: dict[str, Any]) -> None:
    body = HintBatch(device_id=DEVICE, items=[_text(IMAGE_A), _quality(IMAGE_A)])
    answer = _run(hints.store(PROJECT, body, None, ON))
    assert sorted(_stored_kinds(wired)) == ['quality', 'text']
    assert (answer.stored, answer.dropped, answer.dropped_sentence) == (2, 0, None)


def test_every_kind_is_kept_while_faces_are_on(wired: dict[str, Any]) -> None:
    body = HintBatch(device_id=DEVICE, items=[_labels(IMAGE_A), _quality(IMAGE_A), _text(IMAGE_A)])
    answer = _run(hints.store(PROJECT, body, None, ON))
    assert sorted(_stored_kinds(wired)) == ['labels', 'quality', 'text']
    assert (answer.dropped, answer.dropped_sentence) == (0, None)


def test_a_batch_with_a_kind_off_and_a_photo_out_of_view_says_both(wired: dict[str, Any]) -> None:
    wired['library_faces'] = False
    wired['hidden'] = 2
    body = HintBatch(
        device_id=DEVICE, items=[_labels(IMAGE_A), _labels(IMAGE_B), _quality(IMAGE_A)]
    )
    answer = _run(hints.store(PROJECT, body, None, ON))
    assert (answer.stored, answer.dropped) == (1, 2)
    assert answer.dropped_sentence is not None
    assert answer.dropped_sentence.count('.') == 2


def _held(kinds: list[str]) -> list[repo.Hint]:
    payloads = {
        'labels': {'labels': [{'label': 'beach', 'confidence': 0.9}]},
        'quality': {'name': 'faceCaptureQuality', 'value': 0.5},
        'aesthetics': {'name': 'overallScore', 'value': 0.2},
        'text': {'lines': [{'text': 'AB 12 CD', 'box': [0.1, 0.4, 0.4, 0.5], 'confidence': 0.9}]},
    }
    at = dt.datetime(2026, 12, 1, tzinfo=dt.UTC)
    return [repo.Hint(1, k, 7, 'Vision, iOS 26.1', payloads[k], at) for k in kinds]


@pytest.fixture
def stored_all(wired: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    async def hints_of(_s: Any, _keys: Any) -> list[repo.Hint]:
        return _held(['aesthetics', 'labels', 'quality', 'text'])

    async def names(_s: Any, _keys: Any) -> dict[int, str]:
        return {7: "Anna's iPhone"}

    monkeypatch.setattr(repo, 'hints_of', hints_of)
    monkeypatch.setattr(repo, 'device_names', names)
    return wired


def _served(wired: dict[str, Any]) -> list[str]:
    return [h.kind for h in _run(hints.served_hints(MagicMock(), PROJECT, 1))]


def test_every_stored_kind_is_served_while_faces_are_on(
    stored_all: dict[str, Any],
) -> None:
    assert _served(stored_all) == ['aesthetics', 'labels', 'quality', 'text']


def test_a_stored_face_quality_hint_is_not_served_while_faces_are_off(
    stored_all: dict[str, Any],
) -> None:
    stored_all['library_faces'] = False
    assert _served(stored_all) == ['aesthetics', 'labels', 'text']


def test_a_stored_text_hint_is_served_with_plate_text_off_or_on(
    stored_all: dict[str, Any],
) -> None:
    assert _served(stored_all) == ['aesthetics', 'labels', 'quality', 'text']


def test_an_unreadable_face_switch_serves_no_face_quality_hint(
    stored_all: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'maybe')
    assert _served(stored_all) == ['aesthetics', 'labels', 'text']
