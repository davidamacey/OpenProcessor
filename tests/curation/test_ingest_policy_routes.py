"""`GET/PUT /ingest/policy` over an in-memory settings store and `POST /ingest/policy/preview` over the
record's stored items (a double of the repository read: no database, no search index)."""

from __future__ import annotations

import copy
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from _class_registry_fake import InMemoryRegistry
from _switch_sets import faces_switch
from config_store.memory_settings import current
from fastapi.testclient import TestClient

from curation.ingest_fakes import project_has_no_stored_choice
from curation.sqlite_record import passthrough_tx
from src.config.settings import ServedModels
from src.db.repos.policy_preview_reads import PreviewRow
from src.domain.processing_choice import resolve_choice
from src.services.curation import ingest_library_settings
from src.services.curation.processing_store import StoredProcessing


URL = '/curation/projects/default/ingest/policy'


def _row(photo: int, name: str, conf: float, area: float, **kw: Any) -> PreviewRow:
    return PreviewRow(photo, conf, area, None, name, 'detector', False, False, 'embedded')._replace(
        **kw
    )


@pytest.fixture
def stored(monkeypatch: pytest.MonkeyPatch) -> list[PreviewRow]:
    """The stored items the preview reads (rows are replaced in place by a test), as the repository
    answers them: grouped by photo, with the embedding state in the primary item space."""
    from src.routers.curation import ingest_policy as router_module
    from src.services.curation import ingest_policy_preview as service

    rows = [
        _row(1, 'person', 0.9, 0.2),
        _row(1, 'car', 0.8, 0.1),
        _row(2, 'car', 0.4, 0.05),
        _row(2, 'traffic light', 0.7, 0.01),
    ]

    async def preview_rows(*_args: Any, max_items: int, **_kwargs: Any) -> list[PreviewRow]:
        return rows[:max_items]

    async def count_subjects(*_args: Any, **_kwargs: Any) -> int:
        return len(rows)

    async def get_primary_space(*_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(id=uuid.uuid4(), vector_table='vec.v1_i_pe_core_l14_crop224_v1')

    monkeypatch.setattr(service, 'preview_rows', preview_rows)
    monkeypatch.setattr(service, 'count_subjects', count_subjects)
    monkeypatch.setattr(service, 'get_primary_space', get_primary_space)
    monkeypatch.setattr(router_module, 'current_project_id', uuid.uuid4)
    passthrough_tx(monkeypatch, service)
    return rows


@pytest.fixture
def client(tmp_path: Any, monkeypatch: pytest.MonkeyPatch):
    registry = InMemoryRegistry()
    monkeypatch.setattr('src.routers.curation.get_class_registry', lambda: registry)
    monkeypatch.setattr('src.routers.curation.ingest_policy.get_class_registry', lambda: registry)
    project_has_no_stored_choice(monkeypatch)

    from _curation_app import shared_curation_app

    from src.core.db_session import get_db
    from src.routers.curation import router as curation_router

    async def no_database() -> Any:
        yield None

    app = shared_curation_app(curation_router)
    app.dependency_overrides[get_db] = no_database
    with TestClient(app) as c:
        yield c


def test_get_returns_defaults_when_never_written(client: TestClient) -> None:
    body = client.get(URL).json()
    assert body['revision'] == 0
    assert body['embedding']['mode'] == 'all'
    assert body['detect'] == {
        'min_confidence': None,
        'min_box_area_frac': None,
        'max_per_image': None,
        'classes': None,
        'exclude_classes': [],
        'class_resolution': 'by_name',
    }
    assert 'detector' not in body


def test_put_round_trips_and_bumps_the_revision(client: TestClient) -> None:
    put = {'expected_revision': 0, 'embedding': {'mode': 'selected', 'classes': ['Car', 'unicorn']}}
    first = client.put(URL, json=put)
    assert first.status_code == 200, first.text
    assert first.json()['revision'] == 1
    assert first.json()['unknown_names'] == ['Car', 'unicorn']  # empty registry: both unknown

    got = client.get(URL).json()
    assert got['embedding'] == {
        'min_confidence': None,
        'min_box_area_frac': None,
        'max_per_image': None,
        'mode': 'selected',
        'classes': ['Car', 'unicorn'],
    }
    second = client.put(URL, json={'expected_revision': 1})
    assert second.json()['revision'] == 2
    assert client.get(URL).json()['embedding']['mode'] == 'all'
    assert current().policies['ingest_policy']['revision'] == 2


def test_stale_expected_revision_is_409_and_writes_nothing(client: TestClient) -> None:
    assert client.put(URL, json={'expected_revision': 0}).status_code == 200
    stored_policies = copy.deepcopy(current().policies)
    stale = client.put(
        URL, json={'expected_revision': 0, 'embedding': {'mode': 'selected', 'classes': ['car']}}
    )
    assert stale.status_code == 409
    assert current().policies == stored_policies
    assert client.get(URL).json()['embedding']['mode'] == 'all'


def test_selected_without_a_criterion_is_422(client: TestClient) -> None:
    r = client.put(URL, json={'expected_revision': 0, 'embedding': {'mode': 'selected'}})
    assert r.status_code == 422


def test_preview_counts_over_stored_items_and_writes_nothing(
    client: TestClient, stored: list[PreviewRow]
) -> None:
    stored_policies = copy.deepcopy(current().policies)
    r = client.post(
        f'{URL}/preview',
        json={'embedding': {'mode': 'selected', 'classes': ['car'], 'min_confidence': 0.5}},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body['total_items'], body['scanned'], body['truncated']) == (4, 4, False)
    assert (body['would_embed'], body['would_not_embed']) == (1, 3)  # only the first car: above 0.5
    by = {c['name']: (c['would_embed'], c['would_not_embed']) for c in body['by_class']}
    assert by == {'car': (1, 1), 'person': (0, 1), 'traffic light': (0, 1)}
    assert {c['name']: c['display_name'] for c in body['by_class']} == {
        'car': 'Car',
        'person': 'Person',
        'traffic light': 'Traffic light',
    }
    assert body['estimated_vector_mb'] == pytest.approx(1 * 1024 * 4 / 1e6, abs=0.01)
    assert current().policies == stored_policies


def test_preview_caps_per_image_using_one_images_items(
    client: TestClient, stored: list[PreviewRow]
) -> None:
    body = client.post(
        f'{URL}/preview', json={'embedding': {'mode': 'selected', 'max_per_image': 1}}
    ).json()
    assert body['would_embed'] == 2  # one per image (photo 1: person, photo 2: traffic light 0.7)


def test_a_stale_revision_is_a_typed_409(client: TestClient) -> None:
    r = client.put(URL, json={'expected_revision': 5})
    assert r.status_code == 409
    assert r.json()['detail']['error'] == 'revision_conflict'


def test_a_class_the_item_carries_names_it_before_the_detector_label(
    client: TestClient, stored: list[PreviewRow]
) -> None:
    stored[0] = stored[0]._replace(class_name='pedestrian')
    body = client.post(f'{URL}/preview', json={'embedding': {'mode': 'all'}}).json()
    assert {c['name'] for c in body['by_class']} == {'pedestrian', 'car', 'traffic light'}


def test_a_validated_item_with_no_vector_is_not_counted_as_labeled(
    client: TestClient, stored: list[PreviewRow]
) -> None:
    stored[:] = [r._replace(embedding_state='deferred', class_validated=True) for r in stored]
    body = client.post(
        f'{URL}/preview', json={'embedding': {'mode': 'selected', 'classes': ['unicorn']}}
    ).json()
    assert (body['would_embed'], body['embedded_because_labeled']) == (0, 0)


def test_preview_equals_the_ingest_selection_and_names_labeled_extras(
    client: TestClient, stored: list[PreviewRow]
) -> None:
    from src.services.curation.ingest_policy import EmbeddingPolicy, select_for_embedding
    from src.services.curation.item_doc import DetectedItem

    policy = EmbeddingPolicy(mode='selected', classes=['car'])
    by_image: dict[int, list[DetectedItem]] = {}
    for row in stored:
        side = row.area**0.5
        by_image.setdefault(row.photo_key, []).append(
            DetectedItem(
                bbox_pixel=(0, 0, side * 100, side * 100),
                score=row.detector_confidence or 0.0,
                proposal_name=row.detector_class_name,
            )
        )
    ingest = sum(
        s == 'embedded'
        for items in by_image.values()
        for s in select_for_embedding(items, policy, 100, 100, embed_crops=True)
    )
    body = client.post(f'{URL}/preview', json={'embedding': policy.model_dump()}).json()
    assert body['would_embed'] == ingest == 2
    assert body['embedded_because_labeled'] == 0

    stored[0] = stored[0]._replace(class_validated=True)  # the person validated its class
    body = client.post(f'{URL}/preview', json={'embedding': policy.model_dump()}).json()
    assert body['would_embed'] == ingest + 1
    assert body['embedded_because_labeled'] == 1


@pytest.mark.parametrize('state', ['not_selected', 'deferred', 'failed'])
def test_preview_ignores_a_label_on_an_item_stored_without_a_vector(
    client: TestClient, stored: list[PreviewRow], state: str
) -> None:
    """Labeling a not_selected item later does not embed it (only a re-ingest
    does), so the preview must not count it either."""
    from src.services.curation.ingest_policy import EmbeddingPolicy

    policy = EmbeddingPolicy(mode='selected', classes=['car'])
    before = client.post(f'{URL}/preview', json={'embedding': policy.model_dump()}).json()
    stored[0] = stored[0]._replace(class_validated=True, embedding_state=state)
    after = client.post(f'{URL}/preview', json={'embedding': policy.model_dump()}).json()
    assert after['would_embed'] == before['would_embed']
    assert after['embedded_because_labeled'] == 0


def test_a_listing_cut_at_the_cap_says_it_is_truncated(
    client: TestClient, stored: list[PreviewRow], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr('src.services.curation.ingest_policy_preview.PREVIEW_MAX_ITEMS', 3)
    body = client.post(f'{URL}/preview', json={'embedding': {'mode': 'all'}}).json()
    assert (body['total_items'], body['scanned'], body['truncated']) == (4, 3, True)


@pytest.mark.parametrize(
    ('stages', 'unknown'),
    [
        ({'detect'}, ['large vehicle', 'person standing', 'unicorn']),
        ({'detect', 'obb'}, ['person standing', 'unicorn']),
        ({'detect', 'pose'}, ['large vehicle', 'unicorn']),
        ({'detect', 'pose', 'obb'}, ['unicorn']),
    ],
)
def test_the_names_of_a_box_model_are_known_while_the_choice_runs_its_stage(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    stages: set[str],
    unknown: list[str],
) -> None:
    for model, label in (
        (ServedModels.POSE_MODEL, 'person standing'),
        (ServedModels.OBB_MODEL, 'large vehicle'),
    ):
        (tmp_path / model).mkdir()
        (tmp_path / model / 'labels.txt').write_text(f'{label}\n')
    monkeypatch.setenv('OP_MODEL_REPO', str(tmp_path))

    async def read(_session: Any, _project: Any, kind: Any) -> StoredProcessing:
        choice = resolve_choice(kind, stages=stages, allowed=faces_switch(True))
        return StoredProcessing(choice, 1, None)

    monkeypatch.setattr(ingest_library_settings.processing_store, 'read', read)

    answer = client.put(
        URL,
        json={
            'expected_revision': 0,
            'detect': {'exclude_classes': ['large vehicle', 'person standing', 'unicorn']},
        },
    )

    assert answer.status_code == 200, answer.text
    assert answer.json()['unknown_names'] == unknown
