"""The core ``/ingest`` adapter: options to recipe, ingest results to the core part of the answer."""

from __future__ import annotations

import contextlib
import dataclasses
import uuid
from typing import Any

import pytest
from curation.ingest_fakes import bound_recipe
from pydantic import ValidationError

from src.core.exceptions import RequestRejectedError
from src.db.repos import core_ingest_reads as reads
from src.domain.processing_choice import narrow
from src.domain.wire_ids import to_wire
from src.schemas.curation.internal_ingest import CoreOptions, UploadedRequest
from src.schemas.curation.processing import StageOverride
from src.services import core_ingest_adapter as adapter
from src.services.curation.ingest_models import BatchIngestResult, DetectorError, IngestResult


@pytest.fixture(autouse=True)
def _core_library_recipe(monkeypatch: pytest.MonkeyPatch) -> None:
    """The core library's stored choice is ``full``: ``project_recipe`` narrows it by the request."""

    async def project_recipe(stages: Any = None) -> Any:
        recipe = bound_recipe(kind='library')
        if stages is None:
            return recipe
        return dataclasses.replace(recipe, choice=narrow(recipe.choice, stages.stated()).choice)

    monkeypatch.setattr(adapter, 'project_recipe', project_recipe)


PROJECT = uuid.uuid4()
NEW = to_wire(uuid.uuid4())
OLD = to_wire(uuid.uuid4())
SHA = 'a' * 64


def _request(ids: list[str | None], **options: Any) -> UploadedRequest:
    photos = [
        {
            'index': i,
            'key': f'landing/7/{SHA}.u.{i}',
            'identifier': f'f{i}.jpg',
            'extension': '.jpg',
            'size': 3,
            'imohash': 'b' * 32,
            'sha256': SHA,
        }
        for i in range(len(ids))
    ]
    return UploadedRequest.model_validate(
        {
            'project_key': 7,
            'photos': photos,
            'options': {'image_ids': ids, 'image_paths': [None] * len(ids), **options},
        }
    )


def _code(exc: pytest.ExceptionInfo[RequestRejectedError]) -> str:
    return exc.value.detail['code']


@pytest.mark.asyncio
async def test_a_plain_request_is_the_core_librarys_own_choice() -> None:
    recipe = await adapter.recipe_of(CoreOptions(), None)
    assert recipe.route == 'library_ingest'
    assert recipe.stage('near_duplicates')
    assert recipe.runs('faces')
    assert recipe.runs(
        'signals'
    )  # the core library gained the signals branch (plan 10, section 3.2)


@pytest.mark.asyncio
async def test_near_duplicates_false_drops_only_the_candidate_lookup() -> None:
    recipe = await adapter.recipe_of(CoreOptions(), StageOverride(near_duplicates=False))
    assert not recipe.stage('near_duplicates')
    assert recipe.runs('embed_frame')


@pytest.mark.asyncio
async def test_no_frame_vector_takes_the_candidate_lookup_with_it() -> None:
    recipe = await adapter.recipe_of(CoreOptions(), StageOverride(embed_frame=False))
    assert not recipe.runs('embed_frame')
    assert not recipe.stage('near_duplicates')  # it needs the frame vector


@pytest.mark.asyncio
async def test_skip_duplicates_false_is_refused_not_ignored() -> None:
    with pytest.raises(RequestRejectedError) as refused:
        await adapter.recipe_of(CoreOptions(skip_duplicates=False), None)
    assert refused.value.status_code == 422
    assert _code(refused) == 'core_duplicates_not_reingested'


@pytest.mark.asyncio
async def test_a_request_with_every_stage_off_still_stores_signals() -> None:
    """Every stage with a switch off leaves only the stages the request has no switch for."""
    recipe = await adapter.recipe_of(
        CoreOptions(),
        StageOverride(ocr=False, detect=False, faces=False, embed_frame=False),
    )
    assert recipe.plan.branches == ('signals',)


@pytest.mark.parametrize(
    'gone',
    [
        'detect_near_duplicates',
        'enable_ocr',
        'enable_detection',
        'enable_faces',
        'enable_clip',
        'defer_heavy_ops',
    ],
)
def test_a_removed_switch_is_not_a_field_of_the_core_options(gone: str) -> None:
    with pytest.raises(ValidationError):
        CoreOptions.model_validate({gone: False})


def test_metadata_and_the_photos_path_are_kept_under_the_keys_the_reads_use() -> None:
    request = _request(
        [None, None, None],
        metadata='{"camera": "x", "image_path": "ignored"}',
        image_paths=['/a/1.jpg', None, ''],
    )
    kept = adapter.client_metadata_of(request)
    assert kept[0] == {'camera': 'x', 'image_path': '/a/1.jpg'}
    assert kept[1] == {'camera': 'x', 'image_path': 'ignored'}
    assert kept[2] == kept[1]


def test_a_photo_sent_with_neither_keeps_no_metadata() -> None:
    assert adapter.client_metadata_of(_request([None, None])) == [None, None]


@pytest.mark.parametrize('metadata', ['{not json', '[1, 2]', '"text"'])
def test_metadata_that_is_not_a_json_object_is_a_400(metadata: str) -> None:
    with pytest.raises(RequestRejectedError) as refused:
        adapter.client_metadata_of(_request([None], metadata=metadata))
    assert refused.value.status_code == 400


def test_the_clients_ids_follow_the_photos_index_and_blank_means_none() -> None:
    request = _request(['mine', None, ''])
    assert adapter.client_ids(request) == ['mine', None, None]


def test_the_clients_ids_follow_the_send_index_when_a_file_before_was_refused() -> None:
    request = _request(['first', 'refused', 'third'])
    request.photos.pop(1)
    assert [p.index for p in request.photos] == [0, 2]
    assert adapter.client_ids(request) == ['first', 'third']


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None


@contextlib.asynccontextmanager
async def _tx(*_: object):
    yield


@pytest.fixture
def stored(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Two stored photos: the new one (key 10) and an older one (key 3) the new one duplicates."""
    world: dict[str, Any] = {
        'names': {
            NEW: reads.PhotoName(10, NEW, 'client-new'),
            OLD: reads.PhotoName(3, OLD, 'client-old', '/old/photo.jpg'),
        },
        'classes': {10: {'car': 2, 'person': 1, 'dog': 1, None: 1}},
        'faces': {10: 3},
        'texts': {10: (2, 'STOP 30')},
    }

    async def project() -> uuid.UUID:
        return PROJECT

    async def names(*_a: Any) -> Any:
        return world['names']

    async def classes(*_a: Any) -> Any:
        return world['classes']

    async def faces(*_a: Any) -> Any:
        return world['faces']

    async def texts(*_a: Any) -> Any:
        return world['texts']

    monkeypatch.setattr(adapter, 'bound_project_id', project)
    monkeypatch.setattr(adapter, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(adapter, 'project_tx', _tx)
    monkeypatch.setattr(reads, 'photo_names_by_image_id', names)
    monkeypatch.setattr(reads, 'item_class_counts', classes)
    monkeypatch.setattr(reads, 'face_counts', faces)
    monkeypatch.setattr(reads, 'whole_photo_text', texts)
    return world


def _batch() -> BatchIngestResult:
    return BatchIngestResult(
        results=[
            IngestResult(
                status='success',
                image_id=NEW,
                imohash='c' * 32,
                detector_errors=[DetectorError(detector=1, model='m2', error='boom')],
            ),
            IngestResult(status='duplicate', image_id=OLD, imohash='d' * 32),
            IngestResult(status='failed', error='decode failed'),
        ]
    )


@pytest.mark.asyncio
async def test_a_stored_photo_gets_its_counts_by_category_and_its_clients_id(
    stored: dict[str, Any],
) -> None:
    core = await adapter.core_batch(
        _request(['client-new', None, None]),
        _batch(),
        bound_recipe('near_duplicates', kind='library'),
    )
    new, dup, failed = core.photos
    assert (new.status, new.image_id) == ('success', 'client-new')
    assert (new.num_detections, new.vehicles, new.people, new.num_faces) == (5, 2, 1, 3)
    assert (new.ocr_texts, new.ocr_text, new.frame_vector) == (2, 'STOP 30', True)
    assert new.errors == ['m2: boom']
    assert (dup.status, dup.image_id, dup.existing_image_id) == ('duplicate', OLD, 'client-old')
    assert dup.existing_image_path == '/old/photo.jpg'
    assert (failed.status, failed.image_id, failed.error) == ('failed', 'f2.jpg', 'decode failed')


@pytest.mark.asyncio
async def test_a_batch_summary_carries_the_library_counts_of_its_new_photos(
    monkeypatch: pytest.MonkeyPatch, stored: dict[str, Any]
) -> None:
    async def space() -> object:
        return object()

    async def candidates(*_a: Any) -> dict[int, list[tuple[int, float]]]:
        return {10: [(3, 0.97)]}

    async def by_key(*_a: Any) -> dict[int, reads.PhotoName]:
        return {3: stored['names'][OLD]}

    monkeypatch.setattr(adapter, 'frame_space', space)
    monkeypatch.setattr(adapter, '_candidates', candidates)
    monkeypatch.setattr(reads, 'photo_names_by_key', by_key)
    totals = await adapter.core_totals(_batch())
    assert (totals.indexed_global, totals.indexed_vehicles, totals.indexed_people) == (1, 2, 1)
    assert (totals.indexed_faces, totals.indexed_ocr, totals.near_duplicates) == (3, 1, 1)


@pytest.mark.asyncio
async def test_a_photo_sent_without_an_id_is_named_by_its_content(stored: dict[str, Any]) -> None:
    stored['names'][NEW] = reads.PhotoName(10, NEW, None)
    core = await adapter.core_batch(
        _request([None, None, None]), _batch(), bound_recipe('near_duplicates', kind='library')
    )
    assert core.photos[0].image_id == NEW


@pytest.mark.asyncio
async def test_ocr_and_clip_off_report_no_text_and_no_frame_vector(stored: dict[str, Any]) -> None:
    recipe = bound_recipe('ocr', 'embed_frame', kind='library')
    core = await adapter.core_batch(_request(['a', 'b', 'c']), _batch(), recipe)
    assert core.photos[0].ocr_texts is None
    assert core.photos[0].frame_vector is False


@pytest.mark.asyncio
async def test_a_client_id_that_names_other_bytes_is_refused_before_anything_is_kept(
    monkeypatch: pytest.MonkeyPatch, stored: dict[str, Any]
) -> None:
    async def known(*_a: Any) -> dict[str, str]:
        return {'taken': OLD, 'mine': NEW}

    async def by_sha(*_a: Any) -> dict[bytes, tuple[int, str]]:
        return {bytes.fromhex(SHA): (10, NEW)}

    monkeypatch.setattr(adapter.photos_repo, 'known_source_identifiers', known)
    monkeypatch.setattr(adapter.photos_repo, 'photos_by_sha256', by_sha)
    refused = await adapter.refuse_taken_ids(_request(['taken', 'mine', None]))
    assert list(refused) == [0]
    assert refused[0].error == "image_id 'taken' already holds other bytes"
    assert refused[0].source_identifier == 'taken'


def test_the_workspace_recipe_is_not_the_library_one() -> None:
    assert bound_recipe(kind='workspace').route == 'curation_ingest'
    assert bound_recipe(kind='library').route == 'library_ingest'


def test_a_stored_photo_is_called_by_its_path_then_its_id_then_its_content() -> None:
    assert reads.PhotoName(1, NEW, 'mine', '/p.jpg').image_path == '/p.jpg'
    assert reads.PhotoName(1, NEW, 'mine').image_path == 'mine'
    assert reads.PhotoName(1, NEW, None).image_path == NEW
