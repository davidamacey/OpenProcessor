"""The flow behind ``POST /internal/ingest/v1/uploaded``: the request's rules, keep, ingest, merge."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.clients import photo_path_keys
from src.clients.photo_path import KeptFile
from src.clients.photo_path_errors import PhotoPathError, PhotoPathUnavailableError
from src.core.exceptions import EngineUnavailableError
from src.schemas.curation.internal_ingest import UploadedRequest
from src.services.curation import uploaded_ingest
from src.services.curation.ingest_models import BatchIngestResult, IngestResult, IngestSummary
from src.services.curation.uploaded_ingest import ingest_uploaded


REAL_KEY_PATH = photo_path_keys.key_path


def photo(index: int, sha: str, project: int = 12, ident: str | None = None) -> dict[str, Any]:
    return {
        'index': index,
        'key': f'landing/{project}/{sha * 64}.u1.{index}',
        'identifier': ident or f'IMG_{index}.jpg',
        'extension': '.jpg',
        'size': 10,
        'imohash': sha * 32,
        'sha256': sha * 64,
    }


def request(*photos: dict[str, Any], project: int = 12) -> UploadedRequest:
    return UploadedRequest.model_validate({'project_key': project, 'photos': list(photos)})


class TestRequestRules:
    def test_a_photo_refused_before_the_hand_over_leaves_a_gap_in_the_send_indexes(self) -> None:
        # the front refuses the second file (say, an unsupported extension) and hands over the
        # other two under the indexes the client sent them with
        kept = request(photo(0, 'a'), photo(2, 'b'))
        assert [p.index for p in kept.photos] == [0, 2]
        assert request(photo(1, 'a')).photos[0].index == 1

    @pytest.mark.parametrize('order', [(1, 0), (0, 0), (2, 1, 3)])
    def test_photos_must_come_in_index_order_from_zero(self, order: tuple[int, ...]) -> None:
        with pytest.raises(ValidationError, match='rising index order'):
            request(*[photo(i, 'a') for i in order])

    def test_a_landing_key_of_another_project_is_refused(self) -> None:
        with pytest.raises(ValidationError, match='landing key of project 12'):
            request(photo(0, 'a', project=13))

    @pytest.mark.parametrize('field', ['imohash', 'sha256'])
    def test_a_hash_that_is_not_lower_case_hex_of_its_length_is_refused(self, field: str) -> None:
        bad = photo(0, 'a')
        bad[field] = 'A' * len(bad[field])
        with pytest.raises(ValidationError):
            request(bad)

    def test_an_empty_request_and_an_oversized_one_are_refused(self) -> None:
        with pytest.raises(ValidationError):
            request()
        with pytest.raises(ValidationError):
            request(*[photo(i, 'a') for i in range(513)])


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {'keep_errors': set(), 'ingested': [], 'down': False}

    class Client:
        async def keep(self, _project: int, keys: list[str]) -> list[Any]:
            if state['down']:
                raise PhotoPathUnavailableError('down')
            return [
                PhotoPathError(k, 'conflict', 'size changed')
                if k in state['keep_errors']
                else KeptFile(f'store/projects/12/originals/{k[11:13]}/{k[11:75]}', 10, True)
                for k in keys
            ]

    async def ingest_landed(_service: Any, files: Any, **kw: Any) -> BatchIngestResult:
        """The flow's side: a file whose key it has already seen in this call is a duplicate. Each
        result names the identifier it was given, so the merge is what a test can check."""
        state['ingested'].append(list(files))
        seen: set[str] = set()
        results = []
        for file, path, identifier in zip(files, kw['image_paths'], kw['identifiers'], strict=True):
            results.append(
                IngestResult(
                    status='duplicate' if file.key in seen else 'success',
                    image_path=path,
                    source_identifier=identifier,
                )
            )
            seen.add(file.key)
        summary = IngestSummary(
            successful=sum(r.status == 'success' for r in results),
            duplicates=sum(r.status == 'duplicate' for r in results),
        )
        return BatchIngestResult(status='success', summary=summary, results=results)

    async def service(_r: Any, _recipe: Any = None) -> object:
        return object()

    async def reserve(_project: Any, _incoming: int) -> None:
        return None  # the quota is tests/auth/test_quota.py's

    monkeypatch.setattr(uploaded_ingest.quota, 'precheck_project', reserve)
    monkeypatch.setattr(uploaded_ingest, 'current_project_id', uuid.uuid4)
    monkeypatch.setattr(uploaded_ingest.photo_path, 'get_photo_path_client', Client)
    monkeypatch.setattr(uploaded_ingest.photo_path_keys, 'key_path', lambda k: Path('/s') / k)
    monkeypatch.setattr(uploaded_ingest, 'ingest_landed', ingest_landed)
    monkeypatch.setattr(uploaded_ingest, 'get_ingest_service', service)
    return state


@pytest.mark.asyncio
async def test_equal_photos_are_all_sent_to_the_flow_and_each_gets_its_own_result(
    fakes: dict[str, Any],
) -> None:
    """Three photos, the first not kept, the other two with the same bytes: the flow gets the two
    kept files (both with the one kept key), and each request photo gets the result of its own
    file, in request order, with the duplicate counted once."""
    photos = [
        photo(0, 'c', ident='lost.jpg'),
        photo(1, 'a', ident='one.jpg'),
        photo(2, 'a', ident='two.jpg'),
    ]
    fakes['keep_errors'] = {photos[0]['key']}
    result = await ingest_uploaded(request(*photos), registry=None)

    (files,) = fakes['ingested']
    assert len(files) == 2
    assert files[0].key == files[1].key
    assert [(r.source_identifier, r.status) for r in result.results] == [
        ('lost.jpg', 'failed'),
        ('one.jpg', 'success'),
        ('two.jpg', 'duplicate'),
    ]
    assert (result.summary.successful, result.summary.duplicates, result.summary.failed) == (
        1,
        1,
        1,
    )


@pytest.mark.asyncio
async def test_results_are_in_request_order_and_the_totals_count_the_unkept_photos(
    fakes: dict[str, Any],
) -> None:
    photos = [photo(0, 'a'), photo(1, 'b'), photo(2, 'c')]
    fakes['keep_errors'] = {photos[0]['key']}
    result = await ingest_uploaded(request(*photos), registry=None)

    assert [(r.source_identifier, r.status) for r in result.results] == [
        ('IMG_0.jpg', 'failed'),
        ('IMG_1.jpg', 'success'),
        ('IMG_2.jpg', 'success'),
    ]
    assert result.summary.failed == 1
    assert result.status == 'partial'


@pytest.mark.asyncio
async def test_an_unreachable_front_raises_the_retryable_error(fakes: dict[str, Any]) -> None:
    fakes['down'] = True
    with pytest.raises(EngineUnavailableError):
        await ingest_uploaded(request(photo(0, 'a')), registry=None)
    assert fakes['ingested'] == []


@pytest.mark.asyncio
async def test_a_given_service_factory_builds_the_service_and_the_apps_is_never_asked(
    fakes: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker has no app, so ``get_ingest_service`` refuses there with 503 ("PE encoder not
    initialized"); a caller that runs in a worker hands its own factory."""

    async def apps_service(_r: Any, _recipe: Any = None) -> object:
        raise AssertionError('the app has no encoder in a worker')

    built = object()
    asked: list[object] = []

    async def own_service() -> Any:
        return built

    async def ingest_landed(service: Any, files: Any, **kw: Any) -> BatchIngestResult:
        asked.append(service)
        results = [IngestResult(status='success', image_path=p) for p in kw['image_paths']]
        return BatchIngestResult(
            status='success', summary=IngestSummary(successful=len(results)), results=results
        )

    monkeypatch.setattr(uploaded_ingest, 'get_ingest_service', apps_service)
    monkeypatch.setattr(uploaded_ingest, 'ingest_landed', ingest_landed)
    result = await ingest_uploaded(
        request(photo(0, 'a')), registry=None, service_factory=own_service
    )
    assert asked == [built]
    assert [r.status for r in result.results] == ['success']


@pytest.mark.asyncio
async def test_with_the_store_on_a_bucket_a_kept_photo_is_ingested_under_its_key(
    fakes: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bucket store has no local path for a kept photo: the flow is handed the stored key as the
    photo's name instead of failing the whole upload (500) on the path lookup."""
    monkeypatch.setattr(uploaded_ingest.photo_path_keys, 'key_path', REAL_KEY_PATH)
    monkeypatch.setenv('OP_STORAGE_URL', 's3://op-store-test')
    result = await ingest_uploaded(request(photo(0, 'a')), registry=None)

    (files,) = fakes['ingested']
    assert [r.status for r in result.results] == ['success']
    assert result.results[0].image_path == files[0].key
    assert files[0].key.startswith('store/projects/12/originals/aa/')


@pytest.mark.asyncio
async def test_a_kept_video_is_registered_as_an_item_and_never_reaches_the_photo_flow(
    fakes: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A photo, a video and a photo: the flow gets the two photos only, the video is registered, and each
    request photo gets its own result in request order with the totals counting all three."""
    registered: list[Any] = []

    async def register(videos: list[Any], *, source: str) -> list[IngestResult]:
        registered.extend(videos)
        return [
            IngestResult(status='success', image_id='f' * 32, source_identifier=v.identifier)
            for v in videos
        ]

    monkeypatch.setattr(uploaded_ingest, 'register_landed_videos', register)
    clip = {**photo(1, 'b', ident='clip.mov'), 'extension': '.mov'}

    got = await ingest_uploaded(
        request(photo(0, 'a', ident='one.jpg'), clip, photo(2, 'c', ident='two.jpg')), registry=None
    )

    assert [len(files) for files in fakes['ingested']] == [2], (
        'the video is not given to the photo flow'
    )
    assert [r.source_identifier for r in got.results] == ['one.jpg', 'clip.mov', 'two.jpg']
    assert [r.image_id for r in got.results][1] == 'f' * 32
    assert [v.identifier for v in registered] == ['clip.mov']
    assert got.summary.successful == 3


# --- per-file stage sets -----------------------------------------------------------------------------


@pytest.fixture
def library_choice(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A bound library whose stored choice is ``full``, read with no database; counts the reads."""
    import dataclasses

    from src.config import CurationConfig
    from src.config.project_context import bind_project
    from src.config.projects import new_project_record
    from src.services.curation import ingest_library_settings
    from tests.curation.ingest_fakes import project_has_no_stored_choice

    project_has_no_stored_choice(monkeypatch)
    reads: list[int] = []
    real_read = ingest_library_settings.processing_store.read

    async def counted(*args: Any) -> Any:
        reads.append(1)
        return await real_read(*args)

    monkeypatch.setattr(ingest_library_settings.processing_store, 'read', counted)
    record = dataclasses.replace(
        new_project_record('lib', CurationConfig()), kind='library', id=uuid.uuid4(), lock_key=12
    )
    with bind_project(record):
        yield reads


def _record_recipes(fakes: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Make the flow's service the recipe it was built with, and record each ingest call as
    ``(recipe, identifiers)``: the engine plan a photo's call carried is the recipe's."""
    calls: list[Any] = []

    async def service(_registry: Any, recipe: Any = None) -> Any:
        return recipe

    async def ingest_landed(recipe: Any, files: Any, **kw: Any) -> BatchIngestResult:
        calls.append((recipe, list(kw['identifiers'])))
        results = [
            IngestResult(status='success', image_path=p, source_identifier=i)
            for p, i in zip(kw['image_paths'], kw['identifiers'], strict=True)
        ]
        return BatchIngestResult(
            status='success',
            summary=IngestSummary(successful=len(results), decode_routes={'gpu': len(results)}),
            results=results,
        )

    monkeypatch.setattr(uploaded_ingest, 'get_ingest_service', service)
    monkeypatch.setattr(uploaded_ingest, 'ingest_landed', ingest_landed)
    return calls


def _with_stages(index: int, sha: str, stages: dict[str, bool] | None) -> dict[str, Any]:
    return {**photo(index, sha), **({} if stages is None else {'stages': stages})}


@pytest.mark.asyncio
async def test_each_photo_is_ingested_with_the_engine_plan_of_its_own_stage_set(
    fakes: dict[str, Any], library_choice: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _record_recipes(fakes, monkeypatch)
    got = await ingest_uploaded(
        request(
            _with_stages(0, 'a', {'ocr': False}),
            _with_stages(1, 'b', {'faces': False}),
            _with_stages(2, 'c', None),
            _with_stages(3, 'd', {'ocr': False}),
        ),
        registry=None,
    )

    by_identifier = {
        identifier: recipe.plan.branches for recipe, ids in calls for identifier in ids
    }
    assert 'ocr' not in by_identifier['IMG_0.jpg']
    assert 'faces' in by_identifier['IMG_0.jpg']
    assert 'faces' not in by_identifier['IMG_1.jpg']
    assert 'ocr' in by_identifier['IMG_1.jpg']
    assert {'ocr', 'faces'} <= set(by_identifier['IMG_2.jpg'])
    assert by_identifier['IMG_3.jpg'] == by_identifier['IMG_0.jpg']
    assert len(calls) == 3, 'photos with one effective set share one ingest call'
    assert [r.source_identifier for r in got.results] == [f'IMG_{i}.jpg' for i in range(4)]
    assert got.summary.successful == 4
    assert got.summary.decode_routes == {'gpu': 4}
    assert library_choice == [1], 'the stored choice is read once per request'


@pytest.mark.asyncio
async def test_a_files_set_narrows_the_runs_set_and_equal_effective_sets_share_a_call(
    fakes: dict[str, Any], library_choice: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _record_recipes(fakes, monkeypatch)
    body = {
        'project_key': 12,
        'stages': {'faces': False},
        'photos': [_with_stages(0, 'a', {'ocr': False}), _with_stages(1, 'b', {'ocr': False})],
    }
    await ingest_uploaded(UploadedRequest.model_validate(body), registry=None)

    ((recipe, identifiers),) = calls
    assert identifiers == ['IMG_0.jpg', 'IMG_1.jpg']
    assert 'faces' not in recipe.plan.branches
    assert 'ocr' not in recipe.plan.branches


@pytest.mark.asyncio
async def test_a_file_that_turns_on_a_stage_past_the_runs_set_is_a_422_before_anything_is_kept(
    fakes: dict[str, Any], library_choice: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.core.exceptions import RequestRejectedError

    calls = _record_recipes(fakes, monkeypatch)
    body = {
        'project_key': 12,
        'stages': {'faces': False},
        'photos': [photo(0, 'a'), _with_stages(1, 'b', {'faces': True})],
    }
    with pytest.raises(RequestRejectedError) as refused:
        await ingest_uploaded(UploadedRequest.model_validate(body), registry=None)

    assert refused.value.status_code == 422
    detail = refused.value.detail
    assert (detail['error'], detail['reason'], detail['stage']) == (
        'processing_invalid',
        'stage_not_in_choice',
        'faces',
    )
    assert calls == []
    assert fakes['ingested'] == []


_NINE_SKIPS = [
    'region',
    'embed_crops',
    'embed_frame',
    'faces',
    'ocr',
    'near_duplicates',
    'signals',
    'clustering',
    'previews',
]


@pytest.mark.asyncio
async def test_more_than_eight_distinct_sets_in_one_request_are_a_422(
    fakes: dict[str, Any], library_choice: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.core.exceptions import RequestRejectedError

    calls = _record_recipes(fakes, monkeypatch)
    eight = [_with_stages(i, 'a', {stage: False}) for i, stage in enumerate(_NINE_SKIPS[:8])]
    await ingest_uploaded(request(*eight), registry=None)
    assert len(calls) == 8

    calls.clear()
    nine = [_with_stages(i, 'a', {stage: False}) for i, stage in enumerate(_NINE_SKIPS)]
    with pytest.raises(RequestRejectedError) as refused:
        await ingest_uploaded(request(*nine), registry=None)
    assert refused.value.status_code == 422
    assert refused.value.detail['error'] == 'too_many_stage_sets'
    assert calls == []


def test_a_core_upload_carries_no_per_photo_set_and_the_photo_wire_refuses_a_stage_it_does_not_know() -> (
    None
):
    with pytest.raises(ValidationError, match='sharpen'):
        request(_with_stages(0, 'a', {'sharpen': False}))
    with pytest.raises(ValidationError, match='per-photo'):
        UploadedRequest.model_validate(
            {
                'project_key': 12,
                'photos': [_with_stages(0, 'a', {'ocr': False})],
                'options': {'image_ids': ['x']},
            }
        )


@pytest.mark.asyncio
async def test_a_caller_with_its_own_recipe_or_service_cannot_also_ask_for_per_photo_sets(
    fakes: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def own_service() -> Any:
        raise AssertionError('refused before any service is built')

    with pytest.raises(ValueError, match='per-photo'):
        await ingest_uploaded(
            request(_with_stages(0, 'a', {'ocr': False})),
            registry=None,
            service_factory=own_service,
        )
    assert fakes['ingested'] == []


# --- per-file video choice -----------------------------------------------------------------------------


def _clip(index: int, sha: str, video: dict[str, Any] | None) -> dict[str, Any]:
    return {
        **photo(index, sha, ident=f'clip{index}.mov'),
        'extension': '.mov',
        **({} if video is None else {'video': video}),
    }


def test_a_photo_cannot_carry_a_video_choice_and_a_video_cannot_carry_a_photo_set() -> None:
    with pytest.raises(ValidationError, match='not a video'):
        request({**photo(0, 'a'), 'video': {'preset': 'full'}})
    with pytest.raises(ValidationError, match='no per-file photo stage set'):
        request({**_clip(0, 'a', None), 'stages': {'ocr': False}})
    with pytest.raises(ValidationError, match='per-photo'):
        UploadedRequest.model_validate(
            {
                'project_key': 12,
                'photos': [_clip(0, 'a', {'preset': 'full'})],
                'options': {'image_ids': ['x']},
            }
        )


@pytest.mark.asyncio
async def test_a_video_with_a_choice_is_registered_with_its_resolved_choice(
    fakes: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    registered: list[Any] = []
    asked: list[Any] = []

    async def documents(_project: Any, bodies: list[Any]) -> list[Any]:
        asked.extend(bodies)
        return [{'resolved': i} for i, _ in enumerate(bodies)]

    async def register(videos: list[Any], *, source: str) -> list[IngestResult]:
        registered.extend(videos)
        return [
            IngestResult(status='success', image_id='f' * 32, source_identifier=v.identifier)
            for v in videos
        ]

    monkeypatch.setattr(uploaded_ingest, 'requested_documents', documents)
    monkeypatch.setattr(uploaded_ingest, 'register_landed_videos', register)
    own = {
        'stages': {
            'detect': True,
            'faces': False,
            'embed_frame': False,
            'ocr': False,
            'plates': False,
            'pose': False,
            'open_vocab': False,
        }
    }
    await ingest_uploaded(
        request(_clip(0, 'a', None), _clip(1, 'b', own), photo(2, 'c')), registry=None
    )

    assert len(asked) == 1, 'only the video that asked is resolved'
    assert [(v.identifier, v.requested_choice) for v in registered] == [
        ('clip0.mov', None),
        ('clip1.mov', {'resolved': 0}),
    ]


@pytest.mark.asyncio
async def test_a_video_choice_that_widens_the_librarys_is_a_422_before_anything_is_kept(
    fakes: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.core.exceptions import RequestRejectedError
    from src.domain.stage_choice import ChoiceError
    from src.services.curation import processing_store

    async def documents(_project: Any, _bodies: list[Any]) -> list[Any]:
        raise processing_store.refused(ChoiceError('stage_not_in_choice', 'ocr'))

    async def register(*_a: Any, **_k: Any) -> list[IngestResult]:
        raise AssertionError('nothing is registered')

    monkeypatch.setattr(uploaded_ingest, 'requested_documents', documents)
    monkeypatch.setattr(uploaded_ingest, 'register_landed_videos', register)
    kept: list[list[str]] = []
    real_keep = uploaded_ingest._keep

    async def keep(req: Any, photos: Any) -> Any:
        kept.append([p.key for p in photos])
        return await real_keep(req, photos)

    monkeypatch.setattr(uploaded_ingest, '_keep', keep)

    with pytest.raises(RequestRejectedError) as refused:
        await ingest_uploaded(
            request(photo(0, 'a'), _clip(1, 'b', {'preset': 'full'})), registry=None
        )
    assert refused.value.status_code == 422
    assert refused.value.detail['reason'] == 'stage_not_in_choice'
    assert kept == []
    assert fakes['ingested'] == []
