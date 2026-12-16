"""A run may skip stages of the project's choice, never add one: the override on every ingest surface.

The override is a ``StageOverride`` (``false`` skips a stage and the stages that need it; ``true`` for a stage the
project has off is refused with 422 ``processing_invalid``, reason ``stage_not_in_choice``). These tests assert on
the recipe's engine branches and on the bodies the surfaces send, not on the override object.
"""

from __future__ import annotations

import dataclasses
import uuid
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from _switch_sets import faces_switch

from src.core.exceptions import RequestRejectedError
from src.db.repos.ingest_sources import SourceRow
from src.db.repos.settings import SettingsRow
from src.domain.processing_choice import resolve_choice, stored_choice
from src.schemas.curation.processing import StageOverride
from src.services.curation import ingest_library_settings as settings_mod
from src.services.curation.bulk_ingest import sender as sender_mod
from src.services.curation.bulk_ingest.source_runs import run_params
from src.services.curation.bulk_ingest.sources import IngestSource, from_row
from src.services.curation.dataset_import.options import DatasetImportOptions
from src.services.curation.processing_store import StoredProcessing
from tests._fake_args import fake_as


class _NoSession:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: object) -> None:
        return None


def _store(monkeypatch: pytest.MonkeyPatch, *, preset: Any = None) -> None:
    """The project's stored choice: ``full`` (the default) or ``preset``."""

    async def read(_session: Any, _project: Any, kind: Any) -> StoredProcessing:
        faces = None if kind == 'workspace' else True
        choice = (
            stored_choice(kind, None, allowed=faces_switch(True), on=faces_switch(faces))
            if preset is None
            else resolve_choice(kind, preset=preset, allowed=faces_switch(True))
        )
        row = SimpleNamespace(library={}, processing=None)
        return StoredProcessing(choice, 1, fake_as(SettingsRow, row))

    monkeypatch.setattr(settings_mod.processing_store, 'read', read)
    monkeypatch.setattr(settings_mod, 'async_session_factory', lambda: _NoSession)


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch) -> Any:
    from src.config import CurationConfig
    from src.config.project_context import bind_project
    from src.config.projects import new_project_record

    record = dataclasses.replace(
        new_project_record('lib', CurationConfig()), kind='library', id=uuid.uuid4(), lock_key=9
    )
    with bind_project(record):
        yield record


@pytest.mark.asyncio
async def test_an_override_narrows_the_stored_choice_for_one_run(
    library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _store(monkeypatch)
    plain = await settings_mod.project_recipe()
    narrowed = await settings_mod.project_recipe(StageOverride(faces=False, ocr=False))
    assert 'faces' in plain.plan.branches
    assert 'ocr' in plain.plan.branches
    assert 'faces' not in narrowed.plan.branches
    assert 'face_embed' not in narrowed.plan.branches
    assert 'ocr' not in narrowed.plan.branches
    assert 'detect' in narrowed.plan.branches  # what was not named stays


@pytest.mark.asyncio
async def test_skipping_a_stage_skips_the_stages_that_need_it(
    library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _store(monkeypatch)
    recipe = await settings_mod.project_recipe(StageOverride(detect=False))
    assert 'detect' not in recipe.plan.branches
    assert 'embed_crops' not in recipe.plan.branches
    assert not recipe.stage('clustering')
    assert not recipe.stage('region')


@pytest.mark.asyncio
async def test_a_true_for_a_stage_the_project_has_off_is_a_422_with_the_reason(
    library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _store(monkeypatch, preset='photo_library')
    with pytest.raises(RequestRejectedError) as refused:
        await settings_mod.project_recipe(StageOverride(detect=True))
    assert refused.value.status_code == 422
    detail = refused.value.detail
    assert detail['error'] == 'processing_invalid'
    assert (detail['reason'], detail['stage']) == ('stage_not_in_choice', 'detect')


@pytest.mark.asyncio
async def test_an_override_that_names_nothing_changes_nothing(
    library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _store(monkeypatch)
    assert (await settings_mod.project_recipe(StageOverride())).plan == (
        await settings_mod.project_recipe()
    ).plan


def test_the_override_wire_refuses_a_stage_it_does_not_know() -> None:
    with pytest.raises(ValueError, match='sharpen'):
        StageOverride.model_validate({'sharpen': False})


def test_only_the_stated_stages_are_passed_on() -> None:
    assert StageOverride(ocr=False, faces=True).stated() == {'ocr': False, 'faces': True}
    assert StageOverride().stated() == {}


# --- the bulk sender -----------------------------------------------------------------------------------


def _sender(stages: dict[str, bool] | None) -> tuple[sender_mod.HttpBatchSender, list[Any]]:
    seen: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        return httpx.Response(200, json={'status': 'success', 'results': []})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url='http://api')
    return (
        sender_mod.HttpBatchSender(client, api_prefix='/curation', project='p', stages=stages),
        seen,
    )


@pytest.mark.asyncio
async def test_the_sender_puts_the_skipped_stages_in_every_batch() -> None:
    import json

    sender, seen = _sender({'faces': False, 'ocr': False})
    await sender.post_batch(['/a.jpg'], source='s', run_id='r')
    assert json.loads(seen[0])['stages'] == {'faces': False, 'ocr': False}


@pytest.mark.asyncio
async def test_a_sender_without_stages_leaves_the_field_out() -> None:
    import json

    sender, seen = _sender(None)
    await sender.post_batch(['/a.jpg'], source='s', run_id='r')
    assert 'stages' not in json.loads(seen[0])


# --- the source and its run ----------------------------------------------------------------------------


def test_a_source_keeps_its_stages_in_its_config_and_in_its_runs_params() -> None:
    source = IngestSource(
        name='n', backend='folder', path='/data', source_id='s1', stages={'ocr': False}
    )
    assert source.config()['stages'] == {'ocr': False}
    row = SimpleNamespace(
        id=uuid.uuid4(),
        name='n',
        kind='folder',
        config=source.config(),
        schedule={},
        created_at=SimpleNamespace(isoformat=lambda: ''),
        updated_at=SimpleNamespace(isoformat=lambda: ''),
    )
    assert from_row(fake_as(SourceRow, row)).stages == {'ocr': False}
    assert run_params(source, scan=True, fresh=False)['options']['stages'] == {'ocr': False}


def test_a_source_without_stages_stores_an_empty_set() -> None:
    source = IngestSource(name='n', backend='folder', path='/data')
    assert source.stages == {}
    assert run_params(source, scan=True, fresh=False)['options']['stages'] == {}


def test_a_stage_set_that_says_true_keeps_only_the_skips() -> None:
    assert StageOverride(ocr=False, faces=True).skipped() == {'ocr': False}


# --- the dataset import --------------------------------------------------------------------------------


def test_the_import_key_follows_the_stages_the_import_runs() -> None:
    plain = DatasetImportOptions()
    skipping = DatasetImportOptions(stages=StageOverride(embed_crops=False))
    assert plain.key_fields() != skipping.key_fields()
    assert skipping.key_fields()['stages'] == {'embed_crops': False}
    assert DatasetImportOptions(stages=StageOverride()).key_fields() == plain.key_fields()


# --- the other surfaces ----------------------------------------------------------------------------------


def test_an_object_batch_sends_the_stages_too() -> None:
    sender = sender_mod.ObjectBatchSender(
        httpx.AsyncClient(), api_prefix='/curation', project='p', stages={'faces': False}
    )
    body = sender._request_body(['s3://b/k#etag'], 'tag', 'run')
    assert body['stages'] == {'faces': False}


def test_a_registered_source_cannot_also_carry_run_stages() -> None:
    from src.routers.curation._ingest_bulk_models import BulkIngestRequest

    with pytest.raises(ValueError, match='its own stages'):
        BulkIngestRequest(source_id='x', stages=StageOverride(ocr=False))
    BulkIngestRequest(folder='/data', stages=StageOverride(ocr=False))


def test_the_uploaded_call_carries_stages_beside_its_photos() -> None:
    from src.schemas.curation.internal_ingest import UploadedRequest

    photo = {
        'index': 0,
        'key': 'landing/7/a',
        'identifier': 'a.jpg',
        'extension': 'jpg',
        'size': 1,
        'imohash': 'a' * 32,
        'sha256': 'b' * 64,
    }
    request = UploadedRequest.model_validate(
        {'project_key': 7, 'photos': [photo], 'stages': {'ocr': False}}
    )
    assert request.stages is not None
    assert request.stages.stated() == {'ocr': False}
    with pytest.raises(ValueError, match='sharpen'):
        UploadedRequest.model_validate(
            {'project_key': 7, 'photos': [photo], 'stages': {'sharpen': False}}
        )


def test_a_core_upload_carries_its_stages_beside_its_options() -> None:
    from src.schemas.curation.internal_ingest import UploadedRequest

    photo = {
        'index': 0,
        'key': 'landing/7/a',
        'identifier': 'a.jpg',
        'extension': 'jpg',
        'size': 1,
        'imohash': 'a' * 32,
        'sha256': 'b' * 64,
    }
    request = UploadedRequest.model_validate(
        {
            'project_key': 7,
            'photos': [photo],
            'stages': {'faces': False, 'near_duplicates': False},
            'options': {'image_ids': [None]},
        }
    )
    assert request.stages is not None
    assert request.stages.stated() == {'faces': False, 'near_duplicates': False}
    with pytest.raises(ValueError, match='enable_faces'):
        UploadedRequest.model_validate(
            {
                'project_key': 7,
                'photos': [photo],
                'options': {'image_ids': [None], 'enable_faces': False},
            }
        )
