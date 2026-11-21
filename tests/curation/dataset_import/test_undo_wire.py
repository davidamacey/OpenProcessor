"""The undo wire has no image-removal option: an undo keeps every photo (no photo delete exists)."""

from __future__ import annotations

import pytest
from fastapi import Response
from pydantic import ValidationError

from src.core.exceptions import RequestRejectedError
from src.routers.curation import datasets
from src.routers.curation._dataset_import_models import DatasetUndoReportWire, DatasetUndoRequest
from src.services.curation.dataset_import.undo import UndoReport
from src.services.rejections import rejection


def test_the_request_refuses_remove_images() -> None:
    with pytest.raises(ValidationError):
        DatasetUndoRequest.model_validate({'dry_run': True, 'remove_images': True})


def test_the_report_has_no_images_deleted_on_either_side() -> None:
    assert 'images_deleted' not in UndoReport(import_id='imp', dry_run=True).to_dict()
    assert 'images_deleted' not in DatasetUndoReportWire.model_fields
    assert 'images_kept' in DatasetUndoReportWire.model_fields


@pytest.mark.asyncio
async def test_the_route_answers_409_protected_by_model_before_it_starts_a_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[object] = []

    async def open_import(_import_id: str) -> object:
        return object()

    async def start_undo(view: object, **_kw: object) -> object:
        started.append(view)
        return view

    async def refuse(import_id: str) -> None:
        raise rejection(409, 'protected_by_model', 'a model saw these', import_id=import_id)

    monkeypatch.setattr(datasets, '_open', open_import)
    monkeypatch.setattr(datasets.control, 'check_undoable', lambda _view: None)
    monkeypatch.setattr(datasets.control, 'start_undo', start_undo)
    monkeypatch.setattr(datasets, 'refuse_protected_undo', refuse)
    with pytest.raises(RequestRejectedError) as raised:
        await datasets.undo_dataset_import(
            'imp',
            DatasetUndoRequest(dry_run=False),
            Response(),
            registry=None,  # type: ignore[arg-type]
        )
    assert raised.value.status_code == 409
    assert raised.value.detail['error'] == 'protected_by_model'
    assert started == []
