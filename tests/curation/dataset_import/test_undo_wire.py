"""The undo wire has no image-removal option: an undo keeps every photo (no photo delete exists)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.routers.curation._dataset_import_models import DatasetUndoReportWire, DatasetUndoRequest
from src.services.curation.dataset_import.undo import UndoReport


def test_the_request_refuses_remove_images() -> None:
    with pytest.raises(ValidationError):
        DatasetUndoRequest.model_validate({'dry_run': True, 'remove_images': True})


def test_the_report_has_no_images_deleted_on_either_side() -> None:
    assert 'images_deleted' not in UndoReport(import_id='imp', dry_run=True).to_dict()
    assert 'images_deleted' not in DatasetUndoReportWire.model_fields
    assert 'images_kept' in DatasetUndoReportWire.model_fields
