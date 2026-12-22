"""``task_status``: what an export job's row tells the page, refusal code and refused auto-load included."""

from __future__ import annotations

import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

from src.schemas.models import ExportStatus
from src.services.models.model_export_jobs import task_status


NOW = dt.datetime(2026, 12, 15, tzinfo=dt.UTC)


def _row(status: str, **fields: Any) -> Any:
    row: dict[str, Any] = {
        'id': uuid.uuid4(),
        'status': status,
        'params': {'served_name': 'plates', 'model_name': 'plates'},
        'progress': {},
        'result': {},
        'error_code': None,
        'error_message': None,
        'created_at': NOW,
        'started_at': NOW,
        'finished_at': NOW,
    }
    row.update(fields)
    return SimpleNamespace(**row)


def test_a_refused_model_serves_its_code_beside_the_words() -> None:
    status = task_status(
        _row(
            'failed',
            error_code='family_not_served',
            error_message='the yolov9 family is not served',
        )
    )

    assert status.status is ExportStatus.FAILED
    assert (status.error_code, status.error) == (
        'family_not_served',
        'the yolov9 family is not served',
    )
    assert status.load_message is None


def test_a_job_that_did_not_fail_serves_no_code() -> None:
    assert task_status(_row('running')).error_code is None


def test_a_refused_auto_load_serves_the_engines_sentence() -> None:
    sentence = 'Load refused: plates: the yolo family runs on `tensorrt` but its engine cannot run'
    status = task_status(
        _row(
            'completed',
            result={
                'frame_engine_loaded': False,
                'load_message': sentence,
                'class_names': ['plate'],
            },
        )
    )

    assert status.status is ExportStatus.COMPLETED
    assert status.frame_engine_loaded is False
    assert status.load_message == sentence


def test_a_loaded_model_serves_no_load_message() -> None:
    status = task_status(
        _row('completed', result={'frame_engine_loaded': True, 'load_message': None})
    )

    assert status.frame_engine_loaded is True
    assert status.load_message is None
