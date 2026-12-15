"""``/ingest/directory*``: a thin adapter over the core library's bulk-ingest run. What it refuses
and how a finished run is answered."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.routers.ingest import directory


def _refuse(**changes: Any) -> RequestRejectedError:
    args: dict[str, Any] = {
        'recursive': True,
        'max_images': None,
        'skip_duplicates': True,
    }
    args.update(changes)
    with pytest.raises(RequestRejectedError) as refused:
        directory.refuse_unsupported(**args)
    return refused.value


def test_the_defaults_are_what_a_directory_run_does() -> (
    None
):  # smoke: the defaults are what a directory run does
    directory.refuse_unsupported(
        recursive=True,
        max_images=None,
        skip_duplicates=True,
    )


@pytest.mark.parametrize(
    ('changes', 'parameter'),
    [
        ({'recursive': False}, 'recursive'),
        ({'max_images': 5}, 'max_images'),
        ({'skip_duplicates': False}, 'skip_duplicates'),
    ],
)
def test_a_value_the_run_does_not_honour_is_refused_not_ignored(
    changes: dict[str, Any], parameter: str
) -> None:
    refused = _refuse(**changes)
    assert refused.status_code == 422
    assert refused.detail['code'] == 'core_directory_parameter_unsupported'
    assert refused.detail['parameter'] == parameter


def test_a_switch_that_is_off_skips_its_stage_for_the_run() -> None:
    from src.schemas.curation.internal_ingest import CoreOptions
    from src.services.core_ingest_adapter import override_of

    skipped = override_of(CoreOptions(enable_ocr=False, defer_heavy_ops=True)).skipped()
    assert skipped == {'ocr': False, 'near_duplicates': False}


def test_a_switch_the_query_leaves_out_says_nothing() -> None:
    from src.schemas.curation.internal_ingest import CoreOptions
    from src.services.core_ingest_adapter import override_of

    assert override_of(CoreOptions()).skipped() == {}


def _view(status: str, counters: dict[str, Any], error: str | None = None) -> Any:
    return SimpleNamespace(status=status, progress={'counters': counters}, error_message=error)


@pytest.mark.parametrize(
    ('status', 'wire'),
    [
        ('completed', 'success'),
        ('completed_with_errors', 'partial'),
        ('failed', 'error'),
        ('cancelled', 'partial'),
    ],
)
def test_a_finished_run_answers_its_counters(status: str, wire: str) -> None:
    view = _view(status, {'discovered': 9, 'ingested': 6, 'duplicates': 2, 'failed': 1})
    result = directory._result(view, '/data/photos')
    assert result is not None
    assert (result.status, result.directory) == (wire, '/data/photos')
    assert (result.total_files, result.total, result.processed) == (9, 9, 6)
    assert (result.duplicates, result.errors_count) == (2, 1)


def test_a_finished_run_reports_what_it_indexed_and_its_near_duplicates() -> None:
    counters = {
        'discovered': 4,
        'ingested': 4,
        'indexed_global': 4,
        'indexed_vehicles': 3,
        'indexed_people': 2,
        'indexed_faces': 5,
        'indexed_ocr': 1,
        'near_duplicates': 2,
    }
    result = directory._result(_view('completed', counters), '/d')
    assert result is not None
    assert result.indexed.model_dump() == {
        'global_': 4,
        'vehicles': 3,
        'people': 2,
        'faces': 5,
        'ocr': 1,
    }
    assert result.near_duplicates == 2


@pytest.mark.parametrize('status', ['queued', 'running', 'cancelling', 'interrupted'])
def test_a_live_run_has_no_result_yet(status: str) -> None:
    assert directory._result(_view(status, {}), '/d') is None
