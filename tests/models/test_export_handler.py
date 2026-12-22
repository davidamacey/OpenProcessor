"""The ``model_export`` handler on a fake conversion: phases in order, a cancel, the failure paths, the
class names the converted weights carry and the engine load.

The conversion and the placement in the repository themselves are tested for real in
``tests/export/test_native_export_job.py``; this is the database side of the job.
"""

from __future__ import annotations

import pytest
from fixtures.job_rows import sql


pytestmark = pytest.mark.db


def stages(pg, job) -> list[str]:
    rows = sql(
        pg,
        "SELECT payload->'progress'->>'stage' FROM events WHERE job_id = %s "
        "AND type = 'job.progress' ORDER BY id",
        job.id,
    )
    ordered: list[str] = []
    for (stage,) in rows:
        if not ordered or ordered[-1] != stage:
            ordered.append(stage)
    return ordered


def _labels(pg, job) -> list[tuple[object, ...]]:
    return sql(pg, 'SELECT labels FROM models WHERE name = %s', job.params['served_name'])


def test_a_conversion_completes_in_the_phases_in_order(pg, export_env) -> None:
    job = export_env.start_job()
    export_env.run(job)
    status, code, _msg, result = export_env.job_row(pg, job)
    assert (status, code) == ('completed', None)
    assert stages(pg, job) == ['validating', 'exporting', 'loading']
    assert result['frame_engine_loaded'] is True
    assert result['version'] == 1
    assert set(result['step_times']) >= {'convert', 'engine_load'}
    assert export_env.loads == [job.params['served_name']]


def test_the_class_names_of_the_converted_weights_are_stored_and_returned(pg, export_env) -> None:
    job = export_env.start_job()
    assert _labels(pg, job) == [([],)]
    export_env.run(job)
    status, _code, _msg, result = export_env.job_row(pg, job)
    assert status == 'completed'
    assert _labels(pg, job) == [(['car', 'bus'],)]
    assert (result['num_classes'], result['class_names']) == (2, ['car', 'bus'])


def test_the_row_holds_the_purpose_the_digest_and_the_task_after_the_job(pg, export_env) -> None:
    job = export_env.start_job(purpose='find wheels', source_sha256='b' * 64)
    export_env.run(job)
    status, _code, _msg, result = export_env.job_row(pg, job)
    assert status == 'completed'
    assert result['task'] == 'detect'
    rows = sql(
        pg,
        'SELECT purpose, source_sha256, task FROM models WHERE name = %s',
        job.params['served_name'],
    )
    assert rows == [('find wheels', 'b' * 64, 'detect')]


def test_auto_load_off_places_the_model_and_does_not_touch_the_engine(pg, export_env) -> None:
    job = export_env.start_job(auto_load=False)
    export_env.run(job)
    assert export_env.loads == []
    status, _code, _msg, result = export_env.job_row(pg, job)
    assert status == 'completed'
    assert result['frame_engine_loaded'] is False
    assert stages(pg, job) == ['validating', 'exporting']


def test_an_engine_that_refuses_the_load_leaves_the_job_completed_and_not_loaded(
    pg, export_env
) -> None:
    export_env.load_ok = False
    job = export_env.start_job()
    export_env.run(job)
    status, _code, _msg, result = export_env.job_row(pg, job)
    assert status == 'completed'
    assert result['frame_engine_loaded'] is False
    assert result['load_message'] == export_env.load_message


def test_a_loaded_model_keeps_no_load_message(pg, export_env) -> None:
    job = export_env.start_job()
    export_env.run(job)
    _status, _code, _msg, result = export_env.job_row(pg, job)
    assert result['frame_engine_loaded'] is True
    assert result['load_message'] is None


def test_a_cancel_ends_cancelled_loads_nothing_and_drops_the_empty_version(pg, export_env) -> None:
    export_env.cancel_during_build = True
    job = export_env.start_job()
    export_env.run(job)
    assert export_env.job_row(pg, job)[0] == 'cancelled'
    assert export_env.loads == []
    assert _labels(pg, job) == []


def test_a_refused_model_fails_the_job_with_its_code_and_drops_the_empty_version(
    pg, export_env
) -> None:
    export_env.refuse = 'only detection models are served'
    job = export_env.start_job()
    assert _labels(pg, job) == [([],)]
    export_env.run(job)
    status, code, message, _ = export_env.job_row(pg, job)
    assert (status, code) == ('failed', 'model_refused')
    assert 'only detection models' in message
    assert export_env.loads == []
    assert _labels(pg, job) == []


def test_a_refused_re_export_keeps_the_row_that_has_labels(pg, export_env) -> None:
    job = export_env.start_job()
    export_env.run(job)
    assert _labels(pg, job) == [(['car', 'bus'],)]
    export_env.refuse = 'no'
    again = export_env.start_job(name=job.params['served_name'])
    export_env.run(again)
    assert export_env.job_row(pg, again)[:2] == ('failed', 'model_refused')
    assert (['car', 'bus'],) in _labels(pg, job)


def test_a_crashed_conversion_fails_the_job_and_drops_the_empty_version(pg, export_env) -> None:
    export_env.crash = 'the conversion crashed (exit 1): out of memory'
    job = export_env.start_job()
    export_env.run(job)
    status, code, message, _ = export_env.job_row(pg, job)
    assert (status, code) == ('failed', 'handler_error')
    assert 'out of memory' in message
    assert _labels(pg, job) == []


def test_the_export_sweeps_the_staged_upload_of_a_cancelled_job(pg, export_env) -> None:
    import os

    stale = export_env.models_dir / '.upload-gone.pt'
    stale.write_bytes(b'x')
    os.utime(stale, (1.0, 1.0))
    placed = export_env.models_dir / 'old.pt'
    placed.write_bytes(b'x')
    os.utime(placed, (1.0, 1.0))
    export_env.run(export_env.start_job())
    assert not stale.exists()
    assert placed.exists()
