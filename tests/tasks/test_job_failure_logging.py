"""A job a handler fails on purpose logs one WARNING; an unexpected error logs its traceback."""

from __future__ import annotations

import logging
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

from src.domain.job_failure import JobFailedError
from src.tasks.runtime.job_task import log_handler_error


if TYPE_CHECKING:
    import pytest


JOB = cast('Any', SimpleNamespace(job_id=uuid.uuid4()))
KIND = cast('Any', SimpleNamespace(name='cluster_run'))


def test_a_deliberate_failure_is_one_warning_without_a_traceback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG, logger='src.tasks.runtime.job_task'):
        log_handler_error(
            JOB, KIND, JobFailedError('run_refused', '1 vectors cannot make a partition')
        )
    [record] = caplog.records
    assert record.levelno == logging.WARNING
    assert record.exc_info is None
    assert 'run_refused' in record.getMessage()
    assert '1 vectors cannot make a partition' in record.getMessage()


def test_an_unexpected_error_still_logs_its_traceback(caplog: pytest.LogCaptureFixture) -> None:
    error = ValueError('boom')
    with caplog.at_level(logging.DEBUG, logger='src.tasks.runtime.job_task'):
        log_handler_error(JOB, KIND, error)
    [record] = caplog.records
    assert record.levelno == logging.ERROR
    assert record.exc_info is not None
    assert record.exc_info[1] is error
