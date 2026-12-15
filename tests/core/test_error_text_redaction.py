"""A database error's detail, a traceback and a request line never carry a reading into a log or a job row.

Three paths led a reading out although no log call named it: the text of a failed statement (the
``[parameters: ...]`` line and PostgreSQL's ``DETAIL:`` line), a traceback formatted after the key
mask ran, and the query string of uvicorn's access line (``?region_text=AB12``). Each test first shows
the marker in an unprotected control, then its absence through the application's own setup.
Synthetic marks only.
"""

from __future__ import annotations

import io
import json
import logging
import uuid
from types import SimpleNamespace
from typing import Any, cast

import psycopg
import pytest
import structlog
from celery.signals import setup_logging
from sqlalchemy.exc import IntegrityError

from src.core import logging as app_logging
from src.core.logging import ACCESS_LOGGER, StripQueryString
from src.tasks import app as task_app
from src.tasks.runtime.job_error import failure_message
from src.tasks.runtime.job_task import log_handler_error
from src.utils.log_redaction import REDACTED, scrub_leaking_lines


MARK = 'ZZ99QQ88LEAK'
DETAIL = f'duplicate key value violates unique constraint "uq_x"\nDETAIL:  Key (text)=({MARK}) already exists.'


def _violation() -> IntegrityError:
    origin = psycopg.errors.UniqueViolation(DETAIL)
    return IntegrityError('INSERT INTO box_texts (text) VALUES (%(text)s)', {'text': MARK}, origin)


@pytest.fixture
def rendered() -> Any:
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    filters = list(logging.getLogger(ACCESS_LOGGER).filters)
    structlog.reset_defaults()
    app_logging.configure_logging(json_logs=True, log_level='INFO')
    buffer = io.StringIO()
    tap = logging.StreamHandler(buffer)
    tap.setFormatter(root.handlers[0].formatter)
    root.addHandler(tap)
    yield buffer
    root.handlers[:] = handlers
    root.setLevel(level)
    logging.getLogger(ACCESS_LOGGER).filters[:] = filters
    structlog.reset_defaults()


def test_the_control_shows_the_error_text_holds_the_marker() -> None:
    assert MARK in str(_violation())
    assert MARK in DETAIL


def test_the_scrub_masks_the_detail_and_the_parameter_lines() -> None:
    text = f'boom\n[parameters: {{"text": "{MARK}"}}]\nDETAIL:  Failing row contains (1, {MARK}).\nHINT:  ok'
    out = scrub_leaking_lines(text)
    assert MARK not in out
    assert out.startswith('boom\n')
    assert out.endswith('\nHINT:  ok')
    assert f'DETAIL:{REDACTED}' in out


def test_a_traceback_with_a_database_detail_is_masked_after_it_is_formatted(
    rendered: io.StringIO,
) -> None:
    log = logging.getLogger('canary.stdlib')
    try:
        origin = _violation().orig
        assert origin is not None
        raise origin
    except psycopg.errors.UniqueViolation:
        log.exception('write failed')
    out = rendered.getvalue()
    assert out.strip(), 'nothing was rendered: the test checked nothing'
    assert MARK not in out
    assert 'UniqueViolation' in out


def _caught_earlier() -> IntegrityError:
    """The error as a job worker holds it: caught in one place, logged in another, outside any ``except``."""
    try:
        raise _violation()
    except IntegrityError as exc:
        return exc


def test_an_exception_logged_outside_its_except_block_keeps_its_type_message_and_traceback(
    rendered: io.StringIO,
) -> None:
    error = _caught_earlier()
    logging.getLogger('canary.worker').error('handler_failed job_id=%s', 7, exc_info=error)
    [line] = [json.loads(row) for row in rendered.getvalue().strip().splitlines()]
    assert 'IntegrityError' in line['exception']
    assert 'Traceback (most recent call last)' in line['exception']
    assert '_caught_earlier' in line['exception']
    assert MARK not in rendered.getvalue()


def test_the_job_failure_log_line_carries_the_error_it_failed_with(rendered: io.StringIO) -> None:
    kind = SimpleNamespace(name='cluster_run')
    job = SimpleNamespace(job_id=uuid.uuid4())
    log_handler_error(cast('Any', job), cast('Any', kind), ValueError('the reason of the fault'))
    out = rendered.getvalue()
    assert 'job_handler_failed' in out
    assert 'ValueError: the reason of the fault' in json.loads(out.strip())['exception']


def test_a_structlog_error_field_and_a_percent_argument_are_masked(rendered: io.StringIO) -> None:
    structlog.get_logger('canary').warning('database_unavailable', error=DETAIL)
    logging.getLogger('canary.stdlib').warning('failed: %s', DETAIL)
    out = rendered.getvalue()
    assert out.strip()
    assert MARK not in out
    lines = [json.loads(line) for line in out.strip().splitlines()]
    assert all('uq_x' in line.get('error', line['event']) for line in lines)


def test_the_access_line_has_no_query_string() -> None:
    record = logging.LogRecord(
        ACCESS_LOGGER,
        logging.INFO,
        __file__,
        1,
        '%s - "%s %s HTTP/%s" %d',
        (
            '10.0.0.1:5000',
            'GET',
            f'/curation/projects/p/crops?region_text={MARK}&limit=5',
            '1.1',
            200,
        ),
        None,
    )
    assert MARK in record.getMessage()
    assert StripQueryString().filter(record) is True
    assert MARK not in record.getMessage()
    assert 'GET /curation/projects/p/crops HTTP/1.1' in record.getMessage()
    assert isinstance(record.args, tuple)
    assert record.args[-1] == 200


def test_a_request_line_without_a_query_is_untouched() -> None:
    args = ('10.0.0.1:5000', 'GET', '/health', '1.1', 200)
    record = logging.LogRecord(
        ACCESS_LOGGER, logging.INFO, __file__, 1, '%s %s %s %s %d', args, None
    )
    StripQueryString().filter(record)
    assert record.args == args


def test_the_configured_logging_puts_the_filter_on_the_access_logger_once(
    rendered: io.StringIO,
) -> None:
    app_logging.configure_logging(json_logs=True, log_level='INFO')
    found = [f for f in logging.getLogger(ACCESS_LOGGER).filters if isinstance(f, StripQueryString)]
    assert len(found) == 1


def test_a_database_error_is_stored_as_its_type_and_sqlstate_only() -> None:
    message = failure_message(_violation())
    assert MARK not in message
    assert message == 'IntegrityError: UniqueViolation (SQLSTATE 23505)'
    assert (
        failure_message(psycopg.errors.CheckViolation(DETAIL)) == 'CheckViolation (SQLSTATE 23514)'
    )


def test_another_error_keeps_its_message_without_database_detail_lines() -> None:
    assert failure_message(ValueError('bad input 7')) == 'ValueError: bad input 7'
    assert MARK not in failure_message(RuntimeError(DETAIL))


def test_a_worker_gets_the_application_logging_through_celery_setup_signal(
    rendered: io.StringIO,
) -> None:
    assert task_app.app is not None
    root = logging.getLogger()
    root.handlers[:] = []
    structlog.reset_defaults()
    setup_logging.send(sender=None)
    assert root.handlers, 'the setup signal did not configure the application logging'
    tap = logging.StreamHandler(rendered)
    tap.setFormatter(root.handlers[0].formatter)
    root.addHandler(tap)
    structlog.get_logger('worker').info('read', text=MARK, error=DETAIL)
    assert MARK not in rendered.getvalue()
    assert rendered.getvalue().strip()
