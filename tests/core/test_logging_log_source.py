"""``log_source``: the member of the combined ``api`` container that wrote a log line.

Seven members share one stream there (docs/design/v080_rust/07_deployment_layouts_plan.md section 3.5);
each run script sets ``OP_LOG_SOURCE`` and every JSON line, structlog or stdlib, carries it so Loki can
label by member. A process without the variable (every container of the split layout) adds no field.
"""

from __future__ import annotations

import io
import json
import logging
from typing import TYPE_CHECKING

import pytest
import structlog

from src.core import logging as app_logging


if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def _restore_logging() -> Iterator[None]:
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)
    structlog.reset_defaults()


def _lines(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """Configure JSON logging into a buffer, log through structlog and through stdlib, parse the lines."""
    buffer = io.StringIO()
    app_logging.configure_logging(json_logs=True, log_level='INFO')
    handler = logging.getLogger().handlers[0]
    assert isinstance(handler, logging.StreamHandler)
    monkeypatch.setattr(handler, 'stream', buffer)
    structlog.get_logger('probe').info('from_structlog')
    logging.getLogger('uvicorn.error').info('from_stdlib')
    return [json.loads(ln) for ln in buffer.getvalue().splitlines()]


def test_every_line_carries_the_member_that_wrote_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_LOG_SOURCE', 'worker-fast')
    lines = _lines(monkeypatch)
    assert {ln['event'] for ln in lines} == {'from_structlog', 'from_stdlib'}
    assert {ln['log_source'] for ln in lines} == {'worker-fast'}


def test_a_process_without_the_variable_adds_no_field(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_LOG_SOURCE', raising=False)
    assert all('log_source' not in ln for ln in _lines(monkeypatch))


def test_a_blank_variable_adds_no_field(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_LOG_SOURCE', '  ')
    assert all('log_source' not in ln for ln in _lines(monkeypatch))
