"""A reading of text on an object never reaches a log line.

The processor ``redact_identity_text`` of ``src.core.logging`` replaces the value of every key that
holds a reading, at any depth of a logged dictionary or list, in structlog events and in stdlib
records alike (both pass the shared chain; a stdlib record carries only its message, which a free-text
log call must never build from a reading). Synthetic marks only.
"""

from __future__ import annotations

import io
import json
import logging
from typing import Any

import pytest
import structlog

from src.core import logging as app_logging
from src.core.logging import REDACTED, REDACTED_KEYS, redact_identity_text


CANARY = 'ZZ99QQ88CANARY'


def run(event: dict[str, Any]) -> dict[str, Any]:
    return dict(redact_identity_text(None, 'info', dict(event)))


@pytest.mark.parametrize('key', sorted(REDACTED_KEYS))
def test_every_reading_key_is_masked_at_the_top_of_an_event(key: str) -> None:
    out = run({'event': 'read', key: CANARY, 'n_items': 3})
    assert out[key] == REDACTED
    assert out['n_items'] == 3


def test_the_keys_cover_the_fields_of_a_stored_reading() -> None:
    assert {'text', 'text_raw', 'text_frame', 'text_fold'} <= REDACTED_KEYS


def test_the_keys_cover_the_plate_filter_field_of_the_library() -> None:
    assert 'identity_text' in REDACTED_KEYS


def test_a_reading_is_masked_inside_nested_dictionaries_and_lists() -> None:
    out = run(
        {
            'event': 'boxes',
            'boxes': [{'box_id': 'b1', 'text': CANARY, 'cells': ({'text_raw': CANARY},)}],
            'by_item': {'1': {'region_text': CANARY, 'text_tier': 'partial'}},
        }
    )
    assert CANARY not in json.dumps(out)
    assert out['boxes'][0]['box_id'] == 'b1'
    assert out['by_item']['1']['text_tier'] == 'partial'


def test_a_key_that_only_looks_alike_is_kept() -> None:
    out = run({'event': 'x', 'text_len': 4, 'context': 'ok', 'texts': 2})
    assert (out['text_len'], out['context'], out['texts']) == (4, 'ok', 2)


def test_the_event_is_not_changed_when_nothing_is_a_reading() -> None:
    event = {'event': 'job_done', 'job_id': 'j1', 'counts': {'groups': 4}}
    assert run(event) == event


@pytest.fixture
def rendered() -> Any:
    """The text the application's own formatter renders: ``configure_logging`` is run, and a second
    handler with its formatter writes to a buffer."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    structlog.reset_defaults()
    app_logging.configure_logging(json_logs=True, log_level='INFO')
    buffer = io.StringIO()
    tap = logging.StreamHandler(buffer)
    tap.setFormatter(root.handlers[0].formatter)
    root.addHandler(tap)
    yield buffer
    root.handlers[:] = handlers
    root.setLevel(level)
    structlog.reset_defaults()


def test_a_structlog_event_with_a_reading_is_masked_in_the_output(rendered: io.StringIO) -> None:
    structlog.get_logger('canary').info('read', text=CANARY, box={'text_frame': CANARY}, n=2)
    out = rendered.getvalue()
    assert out.strip(), 'nothing was rendered: the test checked nothing'
    assert CANARY not in out
    line = json.loads(out.strip().splitlines()[-1])
    assert (line['text'], line['n']) == (REDACTED, 2)
