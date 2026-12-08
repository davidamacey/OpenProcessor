"""botocore's loggers never go below INFO: at DEBUG they print each canonical request and its
signature, which together are a presigned URL (a bearer credential)."""

from __future__ import annotations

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
    botocore = logging.getLogger('botocore')
    handlers, level, botocore_level = list(root.handlers), root.level, botocore.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)
    botocore.setLevel(botocore_level)
    structlog.reset_defaults()


def test_at_debug_botocore_stays_at_info() -> None:
    logging.getLogger('botocore').setLevel(logging.NOTSET)
    app_logging.configure_logging(json_logs=True, log_level='DEBUG')
    assert logging.getLogger().getEffectiveLevel() == logging.DEBUG
    for name in ('botocore', 'botocore.auth', 'botocore.regions', 'botocore.endpoint'):
        assert logging.getLogger(name).getEffectiveLevel() == logging.INFO, name


def test_above_info_botocore_follows_the_app_level() -> None:
    logging.getLogger('botocore').setLevel(logging.NOTSET)
    app_logging.configure_logging(json_logs=True, log_level='WARNING')
    assert logging.getLogger('botocore.auth').getEffectiveLevel() == logging.WARNING
