"""A client that fails to close is logged with its traceback; a bug in it is not hidden."""

from __future__ import annotations

import httpx
import pytest
from structlog.testing import capture_logs

from scripts.curation.worker.runtime import aclose_logged


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'error', [OSError('reset'), RuntimeError('loop closed'), httpx.ReadError('x')]
)
async def test_a_client_that_fails_to_close_is_logged_and_the_swap_goes_on(
    error: Exception,
) -> None:
    async def close() -> None:
        raise error

    with capture_logs() as logged:
        await aclose_logged(close, 'segmenter', 'alpha')
    assert [(e['event'], e['project'], e['client']) for e in logged] == [
        ('runtime_client_close_failed', 'alpha', 'segmenter')
    ]


@pytest.mark.asyncio
async def test_a_bug_in_a_close_is_not_swallowed() -> None:
    async def close() -> None:
        raise KeyError('bug')

    with pytest.raises(KeyError):
        await aclose_logged(close, 'vlm', 'alpha')
