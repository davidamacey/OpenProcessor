"""The token of a setup link never reaches the access log (chapter 13 finding F6)."""

from __future__ import annotations

import logging

import pytest

from src.core.logging import ACCESS_LOGGER, MaskSetupToken, StripQueryString


TOKEN = 'setuptoken-' + 'xy' * 20
LINE = '%s - "%s %s HTTP/%s" %d'


def _logged(path: str, caplog: pytest.LogCaptureFixture) -> str:
    logger = logging.getLogger(ACCESS_LOGGER)
    filters = list(logger.filters)
    logger.addFilter(StripQueryString())
    logger.addFilter(MaskSetupToken())
    try:
        with caplog.at_level(logging.INFO, logger=ACCESS_LOGGER):
            logger.info(LINE, '172.20.0.5:5000', 'POST', path, '1.1', 200)
    finally:
        logger.filters[:] = filters
    return caplog.records[-1].getMessage()


@pytest.mark.parametrize(
    'path',
    [
        f'/curation/auth/setup/{TOKEN}',
        f'/curation/auth/setup/{TOKEN}/password',
        f'/curation/auth/setup/{TOKEN}/passkey/options',
        f'/curation/auth/setup/{TOKEN}?next=/x',
        f'/setup/{TOKEN}',
        f'/curation/notifications/unsubscribe/{TOKEN}',
    ],
)
def test_the_token_segment_is_masked_and_the_rest_of_the_line_is_kept(
    path: str, caplog: pytest.LogCaptureFixture
) -> None:
    line = _logged(path, caplog)
    assert TOKEN not in line
    assert '/***' in line
    assert 'POST' in line
    assert '200' in line
    assert '172.20.0.5:5000' in line


def test_other_paths_pass_unchanged(caplog: pytest.LogCaptureFixture) -> None:
    assert '/curation/auth/status' in _logged('/curation/auth/status', caplog)
    assert '/curation/projects/p/library/photos' in _logged(
        '/curation/projects/p/library/photos', caplog
    )
