"""Database-tier fixtures of the clustering tests; the job fixtures live in tests/fixtures."""

import pytest


@pytest.fixture(autouse=True)
def _bound_engine_for_db_tests(request: pytest.FixtureRequest) -> None:
    """A ``db`` test calls services directly, as a worker does: bind the worker engine
    (the API-only engine needs ``WEB_CONCURRENCY``, which only the API sets)."""
    if request.node.get_closest_marker('db') is not None:
        request.getfixturevalue('bound_async_engine')
