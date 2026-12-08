"""Database-tier fixtures shared by the config-store tests."""

import pytest


@pytest.fixture(autouse=True)
def _forget_project_ids():
    """A module's database is fresh, so a slug cached from the previous module names no row."""
    from src.services.config_store import bound_project

    bound_project._IDS.clear()
    yield
    bound_project._IDS.clear()
