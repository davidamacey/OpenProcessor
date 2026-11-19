"""A refused cluster run fails its job with a stable code instead of a bare handler error."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from src.domain.job_failure import JobFailedError
from src.services.clustering.job import cluster_run


@pytest.mark.asyncio
async def test_a_refused_run_ends_as_run_refused_with_its_reason() -> None:
    ctx = cast('Any', SimpleNamespace(project_id=None, project_slug=None))
    with pytest.raises(JobFailedError) as caught:
        await cluster_run(ctx)
    assert caught.value.code == 'run_refused'
    assert 'needs a project' in str(caught.value)
