"""A refused cluster run fails its job with a stable code instead of a bare handler error."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from src.domain.job_failure import JobFailedError
from src.services.clustering.job import cluster_run, refuse_small_pool
from src.services.clustering.run import MIN_POOL, RunRefusedError


@pytest.mark.asyncio
async def test_a_refused_run_ends_as_run_refused_with_its_reason() -> None:
    ctx = cast('Any', SimpleNamespace(project_id=None, project_slug=None))
    with pytest.raises(JobFailedError) as caught:
        await cluster_run(ctx)
    assert caught.value.code == 'run_refused'
    assert 'needs a project' in str(caught.value)


@pytest.mark.parametrize(
    ('target', 'reason'),
    [
        ('item', 'every object here has a confident or checked label already'),
        ('region_box', 'no region box here has a vector yet'),
    ],
)
def test_a_pool_too_small_to_cluster_says_so_in_words(target: str, reason: str) -> None:
    """After an import of trusted labels nothing is left to cluster; the page showed "0 vectors cannot
    make a partition"."""
    refuse_small_pool(target, MIN_POOL)
    with pytest.raises(RunRefusedError, match=reason):
        refuse_small_pool(target, 0)
    with pytest.raises(RunRefusedError, match='at least 2, and there is 1'):
        refuse_small_pool(target, 1)
