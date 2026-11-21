"""Readers match the RegionStatus vocabulary and nothing else.

The short names ``pending`` and ``pending_verify`` were retired with the long
forms; writers never emit them, so no reader may widen a query or a rollup to
include them.
"""

from __future__ import annotations

import re
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.dialects import postgresql

from src.config.region_state import RegionStatus
from src.db.repos import project_counts
from src.db.repos.export_counts import pending_region_items
from src.db.repos.region_results import pending_region_statement
from src.services.curation import region_eval_data


RETIRED = {'pending', 'pending_verify'}


def test_the_worker_pending_statement_names_only_current_statuses() -> None:
    compiled = pending_region_statement(uuid.uuid4(), limit=1).compile(
        dialect=postgresql.psycopg.dialect(),
        compile_kwargs={'render_postcompile': True},
    )
    (listed,) = re.findall(r'item_region_results\.status IN \(([^)]*)\)', str(compiled))
    assert {s.strip().strip("'") for s in listed.split(',')} == {
        RegionStatus.PENDING_DETECTION.value,
        RegionStatus.PENDING_VERIFICATION.value,
    }


def test_the_queue_depth_aggregations_name_only_current_statuses() -> None:
    assert [
        RegionStatus.PENDING_DETECTION.value,
        RegionStatus.PENDING_VERIFICATION.value,
    ] == project_counts.QUEUE_STATUSES


@pytest.mark.asyncio
async def test_the_preflight_backlog_count_names_only_current_statuses() -> None:
    session = AsyncMock()
    session.execute.return_value = MagicMock(scalar_one=lambda: 3)
    assert await pending_region_items(session, uuid.uuid4()) == 3
    statuses = set(session.execute.await_args.args[1]['statuses'])
    assert statuses == {
        RegionStatus.PENDING_DETECTION.value,
        RegionStatus.PENDING_VERIFICATION.value,
    }
    assert not statuses & RETIRED


@pytest.mark.parametrize('value', sorted(RETIRED))
def test_a_retired_status_is_not_rewritten_to_a_current_one(value: str) -> None:
    assert region_eval_data.normalize_status(value) == value
